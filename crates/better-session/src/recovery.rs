use anyhow::{Context, bail};
use better_protocol::{TrajectoryEvent, decode_trajectory_record};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::auth::AuthStore;
use crate::bundle::SecretRedactor;

const MAX_JOURNAL_BYTES: u64 = 16 * 1024 * 1024;
const MAX_OUTPUT_READ_BYTES: u64 = 256 * 1024;
const MAX_SNIPPET_CHARS: usize = 1_600;
const MAX_CONTEXT_CHARS: usize = 1_000;
const MAX_FAILURES_PER_EPISODE: usize = 8;
const MAX_EPISODES: usize = 20;

/// One bash tool execution step recorded in a session's `journal.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolStep {
    pub turn: u64,
    pub call_id: String,
    pub command: String,
    pub exit_code: Option<i32>,
    pub killed: bool,
    pub blocked: bool,
    pub output_snippet: String,
}

/// One detected failure-to-recovery episode within a single session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryEpisode {
    pub index: usize,
    pub start_turn: u64,
    pub end_turn: u64,
    pub user_context: String,
    pub failures: Vec<ToolStep>,
    pub resolution: ToolStep,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assistant_note: Option<String>,
}

/// Deterministic, zero-LLM-cost report of recovery episodes observed in a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub session_dir: PathBuf,
    pub total_tool_calls: usize,
    pub total_failures: usize,
    pub episodes: Vec<RecoveryEpisode>,
}

impl RecoveryReport {
    pub fn has_episodes(&self) -> bool {
        !self.episodes.is_empty()
    }

    /// Compact terminal summary for CLI and REPL `/learn-skill`.
    pub fn format_summary(&self) -> String {
        if self.episodes.is_empty() {
            return format!(
                "No failure-to-recovery episodes detected ({} tool call(s), {} failure(s)).\n",
                self.total_tool_calls, self.total_failures
            );
        }
        let mut out = format!(
            "Detected {} recovery episode(s) across {} tool call(s) ({} failure(s)):\n",
            self.episodes.len(),
            self.total_tool_calls,
            self.total_failures
        );
        for ep in &self.episodes {
            let first_fail = ep
                .failures
                .first()
                .map(|s| single_line_preview(&s.command, 72))
                .unwrap_or_default();
            let fix = single_line_preview(&ep.resolution.command, 72);
            out.push_str(&format!(
                "  #{idx} (turns {s}..={e}, {n} failure(s)): `{first_fail}` -> `{fix}`\n",
                idx = ep.index,
                s = ep.start_turn,
                e = ep.end_turn,
                n = ep.failures.len(),
            ));
        }
        out
    }

    /// Structured Markdown evidence document written to extractor sandboxes (`context/episodes.md`).
    pub fn format_markdown(&self) -> String {
        let mut md = format!(
            "# Session Recovery Episodes\n\n\
             - total_tool_calls: {}\n\
             - total_failures: {}\n\
             - recovery_episodes: {}\n\n",
            self.total_tool_calls,
            self.total_failures,
            self.episodes.len()
        );
        if self.episodes.is_empty() {
            md.push_str("_No failure-to-recovery episodes detected._\n");
            return md;
        }
        for ep in &self.episodes {
            md.push_str(&format!(
                "## Episode {} (turns {}..={})\n\n",
                ep.index, ep.start_turn, ep.end_turn
            ));
            if !ep.user_context.is_empty() {
                md.push_str("### User Context\n\n");
                md.push_str(&ep.user_context);
                md.push_str("\n\n");
            }
            md.push_str("### Failing Step(s)\n\n");
            for (i, step) in ep.failures.iter().enumerate() {
                md.push_str(&format!(
                    "#### Failure {} (turn {}, exit_code={:?}, killed={}, blocked={})\n\n",
                    i + 1,
                    step.turn,
                    step.exit_code,
                    step.killed,
                    step.blocked
                ));
                md.push_str("```bash\n");
                md.push_str(&step.command);
                md.push_str("\n```\n\n");
                if !step.output_snippet.is_empty() {
                    md.push_str("```text\n");
                    md.push_str(&step.output_snippet);
                    md.push_str("\n```\n\n");
                }
            }
            md.push_str(&format!(
                "### Resolving Step (turn {}, exit_code={:?})\n\n```bash\n{}\n```\n\n",
                ep.resolution.turn, ep.resolution.exit_code, ep.resolution.command
            ));
            if !ep.resolution.output_snippet.is_empty() {
                md.push_str("```text\n");
                md.push_str(&ep.resolution.output_snippet);
                md.push_str("\n```\n\n");
            }
            if let Some(ref note) = ep.assistant_note
                && !note.is_empty()
            {
                md.push_str("### Assistant Resolution Note\n\n");
                md.push_str(note);
                md.push_str("\n\n");
            }
        }
        md
    }
}

fn normalize_lstat_path(path: &Path) -> PathBuf {
    path.components().collect()
}

fn verify_dir_no_symlink(path: &Path) -> anyhow::Result<bool> {
    let norm = normalize_lstat_path(path);
    match fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                bail!(
                    "refusing to read symlink or non-directory at {}",
                    norm.display()
                );
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

fn read_bounded_text_no_symlink(path: &Path, max_bytes: u64) -> anyhow::Result<Option<String>> {
    let norm = normalize_lstat_path(path);
    let meta = match fs::symlink_metadata(&norm) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        bail!("refusing to read symlink or non-file at {}", norm.display());
    }
    let file = File::open(&norm)?;
    let mut buf = Vec::new();
    file.take(max_bytes).read_to_end(&mut buf)?;
    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
}

fn truncate_middle(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.to_string();
    }
    if max_chars < 48 {
        return chars[..max_chars].iter().collect();
    }
    let marker_budget = 34;
    let body_budget = max_chars.saturating_sub(marker_budget);
    let head = body_budget / 2;
    let tail = body_budget - head;
    let prefix: String = chars[..head].iter().collect();
    let suffix: String = chars[chars.len().saturating_sub(tail)..].iter().collect();
    let omitted = chars.len().saturating_sub(head + tail);
    format!("{prefix}\n...[{omitted} chars omitted]...\n{suffix}")
}

fn single_line_preview(s: &str, max_chars: usize) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    if chars.len() <= max_chars {
        collapsed
    } else {
        let head: String = chars[..max_chars.saturating_sub(3)].iter().collect();
        format!("{head}...")
    }
}

/// Safely resolve a recorded tool output path so it can ONLY read a regular, non-symlink file
/// directly inside `<session_dir>/log/outputs/`.
fn read_output_snippet_safe(
    outputs_dir: Option<&Path>,
    outputs_canon: Option<&Path>,
    raw_output_path: Option<&str>,
    redactor: &SecretRedactor,
) -> String {
    let (Some(out_dir), Some(out_canon), Some(raw)) = (outputs_dir, outputs_canon, raw_output_path)
    else {
        return String::new();
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    // Extract only the safe file name component when the path refers to `log/outputs/<file>`,
    // or verify canonical containment directly when an absolute path was recorded.
    let candidate = PathBuf::from(trimmed);
    let target = if candidate.is_absolute() {
        normalize_lstat_path(&candidate)
    } else {
        // Accept ONLY `<name>` or `log/outputs/<name>`, rejecting `..` and arbitrary subdirs.
        let mut normals: Vec<&std::ffi::OsStr> = Vec::new();
        for comp in candidate.components() {
            match comp {
                std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_) => return String::new(),
                std::path::Component::CurDir => {}
                std::path::Component::Normal(n) => normals.push(n),
            }
        }
        let fname = match normals.as_slice() {
            [name] => *name,
            [a, b, name] if *a == "log" && *b == "outputs" => *name,
            _ => return String::new(),
        };
        out_dir.join(fname)
    };

    // Reject symlinks on the target file itself before canonicalizing.
    let Ok(meta) = fs::symlink_metadata(&target) else {
        return String::new();
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return String::new();
    }
    // Verify target's canonical parent equals `outputs_canon` (prevents traversal outside outputs/).
    let Ok(target_canon) = fs::canonicalize(&target) else {
        return String::new();
    };
    if target_canon.parent() != Some(out_canon) {
        return String::new();
    }

    match read_bounded_text_no_symlink(&target, MAX_OUTPUT_READ_BYTES) {
        Ok(Some(raw_txt)) => {
            let redacted = redactor.redact(&raw_txt);
            truncate_middle(redacted.trim(), MAX_SNIPPET_CHARS)
        }
        _ => String::new(),
    }
}

/// Deterministically scan `<session_dir>/log/journal.jsonl` for failure-to-recovery episodes
/// with zero LLM calls. All extracted text is redacted with `SecretRedactor`.
pub fn detect_recovery_episodes(
    session_dir: &Path,
    auth: Option<&AuthStore>,
    extra_secrets: &[String],
) -> anyhow::Result<RecoveryReport> {
    let norm_session = normalize_lstat_path(session_dir);
    let sess_meta = fs::symlink_metadata(&norm_session).with_context(|| {
        format!(
            "session directory does not exist: {}",
            norm_session.display()
        )
    })?;
    if sess_meta.file_type().is_symlink() || !sess_meta.is_dir() {
        bail!(
            "session path must be a real directory: {}",
            norm_session.display()
        );
    }

    let log_dir = norm_session.join("log");
    if !verify_dir_no_symlink(&log_dir)? {
        return Ok(RecoveryReport {
            session_dir: norm_session,
            total_tool_calls: 0,
            total_failures: 0,
            episodes: Vec::new(),
        });
    }

    let journal_path = log_dir.join("journal.jsonl");
    let Some(raw_journal) = read_bounded_text_no_symlink(&journal_path, MAX_JOURNAL_BYTES)? else {
        return Ok(RecoveryReport {
            session_dir: norm_session,
            total_tool_calls: 0,
            total_failures: 0,
            episodes: Vec::new(),
        });
    };

    let outputs_dir = log_dir.join("outputs");
    let has_outputs_dir = verify_dir_no_symlink(&outputs_dir)?;
    let outputs_canon = if has_outputs_dir {
        fs::canonicalize(&outputs_dir).ok()
    } else {
        None
    };

    let redactor = SecretRedactor::from_auth_and_env(auth, extra_secrets);

    let mut pending_calls: HashMap<String, (u64, String)> = HashMap::new();
    let mut current_user_context = String::new();
    let mut pending_failures: Vec<ToolStep> = Vec::new();
    let mut episodes: Vec<RecoveryEpisode> = Vec::new();
    let mut await_assistant_note = false;
    let mut total_tool_calls = 0usize;
    let mut total_failures = 0usize;

    for line in raw_journal.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = decode_trajectory_record(trimmed) else {
            continue;
        };
        let turn = rec.turn;

        match rec.event {
            TrajectoryEvent::UserInput { text, .. } => {
                let clean = redactor.redact(text.trim());
                current_user_context = truncate_middle(&clean, MAX_CONTEXT_CHARS);
                // Starting a new user request resets any unresolved failure streak from a prior task.
                pending_failures.clear();
                await_assistant_note = false;
            }
            TrajectoryEvent::Interrupted => {
                pending_failures.clear();
                await_assistant_note = false;
            }
            TrajectoryEvent::TurnEnded { status, .. } => {
                if matches!(
                    status.as_str(),
                    "error"
                        | "cancelled"
                        | "stopped_max_turns"
                        | "stopped_max_cost"
                        | "stopped_refusal"
                        | "context_full"
                ) {
                    pending_failures.clear();
                    await_assistant_note = false;
                }
            }
            TrajectoryEvent::ToolCallStarted {
                call_id,
                tool,
                command,
                ..
            } => {
                if tool != "bash" {
                    continue;
                }
                await_assistant_note = false;
                pending_calls.insert(call_id, (turn, command.unwrap_or_default()));
            }
            TrajectoryEvent::ToolCallFinished {
                call_id,
                tool,
                exit_code,
                killed,
                blocked,
                output_path,
                output_preview,
                ..
            } => {
                if tool != "bash" {
                    continue;
                }
                total_tool_calls += 1;
                await_assistant_note = false;
                let (call_turn, raw_cmd) = pending_calls
                    .remove(&call_id)
                    .unwrap_or_else(|| (turn, String::new()));
                let mut output_snippet = read_output_snippet_safe(
                    if has_outputs_dir {
                        Some(outputs_dir.as_path())
                    } else {
                        None
                    },
                    outputs_canon.as_deref(),
                    output_path.as_deref(),
                    &redactor,
                );
                if output_snippet.is_empty()
                    && let Some(preview) = output_preview.as_deref()
                    && !preview.trim().is_empty()
                {
                    let redacted = redactor.redact(preview.trim());
                    output_snippet = truncate_middle(redacted.trim(), MAX_SNIPPET_CHARS);
                }
                let step = ToolStep {
                    turn: if call_turn > 0 { call_turn } else { turn },
                    call_id,
                    command: truncate_middle(&redactor.redact(raw_cmd.trim()), MAX_CONTEXT_CHARS),
                    exit_code,
                    killed,
                    blocked,
                    output_snippet,
                };

                let is_failure = killed || blocked || exit_code != Some(0);
                if is_failure {
                    total_failures += 1;
                    if pending_failures.len() < MAX_FAILURES_PER_EPISODE {
                        pending_failures.push(step);
                    } else {
                        // Keep earliest failures plus latest failure so root cause and last error survive.
                        let last_idx = MAX_FAILURES_PER_EPISODE - 1;
                        pending_failures[last_idx] = step;
                    }
                } else if !pending_failures.is_empty() {
                    let failures = std::mem::take(&mut pending_failures);
                    let start_turn = failures.first().map(|s| s.turn).unwrap_or(step.turn);
                    let end_turn = step.turn;
                    episodes.push(RecoveryEpisode {
                        index: episodes.len() + 1,
                        start_turn,
                        end_turn,
                        user_context: current_user_context.clone(),
                        failures,
                        resolution: step,
                        assistant_note: None,
                    });
                    await_assistant_note = true;
                }
            }
            TrajectoryEvent::ModelCallFinished { reply_text, .. } => {
                if await_assistant_note
                    && !reply_text.trim().is_empty()
                    && let Some(last_ep) = episodes.last_mut()
                    && last_ep.assistant_note.is_none()
                {
                    let clean = redactor.redact(reply_text.trim());
                    last_ep.assistant_note = Some(truncate_middle(&clean, MAX_CONTEXT_CHARS));
                    await_assistant_note = false;
                }
            }
            _ => {}
        }
    }

    if episodes.len() > MAX_EPISODES {
        let drop_n = episodes.len() - MAX_EPISODES;
        episodes.drain(0..drop_n);
        for (i, ep) in episodes.iter_mut().enumerate() {
            ep.index = i + 1;
        }
    }

    Ok(RecoveryReport {
        session_dir: norm_session,
        total_tool_calls,
        total_failures,
        episodes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_core::TrajectoryWriter;
    use better_protocol::{ContextItemsPayload, TrajectoryUsage, TranscriptDelta};
    use tempfile::tempdir;

    fn empty_delta() -> TranscriptDelta {
        TranscriptDelta::Append {
            payload: ContextItemsPayload::Inline { items: Vec::new() },
        }
    }

    fn ev_user(turn: u64, text: &str) -> (u64, TrajectoryEvent) {
        (
            turn,
            TrajectoryEvent::UserInput {
                text: text.into(),
                images: 0,
                delta: empty_delta(),
            },
        )
    }

    fn ev_call(turn: u64, call_id: &str, cmd: &str) -> (u64, TrajectoryEvent) {
        (
            turn,
            TrajectoryEvent::ToolCallStarted {
                call_id: call_id.into(),
                tool: "bash".into(),
                command: Some(cmd.into()),
                args: None,
            },
        )
    }

    fn ev_res(
        turn: u64,
        call_id: &str,
        exit_code: Option<i32>,
        killed: bool,
        blocked: bool,
        output_path: Option<String>,
    ) -> (u64, TrajectoryEvent) {
        (
            turn,
            TrajectoryEvent::ToolCallFinished {
                call_id: call_id.into(),
                tool: "bash".into(),
                start_ts_ms: 1,
                end_ts_ms: 2,
                duration_ms: 1,
                is_error: killed || blocked || exit_code != Some(0),
                exit_code,
                killed,
                blocked,
                output_path,
                output_preview: None,
                child_refs: Vec::new(),
                delta: empty_delta(),
            },
        )
    }

    fn ev_assistant(turn: u64, reply: &str) -> (u64, TrajectoryEvent) {
        (
            turn,
            TrajectoryEvent::ModelCallFinished {
                model: "test-model".into(),
                provider: "openai-chat".into(),
                status: "completed".into(),
                start_ts_ms: 1,
                end_ts_ms: 2,
                duration_ms: 1,
                usage: TrajectoryUsage::default(),
                cost_usd: None,
                reply_text: reply.into(),
                reasoning_preview: None,
                tool_call_count: 0,
                tool_call_ids: Vec::new(),
                delta: empty_delta(),
            },
        )
    }

    fn write_journal(sess_dir: &Path, events: &[(u64, TrajectoryEvent)]) {
        let log_dir = sess_dir.join("log");
        fs::create_dir_all(log_dir.join("outputs")).unwrap();
        let mut tw = TrajectoryWriter::open(&log_dir, "lead");
        for (turn, ev) in events {
            tw.append(*turn, None, None, ev.clone());
        }
    }

    #[test]
    fn clean_session_without_failures_returns_zero_episodes() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("sess_clean");
        write_journal(
            &sess,
            &[
                ev_user(1, "Run tests"),
                ev_call(1, "c1", "cargo test"),
                ev_res(1, "c1", Some(0), false, false, None),
                ev_assistant(1, "All tests passed."),
            ],
        );

        let report = detect_recovery_episodes(&sess, None, &[]).unwrap();
        assert!(!report.has_episodes());
        assert_eq!(report.total_tool_calls, 1);
        assert_eq!(report.total_failures, 0);
    }

    #[test]
    fn detects_failure_to_recovery_redacts_secrets_and_captures_assistant_note() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("sess_recover");
        fs::create_dir_all(sess.join("log/outputs")).unwrap();
        let out_file = sess.join("log/outputs/t001_c1.txt");
        fs::write(
            &out_file,
            "error: could not connect with token sk-supersecretvalue1234567890\n",
        )
        .unwrap();

        write_journal(
            &sess,
            &[
                ev_user(1, "Build offline crate"),
                ev_call(1, "c1", "cargo test"),
                ev_res(1, "c1", Some(101), false, false, Some(out_file.display().to_string())),
                ev_call(2, "c2", "cargo test --offline"),
                ev_res(2, "c2", Some(0), false, false, None),
                ev_assistant(2, "Passing --offline fixed the cargo cache error."),
            ],
        );

        let report =
            detect_recovery_episodes(&sess, None, &["sk-supersecretvalue1234567890".into()])
                .unwrap();
        assert!(report.has_episodes());
        assert_eq!(report.episodes.len(), 1);
        let ep = &report.episodes[0];
        assert_eq!(ep.failures.len(), 1);
        assert_eq!(ep.failures[0].command, "cargo test");
        assert_eq!(ep.failures[0].exit_code, Some(101));
        assert!(!ep.failures[0].output_snippet.contains("sk-supersecretvalue1234567890"));
        assert!(ep.failures[0].output_snippet.contains("[REDACTED]"));
        assert_eq!(ep.resolution.command, "cargo test --offline");
        assert_eq!(
            ep.assistant_note.as_deref(),
            Some("Passing --offline fixed the cargo cache error.")
        );

        let md = report.format_markdown();
        assert!(md.contains("Episode 1"));
        assert!(md.contains("cargo test --offline"));
        assert!(!md.contains("sk-supersecretvalue1234567890"));
    }

    #[test]
    fn new_user_prompt_resets_abandoned_failure_streak() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("sess_reset");
        write_journal(
            &sess,
            &[
                ev_user(1, "First task"),
                ev_call(1, "c1", "false"),
                ev_res(1, "c1", Some(1), false, false, None),
                ev_user(2, "Unrelated second task"),
                ev_call(2, "c2", "true"),
                ev_res(2, "c2", Some(0), false, false, None),
            ],
        );
        let report = detect_recovery_episodes(&sess, None, &[]).unwrap();
        assert!(!report.has_episodes());
        assert_eq!(report.total_failures, 1);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_on_journal_and_ignores_escaped_output_paths() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir().unwrap();
        let secret = tmp.path().join("outside.txt");
        fs::write(&secret, "TOP_SECRET_OUTSIDE_DATA").unwrap();

        // 1. Symlinked journal.jsonl must error.
        let s1 = tmp.path().join("s1");
        fs::create_dir_all(s1.join("log")).unwrap();
        symlink(&secret, s1.join("log/journal.jsonl")).unwrap();
        assert!(detect_recovery_episodes(&s1, None, &[]).is_err());

        // 2. Output path pointing outside `<session>/log/outputs/` or via symlink must NEVER be read.
        let s2 = tmp.path().join("s2");
        fs::create_dir_all(s2.join("log/outputs")).unwrap();
        let sym_out = s2.join("log/outputs/escape.txt");
        symlink(&secret, &sym_out).unwrap();
        write_journal(
            &s2,
            &[
                ev_user(1, "Test escape"),
                ev_call(1, "c1", "bad1"),
                ev_res(1, "c1", Some(1), false, false, Some(secret.display().to_string())),
                ev_call(1, "c2", "bad2"),
                ev_res(1, "c2", Some(1), false, false, Some(sym_out.display().to_string())),
                ev_call(1, "c3", "bad3"),
                ev_res(1, "c3", Some(1), false, false, Some("../../outside.txt".into())),
                ev_call(2, "c4", "ok"),
                ev_res(2, "c4", Some(0), false, false, None),
            ],
        );
        let rep = detect_recovery_episodes(&s2, None, &[]).unwrap();
        assert_eq!(rep.episodes.len(), 1);
        for f in &rep.episodes[0].failures {
            assert!(!f.output_snippet.contains("TOP_SECRET_OUTSIDE_DATA"));
            assert!(f.output_snippet.is_empty());
        }
    }

    #[test]
    fn handles_blocked_killed_none_exit_relative_paths_resets_and_caps() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("sess_edges");
        fs::create_dir_all(sess.join("log/outputs")).unwrap();
        fs::write(sess.join("log/outputs/ok_rel.txt"), "real error output").unwrap();

        // Test blocked, killed, exit_code=None, relative `log/outputs/ok_rel.txt` (allowed),
        // arbitrary relative subdir `other/ok_rel.txt` (rejected), interrupt & turn_end(error) reset.
        let mut events = vec![
            ev_user(1, "Task 1"),
            ev_call(1, "a1", "blocked_cmd"),
            ev_res(1, "a1", Some(0), false, true, Some("log/outputs/ok_rel.txt".into())),
            ev_call(1, "a2", "killed_cmd"),
            ev_res(1, "a2", None, true, false, Some("other/ok_rel.txt".into())),
            ev_call(2, "a3", "fixed_cmd"),
            ev_res(2, "a3", Some(0), false, false, None),
            // Interrupted streak should NOT pair with a later success.
            ev_call(3, "b1", "fail_before_int"),
            ev_res(3, "b1", Some(1), false, false, None),
            (3, TrajectoryEvent::Interrupted),
            ev_call(4, "b2", "ok_after_int"),
            ev_res(4, "b2", Some(0), false, false, None),
            // turn_end error resets abandoned failure streak.
            ev_call(5, "c1", "fail_before_err"),
            ev_res(5, "c1", Some(2), false, false, None),
            (
                5,
                TrajectoryEvent::TurnEnded {
                    status: "error".into(),
                    summary: None,
                    start_ts_ms: 1,
                    end_ts_ms: 2,
                    duration_ms: 1,
                },
            ),
            ev_call(6, "c2", "ok_after_err"),
            ev_res(6, "c2", Some(0), false, false, None),
        ];

        // Also append > MAX_FAILURES_PER_EPISODE failures in one episode and > MAX_EPISODES episodes.
        for f in 0..(MAX_FAILURES_PER_EPISODE + 3) {
            let cid = format!("streak_{f}");
            events.push(ev_call(10, &cid, &format!("fail_{f}")));
            events.push(ev_res(10, &cid, Some(1), false, false, None));
        }
        events.push(ev_call(11, "streak_ok", "streak_fix"));
        events.push(ev_res(11, "streak_ok", Some(0), false, false, None));

        for e in 0..(MAX_EPISODES + 4) {
            let f_id = format!("ep_f_{e}");
            let s_id = format!("ep_s_{e}");
            events.push(ev_call(20 + e as u64, &f_id, "bad"));
            events.push(ev_res(20 + e as u64, &f_id, Some(1), false, false, None));
            events.push(ev_call(20 + e as u64, &s_id, &format!("fix_{e}")));
            events.push(ev_res(20 + e as u64, &s_id, Some(0), false, false, None));
        }

        write_journal(&sess, &events);
        let rep = detect_recovery_episodes(&sess, None, &[]).unwrap();
        assert_eq!(rep.episodes.len(), MAX_EPISODES);
        assert_eq!(rep.episodes[0].index, 1);
        assert_eq!(rep.episodes.last().unwrap().index, MAX_EPISODES);

        // Verify episode 1 alone (blocked + killed + relative path checks) in isolation.
        let sess_small = tmp.path().join("sess_small");
        fs::create_dir_all(sess_small.join("log/outputs")).unwrap();
        fs::write(sess_small.join("log/outputs/ok_rel.txt"), "real error output").unwrap();
        write_journal(&sess_small, &events[..17]);
        let rep_small = detect_recovery_episodes(&sess_small, None, &[]).unwrap();
        assert_eq!(rep_small.episodes.len(), 1);
        assert_eq!(rep_small.episodes[0].failures.len(), 2);
        assert_eq!(rep_small.episodes[0].failures[0].output_snippet, "real error output");
        assert!(rep_small.episodes[0].failures[1].output_snippet.is_empty());

        // Verify small truncate_middle never exceeds max_chars.
        let tiny = truncate_middle("abcdefghijklmnopqrstuvwxyz0123456789", 10);
        assert_eq!(tiny.chars().count(), 10);
        let med = truncate_middle(&"x".repeat(500), 100);
        assert!(med.chars().count() <= 100);
    }

    #[test]
    fn ignores_non_bash_tools_and_uses_output_preview_for_hook_blocks() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("sess_non_bash");
        write_journal(
            &sess,
            &[
                ev_user(1, "Fix build"),
                ev_call(1, "b1", "rm -rf /"),
                (
                    1,
                    TrajectoryEvent::ToolCallFinished {
                        call_id: "b1".into(),
                        tool: "bash".into(),
                        start_ts_ms: 1,
                        end_ts_ms: 2,
                        duration_ms: 1,
                        is_error: true,
                        exit_code: Some(126),
                        killed: false,
                        blocked: true,
                        output_path: None,
                        output_preview: Some("bash: blocked by hook: dangerous rm".into()),
                        child_refs: Vec::new(),
                        delta: empty_delta(),
                    },
                ),
                // Non-bash tool succeeding must NOT close the bash failure streak!
                (
                    1,
                    TrajectoryEvent::ToolCallStarted {
                        call_id: "t1".into(),
                        tool: "task_update".into(),
                        command: None,
                        args: None,
                    },
                ),
                (
                    1,
                    TrajectoryEvent::ToolCallFinished {
                        call_id: "t1".into(),
                        tool: "task_update".into(),
                        start_ts_ms: 3,
                        end_ts_ms: 4,
                        duration_ms: 1,
                        is_error: false,
                        exit_code: Some(0),
                        killed: false,
                        blocked: false,
                        output_path: None,
                        output_preview: Some("updated".into()),
                        child_refs: Vec::new(),
                        delta: empty_delta(),
                    },
                ),
                ev_call(2, "b2", "cargo check --offline"),
                ev_res(2, "b2", Some(0), false, false, None),
            ],
        );
        let rep = detect_recovery_episodes(&sess, None, &[]).unwrap();
        assert_eq!(rep.total_tool_calls, 2);
        assert_eq!(rep.episodes.len(), 1);
        assert_eq!(rep.episodes[0].resolution.command, "cargo check --offline");
        assert!(
            rep.episodes[0].failures[0]
                .output_snippet
                .contains("blocked by hook: dangerous rm")
        );
    }
}
