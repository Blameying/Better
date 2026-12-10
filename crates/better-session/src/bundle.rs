use anyhow::{Context, bail};
use better_core::meter::SessionMeta;
use better_harness::{HarnessTree, SurfaceSpec};
use better_protocol::{TrajectoryEvent, TrajectoryRecord, decode_trajectory_record};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::auth::AuthStore;
use crate::isolation::{WorkspaceDiff, capture_git_diff};

/// Structured summary metrics persisted in `<bundle>/metrics.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BundleMetrics {
    pub session_id: String,
    pub status: String,
    pub turns: u64,
    pub model_calls: u64,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub tool_failures: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub elapsed_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_source: Option<String>,
    #[serde(default)]
    pub component_hits: BTreeMap<String, u64>,
    #[serde(default)]
    pub hook_hits: BTreeMap<String, u64>,
    pub deliverable_non_empty: bool,
    pub changed_files_count: usize,
}

/// Redactor removing known API keys, secret env values, and common token patterns before
/// persisting evidence bundles or experience library records to disk.
#[derive(Clone, Default)]
pub struct SecretRedactor {
    literals: Vec<String>,
}

impl fmt::Debug for SecretRedactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SecretRedactor")
            .field("literals_count", &self.literals.len())
            .finish()
    }
}

impl SecretRedactor {
    pub fn from_auth_and_env(auth: Option<&AuthStore>, extra_secrets: &[String]) -> Self {
        let mut literals = Vec::new();
        if let Some(store) = auth {
            literals.extend(store.stored_secret_values());
        }
        for (k, v) in std::env::vars() {
            let up = k.to_ascii_uppercase();
            if is_secret_env_name(&up) {
                let trimmed = v.trim();
                if trimmed.len() >= 8 {
                    literals.push(trimmed.to_string());
                }
            }
        }
        for s in extra_secrets {
            let trimmed = s.trim();
            if trimmed.len() >= 8 {
                literals.push(trimmed.to_string());
            }
        }
        // Sort longest-first so prefixes cannot leave fragments behind.
        literals.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        literals.dedup();
        Self { literals }
    }

    /// Dynamically register an additional secret literal (e.g. a cross-provider key resolved at
    /// runtime after `SecretRedactor` was constructed) while keeping longest-first ordering.
    pub fn add_secret(&mut self, value: &str) {
        let trimmed = value.trim();
        if trimmed.len() < 8 {
            return;
        }
        if self.literals.iter().any(|s| s == trimmed) {
            return;
        }
        self.literals.push(trimmed.to_string());
        self.literals
            .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    }

    /// Merge all secret literals from `other` into `self` while preserving longest-first ordering.
    pub fn merge_from(&mut self, other: &SecretRedactor) {
        if other.literals.is_empty() {
            return;
        }
        self.literals.extend(other.literals.iter().cloned());
        self.literals
            .sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        self.literals.dedup();
    }

    pub fn redact(&self, input: &str) -> String {
        let mut out = input.to_string();
        for secret in &self.literals {
            if out.contains(secret.as_str()) {
                out = out.replace(secret.as_str(), "[REDACTED]");
            }
        }
        for re in pattern_redactors() {
            if re.is_match(&out) {
                out = re.replace_all(&out, "[REDACTED]").into_owned();
            }
        }
        out
    }
}

fn is_secret_env_name(upper: &str) -> bool {
    matches!(
        upper,
        "API_KEY"
            | "AWS_SECRET_ACCESS_KEY"
            | "AWS_SESSION_TOKEN"
            | "GITHUB_TOKEN"
            | "GH_TOKEN"
            | "NPM_TOKEN"
            | "HF_TOKEN"
    ) || upper.ends_with("_API_KEY")
        || upper.ends_with("_API_TOKEN")
        || upper.ends_with("_SECRET_KEY")
        || upper.ends_with("_ACCESS_TOKEN")
        || upper.ends_with("_TOKEN")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_PASSWORD")
}

fn pattern_redactors() -> &'static [Regex] {
    static PATS: OnceLock<Vec<Regex>> = OnceLock::new();
    PATS.get_or_init(|| {
        vec![
            Regex::new(r"sk-ant-[A-Za-z0-9_\-]{16,}").expect("valid regex"),
            Regex::new(r"sk-[A-Za-z0-9_\-]{16,}").expect("valid regex"),
            Regex::new(r"github_pat_[A-Za-z0-9_]{20,}").expect("valid regex"),
            Regex::new(r"gh[pousr]_[A-Za-z0-9]{20,}").expect("valid regex"),
            Regex::new(r"AIza[A-Za-z0-9_\-]{20,}").expect("valid regex"),
            Regex::new(r"\bAKIA[0-9A-Z]{16}\b").expect("valid regex"),
            Regex::new(r"(?i)Authorization\s*:\s*(?:Bearer|Basic|Token)\s+[A-Za-z0-9._+/=\-]{8,}")
                .expect("valid regex"),
            Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._+/=\-]{20,}").expect("valid regex"),
            Regex::new(r"(?i)\b(?:x-api-key|api-key)\s*[:=]\s*[A-Za-z0-9._+/=\-]{12,}")
                .expect("valid regex"),
        ]
    })
}

/// Strip trailing path separators so POSIX `lstat` inspects the final component itself instead of
/// following a trailing-slash symlink.
fn normalize_lstat_path(path: &Path) -> PathBuf {
    path.components().collect()
}

fn ensure_dir_no_symlink(dir: &Path) -> anyhow::Result<()> {
    let norm = normalize_lstat_path(dir);
    if let Ok(meta) = fs::symlink_metadata(&norm) {
        if meta.file_type().is_symlink() {
            bail!("refusing to operate on symlink directory: {}", norm.display());
        }
        if !meta.is_dir() {
            bail!("expected directory but found non-directory: {}", norm.display());
        }
        return Ok(());
    }
    fs::create_dir_all(&norm)
        .with_context(|| format!("failed to create directory {}", norm.display()))
}

fn write_file_no_symlink(path: &Path, content: &[u8]) -> anyhow::Result<()> {
    let norm = normalize_lstat_path(path);
    if let Ok(meta) = fs::symlink_metadata(&norm)
        && meta.file_type().is_symlink()
    {
        bail!("refusing to overwrite symlink file: {}", norm.display());
    }
    fs::write(&norm, content).with_context(|| format!("failed to write {}", norm.display()))
}

fn read_text_no_symlink(path: &Path) -> anyhow::Result<Option<String>> {
    let norm = normalize_lstat_path(path);
    match fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to read symlink inside session dir: {}", norm.display());
            }
            if !meta.is_file() {
                return Ok(None);
            }
            Ok(Some(fs::read_to_string(&norm)?))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Standard Evidence-as-Files bundle exported from a completed session.
pub struct EvidenceBundle;

impl EvidenceBundle {
    /// Export `<session_dir>` into `<out_dir>` with layout:
    /// - `task.md`
    /// - `rollout.md`
    /// - `metrics.json`
    /// - `harness/` (if the session had a frozen harness snapshot)
    /// - `deliverables/final_reply.md`, `deliverables/workspace.patch`, `deliverables/changed_files.json`
    pub fn export(
        session_dir: &Path,
        workdir: Option<&Path>,
        precomputed_diff: Option<&WorkspaceDiff>,
        auth: Option<&AuthStore>,
        out_dir: &Path,
    ) -> anyhow::Result<BundleMetrics> {
        Self::export_with_extra_secrets(session_dir, workdir, precomputed_diff, auth, &[], out_dir)
    }

    pub fn export_with_extra_secrets(
        session_dir: &Path,
        workdir: Option<&Path>,
        precomputed_diff: Option<&WorkspaceDiff>,
        auth: Option<&AuthStore>,
        extra_secrets: &[String],
        out_dir: &Path,
    ) -> anyhow::Result<BundleMetrics> {
        let norm_session = normalize_lstat_path(session_dir);
        let sess_meta = fs::symlink_metadata(&norm_session).with_context(|| {
            format!("session directory does not exist: {}", norm_session.display())
        })?;
        if sess_meta.file_type().is_symlink() || !sess_meta.is_dir() {
            bail!(
                "session path must be a real directory: {}",
                norm_session.display()
            );
        }

        let norm_out = normalize_lstat_path(out_dir);
        ensure_dir_no_symlink(&norm_out)?;
        let deliverables_dir = norm_out.join("deliverables");
        ensure_dir_no_symlink(&deliverables_dir)?;

        let redactor = SecretRedactor::from_auth_and_env(auth, extra_secrets);

        // 1. Load SessionMeta (rejecting symlinks).
        let meta_path = norm_session.join(".state/meta.json");
        let meta: SessionMeta = match read_text_no_symlink(&meta_path)? {
            Some(txt) => serde_json::from_str(&txt)
                .with_context(|| format!("invalid meta.json at {}", meta_path.display()))?,
            None => SessionMeta::new(
                norm_session
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string(),
            ),
        };

        // 2. Load transcript.json & journal.jsonl (rejecting symlinks).
        let items = load_transcript_items(&norm_session.join("transcript.json"))?;
        let journal = load_journal_entries(&norm_session.join("log/journal.jsonl"))?;

        // 3. Extract task.md.
        let task_text = extract_task_text(&items, &journal);
        write_file_no_symlink(
            &norm_out.join("task.md"),
            redactor.redact(&task_text).as_bytes(),
        )?;

        // 4. Build rollout.md (untruncated trajectory + journal tool/hook/component audit).
        let rollout_md = build_rollout_markdown(&meta, &items, &journal);
        write_file_no_symlink(
            &norm_out.join("rollout.md"),
            redactor.redact(&rollout_md).as_bytes(),
        )?;

        // 5. Copy frozen harness/ snapshot safely via HarnessTree, redacting contents and
        //    cleaning any stale `out_dir/harness/` when exporting a legacy session.
        let snap_dir = norm_session.join("harness");
        let dst_harness = norm_out.join("harness");
        if let Ok(dst_meta) = fs::symlink_metadata(&dst_harness) {
            if dst_meta.file_type().is_symlink() {
                bail!(
                    "refusing to overwrite symlink harness directory: {}",
                    dst_harness.display()
                );
            }
            if dst_meta.is_dir() {
                fs::remove_dir_all(&dst_harness)?;
            } else {
                fs::remove_file(&dst_harness)?;
            }
        }
        if let Ok(m) = fs::symlink_metadata(&snap_dir) {
            if m.file_type().is_symlink() {
                bail!(
                    "refusing to read symlink harness snapshot: {}",
                    snap_dir.display()
                );
            }
            if m.is_dir() {
                let spec = SurfaceSpec::default();
                let mut tree = HarnessTree::load_from_dir(&snap_dir, &spec).with_context(|| {
                    format!("failed to load harness snapshot {}", snap_dir.display())
                })?;
                for content in tree.files.values_mut() {
                    *content = redactor.redact(content);
                }
                tree.write_to_dir(&dst_harness, &spec)?;
            }
        }

        // 6. Export deliverables (final reply + workspace diff).
        // For error/stopped/cancelled runs, prefer actual assistant text so failure diagnostics
        // stored in `meta.finish_summary` do not falsely count as a non-empty deliverable.
        let completed_cleanly = matches!(meta.status.as_str(), "done" | "idle");
        let final_reply = if completed_cleanly {
            meta.finish_summary
                .clone()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| extract_last_assistant_text(&items))
                .unwrap_or_default()
        } else {
            extract_last_assistant_text(&items).unwrap_or_default()
        };
        write_file_no_symlink(
            &deliverables_dir.join("final_reply.md"),
            redactor.redact(&final_reply).as_bytes(),
        )?;

        let diff = if let Some(d) = precomputed_diff {
            d.clone()
        } else if let Some(wd) = workdir {
            capture_git_diff(wd).unwrap_or_default()
        } else {
            WorkspaceDiff::default()
        };
        let redacted_changed_files: Vec<String> = diff
            .changed_files
            .iter()
            .map(|p| redactor.redact(p))
            .collect();
        write_file_no_symlink(
            &deliverables_dir.join("workspace.patch"),
            redactor.redact(&diff.patch).as_bytes(),
        )?;
        write_file_no_symlink(
            &deliverables_dir.join("changed_files.json"),
            &serde_json::to_vec_pretty(&redacted_changed_files)?,
        )?;

        // 7. Compute metrics.json from strongly-typed trajectory records.
        let tool_failures = journal
            .iter()
            .filter(|rec| match &rec.event {
                TrajectoryEvent::ToolCallFinished {
                    is_error,
                    killed,
                    exit_code,
                    ..
                } => *is_error || *killed || matches!(exit_code, Some(c) if *c != 0),
                _ => false,
            })
            .count() as u64;

        let deliverable_non_empty =
            !final_reply.trim().is_empty() || !diff.changed_files.is_empty();

        let metrics = BundleMetrics {
            session_id: redactor.redact(&meta.session_id),
            status: redactor.redact(&meta.status),
            turns: meta.turn,
            model_calls: meta.model_calls,
            tool_calls: meta.tool_calls,
            bash_calls: meta.bash_calls,
            tool_failures,
            input_tokens: meta.input_tokens,
            cached_tokens: meta.cached_tokens,
            output_tokens: meta.output_tokens,
            reasoning_tokens: meta.reasoning_tokens,
            cost_usd: meta.cost_usd,
            cost_known: meta.cost_known,
            elapsed_s: meta.elapsed_s,
            harness_digest: meta.harness_digest.map(|s| redactor.redact(&s)),
            harness_source: meta.harness_source.map(|s| redactor.redact(&s)),
            component_hits: meta
                .component_hits
                .into_iter()
                .map(|(k, v)| (redactor.redact(&k), v))
                .collect(),
            hook_hits: meta
                .hook_hits
                .into_iter()
                .map(|(k, v)| (redactor.redact(&k), v))
                .collect(),
            deliverable_non_empty,
            changed_files_count: redacted_changed_files.len(),
        };
        write_file_no_symlink(
            &norm_out.join("metrics.json"),
            &serde_json::to_vec_pretty(&metrics)?,
        )?;

        Ok(metrics)
    }
}

fn load_transcript_items(path: &Path) -> anyhow::Result<Vec<Value>> {
    let Some(raw) = read_text_no_symlink(path)? else {
        return Ok(Vec::new());
    };
    let val: Value = serde_json::from_str(&raw)?;
    Ok(val
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

fn load_journal_entries(path: &Path) -> anyhow::Result<Vec<TrajectoryRecord>> {
    let Some(raw) = read_text_no_symlink(path)? else {
        return Ok(Vec::new());
    };
    Ok(raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| decode_trajectory_record(l).ok())
        .collect())
}

fn extract_item_text(item: &Value) -> Option<String> {
    if let Some(s) = item.get("content").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    if let Some(arr) = item.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for part in arr {
            if part.get("type").and_then(Value::as_str).unwrap_or("text") == "text"
                && let Some(t) = part.get("text").and_then(Value::as_str)
            {
                parts.push(t);
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

fn extract_non_text_content_blocks(item: &Value) -> Vec<&Value> {
    let Some(arr) = item.get("content").and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .filter(|part| part.get("type").and_then(Value::as_str) != Some("text"))
        .collect()
}

fn extract_task_text(items: &[Value], journal: &[TrajectoryRecord]) -> String {
    for entry in journal {
        if let TrajectoryEvent::UserInput { text, .. } = &entry.event
            && !text.trim().is_empty()
        {
            return text.clone();
        }
    }
    for item in items {
        if item.get("role").and_then(Value::as_str) == Some("user")
            && let Some(t) = extract_item_text(item)
            && !t.trim().is_empty()
        {
            return t;
        }
    }
    String::new()
}

fn extract_last_assistant_text(items: &[Value]) -> Option<String> {
    for item in items.iter().rev() {
        if item.get("role").and_then(Value::as_str) == Some("assistant")
            && let Some(t) = extract_item_text(item)
            && !t.trim().is_empty()
        {
            return Some(t);
        }
    }
    None
}

fn build_rollout_markdown(
    meta: &SessionMeta,
    items: &[Value],
    journal: &[TrajectoryRecord],
) -> String {
    let mut md = String::new();
    md.push_str(&format!("# Rollout `{}`\n\n", meta.session_id));
    md.push_str(&format!(
        "- status: `{}` | turns: {} | model_calls: {} | bash_calls: {} | elapsed_s: {:.2} | cost_usd: {:.6}\n",
        meta.status, meta.turn, meta.model_calls, meta.bash_calls, meta.elapsed_s, meta.cost_usd
    ));
    if let Some(ref d) = meta.harness_digest {
        md.push_str(&format!(
            "- harness: `{}` (source: `{}`)\n",
            d,
            meta.harness_source.as_deref().unwrap_or("unknown")
        ));
    }
    md.push('\n');

    md.push_str("## Transcript\n\n");
    for (idx, item) in items.iter().enumerate() {
        let role = item
            .get("role")
            .or_else(|| item.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("item");
        md.push_str(&format!("### {}. {}\n\n", idx + 1, role));

        let text = extract_item_text(item);
        let non_text_blocks = extract_non_text_content_blocks(item);
        let tool_calls = item.get("tool_calls").and_then(Value::as_array);

        if let Some(ref t) = text {
            md.push_str(t);
            md.push_str("\n\n");
        }
        if let Some(tcs) = tool_calls {
            md.push_str("```json\n");
            md.push_str(&serde_json::to_string_pretty(tcs).unwrap_or_default());
            md.push_str("\n```\n\n");
        }
        if !non_text_blocks.is_empty() {
            md.push_str("```json\n");
            md.push_str(&serde_json::to_string_pretty(&non_text_blocks).unwrap_or_default());
            md.push_str("\n```\n\n");
        }
        if text.is_none() && tool_calls.is_none() && non_text_blocks.is_empty() {
            md.push_str("```json\n");
            md.push_str(&serde_json::to_string_pretty(item).unwrap_or_default());
            md.push_str("\n```\n\n");
        }
    }

    let audit: Vec<&TrajectoryRecord> = journal
        .iter()
        .filter(|rec| {
            matches!(
                rec.event,
                TrajectoryEvent::ToolCallStarted { .. }
                    | TrajectoryEvent::ToolCallFinished { .. }
                    | TrajectoryEvent::HookTriggered { .. }
                    | TrajectoryEvent::HarnessComponentUsed { .. }
            )
        })
        .collect();
    if !audit.is_empty() {
        md.push_str("## Runtime Audit Events\n\n");
        for e in audit {
            let mut compact = (*e).clone();
            if let TrajectoryEvent::ToolCallFinished {
                ref mut delta,
                ref mut output_preview,
                ..
            } = compact.event
            {
                *delta = better_protocol::TranscriptDelta::Append {
                    payload: better_protocol::ContextItemsPayload::Inline { items: Vec::new() },
                };
                if let Some(prev) = output_preview.as_mut()
                    && prev.chars().count() > 240
                {
                    *prev = prev.chars().take(240).collect();
                }
            }
            md.push_str("- `");
            md.push_str(&serde_json::to_string(&compact).unwrap_or_default());
            md.push_str("`\n");
        }
        md.push('\n');
    }

    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::SecretString;
    use serde_json::json;
    use tempfile::tempdir;

    #[test]
    fn exports_nested_journal_anthropic_tool_use_and_redacts_every_artifact() {
        let tmp = tempdir().unwrap();
        let home = tmp.path().join("home");
        let sess = tmp.path().join("sess-1");
        let out = tmp.path().join("bundle");
        fs::create_dir_all(sess.join(".state")).unwrap();
        fs::create_dir_all(sess.join("log")).unwrap();

        let auth = AuthStore::new(&home);
        auth.save_key(
            "DEEPSEEK_API_KEY",
            &SecretString::from("my-super-secret-key-9999".to_string()),
        )
        .unwrap();

        let mut tree = HarnessTree::starter_with_examples();
        tree.insert(
            "AGENTS.md",
            "Rules. Do not leak my-super-secret-key-9999 or github_pat_1234567890abcdefghij.\n",
        )
        .unwrap();
        let spec = SurfaceSpec::default();
        tree.write_to_dir(&sess.join("harness"), &spec).unwrap();

        let mut meta = SessionMeta::new("sess-1".to_string());
        meta.turn = 2;
        meta.model_calls = 2;
        meta.bash_calls = 1;
        meta.elapsed_s = 3.25;
        meta.status = "done".to_string();
        meta.finish_summary =
            Some("Done! Authorization: Basic dXNlcjpwYXNzMTIzNA== x-api-key: abcdef1234567890".into());
        meta.harness_digest = Some(tree.digest());
        meta.harness_source = Some("cli:/tmp/my-super-secret-key-9999".to_string());
        meta.component_hits
            .insert("skill:skills/code-check/SKILL.md".to_string(), 1);
        meta.hook_hits
            .insert("pre_bash:block-rm-rf-root:block".to_string(), 1);
        fs::write(
            sess.join(".state/meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();

        // Simulate compacted transcript with Anthropic mixed text + tool_use block.
        fs::write(
            sess.join("transcript.json"),
            serde_json::to_vec_pretty(&json!({
                "items": [
                    { "role": "user", "content": "Compacted summary" },
                    {
                        "role": "assistant",
                        "content": [
                            { "type": "text", "text": "Running tests now." },
                            { "type": "tool_use", "id": "tu_1", "name": "bash", "input": { "command": "cargo test" } }
                        ]
                    }
                ]
            }))
            .unwrap(),
        )
        .unwrap();

        // Strongly-typed append-only trajectory records written via `TrajectoryWriter`.
        let mut tw = better_core::TrajectoryWriter::open(&sess.join("log"), "lead");
        tw.append(
            0,
            None,
            None,
            TrajectoryEvent::UserInput {
                text: "Original task with my-super-secret-key-9999".into(),
                images: 0,
                delta: tw.make_append(vec![]),
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::ToolCallStarted {
                call_id: "c1".into(),
                tool: "bash".into(),
                command: Some("cargo test".into()),
                args: None,
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::ToolCallFinished {
                call_id: "c1".into(),
                tool: "bash".into(),
                start_ts_ms: 1,
                end_ts_ms: 2,
                duration_ms: 1,
                is_error: true,
                exit_code: Some(1),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: None,
                child_refs: vec![],
                delta: tw.make_append(vec![]),
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::HookTriggered {
                phase: "pre_bash".into(),
                hook_name: "block-rm-rf-root".into(),
                decision: "block".into(),
                reason: None,
            },
        );

        let diff = WorkspaceDiff {
            changed_files: vec!["src/my-super-secret-key-9999.rs".to_string()],
            patch: "+let tok = \"sk-1234567890abcdefghij\";\n".to_string(),
            truncated: false,
        };

        // SecretRedactor Debug must never dump secrets.
        let red = SecretRedactor::from_auth_and_env(Some(&auth), &[]);
        assert!(!format!("{red:?}").contains("my-super-secret-key-9999"));

        let metrics =
            EvidenceBundle::export(&sess, None, Some(&diff), Some(&auth), &out).unwrap();
        assert_eq!(metrics.tool_failures, 1);
        assert!(metrics.deliverable_non_empty);

        let task = fs::read_to_string(out.join("task.md")).unwrap();
        assert!(task.contains("Original task with [REDACTED]"));

        let rollout = fs::read_to_string(out.join("rollout.md")).unwrap();
        assert!(rollout.contains("elapsed_s: 3.25"));
        assert!(rollout.contains("cargo test"));
        assert!(rollout.contains("\"type\": \"tool_use\""));

        let reply = fs::read_to_string(out.join("deliverables/final_reply.md")).unwrap();
        let patch = fs::read_to_string(out.join("deliverables/workspace.patch")).unwrap();
        let changed = fs::read_to_string(out.join("deliverables/changed_files.json")).unwrap();
        let metrics_txt = fs::read_to_string(out.join("metrics.json")).unwrap();
        let agents_txt = fs::read_to_string(out.join("harness/AGENTS.md")).unwrap();

        for text in [&task, &rollout, &reply, &patch, &changed, &metrics_txt, &agents_txt] {
            assert!(!text.contains("my-super-secret-key-9999"), "secret leaked: {text}");
            assert!(!text.contains("dXNlcjpwYXNzMTIzNA=="), "basic auth leaked: {text}");
            assert!(!text.contains("abcdef1234567890"), "x-api-key leaked: {text}");
            assert!(!text.contains("github_pat_1234567890abcdefghij"), "pat leaked: {text}");
            assert!(!text.contains("sk-1234567890abcdefghij"), "sk leaked: {text}");
        }
    }

    #[test]
    fn error_session_with_no_assistant_text_or_changes_marks_deliverable_empty() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("err-sess");
        let out = tmp.path().join("out");
        fs::create_dir_all(sess.join(".state")).unwrap();

        let mut meta = SessionMeta::new("err-1".to_string());
        meta.status = "error".to_string();
        meta.finish_summary = Some("network timeout".to_string());
        fs::write(
            sess.join(".state/meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();

        let metrics = EvidenceBundle::export(&sess, None, None, None, &out).unwrap();
        assert!(!metrics.deliverable_non_empty);
        assert!(
            fs::read_to_string(out.join("deliverables/final_reply.md"))
                .unwrap()
                .is_empty()
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_missing_session_dir_and_symlinks_on_output_and_input_paths() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let missing = tmp.path().join("nope");
        assert!(EvidenceBundle::export(&missing, None, None, None, &tmp.path().join("out")).is_err());

        let sess = tmp.path().join("sess");
        fs::create_dir_all(sess.join(".state")).unwrap();
        fs::write(
            sess.join(".state/meta.json"),
            serde_json::to_vec_pretty(&SessionMeta::new("s".into())).unwrap(),
        )
        .unwrap();

        // Trailing-slash symlink on out_dir must still be rejected.
        let real_out = tmp.path().join("real_out");
        fs::create_dir_all(&real_out).unwrap();
        let link_out = tmp.path().join("link_out");
        symlink(&real_out, &link_out).unwrap();
        let trailing = PathBuf::from(format!("{}/", link_out.display()));
        assert!(EvidenceBundle::export(&sess, None, None, None, &trailing).is_err());

        // Symlink on nested output file must be rejected.
        let out2 = tmp.path().join("out2");
        fs::create_dir_all(&out2).unwrap();
        let victim = tmp.path().join("victim.txt");
        fs::write(&victim, "keep").unwrap();
        symlink(&victim, out2.join("task.md")).unwrap();
        assert!(EvidenceBundle::export(&sess, None, None, None, &out2).is_err());
        assert_eq!(fs::read_to_string(&victim).unwrap(), "keep");

        // Symlinked transcript.json inside session dir must be rejected.
        symlink(&victim, sess.join("transcript.json")).unwrap();
        assert!(EvidenceBundle::export(&sess, None, None, None, &tmp.path().join("out3")).is_err());
    }
}
