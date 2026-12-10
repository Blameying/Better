use async_trait::async_trait;
use better_core::{AgentEngine, BashHook, HookDecision, SessionConfig};
use better_harness::{HarnessTree, SurfaceSpec, TreeDiff, ValidationOptions, validate_dir};
use better_protocol::RunStatus;
use better_providers::Provider;
use regex::Regex;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio_util::sync::CancellationToken;

use crate::context_builder::ProposerSandbox;
use crate::library::{
    absolutize_lexical, ensure_dir_no_symlink, normalize_lstat, remove_dir_if_real,
    verify_no_symlink_under_root,
};

pub const STAGE_ATTEMPTS: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ProposalOutcome {
    Accepted {
        tree: HarnessTree,
        diff: TreeDiff,
        attempts: u32,
        cost_usd: f64,
        notes: String,
    },
    KeepBase {
        attempts: u32,
        cost_usd: f64,
        notes: String,
    },
    FellBack {
        attempts: u32,
        cost_usd: f64,
        errors: String,
    },
    Cancelled {
        cost_usd: f64,
    },
    SkippedBudget {
        cost_usd: f64,
    },
}

impl ProposalOutcome {
    pub fn cost_usd(&self) -> f64 {
        match self {
            Self::Accepted { cost_usd, .. }
            | Self::KeepBase { cost_usd, .. }
            | Self::FellBack { cost_usd, .. }
            | Self::Cancelled { cost_usd }
            | Self::SkippedBudget { cost_usd } => *cost_usd,
        }
    }
}

/// Guard hook attached to Proposer and Selector sessions preventing them from reading or modifying
/// sensitive Better global config (`~/.better/{harness,library,auth.json}`) or orchestrator state.
pub(crate) struct SandboxGuardHook {
    forbidden_paths: Vec<String>,
}

impl SandboxGuardHook {
    pub fn with_extra_forbidden(better_home: &Path, run_dir: &Path, extra: &[PathBuf]) -> Self {
        let mut forbidden_paths = vec![
            "~/.better/harness".to_string(),
            "~/.better/library".to_string(),
            "~/.better/auth.json".to_string(),
            "$HOME/.better/harness".to_string(),
            "$HOME/.better/library".to_string(),
            "$HOME/.better/auth.json".to_string(),
            "$BETTER_HOME".to_string(),
        ];
        let mut push_unique = |p: String| {
            if !p.is_empty() && !forbidden_paths.contains(&p) {
                forbidden_paths.push(p);
            }
        };

        let bh_abs = absolutize_lexical(better_home).unwrap_or_else(|_| normalize_lstat(better_home));
        let mut bh_roots = vec![bh_abs.display().to_string()];
        if let Ok(canon) = std::fs::canonicalize(&bh_abs) {
            let cs = canon.display().to_string();
            if !bh_roots.contains(&cs) {
                bh_roots.push(cs);
            }
        }
        for bh in &bh_roots {
            push_unique(format!("{bh}/harness"));
            push_unique(format!("{bh}/library"));
            push_unique(format!("{bh}/auth.json"));
        }

        let rd_abs = absolutize_lexical(run_dir).unwrap_or_else(|_| normalize_lstat(run_dir));
        let mut rd_roots = vec![rd_abs.display().to_string()];
        if let Ok(canon) = std::fs::canonicalize(&rd_abs) {
            let cs = canon.display().to_string();
            if !rd_roots.contains(&cs) {
                rd_roots.push(cs);
            }
        }
        // Block orchestrator metadata, bundles, candidate trees, and rollout sessions while
        // allowing the Proposer/Selector to inspect its own `{transcript_path}` under
        // `<run_dir>/sessions/prop-*` or `<run_dir>/sessions/selector`.
        for rd in &rd_roots {
            push_unique(format!("{rd}/state.json"));
            push_unique(format!("{rd}/bundles"));
            push_unique(format!("{rd}/trees"));
            push_unique(format!("{rd}/sessions/rollout-"));
        }

        for p in extra {
            if let Ok(abs) = absolutize_lexical(p) {
                push_unique(abs.display().to_string());
                if let Ok(canon) = std::fs::canonicalize(&abs) {
                    push_unique(canon.display().to_string());
                }
            }
        }
        forbidden_paths.retain(|p| !p.is_empty());
        Self { forbidden_paths }
    }
}

/// Strip literal body lines of **quoted** heredocs (`<<'EOF'`, `<<"EOF"`, `<<\EOF`) before
/// checking `forbidden_paths`. Because bash performs no variable or command expansion inside a
/// quoted heredoc, this lets Proposers document `~/.better/harness` inside `AGENTS.md` / `SKILL.md`
/// while still inspecting the header line (redirection target) and all unquoted heredocs.
pub(crate) fn strip_quoted_heredoc_bodies(command: &str) -> String {
    let mut out = String::with_capacity(command.len());
    let mut active_delim: Option<(String, bool)> = None; // (delimiter, strip_tabs)

    for line in command.split_inclusive('\n') {
        let trimmed_nl = line.trim_end_matches(['\r', '\n']);
        if let Some((ref delim, strip_tabs)) = active_delim {
            let cmp = if strip_tabs {
                trimmed_nl.trim_start_matches('\t')
            } else {
                trimmed_nl
            };
            if cmp == delim.as_str() {
                active_delim = None;
            }
            continue;
        }

        out.push_str(line);
        if let Some(found) = parse_quoted_heredoc_delim(trimmed_nl) {
            active_delim = Some(found);
        }
    }
    out
}

fn parse_quoted_heredoc_delim(line: &str) -> Option<(String, bool)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'<' && bytes[i + 1] == b'<' && bytes.get(i + 2) != Some(&b'<') {
            let mut j = i + 2;
            let strip_tabs = if bytes.get(j) == Some(&b'-') {
                j += 1;
                true
            } else {
                false
            };
            while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                j += 1;
            }
            if j >= bytes.len() {
                return None;
            }
            let delim = match bytes[j] {
                b'\'' | b'"' => {
                    let quote = bytes[j];
                    j += 1;
                    let start = j;
                    while j < bytes.len() && bytes[j] != quote {
                        j += 1;
                    }
                    if j < bytes.len() && j > start {
                        line[start..j].to_string()
                    } else {
                        String::new()
                    }
                }
                b'\\' => {
                    j += 1;
                    let start = j;
                    while j < bytes.len()
                        && (bytes[j].is_ascii_alphanumeric() || matches!(bytes[j], b'_' | b'-'))
                    {
                        j += 1;
                    }
                    line[start..j].to_string()
                }
                _ => String::new(),
            };
            if !delim.is_empty() {
                return Some((delim, strip_tabs));
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    None
}

#[async_trait]
impl BashHook for SandboxGuardHook {
    async fn pre_bash(&self, command: &str) -> HookDecision {
        let inspected = strip_quoted_heredoc_bodies(command);
        for forbidden in &self.forbidden_paths {
            if inspected.contains(forbidden.as_str()) {
                return HookDecision::Block(format!(
                    "sandbox guard blocked access to protected path `{forbidden}`"
                ));
            }
        }
        HookDecision::Allow
    }
}

fn keep_base_standalone_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?im)^[ \t]*<decision>\s*KEEP_BASE\s*</decision>[ \t]*$")
            .expect("valid standalone keep_base regex")
    })
}

fn keep_base_inline_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<decision>\s*KEEP_BASE\s*</decision>")
            .expect("valid inline keep_base regex")
    })
}

/// Open an isolated sandbox `AgentEngine` (shared by Proposer, Selector, and SkillExtractor)
/// with a fresh session directory, an empty private `better_home_override` (built-in minimal
/// harness), `interactive = false`, and a `SandboxGuardHook` blocking protected paths.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_sandbox_engine(
    session_dir: &Path,
    workdir: &Path,
    home_subdir: &str,
    better_home: &Path,
    run_dir: &Path,
    extra_forbidden: &[PathBuf],
    base_session_cfg: &SessionConfig,
    api_key: Option<SecretString>,
    provider: Box<dyn Provider>,
    max_turns: u64,
    max_cost_usd: Option<f64>,
) -> anyhow::Result<AgentEngine> {
    let norm_sess = normalize_lstat(session_dir);
    if let (Ok(abs_run), Ok(abs_sess)) = (absolutize_lexical(run_dir), absolutize_lexical(&norm_sess))
        && abs_sess.starts_with(&abs_run)
    {
        verify_no_symlink_under_root(&abs_run, &abs_sess)?;
    }
    remove_dir_if_real(&norm_sess)?;
    ensure_dir_no_symlink(&norm_sess)?;

    let isolated_home = norm_sess.join(home_subdir);
    ensure_dir_no_symlink(&isolated_home)?;

    let mut cfg = base_session_cfg.clone();
    cfg.workdir = workdir.to_path_buf();
    cfg.harness_dir = None;
    cfg.better_home_override = Some(isolated_home);
    cfg.interactive = false;
    cfg.max_turns = Some(max_turns);
    cfg.max_cost_usd = max_cost_usd;
    // Prevent `python3` invocations inside the sandbox from writing `__pycache__/*.pyc` files
    // into `context/harness/` (which would fail SurfaceSpec validation).
    cfg.shell_env_policy
        .set
        .entry("PYTHONDONTWRITEBYTECODE".to_string())
        .or_insert_with(|| "1".to_string());

    let guard: Arc<dyn BashHook> = Arc::new(SandboxGuardHook::with_extra_forbidden(
        better_home,
        run_dir,
        extra_forbidden,
    ));
    AgentEngine::open(norm_sess, cfg, api_key, Some(guard), Some(provider))
}

/// Run an isolated Proposer agent session on `sandbox` to diagnose evidence and edit `context/harness/`.
/// Enforces static validation with at most one retry before failing closed (`FellBack`).
#[allow(clippy::too_many_arguments)]
pub async fn run_proposer_stage(
    sandbox: &ProposerSandbox,
    session_dir: &Path,
    better_home: &Path,
    run_dir: &Path,
    parent_tree: &HarnessTree,
    base_session_cfg: &SessionConfig,
    api_key: Option<SecretString>,
    provider: Box<dyn Provider>,
    max_turns: u64,
    max_cost_usd: Option<f64>,
    spec: &SurfaceSpec,
    check_script_syntax: bool,
    cancel: CancellationToken,
) -> anyhow::Result<ProposalOutcome> {
    if cancel.is_cancelled() {
        return Ok(ProposalOutcome::Cancelled { cost_usd: 0.0 });
    }

    let mut engine = open_sandbox_engine(
        session_dir,
        &sandbox.root,
        ".proposer_home",
        better_home,
        run_dir,
        &[],
        base_session_cfg,
        api_key,
        provider,
        max_turns,
        max_cost_usd,
    )?;

    let mut prompt = "Read `MISSION.md` and the evidence under `context/`. Edit ONLY files inside `context/harness/` to address concrete failure modes observed in the rollouts, or reply with `<decision>KEEP_BASE</decision>` if no edit is justified.".to_string();

    let mut last_errors = String::new();
    for attempt in 1..=STAGE_ATTEMPTS {
        let (status, reply) = engine.submit(prompt.clone(), vec![], cancel.clone()).await?;
        let cost_usd = engine.meta.cost_usd;

        if status == RunStatus::Cancelled || cancel.is_cancelled() {
            return Ok(ProposalOutcome::Cancelled { cost_usd });
        }
        if status == RunStatus::StoppedMaxCost {
            return Ok(ProposalOutcome::SkippedBudget { cost_usd });
        }
        if status == RunStatus::Error {
            anyhow::bail!("proposer failed with provider/runtime error: {reply}");
        }
        if !matches!(status, RunStatus::Done | RunStatus::Replied) {
            return Ok(ProposalOutcome::FellBack {
                attempts: attempt,
                cost_usd,
                errors: format!("proposer ended with {status:?}: {reply}"),
            });
        }

        // Standalone `<decision>KEEP_BASE</decision>` on its own line is always honored as an
        // explicit decision. An inline mention inside prose (e.g. "I edited AGENTS.md instead of
        // returning <decision>KEEP_BASE</decision>") is only honored when no valid edits exist.
        if keep_base_standalone_regex().is_match(&reply) {
            return Ok(ProposalOutcome::KeepBase {
                attempts: attempt,
                cost_usd,
                notes: reply,
            });
        }

        match validate_dir(
            &sandbox.harness_dir,
            spec,
            ValidationOptions {
                check_script_syntax,
            },
        ) {
            Ok((candidate_tree, report)) if report.is_valid() => {
                let diff = parent_tree.diff(&candidate_tree);
                if diff.is_empty() {
                    return Ok(ProposalOutcome::KeepBase {
                        attempts: attempt,
                        cost_usd,
                        notes: reply,
                    });
                }
                return Ok(ProposalOutcome::Accepted {
                    tree: candidate_tree,
                    diff,
                    attempts: attempt,
                    cost_usd,
                    notes: reply,
                });
            }
            Ok((_, report)) => {
                if keep_base_inline_regex().is_match(&reply) {
                    return Ok(ProposalOutcome::KeepBase {
                        attempts: attempt,
                        cost_usd,
                        notes: reply,
                    });
                }
                last_errors = report.format_human();
            }
            Err(err) => {
                if keep_base_inline_regex().is_match(&reply) {
                    return Ok(ProposalOutcome::KeepBase {
                        attempts: attempt,
                        cost_usd,
                        notes: reply,
                    });
                }
                last_errors = err.to_string();
            }
        }

        if attempt < STAGE_ATTEMPTS {
            prompt = format!(
                "Your edited `context/harness/` failed static validation:\n\n{last_errors}\n\nFix every error inside `context/harness/` so it complies with SurfaceSpec, or reply with `<decision>KEEP_BASE</decision>`."
            );
        }
    }

    Ok(ProposalOutcome::FellBack {
        attempts: STAGE_ATTEMPTS,
        cost_usd: engine.meta.cost_usd,
        errors: last_errors,
    })
}

/// Shared factory creating fresh `Provider` instances for isolated rollout/proposer/selector sessions.
pub type ProviderFactory = Arc<dyn Fn() -> Box<dyn Provider> + Send + Sync>;
