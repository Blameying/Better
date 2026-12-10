//! Core FreeHand-style agent runtime engine.
//!
//! Strictly separated from any terminal or UI library: all observations leave as
//! `better_protocol::EventEnvelope` messages and all control enters as `ClientCommand`.

pub mod agent;
pub mod bash;
pub mod calltrace;
pub mod compaction;
pub mod config;
pub mod harness_obs;
pub mod hooks;
pub mod meter;
pub mod title;
pub mod tools;
pub mod trajectory;
pub mod transcript;

pub use agent::{AgentEngine, AgentHandle, EventBus, SessionMetrics, TurnCompletion};
pub use config::{CompactionConfig, SessionConfig, ShellEnvInherit, ShellEnvPolicy};
pub use harness_obs::detect_harness_components;
pub use hooks::{
    BashHook, CredentialResolver, EnvCredentialResolver, FileHookEngine, HookDecision, HookRecord,
    NoopHook, PostBashOutcome, PostTurnOutcome, PreBashOutcome,
};
pub use meter::PricingTable;
pub use title::{
    MAX_SESSION_NAME_CHARS, derive_placeholder_title, extract_user_prompts_for_title,
    generate_placeholder_name, generate_session_title, is_human_prompt_for_title,
    sanitize_session_name, strip_injected_context_prefix,
};
pub use tools::{
    AgentIdentity, AgentTool, BudgetReservation, CostBudget, DEFAULT_MAX_PARALLEL_TOOLS,
    ToolExecContext, ToolExecOutput, micro_to_usd, usd_to_micro,
};
pub use trajectory::{
    BLOB_INLINE_THRESHOLD_BYTES, ForkPoint, ReconstructedState, TrajectoryWriter,
    latest_safe_fork_seq, list_fork_points, read_trajectory_records, reconstruct_state_at,
    resolve_payload,
};
pub use transcript::{extract_replay_messages, load_replay_messages};

/// Default minimal system prompt (~200 words, purely descriptive), sourced from `better-harness`.
pub const DEFAULT_SYSTEM_PROMPT: &str = better_harness::DEFAULT_AGENTS_MD;

/// Interactive suffix appended only in interactive REPL sessions.
pub const INTERACTIVE_NOTE: &str = "\nThis is an interactive session with a person. A reply without a tool call ends your turn and is shown to them; their next message continues the session.\n";

/// Atomically write `bytes` to `path` via a unique sibling temp file (`create_new` + `sync_all` +
/// `rename`), rejecting symlinked leaf files or immediate parent directories and cleaning up the
/// temp file on any error.
pub(crate) fn write_atomic_bytes(path: &std::path::Path, bytes: &[u8]) -> anyhow::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    if parent != std::path::Path::new(".") {
        if let Ok(meta) = std::fs::symlink_metadata(parent) {
            if meta.file_type().is_symlink() {
                let is_root_os_link = parent.parent() == Some(std::path::Path::new("/"))
                    && std::fs::metadata(parent).is_ok_and(|m| m.is_dir());
                if !is_root_os_link {
                    anyhow::bail!(
                        "refusing to write through symlink directory: {}",
                        parent.display()
                    );
                }
            } else if !meta.is_dir() {
                anyhow::bail!("parent path is not a directory: {}", parent.display());
            }
        } else {
            std::fs::create_dir_all(parent)?;
        }
    }
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && (meta.file_type().is_symlink() || !meta.is_file())
    {
        anyhow::bail!(
            "refusing to overwrite symlink or non-file: {}",
            path.display()
        );
    }
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("data");
    let tmp = parent.join(format!(".{fname}.{}.tmp", uuid::Uuid::new_v4().simple()));
    let write_res = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .and_then(|mut f| {
            use std::io::Write;
            f.write_all(bytes)?;
            f.sync_all()
        });
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err.into());
    }
    Ok(())
}
