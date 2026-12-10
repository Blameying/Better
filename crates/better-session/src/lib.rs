//! Session persistence, credentials, project trust, git `/undo` snapshots,
//! CLI-only MCP client, and session export.

pub mod auth;
pub mod bundle;
pub mod completion;
pub mod export;
pub mod fs_util;
pub mod goal;
pub mod history;
pub mod isolation;
pub mod mcp;
pub mod recovery;
pub mod schedule;
pub mod slash;
pub mod snapshots;
pub mod store;
pub mod text;

pub use auth::{AuthStore, ServicePreset, service_preset, service_presets};
pub use bundle::{BundleMetrics, EvidenceBundle, SecretRedactor};
pub use completion::{
    CompletionItem, CompletionItemKind, CompletionTrigger, CompletionTriggerKind,
    ExternalCacheLookup, ExternalDirCache, ExternalDirEntry, ExternalQueryPlan,
    ExternalQueryTarget, FILE_INDEX_TTL, MAX_INDEXED_FILES, SkillCatalog, SkillEntry,
    SlashCommandEntry, WorkspaceFileIndex, apply_completion, complete_external_entries,
    complete_external_path, detect_completion_trigger, is_external_path_query,
    plan_external_path_query, sanitize_terminal_text, scan_external_dir,
};
pub use goal::{
    BLOCKED_CONSECUTIVE_THRESHOLD, GoalCommand, GoalState, GoalStatus, GoalSteeringAction,
    GoalStore, GoalTool, MAX_GOAL_TURNS, MAX_OBJECTIVE_CHARS, build_budget_limit_prompt,
    build_continuation_prompt, build_objective_updated_prompt, parse_goal_command,
};
pub use schedule::{
    CronCreateTool, CronDeleteTool, CronFields, CronListTool, CronStore, CronTask,
    DEFAULT_LOOP_INTERVAL, DEFAULT_MAX_AGE_DAYS, LoopCommand, MAX_CRON_JOBS, MAX_CRON_PROMPT_CHARS,
    build_autonomy_tools, cron_to_human, next_cron_run_ms, parse_cron_expression,
    parse_loop_command,
};
pub use export::{
    ExportFormat, export_session, export_session_redacted, export_session_to_file_redacted,
};
pub use history::{append_history_file, load_history_file};
pub use isolation::{
    IsolatedWorkspace, IsolationKind, IsolationOptions, PersistedWorktree, WorkspaceDiff,
    capture_git_diff, capture_git_diff_from_base,
};
pub use mcp::{McpClient, McpServerConfig, McpToolSummary};
pub use recovery::{RecoveryEpisode, RecoveryReport, ToolStep, detect_recovery_episodes};
pub use slash::{
    GoalCommandOutcome, LoopCommandOutcome, ResolvedModelSwitch, execute_goal_command,
    execute_loop_command, parse_rename_command, resolve_model_switch,
};
pub use snapshots::{SnapshotRecord, Snapshots};
pub use store::{ForkSessionOptions, SessionInfo, SessionLock, SessionStore, UserSettings};
pub use text::{
    sanitize_terminal_compact, sanitize_terminal_multiline, sanitize_terminal_single_line,
    truncate_display_width,
};
