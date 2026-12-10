mod composer;
mod headless;
mod markdown;
mod provider_ui;
mod repl;
mod ui_parser;
mod ui_spec;

use better_core::SessionConfig;
use better_evolve::{
    DomainLibrary, EvolveConfig, EvolveEngine, EvolveMode, ExtractConfig, ExtractOutcome,
    SkillExtractor, apply_skill_draft, sanitize_slug,
};
use better_harness::{
    HarnessTree, RenderContext, SurfaceSpec, ValidationOptions, render_system_prompt,
    resolve_harness, validate_dir,
};
use better_protocol::ClientCommand;
use better_providers::ProviderKind;
use better_session::{
    AuthStore, EvidenceBundle, ExportFormat, McpClient, SecretRedactor, SessionStore,
    detect_recovery_episodes, export_session_redacted, export_session_to_file_redacted,
    service_preset, service_presets,
};
use better_team::{
    ClaimOutcome, DEFAULT_MAX_DEPTH, IpcClient, LEADER_AGENT_NAME, Mailbox, MailboxKind,
    ResumeOverrides, SessionBootRequest, SessionOpenMode, TaskBoard, TaskPatch, TaskStatus,
    boot_session_runtime, collect_extra_secrets, validate_slug,
};
use better_tui::TuiLaunchConfig;
use clap::{Args, Parser, Subcommand};
use secrecy::SecretString;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::provider_ui::ProviderSetupOutcome;
use crate::ui_parser::{UiRenderer, sanitize_terminal_multiline, sanitize_terminal_preview};
use crate::ui_spec::{DEFAULT_UI_TOML, UiSpec};

/// Shared session & provider launch options accepted both at top-level (`better ...`) and by `better tui`.
#[derive(Args, Debug, Clone, Default)]
struct SessionLaunchArgs {
    /// Continue the latest session in the current directory.
    #[arg(short = 'c', long = "continue", conflicts_with_all = ["session_id", "session_dir"])]
    continue_last: bool,

    /// Resume a specific session by ID or prefix.
    #[arg(long = "session", conflicts_with_all = ["continue_last", "session_dir"])]
    session_id: Option<String>,

    /// Explicit isolated session directory path (bypasses ~/.better/sessions/).
    #[arg(long = "session-dir", conflicts_with_all = ["session_id", "continue_last"])]
    session_dir: Option<PathBuf>,

    /// Working directory for bash commands and floating shells (defaults to current directory).
    #[arg(short = 'C', long = "workdir")]
    workdir: Option<PathBuf>,

    /// Model name (e.g., deepseek-flash, deepseek-v4-pro, gpt-4.1-mini, claude-sonnet-4-6).
    #[arg(short = 'm', long = "model")]
    model: Option<String>,

    /// Provider protocol or service preset (openai-chat, openai-responses, anthropic, deepseek, openrouter, gemini, ...).
    #[arg(long = "provider")]
    provider: Option<String>,

    /// Override API base URL.
    #[arg(long = "api-base")]
    api_base: Option<String>,

    /// Environment variable holding the API key.
    #[arg(long = "api-key-env")]
    api_key_env: Option<String>,

    /// Reasoning effort (low, medium, high, none).
    #[arg(long = "effort")]
    reasoning_effort: Option<String>,

    /// Maximum turns for this run.
    #[arg(long = "max-turns")]
    max_turns: Option<u64>,

    /// Maximum cost cap in USD.
    #[arg(long = "max-cost")]
    max_cost_usd: Option<f64>,

    /// Path to a constrained Harness file-tree directory (overrides .better/harness and ~/.better/harness).
    #[arg(long = "harness")]
    harness: Option<PathBuf>,

    /// Optional shared team / task-board scope slug (defaults to a session-scoped slug).
    #[arg(long = "team")]
    team: Option<String>,

    /// Allow incoming cross-session IPC messages to inject notifications into this session's inbox automatically (default: false).
    #[arg(long = "ipc-auto-wake")]
    ipc_auto_wake: bool,
}

/// Session selector options accepted by `better export` and `better harness extract`
/// in addition to top-level `SessionLaunchArgs`.
#[derive(Args, Debug, Clone, Default)]
struct SessionSelectArgs {
    /// Target the latest session in the working directory.
    #[arg(short = 'c', long = "continue", conflicts_with_all = ["session_id", "session_dir"])]
    continue_last: bool,

    /// Target a specific session by ID, display name, or prefix.
    #[arg(long = "session", conflicts_with_all = ["continue_last", "session_dir"])]
    session_id: Option<String>,

    /// Explicit session directory path (bypasses ~/.better/sessions/).
    #[arg(long = "session-dir", conflicts_with_all = ["session_id", "continue_last"])]
    session_dir: Option<PathBuf>,
}

#[derive(Parser)]
#[command(
    name = "better",
    version,
    about = "Better — Rust rewrite of FreeHand: a minimal coding agent harness with protocol-isolated, declarative UI."
)]
struct Cli {
    /// Headless prompt: runs once, logs activity to stderr, prints final reply to stdout.
    #[arg(short = 'p', long = "prompt")]
    prompt: Option<String>,

    #[command(flatten)]
    launch: SessionLaunchArgs,

    /// Path to a custom declarative UI TOML/JSON file (defaults to ~/.better/ui.toml).
    #[arg(long = "ui-config", global = true)]
    ui_config: Option<PathBuf>,

    /// Emit structured JSON output (EventEnvelope JSONL in headless `-p` mode, or pretty JSON for supported list subcommands).
    #[arg(long = "json", global = true)]
    json_events: bool,

    /// Run as a pure stdin/stdout JSONL protocol server (CommandEnvelope in, EventEnvelope out).
    #[arg(long = "stdio-protocol")]
    stdio_protocol: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Save an API key for a service preset into ~/.better/auth.json (mode 0600).
    Login {
        /// Service preset (deepseek, openai, anthropic, openrouter, gemini, kimi, zhipu, qwen).
        service: String,
        /// Switch the active default provider/model to this service even if another provider is already configured.
        #[arg(long = "use", alias = "activate")]
        activate: bool,
    },
    /// Configure or list API providers (`better provider` opens interactive setup; `better provider list` lists presets).
    Provider {
        #[command(subcommand)]
        action: Option<ProviderCommand>,
    },
    /// Fetch live models from the active (or `--provider`/`--api-base`) endpoint (use `--presets` for built-in presets).
    Models {
        /// Print built-in service presets instead of querying the provider's live `/models` endpoint.
        #[arg(long = "presets")]
        presets: bool,
        /// Provider protocol or service preset override.
        #[arg(long = "provider")]
        provider: Option<String>,
        /// Override API base URL.
        #[arg(long = "api-base")]
        api_base: Option<String>,
        /// Environment variable holding the API key.
        #[arg(long = "api-key-env")]
        api_key_env: Option<String>,
        /// Active model name to highlight in the output.
        #[arg(short = 'm', long = "model")]
        model: Option<String>,
    },
    /// List stored sessions.
    Sessions {
        /// Maximum number of sessions to list (defaults to 25 in human output, unlimited with `--json`).
        #[arg(long = "limit")]
        limit: Option<usize>,
        /// Filter sessions to a specific working directory.
        #[arg(short = 'C', long = "workdir")]
        workdir: Option<PathBuf>,
    },
    /// Manage declarative UI configuration (~/.better/ui.toml).
    Ui {
        #[command(subcommand)]
        action: UiCommand,
    },
    /// Manage and validate Harness file-tree configurations.
    Harness {
        #[command(subcommand)]
        action: HarnessCommand,
    },
    /// Run controlled outer self-iteration over a task using isolated rollouts and blind selection.
    Evolve {
        /// Task prompt text (mutually exclusive with --task-file).
        #[arg(long = "task", conflicts_with = "task_file")]
        task: Option<String>,
        /// Read the task prompt from a file (mutually exclusive with --task).
        #[arg(long = "task-file", conflicts_with = "task")]
        task_file: Option<PathBuf>,
        /// Domain label scoping the read-only experience library (~/.better/library/<domain>/).
        #[arg(long = "domain", default_value = "default")]
        domain: String,
        /// Scheduling mode: `seq` (sequential refinement) or `agg` (parallel branches).
        #[arg(long = "mode", default_value = "seq")]
        mode: String,
        /// Number of improvement rounds (k >= 1).
        #[arg(long = "rounds", default_value_t = 1)]
        rounds: usize,
        /// Number of baseline replicates per run.
        #[arg(long = "replicates", default_value_t = 1)]
        replicates: usize,
        /// Parallel proposal branches per round in `agg` mode (>= 2).
        #[arg(long = "branches", default_value_t = 2)]
        branches: usize,
        /// Hard total cost cap in USD across all rollouts, proposers, and selection.
        #[arg(long = "max-total-cost", default_value_t = 2.0)]
        max_total_cost_usd: f64,
        /// Max turns per isolated rollout.
        #[arg(long = "rollout-max-turns", default_value_t = 30)]
        rollout_max_turns: u64,
        /// Require a clean Git working tree before isolating rollouts.
        #[arg(long = "require-clean")]
        require_clean: bool,
        /// Directory for checkpoints and run artifacts (pass an existing dir to resume).
        #[arg(long = "run-dir")]
        run_dir: Option<PathBuf>,
        /// Skip external shell/Python script syntax checks during static validation.
        #[arg(long = "no-syntax")]
        no_syntax: bool,
        /// Maximum active library entries (including `requires` closure) injected into proposer context.
        #[arg(long = "library-top-k", default_value_t = 5)]
        library_top_k: usize,
    },
    /// Inspect archived entries in the per-domain read-only experience library.
    Library {
        #[command(subcommand)]
        action: LibraryCommand,
    },
    /// Access configured MCP servers on demand via CLI (never injected into model tool schemas).
    Mcp {
        #[command(subcommand)]
        action: McpCommand,
    },
    /// Export a session transcript to Markdown, HTML, or a standard evidence bundle (`bundle`).
    Export {
        /// Session ID, prefix, or direct session directory path (defaults to latest session in workdir).
        session: Option<String>,
        #[command(flatten)]
        select: SessionSelectArgs,
        #[arg(long = "format", default_value = "md")]
        format: String,
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
    },
    /// Fork an existing session into a new independent session (never modifies workdir files).
    Fork {
        /// Source session ID, prefix, or direct session directory path (defaults to latest session in workdir).
        session: Option<String>,
        #[command(flatten)]
        select: SessionSelectArgs,
        /// Historical trajectory event sequence number to fork from (defaults to latest safe checkpoint).
        #[arg(long = "seq")]
        seq: Option<u64>,
        /// Optional display name for the forked session.
        #[arg(long = "name")]
        name: Option<String>,
        /// Optional model override for the forked session.
        #[arg(short = 'm', long = "model")]
        model: Option<String>,
    },
    /// Inspect or mutate a shared persistent DAG task board (~/.better/teams/<team>/board.json).
    Task {
        #[command(subcommand)]
        action: TaskCommand,
    },
    /// Send or read messages in a shared file-backed team mailbox (~/.better/teams/<team>/inboxes/).
    Msg {
        #[command(subcommand)]
        action: MsgCommand,
    },
    /// Discover, ping, or message live local Better sessions over IPC.
    Peer {
        #[command(subcommand)]
        action: PeerCommand,
    },
    /// Launch the full-screen Lunar Surface TUI (multi-session tree, subagent split panes, floating interactive PTY).
    Tui {
        #[command(flatten)]
        launch: SessionLaunchArgs,
    },
}

#[derive(Subcommand)]
enum ProviderCommand {
    /// Open the interactive Provider setup screen (default when omitted).
    Setup {
        /// Optional service preset to preselect (deepseek, openai, anthropic, ...).
        service: Option<String>,
    },
    /// List built-in service presets, credential status, and active default.
    List,
}

#[derive(Subcommand)]
enum UiCommand {
    /// Write the default declarative ui.toml into ~/.better/ui.toml for customization.
    Init {
        #[arg(long)]
        force: bool,
    },
    /// Print the active UI config file path.
    Path,
}

#[derive(Subcommand)]
enum HarnessCommand {
    /// Initialize a starter Harness file tree (defaults to ~/.better/harness).
    Init {
        /// Target directory (defaults to ~/.better/harness).
        dir: Option<PathBuf>,
        /// Include example skill, script, and hooks.toml.
        #[arg(long)]
        examples: bool,
        /// Overwrite existing files in the target directory.
        #[arg(long)]
        force: bool,
    },
    /// Validate a Harness directory against SurfaceSpec (defaults to active resolved harness).
    Validate {
        /// Optional harness directory to validate explicitly.
        dir: Option<PathBuf>,
        /// Skip external shell/Python script syntax checks.
        #[arg(long = "no-syntax")]
        no_syntax: bool,
    },
    /// Show structured differences and digests between two Harness directories.
    Diff {
        base: PathBuf,
        target: PathBuf,
    },
    /// Inspect the active resolved Harness tree or a specified directory.
    Show {
        /// Optional harness directory to inspect explicitly.
        dir: Option<PathBuf>,
        /// Print the rendered system prompt preview instead of inventory summary.
        #[arg(long)]
        rendered: bool,
    },
    /// Explicitly promote a validated library entry into ~/.better/harness.
    Promote {
        /// Domain name in ~/.better/library/<domain>.
        domain: String,
        /// Entry slug listed by `better library list <domain>`.
        entry: String,
        /// Replace an existing ~/.better/harness directory atomically.
        #[arg(long)]
        force: bool,
    },
    /// Detect failure-to-recovery episodes in a session and extract a reusable skill draft.
    Extract {
        /// Session ID, prefix, or direct session directory path (defaults to latest session in workdir).
        session: Option<String>,
        #[command(flatten)]
        select: SessionSelectArgs,
        /// Target harness scope to diff against and optionally apply to: `project`, `user`, or `dir:<path>`.
        #[arg(long = "target", default_value = "project")]
        target: String,
        /// Directory to stage the validated draft harness and report (defaults to <session_dir>/draft_skills).
        #[arg(short = 'o', long = "out")]
        out: Option<PathBuf>,
        /// Materialize the validated draft into `--target` after explicit human confirmation.
        #[arg(long)]
        apply: bool,
        /// Skip interactive `[y/N]` confirmation prompt when `--apply` is set (required in non-TTY).
        #[arg(long, short = 'y')]
        yes: bool,
        /// Maximum LLM spend in USD for skill draft extraction.
        #[arg(long = "max-cost", default_value_t = 0.5)]
        max_cost: f64,
        /// Maximum turns for the extractor agent.
        #[arg(long = "max-turns", default_value_t = 8)]
        max_turns: u64,
        /// Skip external shell/Python script syntax checks.
        #[arg(long = "no-syntax")]
        no_syntax: bool,
    },
}

#[derive(Subcommand)]
enum LibraryCommand {
    /// List domains or archived harness entries within a domain.
    List {
        /// Optional domain name (omit to list all domains).
        domain: Option<String>,
    },
    /// Show metadata, EXPERIENCE.md, and files for one archived entry.
    Show {
        domain: String,
        entry: String,
    },
    /// Display the compositional experience graph (nodes, scores, status, and edges) for a domain.
    Graph {
        domain: String,
    },
    /// Mark low-SNR or repeatedly zero-effect active entries as deprecated (non-destructive).
    Prune {
        domain: String,
        /// Preview which entries would be deprecated without modifying graph.json.
        #[arg(long = "dry-run")]
        dry_run: bool,
        /// Minimum zero-effect uses (with 0 helped) before pruning an entry (0 disables zero-effect pruning).
        #[arg(long = "max-no-effect", default_value_t = 3)]
        max_no_effect: u64,
    },
}

#[derive(Subcommand)]
enum McpCommand {
    /// List configured MCP servers.
    List,
    /// List tools exposed by a configured MCP server.
    Tools { server: String },
    /// Call a tool on a configured MCP server.
    Call {
        server: String,
        tool: String,
        #[arg(default_value = "{}")]
        arguments_json: String,
    },
}

#[derive(Subcommand)]
enum TaskCommand {
    /// List tasks on a shared DAG task board.
    List {
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
    },
    /// Create a new pending task on a shared DAG task board.
    Create {
        subject: String,
        #[arg(long, default_value = "")]
        description: String,
        #[arg(long = "blocked-by")]
        blocked_by: Vec<u64>,
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
    },
    /// Atomically claim a ready unblocked task.
    Claim {
        id: u64,
        #[arg(long, default_value = LEADER_AGENT_NAME)]
        owner: String,
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
    },
    /// Update a task's status, owner, or completion result.
    Update {
        id: u64,
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        owner: Option<String>,
        #[arg(long)]
        result: Option<String>,
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
    },
    /// Delete a task and remove dangling dependency edges.
    Delete {
        id: u64,
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
    },
}

#[derive(Subcommand)]
enum MsgCommand {
    /// Send a message to an agent's mailbox (`better msg send --team <team> <to> <text>`, or legacy `<team> <to> <text>`).
    Send {
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
        /// `<to> <text>` when using `--team`/default, or legacy `<team> <to> <text>`.
        #[arg(value_name = "ARG", num_args = 2..=3)]
        args: Vec<String>,
        #[arg(long, default_value = LEADER_AGENT_NAME)]
        from: String,
    },
    /// Inspect messages in an agent's mailbox (`better msg inbox --team <team> <agent>`, or legacy `<team> <agent>`).
    Inbox {
        /// Shared team slug (alias `--scope`; falls back to global `--team`, `BETTER_TEAM`, or `"default"`).
        #[arg(long = "team", alias = "scope")]
        team: Option<String>,
        /// `<agent>` when using `--team`/default, or legacy `<team> <agent>`.
        #[arg(value_name = "ARG", num_args = 1..=2)]
        args: Vec<String>,
        /// Show only unread messages (without marking them read).
        #[arg(long)]
        unread: bool,
    },
}

#[derive(Subcommand)]
enum PeerCommand {
    /// List live local Better sessions registered for IPC.
    List,
    /// Send an authenticated IPC ping to a live session.
    Ping {
        session_id: String,
        #[arg(long, default_value = LEADER_AGENT_NAME)]
        from: String,
    },
    /// Send an authenticated IPC message to a live session.
    Send {
        session_id: String,
        text: String,
        #[arg(long, default_value = LEADER_AGENT_NAME)]
        from: String,
    },
}

#[tokio::main]
async fn main() {
    let code = match real_main().await {
        Ok(c) => c,
        Err(err) => {
            eprintln!("error: {err:#}");
            1
        }
    };
    std::process::exit(code);
}

#[derive(Debug, Clone, Default)]
struct CliOverrides {
    workdir: Option<PathBuf>,
    harness: Option<PathBuf>,
    session_dir: Option<PathBuf>,
    continue_last: bool,
    session_id: Option<String>,
    team: Option<String>,
    ipc_auto_wake: bool,
    provider: Option<String>,
    model: Option<String>,
    api_base: Option<String>,
    api_key_env: Option<String>,
    reasoning_effort: Option<String>,
    max_turns: Option<u64>,
    max_cost_usd: Option<f64>,
    ui_config: Option<PathBuf>,
    json_output: bool,
}

impl CliOverrides {
    #[cfg(test)]
    fn from_launch(launch: &SessionLaunchArgs, ui_config: Option<PathBuf>) -> Self {
        Self::from_launch_with_json(launch, ui_config, false)
    }

    fn from_launch_with_json(
        launch: &SessionLaunchArgs,
        ui_config: Option<PathBuf>,
        json_output: bool,
    ) -> Self {
        Self {
            workdir: launch.workdir.clone(),
            harness: launch.harness.clone(),
            session_dir: launch.session_dir.clone(),
            continue_last: launch.continue_last,
            session_id: launch.session_id.clone(),
            team: launch.team.clone(),
            ipc_auto_wake: launch.ipc_auto_wake,
            provider: launch.provider.clone(),
            model: launch.model.clone(),
            api_base: launch.api_base.clone(),
            api_key_env: launch.api_key_env.clone(),
            reasoning_effort: launch.reasoning_effort.clone(),
            max_turns: launch.max_turns,
            max_cost_usd: launch.max_cost_usd,
            ui_config,
            json_output,
        }
    }

    fn merge_launch(&self, sub: SessionLaunchArgs) -> Self {
        let provider_changed = matches!(
            (self.provider.as_deref(), sub.provider.as_deref()),
            (Some(top), Some(sub_p)) if top != sub_p
        );
        Self {
            workdir: sub.workdir.or_else(|| self.workdir.clone()),
            harness: sub.harness.or_else(|| self.harness.clone()),
            session_dir: sub.session_dir.or_else(|| self.session_dir.clone()),
            continue_last: sub.continue_last || self.continue_last,
            session_id: sub.session_id.or_else(|| self.session_id.clone()),
            team: sub.team.or_else(|| self.team.clone()),
            ipc_auto_wake: sub.ipc_auto_wake || self.ipc_auto_wake,
            provider: sub.provider.or_else(|| self.provider.clone()),
            model: sub.model.or_else(|| {
                if provider_changed {
                    None
                } else {
                    self.model.clone()
                }
            }),
            api_base: sub.api_base.or_else(|| {
                if provider_changed {
                    None
                } else {
                    self.api_base.clone()
                }
            }),
            api_key_env: sub.api_key_env.or_else(|| {
                if provider_changed {
                    None
                } else {
                    self.api_key_env.clone()
                }
            }),
            reasoning_effort: sub
                .reasoning_effort
                .or_else(|| self.reasoning_effort.clone()),
            max_turns: sub.max_turns.or(self.max_turns),
            max_cost_usd: sub.max_cost_usd.or(self.max_cost_usd),
            ui_config: self.ui_config.clone(),
            json_output: self.json_output,
        }
    }

    fn merge_session_select(&self, select: &SessionSelectArgs) -> anyhow::Result<Self> {
        let mut merged = self.clone();
        if select.continue_last {
            if merged.session_id.is_some() || merged.session_dir.is_some() {
                anyhow::bail!(
                    "`--continue`, `--session`, and `--session-dir` are mutually exclusive"
                );
            }
            merged.continue_last = true;
        }
        if let Some(ref sid) = select.session_id {
            if merged.continue_last || merged.session_dir.is_some() {
                anyhow::bail!(
                    "`--continue`, `--session`, and `--session-dir` are mutually exclusive"
                );
            }
            if let Some(ref prev) = merged.session_id
                && prev != sid
            {
                anyhow::bail!("conflicting `--session` values: `{prev}` vs `{sid}`");
            }
            merged.session_id = Some(sid.clone());
        }
        if let Some(ref sdir) = select.session_dir {
            if merged.continue_last || merged.session_id.is_some() {
                anyhow::bail!(
                    "`--continue`, `--session`, and `--session-dir` are mutually exclusive"
                );
            }
            if let Some(ref prev) = merged.session_dir
                && prev != sdir
            {
                anyhow::bail!(
                    "conflicting `--session-dir` values: `{}` vs `{}`",
                    prev.display(),
                    sdir.display()
                );
            }
            merged.session_dir = Some(sdir.clone());
        }
        Ok(merged)
    }
}

fn subcommand_label(sub: &Commands) -> &'static str {
    match sub {
        Commands::Login { .. } => "login",
        Commands::Provider { action } => match action {
            Some(ProviderCommand::List) => "provider list",
            Some(ProviderCommand::Setup { .. }) | None => "provider",
        },
        Commands::Models { .. } => "models",
        Commands::Sessions { .. } => "sessions",
        Commands::Ui { action } => match action {
            UiCommand::Init { .. } => "ui init",
            UiCommand::Path => "ui path",
        },
        Commands::Harness { action } => match action {
            HarnessCommand::Init { .. } => "harness init",
            HarnessCommand::Validate { .. } => "harness validate",
            HarnessCommand::Diff { .. } => "harness diff",
            HarnessCommand::Show { .. } => "harness show",
            HarnessCommand::Promote { .. } => "harness promote",
            HarnessCommand::Extract { .. } => "harness extract",
        },
        Commands::Evolve { .. } => "evolve",
        Commands::Library { action } => match action {
            LibraryCommand::List { .. } => "library list",
            LibraryCommand::Show { .. } => "library show",
            LibraryCommand::Graph { .. } => "library graph",
            LibraryCommand::Prune { .. } => "library prune",
        },
        Commands::Mcp { action } => match action {
            McpCommand::List => "mcp list",
            McpCommand::Tools { .. } => "mcp tools",
            McpCommand::Call { .. } => "mcp call",
        },
        Commands::Export { .. } => "export",
        Commands::Fork { .. } => "fork",
        Commands::Task { action } => match action {
            TaskCommand::List { .. } => "task list",
            TaskCommand::Create { .. } => "task create",
            TaskCommand::Claim { .. } => "task claim",
            TaskCommand::Update { .. } => "task update",
            TaskCommand::Delete { .. } => "task delete",
        },
        Commands::Msg { action } => match action {
            MsgCommand::Send { .. } => "msg send",
            MsgCommand::Inbox { .. } => "msg inbox",
        },
        Commands::Peer { action } => match action {
            PeerCommand::List => "peer list",
            PeerCommand::Ping { .. } => "peer ping",
            PeerCommand::Send { .. } => "peer send",
        },
        Commands::Tui { .. } => "tui",
    }
}

fn subcommand_supports_json(sub: &Commands) -> bool {
    matches!(
        sub,
        Commands::Models { .. }
            | Commands::Sessions { .. }
            | Commands::Provider {
                action: Some(ProviderCommand::List),
            }
            | Commands::Peer {
                action: PeerCommand::List,
            }
            | Commands::Task {
                action: TaskCommand::List { .. },
            }
            | Commands::Msg {
                action: MsgCommand::Inbox { .. },
            }
            | Commands::Mcp {
                action: McpCommand::List,
            }
            | Commands::Fork { .. }
    )
}

fn subcommand_supports_ui_config(sub: &Commands) -> bool {
    matches!(
        sub,
        Commands::Provider {
            action: None | Some(ProviderCommand::Setup { .. }),
        } | Commands::Ui { .. }
    )
}

/// Fail closed when global top-level flags are combined with incompatible subcommands or modes
/// instead of silently swallowing them.
fn validate_cli_global_flags(cli: &Cli) -> anyhow::Result<()> {
    if let Some(ref sub) = cli.command {
        let name = subcommand_label(sub);
        if cli.prompt.is_some() {
            anyhow::bail!("`-p/--prompt` cannot be combined with subcommand `{name}`");
        }
        if cli.stdio_protocol {
            anyhow::bail!("`--stdio-protocol` cannot be combined with subcommand `{name}`");
        }
        if cli.json_events && !subcommand_supports_json(sub) {
            anyhow::bail!("`--json` is not supported by subcommand `{name}`");
        }
        if cli.ui_config.is_some() && !subcommand_supports_ui_config(sub) {
            anyhow::bail!("`--ui-config` is not supported by subcommand `{name}`");
        }

        let launch = &cli.launch;
        let supports_session_select = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Export { .. }
                | Commands::Fork { .. }
                | Commands::Harness {
                    action: HarnessCommand::Extract { .. },
                }
        );
        if !supports_session_select {
            if launch.continue_last {
                anyhow::bail!("`-c/--continue` is not supported by subcommand `{name}`");
            }
            if launch.session_id.is_some() {
                anyhow::bail!("`--session` is not supported by subcommand `{name}`");
            }
            if launch.session_dir.is_some() {
                anyhow::bail!("`--session-dir` is not supported by subcommand `{name}`");
            }
        }

        let supports_workdir = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Sessions { .. }
                | Commands::Export { .. }
                | Commands::Fork { .. }
                | Commands::Harness {
                    action: HarnessCommand::Validate { .. }
                        | HarnessCommand::Show { .. }
                        | HarnessCommand::Extract { .. },
                }
                | Commands::Evolve { .. }
        );
        if launch.workdir.is_some() && !supports_workdir {
            anyhow::bail!("`-C/--workdir` is not supported by subcommand `{name}`");
        }

        let supports_provider_only = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Provider {
                    action: None | Some(ProviderCommand::Setup { .. }),
                }
                | Commands::Models { presets: false, .. }
                | Commands::Harness {
                    action: HarnessCommand::Extract { .. },
                }
                | Commands::Evolve { .. }
        );
        if launch.provider.is_some() && !supports_provider_only {
            anyhow::bail!("`--provider` is not supported by subcommand `{name}`");
        }

        let supports_model_and_base = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Models { presets: false, .. }
                | Commands::Harness {
                    action: HarnessCommand::Extract { .. },
                }
                | Commands::Evolve { .. }
        );
        let supports_model = supports_model_and_base || matches!(sub, Commands::Fork { .. });
        if launch.model.is_some() && !supports_model {
            anyhow::bail!("`-m/--model` is not supported by subcommand `{name}`");
        }
        if launch.api_base.is_some() && !supports_model_and_base {
            anyhow::bail!("`--api-base` is not supported by subcommand `{name}`");
        }

        let supports_api_key_env = supports_model_and_base
            || matches!(
                sub,
                Commands::Task { .. }
                    | Commands::Msg { .. }
                    | Commands::Peer { .. }
                    | Commands::Export { .. }
            );
        if launch.api_key_env.is_some() && !supports_api_key_env {
            anyhow::bail!("`--api-key-env` is not supported by subcommand `{name}`");
        }

        let supports_effort = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Harness {
                    action: HarnessCommand::Extract { .. },
                }
                | Commands::Evolve { .. }
        );
        if launch.reasoning_effort.is_some() && !supports_effort {
            anyhow::bail!("`--effort` is not supported by subcommand `{name}`");
        }

        if launch.max_turns.is_some() && !matches!(sub, Commands::Tui { .. }) {
            anyhow::bail!("`--max-turns` is not supported by subcommand `{name}`");
        }
        if launch.max_cost_usd.is_some()
            && !matches!(sub, Commands::Tui { .. } | Commands::Evolve { .. })
        {
            anyhow::bail!("`--max-cost` is not supported by subcommand `{name}`");
        }

        let supports_harness = matches!(
            sub,
            Commands::Tui { .. }
                | Commands::Harness {
                    action: HarnessCommand::Validate { .. } | HarnessCommand::Show { .. },
                }
                | Commands::Evolve { .. }
        );
        if launch.harness.is_some() && !supports_harness {
            anyhow::bail!("`--harness` is not supported by subcommand `{name}`");
        }

        let supports_team = matches!(
            sub,
            Commands::Tui { .. } | Commands::Task { .. } | Commands::Msg { .. }
        );
        if launch.team.is_some() && !supports_team {
            anyhow::bail!("`--team` is not supported by subcommand `{name}`");
        }

        if launch.ipc_auto_wake && !matches!(sub, Commands::Tui { .. }) {
            anyhow::bail!("`--ipc-auto-wake` is not supported by subcommand `{name}`");
        }

        if let Commands::Models {
            presets: true,
            provider,
            api_base,
            api_key_env,
            model,
        } = sub
            && (provider.is_some()
                || api_base.is_some()
                || api_key_env.is_some()
                || model.is_some())
        {
            anyhow::bail!(
                "`--presets` cannot be combined with `--provider`, `--api-base`, `--api-key-env`, or `-m/--model`"
            );
        }

        // Reject conflicting values specified at both top-level and subcommand level so top-level
        // flags are never silently shadowed.
        match sub {
            Commands::Sessions { workdir, .. } => {
                if let (Some(top), Some(sub_wd)) = (launch.workdir.as_ref(), workdir.as_ref())
                    && top != sub_wd
                {
                    anyhow::bail!(
                        "conflicting `-C/--workdir` values: `{}` vs `{}`",
                        top.display(),
                        sub_wd.display()
                    );
                }
            }
            Commands::Models {
                provider,
                api_base,
                api_key_env,
                model,
                ..
            } => {
                if let (Some(a), Some(b)) = (launch.provider.as_deref(), provider.as_deref())
                    && a != b
                {
                    anyhow::bail!("conflicting `--provider` values: `{a}` vs `{b}`");
                }
                if let (Some(a), Some(b)) = (launch.api_base.as_deref(), api_base.as_deref())
                    && a != b
                {
                    anyhow::bail!("conflicting `--api-base` values: `{a}` vs `{b}`");
                }
                if let (Some(a), Some(b)) = (launch.api_key_env.as_deref(), api_key_env.as_deref())
                    && a != b
                {
                    anyhow::bail!("conflicting `--api-key-env` values: `{a}` vs `{b}`");
                }
                if let (Some(a), Some(b)) = (launch.model.as_deref(), model.as_deref())
                    && a != b
                {
                    anyhow::bail!("conflicting `-m/--model` values: `{a}` vs `{b}`");
                }
            }
            Commands::Provider {
                action: Some(ProviderCommand::Setup { service }),
            } => {
                if let (Some(a), Some(b)) = (launch.provider.as_deref(), service.as_deref())
                    && a != b
                {
                    anyhow::bail!(
                        "conflicting provider selection: `--provider {a}` vs positional `{b}`"
                    );
                }
            }
            Commands::Harness {
                action: HarnessCommand::Validate { dir, .. } | HarnessCommand::Show { dir, .. },
            } => {
                if let (Some(a), Some(b)) = (launch.harness.as_ref(), dir.as_ref())
                    && a != b
                {
                    anyhow::bail!(
                        "conflicting harness paths: `--harness {}` vs positional `{}`",
                        a.display(),
                        b.display()
                    );
                }
            }
            Commands::Fork { model, .. } => {
                if let (Some(a), Some(b)) = (launch.model.as_deref(), model.as_deref())
                    && a != b
                {
                    anyhow::bail!("conflicting `-m/--model` values: `{a}` vs `{b}`");
                }
            }
            Commands::Tui { launch: sub_launch } => {
                if let (Some(a), Some(b)) = (
                    launch.session_id.as_deref(),
                    sub_launch.session_id.as_deref(),
                ) && a != b
                {
                    anyhow::bail!("conflicting `--session` values: `{a}` vs `{b}`");
                }
                if let (Some(a), Some(b)) = (
                    launch.session_dir.as_ref(),
                    sub_launch.session_dir.as_ref(),
                ) && a != b
                {
                    anyhow::bail!(
                        "conflicting `--session-dir` values: `{}` vs `{}`",
                        a.display(),
                        b.display()
                    );
                }
            }
            _ => {}
        }
    } else {
        if cli.stdio_protocol && cli.prompt.is_some() {
            anyhow::bail!("`--stdio-protocol` cannot be combined with `-p/--prompt`");
        }
        if cli.stdio_protocol && cli.json_events {
            anyhow::bail!(
                "`--json` cannot be combined with `--stdio-protocol` (protocol mode already speaks JSONL)"
            );
        }
        if cli.json_events && cli.prompt.is_none() {
            anyhow::bail!(
                "`--json` requires `-p/--prompt` (headless mode) or a supported subcommand (`models`, `sessions`, `provider list`, `peer list`, `task list`, `msg inbox`, `mcp list`, `fork`)"
            );
        }
        if cli.ui_config.is_some()
            && (cli.stdio_protocol || (cli.prompt.is_some() && cli.json_events))
        {
            anyhow::bail!(
                "`--ui-config` is not used in `--stdio-protocol` or headless `--json` mode"
            );
        }
    }
    Ok(())
}

fn resolve_cli_team(
    flag_team: Option<&str>,
    global_team: Option<&str>,
) -> anyhow::Result<String> {
    match (flag_team, global_team) {
        (Some(f_raw), Some(g_raw)) => {
            let f = f_raw.trim();
            let g = g_raw.trim();
            validate_slug(f)?;
            validate_slug(g)?;
            if f != g {
                anyhow::bail!("conflicting `--team` values: `{g}` vs `{f}`");
            }
            return Ok(f.to_string());
        }
        (Some(raw), None) | (None, Some(raw)) => {
            let trimmed = raw.trim();
            validate_slug(trimmed)?;
            return Ok(trimmed.to_string());
        }
        (None, None) => {}
    }
    if let Ok(env_val) = std::env::var("BETTER_TEAM") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            validate_slug(trimmed)?;
            return Ok(trimmed.to_string());
        }
    }
    Ok("default".to_string())
}

fn parse_msg_send_args(
    team_flag: Option<&str>,
    global_team: Option<&str>,
    args: &[String],
) -> anyhow::Result<(String, String, String)> {
    match args {
        [to, text] => Ok((
            resolve_cli_team(team_flag, global_team)?,
            to.clone(),
            text.clone(),
        )),
        [team, to, text] => {
            if team_flag.is_some() || global_team.is_some() {
                anyhow::bail!(
                    "cannot specify both `--team` and a positional `<team>` in `better msg send`"
                );
            }
            if std::env::var("BETTER_TEAM")
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
            {
                anyhow::bail!(
                    "cannot use legacy positional `<team>` in `better msg send` while `BETTER_TEAM` is set; quote `<text>` or pass `--team <team>`"
                );
            }
            let trimmed_team = team.trim();
            validate_slug(trimmed_team)?;
            Ok((trimmed_team.to_string(), to.clone(), text.clone()))
        }
        _ => anyhow::bail!(
            "usage: `better msg send [--team <team>] <to> <text>` (or legacy `<team> <to> <text>`)"
        ),
    }
}

fn parse_msg_inbox_args(
    team_flag: Option<&str>,
    global_team: Option<&str>,
    args: &[String],
) -> anyhow::Result<(String, String)> {
    match args {
        [agent] => Ok((resolve_cli_team(team_flag, global_team)?, agent.clone())),
        [team, agent] => {
            if team_flag.is_some() || global_team.is_some() {
                anyhow::bail!(
                    "cannot specify both `--team` and a positional `<team>` in `better msg inbox`"
                );
            }
            if std::env::var("BETTER_TEAM")
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
            {
                anyhow::bail!(
                    "cannot use legacy positional `<team>` in `better msg inbox` while `BETTER_TEAM` is set; pass `--team <team>`"
                );
            }
            let trimmed_team = team.trim();
            validate_slug(trimmed_team)?;
            Ok((trimmed_team.to_string(), agent.clone()))
        }
        _ => anyhow::bail!(
            "usage: `better msg inbox [--team <team>] <agent>` (or legacy `<team> <agent>`)"
        ),
    }
}

/// Save credentials for `preset` into `auth.json` without blindly clobbering the user's chosen
/// model or already-configured active provider (unless `activate == true` or no usable provider
/// config exists yet).
fn save_login_credentials(
    store: &SessionStore,
    auth: &AuthStore,
    preset: &better_session::ServicePreset,
    key: SecretString,
    activate: bool,
) -> anyhow::Result<String> {
    let had_config = store.settings_path().is_file();
    let current = store.load_settings()?;
    let active_was_usable = had_config
        && (provider_ui::is_loopback_base(&current.api_base)
            || auth.resolve_key(&current.api_key_env).is_some());

    auth.save_key(preset.api_key_env, &key)?;

    let same_endpoint = current.provider == preset.provider
        && current.api_key_env == preset.api_key_env
        && current.api_base.trim_end_matches('/') == preset.api_base.trim_end_matches('/');

    if had_config && same_endpoint {
        // Preserve the user's already-chosen model for this provider endpoint.
        if !active_was_usable {
            let settings = store.update_settings(|s| {
                s.provider = preset.provider;
                s.api_base = preset.api_base.to_string();
                s.api_key_env = preset.api_key_env.to_string();
                s.model = current.model.clone();
            })?;
            return Ok(format!(
                "Saved credentials for {} (kept active model: {} via {}).",
                preset.label,
                settings.model,
                settings.provider.as_str()
            ));
        }
        Ok(format!(
            "Saved credentials for {} (kept active model: {} via {}).",
            preset.label,
            current.model,
            current.provider.as_str()
        ))
    } else if !active_was_usable {
        let settings = store.update_settings(|s| {
            s.provider = preset.provider;
            s.api_base = preset.api_base.to_string();
            s.api_key_env = preset.api_key_env.to_string();
            s.model = preset.default_model.to_string();
        })?;
        Ok(format!(
            "Saved credentials for {} and set default model to {} ({}).",
            preset.label,
            settings.model,
            settings.provider.as_str()
        ))
    } else if activate {
        let settings = store.update_settings(|s| {
            s.provider = preset.provider;
            s.api_base = preset.api_base.to_string();
            s.api_key_env = preset.api_key_env.to_string();
            s.model = preset.default_model.to_string();
        })?;
        Ok(format!(
            "Saved credentials for {} and switched default to {} ({}).",
            preset.label,
            settings.model,
            settings.provider.as_str()
        ))
    } else {
        Ok(format!(
            "Saved credentials for {} in auth.json (kept active default: {} via {}; pass --use or run `better provider` to switch).",
            preset.label,
            current.model,
            current.provider.as_str()
        ))
    }
}

fn print_provider_presets(
    store: &SessionStore,
    auth: &AuthStore,
    json_output: bool,
) -> anyhow::Result<()> {
    let settings = store.load_settings()?;
    let saved = store.settings_path().is_file();
    let active_loopback = provider_ui::is_loopback_base(&settings.api_base);
    let active_configured = active_loopback || auth.resolve_key(&settings.api_key_env).is_some();
    let configured = auth.configured_env_names(service_presets().iter().map(|p| p.api_key_env));
    if json_output {
        let presets_json: Vec<serde_json::Value> = service_presets()
            .iter()
            .map(|p| {
                serde_json::json!({
                    "id": p.id,
                    "label": p.label,
                    "provider": p.provider.as_str(),
                    "api_base": p.api_base,
                    "api_key_env": p.api_key_env,
                    "default_model": p.default_model,
                    "configured": configured.contains(p.api_key_env),
                })
            })
            .collect();
        let payload = serde_json::json!({
            "active": {
                "model": settings.model,
                "provider": settings.provider.as_str(),
                "api_base": settings.api_base,
                "api_key_env": settings.api_key_env,
                "configured": active_configured,
                "saved": saved,
            },
            "presets": presets_json,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }
    let active_status = if active_loopback {
        "local"
    } else if active_configured {
        "configured"
    } else {
        "not set"
    };
    println!(
        "Active default: {} via {} ({}, env={} [{}])\n",
        settings.model,
        settings.provider.as_str(),
        settings.api_base,
        settings.api_key_env,
        active_status,
    );
    println!("Built-in service presets:");
    for p in service_presets() {
        let mark = if configured.contains(p.api_key_env) {
            "configured"
        } else {
            "not set"
        };
        println!(
            "  {:<12} {:<26} default={:<20} env={:<20} [{}]",
            p.id, p.label, p.default_model, p.api_key_env, mark
        );
    }
    Ok(())
}

fn build_session_config(
    settings: &better_session::UserSettings,
    overrides: &CliOverrides,
    workdir: PathBuf,
    better_home: PathBuf,
) -> anyhow::Result<SessionConfig> {
    let mut cfg = SessionConfig {
        model: settings.model.clone(),
        provider: settings.provider,
        api_base: settings.api_base.clone(),
        api_key_env: settings.api_key_env.clone(),
        reasoning_effort: settings.reasoning_effort.clone(),
        workdir,
        bash_timeout_s: settings.bash_timeout_s,
        max_turns: settings.max_turns,
        max_cost_usd: settings.max_cost_usd,
        ..SessionConfig::default()
    };
    cfg.compaction.enabled = settings.compaction_enabled;

    if let Some(p) = &overrides.provider {
        if let Some(preset) = service_preset(p) {
            cfg.provider = preset.provider;
            cfg.api_base = preset.api_base.to_string();
            cfg.api_key_env = preset.api_key_env.to_string();
            if overrides.model.is_none() {
                cfg.model = preset.default_model.to_string();
            }
        } else if let Some(kind) = ProviderKind::parse(p) {
            cfg.provider = kind;
            cfg.api_base = kind.default_api_base().to_string();
            cfg.api_key_env = kind.default_api_key_env().to_string();
        } else {
            anyhow::bail!("unknown provider or preset: {p}");
        }
    }
    if let Some(m) = &overrides.model {
        cfg.model = m.clone();
    }
    if let Some(base) = &overrides.api_base {
        let switched_to_loopback = provider_ui::is_loopback_base(base)
            && !provider_ui::is_loopback_base(&cfg.api_base);
        cfg.api_base = base.clone();
        if switched_to_loopback && overrides.api_key_env.is_none() {
            // Do not leak a cloud provider's default API key to a local loopback endpoint.
            cfg.api_key_env.clear();
        }
    }
    if let Some(env_name) = &overrides.api_key_env {
        cfg.api_key_env = env_name.clone();
    }
    if let Some(eff) = &overrides.reasoning_effort {
        cfg.reasoning_effort = if eff == "none" || eff == "off" {
            None
        } else {
            Some(eff.clone())
        };
    }
    if let Some(mt) = overrides.max_turns {
        cfg.max_turns = Some(mt);
    }
    if let Some(mc) = overrides.max_cost_usd {
        cfg.max_cost_usd = Some(mc);
    }
    if let Some(h) = &overrides.harness {
        cfg.harness_dir = Some(h.clone());
    }
    cfg.better_home_override = Some(better_home);
    Ok(cfg)
}

async fn real_main() -> anyhow::Result<i32> {
    let cli = Cli::parse();
    validate_cli_global_flags(&cli)?;
    let store = SessionStore::new(SessionStore::default_home());
    let auth = AuthStore::new(&store.home);
    let overrides = CliOverrides::from_launch_with_json(
        &cli.launch,
        cli.ui_config.clone(),
        cli.json_events,
    );

    if let Some(sub) = cli.command {
        return handle_subcommand(sub, &store, &auth, &overrides).await;
    }

    let settings = store.load_settings()?;
    let raw_workdir = cli
        .launch
        .workdir
        .clone()
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let workdir = if raw_workdir.is_absolute() {
        raw_workdir
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(&raw_workdir))
            .unwrap_or(raw_workdir)
    };

    let mut cfg = build_session_config(&settings, &overrides, workdir.clone(), store.home.clone())?;

    let inherited_depth = parse_agent_depth(std::env::var("BETTER_AGENT_DEPTH").ok().as_deref());
    cfg.agent_depth = inherited_depth;

    // Validate explicit `--team` / `BETTER_TEAM` BEFORE creating any new session directory.
    let explicit_team = cli.launch.team.clone().or_else(|| {
        std::env::var("BETTER_TEAM")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    });
    if let Some(ref raw_team) = explicit_team {
        validate_slug(raw_team)?;
    }

    let interactive = cli.prompt.is_none() && !cli.stdio_protocol;
    cfg.interactive = interactive;

    let ui_path = cli
        .ui_config
        .clone()
        .unwrap_or_else(|| store.ui_config_path(&settings));
    let ui_spec = if cli.stdio_protocol || (cli.prompt.is_some() && cli.json_events) {
        UiSpec::default()
    } else {
        UiSpec::load_explicit_or_default(cli.ui_config.as_deref(), &store.ui_config_path(&settings))?
    };

    // Force into the interactive Provider setup screen whenever no provider is configured yet
    // or the selected provider is missing its API key.
    let cli_provider_explicit = cli.launch.provider.is_some() || cli.launch.api_base.is_some();
    let mut skip_initial_banner = false;
    let mut settings = settings;
    if interactive && provider_ui::needs_provider_setup(&store, &auth, &cfg, cli_provider_explicit) {
        let is_tty = std::io::stdout().is_terminal();
        let setup_renderer = UiRenderer::new(ui_spec.clone(), is_tty);
        let outcome = tokio::task::block_in_place(|| {
            provider_ui::run_provider_setup(
                &store,
                &auth,
                &setup_renderer,
                true,
                true,
                cli.launch.provider.as_deref(),
            )
        })?;
        match outcome {
            ProviderSetupOutcome::Configured(chosen) => {
                if let Ok(reloaded) = store.load_settings() {
                    settings = reloaded;
                }
                cfg.provider = chosen.provider;
                cfg.api_base = chosen.api_base;
                cfg.api_key_env = chosen.api_key_env;
                cfg.model = chosen.model.clone();
                if chosen.context_window.is_some() {
                    cfg.context_window = chosen.context_window;
                }
                skip_initial_banner = true;
                let msg = setup_renderer.render_message(
                    "system_info",
                    format!(
                        "Configured {} · {} (saved to {})",
                        chosen.label,
                        chosen.model,
                        store.settings_path().display()
                    ),
                );
                let _ = std::io::stdout().write_all(msg.as_bytes());
                let _ = std::io::stdout().write_all(b"\n");
                let _ = std::io::stdout().flush();
            }
            ProviderSetupOutcome::Cancelled => {
                return Ok(0);
            }
        }
    }

    let interactive_repl = !cli.stdio_protocol && cli.prompt.is_none();
    let resume_overrides = build_resume_overrides(&overrides, &cfg);
    let booted = boot_session_runtime(SessionBootRequest {
        store: &store,
        auth: &auth,
        settings: &settings,
        base_cfg: cfg,
        workdir,
        interactive,
        enable_autonomy: interactive_repl || cli.stdio_protocol,
        open_mode: SessionOpenMode::Resolve {
            continue_last: cli.launch.continue_last,
            session_id: cli.launch.session_id.clone(),
            session_dir: cli.launch.session_dir.clone(),
        },
        initial_display_name: None,
        explicit_team,
        ipc_auto_wake: cli.launch.ipc_auto_wake,
        inherited_depth,
        resume_overrides,
        provider_factory: None,
        ipc_client: None,
        start_ipc: true,
    })
    .await?;

    if let Some(ref warn) = booted.ipc_warn
        && !cli.stdio_protocol
        && !cli.json_events
    {
        eprintln!("warning: {warn}");
    }

    let spawned = booted.spawn();
    let _lock = spawned.lock;
    let session = spawned.session;
    let handle = spawned.handle;
    let shutdown_session = session.clone();
    let mut worker_opt = Some(spawned.worker);
    let team_runtime = spawned.team_runtime;
    let ipc_server = spawned.ipc_server;
    let actual_session_dir = spawned.session_dir;
    let actual_workdir = spawned.workdir;
    let actual_model = spawned.model;
    let actual_provider = spawned.provider;
    let actual_display_name = spawned.display_name;

    let run_res = if cli.stdio_protocol {
        headless::run_stdio_protocol(session, &mut worker_opt).await
    } else if let Some(prompt) = cli.prompt {
        session.attention().set_viewing_latest(true);
        let expanded_prompt = session.skill_catalog().expand_skill_references(&prompt);
        headless::run_headless(
            handle,
            expanded_prompt,
            ui_spec,
            cli.json_events,
            Some(Arc::clone(&team_runtime)),
        )
        .await
    } else {
        repl::run_repl(
            session,
            &store,
            &auth,
            &actual_session_dir,
            &actual_workdir,
            actual_model,
            actual_provider,
            actual_display_name,
            ui_spec,
            ui_path,
            skip_initial_banner,
            ipc_server.as_ref(),
        )
        .await
    };

    // Unconditionally cancel active turn on error, shut down the agent actor, subagents,
    // teammates, and IPC server BEFORE returning to `main()`'s `std::process::exit(code)`.
    if run_res.is_err() {
        let _ = shutdown_session.cancel_lead().await;
    }
    let _ = shutdown_session.send(ClientCommand::Shutdown).await;
    drop(shutdown_session);
    team_runtime.shutdown(Duration::from_secs(3)).await;
    if let Some(srv) = ipc_server {
        srv.shutdown().await;
    }
    let _ = store.touch_session(&actual_session_dir);
    if let Some(worker) = worker_opt.take() {
        let abort_handle = worker.abort_handle();
        if tokio::time::timeout(Duration::from_secs(3), worker)
            .await
            .is_err()
        {
            abort_handle.abort();
        }
    }
    run_res
}

async fn handle_subcommand(
    sub: Commands,
    store: &SessionStore,
    auth: &AuthStore,
    overrides: &CliOverrides,
) -> anyhow::Result<i32> {
    let cli_workdir = overrides.workdir.as_deref();
    let cli_harness = overrides.harness.as_deref();
    match sub {
        Commands::Login { service, activate } => {
            let preset = service_preset(&service).ok_or_else(|| {
                let names = service_presets()
                    .iter()
                    .map(|p| p.id)
                    .collect::<Vec<_>>()
                    .join(", ");
                anyhow::anyhow!("unknown service `{service}`. Available: {names}")
            })?;
            let prompt = format!("Enter API key for {} ({}): ", preset.label, preset.api_key_env);
            let key = tokio::task::block_in_place(|| provider_ui::read_masked_secret(&prompt))?;
            let msg = save_login_credentials(store, auth, preset, key, activate)?;
            println!("{msg}");
            if std::env::var(preset.api_key_env)
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
            {
                eprintln!(
                    "warning: environment variable `{}` is currently set and takes precedence over ~/.better/auth.json.",
                    preset.api_key_env
                );
            }
            Ok(0)
        }
        Commands::Provider { action } => match action {
            Some(ProviderCommand::List) => {
                print_provider_presets(store, auth, overrides.json_output)?;
                Ok(0)
            }
            Some(ProviderCommand::Setup { service }) => {
                let settings = store.load_settings()?;
                let ui_spec = UiSpec::load_explicit_or_default(
                    overrides.ui_config.as_deref(),
                    &store.ui_config_path(&settings),
                )?;
                let renderer = UiRenderer::new(ui_spec, std::io::stdout().is_terminal());
                let initial = service.as_deref().or(overrides.provider.as_deref());
                let outcome = tokio::task::block_in_place(|| {
                    provider_ui::run_provider_setup(store, auth, &renderer, false, true, initial)
                })?;
                if let ProviderSetupOutcome::Configured(chosen) = outcome {
                    println!(
                        "Configured {} · {} (saved to {}).",
                        chosen.label,
                        chosen.model,
                        store.settings_path().display()
                    );
                }
                Ok(0)
            }
            None => {
                let settings = store.load_settings()?;
                let ui_spec = UiSpec::load_explicit_or_default(
                    overrides.ui_config.as_deref(),
                    &store.ui_config_path(&settings),
                )?;
                let renderer = UiRenderer::new(ui_spec, std::io::stdout().is_terminal());
                let outcome = tokio::task::block_in_place(|| {
                    provider_ui::run_provider_setup(
                        store,
                        auth,
                        &renderer,
                        false,
                        true,
                        overrides.provider.as_deref(),
                    )
                })?;
                if let ProviderSetupOutcome::Configured(chosen) = outcome {
                    println!(
                        "Configured {} · {} (saved to {}).",
                        chosen.label,
                        chosen.model,
                        store.settings_path().display()
                    );
                }
                Ok(0)
            }
        },
        Commands::Models {
            presets,
            provider,
            api_base,
            api_key_env,
            model,
        } => {
            if presets {
                if provider.is_some()
                    || api_base.is_some()
                    || api_key_env.is_some()
                    || model.is_some()
                    || overrides.provider.is_some()
                    || overrides.api_base.is_some()
                    || overrides.api_key_env.is_some()
                    || overrides.model.is_some()
                {
                    anyhow::bail!(
                        "`--presets` cannot be combined with `--provider`, `--api-base`, `--api-key-env`, or `-m/--model`"
                    );
                }
                print_provider_presets(store, auth, overrides.json_output)?;
                return Ok(0);
            }
            let merged = overrides.merge_launch(SessionLaunchArgs {
                provider,
                api_base,
                api_key_env,
                model,
                ..SessionLaunchArgs::default()
            });
            let settings = store.load_settings()?;
            let workdir = cli_workdir
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let cfg = build_session_config(&settings, &merged, workdir, store.home.clone())?;
            let api_key = auth.resolve_key(&cfg.api_key_env);
            if api_key.is_none() && !provider_ui::is_loopback_base(&cfg.api_base) {
                anyhow::bail!(
                    "no API key configured for {} ({}). Run `better login <service>`, `better provider`, or `better provider list` to view presets.",
                    cfg.provider.as_str(),
                    cfg.api_key_env
                );
            }
            let models =
                better_providers::fetch_models(cfg.provider, &cfg.api_base, api_key.as_ref())
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to fetch models from {}: {e}", cfg.api_base))?;
            if merged.json_output {
                let items: Vec<serde_json::Value> = models
                    .iter()
                    .map(|m| {
                        serde_json::json!({
                            "id": m.id,
                            "display_name": m.display_name,
                            "context_window": m.context_window,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "provider": cfg.provider.as_str(),
                    "api_base": cfg.api_base,
                    "active_model": cfg.model,
                    "models": items,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Models from {} ({}) · active: {}:\n",
                    cfg.provider.as_str(),
                    cfg.api_base,
                    cfg.model
                );
                if models.is_empty() {
                    println!("  (no models returned by endpoint)");
                } else {
                    for m in &models {
                        let marker = if m.id == cfg.model { "*" } else { " " };
                        let ctx = m
                            .context_window
                            .map(|c| format!("  ctx={c}"))
                            .unwrap_or_default();
                        let name = m
                            .display_name
                            .as_deref()
                            .filter(|n| !n.trim().is_empty() && *n != m.id)
                            .map(|n| format!("  ({})", sanitize_terminal_preview(n, 48)))
                            .unwrap_or_default();
                        println!(
                            " {marker} {}{name}{ctx}",
                            sanitize_terminal_preview(&m.id, 80)
                        );
                    }
                }
            }
            Ok(0)
        }
        Commands::Sessions { limit, workdir } => {
            let filter_dir = workdir
                .or_else(|| cli_workdir.map(std::path::Path::to_path_buf))
                .map(|wd| {
                    let abs = if wd.is_absolute() {
                        wd
                    } else {
                        std::env::current_dir()
                            .map(|cwd| cwd.join(&wd))
                            .unwrap_or(wd)
                    };
                    better_session::fs_util::canonicalize_existing_prefix(&abs)
                });
            let list: Vec<_> = store
                .list_sessions()
                .into_iter()
                .filter(|(info, _)| match filter_dir.as_ref() {
                    Some(target) => {
                        better_session::fs_util::canonicalize_existing_prefix(&info.workdir)
                            == *target
                    }
                    None => true,
                })
                .collect();
            if overrides.json_output {
                let slice = match limit {
                    Some(n) => &list[..n.min(list.len())],
                    None => &list[..],
                };
                let items: Vec<serde_json::Value> = slice
                    .iter()
                    .map(|(info, dir)| {
                        serde_json::json!({
                            "id": info.id,
                            "display_name": info.display_name,
                            "workdir": info.workdir,
                            "session_dir": dir,
                            "created_at": info.created_at,
                            "updated_at": info.updated_at,
                            "interactive": info.interactive,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&items)?);
                return Ok(0);
            }
            let display_limit = limit.unwrap_or(25);
            if list.is_empty() {
                if let Some(ref target) = filter_dir {
                    println!("No sessions found for {}", target.display());
                } else {
                    println!("No sessions found in {}", store.sessions_dir().display());
                }
            } else {
                for (info, _dir) in list.iter().take(display_limit) {
                    let safe_id = ui_parser::sanitize_terminal_preview(&info.id, 64);
                    let safe_wd = ui_parser::sanitize_terminal_preview(
                        &info.workdir.display().to_string(),
                        160,
                    );
                    if let Some(ref name) = info.display_name
                        && !name.trim().is_empty()
                    {
                        let safe_name = ui_parser::sanitize_terminal_preview(name, 48);
                        println!(
                            "{safe_id}  [{safe_name}]  {}  {safe_wd}",
                            info.created_at,
                        );
                    } else {
                        println!("{safe_id}  {}  {safe_wd}", info.created_at);
                    }
                }
            }
            Ok(0)
        }
        Commands::Ui { action } => {
            let settings = store.load_settings()?;
            let path = overrides
                .ui_config
                .clone()
                .unwrap_or_else(|| store.ui_config_path(&settings));
            match action {
                UiCommand::Init { force } => {
                    match std::fs::symlink_metadata(&path) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                anyhow::bail!(
                                    "refusing to write symlinked UI config path: {}",
                                    path.display()
                                );
                            }
                            if !force {
                                anyhow::bail!(
                                    "{} already exists (pass --force to overwrite)",
                                    path.display()
                                );
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                        Err(err) => return Err(err.into()),
                    }
                    better_session::fs_util::write_atomic(&path, DEFAULT_UI_TOML.as_bytes(), false)?;
                    println!("Wrote editable UI specification to {}", path.display());
                }
                UiCommand::Path => {
                    println!("{}", path.display());
                }
            }
            Ok(0)
        }
        Commands::Harness { action } => {
            let spec = SurfaceSpec::default();
            let raw_workdir = cli_workdir
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let workdir = if raw_workdir.is_absolute() {
                raw_workdir
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(&raw_workdir))
                    .unwrap_or(raw_workdir)
            };

            match action {
                HarnessCommand::Init {
                    dir,
                    examples,
                    force,
                } => {
                    let target = dir.unwrap_or_else(|| store.home.join("harness"));
                    let tree = if examples {
                        HarnessTree::starter_with_examples()
                    } else {
                        HarnessTree::default_builtin()
                    };
                    if !force {
                        for rel in tree.files.keys() {
                            let existing = target.join(rel);
                            if std::fs::symlink_metadata(&existing).is_ok() {
                                anyhow::bail!(
                                    "{} already exists (pass --force to overwrite)",
                                    existing.display()
                                );
                            }
                        }
                    }
                    tree.write_to_dir(&target, &spec)?;
                    println!(
                        "Initialized Harness tree ({} file(s), digest {}) at {}",
                        tree.len(),
                        &tree.digest()[..12],
                        target.display()
                    );
                    Ok(0)
                }
                HarnessCommand::Validate { dir, no_syntax } => {
                    let opts = ValidationOptions {
                        check_script_syntax: !no_syntax,
                    };
                    if let Some(explicit) = dir.as_deref().or(cli_harness) {
                        let (tree, report) = validate_dir(explicit, &spec, opts)?;
                        let human = report.format_human();
                        println!("Target : {}", explicit.display());
                        println!("Digest : {}", &tree.digest()[..12]);
                        print!("{human}");
                        if !human.ends_with('\n') {
                            println!();
                        }
                        return Ok(if report.is_valid() { 0 } else { 1 });
                    }
                    match resolve_harness(None, &workdir, &store.home, &spec, opts) {
                        Ok(resolved) => {
                            let human = resolved.report.format_human();
                            println!("Source : {}", resolved.source.label());
                            println!("Digest : {}", &resolved.digest[..12]);
                            print!("{human}");
                            if !human.ends_with('\n') {
                                println!();
                            }
                            Ok(0)
                        }
                        Err(err) => {
                            eprintln!("{err}");
                            Ok(1)
                        }
                    }
                }
                HarnessCommand::Diff { base, target } => {
                    let base_tree = HarnessTree::load_from_dir(&base, &spec)?;
                    let target_tree = HarnessTree::load_from_dir(&target, &spec)?;
                    let diff = base_tree.diff(&target_tree);
                    let human = diff.format_human();
                    print!("{human}");
                    if !human.ends_with('\n') {
                        println!();
                    }
                    Ok(0)
                }
                HarnessCommand::Show { dir, rendered } => {
                    let opts = ValidationOptions::default();
                    let explicit = dir.as_deref().or(cli_harness);
                    let resolved = resolve_harness(explicit, &workdir, &store.home, &spec, opts)?;
                    if rendered {
                        let harness_display = explicit
                            .map(|p| p.display().to_string())
                            .unwrap_or_else(|| "<session>/harness".to_string());
                        let text = render_system_prompt(
                            &resolved.tree,
                            &spec,
                            &RenderContext {
                                harness_dir: &harness_display,
                                transcript_path: "<session>/transcript.json",
                                image_part_hint: "<image>",
                                interactive_note: None,
                                has_bash: true,
                                can_spawn_subagents: true,
                            },
                        );
                        print!("{text}");
                        if !text.ends_with('\n') {
                            println!();
                        }
                    } else {
                        let agents_chars = resolved
                            .tree
                            .get(&spec.always_on_file)
                            .map(|s| s.chars().count())
                            .unwrap_or(0);
                        println!("Source     : {}", resolved.source.label());
                        println!("Digest     : {}", resolved.digest);
                        println!(
                            "Always-on  : {}/{} chars ({})",
                            agents_chars, spec.always_on_max_chars, spec.always_on_file
                        );
                        println!("Files ({}):", resolved.tree.len());
                        for (rel, content) in &resolved.tree.files {
                            println!("  - {rel} ({} bytes)", content.len());
                        }
                    }
                    Ok(0)
                }
                HarnessCommand::Promote {
                    domain,
                    entry,
                    force,
                } => {
                    let lib = DomainLibrary::open(&store.home, &domain);
                    let target = store.home.join("harness");
                    let meta = lib.promote_to_default_harness(&entry, &target, force, &spec)?;
                    println!(
                        "Promoted {}/{} (digest {}) to {}",
                        meta.domain,
                        meta.entry_slug,
                        &meta.digest[..12.min(meta.digest.len())],
                        target.display()
                    );
                    Ok(0)
                }
                HarnessCommand::Extract {
                    session,
                    select,
                    target,
                    out,
                    apply,
                    yes,
                    max_cost,
                    max_turns,
                    no_syntax,
                } => {
                    let merged = overrides.merge_session_select(&select)?;
                    let (sess_workdir, session_dir) = resolve_target_session_dir(
                        store,
                        session.as_deref(),
                        &merged,
                        &workdir,
                        cli_workdir.is_some(),
                    )?;
                    let target_dir = resolve_extract_target(
                        &target,
                        &sess_workdir,
                        &workdir,
                        &store.home,
                    )?;

                    // Zero-cost pre-check before touching LLM providers; still redact any explicit
                    // custom `--api-key-env` value if present in env/auth.
                    let pre_secrets: Vec<String> = overrides
                        .api_key_env
                        .as_deref()
                        .and_then(|env_name| auth.resolve_key(env_name))
                        .map(|s| {
                            use secrecy::ExposeSecret;
                            vec![s.expose_secret().to_string()]
                        })
                        .unwrap_or_default();
                    let pre_report =
                        detect_recovery_episodes(&session_dir, Some(auth), &pre_secrets)?;
                    print!("{}", pre_report.format_summary());
                    if !pre_report.has_episodes() {
                        return Ok(0);
                    }

                    let out_dir = out.unwrap_or_else(|| session_dir.join("draft_skills"));
                    let settings = store.load_settings()?;
                    let session_template = build_session_config(
                        &settings,
                        overrides,
                        sess_workdir,
                        store.home.clone(),
                    )?;
                    let api_key = auth.resolve_key(&session_template.api_key_env);

                    let cfg = ExtractConfig {
                        session_dir,
                        target_harness_dir: target_dir.clone(),
                        out_dir,
                        better_home: store.home.clone(),
                        max_turns,
                        max_cost_usd: max_cost,
                        check_script_syntax: !no_syntax,
                        session_template,
                    };
                    let extractor = SkillExtractor::new(cfg, api_key, Some(auth.clone()));

                    let cancel = tokio_util::sync::CancellationToken::new();
                    let cancel_sig = cancel.clone();
                    let sig_task = tokio::spawn(async move {
                        if tokio::signal::ctrl_c().await.is_ok() {
                            cancel_sig.cancel();
                        }
                    });
                    let outcome = extractor.run(cancel).await;
                    sig_task.abort();
                    let outcome = outcome?;

                    match outcome {
                        ExtractOutcome::NoRecoveryEpisodes { .. } => Ok(0),
                        ExtractOutcome::NoSkillNeeded {
                            episodes_count,
                            cost_usd,
                            notes,
                        } => {
                            println!(
                                "No reusable skill needed ({episodes_count} episode(s) reviewed, ${cost_usd:.4})."
                            );
                            if !notes.trim().is_empty() {
                                println!("{}", notes.trim());
                            }
                            Ok(0)
                        }
                        ExtractOutcome::ValidationFailed {
                            episodes_count,
                            attempts,
                            cost_usd,
                            errors,
                        } => {
                            eprintln!(
                                "Skill draft failed static validation after {attempts} attempt(s) ({episodes_count} episode(s), ${cost_usd:.4}):\n{errors}"
                            );
                            Ok(1)
                        }
                        ExtractOutcome::Cancelled { cost_usd } => {
                            eprintln!("Skill extraction cancelled (${cost_usd:.4}).");
                            Ok(130)
                        }
                        ExtractOutcome::DraftReady(draft) => {
                            print!("{}", draft.format_preview());
                            if !apply {
                                println!(
                                    "\nDraft was NOT applied to {}. Review the draft above, then re-run with `--apply` to materialize it.",
                                    target_dir.display()
                                );
                                return Ok(0);
                            }
                            if !confirm_apply_draft(&target_dir, &draft.draft_dir, yes)? {
                                println!(
                                    "Aborted; draft remains saved at {}",
                                    draft.draft_dir.display()
                                );
                                return Ok(0);
                            }
                            apply_skill_draft(&draft.draft_tree, &target_dir, &spec, !no_syntax)?;
                            println!("Applied validated skill draft to {}", target_dir.display());
                            Ok(0)
                        }
                    }
                }
            }
        }
        Commands::Evolve {
            task,
            task_file,
            domain,
            mode,
            rounds,
            replicates,
            branches,
            max_total_cost_usd,
            rollout_max_turns,
            require_clean,
            run_dir,
            no_syntax,
            library_top_k,
        } => {
            let task_text = match (task, task_file) {
                (Some(t), None) => t,
                (None, Some(path)) => std::fs::read_to_string(&path)?,
                _ => anyhow::bail!("provide either `--task <TEXT>` or `--task-file <PATH>`"),
            };
            let parsed_mode = EvolveMode::parse(&mode)?;
            let settings = store.load_settings()?;
            let raw_workdir = cli_workdir
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let workdir = if raw_workdir.is_absolute() {
                raw_workdir
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(&raw_workdir))
                    .unwrap_or(raw_workdir)
            };

            let task_slug = sanitize_slug(
                task_text.lines().next().unwrap_or("task"),
                "task",
            );
            let run_dir = run_dir.unwrap_or_else(|| {
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                store
                    .home
                    .join("evolve-runs")
                    .join(format!("{task_slug}-{ts}"))
            });

            let mut template = build_session_config(
                &settings,
                overrides,
                workdir.clone(),
                store.home.clone(),
            )?;
            template.max_turns = Some(rollout_max_turns);
            let rollout_max_cost_usd = overrides.max_cost_usd;
            template.max_cost_usd = rollout_max_cost_usd;
            let api_key = auth.resolve_key(&template.api_key_env);

            let cfg = EvolveConfig {
                task: task_text,
                task_slug,
                domain,
                mode: parsed_mode,
                rounds,
                replicates,
                agg_branches: branches,
                workdir,
                better_home: store.home.clone(),
                run_dir: run_dir.clone(),
                base_harness_dir: cli_harness.map(std::path::Path::to_path_buf),
                require_clean,
                max_total_cost_usd,
                rollout_max_turns,
                rollout_max_cost_usd,
                proposer_max_turns: 20,
                selector_max_turns: 10,
                check_script_syntax: !no_syntax,
                library_top_k,
                session_template: template,
            };

            let cancel = tokio_util::sync::CancellationToken::new();
            let cancel_sig = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_sig.cancel();
                }
            });

            let engine = EvolveEngine::new(cfg, api_key, Some(auth.clone()));
            let cp = engine.run(cancel).await?;

            println!("Run dir     : {}", run_dir.display());
            println!("Mode        : {}", cp.mode.as_str());
            println!("Base digest : {}", &cp.base_digest[..12.min(cp.base_digest.len())]);
            println!("Total cost  : ${:.6}", cp.total_cost_usd);
            if cp.stopped_budget {
                println!("Budget      : reached --max-total-cost limit");
            }
            if let Some(ref sel) = cp.selection {
                println!(
                    "Selected    : {} (is_base={}, attribution={}, fallback={})",
                    sel.chosen_label,
                    sel.chosen_is_base,
                    sel.attribution.as_str(),
                    sel.fallback
                );
                println!("Reason      : {}", sel.why);
            }
            if let Some(ref entry) = cp.archived_entry {
                println!(
                    "Archived    : {}/{} (promote explicitly via `better harness promote {} {}`)",
                    entry.domain, entry.entry_slug, entry.domain, entry.entry_slug
                );
            }
            if cp.cancelled {
                println!("Status      : cancelled (checkpoint preserved for resume)");
                return Ok(130);
            }
            Ok(0)
        }
        Commands::Library { action } => {
            match action {
                LibraryCommand::List { domain } => {
                    if let Some(dom) = domain {
                        let lib = DomainLibrary::open(&store.home, &dom);
                        let entries = lib.list_entries();
                        if entries.is_empty() {
                            println!("No library entries in domain `{}`.", lib.domain());
                        } else {
                            for e in entries {
                                println!(
                                    "{:<32} digest={}  attr={:<18} {}",
                                    e.entry_slug,
                                    &e.digest[..12.min(e.digest.len())],
                                    e.attribution.as_str(),
                                    e.experience.lesson
                                );
                            }
                        }
                    } else {
                        let domains = DomainLibrary::list_domains(&store.home);
                        if domains.is_empty() {
                            println!(
                                "No experience library entries under {}",
                                DomainLibrary::library_root(&store.home).display()
                            );
                        } else {
                            for d in domains {
                                let lib = DomainLibrary::open(&store.home, &d);
                                println!("  {d} ({} entries)", lib.list_entries().len());
                            }
                        }
                    }
                    Ok(0)
                }
                LibraryCommand::Show { domain, entry } => {
                    let lib = DomainLibrary::open(&store.home, &domain);
                    let (meta, tree) = lib.load_entry(&entry)?;
                    println!("Entry       : {}/{}", meta.domain, meta.entry_slug);
                    println!("Digest      : {}", meta.digest);
                    println!("Attribution : {}", meta.attribution.as_str());
                    println!("Cue         : {}", meta.experience.cue);
                    println!("Lesson      : {}", meta.experience.lesson);
                    println!("Evidence    : {}", meta.experience.evidence);
                    println!("Why         : {}", meta.why);
                    println!("Files ({}):", tree.len());
                    for (rel, content) in &tree.files {
                        println!("  - {rel} ({} bytes)", content.len());
                    }
                    Ok(0)
                }
                LibraryCommand::Graph { domain } => {
                    let lib = DomainLibrary::open(&store.home, &domain);
                    let graph = lib.load_graph(&SurfaceSpec::default())?;
                    print!("{}", graph.format_human());
                    Ok(0)
                }
                LibraryCommand::Prune {
                    domain,
                    dry_run,
                    max_no_effect,
                } => {
                    let lib = DomainLibrary::open(&store.home, &domain);
                    let pruned = lib.prune_graph(max_no_effect, dry_run, &SurfaceSpec::default())?;
                    if pruned.is_empty() {
                        println!("No entries eligible for pruning in domain `{}`.", lib.domain());
                    } else if dry_run {
                        println!("Dry-run: would deprecate {} entry/entries:", pruned.len());
                        for slug in pruned {
                            println!("  - {slug}");
                        }
                    } else {
                        println!("Deprecated {} entry/entries:", pruned.len());
                        for slug in pruned {
                            println!("  - {slug}");
                        }
                    }
                    Ok(0)
                }
            }
        }
        Commands::Mcp { action } => {
            let settings = store.load_settings()?;
            match action {
                McpCommand::List => {
                    if overrides.json_output {
                        let redacted = redacted_mcp_servers_json(&settings.mcp_servers);
                        println!("{}", serde_json::to_string_pretty(&redacted)?);
                        return Ok(0);
                    }
                    if settings.mcp_servers.is_empty() {
                        println!("No MCP servers configured in {}", store.settings_path().display());
                    } else {
                        for (name, cfg) in &settings.mcp_servers {
                            let target = cfg
                                .url
                                .as_deref()
                                .or(cfg.command.as_deref())
                                .unwrap_or("?");
                            println!("  {name}: {target}");
                        }
                    }
                }
                McpCommand::Tools { server } => {
                    let cfg = settings
                        .mcp_servers
                        .get(&server)
                        .ok_or_else(|| anyhow::anyhow!("MCP server `{server}` not configured"))?;
                    let tools = McpClient::list_tools(cfg).await?;
                    println!("{}", serde_json::to_string_pretty(&tools)?);
                }
                McpCommand::Call {
                    server,
                    tool,
                    arguments_json,
                } => {
                    let cfg = settings
                        .mcp_servers
                        .get(&server)
                        .ok_or_else(|| anyhow::anyhow!("MCP server `{server}` not configured"))?;
                    let args: serde_json::Value = serde_json::from_str(&arguments_json)?;
                    let res = McpClient::call_tool(cfg, &tool, args).await?;
                    println!("{}", serde_json::to_string_pretty(&res)?);
                }
            }
            Ok(0)
        }
        Commands::Export {
            session,
            select,
            format,
            output,
        } => {
            let merged = overrides.merge_session_select(&select)?;
            let raw_workdir = cli_workdir
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let cwd = if raw_workdir.is_absolute() {
                raw_workdir
            } else {
                std::env::current_dir()
                    .map(|cur| cur.join(&raw_workdir))
                    .unwrap_or(raw_workdir)
            };
            let (wd, dir) = resolve_target_session_dir(
                store,
                session.as_deref(),
                &merged,
                &cwd,
                cli_workdir.is_some(),
            )?;
            let workdir_opt = Some(wd);

            let mut key_envs: Vec<String> = Vec::new();
            if let Ok(settings) = store.load_settings()
                && !settings.api_key_env.trim().is_empty()
            {
                key_envs.push(settings.api_key_env);
            }
            let sess_cfg_path = dir.join("config.json");
            if std::fs::symlink_metadata(&sess_cfg_path)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
                && let Ok(txt) = std::fs::read_to_string(&sess_cfg_path)
                && let Ok(scfg) = serde_json::from_str::<SessionConfig>(&txt)
                && !scfg.api_key_env.trim().is_empty()
            {
                key_envs.push(scfg.api_key_env);
            }
            if let Some(ref ov_env) = overrides.api_key_env
                && !ov_env.trim().is_empty()
            {
                key_envs.push(ov_env.clone());
            }
            let refs: Vec<&str> = key_envs.iter().map(String::as_str).collect();
            let extra = collect_extra_secrets(auth, &refs);

            match format.to_ascii_lowercase().as_str() {
                "bundle" => {
                    let out = output.ok_or_else(|| {
                        anyhow::anyhow!("`--format bundle` requires `-o <output_dir>`")
                    })?;
                    let metrics = EvidenceBundle::export_with_extra_secrets(
                        &dir,
                        workdir_opt.as_deref(),
                        None,
                        Some(auth),
                        &extra,
                        &out,
                    )?;
                    println!(
                        "Exported evidence bundle to {} (status={}, turns={}, deliverable_non_empty={})",
                        out.display(),
                        metrics.status,
                        metrics.turns,
                        metrics.deliverable_non_empty
                    );
                }
                "html" | "md" | "markdown" => {
                    let fmt = if format.eq_ignore_ascii_case("html") {
                        ExportFormat::Html
                    } else {
                        ExportFormat::Markdown
                    };
                    let redactor = SecretRedactor::from_auth_and_env(Some(auth), &extra);
                    if let Some(out) = output {
                        export_session_to_file_redacted(&dir, fmt, &out, &redactor)?;
                        println!("Exported to {}", out.display());
                    } else {
                        let content = export_session_redacted(&dir, fmt, &redactor)?;
                        print!("{content}");
                    }
                }
                other => {
                    anyhow::bail!(
                        "unknown export format `{other}` (expected `md`, `html`, or `bundle`)"
                    );
                }
            }
            Ok(0)
        }
        Commands::Fork {
            session,
            select,
            seq,
            name,
            model,
        } => {
            let merged = overrides.merge_session_select(&select)?;
            let raw_workdir = cli_workdir
                .map(std::path::Path::to_path_buf)
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let cwd = if raw_workdir.is_absolute() {
                raw_workdir
            } else {
                std::env::current_dir()
                    .map(|cur| cur.join(&raw_workdir))
                    .unwrap_or(raw_workdir)
            };
            let (_wd, dir) = resolve_target_session_dir(
                store,
                session.as_deref(),
                &merged,
                &cwd,
                cli_workdir.is_some(),
            )?;
            let (info, new_dir) = store.fork_session(
                &dir,
                better_session::ForkSessionOptions {
                    target_seq: seq,
                    display_name: name,
                    model_override: model.or_else(|| overrides.model.clone()),
                    ..Default::default()
                },
            )?;
            if overrides.json_output {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "session": info,
                        "session_dir": new_dir,
                    }))?
                );
            } else {
                let label = info.display_name.as_deref().unwrap_or(&info.id);
                let src_seq = info
                    .forked_from
                    .as_ref()
                    .map_or(0, |f| f.source_event_seq);
                println!("Forked session `{}` ({label}) from seq #{src_seq}", info.id);
                println!("  dir: {}", new_dir.display());
                println!("  resume: better --session {}", info.id);
            }
            Ok(0)
        }
        Commands::Task { action } => {
            let extra = collect_extra_secrets_from_overrides(auth, overrides);
            let redactor = SecretRedactor::from_auth_and_env(Some(auth), &extra);
            let global_team = overrides.team.as_deref();
            match action {
                TaskCommand::List { team } => {
                    let resolved = resolve_cli_team(team.as_deref(), global_team)?;
                    let board = TaskBoard::open(&store.home, &resolved)?;
                    if overrides.json_output {
                        let tasks = board.list_tasks().await?;
                        println!("{}", serde_json::to_string_pretty(&tasks)?);
                    } else {
                        let rendered = board.format_human().await?;
                        print!("{}", sanitize_terminal_multiline(&rendered));
                    }
                    Ok(0)
                }
                TaskCommand::Create {
                    subject,
                    description,
                    blocked_by,
                    team,
                } => {
                    let resolved = resolve_cli_team(team.as_deref(), global_team)?;
                    let board = TaskBoard::open(&store.home, &resolved)?;
                    let item = board
                        .create_task(
                            redactor.redact(&subject),
                            redactor.redact(&description),
                            &blocked_by,
                        )
                        .await?;
                    println!("{}", serde_json::to_string_pretty(&item)?);
                    Ok(0)
                }
                TaskCommand::Claim { id, owner, team } => {
                    let resolved = resolve_cli_team(team.as_deref(), global_team)?;
                    let board = TaskBoard::open(&store.home, &resolved)?;
                    let outcome = board.claim_task(id, &owner, None, false).await?;
                    match outcome {
                        ClaimOutcome::Claimed(task) => {
                            println!("{}", serde_json::to_string_pretty(&*task)?);
                            Ok(0)
                        }
                        other => {
                            eprintln!("claim failed: {}", serde_json::to_string(&other)?);
                            Ok(1)
                        }
                    }
                }
                TaskCommand::Update {
                    id,
                    status,
                    owner,
                    result,
                    team,
                } => {
                    let resolved = resolve_cli_team(team.as_deref(), global_team)?;
                    let board = TaskBoard::open(&store.home, &resolved)?;
                    let parsed_status = match status.as_deref() {
                        Some("pending") => Some(TaskStatus::Pending),
                        Some("in_progress") => Some(TaskStatus::InProgress),
                        Some("completed") => Some(TaskStatus::Completed),
                        Some(other) => anyhow::bail!(
                            "invalid task status `{other}` (expected `pending`, `in_progress`, or `completed`)"
                        ),
                        None => None,
                    };
                    let parsed_owner = owner.map(|o| {
                        let t = o.trim().to_string();
                        if t.is_empty() { None } else { Some(t) }
                    });
                    // Clear any stale `owner_session_id` when reassigning owner from CLI.
                    let owner_session_id = parsed_owner.as_ref().map(|_| None);
                    let item = board
                        .update_task(
                            id,
                            TaskPatch {
                                status: parsed_status,
                                owner: parsed_owner,
                                owner_session_id,
                                result: result.map(|r| redactor.redact(&r)),
                                ..TaskPatch::default()
                            },
                        )
                        .await?;
                    println!("{}", serde_json::to_string_pretty(&item)?);
                    Ok(0)
                }
                TaskCommand::Delete { id, team } => {
                    let resolved = resolve_cli_team(team.as_deref(), global_team)?;
                    let board = TaskBoard::open(&store.home, &resolved)?;
                    if board.delete_task(id).await? {
                        println!("Deleted task #{id} from team `{resolved}`.");
                        Ok(0)
                    } else {
                        eprintln!("Task #{id} not found in team `{resolved}`.");
                        Ok(1)
                    }
                }
            }
        }
        Commands::Msg { action } => {
            let extra = collect_extra_secrets_from_overrides(auth, overrides);
            let redactor = SecretRedactor::from_auth_and_env(Some(auth), &extra);
            let global_team = overrides.team.as_deref();
            match action {
                MsgCommand::Send { team, args, from } => {
                    let (resolved_team, to, text) =
                        parse_msg_send_args(team.as_deref(), global_team, &args)?;
                    let trimmed = text.trim();
                    if trimmed.is_empty() {
                        anyhow::bail!("message text must not be empty");
                    }
                    let norm_from = if from.trim() == "leader" {
                        LEADER_AGENT_NAME
                    } else {
                        from.trim()
                    };
                    let norm_to = if to.trim() == "leader" {
                        LEADER_AGENT_NAME
                    } else {
                        to.trim()
                    };
                    let mailbox = Mailbox::open(&store.home, &resolved_team)?;
                    let msg = mailbox
                        .send(
                            norm_from,
                            norm_to,
                            MailboxKind::Text {
                                text: redactor.redact(trimmed),
                                summary: None,
                            },
                        )
                        .await?;
                    println!("{}", serde_json::to_string_pretty(&msg)?);
                    Ok(0)
                }
                MsgCommand::Inbox { team, args, unread } => {
                    let (resolved_team, agent) =
                        parse_msg_inbox_args(team.as_deref(), global_team, &args)?;
                    let norm_agent = if agent.trim() == "leader" {
                        LEADER_AGENT_NAME
                    } else {
                        agent.trim()
                    };
                    let mailbox = Mailbox::open(&store.home, &resolved_team)?;
                    let msgs = if unread {
                        mailbox.peek_unread(norm_agent).await?
                    } else {
                        mailbox.list_all(norm_agent).await?
                    };
                    if overrides.json_output || !msgs.is_empty() {
                        println!("{}", serde_json::to_string_pretty(&msgs)?);
                    } else {
                        println!("No messages in mailbox `{resolved_team}/{norm_agent}`.");
                    }
                    Ok(0)
                }
            }
        }
        Commands::Peer { action } => {
            let client = IpcClient::new(store.home.clone());
            let extra = collect_extra_secrets_from_overrides(auth, overrides);
            let redactor = SecretRedactor::from_auth_and_env(Some(auth), &extra);
            match action {
                PeerCommand::List => {
                    let peers = client.list_live_peers().await?;
                    if overrides.json_output {
                        println!("{}", serde_json::to_string_pretty(&peers)?);
                        return Ok(0);
                    }
                    if peers.is_empty() {
                        println!("No live local Better IPC sessions.");
                    } else {
                        for p in peers {
                            let label = p.label();
                            let name_part = if label != p.session_id {
                                format!(" [{}]", sanitize_terminal_preview(label, 48))
                            } else {
                                String::new()
                            };
                            println!(
                                "{}{name_part}  pid={}  model={}  team={}  workdir={}",
                                sanitize_terminal_preview(&p.session_id, 64),
                                p.pid,
                                sanitize_terminal_preview(&p.model, 80),
                                sanitize_terminal_preview(p.team.as_deref().unwrap_or("-"), 48),
                                sanitize_terminal_preview(&p.workdir, 160),
                            );
                        }
                    }
                    Ok(0)
                }
                PeerCommand::Ping { session_id, from } => {
                    let rtt = client.ping(&session_id, &from).await?;
                    println!(
                        "pong from `{}` in {:.2}ms",
                        sanitize_terminal_preview(&session_id, 64),
                        rtt.as_secs_f64() * 1000.0
                    );
                    Ok(0)
                }
                PeerCommand::Send {
                    session_id,
                    text,
                    from,
                } => {
                    let reply = client
                        .send_text(&session_id, &from, &redactor.redact(&text))
                        .await?;
                    println!("{}", sanitize_terminal_multiline(&reply));
                    Ok(0)
                }
            }
        }
        Commands::Tui { launch } => {
            if !std::io::stdout().is_terminal() || !std::io::stdin().is_terminal() {
                anyhow::bail!("`better tui` requires an interactive terminal (TTY)");
            }
            let merged = overrides.merge_launch(launch);
            let mode_count = usize::from(merged.continue_last)
                + usize::from(merged.session_id.is_some())
                + usize::from(merged.session_dir.is_some());
            if mode_count > 1 {
                anyhow::bail!(
                    "`--continue`, `--session`, and `--session-dir` are mutually exclusive"
                );
            }
            let mut settings = store.load_settings()?;
            let raw_workdir = merged
                .workdir
                .clone()
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let workdir = if raw_workdir.is_absolute() {
                raw_workdir
            } else {
                std::env::current_dir()
                    .map(|cwd| cwd.join(&raw_workdir))
                    .unwrap_or(raw_workdir)
            };
            let mut cfg =
                build_session_config(&settings, &merged, workdir.clone(), store.home.clone())?;
            let inherited_depth =
                parse_agent_depth(std::env::var("BETTER_AGENT_DEPTH").ok().as_deref());
            cfg.agent_depth = inherited_depth;
            cfg.interactive = true;

            let explicit_team = merged.team.clone().or_else(|| {
                std::env::var("BETTER_TEAM")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
            if let Some(ref raw_team) = explicit_team {
                validate_slug(raw_team)?;
            }

            let cli_provider_explicit = merged.provider.is_some() || merged.api_base.is_some();
            if provider_ui::needs_provider_setup(store, auth, &cfg, cli_provider_explicit) {
                let ui_path = store.ui_config_path(&settings);
                let ui_spec = UiSpec::load_with_override(Some(&ui_path))?;
                let setup_renderer = UiRenderer::new(ui_spec, std::io::stdout().is_terminal());
                let outcome = tokio::task::block_in_place(|| {
                    provider_ui::run_provider_setup(
                        store,
                        auth,
                        &setup_renderer,
                        true,
                        true,
                        merged.provider.as_deref(),
                    )
                })?;
                match outcome {
                    ProviderSetupOutcome::Configured(chosen) => {
                        settings = store.load_settings()?;
                        cfg.provider = chosen.provider;
                        cfg.api_base = chosen.api_base;
                        cfg.api_key_env = chosen.api_key_env;
                        cfg.model = chosen.model;
                        if chosen.context_window.is_some() {
                            cfg.context_window = chosen.context_window;
                        }
                    }
                    ProviderSetupOutcome::Cancelled => return Ok(0),
                }
            }

            let resume_overrides = build_resume_overrides(&merged, &cfg);

            better_tui::run_tui(TuiLaunchConfig {
                better_home: store.home.clone(),
                auth: auth.clone(),
                settings,
                base_cfg: cfg,
                workdir,
                continue_last: merged.continue_last,
                session_id: merged.session_id,
                session_dir: merged.session_dir,
                explicit_team,
                ipc_auto_wake: merged.ipc_auto_wake,
                inherited_depth,
                resume_overrides,
            })
            .await
        }
    }
}

/// Fail-closed parser for inherited `BETTER_AGENT_DEPTH`.
/// - Missing or empty -> `0` (root session)
/// - Valid non-negative integer -> clamped to `u8::MAX` (never wraps/resets to 0)
/// - Invalid non-empty string -> `DEFAULT_MAX_DEPTH` (fail-closed)
fn parse_agent_depth(raw: Option<&str>) -> u8 {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    match s.parse::<u64>() {
        Ok(n) => n.min(u8::MAX as u64) as u8,
        Err(_) => DEFAULT_MAX_DEPTH,
    }
}

fn build_resume_overrides(
    overrides: &CliOverrides,
    resolved_cfg: &SessionConfig,
) -> ResumeOverrides {
    let provider_is_preset = overrides
        .provider
        .as_deref()
        .is_some_and(|p| service_preset(p).is_some());
    ResumeOverrides {
        provider: overrides.provider.is_some().then_some(resolved_cfg.provider),
        model: (overrides.model.is_some() || provider_is_preset)
            .then(|| resolved_cfg.model.clone()),
        api_base: (overrides.api_base.is_some() || overrides.provider.is_some())
            .then(|| resolved_cfg.api_base.clone()),
        api_key_env: if overrides.api_key_env.is_some() || overrides.provider.is_some() {
            Some(resolved_cfg.api_key_env.clone())
        } else if overrides
            .api_base
            .as_deref()
            .is_some_and(provider_ui::is_loopback_base)
        {
            Some(String::new())
        } else {
            None
        },
        reasoning_effort: overrides.reasoning_effort.as_deref().map(|e| {
            if e == "none" || e == "off" {
                String::new()
            } else {
                e.to_string()
            }
        }),
        max_turns: overrides.max_turns,
        max_cost_usd: overrides.max_cost_usd,
    }
}

fn redacted_mcp_servers_json(
    servers: &std::collections::HashMap<String, better_session::McpServerConfig>,
) -> serde_json::Value {
    let redacted: std::collections::BTreeMap<&str, serde_json::Value> = servers
        .iter()
        .map(|(name, cfg)| {
            let mut env_keys: Vec<&str> = cfg.env.keys().map(String::as_str).collect();
            env_keys.sort_unstable();
            let mut header_keys: Vec<&str> = cfg.headers.keys().map(String::as_str).collect();
            header_keys.sort_unstable();
            (
                name.as_str(),
                serde_json::json!({
                    "command": cfg.command,
                    "args": cfg.args,
                    "cwd": cfg.cwd,
                    "url": cfg.url,
                    "env_keys": env_keys,
                    "header_keys": header_keys,
                }),
            )
        })
        .collect();
    serde_json::json!(redacted)
}

fn collect_extra_secrets_from_overrides(auth: &AuthStore, overrides: &CliOverrides) -> Vec<String> {
    match overrides.api_key_env.as_deref() {
        Some(name) => collect_extra_secrets(auth, &[name]),
        None => Vec::new(),
    }
}

/// Resolve the target session directory for `better export` and `better harness extract`,
/// honoring positional `<session>`, global `--session`, global `--session-dir`, and global `-c`
/// while rejecting conflicting selectors and symlinked session directories.
fn resolve_target_session_dir(
    store: &SessionStore,
    positional_session: Option<&str>,
    overrides: &CliOverrides,
    cli_workdir: &std::path::Path,
    cli_workdir_explicit: bool,
) -> anyhow::Result<(PathBuf, PathBuf)> {
    let global_selectors = usize::from(overrides.session_id.is_some())
        + usize::from(overrides.session_dir.is_some())
        + usize::from(overrides.continue_last);
    if positional_session.is_some() && global_selectors > 0 {
        anyhow::bail!(
            "cannot combine a positional `<session>` with global `--session`, `--session-dir`, or `-c/--continue`"
        );
    }
    if global_selectors > 1 {
        anyhow::bail!("`--continue`, `--session`, and `--session-dir` are mutually exclusive");
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum DirStatus {
        Missing,
        NotADir,
        RealDir,
    }

    let check_real_dir = |p: &std::path::Path| -> anyhow::Result<DirStatus> {
        let norm: PathBuf = p.components().collect();
        match std::fs::symlink_metadata(&norm) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    anyhow::bail!(
                        "refusing to read symlinked session directory: {}",
                        norm.display()
                    );
                }
                if meta.is_dir() {
                    Ok(DirStatus::RealDir)
                } else {
                    Ok(DirStatus::NotADir)
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(DirStatus::Missing),
            Err(err) => Err(err.into()),
        }
    };
    let verify_session_dir_internals = |dir: &std::path::Path| -> anyhow::Result<()> {
        for rel in [
            "log/journal.jsonl",
            "transcript.json",
            ".state/meta.json",
            "config.json",
            "session.json",
        ] {
            better_session::fs_util::verify_no_symlink_under_root(dir, &dir.join(rel))?;
        }
        Ok(())
    };
    let is_real_file_under = |dir: &std::path::Path, rel: &str| -> bool {
        let child = dir.join(rel);
        better_session::fs_util::verify_no_symlink_under_root(dir, &child).is_ok()
            && std::fs::symlink_metadata(&child)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
    };
    let resolve_dir_workdir = |dir: &std::path::Path| -> anyhow::Result<PathBuf> {
        if cli_workdir_explicit {
            return Ok(cli_workdir.to_path_buf());
        }
        let cfg_path = dir.join("config.json");
        match std::fs::symlink_metadata(&cfg_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    anyhow::bail!(
                        "refusing to read symlinked session config: {}",
                        cfg_path.display()
                    );
                }
                if meta.is_file()
                    && let Ok(txt) = std::fs::read_to_string(&cfg_path)
                    && let Ok(cfg) = serde_json::from_str::<SessionConfig>(&txt)
                {
                    return Ok(cfg.workdir);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
        Ok(cli_workdir.to_path_buf())
    };

    if let Some(id) = positional_session {
        let direct = PathBuf::from(id);
        let direct_status = check_real_dir(&direct)?;
        if direct_status == DirStatus::RealDir {
            // Check whether this directory contains session files (rejecting symlinked subpaths like `dir/log`).
            verify_session_dir_internals(&direct)?;
            if is_real_file_under(&direct, "log/journal.jsonl")
                || is_real_file_under(&direct, "transcript.json")
                || is_real_file_under(&direct, ".state/meta.json")
            {
                let wd = resolve_dir_workdir(&direct)?;
                return Ok((wd, direct));
            }
        }
        let (info, dir) = store
            .find_session(id)
            .ok_or_else(|| anyhow::anyhow!("session not found: {id}"))?;
        better_session::fs_util::verify_no_symlink_under_root(&store.sessions_dir(), &dir)?;
        verify_session_dir_internals(&dir)?;
        let wd = if cli_workdir_explicit {
            cli_workdir.to_path_buf()
        } else {
            info.workdir
        };
        Ok((wd, dir))
    } else if let Some(ref sid) = overrides.session_id {
        let (info, dir) = store
            .find_session(sid)
            .ok_or_else(|| anyhow::anyhow!("session not found: {sid}"))?;
        better_session::fs_util::verify_no_symlink_under_root(&store.sessions_dir(), &dir)?;
        verify_session_dir_internals(&dir)?;
        let wd = if cli_workdir_explicit {
            cli_workdir.to_path_buf()
        } else {
            info.workdir
        };
        Ok((wd, dir))
    } else if let Some(ref sdir) = overrides.session_dir {
        match check_real_dir(sdir)? {
            DirStatus::Missing => {
                anyhow::bail!("session directory does not exist: {}", sdir.display());
            }
            DirStatus::NotADir => {
                anyhow::bail!("session directory path is not a directory: {}", sdir.display());
            }
            DirStatus::RealDir => {}
        }
        verify_session_dir_internals(sdir)?;
        let wd = resolve_dir_workdir(sdir)?;
        Ok((wd, sdir.to_path_buf()))
    } else {
        // Covers both explicit `-c/--continue` and default (latest session in workdir).
        let (info, dir) = store
            .latest_session_for(cli_workdir)
            .ok_or_else(|| anyhow::anyhow!("no session found for {}", cli_workdir.display()))?;
        better_session::fs_util::verify_no_symlink_under_root(&store.sessions_dir(), &dir)?;
        verify_session_dir_internals(&dir)?;
        let wd = if cli_workdir_explicit {
            cli_workdir.to_path_buf()
        } else {
            info.workdir
        };
        Ok((wd, dir))
    }
}

fn resolve_extract_target(
    target: &str,
    project_workdir: &std::path::Path,
    cli_workdir: &std::path::Path,
    better_home: &std::path::Path,
) -> anyhow::Result<PathBuf> {
    match target.trim() {
        "project" => Ok(project_workdir.join(".better").join("harness")),
        "user" => Ok(better_home.join("harness")),
        other => {
            if let Some(rest) = other.strip_prefix("dir:") {
                let p = rest.trim();
                if p.is_empty() {
                    anyhow::bail!("`--target dir:<path>` requires a non-empty path");
                }
                let pb = PathBuf::from(p);
                if pb.is_absolute() {
                    Ok(pb)
                } else {
                    Ok(cli_workdir.join(pb))
                }
            } else {
                anyhow::bail!(
                    "unknown --target `{target}` (expected `project`, `user`, or `dir:<path>`)"
                )
            }
        }
    }
}

fn confirm_apply_draft(
    target_dir: &std::path::Path,
    draft_dir: &std::path::Path,
    yes: bool,
) -> anyhow::Result<bool> {
    if yes {
        return Ok(true);
    }
    if !std::io::stdin().is_terminal() {
        anyhow::bail!(
            "refusing to apply skill draft without interactive TTY confirmation (pass --yes to confirm non-interactively); draft remains saved at {}",
            draft_dir.display()
        );
    }
    print!(
        "\nApply validated skill draft to {}? [y/N]: ",
        target_dir.display()
    );
    std::io::stdout().flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    let trimmed = answer.trim().to_ascii_lowercase();
    Ok(trimmed == "y" || trimmed == "yes")
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_evolve::{AttributionVerdict, ExperienceNote};
    use better_team::{IpcServer, IpcServerConfig, derive_team_slug};
    use tempfile::tempdir;

    #[tokio::test]
    async fn harness_cli_subcommands_init_validate_diff_show_and_overwrite_guard() {
        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let workdir = tmp.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let ov = CliOverrides {
            workdir: Some(workdir.clone()),
            ..CliOverrides::default()
        };

        let h1 = tmp.path().join("h1");
        let h2 = tmp.path().join("h2");

        let code = handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Init {
                    dir: Some(h1.clone()),
                    examples: true,
                    force: false,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        std::fs::remove_file(h1.join("AGENTS.md")).unwrap();
        assert!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Init {
                        dir: Some(h1.clone()),
                        examples: true,
                        force: false,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .is_err()
        );

        let code = handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Init {
                    dir: Some(h1.clone()),
                    examples: true,
                    force: true,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        let code = handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Validate {
                    dir: Some(h1.clone()),
                    no_syntax: false,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        assert_eq!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Show {
                        dir: Some(h1.clone()),
                        rendered: false,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Show {
                        dir: Some(h1.clone()),
                        rendered: true,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );

        handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Init {
                    dir: Some(h2.clone()),
                    examples: false,
                    force: false,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Diff {
                        base: h1.clone(),
                        target: h2.clone(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );

        std::fs::write(h2.join("README.md"), "disallowed").unwrap();
        let code = handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Validate {
                    dir: Some(h2),
                    no_syntax: true,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 1);
    }

    #[tokio::test]
    async fn cli_session_dir_conflicts_and_export_bundle_validation() {
        assert!(Cli::try_parse_from(["better", "--session-dir", "/tmp/s", "-c"]).is_err());
        assert!(
            Cli::try_parse_from(["better", "--session-dir", "/tmp/s", "--session", "abc"]).is_err()
        );
        assert!(Cli::try_parse_from(["better", "--session-dir", "/tmp/s"]).is_ok());

        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let sess = tmp.path().join("explicit-sess");
        let out = tmp.path().join("bundle-out");
        std::fs::create_dir_all(sess.join(".state")).unwrap();

        let meta = better_core::meter::SessionMeta::new("exp-1".into());
        std::fs::write(
            sess.join(".state/meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();
        std::fs::write(
            sess.join("transcript.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "items": [{ "role": "user", "content": "hello bundle" }]
            }))
            .unwrap(),
        )
        .unwrap();

        let ov = CliOverrides {
            session_dir: Some(sess.clone()),
            ..CliOverrides::default()
        };

        assert!(
            handle_subcommand(
                Commands::Export {
                    session: None,
                    select: SessionSelectArgs::default(),
                    format: "bundle".into(),
                    output: None,
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .is_err()
        );

        assert!(
            handle_subcommand(
                Commands::Export {
                    session: None,
                    select: SessionSelectArgs::default(),
                    format: "bundel".into(),
                    output: Some(out.clone()),
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .is_err()
        );

        let code = handle_subcommand(
            Commands::Export {
                session: None,
                select: SessionSelectArgs::default(),
                format: "bundle".into(),
                output: Some(out.clone()),
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);
        assert!(out.join("task.md").is_file());
        assert!(out.join("metrics.json").is_file());
    }

    #[tokio::test]
    async fn cli_library_promote_and_evolve_global_override_forwarding() {
        // Verify global CLI overrides propagate cleanly via build_session_config.
        let settings = better_session::UserSettings::default();
        let overrides = CliOverrides {
            provider: Some("anthropic".into()),
            model: Some("claude-sonnet-4-6".into()),
            api_base: Some("http://127.0.0.1:9999".into()),
            api_key_env: Some("CUSTOM_KEY".into()),
            reasoning_effort: Some("high".into()),
            max_cost_usd: Some(0.5),
            ..CliOverrides::default()
        };
        let cfg = build_session_config(
            &settings,
            &overrides,
            PathBuf::from("/tmp/w"),
            PathBuf::from("/tmp/h"),
        )
        .unwrap();
        assert_eq!(cfg.provider, ProviderKind::Anthropic);
        assert_eq!(cfg.model, "claude-sonnet-4-6");
        assert_eq!(cfg.api_base, "http://127.0.0.1:9999");
        assert_eq!(cfg.api_key_env, "CUSTOM_KEY");
        assert_eq!(cfg.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(cfg.max_cost_usd, Some(0.5));

        // Verify library list / show and harness promote (--force guard).
        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let lib = DomainLibrary::open(&store.home, "rust-cli");
        let spec = SurfaceSpec::default();
        let entry = lib
            .archive(
                "fix-tests",
                &HarnessTree::starter_with_examples(),
                AttributionVerdict::Helped,
                vec!["AGENTS.md".into()],
                "Verified improvement",
                &ExperienceNote {
                    cue: "Test failures".into(),
                    lesson: "Run cargo test early".into(),
                    evidence: "All tests pass".into(),
                },
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();

        let ov = CliOverrides::default();
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::List { domain: None },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::List {
                        domain: Some("rust-cli".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::Show {
                        domain: "rust-cli".into(),
                        entry: entry.entry_slug.clone(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::Graph {
                        domain: "rust-cli".into(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::Prune {
                        domain: "rust-cli".into(),
                        dry_run: true,
                        max_no_effect: 3,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        // Verify non-dry-run prune actually deprecates a zero-effect node in graph.json.
        let mut stale_tree = HarnessTree::default_builtin();
        stale_tree
            .insert("AGENTS.md", "Stale placebo instructions.\n")
            .unwrap();
        let stale_meta = lib
            .archive(
                "stale-task",
                &stale_tree,
                AttributionVerdict::Confounded,
                vec!["AGENTS.md".into()],
                "Stale",
                &ExperienceNote {
                    cue: "stale".into(),
                    lesson: "none".into(),
                    evidence: "test".into(),
                },
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();
        for _ in 0..3 {
            lib.record_feedback(
                std::slice::from_ref(&stale_meta.entry_slug),
                AttributionVerdict::NoObservedEffect,
                &spec,
            )
            .unwrap();
        }
        assert_eq!(
            handle_subcommand(
                Commands::Library {
                    action: LibraryCommand::Prune {
                        domain: "rust-cli".into(),
                        dry_run: false,
                        max_no_effect: 3,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        let pruned_graph = lib.load_graph(&spec).unwrap();
        assert_eq!(
            pruned_graph.nodes[&stale_meta.entry_slug].status,
            better_evolve::NodeStatus::Deprecated
        );

        // Verify CLI flag parsing for Phase 5 commands (`--library-top-k`, `library graph`, `library prune`).
        let parsed_evolve = Cli::try_parse_from([
            "better",
            "evolve",
            "--task",
            "demo",
            "--domain",
            "rust-cli",
            "--library-top-k",
            "3",
        ])
        .unwrap();
        match parsed_evolve.command {
            Some(Commands::Evolve { library_top_k, .. }) => assert_eq!(library_top_k, 3),
            _ => panic!("expected Evolve command"),
        }
        assert!(Cli::try_parse_from(["better", "library", "graph", "rust-cli"]).is_ok());
        let parsed_prune = Cli::try_parse_from([
            "better",
            "library",
            "prune",
            "rust-cli",
            "--dry-run",
            "--max-no-effect",
            "0",
        ])
        .unwrap();
        match parsed_prune.command {
            Some(Commands::Library {
                action:
                    LibraryCommand::Prune {
                        domain,
                        dry_run,
                        max_no_effect,
                    },
            }) => {
                assert_eq!(domain, "rust-cli");
                assert!(dry_run);
                assert_eq!(max_no_effect, 0);
            }
            _ => panic!("expected Library Prune command"),
        }

        // Promote into ~/.better/harness succeeds first time, fails without --force second time, succeeds with --force.
        assert_eq!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Promote {
                        domain: "rust-cli".into(),
                        entry: entry.entry_slug.clone(),
                        force: false,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert!(store.home.join("harness/AGENTS.md").is_file());
        assert!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Promote {
                        domain: "rust-cli".into(),
                        entry: entry.entry_slug.clone(),
                        force: false,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .is_err()
        );
        assert_eq!(
            handle_subcommand(
                Commands::Harness {
                    action: HarnessCommand::Promote {
                        domain: "rust-cli".into(),
                        entry: entry.entry_slug,
                        force: true,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn cli_harness_extract_zero_cost_target_resolution_and_non_tty_guard() {
        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let workdir = tmp.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();

        // Target resolution checks: `project` uses project_workdir, `dir:<rel>` uses cli_workdir.
        let hist_workdir = tmp.path().join("historical_repo");
        std::fs::create_dir_all(&hist_workdir).unwrap();
        assert_eq!(
            resolve_extract_target("project", &hist_workdir, &workdir, &store.home).unwrap(),
            hist_workdir.join(".better/harness")
        );
        assert_eq!(
            resolve_extract_target("user", &hist_workdir, &workdir, &store.home).unwrap(),
            store.home.join("harness")
        );
        assert_eq!(
            resolve_extract_target("dir:custom/h", &hist_workdir, &workdir, &store.home).unwrap(),
            workdir.join("custom/h")
        );
        assert!(resolve_extract_target("dir:", &hist_workdir, &workdir, &store.home).is_err());
        assert!(resolve_extract_target("unknown", &hist_workdir, &workdir, &store.home).is_err());

        // Symlinked direct session dir & symlinked config.json are rejected by `resolve_target_session_dir`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let real_sess = tmp.path().join("real_sess_symtest");
            std::fs::create_dir_all(real_sess.join("log")).unwrap();
            std::fs::write(real_sess.join("log/journal.jsonl"), "").unwrap();
            let sym_sess = tmp.path().join("sym_sess");
            symlink(&real_sess, &sym_sess).unwrap();
            let empty_ov = CliOverrides::default();
            assert!(
                resolve_target_session_dir(
                    &store,
                    Some(&sym_sess.display().to_string()),
                    &empty_ov,
                    &workdir,
                    false,
                )
                .is_err()
            );

            let outside_cfg = tmp.path().join("outside_cfg.json");
            std::fs::write(&outside_cfg, "{}").unwrap();
            symlink(&outside_cfg, real_sess.join("config.json")).unwrap();
            assert!(
                resolve_target_session_dir(
                    &store,
                    Some(&real_sess.display().to_string()),
                    &empty_ov,
                    &workdir,
                    false,
                )
                .is_err()
            );
        }

        // Confirmation gate: `--yes` allows apply; without `--yes` in non-TTY fails closed.
        let draft_dir = tmp.path().join("draft/harness");
        let target_dir = tmp.path().join("target/harness");
        assert!(confirm_apply_draft(&target_dir, &draft_dir, true).unwrap());
        if !std::io::stdin().is_terminal() {
            assert!(confirm_apply_draft(&target_dir, &draft_dir, false).is_err());
        }

        // CLI argument parsing for `better harness extract`.
        let parsed = Cli::try_parse_from([
            "better",
            "harness",
            "extract",
            "sess123",
            "--target",
            "user",
            "--apply",
            "--yes",
            "--max-cost",
            "0.25",
            "--max-turns",
            "5",
            "--no-syntax",
        ])
        .unwrap();
        match parsed.command {
            Some(Commands::Harness {
                action:
                    HarnessCommand::Extract {
                        session,
                        target,
                        apply,
                        yes,
                        max_cost,
                        max_turns,
                        no_syntax,
                        ..
                    },
            }) => {
                assert_eq!(session.as_deref(), Some("sess123"));
                assert_eq!(target, "user");
                assert!(apply);
                assert!(yes);
                assert!((max_cost - 0.25).abs() < 1e-9);
                assert_eq!(max_turns, 5);
                assert!(no_syntax);
            }
            _ => panic!("expected Harness Extract command"),
        }

        // Clean session with zero recovery episodes exits 0 without needing any API credentials.
        let clean_sess = tmp.path().join("clean_session");
        std::fs::create_dir_all(clean_sess.join("log")).unwrap();
        let mut clean_tw = better_core::TrajectoryWriter::open(&clean_sess.join("log"), "lead");
        clean_tw.append(
            1,
            None,
            None,
            better_protocol::TrajectoryEvent::ToolCallStarted {
                call_id: "c1".into(),
                tool: "bash".into(),
                command: Some("echo ok".into()),
                args: None,
            },
        );
        clean_tw.append(
            1,
            None,
            None,
            better_protocol::TrajectoryEvent::ToolCallFinished {
                call_id: "c1".into(),
                tool: "bash".into(),
                start_ts_ms: 1,
                end_ts_ms: 2,
                duration_ms: 1,
                is_error: false,
                exit_code: Some(0),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: None,
                child_refs: Vec::new(),
                delta: clean_tw.make_append(Vec::new()),
            },
        );
        let ov = CliOverrides {
            workdir: Some(workdir),
            ..CliOverrides::default()
        };
        let code = handle_subcommand(
            Commands::Harness {
                action: HarnessCommand::Extract {
                    session: Some(clean_sess.display().to_string()),
                    select: SessionSelectArgs::default(),
                    target: "project".into(),
                    out: Some(tmp.path().join("out_unused")),
                    apply: false,
                    yes: false,
                    max_cost: 0.5,
                    max_turns: 4,
                    no_syntax: true,
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);
        assert!(!tmp.path().join("out_unused").exists());
    }

    #[tokio::test]
    async fn cli_task_msg_and_peer_subcommands_end_to_end() {
        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let workdir = tmp.path().join("work");
        std::fs::create_dir_all(&workdir).unwrap();
        let ov = CliOverrides {
            workdir: Some(workdir.clone()),
            ..CliOverrides::default()
        };

        // Verify clap parses `--team`, `--ipc-auto-wake`, flattened `tui` flags, `task`, `msg`, `peer`.
        let parsed_flags = Cli::try_parse_from(["better", "--team", "squad-1", "--ipc-auto-wake"])
            .expect("should parse team & ipc flags");
        assert_eq!(parsed_flags.launch.team.as_deref(), Some("squad-1"));
        assert!(parsed_flags.launch.ipc_auto_wake);

        let parsed_tui = Cli::try_parse_from([
            "better",
            "-m",
            "top-model",
            "--team",
            "top-team",
            "tui",
            "-m",
            "tui-model",
            "--ipc-auto-wake",
        ])
        .expect("should parse flattened tui flags");
        let base_ov = CliOverrides::from_launch(&parsed_tui.launch, parsed_tui.ui_config);
        match parsed_tui.command {
            Some(Commands::Tui { launch }) => {
                let merged = base_ov.merge_launch(launch);
                assert_eq!(merged.model.as_deref(), Some("tui-model"));
                assert_eq!(merged.team.as_deref(), Some("top-team"));
                assert!(merged.ipc_auto_wake);
            }
            _ => panic!("expected Commands::Tui"),
        }

        // Switching `--provider` on `tui` must not inherit incompatible top-level model/api_base/api_key_env.
        let parsed_switch = Cli::try_parse_from([
            "better",
            "--provider",
            "openai",
            "-m",
            "gpt-4o",
            "--api-base",
            "https://custom.openai",
            "--api-key-env",
            "OPENAI_KEY",
            "tui",
            "--provider",
            "anthropic",
        ])
        .expect("should parse provider override");
        let top_ov = CliOverrides::from_launch(&parsed_switch.launch, parsed_switch.ui_config);
        if let Some(Commands::Tui { launch }) = parsed_switch.command {
            let merged = top_ov.merge_launch(launch);
            assert_eq!(merged.provider.as_deref(), Some("anthropic"));
            assert_eq!(merged.model, None);
            assert_eq!(merged.api_base, None);
            assert_eq!(merged.api_key_env, None);
        } else {
            panic!("expected Commands::Tui");
        }

        assert_eq!(derive_team_slug(Some("my-team"), "X").unwrap(), "my-team");
        assert!(derive_team_slug(Some("../bad"), "X").is_err());
        assert_eq!(derive_team_slug(None, "20261206_ABC").unwrap(), "20261206_abc");

        // 1. Task board CLI subcommands: create -> create blocked -> claim -> update -> list -> delete.
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Create {
                        subject: "Step 1".into(),
                        description: "First".into(),
                        blocked_by: vec![],
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Create {
                        subject: "Step 2".into(),
                        description: "Second".into(),
                        blocked_by: vec![1],
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        // Claiming blocked task #2 returns exit code 1.
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Claim {
                        id: 2,
                        owner: "worker-1".into(),
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            1
        );
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Claim {
                        id: 1,
                        owner: "worker-1".into(),
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Update {
                        id: 1,
                        status: Some("completed".into()),
                        owner: None,
                        result: Some("done".into()),
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::List {
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Delete {
                        id: 2,
                        team: Some("demo".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );

        // 2. Mailbox CLI subcommands: msg send -> msg inbox.
        assert_eq!(
            handle_subcommand(
                Commands::Msg {
                    action: MsgCommand::Send {
                        team: Some("demo".into()),
                        args: vec!["worker-1".into(), "hello worker".into()],
                        from: "lead".into(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Msg {
                    action: MsgCommand::Inbox {
                        team: Some("demo".into()),
                        args: vec!["worker-1".into()],
                        unread: true,
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );

        // 3. Peer IPC CLI subcommands against a live IpcServer.
        let srv = IpcServer::start(IpcServerConfig {
            better_home: store.home.clone(),
            session_id: "live-peer-1".into(),
            display_name: None,
            workdir,
            model: "deepseek-chat".into(),
            team: Some("demo".into()),
            session_dir: None,
            bus: better_core::EventBus::new("live-peer-1", 16),
            redactor: SecretRedactor::default(),
            auto_wake: false,
        })
        .await
        .unwrap();

        assert_eq!(
            handle_subcommand(
                Commands::Peer {
                    action: PeerCommand::List,
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Peer {
                    action: PeerCommand::Ping {
                        session_id: "live-peer-1".into(),
                        from: "cli-test".into(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        assert_eq!(
            handle_subcommand(
                Commands::Peer {
                    action: PeerCommand::Send {
                        session_id: "live-peer-1".into(),
                        text: "hello from cli".into(),
                        from: "cli-test".into(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        let received = srv.take_unread_messages();
        assert_eq!(received.len(), 1);
        assert!(received[0].wrapped_text.contains("hello from cli"));
        srv.shutdown().await;
    }

    #[tokio::test]
    async fn cli_depth_slug_sanitization_owner_session_clear_and_msg_guards() {
        // 1. BETTER_AGENT_DEPTH fail-closed parsing (overflow & invalid never reset to 0).
        assert_eq!(parse_agent_depth(None), 0);
        assert_eq!(parse_agent_depth(Some("")), 0);
        assert_eq!(parse_agent_depth(Some("1")), 1);
        assert_eq!(parse_agent_depth(Some("999")), u8::MAX);
        assert_eq!(parse_agent_depth(Some("not-a-number")), DEFAULT_MAX_DEPTH);

        // 2. derive_team_slug never collapses reserved OS names or empty strings into `"default"`.
        assert_eq!(derive_team_slug(None, "CON").unwrap(), "s-con");
        assert_eq!(derive_team_slug(None, "NUL").unwrap(), "s-nul");
        assert_eq!(derive_team_slug(None, "").unwrap(), "s-session");

        // 3. ANSI CSI / OSC / DCS control sequences stripped cleanly from terminal display helpers.
        let dirty = "ok \x1b[31mred\x1b[0m \x1b]52;c;evil\x07 \x1bPdcs\x1b\\ next\nline2\x07";
        let single = sanitize_terminal_preview(dirty, 100);
        assert!(!single.contains('\x1b'));
        assert!(!single.contains('\x07'));
        assert!(!single.contains("evil"));
        assert!(single.contains("red"));
        let multi = sanitize_terminal_multiline(dirty);
        assert!(!multi.contains('\x1b'));
        assert!(!multi.contains('\x07'));
        assert!(multi.contains('\n'));

        // 4. TaskCommand::Update --owner clears stale owner_session_id, and MsgCommand::Send
        //    rejects whitespace-only text & normalizes `leader` -> `lead`.
        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let ov = CliOverrides::default();

        let board = TaskBoard::open(&store.home, "s1").unwrap();
        let t = board.create_task("Task A", "desc", &[]).await.unwrap();
        let _ = board
            .claim_task(t.id, "worker-1", Some("old-sess"), false)
            .await
            .unwrap();
        assert_eq!(
            board
                .get_task(t.id)
                .await
                .unwrap()
                .unwrap()
                .owner_session_id
                .as_deref(),
            Some("old-sess")
        );

        assert_eq!(
            handle_subcommand(
                Commands::Task {
                    action: TaskCommand::Update {
                        id: t.id,
                        status: None,
                        owner: Some("worker-2".into()),
                        result: None,
                        team: Some("s1".into()),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        let updated = board.get_task(t.id).await.unwrap().unwrap();
        assert_eq!(updated.owner.as_deref(), Some("worker-2"));
        assert_eq!(updated.owner_session_id, None);

        let empty_msg_err = handle_subcommand(
            Commands::Msg {
                action: MsgCommand::Send {
                    team: None,
                    args: vec!["s1".into(), "leader".into(), "   ".into()],
                    from: "worker-1".into(),
                },
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap_err();
        assert!(empty_msg_err.to_string().contains("empty"));

        assert_eq!(
            handle_subcommand(
                Commands::Msg {
                    action: MsgCommand::Send {
                        team: None,
                        args: vec!["s1".into(), "leader".into(), "hello lead".into()],
                        from: "worker-1".into(),
                    },
                },
                &store,
                &auth,
                &ov,
            )
            .await
            .unwrap(),
            0
        );
        let mbox = Mailbox::open(&store.home, "s1").unwrap();
        let lead_msgs = mbox.list_all(LEADER_AGENT_NAME).await.unwrap();
        assert_eq!(lead_msgs.len(), 1);
    }

    #[tokio::test]
    async fn cli_phase3_3_login_models_team_session_and_global_flag_consistency() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let tmp = tempdir().unwrap();
        let store = SessionStore::new(tmp.path().join("home"));
        let auth = AuthStore::new(&store.home);
        let workdir = tmp.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();

        // 1. `save_login_credentials`: first login initializes defaults, re-login preserves custom
        //    model, and logging into a second service preserves active provider unless `activate`.
        let ds = service_preset("deepseek").unwrap();
        let oa = service_preset("openai").unwrap();
        let msg1 = save_login_credentials(
            &store,
            &auth,
            ds,
            SecretString::from("sk-ds-first".to_string()),
            false,
        )
        .unwrap();
        assert!(msg1.contains("deepseek-flash"), "msg1={msg1}");
        store
            .update_settings(|s| {
                s.model = "deepseek-v4-pro".to_string();
            })
            .unwrap();
        // Re-login to DeepSeek must preserve custom model `deepseek-v4-pro`.
        let msg2 = save_login_credentials(
            &store,
            &auth,
            ds,
            SecretString::from("sk-ds-rotated".to_string()),
            false,
        )
        .unwrap();
        assert!(msg2.contains("deepseek-v4-pro"), "msg2={msg2}");
        assert_eq!(store.load_settings().unwrap().model, "deepseek-v4-pro");

        // Login to OpenAI without `--use` stores key without clobbering active DeepSeek default.
        let msg3 = save_login_credentials(
            &store,
            &auth,
            oa,
            SecretString::from("sk-oa-key".to_string()),
            false,
        )
        .unwrap();
        assert!(msg3.contains("kept active default"), "msg3={msg3}");
        assert_eq!(store.load_settings().unwrap().model, "deepseek-v4-pro");
        assert!(auth.resolve_key(oa.api_key_env).is_some());

        // Login to OpenAI with `--use` switches active provider/model.
        let _ = save_login_credentials(
            &store,
            &auth,
            oa,
            SecretString::from("sk-oa-key-2".to_string()),
            true,
        )
        .unwrap();
        assert_eq!(store.load_settings().unwrap().provider, oa.provider);

        // 1b. Partial `config.json` (e.g. only trusted_dirs, no credentials) still activates
        //     first-time `better login openai` without requiring `--use`.
        let partial_store = SessionStore::new(tmp.path().join("partial_home"));
        let partial_auth = AuthStore::new(&partial_store.home);
        partial_store.trust_dir(&workdir).unwrap();
        assert!(partial_store.settings_path().is_file());
        let msg_partial = save_login_credentials(
            &partial_store,
            &partial_auth,
            oa,
            SecretString::from("sk-oa-partial".to_string()),
            false,
        )
        .unwrap();
        assert!(msg_partial.contains("set default model"), "msg_partial={msg_partial}");
        assert_eq!(partial_store.load_settings().unwrap().provider, oa.provider);

        // 1c. Local custom `openai-chat` endpoint sharing `DEEPSEEK_API_KEY` must honor `--use`
        //     when logging in to DeepSeek (different `api_base`).
        let local_store = SessionStore::new(tmp.path().join("local_home"));
        let local_auth = AuthStore::new(&local_store.home);
        local_store
            .update_settings(|s| {
                s.provider = ProviderKind::OpenAiChat;
                s.api_base = "http://127.0.0.1:11434/v1".to_string();
                s.api_key_env = "DEEPSEEK_API_KEY".to_string();
                s.model = "llama3".to_string();
            })
            .unwrap();
        let msg_local_keep = save_login_credentials(
            &local_store,
            &local_auth,
            ds,
            SecretString::from("sk-ds-local".to_string()),
            false,
        )
        .unwrap();
        assert!(msg_local_keep.contains("kept active default"));
        assert_eq!(local_store.load_settings().unwrap().model, "llama3");
        let msg_local_switch = save_login_credentials(
            &local_store,
            &local_auth,
            ds,
            SecretString::from("sk-ds-local-2".to_string()),
            true,
        )
        .unwrap();
        assert!(msg_local_switch.contains("switched default"));
        assert_eq!(local_store.load_settings().unwrap().api_base, ds.api_base);
        assert_eq!(local_store.load_settings().unwrap().model, ds.default_model);

        // 1d. Corrupt `auth.json` fails closed on `save_key` instead of wiping stored credentials.
        let corrupt_home = tmp.path().join("corrupt_auth_home");
        std::fs::create_dir_all(&corrupt_home).unwrap();
        std::fs::write(corrupt_home.join("auth.json"), "{not-valid-json").unwrap();
        let corrupt_auth = AuthStore::new(&corrupt_home);
        assert!(
            corrupt_auth
                .save_key("OPENAI_API_KEY", &SecretString::from("sk-x".to_string()))
                .is_err()
        );
        assert_eq!(
            std::fs::read_to_string(corrupt_home.join("auth.json")).unwrap(),
            "{not-valid-json"
        );

        // 2. `better provider list` and live `better models` against local mock `/models` server
        //    verifying keyless loopback does NOT leak cloud `DEEPSEEK_API_KEY` header.
        assert_eq!(
            handle_subcommand(
                Commands::Provider {
                    action: Some(ProviderCommand::List),
                },
                &store,
                &auth,
                &CliOverrides {
                    json_output: true,
                    ..CliOverrides::default()
                },
            )
            .await
            .unwrap(),
            0
        );

        assert!(better_providers::sse::is_loopback("http://127.0.0.2:11434/v1"));
        assert!(better_providers::sse::is_loopback("http://[0:0:0:0:0:0:0:1]:11434/v1"));
        assert!(provider_ui::is_loopback_base("http://127.0.0.2:11434/v1"));

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"data":[{"id":"mock-model-a","context_length":128000}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            req
        });
        let live_ov = CliOverrides {
            json_output: true,
            ..CliOverrides::default()
        };
        assert_eq!(
            handle_subcommand(
                Commands::Models {
                    presets: false,
                    provider: Some("openai-chat".into()),
                    api_base: Some(format!("http://{addr}/v1")),
                    api_key_env: None,
                    model: None,
                },
                &store,
                &auth,
                &live_ov,
            )
            .await
            .unwrap(),
            0
        );
        let received_req = srv.await.unwrap();
        assert!(
            !received_req.to_ascii_lowercase().contains("authorization:"),
            "loopback /models request must not leak cloud API key:\n{received_req}"
        );
        assert!(!received_req.contains("sk-ds-"));

        // 2b. `better mcp list --json` redacts env and header secrets, exposing only key names.
        let mut mcp_map = std::collections::HashMap::new();
        mcp_map.insert(
            "github".to_string(),
            better_session::McpServerConfig {
                command: Some("mcp-github".to_string()),
                args: vec!["--stdio".to_string()],
                env: std::collections::HashMap::from([(
                    "GITHUB_TOKEN".to_string(),
                    "ghp_super_secret_token_999".to_string(),
                )]),
                cwd: None,
                url: None,
                headers: std::collections::HashMap::from([(
                    "Authorization".to_string(),
                    "Bearer super_secret_bearer".to_string(),
                )]),
            },
        );
        let mcp_json_str = serde_json::to_string_pretty(&redacted_mcp_servers_json(&mcp_map)).unwrap();
        assert!(!mcp_json_str.contains("ghp_super_secret_token_999"));
        assert!(!mcp_json_str.contains("super_secret_bearer"));
        assert!(mcp_json_str.contains("GITHUB_TOKEN"));
        assert!(mcp_json_str.contains("Authorization"));

        // 3. Unified `--team` / `--scope` alias on `task`, `--team` + legacy positional on `msg`,
        //    fail-closed empty `--team ""`, global `--team` conflict, and unified `lead` identity.
        assert!(resolve_cli_team(Some(""), Some("prod")).is_err());
        assert!(resolve_cli_team(Some("   "), None).is_err());
        assert!(resolve_cli_team(None, Some("")).is_err());

        let parsed_task =
            Cli::try_parse_from(["better", "task", "list", "--scope", "legacy-team"]).unwrap();
        if let Some(Commands::Task {
            action: TaskCommand::List { team },
        }) = parsed_task.command
        {
            assert_eq!(team.as_deref(), Some("legacy-team"));
        } else {
            panic!("expected TaskCommand::List");
        }
        let parsed_claim = Cli::try_parse_from(["better", "task", "claim", "1"]).unwrap();
        if let Some(Commands::Task {
            action: TaskCommand::Claim { owner, .. },
        }) = parsed_claim.command
        {
            assert_eq!(owner, LEADER_AGENT_NAME);
        } else {
            panic!("expected TaskCommand::Claim");
        }
        let parsed_peer_ping = Cli::try_parse_from(["better", "peer", "ping", "s1"]).unwrap();
        if let Some(Commands::Peer {
            action: PeerCommand::Ping { from, .. },
        }) = parsed_peer_ping.command
        {
            assert_eq!(from, LEADER_AGENT_NAME);
        } else {
            panic!("expected PeerCommand::Ping");
        }
        let parsed_msg =
            Cli::try_parse_from(["better", "msg", "send", "--team", "t9", "worker-1", "hi"])
                .unwrap();
        if let Some(Commands::Msg {
            action: MsgCommand::Send { team, args, from },
        }) = parsed_msg.command
        {
            assert_eq!(from, LEADER_AGENT_NAME);
            assert_eq!(
                parse_msg_send_args(team.as_deref(), None, &args).unwrap(),
                ("t9".into(), "worker-1".into(), "hi".into())
            );
        } else {
            panic!("expected MsgCommand::Send");
        }
        // Conflicting subcommand or global `--team` + legacy positional `<team>` must fail closed.
        assert!(
            parse_msg_send_args(
                Some("t1"),
                None,
                &["t2".into(), "w".into(), "hi".into()]
            )
            .is_err()
        );
        assert!(
            parse_msg_send_args(
                None,
                Some("prod"),
                &["staging".into(), "w".into(), "hi".into()]
            )
            .is_err()
        );
        assert!(
            parse_msg_inbox_args(None, Some("prod"), &["staging".into(), "w".into()]).is_err()
        );

        // 4. `better export` and `better harness extract` honor global and post-subcommand
        //    `--session`/`-c`, reject conflicts, distinguish NotADir, and block symlink escapes.
        let sess_cfg = SessionConfig {
            workdir: workdir.clone(),
            ..SessionConfig::default()
        };
        let (s1_info, s1_dir) = store.create_session(&workdir, &sess_cfg, true).unwrap();
        std::fs::write(
            s1_dir.join("transcript.json"),
            r#"{"items":[{"role":"user","content":"from s1 with sk-ds-rotated"}]}"#,
        )
        .unwrap();
        let (_s2_info, s2_dir) = store.create_session(&workdir, &sess_cfg, true).unwrap();
        std::fs::write(
            s2_dir.join("transcript.json"),
            r#"{"items":[{"role":"user","content":"from s2"}]}"#,
        )
        .unwrap();

        let export_out = tmp.path().join("s1_export.md");
        let ov_s1 = CliOverrides {
            workdir: Some(workdir.clone()),
            session_id: Some(s1_info.id.clone()),
            ..CliOverrides::default()
        };
        assert_eq!(
            handle_subcommand(
                Commands::Export {
                    session: None,
                    select: SessionSelectArgs::default(),
                    format: "md".into(),
                    output: Some(export_out.clone()),
                },
                &store,
                &auth,
                &ov_s1,
            )
            .await
            .unwrap(),
            0
        );
        let exported_txt = std::fs::read_to_string(&export_out).unwrap();
        assert!(exported_txt.contains("from s1"), "global --session ignored:\n{exported_txt}");
        assert!(
            !exported_txt.contains("sk-ds-rotated"),
            "`better export` must redact secrets:\n{exported_txt}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&export_out).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "`better export -o` must enforce 0600 permissions");
        }

        let (_, resolved_extract_dir) =
            resolve_target_session_dir(&store, None, &ov_s1, &workdir, true).unwrap();
        assert_eq!(resolved_extract_dir, s1_dir);
        assert!(
            resolve_target_session_dir(&store, Some(&s1_info.id), &ov_s1, &workdir, true).is_err()
        );

        // Regular file passed to `--session-dir` reports "not a directory" rather than "does not exist".
        let not_a_dir_file = tmp.path().join("regular_file.txt");
        std::fs::write(&not_a_dir_file, "hi").unwrap();
        let err_not_dir = resolve_target_session_dir(
            &store,
            None,
            &CliOverrides {
                session_dir: Some(not_a_dir_file),
                ..CliOverrides::default()
            },
            &workdir,
            true,
        )
        .unwrap_err();
        assert!(
            err_not_dir.to_string().contains("not a directory"),
            "unexpected error: {err_not_dir}"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // Symlinked session dir inside ~/.better/sessions/ is ignored by list_sessions.
            let evil_target = tmp.path().join("external_session");
            std::fs::create_dir_all(&evil_target).unwrap();
            std::fs::write(
                evil_target.join("session.json"),
                serde_json::to_string(&s1_info).unwrap().replace(&s1_info.id, "evil-sym-sess"),
            )
            .unwrap();
            symlink(&evil_target, store.sessions_dir().join("evil-sym-sess")).unwrap();
            assert!(store.find_session("evil-sym-sess").is_none());

            // Real session dir with symlinked `log/` subdir is rejected.
            let sym_log_sess = tmp.path().join("sess_with_sym_log");
            let outside_log = tmp.path().join("outside_log");
            std::fs::create_dir_all(&sym_log_sess).unwrap();
            std::fs::create_dir_all(&outside_log).unwrap();
            std::fs::write(outside_log.join("journal.jsonl"), "").unwrap();
            symlink(&outside_log, sym_log_sess.join("log")).unwrap();
            assert!(
                resolve_target_session_dir(
                    &store,
                    Some(&sym_log_sess.display().to_string()),
                    &CliOverrides::default(),
                    &workdir,
                    true,
                )
                .is_err()
            );
        }

        // 5. Post-subcommand flags parse cleanly, global flag validation rejects unsupported
        //    combinations, and explicit nonexistent `--ui-config` fails closed.
        let custom_ui = tmp.path().join("custom_ui.toml");
        let ui_ov = CliOverrides {
            ui_config: Some(custom_ui.clone()),
            ..CliOverrides::default()
        };
        assert_eq!(
            handle_subcommand(
                Commands::Ui {
                    action: UiCommand::Init { force: false },
                },
                &store,
                &auth,
                &ui_ov,
            )
            .await
            .unwrap(),
            0
        );
        assert!(custom_ui.is_file(), "`better ui init` must honor `--ui-config`");
        assert!(
            UiSpec::load_explicit_or_default(
                Some(&tmp.path().join("does_not_exist.toml")),
                &custom_ui
            )
            .is_err()
        );

        // Post-subcommand placement must parse and pass validation.
        for argv in [
            vec!["better", "models", "--json"],
            vec!["better", "models", "--presets", "--json"],
            vec!["better", "models", "--provider", "openai"],
            vec!["better", "provider", "list", "--json"],
            vec!["better", "provider", "--ui-config", "/tmp/a.toml"],
            vec!["better", "ui", "path", "--ui-config", "/tmp/a.toml"],
            vec!["better", "sessions", "--json", "--limit", "10", "-C", "/tmp"],
            vec!["better", "task", "list", "--json"],
            vec!["better", "msg", "inbox", "--json", "lead"],
            vec!["better", "peer", "list", "--json"],
            vec!["better", "mcp", "list", "--json"],
            vec!["better", "export", "--session", "abc"],
            vec!["better", "export", "-c"],
            vec!["better", "harness", "extract", "--session", "abc"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            validate_cli_global_flags(&parsed)
                .unwrap_or_else(|e| panic!("failed validation for {argv:?}: {e}"));
        }

        // Unsupported flag combinations fail closed with explicit, accurate errors.
        for argv in [
            vec!["better", "-p", "hi", "sessions"],
            vec!["better", "--stdio-protocol", "sessions"],
            vec!["better", "--stdio-protocol", "--json"],
            vec!["better", "--stdio-protocol", "--ui-config", "/tmp/a.toml"],
            vec!["better", "-p", "hi", "--json", "--ui-config", "/tmp/a.toml"],
            vec!["better", "--json", "login", "deepseek"],
            vec!["better", "--json"],
            vec!["better", "--ui-config", "/tmp/a.toml", "sessions"],
            vec!["better", "--ui-config", "/tmp/a.toml", "tui"],
            vec!["better", "--provider", "openai", "models", "--presets"],
            vec!["better", "models", "--presets", "--provider", "openai"],
            vec!["better", "--session", "s1", "login", "deepseek"],
            vec!["better", "--max-turns", "2", "harness", "extract"],
            vec!["better", "-C", "/tmp", "models"],
            vec!["better", "--harness", "/tmp/h", "harness", "extract"],
            vec!["better", "-C", "/a", "sessions", "-C", "/b"],
            vec!["better", "--provider", "openai", "models", "--provider", "anthropic"],
            vec!["better", "--session", "s1", "tui", "--session", "s2"],
            vec!["better", "--harness", "/h1", "harness", "validate", "/h2"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("expected clap parse for {argv:?}: {e}"));
            assert!(
                validate_cli_global_flags(&parsed).is_err(),
                "expected validation failure for {argv:?}"
            );
        }

        // Cross-level `--team` conflict fails closed.
        assert!(resolve_cli_team(Some("team-b"), Some("team-a")).is_err());
        assert_eq!(resolve_cli_team(Some("same"), Some("same")).unwrap(), "same");

        // `merge_launch` preserves top-level `--api-base` / `-m` when top-level `--provider` is omitted.
        let top_base = CliOverrides {
            api_base: Some("http://127.0.0.1:11434/v1".into()),
            model: Some("llama3".into()),
            ..CliOverrides::default()
        };
        let merged_models = top_base.merge_launch(SessionLaunchArgs {
            provider: Some("openai-chat".into()),
            ..SessionLaunchArgs::default()
        });
        assert_eq!(
            merged_models.api_base.as_deref(),
            Some("http://127.0.0.1:11434/v1")
        );
        assert_eq!(merged_models.model.as_deref(), Some("llama3"));

        // `build_resume_overrides` clears `api_key_env` when switching `--api-base` to loopback.
        let loopback_ov = CliOverrides {
            api_base: Some("http://127.0.0.1:11434/v1".into()),
            ..CliOverrides::default()
        };
        let loopback_cfg = build_session_config(
            &store.load_settings().unwrap(),
            &loopback_ov,
            workdir.clone(),
            store.home.clone(),
        )
        .unwrap();
        assert!(loopback_cfg.api_key_env.is_empty());
        let resume_ov = build_resume_overrides(&loopback_ov, &loopback_cfg);
        assert_eq!(resume_ov.api_key_env.as_deref(), Some(""));

        // Non-loopback `--api-base` must NOT clear a resumed cloud session's `api_key_env` even
        // when global settings have an empty `api_key_env` (e.g. local Ollama default).
        let remote_ov = CliOverrides {
            api_base: Some("https://proxy.example.com/v1".into()),
            ..CliOverrides::default()
        };
        let mut empty_env_cfg = loopback_cfg.clone();
        empty_env_cfg.api_base = "https://proxy.example.com/v1".into();
        empty_env_cfg.api_key_env.clear();
        let remote_resume = build_resume_overrides(&remote_ov, &empty_env_cfg);
        assert_eq!(remote_resume.api_key_env, None);

        // `better --api-key-env MY_KEY export` is accepted by global flag validation.
        let export_cli =
            Cli::try_parse_from(["better", "--api-key-env", "MY_KEY", "export"]).unwrap();
        assert!(validate_cli_global_flags(&export_cli).is_ok());

        // `is_loopback` handles IPv4-mapped IPv6 and trailing-dot localhost, and rejects non-HTTP(S).
        assert!(better_providers::sse::is_loopback(
            "http://[::ffff:127.0.0.1]:11434/v1"
        ));
        assert!(better_providers::sse::is_loopback(
            "http://localhost.:11434/v1"
        ));
        assert!(!better_providers::sse::is_loopback("file://localhost/etc/passwd"));
        assert!(!better_providers::sse::is_loopback("ftp://127.0.0.1/v1"));

        // JSON `--ui-config` with `null` optional fields loads cleanly.
        let null_json_ui = tmp.path().join("null_fields.json");
        std::fs::write(
            &null_json_ui,
            r#"{"elements":{"prompt":{"style":null,"template":"> "}}}"#,
        )
        .unwrap();
        assert!(UiSpec::load_explicit_or_default(Some(&null_json_ui), &custom_ui).is_ok());

        let bad_nested_json =
            Cli::try_parse_from(["better", "task", "create", "demo", "--json"]).unwrap();
        let nested_err = validate_cli_global_flags(&bad_nested_json).unwrap_err();
        assert!(
            nested_err.to_string().contains("task create"),
            "expected nested subcommand label in error: {nested_err}"
        );
    }

    #[tokio::test]
    async fn cli_fork_subcommand_creates_independent_session_at_explicit_seq() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let workdir = tmp.path().join("repo");
        std::fs::create_dir_all(&workdir).unwrap();
        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);

        let (src_info, src_dir) = store
            .create_session(&workdir, &SessionConfig::default(), true)
            .unwrap();
        std::fs::create_dir_all(src_dir.join("log")).unwrap();
        let mut tw = better_core::TrajectoryWriter::open(&src_dir.join("log"), "lead");
        tw.append(
            0,
            None,
            None,
            better_protocol::TrajectoryEvent::SessionStarted {
                session_id: src_info.id.clone(),
                workdir: workdir.display().to_string(),
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                api_base: Some("https://api.deepseek.com/v1".into()),
                api_key_env: Some("DEEPSEEK_API_KEY".into()),
                harness_digest: None,
                forked_from: None,
            },
        );
        tw.append(
            1,
            None,
            None,
            better_protocol::TrajectoryEvent::UserInput {
                text: "first step".into(),
                images: 0,
                delta: tw.make_append(vec![serde_json::json!({"role": "user", "content": "first step"})]),
            },
        );
        tw.append(
            2,
            None,
            None,
            better_protocol::TrajectoryEvent::UserInput {
                text: "second step".into(),
                images: 0,
                delta: tw.make_append(vec![serde_json::json!({"role": "user", "content": "second step"})]),
            },
        );

        let ov = CliOverrides {
            workdir: Some(workdir.clone()),
            json_output: true,
            ..CliOverrides::default()
        };
        let code = handle_subcommand(
            Commands::Fork {
                session: Some(src_info.id.clone()),
                select: SessionSelectArgs::default(),
                seq: Some(2),
                name: Some("CLI Branch".into()),
                model: Some("deepseek-reasoner".into()),
            },
            &store,
            &auth,
            &ov,
        )
        .await
        .unwrap();
        assert_eq!(code, 0);

        let (fork_info, fork_dir) = store.find_session("CLI Branch").expect("forked session");
        assert_ne!(fork_info.id, src_info.id);
        assert_eq!(
            fork_info.forked_from.as_ref().unwrap().source_event_seq,
            2
        );
        let cfg: SessionConfig =
            serde_json::from_str(&std::fs::read_to_string(fork_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(cfg.model, "deepseek-reasoner");
        let tx: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fork_dir.join("transcript.json")).unwrap())
                .unwrap();
        assert_eq!(tx["items"].as_array().unwrap().len(), 1);
    }
}
