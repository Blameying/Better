//! Unified in-process runtime for one-shot sync subagents, one-shot background subagents
//! (with auto-resume via `send_message`), and persistent teammates (mailbox + DAG task board loop).

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use better_core::tools::{AgentIdentity, AgentTool, CostBudget};
use better_core::{
    AgentEngine, AgentHandle, CredentialResolver, EventBus, SessionConfig, TurnCompletion,
};
use better_harness::{HarnessTree, parse_sub_agent_doc};
use better_protocol::{AgentEvent, ClientCommand, RunStatus};
use better_providers::{ProviderKind, SharedProviderFactory};
use better_session::{
    IsolatedWorkspace, IsolationOptions, PersistedWorktree, SecretRedactor,
    capture_git_diff_from_base, service_preset, service_presets,
};
use chrono::Utc;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, Notify, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::storage::{
    ClaimOutcome, Mailbox, MailboxKind, MailboxMessage, TaskBoard, TaskItem, TaskPatch, TaskStatus,
    validate_slug,
};
use crate::tools::build_team_tools;

/// Maximum simultaneously active (`Running`, `Idle`, or `Reserved`) managed agents per runtime.
pub const MAX_CONCURRENT_AGENTS: usize = 16;
/// Maximum total agents spawned in a single runtime lifetime.
pub const MAX_TOTAL_AGENTS: usize = 64;
/// Default recursion depth cap (`0` = main session can spawn depth `1`; depth `1` cannot spawn depth `2`).
pub const DEFAULT_MAX_DEPTH: u8 = 1;
/// Default turn limit for spawned subagents when not explicitly specified.
pub const DEFAULT_SUBAGENT_MAX_TURNS: u64 = 20;
/// Maximum allowed `max_turns` for a spawned subagent.
pub const MAX_SUBAGENT_TURNS: u64 = 200;
/// Fallback poll interval for persistent teammates to notice cross-process inbox or `board.json` updates.
const TEAMMATE_FALLBACK_POLL: Duration = Duration::from_millis(500);
/// Reserved agent names that cannot be assigned to spawned workers.
const RESERVED_AGENT_NAMES: &[&str] = &["lead", "leader", "all", "system", "broadcast", "ipc"];
/// Canonical mailbox/sender slug for the root leader session (matches `AgentIdentity::root().name`).
pub const LEADER_AGENT_NAME: &str = "lead";

struct AbortOnDrop(JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Cross-session IPC delivery hook implemented by `crate::ipc::IpcClient` in Phase 7C.
#[async_trait]
pub trait IpcDelivery: Send + Sync {
    async fn send_to_session(
        &self,
        target_session: &str,
        from_session: &str,
        text: &str,
    ) -> Result<String>;
}

/// Workspace isolation mode for a spawned agent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IsolationMode {
    /// Share parent's working directory (fast default).
    #[default]
    Inherit,
    /// Isolate inside a detached Git worktree (or bounded directory snapshot for non-Git workdirs).
    Worktree,
}

impl IsolationMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "inherit" => Ok(Self::Inherit),
            "worktree" => Ok(Self::Worktree),
            other => bail!("invalid isolation mode `{other}` (expected `inherit` or `worktree`)"),
        }
    }
}

/// Execution mode of a managed agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    Sync,
    Background,
    Persistent,
}

impl AgentMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Background => "background",
            Self::Persistent => "persistent",
        }
    }
}

/// Lifecycle state of a managed agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentState {
    Running,
    Idle,
    Finished,
    Stopped,
    Failed,
}

impl AgentState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Idle => "idle",
            Self::Finished => "finished",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Running | Self::Idle)
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Finished | Self::Stopped | Self::Failed)
    }
}

/// Request parameters for spawning a subagent or persistent teammate.
#[derive(Debug, Clone, Default)]
pub struct SpawnRequest {
    pub name: Option<String>,
    pub prompt: String,
    pub profile: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub isolation: Option<IsolationMode>,
    pub background: Option<bool>,
    pub persistent: bool,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub task_id: Option<u64>,
    pub parent_call_id: Option<String>,
}

/// Observable snapshot of a managed agent (returned by `list`, `status`, `wait`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentSnapshot {
    pub agent_id: String,
    pub name: String,
    pub role: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    pub mode: AgentMode,
    pub state: AgentState,
    pub workdir: PathBuf,
    pub session_dir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_status: Option<RunStatus>,
    pub summary: String,
    pub cost_usd: f64,
    pub turns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<PathBuf>,
    #[serde(default)]
    pub changed_files: Vec<String>,
    pub updated_at: String,
}

fn is_fatal_status(status: RunStatus) -> bool {
    matches!(
        status,
        RunStatus::Error
            | RunStatus::StoppedMaxCost
            | RunStatus::ContextFull
            | RunStatus::StoppedRefusal
    )
}

fn sanitize_cost_usd(cost: f64) -> f64 {
    if cost.is_finite() && cost >= 0.0 {
        cost
    } else {
        0.0
    }
}

/// Cancels a `Sync` subagent if the caller awaiting `spawn_agent` drops its future early.
struct SyncCancelGuard {
    stop_token: CancellationToken,
    handle: AgentHandle,
    armed: bool,
}

impl Drop for SyncCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.stop_token.cancel();
            self.handle.cancel_active_turn();
        }
    }
}

impl AgentSnapshot {
    /// Full-field display/state equality using bitwise `f64` comparison so `NaN` never causes
    /// missed dirty updates.
    pub fn same_as(&self, other: &Self) -> bool {
        self.agent_id == other.agent_id
            && self.name == other.name
            && self.role == other.role
            && self.provider == other.provider
            && self.model == other.model
            && self.mode == other.mode
            && self.state == other.state
            && self.workdir == other.workdir
            && self.session_dir == other.session_dir
            && self.last_status == other.last_status
            && self.summary == other.summary
            && self.cost_usd.to_bits() == other.cost_usd.to_bits()
            && self.turns == other.turns
            && self.worktree_branch == other.worktree_branch
            && self.worktree_path == other.worktree_path
            && self.changed_files == other.changed_files
            && self.updated_at == other.updated_at
    }

    /// Monotonically apply a live `MeterSnapshot` onto this snapshot, clamping non-finite or
    /// negative costs to `0.0` at the single authoritative source.
    pub fn apply_meter(&mut self, meter: &better_protocol::MeterSnapshot) {
        if let Some(cost) = meter.cost_usd
            && cost.is_finite()
            && cost >= 0.0
        {
            self.cost_usd = sanitize_cost_usd(self.cost_usd).max(cost);
        }
        self.turns = self.turns.max(meter.turn);
        if self.model.is_empty() && !meter.model.is_empty() {
            self.model = meter.model.clone();
        }
        if self.provider.is_empty() && !meter.provider.is_empty() {
            self.provider = meter.provider.clone();
        }
        self.updated_at = Utc::now().to_rfc3339();
    }

    /// Apply authoritative non-lossy `SessionMetrics` onto this snapshot.
    pub fn apply_metrics(&mut self, m: &better_core::SessionMetrics) {
        let next_cost = sanitize_cost_usd(m.cost_usd);
        self.cost_usd = sanitize_cost_usd(self.cost_usd).max(next_cost);
        self.turns = self.turns.max(m.turn);
        if self.model.is_empty() && !m.model.is_empty() {
            self.model = m.model.clone();
        }
        if self.provider.is_empty() && !m.provider.is_empty() {
            self.provider = m.provider.clone();
        }
        self.updated_at = Utc::now().to_rfc3339();
    }
}

/// Result returned by `TeamRuntime::spawn_agent`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpawnOutcome {
    pub agent_id: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub model: String,
    pub mode: AgentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<RunStatus>,
    pub summary: String,
    pub cost_usd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_path: Option<PathBuf>,
    #[serde(default)]
    pub changed_files: Vec<String>,
}

/// Action requested via `manage_agent`.
#[derive(Debug, Clone)]
pub enum ManageAction {
    List,
    Status {
        agent_id: String,
    },
    Wait {
        agent_id: String,
        timeout_s: u64,
    },
    Stop {
        agent_id: String,
        graceful: bool,
    },
}

/// Configuration for constructing a `TeamRuntime`.
pub struct TeamRuntimeConfig {
    pub session_id: String,
    pub team_name: String,
    pub task_scope: String,
    pub better_home: PathBuf,
    pub parent_workdir: PathBuf,
    pub parent_session_dir: PathBuf,
    pub parent_cfg: SessionConfig,
    pub parent_harness_tree: Option<HarnessTree>,
    pub parent_harness_snapshot_dir: Option<PathBuf>,
    pub provider_factory: SharedProviderFactory,
    pub credentials: Arc<dyn CredentialResolver>,
    pub parent_bus: EventBus,
    pub shared_budget: Option<Arc<CostBudget>>,
    pub redactor: SecretRedactor,
    pub max_depth: u8,
    pub ipc_delivery: Option<Arc<dyn IpcDelivery>>,
}

struct ManagedAgentEntry {
    snapshot_tx: watch::Sender<AgentSnapshot>,
    event_bus: EventBus,
    stop_token: CancellationToken,
    handle: Option<AgentHandle>,
    join: Option<JoinHandle<()>>,
    generation: u64,
    mode: AgentMode,
    isolation: IsolationMode,
    persisted_worktree: Option<PersistedWorktree>,
    child_cfg: SessionConfig,
    child_depth: u8,
    disable_bash: bool,
    allowed_tools: Option<Vec<String>>,
    disallowed_tools: Option<Vec<String>>,
    role_prompt_append: String,
    /// True while a one-shot agent auto-resume is actively starting up.
    resuming: bool,
    /// Messages addressed to this agent while a concurrent one-shot auto-resume is starting up.
    pending_resume_messages: Vec<(String, String)>,
    /// Monotonic counter incremented when a message is delivered to a persistent teammate's mailbox.
    inbox_seq: u64,
}

enum AgentSlot {
    /// Atomically reserved during spawn setup (counted toward total and concurrent caps).
    Reserved,
    Active(Box<ManagedAgentEntry>),
}

impl AgentSlot {
    fn is_active(&self) -> bool {
        match self {
            Self::Reserved => true,
            Self::Active(entry) => entry.snapshot_tx.borrow().state.is_active(),
        }
    }

    fn as_active(&self) -> Option<&ManagedAgentEntry> {
        match self {
            Self::Reserved => None,
            Self::Active(entry) => Some(entry),
        }
    }

    fn as_active_mut(&mut self) -> Option<&mut ManagedAgentEntry> {
        match self {
            Self::Reserved => None,
            Self::Active(entry) => Some(entry),
        }
    }
}

/// Unified runtime coordinating parallel subagents, background workers, persistent teammates,
/// shared mailbox, shared DAG task board, and optional cross-session IPC delivery.
pub struct TeamRuntime {
    cfg: TeamRuntimeConfig,
    parent_cfg: StdMutex<SessionConfig>,
    redactor: StdRwLock<SecretRedactor>,
    project_instructions: StdRwLock<Option<String>>,
    task_board: TaskBoard,
    mailbox: Mailbox,
    task_board_notify: Arc<Notify>,
    activity_tx: Arc<watch::Sender<u64>>,
    lifecycle_cancel: CancellationToken,
    parent_handle: StdMutex<Option<AgentHandle>>,
    ipc_delivery: StdMutex<Option<Arc<dyn IpcDelivery>>>,
    agents: Arc<AsyncMutex<HashMap<String, AgentSlot>>>,
    next_agent_seq: AtomicU64,
    next_generation: AtomicU64,
}

impl TeamRuntime {
    pub fn new(cfg: TeamRuntimeConfig) -> Result<Arc<Self>> {
        validate_slug(&cfg.team_name).context("invalid team name")?;
        validate_slug(&cfg.task_scope).context("invalid task scope")?;

        let task_board = TaskBoard::open(&cfg.better_home, &cfg.task_scope)?;
        let mailbox = Mailbox::open(&cfg.better_home, &cfg.team_name)?;
        let ipc_delivery = cfg.ipc_delivery.clone();
        let parent_cfg = cfg.parent_cfg.clone();
        let redactor = cfg.redactor.clone();

        let (activity_tx, _) = watch::channel(0u64);
        Ok(Arc::new(Self {
            cfg,
            parent_cfg: StdMutex::new(parent_cfg),
            redactor: StdRwLock::new(redactor),
            project_instructions: StdRwLock::new(None),
            task_board,
            mailbox,
            task_board_notify: Arc::new(Notify::new()),
            activity_tx: Arc::new(activity_tx),
            lifecycle_cancel: CancellationToken::new(),
            parent_handle: StdMutex::new(None),
            ipc_delivery: StdMutex::new(ipc_delivery),
            agents: Arc::new(AsyncMutex::new(HashMap::new())),
            next_agent_seq: AtomicU64::new(0),
            next_generation: AtomicU64::new(0),
        }))
    }

    /// Synchronize the parent session's active model/provider after a runtime `/model` or `/provider`
    /// switch so newly spawned subagents inherit the latest parent model by default.
    pub fn sync_parent_model(
        &self,
        model: &str,
        provider: Option<ProviderKind>,
        api_base: Option<&str>,
        api_key_env: Option<&str>,
    ) {
        let env_to_register = if let Ok(mut guard) = self.parent_cfg.lock() {
            if !model.trim().is_empty() {
                guard.model = model.trim().to_string();
                guard.pricing_per_token = None;
                guard.context_window = None;
            }
            if let Some(kind) = provider {
                let kind_changed = guard.provider != kind;
                guard.provider = kind;
                if kind_changed && api_base.is_none() {
                    guard.api_base = kind.default_api_base().to_string();
                }
                if kind_changed && api_key_env.is_none() {
                    guard.api_key_env = kind.default_api_key_env().to_string();
                }
            }
            if let Some(base) = api_base.map(str::trim).filter(|s| !s.is_empty()) {
                guard.api_base = base.to_string();
            }
            if let Some(env_name) = api_key_env.map(str::trim).filter(|s| !s.is_empty()) {
                guard.api_key_env = env_name.to_string();
            }
            Some(guard.api_key_env.clone())
        } else {
            None
        };
        if let Some(env_name) = env_to_register
            && let Some(key) = self.cfg.credentials.resolve(&env_name)
        {
            self.register_secret(&key);
        }
    }

    /// Return service preset IDs (never secret values) whose API keys are currently available
    /// in environment variables or `~/.better/auth.json` (using a single batch check).
    pub fn configured_provider_presets(&self) -> Vec<&'static str> {
        let env_names: Vec<&str> = service_presets().iter().map(|p| p.api_key_env).collect();
        let configured: HashSet<String> = self
            .cfg
            .credentials
            .configured_env_names(&env_names)
            .into_iter()
            .collect();
        service_presets()
            .iter()
            .filter(|p| configured.contains(p.api_key_env))
            .map(|p| p.id)
            .collect()
    }

    /// Update the trusted project instructions (`AGENTS.md` / `CLAUDE.md`) forwarded into newly
    /// spawned subagent system prompts (e.g. on boot and after `/trust`).
    pub fn set_project_instructions(&self, instructions: Option<String>) {
        if let Ok(mut guard) = self.project_instructions.write() {
            *guard = instructions.filter(|s| !s.trim().is_empty());
        }
    }

    /// Return whether the specified managed agent has the `bash` tool enabled (defaults to `true`
    /// when unknown so callers degrade safely).
    pub async fn agent_has_bash(&self, agent_id: &str) -> bool {
        let guard = self.agents.lock().await;
        guard
            .get(agent_id)
            .and_then(AgentSlot::as_active)
            .map(|e| !e.disable_bash)
            .unwrap_or(true)
    }

    /// Return `true` when `agent_id` corresponds to a registered subagent/teammate slot.
    pub async fn has_registered_agent(&self, agent_id: &str) -> bool {
        let trimmed = agent_id.trim();
        let guard = self.agents.lock().await;
        guard.contains_key(trimmed)
    }

    /// Dynamically register a runtime-resolved secret with the shared redactor so cross-provider
    /// API keys added after startup are always scrubbed from summaries, mailboxes, and tasks.
    pub fn register_secret(&self, secret: &SecretString) {
        if let Ok(mut guard) = self.redactor.write() {
            guard.add_secret(secret.expose_secret());
        }
    }

    /// Redact known secrets and token patterns from text using the live redactor.
    pub fn redact(&self, text: &str) -> String {
        if let Ok(guard) = self.redactor.read() {
            guard.redact(text)
        } else {
            self.cfg.redactor.redact(text)
        }
    }

    /// Clone a point-in-time snapshot of the live `SecretRedactor` (including dynamically
    /// registered secrets from mid-session `/provider` or `/model` switches).
    pub fn redactor_snapshot(&self) -> SecretRedactor {
        if let Ok(guard) = self.redactor.read() {
            guard.clone()
        } else {
            self.cfg.redactor.clone()
        }
    }

    /// Build a merged `SecretRedactor` combining this runtime's accumulated session secrets
    /// (preserving keys from earlier `/provider` or `/model` switches) with fresh secrets loaded
    /// from `auth` and any extra `api_key_env` names (catching key rotations and external logins).
    pub fn merged_redactor(
        &self,
        auth: Option<&better_session::AuthStore>,
        extra_key_envs: &[&str],
    ) -> SecretRedactor {
        let extra = match auth {
            Some(store) => crate::collect_extra_secrets(store, extra_key_envs),
            None => extra_key_envs
                .iter()
                .filter_map(|name| std::env::var(name).ok())
                .filter(|v| !v.trim().is_empty())
                .collect(),
        };
        let mut redactor = SecretRedactor::from_auth_and_env(auth, &extra);
        redactor.merge_from(&self.redactor_snapshot());
        redactor
    }

    pub fn session_id(&self) -> &str {
        &self.cfg.session_id
    }

    pub fn team_name(&self) -> &str {
        &self.cfg.team_name
    }

    pub fn task_scope(&self) -> &str {
        &self.cfg.task_scope
    }

    pub fn max_depth(&self) -> u8 {
        self.cfg.max_depth
    }

    pub fn task_board(&self) -> &TaskBoard {
        &self.task_board
    }

    pub fn mailbox(&self) -> &Mailbox {
        &self.mailbox
    }

    pub fn parent_bus(&self) -> &EventBus {
        &self.cfg.parent_bus
    }

    /// Attach the parent session's `AgentHandle` after `AgentEngine::spawn()` so background
    /// completions can push `ClientCommand::InjectNotification` into the leader's inbox.
    pub fn attach_parent_handle(&self, handle: AgentHandle) {
        if let Ok(mut guard) = self.parent_handle.lock() {
            *guard = Some(handle);
        }
    }

    /// Attach or replace the cross-session IPC delivery implementation (wired in Phase 7C).
    pub fn set_ipc_delivery(&self, delivery: Arc<dyn IpcDelivery>) {
        if let Ok(mut guard) = self.ipc_delivery.lock() {
            *guard = Some(delivery);
        }
    }

    /// Subscribe to a zero-clone monotonic activity counter bumped whenever any subagent emits an
    /// event, updates its snapshot, or the team task board / mailbox changes.
    pub fn subscribe_activity(&self) -> watch::Receiver<u64> {
        self.activity_tx.subscribe()
    }

    fn bump_activity(&self) {
        self.activity_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    fn update_snapshot(
        &self,
        tx: &watch::Sender<AgentSnapshot>,
        f: impl FnOnce(&mut AgentSnapshot),
    ) {
        tx.send_modify(f);
        self.bump_activity();
    }

    /// Wake any idle persistent teammates waiting for newly created or unblocked tasks.
    pub fn notify_task_board_changed(&self, task_id: u64, status: &str, owner: Option<String>) {
        self.cfg.parent_bus.emit(AgentEvent::TaskBoardChanged {
            scope: self.cfg.task_scope.clone(),
            task_id,
            status: status.to_string(),
            owner,
        });
        self.task_board_notify.notify_waiters();
        self.bump_activity();
    }

    /// Number of currently active (`Running`, `Idle`, or `Reserved`) managed agents.
    pub async fn active_agent_count(&self) -> usize {
        let guard = self.agents.lock().await;
        guard.values().filter(|slot| slot.is_active()).count()
    }

    /// Wait until all active background (non-persistent) agents finish or `timeout` elapses.
    /// Useful for headless mode draining before process exit.
    pub async fn wait_for_background_agents(&self, timeout: Duration) -> bool {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let receivers: Vec<watch::Receiver<AgentSnapshot>> = {
                let guard = self.agents.lock().await;
                guard
                    .values()
                    .filter_map(AgentSlot::as_active)
                    .filter(|e| e.mode == AgentMode::Background)
                    .map(|e| e.snapshot_tx.subscribe())
                    .filter(|rx| rx.borrow().state.is_active())
                    .collect()
            };
            if receivers.is_empty() {
                return true;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline - now;
            let mut rx = receivers.into_iter().next().unwrap();
            let _ = tokio::time::timeout(remaining.min(Duration::from_millis(250)), rx.changed())
                .await;
        }
    }

    /// Return current snapshots of all managed agents sorted by agent ID.
    pub async fn list_agents(&self) -> Vec<AgentSnapshot> {
        self.list_agents_with_gen()
            .await
            .into_iter()
            .map(|(_, s)| s)
            .collect()
    }

    /// Return `(generation, AgentSnapshot)` pairs for all managed agents in a single lock acquisition.
    pub async fn list_agents_with_gen(&self) -> Vec<(u64, AgentSnapshot)> {
        let guard = self.agents.lock().await;
        let mut list: Vec<(u64, AgentSnapshot)> = guard
            .values()
            .filter_map(AgentSlot::as_active)
            .map(|entry| (entry.generation, entry.snapshot_tx.borrow().clone()))
            .collect();
        list.sort_by(|a, b| a.1.agent_id.cmp(&b.1.agent_id));
        list
    }

    /// Return snapshot for a single managed agent.
    pub async fn agent_status(&self, agent_id: &str) -> Result<AgentSnapshot> {
        let guard = self.agents.lock().await;
        let entry = guard
            .get(agent_id)
            .and_then(AgentSlot::as_active)
            .ok_or_else(|| anyhow!("unknown agent `{agent_id}`"))?;
        Ok(entry.snapshot_tx.borrow().clone())
    }

    /// Subscribe to a managed agent's live `better-protocol` event stream (e.g. for TUI split panes).
    pub async fn subscribe_agent_events(
        &self,
        agent_id: &str,
    ) -> Option<tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>> {
        self.subscribe_agent_events_with_gen(agent_id)
            .await
            .map(|(_, rx)| rx)
    }

    /// Subscribe to a managed agent's live `better-protocol` event stream together with its
    /// monotonically increasing generation counter (bumps whenever a finished agent is auto-resumed).
    pub async fn subscribe_agent_events_with_gen(
        &self,
        agent_id: &str,
    ) -> Option<(u64, tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>)> {
        let guard = self.agents.lock().await;
        let entry = guard.get(agent_id).and_then(AgentSlot::as_active)?;
        Some((entry.generation, entry.event_bus.subscribe()))
    }

    /// Return the current generation counter of a managed agent.
    pub async fn agent_generation(&self, agent_id: &str) -> Option<u64> {
        let guard = self.agents.lock().await;
        let entry = guard.get(agent_id).and_then(AgentSlot::as_active)?;
        Some(entry.generation)
    }

    /// Subscribe to snapshot watch updates for a managed agent.
    pub async fn subscribe_agent_snapshot(
        &self,
        agent_id: &str,
    ) -> Option<watch::Receiver<AgentSnapshot>> {
        let guard = self.agents.lock().await;
        let entry = guard.get(agent_id).and_then(AgentSlot::as_active)?;
        Some(entry.snapshot_tx.subscribe())
    }

    /// Spawn a subagent (sync or background) or a persistent teammate.
    pub async fn spawn_agent(
        self: &Arc<Self>,
        req: SpawnRequest,
        caller: &AgentIdentity,
        turn_cancel: CancellationToken,
    ) -> Result<SpawnOutcome> {
        if self.lifecycle_cancel.is_cancelled() {
            bail!("team runtime is shutting down");
        }
        if caller.depth >= self.cfg.max_depth {
            bail!(
                "subagent recursion depth limit reached (depth={}, max_depth={})",
                caller.depth,
                self.cfg.max_depth
            );
        }
        let prompt = req.prompt.trim().to_string();
        if prompt.is_empty() {
            bail!("spawn_agent prompt must not be empty");
        }
        if let Some(mt) = req.max_turns
            && (mt == 0 || mt > MAX_SUBAGENT_TURNS)
        {
            bail!("max_turns must be between 1 and {MAX_SUBAGENT_TURNS} (got {mt})");
        }
        if let Some(cost) = req.max_cost_usd
            && (!cost.is_finite() || cost <= 0.0)
        {
            bail!("max_cost_usd must be a positive finite number (got {cost})");
        }

        // Load optional subagent profile from parent's frozen HarnessTree.
        let (profile_meta, profile_body) = match req.profile.as_deref() {
            Some(raw_profile) if !raw_profile.trim().is_empty() => {
                let slug = raw_profile.trim();
                validate_slug(slug).context("invalid subagent profile")?;
                let tree = self.cfg.parent_harness_tree.as_ref().ok_or_else(|| {
                    anyhow!(
                        "subagent profile `{slug}` requested, but no frozen harness tree is loaded"
                    )
                })?;
                let rel = format!("sub_agents/{slug}/AGENT.md");
                let raw_doc = tree
                    .get(&rel)
                    .ok_or_else(|| anyhow!("unknown subagent profile `{slug}` ({rel} not found)"))?;
                let (meta, body) = parse_sub_agent_doc(raw_doc)
                    .map_err(|e| anyhow!("failed to parse subagent profile `{rel}`: {e}"))?;
                (Some(meta), Some(body.to_string()))
            }
            _ => (None, None),
        };

        // Determine execution mode, isolation, model, and budget caps.
        let isolation = match req.isolation {
            Some(mode) => mode,
            None => match profile_meta.as_ref().and_then(|m| m.isolation.as_deref()) {
                Some(raw) => IsolationMode::parse(raw)?,
                None => IsolationMode::Inherit,
            },
        };
        let background = if req.persistent {
            true
        } else {
            req.background
                .unwrap_or_else(|| profile_meta.as_ref().is_some_and(|m| m.background))
        };
        let mode = if req.persistent {
            AgentMode::Persistent
        } else if background {
            AgentMode::Background
        } else {
            AgentMode::Sync
        };

        let role = profile_meta
            .as_ref()
            .map(|m| m.name.clone())
            .or_else(|| req.profile.clone())
            .unwrap_or_else(|| {
                if req.persistent {
                    "teammate".to_string()
                } else {
                    "subagent".to_string()
                }
            });

        // Atomically reserve unique agent_id AND concurrency/total slot BEFORE touching disk,
        // worktrees, or TaskBoard (eliminating TOCTOU races between parallel spawn_agent calls).
        let agent_id = {
            let mut guard = self.agents.lock().await;
            if self.lifecycle_cancel.is_cancelled() {
                bail!("team runtime is shutting down");
            }
            if guard.len() >= MAX_TOTAL_AGENTS {
                bail!("maximum total agents per session reached ({MAX_TOTAL_AGENTS})");
            }
            let active = guard.values().filter(|slot| slot.is_active()).count();
            if active >= MAX_CONCURRENT_AGENTS {
                bail!("maximum concurrent active agents reached ({MAX_CONCURRENT_AGENTS})");
            }
            let id = self.allocate_agent_id(req.name.as_deref(), &guard)?;
            guard.insert(id.clone(), AgentSlot::Reserved);
            id
        };

        // Helper closure-style cleanup on any setup failure before activation.
        let mut claimed_task: Option<TaskItem> = None;
        let mut workspace: Option<IsolatedWorkspace> = None;

        struct SpawnSetup {
            effective_workdir: PathBuf,
            child_session_dir: PathBuf,
            child_cfg: SessionConfig,
            child_depth: u8,
            disable_bash: bool,
            allowed_tools: Option<Vec<String>>,
            disallowed_tools: Option<Vec<String>>,
            role_prompt_append: String,
            initial_prompt: String,
            engine: AgentEngine,
        }

        let setup_res: Result<SpawnSetup> = async {
            // Optionally claim the requested task_id upfront for this worker.
            if let Some(tid) = req.task_id {
                match self
                    .task_board
                    .claim_task(tid, &agent_id, Some(&self.cfg.session_id), false)
                    .await?
                {
                    ClaimOutcome::Claimed(task) => {
                        self.notify_task_board_changed(
                            task.id,
                            task.status.as_str(),
                            task.owner.clone(),
                        );
                        claimed_task = Some(*task);
                    }
                    ClaimOutcome::NotFound => bail!("task #{tid} not found on task board"),
                    ClaimOutcome::AlreadyCompleted => bail!("task #{tid} is already completed"),
                    ClaimOutcome::AlreadyClaimed { owner } => {
                        bail!("task #{tid} is already claimed by `{owner}`")
                    }
                    ClaimOutcome::Blocked {
                        unresolved_blockers,
                    } => {
                        bail!(
                            "task #{tid} is blocked by unfinished tasks: {unresolved_blockers:?}"
                        )
                    }
                    ClaimOutcome::AgentBusy { active_task_id } => {
                        bail!("agent `{agent_id}` already owns active task #{active_task_id}")
                    }
                }
            }

            // Create optional isolated workspace on a blocking thread.
            if isolation == IsolationMode::Worktree {
                let parent_workdir = self.cfg.parent_workdir.clone();
                let ws = tokio::task::spawn_blocking(move || {
                    IsolatedWorkspace::create(&parent_workdir, IsolationOptions::default())
                })
                .await
                .map_err(|join_err| anyhow!("worktree creation task panicked: {join_err}"))?
                .context("failed to create isolated worktree for subagent")?;
                workspace = Some(ws);
            }

            let effective_workdir = workspace
                .as_ref()
                .map(|ws| ws.workdir().to_path_buf())
                .unwrap_or_else(|| self.cfg.parent_workdir.clone());

            let child_session_dir = self.cfg.parent_session_dir.join("agents").join(&agent_id);
            let child_depth = caller.depth.saturating_add(1);

            // Build child SessionConfig inheriting current parent settings safely.
            let base_parent_cfg = self
                .parent_cfg
                .lock()
                .map(|g| g.clone())
                .unwrap_or_else(|_| self.cfg.parent_cfg.clone());
            let mut child_cfg = base_parent_cfg.clone();
            child_cfg.workdir = effective_workdir.clone();
            child_cfg.better_home_override = Some(self.cfg.better_home.clone());
            child_cfg.harness_dir = self.cfg.parent_harness_snapshot_dir.clone();
            child_cfg.agent_depth = child_depth;
            child_cfg.interactive = false;

            // Honor profile_meta.max_turns, taking the tightest bound between request and profile.
            let profile_max_turns = profile_meta.as_ref().and_then(|m| m.max_turns);
            let merged_turns = match (req.max_turns, profile_max_turns) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => DEFAULT_SUBAGENT_MAX_TURNS,
            }
            .clamp(1, MAX_SUBAGENT_TURNS);
            child_cfg.max_turns = Some(merged_turns);

            // Cross-provider & model override resolution (fail-closed: only known presets/protocols
            // are allowed so an LLM tool call can never supply an arbitrary `api_base` for SSRF).
            // Trim/filter request and profile values independently so empty strings never shadow a profile.
            let req_provider = req.provider.as_deref().map(str::trim).filter(|p| !p.is_empty());
            let profile_provider = profile_meta
                .as_ref()
                .and_then(|m| m.provider.as_deref())
                .map(str::trim)
                .filter(|p| !p.is_empty());
            let provider_override = req_provider.or(profile_provider);

            let req_model = req.model.as_deref().map(str::trim).filter(|m| !m.is_empty());
            let profile_model = profile_meta
                .as_ref()
                .and_then(|m| m.model.as_deref())
                .map(str::trim)
                .filter(|m| !m.is_empty());

            if let Some(raw_provider) = provider_override {
                let target = resolve_provider_target(raw_provider)?;

                // If `req.provider` explicitly switched to a different service than the profile's
                // provider (or parent's service when the profile had no provider), do NOT inherit
                // `profile_model` across the provider boundary.
                let req_changed_profile_service = if req_provider.is_some() {
                    if let Some(pp) = profile_provider {
                        resolve_provider_target(pp)
                            .map(|pt| {
                                pt.kind != target.kind
                                    || pt.api_key_env != target.api_key_env
                                    || pt.api_base != target.api_base
                            })
                            .unwrap_or(true)
                    } else {
                        target.kind != base_parent_cfg.provider
                            || target.api_key_env != base_parent_cfg.api_key_env
                            || (target.is_preset && target.api_base != base_parent_cfg.api_base)
                    }
                } else {
                    false
                };
                let effective_model = if req_changed_profile_service {
                    req_model
                } else {
                    req_model.or(profile_model)
                };

                let switched_service = target.kind != base_parent_cfg.provider
                    || target.api_key_env != base_parent_cfg.api_key_env
                    || (target.is_preset && target.api_base != base_parent_cfg.api_base);
                if switched_service {
                    let Some(key) = self.cfg.credentials.resolve(target.api_key_env) else {
                        bail!(
                            "no API key configured for subagent provider `{raw_provider}` ({}); run `better login {}` or set `{}`",
                            target.api_key_env,
                            target.hint_login,
                            target.api_key_env
                        );
                    };
                    self.register_secret(&key);
                    child_cfg.provider = target.kind;
                    child_cfg.api_base = target.api_base.to_string();
                    child_cfg.api_key_env = target.api_key_env.to_string();
                    child_cfg.pricing_per_token = None;
                    child_cfg.context_window = None;
                    child_cfg.reasoning_effort = None;
                    child_cfg.request_extra = None;
                    if let Some(m) = effective_model {
                        child_cfg.model = m.to_string();
                    } else if let Some(def_m) = target.default_model {
                        child_cfg.model = def_m.to_string();
                    }
                } else if let Some(m) = effective_model
                    && m != child_cfg.model
                {
                    child_cfg.model = m.to_string();
                    child_cfg.pricing_per_token = None;
                    child_cfg.context_window = None;
                }
            } else if let Some(m) = req_model.or(profile_model)
                && m != child_cfg.model
            {
                child_cfg.model = m.to_string();
                child_cfg.pricing_per_token = None;
                child_cfg.context_window = None;
            }

            // Enforce tightest cost cap between request, profile, and parent.
            let profile_cost = profile_meta.as_ref().and_then(|m| m.max_cost_usd);
            if let Some(pc) = profile_cost
                && (!pc.is_finite() || pc <= 0.0)
            {
                bail!("subagent profile declares invalid max_cost_usd={pc}");
            }
            let merged_cap = [req.max_cost_usd, profile_cost, base_parent_cfg.max_cost_usd]
                .into_iter()
                .flatten()
                .reduce(f64::min);
            child_cfg.max_cost_usd = merged_cap;

            // Compute tool restrictions from SubAgentMeta (empty Vec means unrestricted).
            let allowed_tools = profile_meta
                .as_ref()
                .filter(|m| !m.tools.is_empty())
                .map(|m| m.tools.clone());
            let disallowed_tools = profile_meta
                .as_ref()
                .filter(|m| !m.disallowed_tools.is_empty())
                .map(|m| m.disallowed_tools.clone());
            let disable_bash = is_tool_disabled(
                "bash",
                allowed_tools.as_deref(),
                disallowed_tools.as_deref(),
            );
            let task_board_disabled = is_tool_disabled(
                "task_board",
                allowed_tools.as_deref(),
                disallowed_tools.as_deref(),
            );
            let proj_instructions = self
                .project_instructions
                .read()
                .ok()
                .and_then(|g| g.clone());

            let role_prompt_append = build_child_system_append(
                &agent_id,
                &role,
                &self.cfg.team_name,
                &self.cfg.task_scope,
                mode,
                &effective_workdir,
                isolation,
                profile_body.as_deref(),
                proj_instructions.as_deref(),
            );

            let initial_prompt = if let Some(ref task) = claimed_task {
                let completion_note = if mode != AgentMode::Persistent && !task_board_disabled {
                    format!(
                        "\n\nWhen finished, mark Task #{} completed via `task_board(action=\"update\", task_id={}, status=\"completed\", result=\"...\")`.",
                        task.id, task.id
                    )
                } else {
                    String::new()
                };
                format!(
                    "{prompt}\n\n[Assigned Task #{}: {}]\n{}{}",
                    task.id, task.subject, task.description, completion_note
                )
            } else {
                prompt
            };

            let engine = self.build_child_engine(
                &agent_id,
                child_session_dir.clone(),
                child_cfg.clone(),
                child_depth,
                mode == AgentMode::Persistent,
                disable_bash,
                allowed_tools.as_deref(),
                disallowed_tools.as_deref(),
                &role_prompt_append,
            )?;

            Ok(SpawnSetup {
                effective_workdir,
                child_session_dir,
                child_cfg,
                child_depth,
                disable_bash,
                allowed_tools,
                disallowed_tools,
                role_prompt_append,
                initial_prompt,
                engine,
            })
        }
        .await;

        let SpawnSetup {
            effective_workdir,
            child_session_dir,
            child_cfg,
            child_depth,
            disable_bash,
            allowed_tools,
            disallowed_tools,
            role_prompt_append,
            initial_prompt,
            engine,
        } = match setup_res {
            Ok(ok) => ok,
            Err(err) => {
                self.rollback_reservation(&agent_id, claimed_task.as_ref(), workspace)
                    .await;
                return Err(err);
            }
        };

        let child_provider_label = child_cfg.provider.as_str().to_string();
        let child_model_label = child_cfg.model.clone();

        let initial_snapshot = AgentSnapshot {
            agent_id: agent_id.clone(),
            name: agent_id.clone(),
            role: role.clone(),
            provider: child_provider_label.clone(),
            model: child_model_label.clone(),
            mode,
            state: AgentState::Running,
            workdir: effective_workdir.clone(),
            session_dir: child_session_dir.clone(),
            last_status: None,
            summary: String::new(),
            cost_usd: 0.0,
            turns: 0,
            worktree_branch: None,
            worktree_path: None,
            changed_files: Vec::new(),
            updated_at: Utc::now().to_rfc3339(),
        };
        let (snapshot_tx, _) = watch::channel(initial_snapshot);
        let stop_token = self.lifecycle_cancel.child_token();
        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;

        let child_event_bus = engine.bus.clone();
        child_event_bus.attach_activity_mirror(Arc::clone(&self.activity_tx));

        // Spawn engine + mode-specific driver and register handle/join atomically under
        // `self.agents` so `shutdown()` or rapid completion can never race with registration.
        // Emit `SubagentSpawned` BEFORE spawning the driver so `SubagentProgress`/`SubagentFinished`
        // can never arrive ahead of `SubagentSpawned` on `parent_bus`.
        let (sync_wait, immediate_summary) = {
            let mut guard = self.agents.lock().await;
            if self.lifecycle_cancel.is_cancelled() {
                drop(guard);
                self.rollback_reservation(&agent_id, claimed_task.as_ref(), workspace)
                    .await;
                bail!("team runtime is shutting down");
            }
            self.cfg.parent_bus.emit(AgentEvent::SubagentSpawned {
                agent_id: agent_id.clone(),
                name: agent_id.clone(),
                role: role.clone(),
                mode: mode.as_str().to_string(),
                parent_call_id: req.parent_call_id.clone(),
                workdir: effective_workdir.display().to_string(),
            });
            let (handle, engine_join) = engine.spawn();
            let runtime_arc = Arc::clone(self);
            let aid = agent_id.clone();
            let snap_tx = snapshot_tx.clone();
            let st = stop_token.clone();
            let handle_clone = handle.clone();

            let task_board_disabled = is_tool_disabled(
                "task_board",
                allowed_tools.as_deref(),
                disallowed_tools.as_deref(),
            );
            let auto_complete_task_id = claimed_task
                .as_ref()
                .filter(|_| mode != AgentMode::Persistent && task_board_disabled)
                .map(|t| t.id);

            let (driver_join, sync_wait, immediate_summary) = match mode {
                AgentMode::Sync => {
                    let (outcome_tx, outcome_rx) = tokio::sync::oneshot::channel::<SpawnOutcome>();
                    let events_rx = handle.subscribe();
                    let completion_rx = handle.subscribe_turn_completion();
                    let join = tokio::spawn(async move {
                        let outcome = runtime_arc
                            .drive_sync_subagent(
                                aid,
                                generation,
                                handle_clone,
                                engine_join,
                                events_rx,
                                completion_rx,
                                initial_prompt,
                                workspace,
                                auto_complete_task_id,
                                snap_tx,
                                st,
                                turn_cancel,
                            )
                            .await;
                        let _ = outcome_tx.send(outcome);
                    });
                    (join, Some((handle.clone(), outcome_rx)), None)
                }
                AgentMode::Background => {
                    let join = tokio::spawn(async move {
                        runtime_arc
                            .drive_background_subagent(
                                aid,
                                generation,
                                handle_clone,
                                engine_join,
                                initial_prompt,
                                workspace,
                                None,
                                auto_complete_task_id,
                                snap_tx,
                                st,
                            )
                            .await;
                    });
                    (
                        join,
                        None,
                        Some("spawned in background; completion will notify automatically (or use `manage_agent` to check status/wait or `send_message` to communicate)"),
                    )
                }
                AgentMode::Persistent => {
                    let join = tokio::spawn(async move {
                        runtime_arc
                            .drive_persistent_teammate(
                                aid,
                                generation,
                                handle_clone,
                                engine_join,
                                initial_prompt,
                                workspace,
                                snap_tx,
                                st,
                            )
                            .await;
                    });
                    (
                        join,
                        None,
                        Some("persistent teammate spawned; communicates via `send_message` and claims ready tasks from `task_board`"),
                    )
                }
            };

            guard.insert(
                agent_id.clone(),
                AgentSlot::Active(Box::new(ManagedAgentEntry {
                    snapshot_tx,
                    event_bus: child_event_bus,
                    stop_token: stop_token.clone(),
                    handle: Some(handle),
                    join: Some(driver_join),
                    generation,
                    mode,
                    isolation,
                    persisted_worktree: None,
                    child_cfg,
                    child_depth,
                    disable_bash,
                    allowed_tools,
                    disallowed_tools,
                    role_prompt_append,
                    resuming: false,
                    pending_resume_messages: Vec::new(),
                    inbox_seq: 0,
                })),
            );
            self.bump_activity();
            (sync_wait, immediate_summary)
        };

        if let Some((sync_handle, outcome_rx)) = sync_wait {
            let mut cancel_guard = SyncCancelGuard {
                stop_token,
                handle: sync_handle,
                armed: true,
            };
            match outcome_rx.await {
                Ok(outcome) => {
                    cancel_guard.armed = false;
                    Ok(outcome)
                }
                Err(_) => {
                    cancel_guard.armed = false;
                    bail!("sync subagent `{agent_id}` aborted during shutdown")
                }
            }
        } else {
            Ok(SpawnOutcome {
                agent_id,
                role,
                provider: child_provider_label,
                model: child_model_label,
                mode,
                status: None,
                summary: immediate_summary.unwrap_or_default().to_string(),
                cost_usd: 0.0,
                worktree_branch: None,
                worktree_path: None,
                changed_files: Vec::new(),
            })
        }
    }

    async fn rollback_reservation(
        &self,
        agent_id: &str,
        claimed_task: Option<&TaskItem>,
        workspace: Option<IsolatedWorkspace>,
    ) {
        {
            let mut guard = self.agents.lock().await;
            if matches!(guard.get(agent_id), Some(AgentSlot::Reserved)) {
                guard.remove(agent_id);
            }
        }
        // Release ONLY the specific task claimed by this failed spawn (never other agents' tasks).
        if let Some(task) = claimed_task {
            let _ = self
                .task_board
                .update_task(
                    task.id,
                    TaskPatch {
                        status: Some(TaskStatus::Pending),
                        ..TaskPatch::default()
                    },
                )
                .await;
            self.notify_task_board_changed(task.id, "pending", None);
        }
        if let Some(ws) = workspace {
            let _ = tokio::task::spawn_blocking(move || ws.cleanup()).await;
        }
    }

    /// Execute a `manage_agent` action (`list` | `status` | `wait` | `stop`).
    pub async fn manage_agent(
        self: &Arc<Self>,
        action: ManageAction,
        turn_cancel: CancellationToken,
    ) -> Result<String> {
        match action {
            ManageAction::List => {
                let list = self.list_agents().await;
                if list.is_empty() {
                    return Ok("No subagents or teammates have been spawned in this session.".into());
                }
                let mut lines = Vec::with_capacity(list.len() + 1);
                lines.push(format!("Managed agents ({}):", list.len()));
                for snap in list {
                    let branch = snap
                        .worktree_branch
                        .as_deref()
                        .map(|b| format!(" branch={b}"))
                        .unwrap_or_default();
                    lines.push(format!(
                        "- {} [{} / {}] role={} turns={} cost=${:.4}{} — {}",
                        snap.agent_id,
                        snap.mode.as_str(),
                        snap.state.as_str(),
                        snap.role,
                        snap.turns,
                        snap.cost_usd,
                        branch,
                        truncate_preview(&snap.summary, 140),
                    ));
                }
                Ok(lines.join("\n"))
            }
            ManageAction::Status { agent_id } => {
                let snap = self.agent_status(&agent_id).await?;
                Ok(serde_json::to_string_pretty(&snap)?)
            }
            ManageAction::Wait {
                agent_id,
                timeout_s,
            } => {
                let mut rx = {
                    let guard = self.agents.lock().await;
                    let entry = guard
                        .get(&agent_id)
                        .and_then(AgentSlot::as_active)
                        .ok_or_else(|| anyhow!("unknown agent `{agent_id}`"))?;
                    entry.snapshot_tx.subscribe()
                };

                let deadline =
                    tokio::time::Instant::now() + Duration::from_secs(timeout_s.clamp(1, 3600));
                loop {
                    let current = rx.borrow().clone();
                    let ready = match current.mode {
                        AgentMode::Persistent => {
                            current.state == AgentState::Idle || current.state.is_terminal()
                        }
                        AgentMode::Sync | AgentMode::Background => current.state.is_terminal(),
                    };
                    if ready {
                        return Ok(serde_json::to_string_pretty(&current)?);
                    }
                    let now = tokio::time::Instant::now();
                    if now >= deadline {
                        return Ok(format!(
                            "Timed out after {timeout_s}s waiting for `{agent_id}` (current state: {}).\n{}",
                            current.state.as_str(),
                            serde_json::to_string_pretty(&current)?
                        ));
                    }
                    tokio::select! {
                        biased;
                        _ = turn_cancel.cancelled() => {
                            bail!("wait for agent `{agent_id}` cancelled");
                        }
                        _ = self.lifecycle_cancel.cancelled() => {
                            bail!("team runtime shutting down");
                        }
                        changed = tokio::time::timeout(deadline - now, rx.changed()) => {
                            match changed {
                                Ok(Ok(())) => continue,
                                Ok(Err(_)) => {
                                    return Ok(serde_json::to_string_pretty(&*rx.borrow())?);
                                }
                                Err(_) => continue,
                            }
                        }
                    }
                }
            }
            ManageAction::Stop { agent_id, graceful } => {
                let (mode, stop_token, handle_opt, mut rx) = {
                    let guard = self.agents.lock().await;
                    let entry = guard
                        .get(&agent_id)
                        .and_then(AgentSlot::as_active)
                        .ok_or_else(|| anyhow!("unknown agent `{agent_id}`"))?;
                    (
                        entry.mode,
                        entry.stop_token.clone(),
                        entry.handle.clone(),
                        entry.snapshot_tx.subscribe(),
                    )
                };

                if rx.borrow().state.is_terminal() {
                    return Ok(format!(
                        "Agent `{agent_id}` is already {}.",
                        rx.borrow().state.as_str()
                    ));
                }

                if graceful && mode == AgentMode::Persistent {
                    self.mailbox
                        .send(
                            LEADER_AGENT_NAME,
                            &agent_id,
                            MailboxKind::ShutdownRequest {
                                request_id: Uuid::new_v4().to_string(),
                                reason: "Graceful shutdown requested by leader.".to_string(),
                            },
                        )
                        .await?;
                    let grace_deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                    loop {
                        if rx.borrow().state.is_terminal() {
                            return Ok(format!("Agent `{agent_id}` shut down gracefully."));
                        }
                        let now = tokio::time::Instant::now();
                        if now >= grace_deadline {
                            break;
                        }
                        tokio::select! {
                            biased;
                            _ = turn_cancel.cancelled() => break,
                            _ = self.lifecycle_cancel.cancelled() => break,
                            _ = tokio::time::timeout(grace_deadline - now, rx.changed()) => {}
                        }
                    }
                }

                // Force stop: cancel token + cancel active turn + shutdown actor.
                stop_token.cancel();
                if let Some(handle) = handle_opt {
                    handle.cancel_active_turn();
                    let _ = handle.send(ClientCommand::Shutdown).await;
                }
                let released = self.release_and_notify_tasks(&agent_id).await?;
                Ok(format!(
                    "Stop signal delivered to agent `{agent_id}` (released {} in-progress task(s)).",
                    released.len()
                ))
            }
        }
    }

    /// Deliver a message to a peer agent, `"lead"`/`"leader"`, `"*"` broadcast, or `"ipc:<session_id>"`.
    /// Automatically resumes finished one-shot subagents in the background when addressed directly.
    pub async fn send_message(
        self: &Arc<Self>,
        from: &str,
        to: &str,
        kind: MailboxKind,
    ) -> Result<String> {
        let from_norm = if from == "leader" {
            LEADER_AGENT_NAME
        } else {
            from
        };
        let to_trimmed = match to.trim() {
            "leader" => LEADER_AGENT_NAME,
            other => other,
        };
        let redacted_kind = redact_mailbox_kind_with(self, kind);
        let summary_text = mailbox_kind_text(&redacted_kind);
        if summary_text.trim().is_empty() {
            bail!("message content must not be empty");
        }
        let kind_name = redacted_kind.kind_name().to_string();

        // 1. Cross-session IPC routing (`ipc:<session_id>`).
        if let Some(target_session) = to_trimmed.strip_prefix("ipc:") {
            let target_session = target_session.trim();
            if target_session.is_empty() {
                bail!("missing target session id after `ipc:`");
            }
            let delivery = self
                .ipc_delivery
                .lock()
                .ok()
                .and_then(|g| g.clone())
                .ok_or_else(|| {
                    anyhow!(
                        "cross-session IPC is not enabled in this runtime (cannot reach `ipc:{target_session}`)"
                    )
                })?;
            let reply = delivery
                .send_to_session(target_session, &self.cfg.session_id, &summary_text)
                .await?;
            self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
                team: self.cfg.team_name.clone(),
                from: from_norm.to_string(),
                to: to_trimmed.to_string(),
                kind: kind_name,
                summary: truncate_preview(&summary_text, 160),
            });
            self.bump_activity();
            return Ok(reply);
        }

        // 2. Broadcast to all managed agents + leader (excluding sender).
        if to_trimmed == "*" {
            let mut recipients: Vec<String> = {
                let guard = self.agents.lock().await;
                guard
                    .iter()
                    .filter_map(|(k, slot)| slot.as_active().map(|_| k.clone()))
                    .collect()
            };
            if from_norm != LEADER_AGENT_NAME && !recipients.iter().any(|r| r == LEADER_AGENT_NAME)
            {
                recipients.push(LEADER_AGENT_NAME.to_string());
            }
            recipients.retain(|r| r != from_norm);
            recipients.sort();
            recipients.dedup();

            if recipients.is_empty() {
                return Ok("No other agents in team to receive broadcast.".to_string());
            }
            self.mailbox
                .broadcast_kind(from_norm, &recipients, redacted_kind.clone())
                .await?;

            let running_handles: Vec<(String, AgentHandle)> = {
                let mut guard = self.agents.lock().await;
                let mut live = Vec::new();
                for (id, slot) in guard.iter_mut() {
                    let Some(e) = slot.as_active_mut() else {
                        continue;
                    };
                    if id.as_str() == from_norm {
                        continue;
                    }
                    let st = e.snapshot_tx.borrow().state;
                    if matches!(e.mode, AgentMode::Sync | AgentMode::Background)
                        && st == AgentState::Running
                    {
                        if e.resuming {
                            e.pending_resume_messages.push((
                                from_norm.to_string(),
                                wrap_teammate_message(from_norm, &redacted_kind),
                            ));
                        } else if let Some(h) = e.handle.clone() {
                            live.push((id.clone(), h));
                        }
                    } else if e.mode == AgentMode::Persistent {
                        e.inbox_seq = e.inbox_seq.wrapping_add(1);
                        if st == AgentState::Idle {
                            self.update_snapshot(&e.snapshot_tx, |s| {
                                s.state = AgentState::Running;
                                s.updated_at = Utc::now().to_rfc3339();
                            });
                        }
                    }
                }
                live
            };
            let wrapped = wrap_teammate_message(from_norm, &redacted_kind);
            for (_, handle) in running_handles {
                let _ = handle
                    .send(ClientCommand::InjectNotification {
                        source: format!("team:{from_norm}"),
                        text: wrapped.clone(),
                    })
                    .await;
            }
            if from_norm != LEADER_AGENT_NAME {
                self.notify_parent(format!("team:{from_norm}"), wrapped)
                    .await;
            }

            self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
                team: self.cfg.team_name.clone(),
                from: from_norm.to_string(),
                to: "*".to_string(),
                kind: kind_name,
                summary: truncate_preview(&summary_text, 160),
            });
            self.bump_activity();
            return Ok(format!(
                "Broadcast delivered to {} recipient(s): {}",
                recipients.len(),
                recipients.join(", ")
            ));
        }

        validate_slug(to_trimmed).context("invalid recipient agent")?;

        // 3. Direct message to leader (`lead`): persist to leader mailbox + push to parent AgentHandle.
        if to_trimmed == LEADER_AGENT_NAME {
            let wrapped = wrap_teammate_message(from_norm, &redacted_kind);
            let msg = self
                .mailbox
                .send(from_norm, LEADER_AGENT_NAME, redacted_kind)
                .await?;
            self.notify_parent(format!("team:{from_norm}"), wrapped)
                .await;
            self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
                team: self.cfg.team_name.clone(),
                from: from_norm.to_string(),
                to: LEADER_AGENT_NAME.to_string(),
                kind: kind_name,
                summary: truncate_preview(&summary_text, 160),
            });
            self.bump_activity();
            return Ok(format!(
                "Delivered message `{}` to `{LEADER_AGENT_NAME}`.",
                msg.id
            ));
        }

        // 4. Persist to target mailbox FIRST so mailbox failures (e.g. oversized message) never
        //    mutate target agent state or leak a concurrency slot.
        let wrapped = wrap_teammate_message(from_norm, &redacted_kind);
        let msg = self
            .mailbox
            .send(from_norm, to_trimmed, redacted_kind)
            .await?;
        self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
            team: self.cfg.team_name.clone(),
            from: from_norm.to_string(),
            to: to_trimmed.to_string(),
            kind: kind_name,
            summary: truncate_preview(&summary_text, 160),
        });
        self.bump_activity();

        enum TargetDisposition {
            RunningLive(Box<AgentHandle>),
            QueuedDuringResume,
            ResumeOneShot,
            TerminalNotResumable(AgentState),
            PersistentOrExternal,
        }

        let disposition = {
            let mut guard = self.agents.lock().await;
            let active_count = guard.values().filter(|slot| slot.is_active()).count();
            if let Some(entry) = guard.get_mut(to_trimmed).and_then(AgentSlot::as_active_mut) {
                let state = entry.snapshot_tx.borrow().state;
                match (entry.mode, state) {
                    (AgentMode::Sync | AgentMode::Background, AgentState::Running) => {
                        if entry.resuming {
                            entry
                                .pending_resume_messages
                                .push((from_norm.to_string(), wrapped.clone()));
                            TargetDisposition::QueuedDuringResume
                        } else if let Some(handle) = entry.handle.clone() {
                            TargetDisposition::RunningLive(Box::new(handle))
                        } else {
                            TargetDisposition::PersistentOrExternal
                        }
                    }
                    (AgentMode::Sync | AgentMode::Background, AgentState::Finished) => {
                        if self.lifecycle_cancel.is_cancelled() {
                            bail!("team runtime is shutting down; cannot resume `{to_trimmed}`");
                        }
                        if active_count >= MAX_CONCURRENT_AGENTS {
                            bail!(
                                "maximum concurrent active agents reached ({MAX_CONCURRENT_AGENTS}); cannot resume `{to_trimmed}`"
                            );
                        }
                        entry.resuming = true;
                        self.update_snapshot(&entry.snapshot_tx, |s| {
                            s.state = AgentState::Running;
                            s.mode = AgentMode::Background;
                            s.updated_at = Utc::now().to_rfc3339();
                        });
                        entry.mode = AgentMode::Background;
                        TargetDisposition::ResumeOneShot
                    }
                    (
                        AgentMode::Sync | AgentMode::Background,
                        st @ (AgentState::Stopped | AgentState::Failed),
                    ) => TargetDisposition::TerminalNotResumable(st),
                    (AgentMode::Persistent, st) => {
                        entry.inbox_seq = entry.inbox_seq.wrapping_add(1);
                        if st == AgentState::Idle {
                            // Eagerly transition Idle -> Running before returning so an immediate
                            // `manage_agent(wait)` waits for the new message turn rather than returning
                            // stale results from the previous turn.
                            self.update_snapshot(&entry.snapshot_tx, |s| {
                                s.state = AgentState::Running;
                                s.updated_at = Utc::now().to_rfc3339();
                            });
                        }
                        TargetDisposition::PersistentOrExternal
                    }
                    _ => TargetDisposition::PersistentOrExternal,
                }
            } else {
                TargetDisposition::PersistentOrExternal
            }
        };

        match disposition {
            TargetDisposition::RunningLive(handle) => {
                let _ = handle
                    .send(ClientCommand::InjectNotification {
                        source: format!("team:{from_norm}"),
                        text: wrapped,
                    })
                    .await;
                Ok(format!(
                    "Delivered message `{}` to running agent `{to_trimmed}`.",
                    msg.id
                ))
            }
            TargetDisposition::QueuedDuringResume => Ok(format!(
                "Queued message `{}` for resuming agent `{to_trimmed}`.",
                msg.id
            )),
            TargetDisposition::ResumeOneShot => {
                match self.resume_one_shot_agent(to_trimmed, wrapped).await {
                    Ok(()) => Ok(format!(
                        "Delivered message `{}` and resumed finished agent `{to_trimmed}` in background.",
                        msg.id
                    )),
                    Err(err) => {
                        let mut guard = self.agents.lock().await;
                        if let Some(entry) = guard.get_mut(to_trimmed).and_then(AgentSlot::as_active_mut) {
                            entry.resuming = false;
                            entry.pending_resume_messages.clear();
                            self.update_snapshot(&entry.snapshot_tx, |s| {
                                s.state = AgentState::Failed;
                                s.summary = format!("resume failed: {err}");
                                s.updated_at = Utc::now().to_rfc3339();
                            });
                        }
                        Err(err)
                    }
                }
            }
            TargetDisposition::TerminalNotResumable(st) => Ok(format!(
                "Delivered message `{}` to mailbox of `{to_trimmed}` (agent is {}; only `finished` one-shot agents auto-resume).",
                msg.id,
                st.as_str()
            )),
            TargetDisposition::PersistentOrExternal => Ok(format!(
                "Delivered message `{}` to mailbox of `{to_trimmed}`.",
                msg.id
            )),
        }
    }

    /// Best-effort synchronous cancellation used from `Drop` guards (e.g. panic unwind) so
    /// subagents and persistent teammates never keep burning API spend after the owner drops.
    pub fn cancel_all_sync(&self) {
        self.lifecycle_cancel.cancel();
        if let Ok(mut guard) = self.parent_handle.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.agents.try_lock() {
            for slot in guard.values_mut() {
                if let Some(entry) = slot.as_active_mut() {
                    entry.stop_token.cancel();
                    if let Some(h) = entry.handle.take() {
                        h.cancel_active_turn();
                    }
                    if let Some(j) = entry.join.take() {
                        j.abort();
                    }
                }
            }
        }
    }

    /// Gracefully shut down all managed agents, await their tasks up to `timeout`,
    /// and release any lingering in-progress tasks on the `TaskBoard`.
    pub async fn shutdown(&self, timeout: Duration) {
        self.lifecycle_cancel.cancel();
        // Clear parent_handle so TeamRuntime never pins the parent's `cmd_tx` open during shutdown.
        if let Ok(mut guard) = self.parent_handle.lock() {
            *guard = None;
        }

        let (handles, joins, agent_ids): (Vec<AgentHandle>, Vec<JoinHandle<()>>, Vec<String>) = {
            let mut guard = self.agents.lock().await;
            let mut hs = Vec::new();
            let mut js = Vec::new();
            let mut ids = Vec::new();
            for (id, slot) in guard.iter_mut() {
                if let Some(entry) = slot.as_active_mut() {
                    ids.push(id.clone());
                    entry.stop_token.cancel();
                    if let Some(h) = entry.handle.take() {
                        h.cancel_active_turn();
                        hs.push(h);
                    }
                    if let Some(j) = entry.join.take() {
                        js.push(j);
                    }
                }
            }
            (hs, js, ids)
        };

        for handle in handles {
            let _ = handle.send(ClientCommand::Shutdown).await;
        }

        let deadline = tokio::time::Instant::now() + timeout;
        for mut join in joins {
            let now = tokio::time::Instant::now();
            if now >= deadline {
                join.abort();
                continue;
            }
            if tokio::time::timeout(deadline - now, &mut join)
                .await
                .is_err()
            {
                join.abort();
            }
        }

        for id in agent_ids {
            let _ = self
                .task_board
                .release_owner_tasks(&id, Some(&self.cfg.session_id))
                .await;
        }
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn allocate_agent_id(
        &self,
        requested: Option<&str>,
        existing: &HashMap<String, AgentSlot>,
    ) -> Result<String> {
        if let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            validate_slug(raw).context("invalid agent name")?;
            if RESERVED_AGENT_NAMES.contains(&raw) {
                bail!("agent name `{raw}` is reserved");
            }
            if existing.contains_key(raw) {
                bail!("agent `{raw}` already exists in this session");
            }
            return Ok(raw.to_string());
        }
        loop {
            let n = self.next_agent_seq.fetch_add(1, Ordering::Relaxed) + 1;
            let candidate = format!("agent-{n}");
            if !existing.contains_key(&candidate) {
                return Ok(candidate);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_child_engine(
        self: &Arc<Self>,
        agent_id: &str,
        session_dir: PathBuf,
        child_cfg: SessionConfig,
        child_depth: u8,
        is_teammate: bool,
        disable_bash: bool,
        allowed_tools: Option<&[String]>,
        disallowed_tools: Option<&[String]>,
        role_prompt_append: &str,
    ) -> Result<AgentEngine> {
        let provider = (self.cfg.provider_factory)(child_cfg.provider);
        let api_key = self.cfg.credentials.resolve(&child_cfg.api_key_env);
        if let Some(ref key) = api_key {
            self.register_secret(key);
        }

        let mut engine = AgentEngine::open_with_shared_provider(
            session_dir,
            child_cfg,
            api_key,
            None,
            Some(provider),
        )?
        .with_credential_resolver(Arc::clone(&self.cfg.credentials))
        .with_identity(Arc::new(AgentIdentity {
            agent_id: agent_id.to_string(),
            name: agent_id.to_string(),
            team: Some(self.cfg.team_name.clone()),
            parent_session_id: Some(self.cfg.session_id.clone()),
            depth: child_depth,
            is_teammate,
        }))
        .with_disable_post_turn_hooks(true)
        .with_disable_bash(disable_bash)
        .with_system_prompt_append(role_prompt_append);

        if let Some(ref budget) = self.cfg.shared_budget {
            engine = engine.with_shared_budget(Arc::clone(budget));
        }

        let raw_tools = build_team_tools(Arc::clone(self), child_depth, self.cfg.max_depth);
        let filtered_tools: Vec<Arc<dyn AgentTool>> = raw_tools
            .into_iter()
            .filter(|t| !is_tool_disabled(t.name(), allowed_tools, disallowed_tools))
            .collect();
        engine = engine.with_tools(filtered_tools);

        Ok(engine)
    }

    async fn release_and_notify_tasks(&self, agent_id: &str) -> Result<Vec<u64>> {
        let released = self
            .task_board
            .release_owner_tasks(agent_id, Some(&self.cfg.session_id))
            .await?;
        for tid in &released {
            self.notify_task_board_changed(*tid, "pending", None);
        }
        Ok(released)
    }

    #[allow(clippy::too_many_arguments)]
    async fn submit_and_await_turn(
        &self,
        agent_id: &str,
        handle: &AgentHandle,
        events_rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
        completion_rx: &mut watch::Receiver<Option<TurnCompletion>>,
        expected_seq: &mut u64,
        snapshot_tx: &watch::Sender<AgentSnapshot>,
        cancel_token: &CancellationToken,
        prompt: String,
        submit_error_msg: &str,
    ) -> (bool, RunStatus, String, f64, u64) {
        *expected_seq += 1;
        if handle
            .send(ClientCommand::Submit {
                text: prompt,
                images: Vec::new(),
            })
            .await
            .is_err()
        {
            let m = handle.metrics();
            return (
                false,
                RunStatus::Error,
                submit_error_msg.to_string(),
                sanitize_cost_usd(m.cost_usd),
                m.turn,
            );
        }
        let (status, summary, cost, turns) = self
            .await_single_turn(
                agent_id,
                handle,
                events_rx,
                completion_rx,
                *expected_seq,
                snapshot_tx,
                cancel_token,
            )
            .await;
        (true, status, summary, cost, turns)
    }

    #[allow(clippy::too_many_arguments)]
    async fn finalize_one_shot_run(
        &self,
        agent_id: &str,
        generation: u64,
        handle: AgentHandle,
        mut engine_guard: AbortOnDrop,
        workspace: Option<IsolatedWorkspace>,
        existing_persisted: Option<PersistedWorktree>,
        auto_complete_task_id: Option<u64>,
        snapshot_tx: &watch::Sender<AgentSnapshot>,
        stop_token: &CancellationToken,
        status: RunStatus,
        raw_summary: String,
        mut cost_usd: f64,
        mut turns: u64,
        notify_leader: bool,
    ) -> (String, f64, Option<String>, Option<PathBuf>, Vec<String>) {
        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = (&mut engine_guard.0).await;

        let final_metrics = handle.metrics();
        cost_usd = sanitize_cost_usd(cost_usd).max(sanitize_cost_usd(final_metrics.cost_usd));
        turns = turns.max(final_metrics.turn);
        drop(handle);

        let had_workspace = workspace.is_some();
        let (persisted, changed_files) = if had_workspace {
            finalize_workspace(workspace, agent_id).await
        } else if let Some(pw) = existing_persisted {
            let files = refresh_persisted_worktree_diff(&pw).await;
            (Some(pw), files)
        } else {
            (None, Vec::new())
        };
        let keep_prior_non_git_changes = !had_workspace
            && persisted
                .as_ref()
                .is_some_and(|p| p.base_commit.is_none());
        let worktree_branch = persisted.as_ref().and_then(|p| p.branch_name.clone());
        let worktree_path = persisted.as_ref().map(|p| p.effective_workdir.clone());

        let summary = self.redact(&raw_summary);
        let final_state = if stop_token.is_cancelled() || status == RunStatus::Cancelled {
            AgentState::Stopped
        } else if matches!(status, RunStatus::Done | RunStatus::Replied) {
            AgentState::Finished
        } else {
            AgentState::Failed
        };

        // When a one-shot subagent was spawned with `task_id` AND its profile disabled
        // `task_board`, it had no way to mark the task completed itself; auto-complete it on clean
        // exit before releasing any remaining in-progress tasks.
        if let Some(tid) = auto_complete_task_id
            && final_state == AgentState::Finished
            && let Ok(task) = self
                .task_board
                .update_task(
                    tid,
                    TaskPatch {
                        status: Some(TaskStatus::Completed),
                        result: Some(truncate_preview(&summary, 500)),
                        ..TaskPatch::default()
                    },
                )
                .await
        {
            self.notify_task_board_changed(task.id, task.status.as_str(), task.owner.clone());
        }

        let _ = self.release_and_notify_tasks(agent_id).await;

        if notify_leader {
            // Persist leader mailbox message BEFORE emitting `SubagentFinished` so an immediate
            // event-driven wakeup reading the leader mailbox never races ahead of disk persistence.
            // Keep `notify_parent` after `SubagentFinished` so `SubagentFinished` stays ordered
            // ahead of any auto-woken lead turn, and keep all three strictly before `snapshot_tx`
            // becomes terminal (`wait_for_background_agents` / `manage_agent(Wait)` happens-before).
            let notif_body = format_task_notification(
                agent_id,
                status,
                cost_usd,
                worktree_branch.as_deref(),
                worktree_path.as_deref(),
                &changed_files,
                &summary,
            );
            let _ = self
                .mailbox
                .send(
                    agent_id,
                    LEADER_AGENT_NAME,
                    MailboxKind::Text {
                        text: notif_body.clone(),
                        summary: Some(truncate_preview(&summary, 140)),
                    },
                )
                .await;
            self.cfg.parent_bus.emit(AgentEvent::SubagentFinished {
                agent_id: agent_id.to_string(),
                status,
                summary: truncate_preview(&summary, 200),
                cost_usd,
                worktree_branch: worktree_branch.clone(),
            });
            self.notify_parent(format!("subagent:{agent_id}"), notif_body)
                .await;
        }

        // Atomically clear `entry.handle` alongside transitioning `snapshot_tx` to terminal state
        // under `self.agents.lock()` so concurrent `send_message` sees a consistent state.
        {
            let mut guard = self.agents.lock().await;
            if let Some(entry) = guard.get_mut(agent_id).and_then(AgentSlot::as_active_mut)
                && entry.generation == generation
            {
                entry.handle = None;
                entry.persisted_worktree = persisted.clone();
            }
            self.update_snapshot(snapshot_tx, |s| {
                s.apply_metrics(&final_metrics);
                s.state = final_state;
                s.last_status = Some(status);
                s.summary = summary.clone();
                s.cost_usd = cost_usd;
                s.turns = turns;
                s.worktree_branch = worktree_branch.clone();
                s.worktree_path = worktree_path.clone();
                if !keep_prior_non_git_changes || !changed_files.is_empty() {
                    s.changed_files = changed_files.clone();
                }
                s.updated_at = Utc::now().to_rfc3339();
            });
        }

        if !notify_leader {
            self.cfg.parent_bus.emit(AgentEvent::SubagentFinished {
                agent_id: agent_id.to_string(),
                status,
                summary: truncate_preview(&summary, 200),
                cost_usd,
                worktree_branch: worktree_branch.clone(),
            });
        }

        (summary, cost_usd, worktree_branch, worktree_path, changed_files)
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_sync_subagent(
        self: Arc<Self>,
        agent_id: String,
        generation: u64,
        handle: AgentHandle,
        engine_join: JoinHandle<()>,
        mut events_rx: tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
        mut completion_rx: watch::Receiver<Option<TurnCompletion>>,
        prompt: String,
        workspace: Option<IsolatedWorkspace>,
        auto_complete_task_id: Option<u64>,
        snapshot_tx: watch::Sender<AgentSnapshot>,
        stop_token: CancellationToken,
        turn_cancel: CancellationToken,
    ) -> SpawnOutcome {
        let engine_guard = AbortOnDrop(engine_join);
        let run_cancel = stop_token.child_token();
        let bridge_cancel = run_cancel.clone();
        let _cancel_bridge = AbortOnDrop(tokio::spawn(async move {
            turn_cancel.cancelled().await;
            bridge_cancel.cancel();
        }));

        let mut expected_seq = 0u64;
        let (_, status, raw_summary, cost_usd, turns) = self
            .submit_and_await_turn(
                &agent_id,
                &handle,
                &mut events_rx,
                &mut completion_rx,
                &mut expected_seq,
                &snapshot_tx,
                &run_cancel,
                prompt,
                "failed to submit prompt to sync subagent",
            )
            .await;
        drop(_cancel_bridge);

        let (summary, cost_usd, worktree_branch, worktree_path, changed_files) = self
            .finalize_one_shot_run(
                &agent_id,
                generation,
                handle,
                engine_guard,
                workspace,
                None,
                auto_complete_task_id,
                &snapshot_tx,
                &stop_token,
                status,
                raw_summary,
                cost_usd,
                turns,
                false,
            )
            .await;

        let (child_role, child_provider_label, child_model_label) = {
            let snap = snapshot_tx.borrow();
            (snap.role.clone(), snap.provider.clone(), snap.model.clone())
        };
        SpawnOutcome {
            agent_id,
            role: child_role,
            provider: child_provider_label,
            model: child_model_label,
            mode: AgentMode::Sync,
            status: Some(status),
            summary,
            cost_usd,
            worktree_branch,
            worktree_path,
            changed_files,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_background_subagent(
        self: Arc<Self>,
        agent_id: String,
        generation: u64,
        handle: AgentHandle,
        engine_join: JoinHandle<()>,
        prompt: String,
        workspace: Option<IsolatedWorkspace>,
        existing_persisted: Option<PersistedWorktree>,
        auto_complete_task_id: Option<u64>,
        snapshot_tx: watch::Sender<AgentSnapshot>,
        stop_token: CancellationToken,
    ) {
        let engine_guard = AbortOnDrop(engine_join);
        let mut events_rx = handle.subscribe();
        let mut completion_rx = handle.subscribe_turn_completion();
        let mut expected_seq = completion_rx.borrow().as_ref().map(|c| c.seq).unwrap_or(0);

        let (_, status, raw_summary, cost_usd, turns) = self
            .submit_and_await_turn(
                &agent_id,
                &handle,
                &mut events_rx,
                &mut completion_rx,
                &mut expected_seq,
                &snapshot_tx,
                &stop_token,
                prompt,
                "failed to submit prompt to background agent",
            )
            .await;

        let _ = self
            .finalize_one_shot_run(
                &agent_id,
                generation,
                handle,
                engine_guard,
                workspace,
                existing_persisted,
                auto_complete_task_id,
                &snapshot_tx,
                &stop_token,
                status,
                raw_summary,
                cost_usd,
                turns,
                true,
            )
            .await;
    }

    #[allow(clippy::too_many_arguments)]
    async fn drive_persistent_teammate(
        self: Arc<Self>,
        agent_id: String,
        generation: u64,
        handle: AgentHandle,
        engine_join: JoinHandle<()>,
        initial_prompt: String,
        workspace: Option<IsolatedWorkspace>,
        snapshot_tx: watch::Sender<AgentSnapshot>,
        stop_token: CancellationToken,
    ) {
        let mut engine_guard = AbortOnDrop(engine_join);
        let mut events_rx = handle.subscribe();
        let mut completion_rx = handle.subscribe_turn_completion();
        let mut expected_seq = completion_rx.borrow().as_ref().map(|c| c.seq).unwrap_or(0);

        // 1. Run the initial assignment turn; exit immediately if initial submit fails.
        let (submitted, mut last_status, raw_init_summary, mut last_cost, mut last_turns) = self
            .submit_and_await_turn(
                &agent_id,
                &handle,
                &mut events_rx,
                &mut completion_rx,
                &mut expected_seq,
                &snapshot_tx,
                &stop_token,
                initial_prompt,
                "failed to submit initial prompt to teammate",
            )
            .await;
        let mut last_summary = if submitted {
            self.redact(&raw_init_summary)
        } else {
            raw_init_summary
        };

        // Release any initial assigned task if the initial turn did not finish cleanly so
        // `claim_next_available(..., check_busy: true)` is not permanently wedged.
        let mut skipped_failed_tasks: HashSet<u64> = HashSet::new();
        if last_status != RunStatus::Done {
            for tid in self
                .release_and_notify_tasks(&agent_id)
                .await
                .unwrap_or_default()
            {
                skipped_failed_tasks.insert(tid);
            }
        }

        // 2. Enter persistent teammate coordination loop (mailbox + task board auto-claim).
        if !is_fatal_status(last_status) {
            'coord: loop {
                if stop_token.is_cancelled() || self.lifecycle_cancel.is_cancelled() {
                    last_status = RunStatus::Cancelled;
                    break 'coord;
                }

                // Register & enable task_board_notify BEFORE checking mailbox/TaskBoard so zero
                // in-process task creation/unblock notifications can ever be lost!
                let mut board_notified = Box::pin(Arc::clone(&self.task_board_notify).notified_owned());
                board_notified.as_mut().enable();

                // Snapshot `inbox_seq` BEFORE reading the mailbox so if a concurrent `send_message`
                // arrives while we are polling the TaskBoard we never overwrite its `Running` state
                // back to `Idle` with stale output.
                let seen_inbox_seq = {
                    let guard = self.agents.lock().await;
                    guard
                        .get(&agent_id)
                        .and_then(AgentSlot::as_active)
                        .map(|e| e.inbox_seq)
                        .unwrap_or(0)
                };

                // Priority 1: Check mailbox unread messages.
                match self.mailbox.take_unread(&agent_id).await {
                    Ok(mut unread) if !unread.is_empty() => {
                        skipped_failed_tasks.clear();
                        prioritize_messages(&mut unread);
                        if self
                            .handle_teammate_messages(
                                &agent_id,
                                &handle,
                                &mut events_rx,
                                &mut completion_rx,
                                &mut expected_seq,
                                &snapshot_tx,
                                &stop_token,
                                &unread,
                                &mut last_status,
                                &mut last_summary,
                                &mut last_cost,
                                &mut last_turns,
                            )
                            .await
                            || is_fatal_status(last_status)
                        {
                            break 'coord;
                        }
                        continue 'coord;
                    }
                    Ok(_) => {}
                    Err(_) => {}
                }

                // Priority 2: Auto-claim next ready unblocked task from shared TaskBoard,
                // skipping tasks this teammate just failed/released to prevent tight retry loops.
                if let Ok(crate::storage::ClaimNextOutcome::Claimed(task)) = self
                    .task_board
                    .claim_next_available_filtered(
                        &agent_id,
                        Some(&self.cfg.session_id),
                        true,
                        &skipped_failed_tasks,
                    )
                    .await
                {
                    let task = *task;
                    self.notify_task_board_changed(
                        task.id,
                        task.status.as_str(),
                        task.owner.clone(),
                    );
                    self.update_snapshot(&snapshot_tx, |s| {
                        s.state = AgentState::Running;
                        s.updated_at = Utc::now().to_rfc3339();
                    });
                    let task_prompt = format!(
                        "You automatically claimed Task #{} from the shared task board.\nSubject: {}\nDescription:\n{}\n\nComplete the task, mark it `completed` via `task_board`, and report concise results to `lead` via `send_message`.",
                        task.id, task.subject, task.description
                    );
                    let (ok, st, sum, cost, turns) = self
                        .submit_and_await_turn(
                            &agent_id,
                            &handle,
                            &mut events_rx,
                            &mut completion_rx,
                            &mut expected_seq,
                            &snapshot_tx,
                            &stop_token,
                            task_prompt,
                            "failed to submit task prompt to teammate",
                        )
                        .await;
                    if !ok {
                        last_status = RunStatus::Error;
                        last_summary = sum;
                        last_cost = last_cost.max(cost);
                        last_turns = last_turns.max(turns);
                        break 'coord;
                    }
                    last_status = st;
                    last_summary = self.redact(&sum);
                    last_cost = cost;
                    last_turns = turns;

                    // If the turn failed to finish or left claimed tasks InProgress on non-Done,
                    // release ONLY tasks owned by this session's teammate so it does not deadlock
                    // itself via `check_busy: true` or release another session's reassigned task.
                    if last_status != RunStatus::Done {
                        for tid in self
                            .release_and_notify_tasks(&agent_id)
                            .await
                            .unwrap_or_default()
                        {
                            skipped_failed_tasks.insert(tid);
                            let rel_summary = format!("released task #{tid} ({last_status:?})");
                            if self
                                .mailbox
                                .send(
                                    &agent_id,
                                    LEADER_AGENT_NAME,
                                    MailboxKind::Text {
                                        text: format!(
                                            "Task #{tid} was released back to pending after turn ended with {last_status:?}: {}",
                                            truncate_preview(&last_summary, 200)
                                        ),
                                        summary: Some(rel_summary.clone()),
                                    },
                                )
                                .await
                                .is_ok()
                            {
                                self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
                                    team: self.cfg.team_name.clone(),
                                    from: agent_id.clone(),
                                    to: LEADER_AGENT_NAME.to_string(),
                                    kind: "text".to_string(),
                                    summary: truncate_preview(&rel_summary, 160),
                                });
                                self.bump_activity();
                            }
                        }
                    }

                    if is_fatal_status(last_status) {
                        break 'coord;
                    }
                    continue 'coord;
                }

                // Priority 3: Transition to Idle, notify leader, and wait for new messages or tasks.
                let idle_metrics = handle.metrics();
                last_cost =
                    sanitize_cost_usd(last_cost).max(sanitize_cost_usd(idle_metrics.cost_usd));
                last_turns = last_turns.max(idle_metrics.turn);
                let was_running = {
                    let guard = self.agents.lock().await;
                    let cur_seq = guard
                        .get(&agent_id)
                        .and_then(AgentSlot::as_active)
                        .map(|e| e.inbox_seq)
                        .unwrap_or(seen_inbox_seq);
                    if cur_seq != seen_inbox_seq {
                        drop(guard);
                        continue 'coord;
                    }
                    let prev_running = snapshot_tx.borrow().state != AgentState::Idle;
                    self.update_snapshot(&snapshot_tx, |s| {
                        s.apply_metrics(&idle_metrics);
                        s.state = AgentState::Idle;
                        s.last_status = Some(last_status);
                        s.summary = last_summary.clone();
                        s.cost_usd = last_cost;
                        s.turns = last_turns;
                        s.updated_at = Utc::now().to_rfc3339();
                    });
                    prev_running
                };
                if was_running {
                    let idle_summary = truncate_preview(&last_summary, 200);
                    if self
                        .mailbox
                        .send(
                            &agent_id,
                            LEADER_AGENT_NAME,
                            MailboxKind::IdleNotification {
                                summary: Some(idle_summary.clone()),
                                completed_task_id: None,
                            },
                        )
                        .await
                        .is_ok()
                    {
                        self.cfg.parent_bus.emit(AgentEvent::TeamMessage {
                            team: self.cfg.team_name.clone(),
                            from: agent_id.clone(),
                            to: LEADER_AGENT_NAME.to_string(),
                            kind: "idle_notification".to_string(),
                            summary: truncate_preview(&idle_summary, 160),
                        });
                        self.bump_activity();
                    }
                }

                // Wait (bounded by `TEAMMATE_FALLBACK_POLL`) for either unread mailbox messages
                // OR the pre-enabled `board_notified` future OR stop/shutdown cancellation.
                let wait_cancel = stop_token.child_token();
                let board_wake_cancel = wait_cancel.clone();
                let _board_watcher = AbortOnDrop(tokio::spawn(async move {
                    board_notified.await;
                    board_wake_cancel.cancel();
                }));

                let wait_res = self
                    .mailbox
                    .wait_for_unread_once(&agent_id, TEAMMATE_FALLBACK_POLL, wait_cancel)
                    .await;
                drop(_board_watcher);

                if stop_token.is_cancelled() || self.lifecycle_cancel.is_cancelled() {
                    last_status = RunStatus::Cancelled;
                    break 'coord;
                }

                if let Ok(Some(mut unread)) = wait_res
                    && !unread.is_empty()
                {
                    skipped_failed_tasks.clear();
                    prioritize_messages(&mut unread);
                    if self
                        .handle_teammate_messages(
                            &agent_id,
                            &handle,
                            &mut events_rx,
                            &mut completion_rx,
                            &mut expected_seq,
                            &snapshot_tx,
                            &stop_token,
                            &unread,
                            &mut last_status,
                            &mut last_summary,
                            &mut last_cost,
                            &mut last_turns,
                        )
                        .await
                        || is_fatal_status(last_status)
                    {
                        break 'coord;
                    }
                }
            }
        }

        // Shutdown teammate cleanly.
        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = (&mut engine_guard.0).await;
        let final_metrics = handle.metrics();
        last_cost = sanitize_cost_usd(last_cost).max(sanitize_cost_usd(final_metrics.cost_usd));
        last_turns = last_turns.max(final_metrics.turn);

        let (persisted, changed_files) = finalize_workspace(workspace, &agent_id).await;
        let worktree_branch = persisted.as_ref().and_then(|p| p.branch_name.clone());
        let worktree_path = persisted.as_ref().map(|p| p.effective_workdir.clone());

        {
            let mut guard = self.agents.lock().await;
            if let Some(entry) = guard.get_mut(&agent_id).and_then(AgentSlot::as_active_mut)
                && entry.generation == generation
            {
                entry.handle = None;
                if let Some(ref pw) = persisted {
                    entry.persisted_worktree = Some(pw.clone());
                }
            }
        }

        let _ = self.release_and_notify_tasks(&agent_id).await;

        let final_state = if is_fatal_status(last_status) {
            AgentState::Failed
        } else {
            AgentState::Stopped
        };
        self.update_snapshot(&snapshot_tx, |s| {
            s.apply_metrics(&final_metrics);
            s.state = final_state;
            s.last_status = Some(last_status);
            s.summary = last_summary.clone();
            s.cost_usd = last_cost;
            s.turns = last_turns;
            s.worktree_branch = worktree_branch.clone();
            s.worktree_path = worktree_path.clone();
            s.changed_files = changed_files.clone();
            s.updated_at = Utc::now().to_rfc3339();
        });

        self.cfg.parent_bus.emit(AgentEvent::SubagentFinished {
            agent_id,
            status: last_status,
            summary: truncate_preview(&last_summary, 200),
            cost_usd: last_cost,
            worktree_branch,
        });
    }

    /// Process a prioritized batch of unread teammate messages. Returns `true` if the teammate
    /// should exit its coordination loop (e.g., leader-authorized `ShutdownRequest` or actor closed).
    #[allow(clippy::too_many_arguments)]
    async fn handle_teammate_messages(
        &self,
        agent_id: &str,
        handle: &AgentHandle,
        events_rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
        completion_rx: &mut watch::Receiver<Option<TurnCompletion>>,
        expected_seq: &mut u64,
        snapshot_tx: &watch::Sender<AgentSnapshot>,
        stop_token: &CancellationToken,
        unread: &[MailboxMessage],
        last_status: &mut RunStatus,
        last_summary: &mut String,
        last_cost: &mut f64,
        last_turns: &mut u64,
    ) -> bool {
        // Security: only accept cooperative ShutdownRequest from the root leader.
        for msg in unread {
            if let MailboxKind::ShutdownRequest { request_id, .. } = &msg.kind
                && (msg.from == LEADER_AGENT_NAME || msg.from == "leader")
            {
                let _ = self
                    .mailbox
                    .send(
                        agent_id,
                        LEADER_AGENT_NAME,
                        MailboxKind::ShutdownResponse {
                            request_id: request_id.clone(),
                            approve: true,
                            reason: Some("Shutdown approved; exiting cleanly.".to_string()),
                        },
                    )
                    .await;
                *last_status = RunStatus::Done;
                *last_summary = "shutdown approved".to_string();
                return true;
            }
        }

        // Filter out unauthorized peer ShutdownRequests rather than letting peers kill teammates.
        let deliverable: Vec<&MailboxMessage> = unread
            .iter()
            .filter(|m| !m.kind.is_shutdown_request())
            .collect();
        if deliverable.is_empty() {
            return false;
        }

        let batch_prompt = format_teammate_inbox_batch_refs(&deliverable);
        self.update_snapshot(snapshot_tx, |s| {
            s.state = AgentState::Running;
            s.updated_at = Utc::now().to_rfc3339();
        });
        let (ok, st, sum, cost, turns) = self
            .submit_and_await_turn(
                agent_id,
                handle,
                events_rx,
                completion_rx,
                expected_seq,
                snapshot_tx,
                stop_token,
                batch_prompt,
                "failed to submit inbox batch to teammate",
            )
            .await;
        if !ok {
            *last_status = RunStatus::Error;
            *last_summary = sum;
            *last_cost = (*last_cost).max(cost);
            *last_turns = (*last_turns).max(turns);
            return true;
        }
        *last_status = st;
        *last_summary = self.redact(&sum);
        *last_cost = cost;
        *last_turns = turns;
        false
    }

    async fn resume_one_shot_agent(
        self: &Arc<Self>,
        agent_id: &str,
        followup_prompt: String,
    ) -> Result<()> {
        let (
            session_dir,
            mut child_cfg,
            child_depth,
            isolation,
            existing_persisted,
            disable_bash,
            allowed_tools,
            disallowed_tools,
            role_prompt_append,
            snapshot_tx,
        ) = {
            let guard = self.agents.lock().await;
            let entry = guard
                .get(agent_id)
                .and_then(AgentSlot::as_active)
                .ok_or_else(|| anyhow!("unknown agent `{agent_id}`"))?;
            let snap = entry.snapshot_tx.borrow().clone();
            (
                snap.session_dir,
                entry.child_cfg.clone(),
                entry.child_depth,
                entry.isolation,
                entry.persisted_worktree.clone(),
                entry.disable_bash,
                entry.allowed_tools.clone(),
                entry.disallowed_tools.clone(),
                entry.role_prompt_append.clone(),
                entry.snapshot_tx.clone(),
            )
        };

        // Recreate isolated workspace if this was a clean-cleaned worktree agent.
        let mut new_workspace: Option<IsolatedWorkspace> = None;
        let mut recreated_workspace = false;
        let mut persisted_for_run = existing_persisted;
        if isolation == IsolationMode::Worktree && !child_cfg.workdir.is_dir() {
            let parent_workdir = self.cfg.parent_workdir.clone();
            let ws = tokio::task::spawn_blocking(move || {
                IsolatedWorkspace::create(&parent_workdir, IsolationOptions::default())
            })
            .await
            .map_err(|e| anyhow!("worktree recreation panicked: {e}"))?
            .context("failed to recreate isolated worktree for resumed subagent")?;
            let new_workdir = ws.workdir().to_path_buf();
            child_cfg.workdir = new_workdir.clone();
            persisted_for_run = None;
            new_workspace = Some(ws);
            recreated_workspace = true;
            // Update persisted config.json so AgentEngine::open uses the live worktree path.
            let cfg_path = session_dir.join("config.json");
            if cfg_path.is_file() {
                let mut saved = SessionConfig::load_or_write(&cfg_path, &child_cfg)
                    .unwrap_or_else(|_| child_cfg.clone());
                saved.workdir = new_workdir.clone();
                saved.save_atomic(&cfg_path)?;
            }
            self.update_snapshot(&snapshot_tx, |s| {
                s.workdir = new_workdir;
                s.worktree_branch = None;
                s.worktree_path = None;
                s.changed_files.clear();
                s.updated_at = Utc::now().to_rfc3339();
            });
        }

        // Let AgentEngine::open load the child's existing frozen `harness/` snapshot with digest check.
        child_cfg.harness_dir = None;

        let engine = match self.build_child_engine(
            agent_id,
            session_dir,
            child_cfg.clone(),
            child_depth,
            false,
            disable_bash,
            allowed_tools.as_deref(),
            disallowed_tools.as_deref(),
            &role_prompt_append,
        ) {
            Ok(e) => e,
            Err(err) => {
                if let Some(ws) = new_workspace {
                    let _ = tokio::task::spawn_blocking(move || ws.cleanup()).await;
                }
                return Err(err);
            }
        };

        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed) + 1;
        let stop_token = self.lifecycle_cancel.child_token();

        let mut guard = self.agents.lock().await;
        if self.lifecycle_cancel.is_cancelled() {
            drop(guard);
            if let Some(ws) = new_workspace {
                let _ = tokio::task::spawn_blocking(move || ws.cleanup()).await;
            }
            bail!("team runtime is shutting down");
        }
        let mut combined_prompt = followup_prompt;
        if let Some(entry) = guard.get_mut(agent_id).and_then(AgentSlot::as_active_mut) {
            let queued_during_resume = std::mem::take(&mut entry.pending_resume_messages);
            for (_sender, msg_text) in queued_during_resume {
                combined_prompt.push_str("\n\n");
                combined_prompt.push_str(&msg_text);
            }
        }

        let child_event_bus = engine.bus.clone();
        child_event_bus.attach_activity_mirror(Arc::clone(&self.activity_tx));
        let (handle, engine_join) = engine.spawn();
        let runtime_arc = Arc::clone(self);
        let aid = agent_id.to_string();
        let handle_clone = handle.clone();
        let st_clone = stop_token.clone();

        let worker_join = tokio::spawn(async move {
            runtime_arc
                .drive_background_subagent(
                    aid,
                    generation,
                    handle_clone,
                    engine_join,
                    combined_prompt,
                    new_workspace,
                    persisted_for_run,
                    None,
                    snapshot_tx,
                    st_clone,
                )
                .await;
        });

        if let Some(entry) = guard.get_mut(agent_id).and_then(AgentSlot::as_active_mut) {
            if recreated_workspace {
                entry.persisted_worktree = None;
            }
            entry.child_cfg = child_cfg;
            entry.event_bus = child_event_bus;
            entry.generation = generation;
            entry.stop_token = stop_token;
            entry.handle = Some(handle);
            entry.join = Some(worker_join);
            entry.resuming = false;
        }
        drop(guard);
        self.bump_activity();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn await_single_turn(
        &self,
        agent_id: &str,
        handle: &AgentHandle,
        events_rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
        completion_rx: &mut watch::Receiver<Option<TurnCompletion>>,
        expected_seq: u64,
        snapshot_tx: &watch::Sender<AgentSnapshot>,
        stop_token: &CancellationToken,
    ) -> (RunStatus, String, f64, u64) {
        let mut cost_usd = snapshot_tx.borrow().cost_usd;
        let mut turns = snapshot_tx.borrow().turns;
        let mut tool_calls = 0u64;

        loop {
            if let Some(ref done) = *completion_rx.borrow()
                && done.seq >= expected_seq
            {
                let m = handle.metrics();
                let final_cost =
                    sanitize_cost_usd(done.cost_usd).max(sanitize_cost_usd(m.cost_usd));
                return (done.status, done.summary.clone(), final_cost, done.turn.max(m.turn));
            }

            tokio::select! {
                biased;
                _ = stop_token.cancelled() => {
                    handle.cancel_active_turn();
                    let m = handle.metrics();
                    let c = sanitize_cost_usd(cost_usd).max(sanitize_cost_usd(m.cost_usd));
                    return (RunStatus::Cancelled, "agent stopped".to_string(), c, turns.max(m.turn));
                }
                _ = self.lifecycle_cancel.cancelled() => {
                    handle.cancel_active_turn();
                    let m = handle.metrics();
                    let c = sanitize_cost_usd(cost_usd).max(sanitize_cost_usd(m.cost_usd));
                    return (RunStatus::Cancelled, "team runtime shutting down".to_string(), c, turns.max(m.turn));
                }
                changed = completion_rx.changed() => {
                    match changed {
                        Ok(()) => {
                            if let Some(ref done) = *completion_rx.borrow()
                                && done.seq >= expected_seq
                            {
                                let m = handle.metrics();
                                let final_cost = sanitize_cost_usd(done.cost_usd)
                                    .max(sanitize_cost_usd(m.cost_usd));
                                return (done.status, done.summary.clone(), final_cost, done.turn.max(m.turn));
                            }
                        }
                        Err(_) => {
                            let m = handle.metrics();
                            let c = sanitize_cost_usd(cost_usd).max(sanitize_cost_usd(m.cost_usd));
                            return (RunStatus::Error, "agent turn watcher closed unexpectedly".to_string(), c, turns.max(m.turn));
                        }
                    }
                }
                ev = events_rx.recv() => {
                    match ev {
                        Ok(env) => match env.event {
                            AgentEvent::TurnStarted { turn } => {
                                turns = turn;
                                self.update_snapshot(snapshot_tx, |s| {
                                    s.turns = turn;
                                    s.updated_at = Utc::now().to_rfc3339();
                                });
                            }
                            AgentEvent::ToolCallStarted { tool, .. } => {
                                tool_calls = tool_calls.saturating_add(1);
                                self.cfg.parent_bus.emit(AgentEvent::SubagentProgress {
                                    agent_id: agent_id.to_string(),
                                    turn: turns,
                                    tool_calls,
                                    cost_usd,
                                    status_line: format!("running tool `{tool}`"),
                                });
                            }
                            AgentEvent::MeterUpdated { meter }
                            | AgentEvent::StatusSnapshot { meter, .. } => {
                                self.update_snapshot(snapshot_tx, |s| s.apply_meter(&meter));
                                let snap = snapshot_tx.borrow();
                                cost_usd = snap.cost_usd;
                                turns = snap.turns;
                            }
                            AgentEvent::TurnFinished { turn, .. } => {
                                // Authoritative completion (with final cost/status) arrives via
                                // non-lossy `completion_rx` checked at the top of this loop.
                                turns = turns.max(turn);
                            }
                            _ => {}
                        },
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                            // Non-lossy `completion_rx` checked at top of loop prevents hanging if
                            // `TurnFinished` was evicted during heavy streaming.
                            continue;
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            let m = handle.metrics();
                            if let Some(ref done) = *completion_rx.borrow()
                                && done.seq >= expected_seq
                            {
                                let final_cost = sanitize_cost_usd(done.cost_usd)
                                    .max(sanitize_cost_usd(m.cost_usd));
                                return (done.status, done.summary.clone(), final_cost, done.turn.max(m.turn));
                            }
                            let c = sanitize_cost_usd(cost_usd).max(sanitize_cost_usd(m.cost_usd));
                            return (RunStatus::Error, "agent event bus closed unexpectedly".to_string(), c, turns.max(m.turn));
                        }
                    }
                }
            }
        }
    }

    async fn notify_parent(&self, source: String, text: String) {
        let handle = self.parent_handle.lock().ok().and_then(|g| g.clone());
        if let Some(h) = handle {
            let _ = h
                .send(ClientCommand::InjectNotification { source, text })
                .await;
        }
    }
}

async fn finalize_workspace(
    workspace: Option<IsolatedWorkspace>,
    agent_id: &str,
) -> (Option<PersistedWorktree>, Vec<String>) {
    let Some(mut ws) = workspace else {
        return (None, Vec::new());
    };
    let aid = agent_id.to_string();
    tokio::task::spawn_blocking(move || {
        let dirty = ws.has_changes_from_base().unwrap_or(true);
        if !dirty {
            let _ = ws.cleanup();
            return (None, Vec::new());
        }
        let changed_files = ws
            .capture_diff()
            .map(|d| d.changed_files)
            .unwrap_or_default();
        let suffix = &Uuid::new_v4().simple().to_string()[..8];
        let branch_name = format!("better-agent/{aid}-{suffix}");
        let persisted = ws
            .persist(Some(&branch_name))
            .or_else(|_| ws.persist(None))
            .ok();
        (persisted, changed_files)
    })
    .await
    .unwrap_or((None, Vec::new()))
}

async fn refresh_persisted_worktree_diff(pw: &PersistedWorktree) -> Vec<String> {
    let wt_dir = pw.worktree_dir.clone();
    let base = pw.base_commit.clone();
    tokio::task::spawn_blocking(move || match base {
        Some(b) => capture_git_diff_from_base(&wt_dir, &b)
            .map(|d| d.changed_files)
            .unwrap_or_default(),
        None => Vec::new(),
    })
    .await
    .unwrap_or_default()
}

fn is_tool_disabled(
    tool_name: &str,
    allowed_tools: Option<&[String]>,
    disallowed_tools: Option<&[String]>,
) -> bool {
    if let Some(disallowed) = disallowed_tools
        && disallowed.iter().any(|t| t == tool_name)
    {
        return true;
    }
    if let Some(allowed) = allowed_tools
        && !allowed.iter().any(|t| t == tool_name)
    {
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn build_child_system_append(
    agent_id: &str,
    role: &str,
    team_name: &str,
    task_scope: &str,
    mode: AgentMode,
    effective_workdir: &Path,
    isolation: IsolationMode,
    profile_body: Option<&str>,
    project_instructions: Option<&str>,
) -> String {
    let isolation_label = match isolation {
        IsolationMode::Inherit => "inherit",
        IsolationMode::Worktree => "worktree",
    };
    let mut parts = vec![format!(
        "## Agent Identity\n- agent_id: `{agent_id}`\n- role: `{role}`\n- team: `{team_name}`\n- task_scope: `{task_scope}`\n- mode: `{}`\n- workdir: `{}`\n- isolation: `{isolation_label}`\n- os: `{}`\n\nFocus strictly on your assigned task and return a clear, factual summary of findings or changes.",
        mode.as_str(),
        effective_workdir.display(),
        std::env::consts::OS,
    )];
    if mode == AgentMode::Persistent {
        parts.push(
            "You are a persistent teammate. After finishing your current task, update the shared `task_board` and message `lead` via `send_message` with concise results."
                .to_string(),
        );
    }
    if let Some(body) = profile_body.map(str::trim).filter(|b| !b.is_empty()) {
        parts.push(format!("## Role Instructions ({role})\n{body}"));
    }
    if let Some(proj) = project_instructions
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        parts.push(proj.to_string());
    }
    parts.join("\n\n")
}

fn prioritize_messages(messages: &mut [MailboxMessage]) {
    messages.sort_by_key(|m| {
        if m.kind.is_shutdown_request() && (m.from == LEADER_AGENT_NAME || m.from == "leader") {
            0u8
        } else if m.from == LEADER_AGENT_NAME || m.from == "leader" {
            1u8
        } else {
            2u8
        }
    });
}

struct ResolvedProviderTarget {
    kind: ProviderKind,
    api_base: &'static str,
    api_key_env: &'static str,
    default_model: Option<&'static str>,
    hint_login: &'static str,
    is_preset: bool,
}

fn resolve_provider_target(raw_provider: &str) -> Result<ResolvedProviderTarget> {
    if let Some(preset) = service_preset(raw_provider) {
        return Ok(ResolvedProviderTarget {
            kind: preset.provider,
            api_base: preset.api_base,
            api_key_env: preset.api_key_env,
            default_model: Some(preset.default_model),
            hint_login: preset.id,
            is_preset: true,
        });
    }
    if let Some(kind) = ProviderKind::parse(raw_provider) {
        let preset_id = match kind {
            ProviderKind::OpenAiChat => "deepseek",
            ProviderKind::OpenAiResponses => "openai",
            ProviderKind::Anthropic => "anthropic",
        };
        return Ok(ResolvedProviderTarget {
            kind,
            api_base: kind.default_api_base(),
            api_key_env: kind.default_api_key_env(),
            default_model: service_preset(preset_id).map(|p| p.default_model),
            hint_login: preset_id,
            is_preset: false,
        });
    }
    let available = service_presets()
        .iter()
        .map(|p| p.id)
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "unknown subagent provider `{raw_provider}` (supported presets: {available}; protocols: openai-chat, openai-responses, anthropic)"
    );
}

fn redact_mailbox_kind_with(runtime: &TeamRuntime, kind: MailboxKind) -> MailboxKind {
    match kind {
        MailboxKind::Text { text, summary } => MailboxKind::Text {
            text: runtime.redact(&text),
            summary: summary.map(|s| runtime.redact(&s)),
        },
        MailboxKind::IdleNotification {
            summary,
            completed_task_id,
        } => MailboxKind::IdleNotification {
            summary: summary.map(|s| runtime.redact(&s)),
            completed_task_id,
        },
        MailboxKind::ShutdownRequest { request_id, reason } => MailboxKind::ShutdownRequest {
            request_id: runtime.redact(&request_id),
            reason: runtime.redact(&reason),
        },
        MailboxKind::ShutdownResponse {
            request_id,
            approve,
            reason,
        } => MailboxKind::ShutdownResponse {
            request_id: runtime.redact(&request_id),
            approve,
            reason: reason.map(|r| runtime.redact(&r)),
        },
        MailboxKind::TaskAssignment { task_id, subject } => MailboxKind::TaskAssignment {
            task_id,
            subject: runtime.redact(&subject),
        },
    }
}

fn mailbox_kind_text(kind: &MailboxKind) -> String {
    match kind {
        MailboxKind::Text { text, .. } => text.clone(),
        MailboxKind::IdleNotification {
            summary,
            completed_task_id,
        } => match (completed_task_id, summary) {
            (Some(tid), Some(s)) => format!("idle (completed task #{tid}): {s}"),
            (Some(tid), None) => format!("idle (completed task #{tid})"),
            (None, Some(s)) => format!("idle: {s}"),
            (None, None) => "idle".to_string(),
        },
        MailboxKind::ShutdownRequest { request_id, reason } => {
            format!("shutdown_request[{request_id}]: {reason}")
        }
        MailboxKind::ShutdownResponse {
            request_id,
            approve,
            reason,
        } => format!(
            "shutdown_response[{request_id}] approve={approve}{}",
            reason
                .as_deref()
                .map(|r| format!(": {r}"))
                .unwrap_or_default()
        ),
        MailboxKind::TaskAssignment { task_id, subject } => {
            format!("Assigned Task #{task_id}: {subject}")
        }
    }
}

fn format_teammate_inbox_batch_refs(messages: &[&MailboxMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&wrap_teammate_message(&msg.from, &msg.kind));
    }
    out
}

/// Case-insensitively escape both opening and closing XML boundary tags (including optional
/// leading whitespace after `<`/`</` and arbitrary attributes or trailing whitespace) so
/// untrusted payloads cannot forge or break out of `<tag ...>...</tag>` prompt envelopes.
pub(crate) fn escape_xml_boundary_tags(text: &str, tag: &str) -> String {
    let lower_tag = tag.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'/' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
            }
            let tag_end = j + lower_tag.len();
            if tag_end <= bytes.len()
                && bytes[j..tag_end].eq_ignore_ascii_case(lower_tag.as_bytes())
                && (tag_end == bytes.len()
                    || bytes[tag_end].is_ascii_whitespace()
                    || matches!(bytes[tag_end], b'>' | b'/'))
            {
                out.push_str("&lt;");
                i += 1;
                continue;
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn wrap_teammate_message(from: &str, kind: &MailboxKind) -> String {
    let safe_from = escape_xml_boundary_tags(&from.replace('"', "'"), "teammate-message");
    let body = mailbox_kind_text(kind);
    let safe_body = escape_xml_boundary_tags(&body, "teammate-message");
    format!(
        "<teammate-message from=\"{safe_from}\" kind=\"{}\">\n{safe_body}\n</teammate-message>",
        kind.kind_name()
    )
}

fn format_task_notification(
    agent_id: &str,
    status: RunStatus,
    cost_usd: f64,
    worktree_branch: Option<&str>,
    worktree_path: Option<&std::path::Path>,
    changed_files: &[String],
    summary: &str,
) -> String {
    let safe_id = escape_xml_boundary_tags(&agent_id.replace('"', "'"), "task-notification");
    let safe_summary = escape_xml_boundary_tags(summary, "task-notification");
    let mut lines = vec![
        format!(
            "<task-notification agent_id=\"{safe_id}\" status=\"{status:?}\" cost_usd=\"{cost_usd:.4}\">"
        ),
        safe_summary,
    ];
    if let Some(branch) = worktree_branch {
        lines.push(format!(
            "worktree_branch: {}",
            escape_xml_boundary_tags(branch, "task-notification")
        ));
    }
    if let Some(path) = worktree_path {
        let p = path.display().to_string();
        lines.push(format!(
            "worktree_path: {}",
            escape_xml_boundary_tags(&p, "task-notification")
        ));
    }
    if !changed_files.is_empty() {
        let joined = changed_files
            .iter()
            .map(|f| escape_xml_boundary_tags(f, "task-notification"))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("changed_files: {joined}"));
    }
    lines.push("</task-notification>".to_string());
    lines.join("\n")
}

fn truncate_preview(text: &str, max_chars: usize) -> String {
    let single_line: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let trimmed = single_line.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let head: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{head}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xml_boundary_escaping_neutralizes_case_whitespace_and_opening_variants() {
        let raw = "a </task-notification> b </TASK-NOTIFICATION > c <Task-Notification agent_id=\"x\"> d </  task-notification>";
        let escaped = escape_xml_boundary_tags(raw, "task-notification");
        let lower = escaped.to_ascii_lowercase();
        assert!(!lower.contains("<task-notification"));
        assert!(!lower.contains("</task-notification"));
        assert!(!lower.contains("</  task-notification"));
        assert!(escaped.contains("&lt;/task-notification>"));
        assert!(escaped.contains("&lt;Task-Notification"));
    }

    #[test]
    fn message_prioritization_orders_leader_shutdown_then_leader_then_peers() {
        let mk = |id: &str, from: &str, kind: MailboxKind| MailboxMessage {
            id: id.into(),
            from: from.into(),
            to: "w1".into(),
            ts_ms: 1,
            read: false,
            kind,
        };
        let mut msgs = vec![
            mk(
                "1",
                "peer-a",
                MailboxKind::Text {
                    text: "a".into(),
                    summary: None,
                },
            ),
            mk(
                "2",
                "lead",
                MailboxKind::Text {
                    text: "b".into(),
                    summary: None,
                },
            ),
            mk(
                "3",
                "peer-b",
                MailboxKind::ShutdownRequest {
                    request_id: "r1".into(),
                    reason: "spoofed".into(),
                },
            ),
            mk(
                "4",
                "lead",
                MailboxKind::ShutdownRequest {
                    request_id: "r2".into(),
                    reason: "legit".into(),
                },
            ),
        ];
        prioritize_messages(&mut msgs);
        let ids: Vec<&str> = msgs.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["4", "2", "1", "3"]);
    }
}
