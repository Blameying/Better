use better_harness::{
    HarnessTree, HooksConfig, RenderContext, SurfaceSpec, ValidationOptions, default_better_home,
    load_session_snapshot, render_system_prompt, resolve_harness,
};
use better_protocol::{
    AgentEvent, ChildTrajectoryRef, ClientCommand, CommandEnvelope, CompactionReason,
    ContextMutationReason, EventEnvelope, ImageAttachment, RunStatus, TrajectoryEvent,
    TrajectoryUsage,
};
use better_providers::{
    ErrorCategory, NullStreamSink, Provider, ProviderError, ProviderKind, ProviderRequest,
    RetryPolicy, StreamDelta, StreamSink, convert_transcript, create_provider, execute_with_retry,
};
use secrecy::SecretString;
use serde_json::{Value, json};
use std::fs::{self, OpenOptions};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, broadcast, mpsc, watch};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::bash::{bash_tool_specs, parse_bash_args, run_bash};
use crate::calltrace::CallTrace;
use crate::compaction::{
    COMPACTION_PREFIX, COMPACTION_SUFFIX, COMPACTION_SYSTEM_PROMPT, estimate_items_tokens,
    render_for_summary_bounded, should_compact, split_for_compaction,
};
use crate::config::SessionConfig;
use crate::harness_obs::detect_harness_components;
use crate::hooks::{
    BashHook, CredentialResolver, EnvCredentialResolver, FileHookEngine, HookDecision, HookRecord,
    NoopHook,
};
use crate::meter::{PricingTable, SessionMeta, now_ms};
use crate::tools::{
    AgentIdentity, AgentTool, CostBudget, DEFAULT_MAX_PARALLEL_TOOLS, ToolExecContext, usd_to_micro,
};
use crate::trajectory::TrajectoryWriter;
use crate::transcript::{EditDetection, TranscriptStore};
use crate::INTERACTIVE_NOTE;

const NO_RESULT: &str =
    "[harness] this tool call has no result: the agent process stopped before it returned";
const INTERRUPTED_RESULT: &str = "[interrupted by the user before this finished]";

/// Broadcast channel publishing versioned `EventEnvelope` frames to any attached UI/client.
#[derive(Clone)]
pub struct EventBus {
    session_id: String,
    seq: Arc<AtomicU64>,
    tx: broadcast::Sender<EventEnvelope>,
    activity_tx: Arc<watch::Sender<u64>>,
    mirror_activity: Arc<OnceLock<Arc<watch::Sender<u64>>>>,
}

impl EventBus {
    pub fn new(session_id: impl Into<String>, capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        let (activity_tx, _) = watch::channel(0u64);
        Self {
            session_id: session_id.into(),
            seq: Arc::new(AtomicU64::new(1)),
            tx,
            activity_tx: Arc::new(activity_tx),
            mirror_activity: Arc::new(OnceLock::new()),
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.tx.subscribe()
    }

    /// Subscribe to a zero-clone monotonic activity counter bumped on every [`EventBus::emit`].
    pub fn subscribe_activity(&self) -> watch::Receiver<u64> {
        self.activity_tx.subscribe()
    }

    /// Attach a shared parent activity channel (e.g. `TeamRuntime`) that is bumped lock-free
    /// whenever this bus emits an event.
    pub fn attach_activity_mirror(&self, mirror: Arc<watch::Sender<u64>>) {
        let _ = self.mirror_activity.set(mirror);
    }

    pub fn emit(&self, event: AgentEvent) {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        let env = EventEnvelope::new(seq, now_ms(), self.session_id.clone(), event);
        let _ = self.tx.send(env);
        self.activity_tx.send_replace(seq);
        if let Some(mirror) = self.mirror_activity.get() {
            mirror.send_modify(|v| *v = v.wrapping_add(1));
        }
    }
}

struct BusStreamSink {
    turn: u64,
    bus: EventBus,
}

impl StreamSink for BusStreamSink {
    fn on_delta(&self, delta: StreamDelta) {
        match delta {
            StreamDelta::Text(d) => self.bus.emit(AgentEvent::TextDelta {
                turn: self.turn,
                delta: d,
            }),
            StreamDelta::Reasoning(d) => self.bus.emit(AgentEvent::ReasoningDelta {
                turn: self.turn,
                delta: d,
            }),
        }
    }
}

type PendingInbox = Arc<std::sync::Mutex<Vec<(String, Vec<ImageAttachment>, bool)>>>;

struct PendingSubmitPermit(Arc<AtomicUsize>);
impl Drop for PendingSubmitPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

enum ActorPayload {
    Command(CommandEnvelope),
    UpdateFirstContext {
        full: Option<String>,
        incremental: Option<String>,
    },
    SyncBarrier(tokio::sync::oneshot::Sender<()>),
    RunIdleBlocking {
        task: Box<dyn FnOnce() + Send>,
    },
}

struct ActorMessage {
    payload: ActorPayload,
    cancel: Option<CancellationToken>,
    submit_permit: Option<PendingSubmitPermit>,
    is_system: bool,
}

type AttentionAckHandler = Arc<dyn Fn(Option<u64>) + Send + Sync>;
type ViewingLatestHandler = Arc<dyn Fn(bool) + Send + Sync>;
type PreTurnHook = Arc<dyn Fn(u64, CancellationToken) -> Option<(String, Option<String>)> + Send + Sync>;

/// Non-lossy completion record emitted via `watch` channel whenever `ClientCommand::Submit`
/// finishes, preventing callers from missing `AgentEvent::TurnFinished` if the broadcast
/// `EventBus` lags during heavy streaming.
fn sanitize_cost_usd(cost: f64) -> f64 {
    if cost.is_finite() && cost >= 0.0 {
        cost
    } else {
        0.0
    }
}

/// Authoritative, non-lossy runtime metrics snapshot published via `tokio::sync::watch`.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionMetrics {
    pub turn: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub total_tokens: u64,
    pub last_context_tokens: u64,
    pub context_window: Option<u64>,
    /// Display/effective model ID (prefers backend-resolved model ID reported by the API).
    pub model: String,
    /// Configured request model ID (`SessionConfig.model`, updated only by `SwitchModel`).
    pub configured_model: String,
    pub provider: String,
    pub api_base: String,
    pub api_key_env: String,
    pub display_name: String,
}

#[derive(Debug, Clone)]
pub struct TurnCompletion {
    pub seq: u64,
    pub turn: u64,
    pub status: RunStatus,
    pub summary: String,
    pub cost_usd: f64,
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn truncate_tool_output(text: String, max_chars: usize) -> String {
    if max_chars == 0 || text.chars().count() <= max_chars {
        return text;
    }
    crate::bash::truncate_middle(&text, max_chars, None)
}

fn truncate_bash_output_preserving_exit(text: &str, max_chars: usize) -> String {
    if max_chars == 0 || text.chars().count() <= max_chars {
        return text.to_string();
    }
    match text.trim_end_matches('\n').rsplit_once('\n') {
        Some((body, footer))
            if footer.starts_with("[exit ") || footer.starts_with("[killed ") =>
        {
            let footer_with_nl = format!("\n{footer}");
            let f_chars = footer_with_nl.chars().count();
            if f_chars >= max_chars {
                footer.chars().take(max_chars).collect()
            } else {
                let body_trimmed = crate::bash::truncate_middle(body, max_chars - f_chars, None);
                format!("{body_trimmed}{footer_with_nl}")
            }
        }
        _ => crate::bash::truncate_middle(text, max_chars, None),
    }
}

/// Handle held by frontends to send standardized commands and subscribe to runtime events.
#[derive(Clone)]
pub struct AgentHandle {
    cmd_tx: mpsc::Sender<ActorMessage>,
    bus: EventBus,
    cancel_root: Arc<std::sync::Mutex<Vec<CancellationToken>>>,
    pending_inbox: PendingInbox,
    pending_inbox_notify: Arc<tokio::sync::Notify>,
    turn_active: Arc<AtomicBool>,
    pending_submits: Arc<AtomicUsize>,
    total_tokens: Arc<AtomicU64>,
    turn_completion_rx: watch::Receiver<Option<TurnCompletion>>,
    metrics_rx: watch::Receiver<SessionMetrics>,
    session_ready: AgentEvent,
    attention_ack_handler: Option<AttentionAckHandler>,
    viewing_latest_handler: Option<ViewingLatestHandler>,
}

impl AgentHandle {
    pub async fn send(&self, command: ClientCommand) -> anyhow::Result<()> {
        match command {
            ClientCommand::Cancel => {
                self.cancel_active_turn();
                Ok(())
            }
            ClientCommand::AcknowledgeAttention { notification_id } => {
                if let Some(ref handler) = self.attention_ack_handler {
                    handler(notification_id);
                }
                Ok(())
            }
            ClientCommand::SetViewingLatest { viewing } => {
                if let Some(ref handler) = self.viewing_latest_handler {
                    handler(viewing);
                }
                Ok(())
            }
            ClientCommand::QueueMessage { text, images } => {
                if self.cmd_tx.is_closed() {
                    anyhow::bail!("runtime command loop has shut down");
                }
                if let Ok(mut inbox) = self.pending_inbox.lock() {
                    inbox.push((text, images, false));
                }
                self.pending_inbox_notify.notify_one();
                Ok(())
            }
            ClientCommand::InjectNotification { source, text } => {
                if self.cmd_tx.is_closed() {
                    anyhow::bail!("runtime command loop has shut down");
                }
                let formatted = format!("[notification:{source}]\n{text}");
                if let Ok(mut inbox) = self.pending_inbox.lock() {
                    inbox.push((formatted, Vec::new(), true));
                }
                self.pending_inbox_notify.notify_one();
                Ok(())
            }
            other => {
                // Pre-register a fresh CancellationToken without overwriting any currently
                // running turn's token so queueing Submit/Compact never orphans Ctrl-C cancel.
                let cancel = if matches!(
                    other,
                    ClientCommand::Submit { .. } | ClientCommand::Compact { .. }
                ) {
                    let tok = CancellationToken::new();
                    if let Ok(mut guard) = self.cancel_root.lock() {
                        guard.retain(|t| !t.is_cancelled());
                        guard.push(tok.clone());
                    }
                    Some(tok)
                } else {
                    None
                };
                let permit = self
                    .cmd_tx
                    .reserve()
                    .await
                    .map_err(|_| anyhow::anyhow!("runtime command loop has shut down"))?;
                let submit_permit = if matches!(other, ClientCommand::Submit { .. }) {
                    self.pending_submits.fetch_add(1, Ordering::AcqRel);
                    Some(PendingSubmitPermit(Arc::clone(&self.pending_submits)))
                } else {
                    None
                };
                permit.send(ActorMessage {
                    payload: ActorPayload::Command(CommandEnvelope::new(other)),
                    cancel,
                    submit_permit,
                    is_system: false,
                });
                Ok(())
            }
        }
    }

    /// Submit a runtime/system-generated prompt (e.g. `/goal` steering, `/loop` fire, or
    /// background inbox auto-wake) without counting it as a human-authored prompt for auto-naming.
    pub async fn submit_system(&self, text: String) -> anyhow::Result<()> {
        let tok = CancellationToken::new();
        if let Ok(mut guard) = self.cancel_root.lock() {
            guard.retain(|t| !t.is_cancelled());
            guard.push(tok.clone());
        }
        let permit = self
            .cmd_tx
            .reserve()
            .await
            .map_err(|_| anyhow::anyhow!("runtime command loop has shut down"))?;
        self.pending_submits.fetch_add(1, Ordering::AcqRel);
        let submit_permit = Some(PendingSubmitPermit(Arc::clone(&self.pending_submits)));
        permit.send(ActorMessage {
            payload: ActorPayload::Command(CommandEnvelope::new(ClientCommand::Submit {
                text,
                images: Vec::new(),
            })),
            cancel: Some(tok),
            submit_permit,
            is_system: true,
        });
        Ok(())
    }

    /// Replace the engine's unconsumed initial context block (if no turn has consumed it yet) or
    /// append `incremental` via `AddContext` (when the session has already started or resumed).
    pub async fn update_first_context(
        &self,
        full: Option<String>,
        incremental: Option<String>,
    ) -> anyhow::Result<()> {
        let permit = self
            .cmd_tx
            .reserve()
            .await
            .map_err(|_| anyhow::anyhow!("runtime command loop has shut down"))?;
        permit.send(ActorMessage {
            payload: ActorPayload::UpdateFirstContext { full, incremental },
            cancel: None,
            submit_permit: None,
            is_system: true,
        });
        Ok(())
    }

    /// Queue a runtime/system-generated steering prompt while a turn is active without marking it
    /// as human input for auto-naming.
    pub fn queue_system_message(&self, text: String) -> anyhow::Result<()> {
        if self.cmd_tx.is_closed() {
            anyhow::bail!("runtime command loop has shut down");
        }
        if let Ok(mut inbox) = self.pending_inbox.lock() {
            inbox.push((text, Vec::new(), true));
        }
        self.pending_inbox_notify.notify_one();
        Ok(())
    }

    /// Explicitly rename this session (persisted and locked against future auto-renaming).
    pub async fn rename_session(&self, name: String) -> anyhow::Result<()> {
        self.send(ClientCommand::RenameSession { name }).await
    }

    /// Report whether the user is currently viewing this session's latest messages.
    pub async fn set_viewing_latest(&self, viewing: bool) -> anyhow::Result<()> {
        self.send(ClientCommand::SetViewingLatest { viewing }).await
    }

    /// Acknowledge that the user has viewed this session's latest messages.
    pub async fn acknowledge_attention(&self, notification_id: Option<u64>) -> anyhow::Result<()> {
        self.send(ClientCommand::AcknowledgeAttention { notification_id })
            .await
    }

    pub fn cancel_active_turn(&self) {
        if let Ok(mut guard) = self.cancel_root.lock() {
            for tok in guard.drain(..) {
                tok.cancel();
            }
        }
    }

    pub fn is_closed(&self) -> bool {
        self.cmd_tx.is_closed()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.bus.subscribe()
    }

    /// Subscribe to a zero-clone monotonic activity counter bumped on every event emitted by this
    /// session's [`EventBus`].
    pub fn subscribe_activity(&self) -> watch::Receiver<u64> {
        self.bus.subscribe_activity()
    }

    /// Access the underlying `EventBus` for runtime supervisors emitting session-level events.
    pub fn bus(&self) -> &EventBus {
        &self.bus
    }

    /// Canonical session ID for this engine.
    pub fn session_id(&self) -> &str {
        &self.bus.session_id
    }

    /// Emit the initial `SessionReady` event onto the bus after a frontend has subscribed.
    pub fn announce_ready(&self) {
        self.bus.emit(self.session_ready.clone());
    }

    /// Return `true` while a `Submit` turn is queued or actively executing.
    pub fn is_busy(&self) -> bool {
        self.turn_active.load(Ordering::Acquire)
            || self.pending_submits.load(Ordering::Acquire) > 0
    }

    /// Return the authoritative cumulative session token count (`input + output`).
    pub fn total_tokens(&self) -> u64 {
        self.total_tokens.load(Ordering::Acquire)
    }

    /// Return `true` if queued messages or notifications are waiting in `pending_inbox`.
    pub fn has_pending_inbox(&self) -> bool {
        self.pending_inbox
            .lock()
            .map(|g| !g.is_empty())
            .unwrap_or(false)
    }

    /// Return `true` if either `pending_inbox` has waiting items OR a turn is queued/active.
    /// Checks `pending_inbox` BEFORE `is_busy()` to prevent a TOCTOU false-idle window during
    /// `inbox_wake`, which sets `turn_active = true` before draining `pending_inbox`.
    pub fn is_busy_or_has_inbox(&self) -> bool {
        self.has_pending_inbox() || self.is_busy()
    }

    /// Atomically drain any queued messages currently waiting in `pending_inbox`.
    /// Each tuple is `(text, images, is_system)`.
    pub fn take_pending_inbox(&self) -> Vec<(String, Vec<ImageAttachment>, bool)> {
        self.pending_inbox
            .lock()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default()
    }

    /// Subscribe to non-lossy `TurnCompletion` notifications (immune to `EventBus` broadcast lag).
    pub fn subscribe_turn_completion(&self) -> watch::Receiver<Option<TurnCompletion>> {
        self.turn_completion_rx.clone()
    }

    /// Wait until all previously queued `cmd_tx` control commands (e.g. `RenameSession`,
    /// `SwitchModel`, `UpdateConfig`) have been processed by the actor loop.
    pub async fn sync_barrier(&self) {
        let (tx, rx) = tokio::sync::oneshot::channel();
        if self
            .cmd_tx
            .send(ActorMessage {
                payload: ActorPayload::SyncBarrier(tx),
                cancel: None,
                submit_permit: None,
                is_system: true,
            })
            .await
            .is_ok()
        {
            let _ = rx.await;
        }
    }

    /// Execute a blocking closure on Tokio's blocking pool strictly between turns inside the
    /// engine actor loop so concurrent submits, `/loop` ticks, `auto_wake_inbox`, and `/model`
    /// switches cannot mutate on-disk session files while the closure runs.
    pub async fn run_when_idle_blocking<F, R>(&self, f: F) -> anyhow::Result<R>
    where
        F: FnOnce() -> anyhow::Result<R> + Send + 'static,
        R: Send + 'static,
    {
        if self.is_busy() {
            anyhow::bail!("active turn in progress; wait for it to finish");
        }
        let (res_tx, res_rx) = tokio::sync::oneshot::channel();
        self.cmd_tx
            .send(ActorMessage {
                payload: ActorPayload::RunIdleBlocking {
                    task: Box::new(move || {
                        let _ = res_tx.send(f());
                    }),
                },
                cancel: None,
                submit_permit: None,
                is_system: true,
            })
            .await
            .map_err(|_| anyhow::anyhow!("agent engine stopped before idle operation ran"))?;
        res_rx
            .await
            .map_err(|_| anyhow::anyhow!("idle operation was aborted before completing"))?
    }

    /// Return the latest authoritative session metrics (immune to `EventBus` broadcast lag).
    pub fn metrics(&self) -> SessionMetrics {
        self.metrics_rx.borrow().clone()
    }

    /// Subscribe to authoritative `SessionMetrics` watch updates.
    pub fn subscribe_metrics(&self) -> watch::Receiver<SessionMetrics> {
        self.metrics_rx.clone()
    }
}

struct TurnActiveGuard {
    turn_active: Arc<AtomicBool>,
    _submit_permit: Option<PendingSubmitPermit>,
}
impl Drop for TurnActiveGuard {
    fn drop(&mut self) {
        self.turn_active.store(false, Ordering::Release);
    }
}

/// Core FreeHand-style runtime engine.
pub struct AgentEngine {
    pub session_dir: PathBuf,
    pub log_dir: PathBuf,
    pub state_dir: PathBuf,
    pub out_dir: PathBuf,
    pub cfg: SessionConfig,
    pub meta: SessionMeta,
    pub transcript: TranscriptStore,
    pub prompt: String,
    pub harness_tree: Option<HarnessTree>,
    pub file_hooks: Option<FileHookEngine>,
    pub provider: Arc<dyn Provider>,
    pub api_key: Option<SecretString>,
    pub hook: Arc<dyn BashHook>,
    pub credentials: Arc<dyn CredentialResolver>,
    pub bus: EventBus,
    pub trace: CallTrace,
    pub trajectory: TrajectoryWriter,
    span_seq: u64,
    pub identity: Arc<AgentIdentity>,
    extra_tools: Vec<Arc<dyn AgentTool>>,
    shared_budget: Option<Arc<CostBudget>>,
    disable_post_turn_hooks: bool,
    disable_bash: bool,
    system_prompt_append: Option<String>,
    turn_active: Arc<AtomicBool>,
    total_tokens: Arc<AtomicU64>,
    metrics_tx: watch::Sender<SessionMetrics>,
    resumed: bool,
    notes: Vec<String>,
    request_ends: Vec<usize>,
    pending_inbox: PendingInbox,
    pending_inbox_notify: Arc<tokio::sync::Notify>,
    auto_wake_inbox: bool,
    pending_first_ctx: Option<String>,
    first_ctx_consumed: bool,
    user_name: String,
    resolved_model: Option<String>,
    attention_ack_handler: Option<AttentionAckHandler>,
    viewing_latest_handler: Option<ViewingLatestHandler>,
    pre_turn_hook: Option<PreTurnHook>,
    title_gen_seq: u64,
    auto_title_tx: Option<mpsc::UnboundedSender<(u64, crate::title::GeneratedTitle)>>,
    title_shutdown: CancellationToken,
}

impl AgentEngine {
    pub fn open(
        session_dir: PathBuf,
        initial_cfg: SessionConfig,
        api_key: Option<SecretString>,
        hook: Option<Arc<dyn BashHook>>,
        custom_provider: Option<Box<dyn Provider>>,
    ) -> anyhow::Result<Self> {
        Self::open_with_shared_provider(
            session_dir,
            initial_cfg,
            api_key,
            hook,
            custom_provider.map(Arc::from),
        )
    }

    pub fn open_with_shared_provider(
        session_dir: PathBuf,
        initial_cfg: SessionConfig,
        api_key: Option<SecretString>,
        hook: Option<Arc<dyn BashHook>>,
        custom_provider: Option<Arc<dyn Provider>>,
    ) -> anyhow::Result<Self> {
        let session_dir = if session_dir.is_absolute() {
            session_dir
        } else {
            std::env::current_dir()?.join(session_dir)
        };
        let log_dir = session_dir.join("log");
        let state_dir = session_dir.join(".state");
        let out_dir = log_dir.join("outputs");
        fs::create_dir_all(&out_dir)?;
        fs::create_dir_all(&state_dir)?;

        let cfg_path = session_dir.join("config.json");
        let explicit_harness_override = initial_cfg.harness_dir.clone();
        let better_home_override = initial_cfg.better_home_override.clone();
        let agent_depth = initial_cfg.agent_depth;
        let session_id_override = initial_cfg.session_id_override.clone();
        let cfg_existed = cfg_path.is_file();
        let mut cfg = if cfg_existed {
            let text = fs::read_to_string(&cfg_path)?;
            serde_json::from_str::<SessionConfig>(&text)?
        } else {
            initial_cfg.clone()
        };
        cfg.better_home_override = better_home_override;
        cfg.agent_depth = agent_depth;
        cfg.session_id_override = session_id_override.clone();
        let meta_path = state_dir.join("meta.json");
        let (meta, resumed_meta) = if meta_path.is_file() {
            let txt = fs::read_to_string(&meta_path)?;
            (serde_json::from_str::<SessionMeta>(&txt)?, true)
        } else {
            let canonical_id = session_id_override
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            (SessionMeta::new(canonical_id), false)
        };

        let initial_total_tokens = meta.input_tokens.saturating_add(meta.output_tokens);
        let mut transcript = TranscriptStore::new(&session_dir);
        let resumed_tx = transcript.load_existing()?;
        let resumed = resumed_meta || resumed_tx;
        let has_prior_transcript = !transcript.items.is_empty();
        let is_forked = meta.forked_from.is_some();
        transcript.edit_pending = meta.transcript_edit_pending;

        let mut meta = meta;
        if let Some(existing) = meta.display_name.clone() {
            meta.display_name = crate::title::sanitize_session_name(&existing);
        }
        if resumed && meta.user_message_count == 0 && !transcript.items.is_empty() {
            let historical =
                crate::title::extract_user_prompts_for_title(&transcript.items, 100, 100_000);
            meta.user_message_count = historical.len() as u64;
            if meta.title_seed_prompts.is_empty() {
                meta.title_seed_prompts = historical.into_iter().take(3).collect();
            }
        }
        if meta.display_name.is_none() {
            let derived = if resumed {
                meta.title_seed_prompts
                    .first()
                    .and_then(|p| crate::title::derive_placeholder_title(p))
                    .or_else(|| {
                        crate::title::extract_user_prompts_for_title(&transcript.items, 1, 400)
                            .into_iter()
                            .next()
                            .and_then(|p| crate::title::derive_placeholder_title(&p))
                    })
            } else {
                None
            };
            meta.display_name = Some(
                derived.unwrap_or_else(|| crate::title::generate_placeholder_name(&meta.session_id)),
            );
        }

        let provider: Arc<dyn Provider> =
            custom_provider.unwrap_or_else(|| Arc::from(create_provider(cfg.provider)));
        let bus = EventBus::new(meta.session_id.clone(), 2048);
        let trace = CallTrace::for_session(&session_dir);
        let trajectory = TrajectoryWriter::open(&log_dir, "lead");
        let user_name = std::env::var("USER")
            .or_else(|_| std::env::var("USERNAME"))
            .unwrap_or_else(|_| "user".to_string());
        let mut root_identity = AgentIdentity::root(meta.session_id.clone());
        root_identity.depth = cfg.agent_depth;
        let identity = Arc::new(root_identity);

        let initial_metrics = SessionMetrics {
            turn: meta.turn,
            cost_usd: if meta.cost_known && meta.cost_usd.is_finite() && meta.cost_usd >= 0.0 {
                meta.cost_usd
            } else {
                0.0
            },
            cost_known: meta.cost_known,
            total_tokens: initial_total_tokens,
            last_context_tokens: meta.last_context_tokens,
            context_window: None,
            model: cfg.model.clone(),
            configured_model: cfg.model.clone(),
            provider: cfg.provider.as_str().to_string(),
            api_base: cfg.api_base.clone(),
            api_key_env: cfg.api_key_env.clone(),
            display_name: meta
                .display_name
                .clone()
                .unwrap_or_else(|| crate::title::generate_placeholder_name(&meta.session_id)),
        };
        let (metrics_tx, _) = watch::channel(initial_metrics);

        let mut engine = Self {
            session_dir,
            log_dir,
            state_dir,
            out_dir,
            cfg,
            meta,
            transcript,
            prompt: String::new(),
            harness_tree: None,
            file_hooks: None,
            provider,
            api_key,
            hook: hook.unwrap_or_else(|| Arc::new(NoopHook)),
            credentials: Arc::new(EnvCredentialResolver),
            bus,
            trace,
            trajectory,
            span_seq: 0,
            identity,
            extra_tools: Vec::new(),
            shared_budget: None,
            disable_post_turn_hooks: false,
            disable_bash: false,
            system_prompt_append: None,
            turn_active: Arc::new(AtomicBool::new(false)),
            total_tokens: Arc::new(AtomicU64::new(initial_total_tokens)),
            metrics_tx,
            resumed,
            notes: Vec::new(),
            request_ends: Vec::new(),
            pending_inbox: Arc::new(std::sync::Mutex::new(Vec::new())),
            pending_inbox_notify: Arc::new(tokio::sync::Notify::new()),
            auto_wake_inbox: false,
            pending_first_ctx: None,
            first_ctx_consumed: resumed && (has_prior_transcript || !is_forked),
            user_name,
            resolved_model: None,
            attention_ack_handler: None,
            viewing_latest_handler: None,
            pre_turn_hook: None,
            title_gen_seq: 0,
            auto_title_tx: None,
            title_shutdown: CancellationToken::new(),
        };

        engine.init_harness_and_prompt(explicit_harness_override.as_deref(), &cfg_path)?;
        if !cfg_existed {
            engine.cfg.save_atomic(&cfg_path)?;
        }
        if engine.cfg.agent_depth == 0 {
            engine.ensure_session_started();
            if resumed {
                engine.repair_open_tool_calls(NO_RESULT)?;
            }
        }
        engine.save_meta()?;
        if let Some(ref name) = engine.meta.display_name {
            engine.sync_session_info_display_name(name);
        }

        Ok(engine)
    }

    /// Apply an explicit initial session display name (e.g. from TUI New Session modal or CLI
    /// flag), persisting it immediately and locking it against future auto-renaming.
    pub fn with_initial_display_name(mut self, name: Option<&str>) -> Self {
        if let Some(raw) = name
            && let Some(clean) = crate::title::sanitize_session_name(raw)
        {
            self.meta.display_name = Some(clean.clone());
            self.meta.display_name_explicit = true;
            let _ = self.save_meta();
            self.sync_session_info_display_name(&clean);
        }
        self
    }

    /// Attach a transport-agnostic handler invoked when `ClientCommand::AcknowledgeAttention`
    /// arrives from any frontend (TUI, CLI, headless stdio-protocol, or remote client).
    pub fn with_attention_ack_handler<F>(mut self, handler: F) -> Self
    where
        F: Fn(Option<u64>) + Send + Sync + 'static,
    {
        self.attention_ack_handler = Some(Arc::new(handler));
        self
    }

    /// Attach a transport-agnostic handler invoked when `ClientCommand::SetViewingLatest`
    /// arrives from any frontend.
    pub fn with_viewing_latest_handler<F>(mut self, handler: F) -> Self
    where
        F: Fn(bool) + Send + Sync + 'static,
    {
        self.viewing_latest_handler = Some(Arc::new(handler));
        self
    }

    /// Configure the optional environment/project context block prepended once to the first
    /// turn of a fresh session (kept out of auto-title seeds).
    pub fn with_first_context(mut self, ctx: Option<String>) -> Self {
        let clean = ctx.filter(|s| !s.trim().is_empty());
        if !self.resumed {
            self.pending_first_ctx = clean;
            self.first_ctx_consumed = false;
        }
        self
    }

    /// Enable automatic idle wakeup when queued notifications or messages arrive in
    /// `pending_inbox` between turns (used by interactive TUI/REPL and `--stdio-protocol`;
    /// kept `false` for single-shot headless `-p` and subagents).
    pub fn with_auto_wake_inbox(mut self, enabled: bool) -> Self {
        self.auto_wake_inbox = enabled;
        self
    }

    /// Attach a blocking hook invoked off the Tokio worker thread at the start of every
    /// human-authored turn (after `turn_active` is set and before the model call), e.g. to
    /// capture a per-turn `/undo` working-directory snapshot without blocking command ingestion.
    pub fn with_pre_turn_hook<F>(mut self, hook: F) -> Self
    where
        F: Fn(u64, CancellationToken) -> Option<(String, Option<String>)> + Send + Sync + 'static,
    {
        self.pre_turn_hook = Some(Arc::new(hook));
        self
    }

    /// Return the session's current display name (always populated with at least a placeholder).
    pub fn display_name(&self) -> String {
        self.meta
            .display_name
            .clone()
            .unwrap_or_else(|| crate::title::generate_placeholder_name(&self.meta.session_id))
    }

    /// Persist a new display name into `.state/meta.json` (and best-effort into `session.json`)
    /// and emit `AgentEvent::SessionRenamed` to all subscribed frontends.
    pub fn set_display_name(&mut self, raw: &str, explicit: bool) -> anyhow::Result<String> {
        let clean = crate::title::sanitize_session_name(raw)
            .ok_or_else(|| anyhow::anyhow!("session name must contain visible characters"))?;
        if explicit {
            self.meta.display_name_explicit = true;
        }
        let changed = self.meta.display_name.as_deref() != Some(clean.as_str()) || explicit;
        self.meta.display_name = Some(clean.clone());
        self.save_meta()?;
        self.sync_session_info_display_name(&clean);
        if changed {
            self.bus.emit(AgentEvent::SessionRenamed {
                name: clean.clone(),
                explicit,
            });
        }
        Ok(clean)
    }

    fn sync_session_info_display_name(&self, display_name: &str) {
        let info_path = self.session_dir.join("session.json");
        let Ok(meta) = fs::symlink_metadata(&info_path) else {
            return;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return;
        }
        // Coordinate read-modify-write on `session.json` with `SessionStore::touch_session`
        // via the same `.session.json.lock` advisory lockfile so auto-title updates cannot be
        // overwritten by a concurrent `updated_at` touch.
        let lock_path = self.session_dir.join(".session.json.lock");
        if let Ok(lm) = fs::symlink_metadata(&lock_path)
            && (lm.file_type().is_symlink() || !lm.is_file())
        {
            return;
        }
        let Ok(lock_file) = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
        else {
            return;
        };
        if lock_file.lock().is_err() {
            return;
        }
        if let Ok(txt) = fs::read_to_string(&info_path)
            && let Ok(mut val) = serde_json::from_str::<Value>(&txt)
            && let Some(obj) = val.as_object_mut()
        {
            obj.insert("display_name".into(), Value::String(display_name.to_string()));
            if let Ok(bytes) = serde_json::to_vec_pretty(&val) {
                let _ = crate::write_atomic_bytes(&info_path, &bytes);
            }
        }
    }

    fn cost_cap_reached(&self) -> bool {
        if let Some(max_cost) = self.cfg.max_cost_usd
            && self.meta.cost_known
            && self.meta.cost_usd >= max_cost
        {
            return true;
        }
        if let Some(ref budget) = self.shared_budget
            && budget.spent_usd() >= budget.cap_usd()
        {
            return true;
        }
        false
    }

    fn maybe_trigger_auto_title(&mut self, text: &str, is_system: bool) {
        if is_system
            || !self.cfg.interactive
            || self.cfg.agent_depth != 0
            || !crate::title::is_human_prompt_for_title(text)
        {
            return;
        }
        let clean = crate::title::strip_injected_context_prefix(text).trim();
        if clean.is_empty() {
            return;
        }
        self.meta.user_message_count = self.meta.user_message_count.saturating_add(1);
        let count = self.meta.user_message_count;
        if self.meta.title_seed_prompts.len() < 3 {
            self.meta
                .title_seed_prompts
                .push(clean.chars().take(400).collect());
        }
        if self.meta.display_name_explicit {
            return;
        }
        if count == 1 {
            if let Some(placeholder) = crate::title::derive_placeholder_title(clean) {
                let _ = self.set_display_name(&placeholder, false);
            }
            if self.cfg.auto_title
                && !self.cost_cap_reached()
                && let Some(ref tx) = self.auto_title_tx
            {
                self.title_gen_seq = self.title_gen_seq.saturating_add(1);
                let seq = self.title_gen_seq;
                let provider = Arc::clone(&self.provider);
                let model = self.cfg.model.clone();
                let api_base = self.cfg.api_base.clone();
                let api_key = self.api_key.clone();
                let request_extra = self.cfg.request_extra.clone();
                let input = clean.to_string();
                let tx = tx.clone();
                let c = self.title_shutdown.child_token();
                tokio::spawn(async move {
                    if let Some(gen_res) = crate::title::generate_session_title(
                        provider,
                        model,
                        api_base,
                        api_key,
                        request_extra,
                        input,
                        c,
                    )
                    .await
                    {
                        let _ = tx.send((seq, gen_res));
                    }
                });
            }
        } else if count == 3
            && self.cfg.auto_title
            && !self.cost_cap_reached()
            && let Some(ref tx) = self.auto_title_tx
        {
            let combined = self.meta.title_seed_prompts.join("\n");
            if !combined.trim().is_empty() {
                self.title_gen_seq = self.title_gen_seq.saturating_add(1);
                let seq = self.title_gen_seq;
                let provider = Arc::clone(&self.provider);
                let model = self.cfg.model.clone();
                let api_base = self.cfg.api_base.clone();
                let api_key = self.api_key.clone();
                let request_extra = self.cfg.request_extra.clone();
                let tx = tx.clone();
                let c = self.title_shutdown.child_token();
                tokio::spawn(async move {
                    if let Some(gen_res) = crate::title::generate_session_title(
                        provider,
                        model,
                        api_base,
                        api_key,
                        request_extra,
                        combined,
                        c,
                    )
                    .await
                    {
                        let _ = tx.send((seq, gen_res));
                    }
                });
            }
        }
    }

    pub fn with_credential_resolver(mut self, resolver: Arc<dyn CredentialResolver>) -> Self {
        self.credentials = resolver;
        self
    }

    pub fn credential_resolver(&self) -> Arc<dyn CredentialResolver> {
        Arc::clone(&self.credentials)
    }

    pub fn with_identity(mut self, identity: Arc<AgentIdentity>) -> Self {
        self.cfg.agent_depth = identity.depth;
        let traj_agent = if identity.depth == 0 {
            "lead".to_string()
        } else {
            identity.agent_id.clone()
        };
        self.trajectory.set_agent_id(traj_agent);
        self.identity = identity;
        self.ensure_session_started();
        if self.resumed && self.cfg.agent_depth > 0 {
            let _ = self.repair_open_tool_calls(NO_RESULT);
        }
        self
    }

    /// Register pluggable `AgentTool`s alongside built-in `bash` (ignoring attempts to shadow `bash`
    /// or duplicate tool names). Re-renders the system prompt if `spawn_agent` availability changed.
    pub fn with_tools(mut self, tools: Vec<Arc<dyn AgentTool>>) -> Self {
        let had_spawn = self.extra_tools.iter().any(|t| t.name() == "spawn_agent");
        for tool in tools {
            let name = tool.name();
            if name == "bash" || self.extra_tools.iter().any(|t| t.name() == name) {
                continue;
            }
            self.extra_tools.push(tool);
        }
        let has_spawn = self.extra_tools.iter().any(|t| t.name() == "spawn_agent");
        if had_spawn != has_spawn {
            let _ = self.load_or_init_prompt();
        }
        self
    }

    pub fn with_shared_budget(mut self, budget: Arc<CostBudget>) -> Self {
        self.shared_budget = Some(budget);
        self
    }

    pub fn with_system_prompt_append(mut self, suffix: &str) -> Self {
        let trimmed = suffix.trim();
        if !trimmed.is_empty() {
            match self.system_prompt_append {
                Some(ref mut existing) => {
                    existing.push_str("\n\n");
                    existing.push_str(trimmed);
                }
                None => {
                    self.system_prompt_append = Some(trimmed.to_string());
                }
            }
            if !self.prompt.ends_with('\n') {
                self.prompt.push('\n');
            }
            self.prompt.push('\n');
            self.prompt.push_str(trimmed);
            self.prompt.push('\n');
        }
        self
    }

    pub fn with_disable_post_turn_hooks(mut self, disable: bool) -> Self {
        self.disable_post_turn_hooks = disable;
        self
    }

    pub fn with_disable_bash(mut self, disable: bool) -> Self {
        if self.disable_bash != disable {
            self.disable_bash = disable;
            let _ = self.load_or_init_prompt();
        }
        self
    }

    pub fn session_ready_event(&self) -> AgentEvent {
        AgentEvent::SessionReady {
            session_id: self.meta.session_id.clone(),
            session_dir: self.session_dir.display().to_string(),
            workdir: self.cfg.workdir.display().to_string(),
            model: self.cfg.model.clone(),
            provider: self.cfg.provider.as_str().to_string(),
            resumed: self.resumed,
            transcript_path: self.transcript.path.display().to_string(),
        }
    }

    /// Resolve, validate, and freeze the Harness tree once on engine open, then render `prompt`.
    /// Preserves legacy `prompt.md`-only sessions when resuming without a frozen `harness/` snapshot.
    /// Staging and validation happen strictly before replacing any snapshot or mutating `config.json`.
    fn init_harness_and_prompt(
        &mut self,
        explicit_override: Option<&std::path::Path>,
        cfg_path: &std::path::Path,
    ) -> anyhow::Result<()> {
        let prompt_path = self.session_dir.join("prompt.md");
        let snapshot_dir = self.session_dir.join("harness");
        let force_override = explicit_override.is_some();
        let snapshot_exists = fs::symlink_metadata(&snapshot_dir).is_ok();

        if self.resumed
            && !force_override
            && !snapshot_exists
            && prompt_path.is_file()
            && self.cfg.harness_dir.is_none()
        {
            self.harness_tree = None;
            self.file_hooks = None;
            return self.load_or_init_prompt();
        }

        let spec = SurfaceSpec::default();
        let opts = ValidationOptions::default();

        let (resolved, preserved_source) = if self.resumed && !force_override && snapshot_exists {
            let resolved = load_session_snapshot(&snapshot_dir, &spec, opts)?;
            if let Some(ref recorded) = self.meta.harness_digest
                && recorded != &resolved.digest
            {
                anyhow::bail!(
                    "frozen session harness snapshot at {} drifted from recorded digest (expected {}, found {})",
                    snapshot_dir.display(),
                    &recorded[..12.min(recorded.len())],
                    &resolved.digest[..12.min(resolved.digest.len())]
                );
            }
            let source_label = self
                .meta
                .harness_source
                .clone()
                .unwrap_or_else(|| resolved.source.label());
            (resolved, source_label)
        } else {
            let better_home = self
                .cfg
                .better_home_override
                .clone()
                .unwrap_or_else(default_better_home);
            let target_override = explicit_override.or(self.cfg.harness_dir.as_deref());
            let resolved = resolve_harness(
                target_override,
                &self.cfg.workdir,
                &better_home,
                &spec,
                opts,
            )?;

            // Stage into a sibling directory before touching any existing snapshot or config.json.
            let nonce = Uuid::new_v4();
            let staging_dir = self.session_dir.join(format!(".harness.staging.{nonce}"));
            let backup_dir = self.session_dir.join(format!(".harness.backup.{nonce}"));
            if let Err(err) = resolved.tree.write_to_dir(&staging_dir, &spec) {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err.into());
            }

            let had_old = fs::symlink_metadata(&snapshot_dir).is_ok();
            if had_old
                && let Err(err) = fs::rename(&snapshot_dir, &backup_dir)
            {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err.into());
            }
            if let Err(err) = fs::rename(&staging_dir, &snapshot_dir) {
                if had_old {
                    let _ = fs::rename(&backup_dir, &snapshot_dir);
                }
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err.into());
            }
            if had_old {
                let _ = fs::remove_dir_all(&backup_dir);
            }

            if let Some(ov) = explicit_override {
                self.cfg.harness_dir = Some(ov.to_path_buf());
                self.cfg.save_atomic(cfg_path)?;
            }

            let source_label = resolved.source.label();
            (resolved, source_label)
        };

        let file_hooks = match resolved.tree.get(&spec.hooks_file) {
            Some(raw_hooks) => {
                let parsed = HooksConfig::parse_toml(raw_hooks)?;
                Some(FileHookEngine::from_config(
                    &parsed,
                    snapshot_dir.clone(),
                    self.cfg.workdir.clone(),
                    &spec,
                )?)
            }
            None => None,
        };

        self.meta.harness_digest = Some(resolved.digest.clone());
        self.meta.harness_source = Some(preserved_source.clone());
        self.harness_tree = Some(resolved.tree);
        self.file_hooks = file_hooks;
        self.load_or_init_prompt()
    }

    /// Re-render the active system prompt from the frozen Harness tree (or legacy `prompt.md`).
    /// Safe to call mid-session (e.g. after `/model` switches provider image hints).
    pub fn load_or_init_prompt(&mut self) -> anyhow::Result<()> {
        let prompt_path = self.session_dir.join("prompt.md");
        let snapshot_dir = self.session_dir.join("harness");

        let can_spawn_subagents = self.extra_tools.iter().any(|t| t.name() == "spawn_agent");
        let has_bash = !self.disable_bash;
        if let Some(ref tree) = self.harness_tree {
            let spec = SurfaceSpec::default();
            let mut rendered = render_system_prompt(
                tree,
                &spec,
                &RenderContext {
                    harness_dir: &snapshot_dir.display().to_string(),
                    transcript_path: &self.transcript.path.display().to_string(),
                    image_part_hint: self.provider.image_part_hint(),
                    interactive_note: self.cfg.interactive.then_some(INTERACTIVE_NOTE),
                    has_bash,
                    can_spawn_subagents,
                },
            );
            if let Some(ref append) = self.system_prompt_append {
                if !rendered.ends_with('\n') {
                    rendered.push('\n');
                }
                rendered.push('\n');
                rendered.push_str(append);
                rendered.push('\n');
            }
            crate::write_atomic_bytes(&prompt_path, rendered.as_bytes())?;
            self.prompt = rendered;
            return Ok(());
        }

        let raw = if prompt_path.is_file() {
            fs::read_to_string(&prompt_path)?
        } else {
            crate::write_atomic_bytes(&prompt_path, better_harness::DEFAULT_AGENTS_MD.as_bytes())?;
            better_harness::DEFAULT_AGENTS_MD.to_string()
        };
        let mut rendered = raw
            .replace("{transcript_path}", &self.transcript.path.display().to_string())
            .replace("{image_part}", self.provider.image_part_hint());
        if self.cfg.interactive && !rendered.ends_with(INTERACTIVE_NOTE) {
            rendered.push_str(INTERACTIVE_NOTE);
        }
        if let Some(ref append) = self.system_prompt_append {
            if !rendered.ends_with('\n') {
                rendered.push('\n');
            }
            rendered.push('\n');
            rendered.push_str(append);
            rendered.push('\n');
        }
        self.prompt = rendered;
        Ok(())
    }

    /// Active model identifier: prefers the actual backend model ID reported by the API
    /// (e.g., `deepseek-flash` when an alias like `deepseek-chat` was requested).
    pub fn effective_model(&self) -> &str {
        self.resolved_model
            .as_deref()
            .filter(|m| !m.is_empty())
            .unwrap_or(&self.cfg.model)
    }

    pub fn effective_context_window(&self) -> Option<u64> {
        self.cfg
            .context_window
            .or_else(|| PricingTable::context_window(self.effective_model()))
            .or_else(|| PricingTable::context_window(&self.cfg.model))
    }

    fn has_effective_price(&self) -> bool {
        self.cfg.pricing_per_token.is_some()
            || PricingTable::lookup(self.effective_model()).is_some()
            || PricingTable::lookup(&self.cfg.model).is_some()
    }

    fn next_span_id(&mut self, prefix: &str) -> String {
        self.span_seq = self.span_seq.saturating_add(1);
        format!("{prefix}-t{}-s{}", self.meta.turn, self.span_seq)
    }

    fn ensure_session_started(&mut self) {
        if self.trajectory.has_records() {
            return;
        }
        let event = TrajectoryEvent::SessionStarted {
            session_id: self.meta.session_id.clone(),
            workdir: self.cfg.workdir.display().to_string(),
            model: self.cfg.model.clone(),
            provider: self.cfg.provider.as_str().to_string(),
            api_base: Some(self.cfg.api_base.clone()),
            api_key_env: Some(self.cfg.api_key_env.clone()),
            harness_digest: self.meta.harness_digest.clone(),
            forked_from: self.meta.forked_from.clone(),
        };
        self.trajectory.append(0, None, None, event);
        // When resuming a legacy session that already has `transcript.json` items but no
        // prior `log/journal.jsonl`, seed a baseline Replace delta so future forks retain history.
        if self.resumed && !self.transcript.items.is_empty() {
            let baseline = self.trajectory.make_replace(self.transcript.items.clone());
            self.trajectory.append(
                self.meta.turn,
                None,
                None,
                TrajectoryEvent::ContextMutated {
                    reason: ContextMutationReason::TranscriptEdit,
                    detail: Some("legacy_resume_baseline".into()),
                    delta: baseline,
                },
            );
        }
    }

    pub fn record_trajectory(
        &mut self,
        span_id: Option<String>,
        parent_span_id: Option<String>,
        event: TrajectoryEvent,
    ) {
        self.ensure_session_started();
        self.trajectory
            .append(self.meta.turn, span_id, parent_span_id, event);
    }

    pub fn record_snapshot_captured(&mut self, snapshot_id: String, label: Option<String>) {
        self.record_trajectory(
            None,
            None,
            TrajectoryEvent::SnapshotCaptured { snapshot_id, label },
        );
    }

    pub fn save_meta(&mut self) -> anyhow::Result<()> {
        self.meta.transcript_sha = self.transcript.saved_sha.clone();
        self.meta.transcript_edit_pending = self.transcript.edit_pending;
        let path = self.state_dir.join("meta.json");
        let raw = serde_json::to_vec_pretty(&self.meta)?;
        crate::write_atomic_bytes(&path, &raw)?;
        self.publish_metrics();
        Ok(())
    }

    fn publish_metrics(&self) {
        let total = self
            .meta
            .input_tokens
            .saturating_add(self.meta.output_tokens);
        self.total_tokens.store(total, Ordering::Release);
        let cost_usd = sanitize_cost_usd(self.meta.cost_usd);
        let next = SessionMetrics {
            turn: self.meta.turn,
            cost_usd,
            cost_known: self.meta.cost_known,
            total_tokens: total,
            last_context_tokens: self.meta.last_context_tokens,
            context_window: self.effective_context_window(),
            model: self.effective_model().to_string(),
            configured_model: self.cfg.model.clone(),
            provider: self.cfg.provider.as_str().to_string(),
            api_base: self.cfg.api_base.clone(),
            api_key_env: self.cfg.api_key_env.clone(),
            display_name: self.display_name(),
        };
        self.metrics_tx.send_if_modified(|cur| {
            if *cur == next {
                false
            } else {
                *cur = next;
                true
            }
        });
    }

    fn flush_notes(&mut self) {
        if !self.notes.is_empty() {
            let joined = self.notes.join("\n");
            self.notes.clear();
            let note_item = self.provider.make_note_message(&joined);
            self.transcript.items.push(note_item.clone());
            let delta = self.trajectory.make_append(vec![note_item]);
            self.record_trajectory(
                None,
                None,
                TrajectoryEvent::ContextMutated {
                    reason: ContextMutationReason::HarnessNote,
                    detail: Some(joined.chars().take(240).collect()),
                    delta,
                },
            );
        }
    }

    fn repair_open_tool_calls(&mut self, error_text: &str) -> anyhow::Result<usize> {
        let added = self
            .provider
            .pair_missing_tool_calls(&mut self.transcript.items, error_text);
        if added > 0 {
            // `pair_missing_tool_calls` may insert results mid-vector (OpenAI Chat / Anthropic),
            // so emit a Replace delta to guarantee exact trajectory-to-transcript parity.
            let delta = self.trajectory.make_replace(self.transcript.items.clone());
            self.notes.push(format!(
                "[harness] {added} tool call(s) had no result because the previous turn stopped before they returned; each received an error result. Re-run them if still needed."
            ));
            self.record_trajectory(
                None,
                None,
                TrajectoryEvent::ContextMutated {
                    reason: ContextMutationReason::ToolResultRepair,
                    detail: Some(format!("added {added} missing tool result(s)")),
                    delta,
                },
            );
            self.transcript.save(true)?;
            self.save_meta()?;
        }
        Ok(added)
    }

    fn poll_transcript_edits(&mut self, when: &str) {
        match self
            .transcript
            .poll_edits(when, self.meta.last_context_tokens)
        {
            EditDetection::Unchanged => {}
            EditDetection::InvalidJson(err) => {
                let msg = format!(
                    "[harness] transcript.json was edited but could not be loaded ({err}); the previous transcript is used."
                );
                self.notes.push(msg.clone());
                self.bus.emit(AgentEvent::Notice {
                    level: "warn".into(),
                    message: msg,
                });
            }
            EditDetection::Adopted {
                before_items,
                after_items,
                tail_kept,
                summary,
            } => {
                self.meta.transcript_edits += 1;
                self.trace
                    .record_edit(self.meta.turn, when, &before_items, &after_items);
                let tail_note = if tail_kept > 0 {
                    format!("; the {tail_kept} item(s) of the current turn were appended after them")
                } else {
                    String::new()
                };
                self.notes.push(format!(
                    "[harness] loaded your edited transcript.json ({} -> {} items{tail_note}).",
                    summary.items_before, summary.items_after
                ));
                let delta = self.trajectory.make_replace(self.transcript.items.clone());
                self.record_trajectory(
                    None,
                    None,
                    TrajectoryEvent::ContextMutated {
                        reason: ContextMutationReason::TranscriptEdit,
                        detail: Some(format!(
                            "{when}: {} -> {} items",
                            summary.items_before, summary.items_after
                        )),
                        delta,
                    },
                );
                self.bus.emit(AgentEvent::TranscriptEdited {
                    turn: self.meta.turn,
                    summary,
                });
            }
        }
    }

    /// Switch model/provider between turns, converting `transcript.json` format automatically.
    pub fn switch_model(
        &mut self,
        model: String,
        provider_override: Option<ProviderKind>,
        api_base: Option<String>,
        api_key_env: Option<String>,
        api_key: Option<SecretString>,
        reasoning_effort: Option<String>,
    ) -> anyhow::Result<()> {
        self.poll_transcript_edits("between turns");
        let old_model = self.cfg.model.clone();
        let old_provider = self.cfg.provider;
        let new_provider = provider_override.unwrap_or(old_provider);

        if old_provider != new_provider {
            let converted = convert_transcript(&self.transcript.items, old_provider, new_provider);
            self.transcript.items = converted.clone();
            let delta = self.trajectory.make_replace(converted);
            self.record_trajectory(
                None,
                None,
                TrajectoryEvent::ContextMutated {
                    reason: ContextMutationReason::ProviderConvert,
                    detail: Some(format!(
                        "{} -> {}",
                        old_provider.as_str(),
                        new_provider.as_str()
                    )),
                    delta,
                },
            );
            self.provider = Arc::from(create_provider(new_provider));
            self.request_ends.clear();
            self.transcript.edit_pending = false;
        }

        let old_api_key_env = self.cfg.api_key_env.clone();
        self.cfg.model = model.clone();
        self.resolved_model = None;
        self.cfg.provider = new_provider;
        if let Some(base) = api_base {
            self.cfg.api_base = base;
        } else if old_provider != new_provider {
            self.cfg.api_base = new_provider.default_api_base().to_string();
        }
        if let Some(env_name) = api_key_env {
            self.cfg.api_key_env = env_name;
        } else if old_provider != new_provider {
            self.cfg.api_key_env = new_provider.default_api_key_env().to_string();
        }

        // Never carry an old provider's API key across a provider or credential-env boundary.
        let cred_changed = old_provider != new_provider || self.cfg.api_key_env != old_api_key_env;
        if api_key.is_some() {
            self.api_key = api_key;
        } else if cred_changed {
            self.api_key = self.credentials.resolve(&self.cfg.api_key_env);
        }
        if let Some(eff) = reasoning_effort {
            self.cfg.reasoning_effort = if eff.is_empty() || eff == "none" {
                None
            } else {
                Some(eff)
            };
        }

        self.load_or_init_prompt()?;
        self.cfg.save_atomic(&self.session_dir.join("config.json"))?;

        if !self.transcript.items.is_empty() && old_provider != new_provider {
            self.notes.push(format!(
                "[harness] switched model from {old_model} to {model} ({} -> {}); transcript.json was converted to the new API format and earlier reasoning was omitted.",
                old_provider.as_str(),
                new_provider.as_str()
            ));
        }
        self.transcript.save(true)?;
        self.save_meta()?;
        self.publish_metrics();
        self.record_trajectory(
            None,
            None,
            TrajectoryEvent::ModelSwitched {
                from_model: old_model.clone(),
                from_provider: old_provider.as_str().to_string(),
                to_model: model.clone(),
                to_provider: new_provider.as_str().to_string(),
                to_api_base: Some(self.cfg.api_base.clone()),
                to_api_key_env: Some(self.cfg.api_key_env.clone()),
            },
        );
        self.bus.emit(AgentEvent::ModelSwitched {
            from_model: old_model,
            to_model: model,
            from_provider: old_provider.as_str().to_string(),
            to_provider: new_provider.as_str().to_string(),
            api_base: Some(self.cfg.api_base.clone()),
            api_key_env: Some(self.cfg.api_key_env.clone()),
        });
        Ok(())
    }

    pub fn add_user_context(&mut self, text: &str) -> anyhow::Result<()> {
        self.poll_transcript_edits("between turns");
        let msg = self.provider.make_user_message(text, &[]);
        self.transcript.items.push(msg.clone());
        let delta = self.trajectory.make_append(vec![msg]);
        self.record_trajectory(
            None,
            None,
            TrajectoryEvent::UserContextInjected {
                text: text.to_string(),
                delta,
            },
        );
        self.transcript.save(true)?;
        self.save_meta()?;
        Ok(())
    }

    /// Optional context compaction pass (default OFF).
    pub async fn compact_context(
        &mut self,
        reason: CompactionReason,
        force: bool,
        cancel: CancellationToken,
    ) -> bool {
        let current = self
            .transcript
            .context_est
            .or((self.meta.last_context_tokens > 0).then_some(self.meta.last_context_tokens))
            .unwrap_or_else(|| estimate_items_tokens(&self.transcript.items));

        if !force
            && !should_compact(&self.cfg.compaction, self.effective_context_window(), current)
        {
            return false;
        }
        let Some((to_summarize, kept)) =
            split_for_compaction(&self.transcript.items, self.cfg.compaction.keep_recent_tokens)
        else {
            if force {
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: "not enough conversation history to compact".into(),
                });
            }
            return false;
        };

        // Enforce per-session max_cost_usd and shared CostBudget before paying for compaction.
        if let Some(max_cost) = self.cfg.max_cost_usd {
            if !max_cost.is_finite() || max_cost <= 0.0 {
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: format!("invalid max_cost_usd={max_cost}"),
                });
                return false;
            }
            if !self.has_effective_price() {
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: format!(
                        "cannot enforce max_cost_usd={max_cost} for unpriced model `{}`",
                        self.effective_model()
                    ),
                });
                return false;
            }
            if self.meta.cost_known && self.meta.cost_usd >= max_cost {
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: format!("max_cost_usd={max_cost} reached"),
                });
                return false;
            }
        }
        let compact_reservation = if let Some(ref budget) = self.shared_budget {
            if !self.has_effective_price() {
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: format!(
                        "cannot enforce shared cost budget for unpriced model `{}`",
                        self.effective_model()
                    ),
                });
                return false;
            }
            match budget.try_reserve(1) {
                Ok(res) => Some(res),
                Err(spent) => {
                    self.bus.emit(AgentEvent::CompactionFailed {
                        turn: self.meta.turn,
                        error: format!(
                            "shared cost budget exceeded (${spent:.4} / ${:.4})",
                            budget.cap_usd()
                        ),
                    });
                    return false;
                }
            }
        } else {
            None
        };

        let original = self.transcript.items.clone();
        let original_sha = self.transcript.saved_sha.clone();
        self.bus.emit(AgentEvent::CompactionStarted {
            turn: self.meta.turn,
            tokens_before: current,
            reason,
        });

        let summary_char_budget = self
            .effective_context_window()
            .map(|w| (w as usize).saturating_mul(2).clamp(32_000, 320_000))
            .unwrap_or(240_000);
        let summary_input = render_for_summary_bounded(&to_summarize, summary_char_budget);
        let summary_items = vec![self.provider.make_user_message(&summary_input, &[])];

        let compact_cancel = cancel.child_token();
        let _compact_budget_watcher = self.shared_budget.as_ref().map(|b| {
            let tok = b.exceeded_token();
            let child = compact_cancel.clone();
            AbortOnDrop(tokio::spawn(async move {
                tok.cancelled().await;
                child.cancel();
            }))
        });

        let compact_retry = RetryPolicy {
            max_retries: self.cfg.request_max_retries.min(2),
            ..RetryPolicy::default()
        };
        let resp = match execute_with_retry(
            &compact_retry,
            &compact_cancel,
            |_attempt, _max_retries, _wait_s, _err| {},
            || {
                let req = ProviderRequest {
                    model: &self.cfg.model,
                    api_base: &self.cfg.api_base,
                    api_key: self.api_key.as_ref(),
                    system_prompt: COMPACTION_SYSTEM_PROMPT,
                    items: &summary_items,
                    tools: &[],
                    stream: false,
                    session_id: &self.meta.session_id,
                    prompt_cache_key: false,
                    reasoning_effort: None,
                    max_output_tokens: Some(4_096),
                    parallel_tool_calls: false,
                    keep_reasoning_items: false,
                    request_ends: &[],
                    request_extra: None,
                    workdir: &self.cfg.workdir,
                };
                self.provider.send(req, &NullStreamSink, compact_cancel.clone())
            },
        )
        .await
        {
            Ok(r) => {
                let billing_model = if !r.model.is_empty() {
                    r.model.clone()
                } else {
                    self.effective_model().to_string()
                };
                let compact_cost = self.meta.record_usage_opts(
                    &billing_model,
                    Some(&self.cfg.model),
                    &r.usage,
                    self.cfg.pricing_per_token.as_ref(),
                    false,
                );
                self.total_tokens.store(
                    self.meta
                        .input_tokens
                        .saturating_add(self.meta.output_tokens),
                    Ordering::Release,
                );
                if let Some(res) = compact_reservation {
                    res.commit(usd_to_micro(compact_cost.unwrap_or(0.0)));
                }
                self.publish_metrics();
                let meter = self.meta.snapshot(
                    self.effective_model(),
                    self.cfg.provider.as_str(),
                    self.effective_context_window(),
                    self.transcript.items.len(),
                );
                self.bus.emit(AgentEvent::MeterUpdated { meter });
                r
            }
            Err(e) => {
                drop(compact_reservation);
                self.bus.emit(AgentEvent::CompactionFailed {
                    turn: self.meta.turn,
                    error: e.to_string(),
                });
                return false;
            }
        };

        let summary = resp.reply_text.trim();
        if summary.is_empty() || !resp.tool_calls.is_empty() {
            self.bus.emit(AgentEvent::CompactionFailed {
                turn: self.meta.turn,
                error: "summary was empty or attempted tool calls".into(),
            });
            return false;
        }

        // Do not overwrite if a concurrent edit changed transcript.json while summarizing.
        self.poll_transcript_edits("compaction");
        if self.transcript.saved_sha != original_sha {
            self.bus.emit(AgentEvent::CompactionFailed {
                turn: self.meta.turn,
                error: "transcript.json changed while summarizing; kept the edit".into(),
            });
            return false;
        }

        let mut replacement = Vec::with_capacity(kept.len() + 1);
        replacement.push(self.provider.make_user_message(
            &format!("{COMPACTION_PREFIX}{summary}{COMPACTION_SUFFIX}"),
            &[],
        ));
        replacement.extend(kept);

        let est_after = estimate_items_tokens(&replacement);
        if est_after >= estimate_items_tokens(&original) {
            self.bus.emit(AgentEvent::CompactionFailed {
                turn: self.meta.turn,
                error: "compaction summary would not reduce context".into(),
            });
            return false;
        }

        let archive = self.out_dir.join(format!(
            "compaction-{:04}-{}.json",
            self.meta.turn,
            &Uuid::new_v4().to_string()[..8]
        ));
        let _ = fs::write(
            &archive,
            serde_json::to_vec_pretty(&json!({ "items": original })).unwrap_or_default(),
        );
        self.trace
            .record_edit(self.meta.turn, "compaction", &original, &replacement);

        let old_len = original.len();
        let new_len = replacement.len();
        let delta = self.trajectory.make_replace(replacement.clone());
        self.transcript.items = replacement;
        self.transcript.edit_pending = true;
        self.transcript.context_est = Some(est_after);
        self.meta.last_context_tokens = est_after;
        self.request_ends.clear();
        self.record_trajectory(
            None,
            None,
            TrajectoryEvent::ContextMutated {
                reason: ContextMutationReason::Compaction,
                detail: Some(format!("{old_len} -> {new_len} items (~{est_after} tokens)")),
                delta,
            },
        );
        let _ = self.transcript.save(true);
        let _ = self.save_meta();

        self.bus.emit(AgentEvent::CompactionCompleted {
            turn: self.meta.turn,
            tokens_before: current,
            estimated_tokens_after: est_after,
            old_items: old_len,
            new_items: new_len,
        });
        true
    }

    /// Submit one user message and drive the ReAct loop until completion, cancellation, or limit.
    pub async fn submit(
        &mut self,
        text: String,
        images: Vec<ImageAttachment>,
        cancel: CancellationToken,
    ) -> anyhow::Result<(RunStatus, String)> {
        self.poll_transcript_edits("between turns");
        self.flush_notes();
        let turn_start_ms = now_ms();
        let turn_span_id = self.next_span_id("turn");
        self.record_trajectory(
            Some(turn_span_id.clone()),
            None,
            TrajectoryEvent::TurnStarted {
                turn_id: turn_span_id.clone(),
            },
        );
        let user_msg = self.provider.make_user_message(&text, &images);
        self.transcript.items.push(user_msg.clone());
        let user_delta = self.trajectory.make_append(vec![user_msg]);
        self.record_trajectory(
            None,
            Some(turn_span_id.clone()),
            TrajectoryEvent::UserInput {
                text,
                images: images.len(),
                delta: user_delta,
            },
        );
        self.meta.status = "running".to_string();
        self.transcript.save(true)?;
        self.save_meta()?;

        let (status, summary) = self.run_loop(&turn_span_id, cancel).await?;

        self.meta.status = match status {
            RunStatus::Done => "done".into(),
            RunStatus::Replied => "idle".into(),
            RunStatus::Cancelled => "idle".into(),
            RunStatus::ContextFull => "context_full".into(),
            RunStatus::StoppedMaxTurns => "stopped_max_turns".into(),
            RunStatus::StoppedMaxCost => "stopped_max_cost".into(),
            RunStatus::StoppedRefusal => "stopped_refusal".into(),
            RunStatus::Error => "error".into(),
        };
        self.meta.finish_summary = Some(summary.clone());
        let result_md = format!("# {}\n\n{}\n", self.meta.status, summary);
        let _ = crate::write_atomic_bytes(&self.log_dir.join("result.md"), result_md.as_bytes());
        let turn_end_ms = now_ms();
        let turn_duration_ms = turn_end_ms.saturating_sub(turn_start_ms).max(0) as u64;
        self.record_trajectory(
            Some(turn_span_id),
            None,
            TrajectoryEvent::TurnEnded {
                status: run_status_snake(status).to_string(),
                summary: Some(summary.chars().take(2000).collect()),
                start_ts_ms: turn_start_ms,
                end_ts_ms: turn_end_ms,
                duration_ms: turn_duration_ms,
            },
        );
        self.transcript.save(true)?;
        self.save_meta()?;

        self.bus.emit(AgentEvent::TurnFinished {
            turn: self.meta.turn,
            status,
            summary: summary.clone(),
        });
        Ok((status, summary))
    }

    fn record_hook_events(
        &mut self,
        turn: u64,
        parent_span_id: Option<&str>,
        records: &[HookRecord],
    ) {
        for rec in records {
            let key = format!("{}:{}:{}", rec.phase, rec.hook_name, rec.decision);
            *self.meta.hook_hits.entry(key).or_insert(0) += 1;
            self.record_trajectory(
                None,
                parent_span_id.map(str::to_string),
                TrajectoryEvent::HookTriggered {
                    phase: rec.phase.clone(),
                    hook_name: rec.hook_name.clone(),
                    decision: rec.decision.clone(),
                    reason: rec.detail.clone(),
                },
            );
            self.bus.emit(AgentEvent::HookTriggered {
                turn,
                phase: rec.phase.clone(),
                hook_name: rec.hook_name.clone(),
                decision: rec.decision.clone(),
                detail: rec.detail.clone(),
                duration_ms: rec.duration_ms,
            });
        }
    }

    fn record_component_hits(&mut self, turn: u64, parent_span_id: Option<&str>, command: &str) {
        let Some(ref tree) = self.harness_tree else {
            return;
        };
        let snapshot_dir = self.session_dir.join("harness");
        let hits = detect_harness_components(command, tree, &snapshot_dir, &SurfaceSpec::default());
        for (kind, path) in hits {
            let key = format!("{kind}:{path}");
            *self.meta.component_hits.entry(key.clone()).or_insert(0) += 1;
            self.record_trajectory(
                None,
                parent_span_id.map(str::to_string),
                TrajectoryEvent::HarnessComponentUsed {
                    component: key,
                    detail: Some(path.clone()),
                },
            );
            self.bus.emit(AgentEvent::HarnessComponentUsed { turn, kind, path });
        }
    }

    async fn run_loop(
        &mut self,
        turn_span_id: &str,
        cancel: CancellationToken,
    ) -> anyhow::Result<(RunStatus, String)> {
        let start_turn = self.meta.turn;
        let mut empty_replies: u32 = 0;
        let mut post_turn_retries: u32 = 0;
        let mut overflow_compacted = false;

        loop {
            if cancel.is_cancelled() {
                self.handle_cancelled()?;
                return Ok((RunStatus::Cancelled, "turn interrupted by user".into()));
            }
            if let Some(max_turns) = self.cfg.max_turns
                && self.meta.turn - start_turn >= max_turns {
                    return Ok((
                        RunStatus::StoppedMaxTurns,
                        format!("max_turns={max_turns} reached"),
                    ));
                }
            if let Some(max_cost) = self.cfg.max_cost_usd {
                if !max_cost.is_finite() || max_cost <= 0.0 {
                    return Ok((
                        RunStatus::StoppedMaxCost,
                        format!("invalid max_cost_usd={max_cost}"),
                    ));
                }
                if !self.has_effective_price() {
                    return Ok((
                        RunStatus::StoppedMaxCost,
                        format!(
                            "cannot enforce max_cost_usd={max_cost} for unpriced model `{}`",
                            self.effective_model()
                        ),
                    ));
                }
                if self.meta.cost_known && self.meta.cost_usd >= max_cost {
                    return Ok((
                        RunStatus::StoppedMaxCost,
                        format!("max_cost_usd={max_cost} reached"),
                    ));
                }
            }
            let budget_reservation = if let Some(ref budget) = self.shared_budget {
                if !self.has_effective_price() {
                    return Ok((
                        RunStatus::StoppedMaxCost,
                        format!(
                            "cannot enforce shared cost budget (${:.4}) for unpriced model `{}`",
                            budget.cap_usd(),
                            self.effective_model()
                        ),
                    ));
                }
                match budget.try_reserve(1) {
                    Ok(res) => Some(res),
                    Err(spent) => {
                        return Ok((
                            RunStatus::StoppedMaxCost,
                            format!(
                                "shared cost budget exceeded (${spent:.4} / ${:.4})",
                                budget.cap_usd()
                            ),
                        ));
                    }
                }
            } else {
                None
            };

            self.poll_transcript_edits("before the call");
            self.flush_notes();
            let queued: Vec<_> = self
                .pending_inbox
                .lock()
                .map(|mut g| std::mem::take(&mut *g))
                .unwrap_or_default();
            for (q_text, q_imgs, q_is_system) in queued {
                self.maybe_trigger_auto_title(&q_text, q_is_system);
                let msg = self.provider.make_user_message(&q_text, &q_imgs);
                self.transcript.items.push(msg.clone());
                let delta = self.trajectory.make_append(vec![msg]);
                self.record_trajectory(
                    None,
                    Some(turn_span_id.to_string()),
                    TrajectoryEvent::UserQueued {
                        text: q_text,
                        delta,
                    },
                );
            }

            self.meta.turn += 1;
            let turn = self.meta.turn;
            self.publish_metrics();
            self.bus.emit(AgentEvent::TurnStarted { turn });

            if !overflow_compacted {
                let _ = self
                    .compact_context(CompactionReason::Threshold, false, cancel.clone())
                    .await;
            }

            let mc_start_ms = now_ms();
            let mc_span_id = self.next_span_id("mc");
            self.record_trajectory(
                Some(mc_span_id.clone()),
                Some(turn_span_id.to_string()),
                TrajectoryEvent::ModelCallStarted {
                    model: self.cfg.model.clone(),
                    provider: self.cfg.provider.as_str().to_string(),
                    context_items: self.transcript.items.len(),
                },
            );
            self.bus.emit(AgentEvent::ModelCallStarted {
                turn,
                model: self.cfg.model.clone(),
                provider: self.cfg.provider.as_str().to_string(),
            });

            let mut tools = if self.disable_bash {
                Vec::new()
            } else {
                bash_tool_specs(&self.user_name, self.cfg.bash_timeout_s)
            };
            for extra in &self.extra_tools {
                tools.push(extra.spec());
            }
            let sink = BusStreamSink {
                turn,
                bus: self.bus.clone(),
            };
            let retry_policy = RetryPolicy {
                max_retries: self.cfg.request_max_retries,
                ..RetryPolicy::default()
            };

            let call_started = Instant::now();
            let call_cancel = cancel.child_token();
            let _budget_watcher = self.shared_budget.as_ref().map(|b| {
                let tok = b.exceeded_token();
                let child = call_cancel.clone();
                AbortOnDrop(tokio::spawn(async move {
                    tok.cancelled().await;
                    child.cancel();
                }))
            });
            let send_result = execute_with_retry(
                &retry_policy,
                &call_cancel,
                |attempt, max_retries, wait_s, err| {
                    self.bus.emit(AgentEvent::RetryScheduled {
                        turn,
                        layer: "request".into(),
                        reason: err.raw_detail(),
                        attempt,
                        max_retries: Some(max_retries),
                        wait_s,
                    });
                },
                || {
                    let req = ProviderRequest {
                        model: &self.cfg.model,
                        api_base: &self.cfg.api_base,
                        api_key: self.api_key.as_ref(),
                        system_prompt: &self.prompt,
                        items: &self.transcript.items,
                        tools: &tools,
                        stream: self.cfg.stream,
                        session_id: &self.meta.session_id,
                        prompt_cache_key: self.cfg.prompt_cache_key,
                        reasoning_effort: self.cfg.reasoning_effort.as_deref(),
                        max_output_tokens: self.cfg.max_output_tokens,
                        parallel_tool_calls: self.cfg.parallel_tool_calls,
                        keep_reasoning_items: self.cfg.keep_reasoning_items,
                        request_ends: &self.request_ends,
                        request_extra: self.cfg.request_extra.as_ref(),
                        workdir: &self.cfg.workdir,
                    };
                    self.provider.send(req, &sink, call_cancel.clone())
                },
            )
            .await;
            drop(_budget_watcher);

            let latency_s = call_started.elapsed().as_secs_f64();

            let resp = match send_result {
                Ok(r) => {
                    let req_id = self.trace.record_request(
                        turn,
                        r.raw_request_key,
                        &r.raw_request_body,
                        &r.cache_points,
                    );
                    self.trace.record_response(
                        req_id,
                        true,
                        latency_s,
                        json!({
                            "model": r.model,
                            "status": r.status,
                            "usage": r.usage,
                            "tool_calls": r.tool_calls.len(),
                        }),
                    );
                    r
                }
                Err(ProviderError::Cancelled) => {
                    drop(budget_reservation);
                    if !cancel.is_cancelled()
                        && self
                            .shared_budget
                            .as_ref()
                            .is_some_and(|b| b.is_exceeded())
                    {
                        return Ok((
                            RunStatus::StoppedMaxCost,
                            format!(
                                "shared cost budget exceeded (${:.4})",
                                self.shared_budget
                                    .as_ref()
                                    .map(|b| b.cap_usd())
                                    .unwrap_or(0.0)
                            ),
                        ));
                    }
                    self.handle_cancelled()?;
                    return Ok((RunStatus::Cancelled, "turn interrupted by user".into()));
                }
                Err(err) => {
                    let cat = err.category();
                    // 1. Optional overflow compaction
                    if cat == ErrorCategory::ContextFull && self.cfg.compaction.enabled {
                        if !overflow_compacted
                            && self
                                .compact_context(CompactionReason::Overflow, true, cancel.clone())
                                .await
                        {
                            overflow_compacted = true;
                            continue;
                        }
                        return Ok((RunStatus::ContextFull, err.raw_detail()));
                    }
                    // 2. Revert an invalid model edit to transcript.json
                    if self.transcript.edit_pending
                        && err.rejects_transcript_edit()
                        && self.transcript.revert_to_last_good()?
                    {
                        let detail = err.raw_detail();
                        let note = format!(
                            "[harness] the API rejected your edited transcript; the last accepted transcript was restored. Error: {}",
                            detail.chars().take(1200).collect::<String>()
                        );
                        self.notes.push(note);
                        let delta = self.trajectory.make_replace(self.transcript.items.clone());
                        self.record_trajectory(
                            None,
                            Some(mc_span_id.clone()),
                            TrajectoryEvent::ContextMutated {
                                reason: ContextMutationReason::TranscriptRevert,
                                detail: Some(detail.chars().take(800).collect()),
                                delta,
                            },
                        );
                        self.bus.emit(AgentEvent::TranscriptReverted {
                            turn,
                            reason: detail,
                        });
                        continue;
                    }
                    // 3. Repair unpaired tool calls
                    if cat == ErrorCategory::UnpairedToolCall
                        && self.repair_open_tool_calls(NO_RESULT)? > 0
                    {
                        continue;
                    }
                    // 4. Strip rejected image blocks
                    if cat == ErrorCategory::InvalidImage
                        && self.provider.strip_images(&mut self.transcript.items) > 0
                    {
                        let detail = err.raw_detail().chars().take(800).collect::<String>();
                        let delta = self.trajectory.make_replace(self.transcript.items.clone());
                        self.record_trajectory(
                            None,
                            Some(mc_span_id.clone()),
                            TrajectoryEvent::ContextMutated {
                                reason: ContextMutationReason::StripImages,
                                detail: Some(detail.clone()),
                                delta,
                            },
                        );
                        self.notes.push(format!(
                            "[harness] the API rejected an attached image, so attached images were removed from your transcript. Error: {detail}"
                        ));
                        self.transcript.save(true)?;
                        continue;
                    }
                    // 5. Strip rejected reasoning blocks
                    if cat == ErrorCategory::InvalidReasoning
                        && self.provider.strip_reasoning(&mut self.transcript.items) > 0
                    {
                        let delta = self.trajectory.make_replace(self.transcript.items.clone());
                        self.record_trajectory(
                            None,
                            Some(mc_span_id.clone()),
                            TrajectoryEvent::ContextMutated {
                                reason: ContextMutationReason::StripReasoning,
                                detail: Some("stripped rejected reasoning items".into()),
                                delta,
                            },
                        );
                        self.notes.push(
                            "[harness] the API rejected earlier reasoning items, so they were removed from your transcript."
                                .to_string(),
                        );
                        self.transcript.save(true)?;
                        continue;
                    }
                    if cat == ErrorCategory::ContextFull {
                        return Ok((RunStatus::ContextFull, err.raw_detail()));
                    }
                    return Ok((RunStatus::Error, err.to_string()));
                }
            };

            // The API accepted the transcript we sent.
            self.transcript.edit_pending = false;
            self.transcript.context_est = None;
            overflow_compacted = false;

            // Track historical sent message counts for Anthropic 4-breakpoint prompt caching.
            let end_len = resp.sent_item_count;
            if end_len > 0 && self.request_ends.last().copied() != Some(end_len) {
                self.request_ends.push(end_len);
                if self.request_ends.len() > 6 {
                    let drop_n = self.request_ends.len() - 6;
                    self.request_ends.drain(..drop_n);
                }
            }

            if !resp.model.is_empty() {
                self.resolved_model = Some(resp.model.clone());
            }

            let billing_model = self.effective_model().to_string();
            let call_cost = self.meta.record_usage_opts(
                &billing_model,
                Some(&self.cfg.model),
                &resp.usage,
                self.cfg.pricing_per_token.as_ref(),
                true,
            );
            self.total_tokens.store(
                self.meta
                    .input_tokens
                    .saturating_add(self.meta.output_tokens),
                Ordering::Release,
            );
            self.publish_metrics();
            if let Some(res) = budget_reservation {
                res.commit(usd_to_micro(call_cost.unwrap_or(0.0)));
            }
            let mc_end_ms = now_ms();
            let mc_duration_ms = call_started.elapsed().as_millis().min(u64::MAX as u128) as u64;
            let traj_usage = to_trajectory_usage(&resp.usage);
            let reasoning_preview = extract_reasoning_preview(&resp.new_items);
            let logged_model = if resp.model.trim().is_empty() {
                self.cfg.model.clone()
            } else {
                resp.model.clone()
            };

            if !resp.tool_calls.is_empty()
                && self
                    .shared_budget
                    .as_ref()
                    .is_some_and(|b| b.is_exceeded())
            {
                let empty_delta = self.trajectory.make_append(Vec::new());
                self.record_trajectory(
                    Some(mc_span_id),
                    Some(turn_span_id.to_string()),
                    TrajectoryEvent::ModelCallFinished {
                        model: logged_model,
                        provider: self.cfg.provider.as_str().to_string(),
                        status: "stopped_max_cost".into(),
                        start_ts_ms: mc_start_ms,
                        end_ts_ms: mc_end_ms,
                        duration_ms: mc_duration_ms,
                        usage: traj_usage,
                        cost_usd: call_cost,
                        reply_text: resp.reply_text,
                        reasoning_preview,
                        tool_call_count: 0,
                        tool_call_ids: Vec::new(),
                        delta: empty_delta,
                    },
                );
                self.transcript.save(true)?;
                self.save_meta()?;
                self.emit_meter_updated();
                return Ok((
                    RunStatus::StoppedMaxCost,
                    format!(
                        "shared cost budget exceeded (${:.4})",
                        self.shared_budget
                            .as_ref()
                            .map(|b| b.cap_usd())
                            .unwrap_or(0.0)
                    ),
                ));
            }

            if let Some(refusal) = resp.refusal {
                let empty_delta = self.trajectory.make_append(Vec::new());
                self.record_trajectory(
                    Some(mc_span_id),
                    Some(turn_span_id.to_string()),
                    TrajectoryEvent::ModelCallFinished {
                        model: logged_model,
                        provider: self.cfg.provider.as_str().to_string(),
                        status: "refusal".into(),
                        start_ts_ms: mc_start_ms,
                        end_ts_ms: mc_end_ms,
                        duration_ms: mc_duration_ms,
                        usage: traj_usage,
                        cost_usd: call_cost,
                        reply_text: resp.reply_text,
                        reasoning_preview,
                        tool_call_count: 0,
                        tool_call_ids: Vec::new(),
                        delta: empty_delta,
                    },
                );
                self.transcript.save(true)?;
                self.save_meta()?;
                self.emit_meter_updated();
                return Ok((
                    RunStatus::StoppedRefusal,
                    format!("model declined this turn ({refusal})"),
                ));
            }

            if resp.tool_calls.is_empty()
                && resp.reply_text.trim().is_empty()
                && resp.status != "incomplete"
            {
                let empty_delta = self.trajectory.make_append(Vec::new());
                self.record_trajectory(
                    Some(mc_span_id),
                    Some(turn_span_id.to_string()),
                    TrajectoryEvent::ModelCallFinished {
                        model: logged_model,
                        provider: self.cfg.provider.as_str().to_string(),
                        status: "empty_reply".into(),
                        start_ts_ms: mc_start_ms,
                        end_ts_ms: mc_end_ms,
                        duration_ms: mc_duration_ms,
                        usage: traj_usage,
                        cost_usd: call_cost,
                        reply_text: String::new(),
                        reasoning_preview,
                        tool_call_count: 0,
                        tool_call_ids: Vec::new(),
                        delta: empty_delta,
                    },
                );
                empty_replies += 1;
                self.meta.turn = self.meta.turn.saturating_sub(1);
                self.publish_metrics();
                if empty_replies >= 3 {
                    self.emit_meter_updated();
                    return Ok((
                        RunStatus::Error,
                        "model returned empty responses 3 times consecutively".into(),
                    ));
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                continue;
            }
            empty_replies = 0;

            let new_items_delta = self.trajectory.make_append(resp.new_items.clone());
            self.transcript.items.extend(resp.new_items);
            self.record_trajectory(
                Some(mc_span_id.clone()),
                Some(turn_span_id.to_string()),
                TrajectoryEvent::ModelCallFinished {
                    model: logged_model,
                    provider: self.cfg.provider.as_str().to_string(),
                    status: resp.status.clone(),
                    start_ts_ms: mc_start_ms,
                    end_ts_ms: mc_end_ms,
                    duration_ms: mc_duration_ms,
                    usage: traj_usage,
                    cost_usd: call_cost,
                    reply_text: resp.reply_text.clone(),
                    reasoning_preview,
                    tool_call_count: resp.tool_calls.len(),
                    tool_call_ids: resp.tool_calls.iter().map(|c| c.call_id.clone()).collect(),
                    delta: new_items_delta,
                },
            );
            if resp.status == "incomplete" {
                self.notes.push(format!(
                    "[harness] the model response was cut off ({}).",
                    resp.incomplete_reason.as_deref().unwrap_or("length")
                ));
            }
            if !resp.reply_text.is_empty() {
                self.bus.emit(AgentEvent::AssistantMessage {
                    turn,
                    text: resp.reply_text.clone(),
                });
            }

            // Execute tool calls in ordered contiguous batches:
            // - Consecutive concurrency-safe registered tools run concurrently via Semaphore + JoinSet
            //   and append results strictly in original `tool_calls` order.
            // - `bash` and non-concurrency-safe tools run serially preserving hook & transcript-edit semantics.
            let mut tc_idx = 0usize;
            while tc_idx < resp.tool_calls.len() {
                // Collect a contiguous batch of concurrency-safe registered non-bash tools.
                let mut par_batch: Vec<(usize, Arc<dyn AgentTool>, Value)> = Vec::new();
                while tc_idx < resp.tool_calls.len() {
                    let tc = &resp.tool_calls[tc_idx];
                    if tc.invalid_reason.is_none()
                        && tc.name != "bash"
                        && let Some(tool) = self
                            .extra_tools
                            .iter()
                            .find(|t| t.name() == tc.name)
                            .cloned()
                        && let Ok(parsed_args) = serde_json::from_str::<Value>(&tc.arguments_json)
                        && tool.is_concurrency_safe(&parsed_args)
                    {
                        par_batch.push((tc_idx, tool, parsed_args));
                        tc_idx += 1;
                    } else {
                        break;
                    }
                }

                if !par_batch.is_empty() {
                    let sem = Arc::new(Semaphore::new(DEFAULT_MAX_PARALLEL_TOOLS));
                    let mut join_set = tokio::task::JoinSet::new();
                    for (idx, tool, parsed_args) in par_batch {
                        let tc = resp.tool_calls[idx].clone();
                        self.meta.tool_calls += 1;
                        let args_preview = serde_json::to_string(&parsed_args).unwrap_or_default();
                        let tc_span_id = format!("tc-{turn}-{}", tc.call_id);
                        self.record_trajectory(
                            Some(tc_span_id.clone()),
                            Some(mc_span_id.clone()),
                            TrajectoryEvent::ToolCallStarted {
                                call_id: tc.call_id.clone(),
                                tool: tc.name.clone(),
                                command: None,
                                args: Some(parsed_args.clone()),
                            },
                        );
                        self.bus.emit(AgentEvent::ToolCallStarted {
                            turn,
                            call_id: tc.call_id.clone(),
                            tool: tc.name.clone(),
                            command: args_preview,
                            description: None,
                            timeout_s: None,
                            output_path: None,
                        });

                        let ctx = ToolExecContext {
                            turn,
                            call_id: tc.call_id.clone(),
                            workdir: self.cfg.workdir.clone(),
                            session_dir: self.session_dir.clone(),
                            identity: Arc::clone(&self.identity),
                        };
                        let sem_clone = Arc::clone(&sem);
                        let cancel_clone = cancel.child_token();
                        join_set.spawn(async move {
                            let _permit = sem_clone.acquire_owned().await;
                            let start_ms = now_ms();
                            if cancel_clone.is_cancelled() {
                                return (
                                    idx,
                                    tc,
                                    tc_span_id,
                                    start_ms,
                                    now_ms(),
                                    0.0,
                                    Err(anyhow::anyhow!("cancelled before tool execution")),
                                );
                            }
                            let started = Instant::now();
                            let outcome = tool.execute(&ctx, parsed_args, cancel_clone).await;
                            (
                                idx,
                                tc,
                                tc_span_id,
                                start_ms,
                                now_ms(),
                                started.elapsed().as_secs_f64(),
                                outcome,
                            )
                        });
                    }

                    struct CompletedParallelTool {
                        idx: usize,
                        call_id: String,
                        tool_name: String,
                        span_id: String,
                        start_ms: i64,
                        end_ms: i64,
                        is_err: bool,
                        dur: f64,
                        raw_text: String,
                        child_refs: Vec<ChildTrajectoryRef>,
                    }
                    let mut completed: Vec<CompletedParallelTool> = Vec::new();
                    while let Some(joined) = join_set.join_next().await {
                        match joined {
                            Ok((idx, tc, tc_span_id, start_ms, end_ms, dur, Ok(out))) => {
                                completed.push(CompletedParallelTool {
                                    idx,
                                    call_id: tc.call_id,
                                    tool_name: tc.name,
                                    span_id: tc_span_id,
                                    start_ms,
                                    end_ms,
                                    is_err: out.is_error,
                                    dur,
                                    raw_text: out.output,
                                    child_refs: out.child_refs,
                                });
                            }
                            Ok((idx, tc, tc_span_id, start_ms, end_ms, dur, Err(err))) => {
                                let msg = format!("tool `{}` error: {err}", tc.name);
                                completed.push(CompletedParallelTool {
                                    idx,
                                    call_id: tc.call_id,
                                    tool_name: tc.name,
                                    span_id: tc_span_id,
                                    start_ms,
                                    end_ms,
                                    is_err: true,
                                    dur,
                                    raw_text: msg,
                                    child_refs: Vec::new(),
                                });
                            }
                            Err(err) => {
                                return Err(anyhow::anyhow!("parallel tool task panicked: {err}"));
                            }
                        }
                    }
                    if cancel.is_cancelled() {
                        self.handle_cancelled()?;
                        return Ok((RunStatus::Cancelled, "turn interrupted by user".into()));
                    }
                    completed.sort_by_key(|entry| entry.idx);
                    for CompletedParallelTool {
                        call_id,
                        tool_name,
                        span_id: tc_span_id,
                        start_ms,
                        end_ms,
                        is_err,
                        dur,
                        raw_text,
                        child_refs,
                        ..
                    } in completed
                    {
                        let text = truncate_tool_output(raw_text, self.cfg.tool_output_max_chars);
                        let preview = better_protocol::ToolOutputPreview {
                            exit_code: Some(if is_err { 1 } else { 0 }),
                            killed: false,
                            duration_s: dur,
                            total_chars: text.chars().count(),
                            full_output_path: None,
                            text: text.clone(),
                        };
                        let result_item = self.provider.make_tool_result(&call_id, &text);
                        self.transcript.items.push(result_item.clone());
                        let delta = self.trajectory.make_append(vec![result_item]);
                        let duration_ms = (dur * 1000.0).round().max(0.0) as u64;
                        self.record_trajectory(
                            Some(tc_span_id),
                            Some(mc_span_id.clone()),
                            TrajectoryEvent::ToolCallFinished {
                                call_id: call_id.clone(),
                                tool: tool_name.clone(),
                                start_ts_ms: start_ms,
                                end_ts_ms: end_ms,
                                duration_ms,
                                is_error: is_err,
                                exit_code: preview.exit_code,
                                killed: false,
                                blocked: false,
                                output_path: None,
                                output_preview: Some(text.chars().take(1200).collect()),
                                child_refs,
                                delta,
                            },
                        );
                        self.bus.emit(AgentEvent::ToolCallFinished {
                            turn,
                            call_id: call_id.clone(),
                            tool: tool_name,
                            output: preview,
                        });
                    }
                    continue;
                }

                // Execute a single serial tool call (`bash`, non-concurrency-safe tool, or invalid/unknown).
                let idx = tc_idx;
                tc_idx += 1;
                let tc = &resp.tool_calls[idx];
                let call_num = idx + 1;
                self.meta.tool_calls += 1;
                let out_path = self.out_dir.join(format!("t{:03}_c{}.txt", turn, call_num));
                let tc_span_id = format!("tc-{turn}-{}", tc.call_id);
                let serial_start_ms = now_ms();
                let serial_is_err: bool;
                let mut serial_exit_code: Option<i32> = None;
                let mut serial_killed = false;
                let mut serial_blocked = false;
                let mut serial_dur_ms: u64 = 0;
                let mut serial_output_path: Option<String> = None;
                let mut serial_child_refs: Vec<ChildTrajectoryRef> = Vec::new();

                let result_text = if let Some(invalid) = &tc.invalid_reason {
                    serial_is_err = true;
                    invalid.clone()
                } else if tc.name != "bash" {
                    if let Some(tool) = self
                        .extra_tools
                        .iter()
                        .find(|t| t.name() == tc.name)
                        .cloned()
                    {
                        match serde_json::from_str::<Value>(&tc.arguments_json) {
                            Err(err) => {
                                serial_is_err = true;
                                format!("invalid JSON arguments for `{}`: {err}", tc.name)
                            }
                            Ok(parsed_args) => {
                                let args_preview =
                                    serde_json::to_string(&parsed_args).unwrap_or_default();
                                self.record_trajectory(
                                    Some(tc_span_id.clone()),
                                    Some(mc_span_id.clone()),
                                    TrajectoryEvent::ToolCallStarted {
                                        call_id: tc.call_id.clone(),
                                        tool: tc.name.clone(),
                                        command: None,
                                        args: Some(parsed_args.clone()),
                                    },
                                );
                                self.bus.emit(AgentEvent::ToolCallStarted {
                                    turn,
                                    call_id: tc.call_id.clone(),
                                    tool: tc.name.clone(),
                                    command: args_preview,
                                    description: None,
                                    timeout_s: None,
                                    output_path: None,
                                });
                                let ctx = ToolExecContext {
                                    turn,
                                    call_id: tc.call_id.clone(),
                                    workdir: self.cfg.workdir.clone(),
                                    session_dir: self.session_dir.clone(),
                                    identity: Arc::clone(&self.identity),
                                };
                                let started = Instant::now();
                                let res = tool.execute(&ctx, parsed_args, cancel.child_token()).await;
                                let dur = started.elapsed().as_secs_f64();
                                serial_dur_ms = started.elapsed().as_millis().min(u64::MAX as u128) as u64;
                                if cancel.is_cancelled() {
                                    self.handle_cancelled()?;
                                    return Ok((
                                        RunStatus::Cancelled,
                                        "turn interrupted by user".into(),
                                    ));
                                }
                                let (is_err, raw_text, child_refs) = match res {
                                    Ok(out) => (out.is_error, out.output, out.child_refs),
                                    Err(err) => {
                                        (true, format!("tool `{}` error: {err}", tc.name), Vec::new())
                                    }
                                };
                                serial_is_err = is_err;
                                serial_exit_code = Some(if is_err { 1 } else { 0 });
                                serial_child_refs = child_refs;
                                let text =
                                    truncate_tool_output(raw_text, self.cfg.tool_output_max_chars);
                                let preview = better_protocol::ToolOutputPreview {
                                    exit_code: serial_exit_code,
                                    killed: false,
                                    duration_s: dur,
                                    total_chars: text.chars().count(),
                                    full_output_path: None,
                                    text: text.clone(),
                                };
                                self.bus.emit(AgentEvent::ToolCallFinished {
                                    turn,
                                    call_id: tc.call_id.clone(),
                                    tool: tc.name.clone(),
                                    output: preview,
                                });
                                text
                            }
                        }
                    } else {
                        serial_is_err = true;
                        let mut available = Vec::new();
                        if !self.disable_bash {
                            available.push("bash");
                        }
                        for t in &self.extra_tools {
                            available.push(t.name());
                        }
                        format!(
                            "unknown tool `{}` (available: {})",
                            tc.name,
                            available.join(", ")
                        )
                    }
                } else if self.disable_bash {
                    serial_is_err = true;
                    "tool `bash` is disabled for this agent profile".to_string()
                } else {
                    match parse_bash_args(&tc.arguments_json, self.cfg.bash_timeout_s) {
                        Err(err_msg) => {
                            serial_is_err = true;
                            err_msg
                        }
                        Ok(parsed) => {
                            self.meta.bash_calls += 1;
                            self.record_trajectory(
                                Some(tc_span_id.clone()),
                                Some(mc_span_id.clone()),
                                TrajectoryEvent::ToolCallStarted {
                                    call_id: tc.call_id.clone(),
                                    tool: "bash".into(),
                                    command: Some(parsed.command.clone()),
                                    args: Some(json!({
                                        "command": parsed.command,
                                        "description": parsed.description,
                                        "timeout_s": parsed.timeout_s,
                                    })),
                                },
                            );
                            self.bus.emit(AgentEvent::ToolCallStarted {
                                turn,
                                call_id: tc.call_id.clone(),
                                tool: "bash".into(),
                                command: parsed.command.clone(),
                                description: parsed.description.clone(),
                                timeout_s: Some(parsed.timeout_s),
                                output_path: Some(out_path.display().to_string()),
                            });

                            let env = self.cfg.build_subprocess_env(&self.session_dir);

                            // Run declarative `pre_bash` hooks before spawning bash.
                            let mut blocked_by_file_hook: Option<String> = None;
                            if let Some(ref fhooks) = self.file_hooks {
                                let outcome = fhooks
                                    .run_pre_bash(&parsed.command, &env, cancel.clone())
                                    .await;
                                let records = outcome.records;
                                self.record_hook_events(turn, Some(&tc_span_id), &records);
                                if cancel.is_cancelled() {
                                    self.handle_cancelled()?;
                                    return Ok((
                                        RunStatus::Cancelled,
                                        "turn interrupted by user".into(),
                                    ));
                                }
                                if let HookDecision::Block(reason) = outcome.decision {
                                    blocked_by_file_hook = Some(reason);
                                }
                            }

                            if let Some(reason) = blocked_by_file_hook {
                                let msg = format!("bash: blocked by hook: {reason}");
                                serial_is_err = true;
                                serial_exit_code = Some(126);
                                serial_blocked = true;
                                let preview = better_protocol::ToolOutputPreview {
                                    exit_code: Some(126),
                                    killed: false,
                                    duration_s: 0.0,
                                    total_chars: msg.chars().count(),
                                    full_output_path: None,
                                    text: msg.clone(),
                                };
                                self.bus.emit(AgentEvent::ToolCallFinished {
                                    turn,
                                    call_id: tc.call_id.clone(),
                                    tool: "bash".into(),
                                    output: preview,
                                });
                                msg
                            } else {
                                match run_bash(
                                    &parsed,
                                    &self.cfg.workdir,
                                    &out_path,
                                    &env,
                                    self.cfg.tool_output_max_chars,
                                    self.hook.as_ref(),
                                    cancel.clone(),
                                )
                                .await
                                {
                                    Ok(mut exec) => {
                                        if !exec.blocked_by_hook {
                                            self.record_component_hits(
                                                turn,
                                                Some(&tc_span_id),
                                                &parsed.command,
                                            );
                                            if let Some(ref fhooks) = self.file_hooks {
                                                let post = fhooks
                                                    .run_post_bash(
                                                        &parsed.command,
                                                        exec.preview.exit_code,
                                                        exec.preview.duration_s,
                                                        &env,
                                                        cancel.clone(),
                                                    )
                                                    .await;
                                                self.record_hook_events(
                                                    turn,
                                                    Some(&tc_span_id),
                                                    &post.records,
                                                );
                                                if cancel.is_cancelled() {
                                                    self.handle_cancelled()?;
                                                    return Ok((
                                                        RunStatus::Cancelled,
                                                        "turn interrupted by user".into(),
                                                    ));
                                                }
                                                if !post.feedback.is_empty() {
                                                    let suffix = post.feedback.join("\n");
                                                    let sep = if exec.tool_result_text.ends_with('\n')
                                                    {
                                                        ""
                                                    } else {
                                                        "\n"
                                                    };
                                                    let combined = format!(
                                                        "{}{sep}{suffix}",
                                                        exec.tool_result_text
                                                    );
                                                    let limit = self.cfg.tool_output_max_chars;
                                                    if limit > 0
                                                        && combined.chars().count() > limit
                                                    {
                                                        let suffix_with_sep =
                                                            format!("{sep}{suffix}");
                                                        let suffix_chars =
                                                            suffix_with_sep.chars().count();
                                                        if suffix_chars >= limit {
                                                            exec.tool_result_text = suffix_with_sep
                                                                .chars()
                                                                .take(limit)
                                                                .collect();
                                                        } else {
                                                            let budget = limit - suffix_chars;
                                                            // Preserve trailing `[exit ...]` / `[killed ...]` footer line when trimming body.
                                                            let trimmed_body =
                                                                truncate_bash_output_preserving_exit(
                                                                    &exec.tool_result_text,
                                                                    budget,
                                                                );
                                                            exec.tool_result_text = format!(
                                                                "{trimmed_body}{suffix_with_sep}"
                                                            );
                                                        }
                                                    } else {
                                                        exec.tool_result_text = combined;
                                                    }
                                                }
                                            }
                                        }
                                        serial_exit_code = exec.preview.exit_code;
                                        serial_killed = exec.preview.killed;
                                        serial_blocked = exec.blocked_by_hook;
                                        serial_is_err = exec.blocked_by_hook
                                            || exec.preview.killed
                                            || exec.preview.exit_code.is_some_and(|c| c != 0);
                                        serial_dur_ms =
                                            (exec.preview.duration_s * 1000.0).round().max(0.0) as u64;
                                        serial_output_path = exec.preview.full_output_path.clone();
                                        self.bus.emit(AgentEvent::ToolCallFinished {
                                            turn,
                                            call_id: tc.call_id.clone(),
                                            tool: "bash".into(),
                                            output: exec.preview,
                                        });
                                        exec.tool_result_text
                                    }
                                    Err(_) => {
                                        self.handle_cancelled()?;
                                        return Ok((
                                            RunStatus::Cancelled,
                                            "turn interrupted by user".into(),
                                        ));
                                    }
                                }
                            }
                        }
                    }
                };

                let result_item = self.provider.make_tool_result(&tc.call_id, &result_text);
                self.transcript.items.push(result_item.clone());
                let result_delta = self.trajectory.make_append(vec![result_item]);
                let serial_end_ms = now_ms();
                self.record_trajectory(
                    Some(tc_span_id),
                    Some(mc_span_id.clone()),
                    TrajectoryEvent::ToolCallFinished {
                        call_id: tc.call_id.clone(),
                        tool: tc.name.clone(),
                        start_ts_ms: serial_start_ms,
                        end_ts_ms: serial_end_ms,
                        duration_ms: serial_dur_ms,
                        is_error: serial_is_err,
                        exit_code: serial_exit_code,
                        killed: serial_killed,
                        blocked: serial_blocked,
                        output_path: serial_output_path,
                        output_preview: Some(result_text.chars().take(1200).collect()),
                        child_refs: serial_child_refs,
                        delta: result_delta,
                    },
                );
            }

            // Adopt any edit the model made to `transcript.json` via bash during this turn.
            self.poll_transcript_edits("mid-turn");
            self.flush_notes();

            // Append-only meter status line (keeps earlier prefix cache intact).
            let ctx_win = self.effective_context_window();
            if self.cfg.status_line {
                let status_note = self.meta.format_status_line(ctx_win);
                let note_item = self.provider.make_note_message(&status_note);
                self.transcript.items.push(note_item.clone());
                let delta = self.trajectory.make_append(vec![note_item]);
                self.record_trajectory(
                    None,
                    Some(turn_span_id.to_string()),
                    TrajectoryEvent::ContextMutated {
                        reason: ContextMutationReason::HarnessNote,
                        detail: Some("status_line".into()),
                        delta,
                    },
                );
            }

            self.transcript.save(true)?;
            self.save_meta()?;

            let meter = self.meta.snapshot(
                self.effective_model(),
                self.cfg.provider.as_str(),
                ctx_win,
                self.transcript.items.len(),
            );
            self.bus.emit(AgentEvent::MeterUpdated { meter });

            if resp.tool_calls.is_empty() && resp.status != "incomplete" {
                // Re-check `pending_inbox` before concluding the turn so notifications arriving
                // during the final model HTTP call are never stranded.
                let has_pending = self
                    .pending_inbox
                    .lock()
                    .map(|g| !g.is_empty())
                    .unwrap_or(false);
                if has_pending {
                    continue;
                }

                let post_turn_info = if self.disable_post_turn_hooks {
                    None
                } else {
                    self.file_hooks
                        .as_ref()
                        .filter(|h| h.has_post_turn())
                        .map(|h| h.max_post_turn_retries())
                };
                if let Some(max_retries) = post_turn_info {
                    let env = self.cfg.build_subprocess_env(&self.session_dir);
                    let outcome = self
                        .file_hooks
                        .as_ref()
                        .expect("checked above")
                        .run_post_turn(&resp.reply_text, turn, &env, cancel.clone())
                        .await;
                    self.record_hook_events(turn, Some(turn_span_id), &outcome.records);
                    if cancel.is_cancelled() {
                        self.handle_cancelled()?;
                        return Ok((RunStatus::Cancelled, "turn interrupted by user".into()));
                    }
                    if let Some(continue_prompt) = outcome.continue_prompt {
                        if post_turn_retries < max_retries {
                            post_turn_retries += 1;
                            let note_item = self.provider.make_note_message(&continue_prompt);
                            self.transcript.items.push(note_item.clone());
                            let delta = self.trajectory.make_append(vec![note_item]);
                            self.record_trajectory(
                                None,
                                Some(turn_span_id.to_string()),
                                TrajectoryEvent::ContextMutated {
                                    reason: ContextMutationReason::HarnessNote,
                                    detail: Some("post_turn_retry".into()),
                                    delta,
                                },
                            );
                            self.transcript.save(true)?;
                            self.save_meta()?;
                            continue;
                        }
                        self.bus.emit(AgentEvent::Notice {
                            level: "warn".into(),
                            message: format!(
                                "post_turn verification still failing after {max_retries} retry attempt(s); finishing turn"
                            ),
                        });
                    }
                    self.save_meta()?;
                }

                // Re-check `pending_inbox` after `post_turn` hooks complete so user prompts
                // or notifications queued while hooks were executing are never stranded.
                let has_pending_after_hooks = self
                    .pending_inbox
                    .lock()
                    .map(|g| !g.is_empty())
                    .unwrap_or(false);
                if has_pending_after_hooks {
                    continue;
                }

                let final_status = if self.cfg.interactive {
                    RunStatus::Replied
                } else {
                    RunStatus::Done
                };
                return Ok((final_status, resp.reply_text));
            }
        }
    }

    fn emit_meter_updated(&self) {
        self.publish_metrics();
        let meter = self.meta.snapshot(
            self.effective_model(),
            self.cfg.provider.as_str(),
            self.effective_context_window(),
            self.transcript.items.len(),
        );
        self.bus.emit(AgentEvent::MeterUpdated { meter });
    }

    fn handle_cancelled(&mut self) -> anyhow::Result<()> {
        let repaired = self
            .provider
            .pair_missing_tool_calls(&mut self.transcript.items, INTERRUPTED_RESULT);
        if repaired > 0 {
            let delta = self.trajectory.make_replace(self.transcript.items.clone());
            self.record_trajectory(
                None,
                None,
                TrajectoryEvent::ContextMutated {
                    reason: ContextMutationReason::InterruptRepair,
                    detail: Some(format!("repaired {repaired} interrupted tool call(s)")),
                    delta,
                },
            );
        }
        self.notes
            .push("[harness] the user interrupted your previous turn.".to_string());
        self.record_trajectory(None, None, TrajectoryEvent::Interrupted);
        self.transcript.save(true)?;
        self.save_meta()?;
        self.emit_meter_updated();
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_actor_submit(
        &mut self,
        text: String,
        images: Vec<ImageAttachment>,
        is_system: bool,
        skip_auto_title: bool,
        cancel: Option<CancellationToken>,
        active_guard: Option<TurnActiveGuard>,
        submit_permit: Option<PendingSubmitPermit>,
        turn_active: &Arc<AtomicBool>,
        cancel_root: &Arc<std::sync::Mutex<Vec<CancellationToken>>>,
        turn_completion_tx: &watch::Sender<Option<TurnCompletion>>,
        completion_seq: &mut u64,
    ) {
        let active_guard = active_guard.unwrap_or_else(|| {
            turn_active.store(true, Ordering::Release);
            TurnActiveGuard {
                turn_active: Arc::clone(turn_active),
                _submit_permit: submit_permit,
            }
        });
        let token = cancel.unwrap_or_else(|| {
            let t = CancellationToken::new();
            if let Ok(mut g) = cancel_root.lock() {
                g.push(t.clone());
            }
            t
        });

        // Run optional pre-turn hook (e.g. git `/undo` snapshot) for human turns right at the
        // turn boundary while honoring cancellation so slow repos never block command ingestion.
        if !is_system
            && let Some(ref hook) = self.pre_turn_hook
            && !token.is_cancelled()
        {
            let hook = Arc::clone(hook);
            let next_turn = self.meta.turn.saturating_add(1);
            let hook_cancel = token.clone();
            let mut hook_task = tokio::task::spawn_blocking(move || hook(next_turn, hook_cancel));
            tokio::select! {
                biased;
                _ = token.cancelled() => {}
                res = &mut hook_task => {
                    if let Ok(Some((snapshot_id, label))) = res {
                        self.record_snapshot_captured(snapshot_id, label);
                    }
                }
            }
        }

        *completion_seq = completion_seq.saturating_add(1);
        let submit_res = if token.is_cancelled() {
            let summary = "turn interrupted by user".to_string();
            // Emit `TurnFinished` BEFORE dropping `active_guard` so bus-only consumers never hang
            // waiting for a terminal event when a turn is cancelled before `self.submit` runs.
            self.bus.emit(AgentEvent::TurnFinished {
                turn: self.meta.turn,
                status: RunStatus::Cancelled,
                summary: summary.clone(),
            });
            Ok((RunStatus::Cancelled, summary))
        } else {
            if !skip_auto_title {
                self.maybe_trigger_auto_title(&text, is_system);
            }
            let effective_text = if !self.first_ctx_consumed {
                self.first_ctx_consumed = true;
                if let Some(ctx) = self.pending_first_ctx.take() {
                    if text.trim().is_empty() {
                        ctx
                    } else {
                        format!("{ctx}\n\n{text}")
                    }
                } else {
                    text
                }
            } else {
                text
            };
            self.submit(effective_text, images, token.clone()).await
        };
        token.cancel();
        if let Ok(mut g) = cancel_root.lock() {
            g.retain(|t| !t.is_cancelled());
        }
        let completion = match submit_res {
            Ok((status, summary)) => TurnCompletion {
                seq: *completion_seq,
                turn: self.meta.turn,
                status,
                summary,
                cost_usd: sanitize_cost_usd(self.meta.cost_usd),
            },
            Err(err) => {
                self.publish_metrics();
                let summary = err.to_string();
                // Emit `TurnFinished` BEFORE dropping `active_guard` so callers observing
                // `!is_busy()` never miss the terminal error event on the bus.
                self.bus.emit(AgentEvent::TurnFinished {
                    turn: self.meta.turn,
                    status: RunStatus::Error,
                    summary: summary.clone(),
                });
                TurnCompletion {
                    seq: *completion_seq,
                    turn: self.meta.turn,
                    status: RunStatus::Error,
                    summary,
                    cost_usd: sanitize_cost_usd(self.meta.cost_usd),
                }
            }
        };
        // Release busy guard BEFORE publishing `TurnCompletion` so frontends woken by
        // `turn_completion_rx` observe `is_busy() == false` (unless another `Submit` is queued).
        drop(active_guard);
        turn_completion_tx.send_replace(Some(completion));
    }

    /// Spawn the engine as an isolated actor driven strictly by `ClientCommand` messages.
    pub fn spawn(mut self) -> (AgentHandle, tokio::task::JoinHandle<()>) {
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<ActorMessage>(64);
        let bus = self.bus.clone();
        let cancel_root = Arc::new(std::sync::Mutex::new(Vec::<CancellationToken>::new()));
        let pending_inbox = self.pending_inbox.clone();
        let pending_inbox_notify = self.pending_inbox_notify.clone();
        let turn_active = self.turn_active.clone();
        let pending_submits = Arc::new(AtomicUsize::new(0));
        let actor_pending_submits = Arc::clone(&pending_submits);
        let total_tokens = self.total_tokens.clone();
        let session_ready = self.session_ready_event();
        self.publish_metrics();
        let metrics_rx = self.metrics_tx.subscribe();
        let (turn_completion_tx, turn_completion_rx) =
            watch::channel::<Option<TurnCompletion>>(None);
        let attention_ack_handler = self.attention_ack_handler.clone();
        let viewing_latest_handler = self.viewing_latest_handler.clone();
        let (auto_title_tx, mut auto_title_rx) =
            mpsc::unbounded_channel::<(u64, crate::title::GeneratedTitle)>();
        self.auto_title_tx = Some(auto_title_tx);
        let handle = AgentHandle {
            cmd_tx,
            bus,
            cancel_root: cancel_root.clone(),
            pending_inbox,
            pending_inbox_notify: pending_inbox_notify.clone(),
            turn_active: turn_active.clone(),
            pending_submits,
            total_tokens,
            turn_completion_rx,
            metrics_rx,
            session_ready,
            attention_ack_handler,
            viewing_latest_handler,
        };

        let task = tokio::spawn(async move {
            let mut completion_seq = 0u64;

            loop {
                let inbox_notify = Arc::clone(&pending_inbox_notify);
                let auto_wake = self.auto_wake_inbox;
                let has_pending = &self.pending_inbox;
                let inbox_wake = async {
                    if !auto_wake {
                        std::future::pending::<()>().await;
                    }
                    let notified = inbox_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if has_pending.lock().map(|g| !g.is_empty()).unwrap_or(false) {
                        return;
                    }
                    notified.await;
                };

                // Prioritize `cmd_rx` over `auto_title_rx` and idle `inbox_wake` so explicit
                // commands (e.g. `Shutdown`, `RenameSession`, `Submit`) always win first.
                let msg = tokio::select! {
                    biased;
                    maybe_msg = cmd_rx.recv() => {
                        match maybe_msg {
                            Some(m) => m,
                            None => break,
                        }
                    }
                    Some((seq, gen_res)) = auto_title_rx.recv() => {
                        let billing_model = if !gen_res.model.is_empty() {
                            gen_res.model.clone()
                        } else {
                            self.effective_model().to_string()
                        };
                        let _ = self.meta.record_usage_opts(
                            &billing_model,
                            Some(&self.cfg.model),
                            &gen_res.usage,
                            self.cfg.pricing_per_token.as_ref(),
                            false,
                        );
                        self.total_tokens.store(
                            self.meta
                                .input_tokens
                                .saturating_add(self.meta.output_tokens),
                            Ordering::Release,
                        );
                        self.publish_metrics();
                        if seq == self.title_gen_seq && !self.meta.display_name_explicit {
                            let _ = self.set_display_name(&gen_res.title, false);
                        } else {
                            let _ = self.save_meta();
                        }
                        continue;
                    }
                    () = inbox_wake => {
                        // Atomically arm `turn_active` and register a `CancellationToken` BEFORE
                        // draining `pending_inbox` so no observer can ever see both `!is_busy()`
                        // and `!has_pending_inbox()`, and concurrent `Cancel` is never missed.
                        let claimed = {
                            let Ok(mut guard) = self.pending_inbox.lock() else {
                                continue;
                            };
                            let has_payload = guard
                                .iter()
                                .any(|(t, imgs, _)| !t.trim().is_empty() || !imgs.is_empty());
                            if !has_payload {
                                guard.clear();
                                None
                            } else {
                                turn_active.store(true, Ordering::Release);
                                let active_guard = TurnActiveGuard {
                                    turn_active: Arc::clone(&turn_active),
                                    _submit_permit: None,
                                };
                                let tok = CancellationToken::new();
                                if let Ok(mut cg) = cancel_root.lock() {
                                    cg.retain(|t| !t.is_cancelled());
                                    cg.push(tok.clone());
                                }
                                let items = std::mem::take(&mut *guard);
                                Some((items, active_guard, tok))
                            }
                        };
                        let Some((items, active_guard, tok)) = claimed else {
                            continue;
                        };
                        let mut texts = Vec::new();
                        let mut images = Vec::new();
                        let mut any_human = false;
                        for (t, imgs, is_sys) in items {
                            // Evaluate auto-title per item so mixed system + human batches never
                            // leak system notifications into title seeds or suppress human prompts.
                            if !t.trim().is_empty() {
                                self.maybe_trigger_auto_title(&t, is_sys);
                                texts.push(t);
                            }
                            if !is_sys || !imgs.is_empty() {
                                any_human = true;
                            }
                            images.extend(imgs);
                        }
                        let combined = texts.join("\n\n");
                        if !any_human {
                            let preview = combined
                                .lines()
                                .next()
                                .unwrap_or("background update")
                                .trim();
                            let short: String = preview.chars().take(100).collect();
                            self.bus.emit(AgentEvent::Notice {
                                level: "team".into(),
                                message: format!("processing queued update: {short}"),
                            });
                        }
                        self.execute_actor_submit(
                            combined,
                            images,
                            !any_human,
                            true,
                            Some(tok),
                            Some(active_guard),
                            None,
                            &turn_active,
                            &cancel_root,
                            &turn_completion_tx,
                            &mut completion_seq,
                        )
                        .await;
                        continue;
                    }
                };
                let ActorMessage {
                    payload,
                    cancel,
                    submit_permit,
                    is_system,
                } = msg;
                let envelope = match payload {
                    ActorPayload::Command(env) => env,
                    ActorPayload::UpdateFirstContext { full, incremental } => {
                        if !self.first_ctx_consumed {
                            self.pending_first_ctx = full.filter(|s| !s.trim().is_empty());
                        } else if let Some(inc) = incremental.filter(|s| !s.trim().is_empty())
                            && let Err(err) = self.add_user_context(&inc)
                        {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!("failed to add context: {err}"),
                            });
                        }
                        continue;
                    }
                    ActorPayload::SyncBarrier(tx) => {
                        let _ = tx.send(());
                        continue;
                    }
                    ActorPayload::RunIdleBlocking { task } => {
                        let _ = tokio::task::spawn_blocking(task).await;
                        continue;
                    }
                };
                match envelope.command {
                    ClientCommand::Submit { text, images } => {
                        self.execute_actor_submit(
                            text,
                            images,
                            is_system,
                            false,
                            cancel,
                            None,
                            submit_permit,
                            &turn_active,
                            &cancel_root,
                            &turn_completion_tx,
                            &mut completion_seq,
                        )
                        .await;
                    }
                    // Handled synchronously in `AgentHandle::send` and never enqueued on `cmd_tx`.
                    ClientCommand::Cancel
                    | ClientCommand::QueueMessage { .. }
                    | ClientCommand::InjectNotification { .. } => {}
                    ClientCommand::StopSubagent { agent_id, .. } => {
                        self.bus.emit(AgentEvent::Notice {
                            level: "info".into(),
                            message: format!("stop requested for subagent `{agent_id}`"),
                        });
                    }
                    ClientCommand::AddContext { text } => {
                        if let Err(err) = self.add_user_context(&text) {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!("failed to add context: {err}"),
                            });
                        }
                    }
                    ClientCommand::SwitchModel {
                        model,
                        provider,
                        api_base,
                        api_key_env,
                        reasoning_effort,
                    } => {
                        let kind = provider.as_deref().and_then(ProviderKind::parse);
                        if provider.is_some() && kind.is_none() {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!(
                                    "unknown provider: {}",
                                    provider.as_deref().unwrap_or("")
                                ),
                            });
                            continue;
                        }
                        if let Err(err) = self.switch_model(
                            model,
                            kind,
                            api_base,
                            api_key_env,
                            None,
                            reasoning_effort,
                        ) {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!("model switch failed: {err}"),
                            });
                        }
                    }
                    ClientCommand::Compact { force } => {
                        let token = cancel.unwrap_or_else(|| {
                            let t = CancellationToken::new();
                            if let Ok(mut g) = cancel_root.lock() {
                                g.push(t.clone());
                            }
                            t
                        });
                        let _ = self
                            .compact_context(CompactionReason::Manual, force, token.clone())
                            .await;
                        token.cancel();
                        if let Ok(mut g) = cancel_root.lock() {
                            g.retain(|t| !t.is_cancelled());
                        }
                    }
                    ClientCommand::QueryStatus => {
                        let meter = self.meta.snapshot(
                            self.effective_model(),
                            self.cfg.provider.as_str(),
                            self.effective_context_window(),
                            self.transcript.items.len(),
                        );
                        self.bus.emit(AgentEvent::StatusSnapshot {
                            meter,
                            extra: json!({
                                "display_name": self.display_name(),
                                "session_dir": self.session_dir.display().to_string(),
                                "workdir": self.cfg.workdir.display().to_string(),
                                "transcript_path": self.transcript.path.display().to_string(),
                                "trace_dir": self.trace.dir().display().to_string(),
                            }),
                        });
                    }
                    ClientCommand::UpdateConfig { patch } => {
                        const SWITCH_MODEL_ONLY_FIELDS: &[&str] = &[
                            "provider",
                            "api_base",
                            "api_key_env",
                            "model",
                            "reasoning_effort",
                        ];
                        const IMMUTABLE_SESSION_FIELDS: &[&str] =
                            &["workdir", "harness_dir", "max_cost_usd"];
                        let Some(obj) = patch.as_object() else {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: "update_config requires a JSON object patch".into(),
                            });
                            continue;
                        };
                        if let Some(forbidden) = obj
                            .keys()
                            .find(|k| SWITCH_MODEL_ONLY_FIELDS.contains(&k.as_str()))
                        {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!(
                                    "update_config cannot modify `{forbidden}`; use switch_model instead"
                                ),
                            });
                            continue;
                        }
                        if let Some(immutable) = obj
                            .keys()
                            .find(|k| IMMUTABLE_SESSION_FIELDS.contains(&k.as_str()))
                        {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!(
                                    "update_config cannot modify `{immutable}` on a live session"
                                ),
                            });
                            continue;
                        }
                        match serde_json::to_value(&self.cfg) {
                            Ok(mut cur) => {
                                if let Some(cur_obj) = cur.as_object_mut() {
                                    for (k, v) in obj {
                                        cur_obj.insert(k.clone(), v.clone());
                                    }
                                }
                                match serde_json::from_value::<SessionConfig>(cur) {
                                    Ok(mut next_cfg) => {
                                        // Preserve runtime-only `#[serde(skip)]` fields across JSON round-trip.
                                        next_cfg.better_home_override =
                                            self.cfg.better_home_override.clone();
                                        next_cfg.agent_depth = self.cfg.agent_depth;
                                        next_cfg.session_id_override =
                                            self.cfg.session_id_override.clone();
                                        let interactive_changed =
                                            next_cfg.interactive != self.cfg.interactive;
                                        self.cfg = next_cfg;
                                        if interactive_changed {
                                            let _ = self.load_or_init_prompt();
                                        }
                                        let _ = self
                                            .cfg
                                            .save_atomic(&self.session_dir.join("config.json"));
                                        self.publish_metrics();
                                    }
                                    Err(err) => {
                                        self.bus.emit(AgentEvent::Notice {
                                            level: "error".into(),
                                            message: format!("invalid update_config patch: {err}"),
                                        });
                                    }
                                }
                            }
                            Err(err) => {
                                self.bus.emit(AgentEvent::Notice {
                                    level: "error".into(),
                                    message: format!("update_config failed: {err}"),
                                });
                            }
                        }
                    }
                    ClientCommand::RenameSession { name } => {
                        self.title_gen_seq = self.title_gen_seq.saturating_add(1);
                        if let Err(err) = self.set_display_name(&name, true) {
                            self.bus.emit(AgentEvent::Notice {
                                level: "error".into(),
                                message: format!("rename failed: {err}"),
                            });
                        }
                    }
                    ClientCommand::SetViewingLatest { viewing } => {
                        if let Some(ref handler) = self.viewing_latest_handler {
                            handler(viewing);
                        }
                    }
                    ClientCommand::AcknowledgeAttention { notification_id } => {
                        if let Some(ref handler) = self.attention_ack_handler {
                            handler(notification_id);
                        }
                    }
                    // Session-level commands are handled by `better_team::SessionHandle`; when
                    // invoked directly on a bare `AgentEngine`, emit an explicit notice.
                    ClientCommand::Goal { .. }
                    | ClientCommand::Loop { .. }
                    | ClientCommand::Undo
                    | ClientCommand::TrustWorkdir
                    | ClientCommand::MessageSubagent { .. }
                    | ClientCommand::SendPeerMessage { .. }
                    | ClientCommand::SetUserTyping { .. } => {
                        self.bus.emit(AgentEvent::Notice {
                            level: "warn".into(),
                            message: "session-level command requires SessionHandle runtime"
                                .into(),
                        });
                    }
                    ClientCommand::QuerySessionState => {
                        let replay_messages =
                            crate::transcript::extract_replay_messages(&self.transcript.items, 20, 4);
                        let busy = self.turn_active.load(Ordering::Acquire)
                            || actor_pending_submits.load(Ordering::Acquire) > 0
                            || self
                                .pending_inbox
                                .lock()
                                .map(|g| !g.is_empty())
                                .unwrap_or(false);
                        self.bus.emit(AgentEvent::SessionStateSnapshot {
                            display_name: self.display_name(),
                            model: self.effective_model().to_string(),
                            provider: self.cfg.provider.as_str().to_string(),
                            workdir: self.cfg.workdir.display().to_string(),
                            busy,
                            goal_badge: None,
                            active_loops: 0,
                            attention_id: None,
                            attention_summary: None,
                            replay_messages,
                        });
                    }
                    ClientCommand::Shutdown => {
                        self.title_shutdown.cancel();
                        break;
                    }
                }
            }
            self.title_shutdown.cancel();
        });

        (handle, task)
    }
}

impl Drop for AgentEngine {
    fn drop(&mut self) {
        self.title_shutdown.cancel();
    }
}

fn run_status_snake(status: RunStatus) -> &'static str {
    match status {
        RunStatus::Done => "done",
        RunStatus::Replied => "replied",
        RunStatus::Cancelled => "cancelled",
        RunStatus::ContextFull => "context_full",
        RunStatus::StoppedMaxTurns => "stopped_max_turns",
        RunStatus::StoppedMaxCost => "stopped_max_cost",
        RunStatus::StoppedRefusal => "stopped_refusal",
        RunStatus::Error => "error",
    }
}

fn to_trajectory_usage(u: &better_providers::Usage) -> TrajectoryUsage {
    TrajectoryUsage {
        input_tokens: u.input_tokens,
        cached_tokens: u.cached_tokens,
        cache_write_tokens: u.cache_write_tokens,
        output_tokens: u.output_tokens,
        reasoning_tokens: u.reasoning_tokens,
    }
}

fn extract_reasoning_preview(new_items: &[Value]) -> Option<String> {
    for item in new_items {
        if let Some(rc) = item.get("reasoning_content").and_then(Value::as_str)
            && !rc.trim().is_empty()
        {
            return Some(rc.trim().chars().take(400).collect());
        }
        if item.get("type").and_then(Value::as_str) == Some("reasoning")
            && let Some(summary) = item.get("summary").and_then(Value::as_array)
        {
            let joined: String = summary
                .iter()
                .filter_map(|s| s.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            if !joined.trim().is_empty() {
                return Some(joined.trim().chars().take(400).collect());
            }
        }
        if let Some(arr) = item.get("content").and_then(Value::as_array) {
            for blk in arr {
                if blk.get("type").and_then(Value::as_str) == Some("thinking")
                    && let Some(txt) = blk.get("thinking").and_then(Value::as_str)
                    && !txt.trim().is_empty()
                {
                    return Some(txt.trim().chars().take(400).collect());
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use better_providers::{ProviderResponse, Usage};
    use std::sync::Mutex;
    use tempfile::tempdir;

    struct ScriptedProvider {
        responses: Mutex<Vec<Result<ProviderResponse, ProviderError>>>,
    }

    impl ScriptedProvider {
        fn new(responses: Vec<Result<ProviderResponse, ProviderError>>) -> Self {
            Self {
                responses: Mutex::new(responses),
            }
        }
    }

    #[async_trait]
    impl Provider for ScriptedProvider {
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiChat
        }
        fn image_part_hint(&self) -> &'static str {
            "an image_url part"
        }
        fn make_user_message(&self, text: &str, _images: &[ImageAttachment]) -> Value {
            json!({ "role": "user", "content": text })
        }
        fn make_note_message(&self, text: &str) -> Value {
            json!({ "role": "user", "content": text })
        }
        fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
            json!({ "role": "tool", "tool_call_id": call_id, "content": output })
        }
        fn open_tool_calls(&self, _items: &[Value]) -> Vec<String> {
            Vec::new()
        }
        fn pair_missing_tool_calls(&self, _items: &mut Vec<Value>, _error_text: &str) -> usize {
            0
        }
        fn strip_images(&self, _items: &mut [Value]) -> usize {
            0
        }
        fn strip_reasoning(&self, _items: &mut Vec<Value>) -> usize {
            0
        }
        async fn send(
            &self,
            _req: ProviderRequest<'_>,
            _sink: &dyn StreamSink,
            _cancel: CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            self.responses.lock().unwrap().remove(0)
        }
    }

    #[tokio::test]
    async fn full_loop_runs_bash_and_adopts_self_edited_transcript() {
        let dir = tempdir().unwrap();
        let sess_dir = dir.path().join("sess-1");
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();

        let tx_path = sess_dir.join("transcript.json");
        let cmd = format!(
            "python3 -c 'import json; p={:?}; d=json.load(open(p)); d[\"items\"]=[{{\"role\":\"user\",\"content\":\"pruned\"}}]; json.dump(d, open(p,\"w\"))'",
            tx_path.display().to_string()
        );
        let tc = better_providers::ToolCallRequest {
            call_id: "c1".into(),
            name: "bash".into(),
            arguments_json: json!({
                "command": cmd,
                "description": "Prune transcript"
            })
            .to_string(),
            invalid_reason: None,
        };

        let scripted = ScriptedProvider::new(vec![
            Ok(ProviderResponse {
                model: "deepseek-chat".into(),
                status: "completed".into(),
                new_items: vec![json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": { "name": "bash", "arguments": tc.arguments_json }
                    }]
                })],
                tool_calls: vec![tc],
                reply_text: String::new(),
                usage: Usage {
                    input_tokens: 100,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 20,
                    reasoning_tokens: 0,
                },
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 1,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            }),
            Ok(ProviderResponse {
                model: "deepseek-chat".into(),
                status: "completed".into(),
                new_items: vec![json!({ "role": "assistant", "content": "Done pruning!" })],
                tool_calls: vec![],
                reply_text: "Done pruning!".into(),
                usage: Usage {
                    input_tokens: 50,
                    cached_tokens: 20,
                    cache_write_tokens: 0,
                    output_tokens: 10,
                    reasoning_tokens: 0,
                },
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 3,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            }),
        ]);

        let cfg = SessionConfig {
            workdir: work_dir,
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let mut engine =
            AgentEngine::open(sess_dir, cfg, None, None, Some(Box::new(scripted))).unwrap();
        let (status, summary) = engine
            .submit("prune context".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status, RunStatus::Done);
        assert_eq!(summary, "Done pruning!");
        assert_eq!(engine.meta.transcript_edits, 1);
        assert_eq!(engine.transcript.items[0]["content"], "pruned");
    }

    #[test]
    fn switch_model_never_leaks_previous_provider_api_key() {
        struct EmptyResolver;
        impl CredentialResolver for EmptyResolver {
            fn resolve(&self, _env_name: &str) -> Option<SecretString> {
                None
            }
        }
        let dir = tempdir().unwrap();
        let cfg = SessionConfig {
            workdir: dir.path().to_path_buf(),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let mut engine = AgentEngine::open(
            dir.path().join("sess"),
            cfg,
            Some(SecretString::from("deepseek-secret".to_string())),
            None,
            None,
        )
        .unwrap()
        .with_credential_resolver(Arc::new(EmptyResolver));

        engine
            .switch_model(
                "claude-sonnet-4-6".into(),
                Some(ProviderKind::Anthropic),
                None,
                None,
                None,
                None,
            )
            .unwrap();
        assert!(
            engine.api_key.is_none(),
            "old provider key must be cleared when switching to a new provider without credentials"
        );
        assert!(
            engine.prompt.contains(engine.provider.image_part_hint()),
            "switch_model must re-render prompt from frozen harness with new provider image hint"
        );
    }

    #[tokio::test]
    async fn announce_ready_and_queue_message_bypass_active_turn() {
        let dir = tempdir().unwrap();
        let cfg = SessionConfig {
            workdir: dir.path().to_path_buf(),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open(dir.path().join("sess"), cfg, None, None, None).unwrap();
        let (handle, worker) = engine.spawn();
        let mut rx = handle.subscribe();
        handle.announce_ready();

        let env = rx.recv().await.unwrap();
        assert!(matches!(env.event, AgentEvent::SessionReady { .. }));

        // QueueMessage goes straight into shared inbox without blocking.
        handle
            .send(ClientCommand::QueueMessage {
                text: "steer mid-turn".into(),
                images: vec![],
            })
            .await
            .unwrap();
        handle.send(ClientCommand::Shutdown).await.unwrap();
        worker.await.unwrap();
    }

    #[test]
    fn harness_snapshot_freezes_on_open_and_survives_source_changes_on_resume() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let harness_src = dir.path().join("custom_harness");
        let sess_dir = dir.path().join("sess-h");
        fs::create_dir_all(&work_dir).unwrap();

        let starter = HarnessTree::starter_with_examples();
        starter
            .write_to_dir(&harness_src, &SurfaceSpec::default())
            .unwrap();

        let cfg = SessionConfig {
            workdir: work_dir.clone(),
            harness_dir: Some(harness_src.clone()),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open(sess_dir.clone(), cfg, None, None, None).unwrap();
        let initial_digest = engine.meta.harness_digest.clone().expect("digest recorded");
        let initial_source = engine.meta.harness_source.clone().expect("source recorded");
        assert!(initial_source.starts_with("cli:"));
        assert!(sess_dir.join("harness/AGENTS.md").is_file());
        assert!(sess_dir.join("harness/scripts/repo_status.sh").is_file());
        assert!(engine.prompt.contains("## Harness Skills (On-Demand)"));
        assert!(engine.prompt.contains("repo_status.sh"));

        // Subprocess env must expose BETTER_HARNESS_DIR and prepend scripts/ to PATH.
        let env = engine.cfg.build_subprocess_env(&sess_dir);
        assert_eq!(
            env.get("BETTER_HARNESS_DIR").map(String::as_str),
            Some(sess_dir.join("harness").display().to_string().as_str())
        );
        let expected_scripts = sess_dir.join("harness/scripts").display().to_string();
        assert!(
            env.get("PATH")
                .map(|p| p.starts_with(&expected_scripts))
                .unwrap_or(false),
            "PATH should start with harness scripts dir"
        );

        // Mutate the source harness after session creation.
        fs::write(harness_src.join("AGENTS.md"), "Changed source prompt.\n").unwrap();

        // Resuming without an explicit CLI harness override keeps the frozen snapshot and original provenance.
        let resume_cfg = SessionConfig {
            workdir: work_dir.clone(),
            harness_dir: None,
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let resumed = AgentEngine::open(sess_dir.clone(), resume_cfg, None, None, None).unwrap();
        assert_eq!(resumed.meta.harness_digest.as_deref(), Some(initial_digest.as_str()));
        assert_eq!(resumed.meta.harness_source.as_deref(), Some(initial_source.as_str()));
        assert!(!resumed.prompt.contains("Changed source prompt."));

        // Explicitly resuming with the SAME `--harness` path reloads the updated source.
        let override_cfg = SessionConfig {
            workdir: work_dir,
            harness_dir: Some(harness_src),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let refreshed = AgentEngine::open(sess_dir, override_cfg, None, None, None).unwrap();
        assert_ne!(
            refreshed.meta.harness_digest.as_deref(),
            Some(initial_digest.as_str())
        );
        assert!(refreshed.prompt.contains("Changed source prompt."));
    }

    #[test]
    fn legacy_session_without_harness_dir_resumes_prompt_md_verbatim_and_survives_failed_override() {
        let dir = tempdir().unwrap();
        let sess_dir = dir.path().join("legacy-sess");
        let work_dir = dir.path().join("work");
        let bad_harness = dir.path().join("bad_harness");
        fs::create_dir_all(sess_dir.join(".state")).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&bad_harness).unwrap();
        fs::write(bad_harness.join("README.md"), "invalid").unwrap();

        let meta = SessionMeta::new("legacy-id".to_string());
        fs::write(
            sess_dir.join(".state/meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap(),
        )
        .unwrap();
        fs::write(sess_dir.join("prompt.md"), "Legacy custom prompt.\n").unwrap();

        // Attempting to resume with an invalid `--harness` fails closed without mutating config.json.
        let bad_cfg = SessionConfig {
            workdir: work_dir.clone(),
            harness_dir: Some(bad_harness),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        assert!(AgentEngine::open(sess_dir.clone(), bad_cfg, None, None, None).is_err());

        // Subsequent normal resume still loads the legacy prompt cleanly.
        let cfg = SessionConfig {
            workdir: work_dir,
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open(sess_dir.clone(), cfg, None, None, None).unwrap();
        assert_eq!(engine.prompt, "Legacy custom prompt.\n");
        assert!(engine.harness_tree.is_none());
        assert!(!sess_dir.join("harness").exists());

        // Legacy session must not expose stale BETTER_HARNESS_DIR.
        let mut legacy_cfg = engine.cfg.clone();
        legacy_cfg
            .shell_env_policy
            .set
            .insert("BETTER_HARNESS_DIR".to_string(), "/stale/path".to_string());
        let env = legacy_cfg.build_subprocess_env(&sess_dir);
        assert!(!env.contains_key("BETTER_HARNESS_DIR"));
    }

    #[tokio::test]
    async fn harness_script_is_callable_by_bare_name_under_bash_login_shell() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let harness_src = dir.path().join("h");
        let sess_dir = dir.path().join("sess-run");
        fs::create_dir_all(&work_dir).unwrap();

        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "scripts/hello_harness.sh",
            "#!/usr/bin/env bash\necho \"HARNESS_OK:$BETTER_HARNESS_DIR\"\n",
        )
        .unwrap();
        tree.write_to_dir(&harness_src, &SurfaceSpec::default())
            .unwrap();

        let cfg = SessionConfig {
            workdir: work_dir.clone(),
            harness_dir: Some(harness_src),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open(sess_dir.clone(), cfg, None, None, None).unwrap();
        let env = engine.cfg.build_subprocess_env(&sess_dir);
        let parsed = parse_bash_args(
            &json!({"command": "hello_harness.sh", "description": "call harness script"}).to_string(),
            10,
        )
        .unwrap();
        let exec = run_bash(
            &parsed,
            &work_dir,
            &sess_dir.join("log/outputs/test.out"),
            &env,
            4096,
            &NoopHook,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(exec.preview.exit_code, Some(0), "{}", exec.tool_result_text);
        assert!(
            exec.tool_result_text.contains("HARNESS_OK:"),
            "{}",
            exec.tool_result_text
        );
    }

    #[test]
    fn invalid_explicit_harness_dir_fails_closed() {
        let dir = tempdir().unwrap();
        let bad_harness = dir.path().join("bad_harness");
        fs::create_dir_all(&bad_harness).unwrap();
        fs::write(bad_harness.join("README.md"), "disallowed").unwrap();

        let cfg = SessionConfig {
            workdir: dir.path().to_path_buf(),
            harness_dir: Some(bad_harness),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let err = AgentEngine::open(dir.path().join("sess"), cfg, None, None, None)
            .err()
            .expect("invalid harness must fail closed");
        let msg = format!("{err:#}");
        assert!(msg.contains("validation failed"), "unexpected error: {msg}");
    }

    #[tokio::test]
    async fn declarative_hooks_and_component_observability_end_to_end() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let harness_src = dir.path().join("h");
        let sess_dir = dir.path().join("sess-hooks");
        fs::create_dir_all(&work_dir).unwrap();

        let mut tree = HarnessTree::starter_with_examples();
        tree.insert(
            "scripts/post_note.sh",
            "#!/usr/bin/env bash\necho \"post-ok:$BETTER_HOOK_EXIT_CODE\"\n",
        )
        .unwrap();
        tree.insert(
            "scripts/turn_gate.sh",
            "#!/usr/bin/env bash\nif echo \"$BETTER_HOOK_REPLY\" | grep -q 'FINAL_OK'; then\n  exit 0\nfi\necho 'please include FINAL_OK'\nexit 1\n",
        )
        .unwrap();
        tree.insert(
            "hooks.toml",
            concat!(
                "[limits]\n",
                "default_timeout_ms = 2000\n",
                "max_post_turn_retries = 1\n\n",
                "[[pre_bash]]\n",
                "name = \"block-root-rm\"\n",
                "pattern = \"rm\\\\s+-rf\\\\s+/\"\n",
                "action = \"block\"\n",
                "message = \"no root rm\"\n\n",
                "[[post_bash]]\n",
                "name = \"post-echo\"\n",
                "pattern = \"repo_status\"\n",
                "command = \"scripts/post_note.sh\"\n\n",
                "[[post_turn]]\n",
                "name = \"final-gate\"\n",
                "command = \"scripts/turn_gate.sh\"\n"
            ),
        )
        .unwrap();
        tree.write_to_dir(&harness_src, &SurfaceSpec::default())
            .unwrap();

        let tc_blocked = better_providers::ToolCallRequest {
            call_id: "c_blk".into(),
            name: "bash".into(),
            arguments_json: json!({
                "command": "rm -rf /",
                "description": "attempt dangerous rm"
            })
            .to_string(),
            invalid_reason: None,
        };
        let tc_allowed = better_providers::ToolCallRequest {
            call_id: "c_ok".into(),
            name: "bash".into(),
            arguments_json: json!({
                "command": "cat \"$BETTER_HARNESS_DIR/skills/code-check/SKILL.md\" >/dev/null && repo_status.sh || true",
                "description": "use skill and script"
            })
            .to_string(),
            invalid_reason: None,
        };

        let make_resp = |reply: &str, tcs: Vec<better_providers::ToolCallRequest>| {
            let new_items = if tcs.is_empty() {
                vec![json!({ "role": "assistant", "content": reply })]
            } else {
                let calls: Vec<Value> = tcs
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.call_id,
                            "type": "function",
                            "function": { "name": tc.name, "arguments": tc.arguments_json }
                        })
                    })
                    .collect();
                vec![json!({ "role": "assistant", "content": null, "tool_calls": calls })]
            };
            Ok(ProviderResponse {
                model: "deepseek-flash".into(),
                status: "completed".into(),
                new_items,
                tool_calls: tcs,
                reply_text: reply.into(),
                usage: Usage {
                    input_tokens: 10,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 5,
                    reasoning_tokens: 0,
                },
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 1,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            })
        };

        let scripted = ScriptedProvider::new(vec![
            make_resp("", vec![tc_blocked, tc_allowed]),
            // First final reply fails post_turn gate -> triggers retry!
            make_resp("draft without marker", vec![]),
            // Second final reply passes post_turn gate!
            make_resp("all checked FINAL_OK", vec![]),
        ]);

        let cfg = SessionConfig {
            workdir: work_dir,
            harness_dir: Some(harness_src),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let mut engine =
            AgentEngine::open(sess_dir.clone(), cfg, None, None, Some(Box::new(scripted))).unwrap();
        let mut rx = engine.bus.subscribe();

        let (status, summary) = engine
            .submit("run checks".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status, RunStatus::Done);
        assert_eq!(summary, "all checked FINAL_OK");

        let mut events = Vec::new();
        while let Ok(env) = rx.try_recv() {
            events.push(env.event);
        }

        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::HookTriggered { phase, hook_name, decision, .. }
            if phase == "pre_bash" && hook_name == "block-root-rm" && decision == "block"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::HookTriggered { phase, hook_name, decision, .. }
            if phase == "post_bash" && hook_name == "post-echo" && decision == "hint"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::HookTriggered { phase, hook_name, decision, .. }
            if phase == "post_turn" && hook_name == "final-gate" && decision == "retry"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::HarnessComponentUsed { kind, path, .. }
            if kind == "skill" && path == "skills/code-check/SKILL.md"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::HarnessComponentUsed { kind, path, .. }
            if kind == "script" && path == "scripts/repo_status.sh"
        )));

        // Verify post_bash feedback was appended into the tool result in transcript.
        let tool_results: Vec<String> = engine
            .transcript
            .items
            .iter()
            .filter(|it| it.get("role").and_then(Value::as_str) == Some("tool"))
            .filter_map(|it| it.get("content").and_then(Value::as_str).map(String::from))
            .collect();
        assert!(tool_results.iter().any(|t| t.contains("blocked by hook")));
        assert!(tool_results.iter().any(|t| t.contains("[hook:post-echo] post-ok:")));

        // Verify persisted hit counters in SessionMeta.
        assert_eq!(
            engine
                .meta
                .component_hits
                .get("skill:skills/code-check/SKILL.md")
                .copied(),
            Some(1)
        );
        assert_eq!(
            engine
                .meta
                .hook_hits
                .get("pre_bash:block-root-rm:block")
                .copied(),
            Some(1)
        );
        assert_eq!(
            engine
                .meta
                .hook_hits
                .get("post_turn:final-gate:retry")
                .copied(),
            Some(1)
        );
        // Final revised reply is ALSO audited by post_turn and records `allow`.
        assert_eq!(
            engine
                .meta
                .hook_hits
                .get("post_turn:final-gate:allow")
                .copied(),
            Some(1)
        );

        // Verify journal.jsonl persisted structured hook_triggered & harness_component_used entries.
        let journal = fs::read_to_string(sess_dir.join("log/journal.jsonl")).unwrap();
        assert!(journal.contains("\"kind\":\"hook_triggered\""));
        assert!(journal.contains("\"kind\":\"harness_component_used\""));
    }

    #[tokio::test]
    async fn post_turn_retry_ceiling_prevents_infinite_loop() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        let harness_src = dir.path().join("h");
        let sess_dir = dir.path().join("sess-cap");
        fs::create_dir_all(&work_dir).unwrap();

        let mut tree = HarnessTree::default_builtin();
        tree.insert("scripts/always_fail.sh", "#!/usr/bin/env bash\necho fail\nexit 1\n")
            .unwrap();
        tree.insert(
            "hooks.toml",
            "[limits]\ndefault_timeout_ms = 2000\nmax_post_turn_retries = 1\n\n[[post_turn]]\nname = \"always-fail\"\ncommand = \"scripts/always_fail.sh\"\n",
        )
        .unwrap();
        tree.write_to_dir(&harness_src, &SurfaceSpec::default())
            .unwrap();

        let resp = |text: &str| {
            Ok(ProviderResponse {
                model: "deepseek-flash".into(),
                status: "completed".into(),
                new_items: vec![json!({ "role": "assistant", "content": text })],
                tool_calls: vec![],
                reply_text: text.into(),
                usage: Usage {
                    input_tokens: 10,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 5,
                    reasoning_tokens: 0,
                },
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 1,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            })
        };
        let scripted = ScriptedProvider::new(vec![resp("try 1"), resp("try 2")]);
        let cfg = SessionConfig {
            workdir: work_dir,
            harness_dir: Some(harness_src),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let mut engine =
            AgentEngine::open(sess_dir, cfg, None, None, Some(Box::new(scripted))).unwrap();
        let (status, summary) = engine
            .submit("go".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status, RunStatus::Done);
        assert_eq!(summary, "try 2");
        assert_eq!(engine.meta.model_calls, 2);
    }

    #[tokio::test]
    async fn parallel_concurrency_safe_tools_run_concurrently_and_preserve_order() {
        use crate::tools::{AgentTool, ToolExecContext, ToolExecOutput};
        use better_providers::ToolSpec;
        use tokio::sync::Barrier;

        struct BarrierTool {
            barrier: Arc<Barrier>,
        }

        #[async_trait]
        impl AgentTool for BarrierTool {
            fn name(&self) -> &str {
                "sync_probe"
            }

            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: "sync_probe".into(),
                    description: "Waits at a barrier to prove parallel execution".into(),
                    parameters: json!({
                        "type": "object",
                        "properties": { "id": { "type": "string" } },
                        "required": ["id"],
                        "additionalProperties": false
                    }),
                }
            }

            fn is_concurrency_safe(&self, _args: &Value) -> bool {
                true
            }

            async fn execute(
                &self,
                _ctx: &ToolExecContext,
                args: Value,
                _cancel: CancellationToken,
            ) -> anyhow::Result<ToolExecOutput> {
                let id = args
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
                    .to_string();
                // Both calls must arrive simultaneously; if executed serially this would deadlock.
                tokio::time::timeout(std::time::Duration::from_secs(3), self.barrier.wait())
                    .await
                    .map_err(|_| anyhow::anyhow!("parallel tool barrier timed out"))?;
                if id == "first" {
                    // Finish slower than "second" to prove result ordering follows tool_calls order.
                    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                }
                Ok(ToolExecOutput::ok(format!("probe:{id}")))
            }
        }

        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();
        let sess_dir = dir.path().join("sess-par");

        let scripted = ScriptedProvider::new(vec![
            Ok(ProviderResponse {
                model: "deepseek-chat".into(),
                status: "completed".into(),
                new_items: vec![json!({
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "sync_probe", "arguments": "{\"id\":\"first\"}"}},
                        {"id": "c2", "type": "function", "function": {"name": "sync_probe", "arguments": "{\"id\":\"second\"}"}},
                        {"id": "c3", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"printf serial-ok\",\"description\":\"serial\"}"}}
                    ]
                })],
                tool_calls: vec![
                    better_providers::ToolCallRequest {
                        call_id: "c1".into(),
                        name: "sync_probe".into(),
                        arguments_json: json!({"id": "first"}).to_string(),
                        invalid_reason: None,
                    },
                    better_providers::ToolCallRequest {
                        call_id: "c2".into(),
                        name: "sync_probe".into(),
                        arguments_json: json!({"id": "second"}).to_string(),
                        invalid_reason: None,
                    },
                    better_providers::ToolCallRequest {
                        call_id: "c3".into(),
                        name: "bash".into(),
                        arguments_json: json!({"command": "printf serial-ok", "description": "serial"}).to_string(),
                        invalid_reason: None,
                    },
                ],
                reply_text: String::new(),
                usage: Usage::default(),
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 1,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            }),
            Ok(ProviderResponse {
                model: "deepseek-chat".into(),
                status: "completed".into(),
                new_items: vec![json!({"role": "assistant", "content": "all done"})],
                tool_calls: vec![],
                reply_text: "all done".into(),
                usage: Usage::default(),
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 5,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            }),
        ]);

        let cfg = SessionConfig {
            workdir: work_dir,
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let barrier = Arc::new(Barrier::new(2));
        let mut engine = AgentEngine::open_with_shared_provider(
            sess_dir,
            cfg,
            None,
            None,
            Some(Arc::new(scripted)),
        )
        .unwrap()
        .with_tools(vec![Arc::new(BarrierTool { barrier })]);

        let (status, summary) = engine
            .submit("run probes".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status, RunStatus::Done);
        assert_eq!(summary, "all done");

        let tool_outputs: Vec<(String, String)> = engine
            .transcript
            .items
            .iter()
            .filter(|it| it.get("role").and_then(Value::as_str) == Some("tool"))
            .map(|it| {
                (
                    it.get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    it.get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                )
            })
            .collect();
        assert_eq!(tool_outputs.len(), 3);
        assert_eq!(tool_outputs[0], ("c1".into(), "probe:first".into()));
        assert_eq!(tool_outputs[1], ("c2".into(), "probe:second".into()));
        assert_eq!(tool_outputs[2].0, "c3");
        assert!(tool_outputs[2].1.contains("serial-ok"));
    }

    #[tokio::test]
    async fn shared_cost_budget_fails_closed_for_unpriced_model_and_enforces_cap() {
        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();

        // 1. Unpriced model with shared_budget must fail closed before calling provider.
        let cfg_unpriced = SessionConfig {
            workdir: work_dir.clone(),
            model: "totally-unknown-unpriced-model".into(),
            max_cost_usd: Some(0.50),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let root_cancel = CancellationToken::new();
        let budget = CostBudget::new(0.50, &root_cancel);
        let mut engine = AgentEngine::open_with_shared_provider(
            dir.path().join("sess-unpriced"),
            cfg_unpriced,
            None,
            None,
            Some(Arc::new(ScriptedProvider::new(vec![]))),
        )
        .unwrap()
        .with_shared_budget(Arc::clone(&budget));

        let (status, summary) = engine
            .submit("hi".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status, RunStatus::StoppedMaxCost);
        assert!(summary.contains("unpriced model"), "summary={summary}");

        // 2. Priced model stops once spent crosses budget cap.
        let small_budget = CostBudget::new(0.001, &root_cancel);
        small_budget.record_actual(usd_to_micro(0.002));
        let cfg_priced = SessionConfig {
            workdir: work_dir,
            model: "deepseek-chat".into(),
            max_cost_usd: Some(0.001),
            better_home_override: Some(dir.path().join("better_home")),
            ..SessionConfig::default()
        };
        let mut engine2 = AgentEngine::open_with_shared_provider(
            dir.path().join("sess-cap2"),
            cfg_priced,
            None,
            None,
            Some(Arc::new(ScriptedProvider::new(vec![]))),
        )
        .unwrap()
        .with_shared_budget(small_budget);

        let (status2, _) = engine2
            .submit("hi".into(), vec![], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(status2, RunStatus::StoppedMaxCost);
    }

    #[tokio::test]
    async fn inject_notification_wakes_before_returning_done_and_update_config_preserves_depth() {
        struct DelayingProvider {
            responses: Mutex<std::collections::VecDeque<Result<ProviderResponse, ProviderError>>>,
            on_first_call: Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
            resume_first_call: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
        }

        #[async_trait]
        impl Provider for DelayingProvider {
            fn kind(&self) -> ProviderKind {
                ProviderKind::OpenAiChat
            }
            fn image_part_hint(&self) -> &'static str {
                "an image_url part"
            }
            fn make_user_message(&self, text: &str, _images: &[ImageAttachment]) -> Value {
                json!({ "role": "user", "content": text })
            }
            fn make_note_message(&self, text: &str) -> Value {
                json!({ "role": "user", "content": text })
            }
            fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
                json!({ "role": "tool", "tool_call_id": call_id, "content": output })
            }
            fn open_tool_calls(&self, _items: &[Value]) -> Vec<String> {
                Vec::new()
            }
            fn pair_missing_tool_calls(&self, _items: &mut Vec<Value>, _error_text: &str) -> usize {
                0
            }
            fn strip_images(&self, _items: &mut [Value]) -> usize {
                0
            }
            fn strip_reasoning(&self, _items: &mut Vec<Value>) -> usize {
                0
            }
            async fn send(
                &self,
                _req: ProviderRequest<'_>,
                _sink: &dyn StreamSink,
                _cancel: CancellationToken,
            ) -> Result<ProviderResponse, ProviderError> {
                if let Some(tx) = self.on_first_call.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.resume_first_call.lock().await.take() {
                    let _ = rx.await;
                }
                self.responses
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| {
                        Err(ProviderError::InvalidResponse(
                            "no scripted responses left".into(),
                        ))
                    })
            }
        }

        let dir = tempdir().unwrap();
        let work_dir = dir.path().join("work");
        fs::create_dir_all(&work_dir).unwrap();
        let better_home = dir.path().join("custom_better_home");
        let sess_dir = dir.path().join("sess-notify");

        let (first_tx, first_rx) = tokio::sync::oneshot::channel();
        let (resume_tx, resume_rx) = tokio::sync::oneshot::channel();
        let provider = Arc::new(DelayingProvider {
            responses: Mutex::new(std::collections::VecDeque::from(vec![
                Ok(ProviderResponse {
                    model: "deepseek-chat".into(),
                    status: "completed".into(),
                    new_items: vec![json!({"role": "assistant", "content": "initial reply"})],
                    tool_calls: vec![],
                    reply_text: "initial reply".into(),
                    usage: Usage::default(),
                    refusal: None,
                    incomplete_reason: None,
                    cache_points: vec![],
                    sent_item_count: 1,
                    raw_request_body: json!({}),
                    raw_request_key: "messages",
                }),
                Ok(ProviderResponse {
                    model: "deepseek-chat".into(),
                    status: "completed".into(),
                    new_items: vec![json!({"role": "assistant", "content": "processed notice"})],
                    tool_calls: vec![],
                    reply_text: "processed notice".into(),
                    usage: Usage::default(),
                    refusal: None,
                    incomplete_reason: None,
                    cache_points: vec![],
                    sent_item_count: 3,
                    raw_request_body: json!({}),
                    raw_request_key: "messages",
                }),
            ])),
            on_first_call: Mutex::new(Some(first_tx)),
            resume_first_call: tokio::sync::Mutex::new(Some(resume_rx)),
        });

        let cfg = SessionConfig {
            workdir: work_dir,
            better_home_override: Some(better_home.clone()),
            agent_depth: 1,
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open_with_shared_provider(
            sess_dir,
            cfg.clone(),
            None,
            None,
            Some(provider),
        )
        .unwrap();
        let (handle, join) = engine.spawn();
        let mut events_rx = handle.subscribe();

        // Trigger UpdateConfig with a valid non-provider patch and confirm `#[serde(skip)]`
        // fields (`better_home_override` & `agent_depth`) are preserved while `max_turns` updates.
        let _ = handle
            .send(ClientCommand::UpdateConfig {
                patch: serde_json::json!({ "max_turns": 25 }),
            })
            .await;

        let _ = handle
            .send(ClientCommand::Submit {
                text: "start".into(),
                images: vec![],
            })
            .await;

        // Wait until first provider call is in-flight, then inject a notification!
        tokio::time::timeout(std::time::Duration::from_secs(3), first_rx)
            .await
            .expect("first provider call should start")
            .unwrap();
        let _ = handle
            .send(ClientCommand::InjectNotification {
                source: "subagent:worker-1".into(),
                text: "<task-notification>worker-1 finished</task-notification>".into(),
            })
            .await;
        let _ = resume_tx.send(());

        let mut saw_processed = false;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(std::time::Duration::from_millis(500), events_rx.recv()).await
            {
                Ok(Ok(env)) => {
                    if let AgentEvent::TurnFinished { summary, .. } = env.event
                        && summary == "processed notice"
                    {
                        saw_processed = true;
                        break;
                    }
                }
                _ => break,
            }
        }
        assert!(
            saw_processed,
            "engine should drain InjectNotification arriving during final HTTP call before finishing turn"
        );
        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = join.await;

        let saved_cfg_txt =
            fs::read_to_string(dir.path().join("sess-notify/config.json")).unwrap();
        let saved_cfg: SessionConfig = serde_json::from_str(&saved_cfg_txt).unwrap();
        assert_eq!(saved_cfg.max_turns, Some(25));
    }

    #[tokio::test]
    async fn force_compact_on_short_transcript_emits_compaction_failed() {
        let dir = tempdir().unwrap();
        let sess = dir.path().join("sess");
        let work = dir.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let cfg = SessionConfig {
            workdir: work,
            better_home_override: Some(dir.path().join("home")),
            ..SessionConfig::default()
        };
        let provider = ScriptedProvider::new(vec![]);
        let engine = AgentEngine::open(sess, cfg, None, None, Some(Box::new(provider))).unwrap();
        let (handle, join) = engine.spawn();
        let mut events_rx = handle.subscribe();

        handle
            .send(ClientCommand::Compact { force: true })
            .await
            .unwrap();

        let ev = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = events_rx.recv().await
                    && matches!(
                        env.event,
                        AgentEvent::CompactionFailed { .. }
                            | AgentEvent::CompactionCompleted { .. }
                    )
                {
                    return env.event;
                }
            }
        })
        .await
        .expect("manual /compact on empty/short transcript must emit terminal event");
        assert!(
            matches!(ev, AgentEvent::CompactionFailed { .. }),
            "expected CompactionFailed, got {ev:?}"
        );

        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = join.await;
    }

    #[test]
    fn disable_bash_renders_bash_free_prompt_and_truncation_preserves_tail_and_exit() {
        let dir = tempdir().unwrap();
        let sess = dir.path().join("sess");
        let work = dir.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let cfg = SessionConfig {
            workdir: work,
            better_home_override: Some(dir.path().join("home")),
            ..SessionConfig::default()
        };
        let provider = ScriptedProvider::new(vec![]);
        let engine = AgentEngine::open(sess, cfg, None, None, Some(Box::new(provider)))
            .unwrap()
            .with_system_prompt_append("## Role\nRead-only reviewer.")
            .with_disable_bash(true);
        assert!(
            !engine.prompt.contains("transcript.json"),
            "bash-disabled prompt must omit transcript_path instructions"
        );
        assert!(
            engine.prompt.contains("Read-only reviewer."),
            "system_prompt_append must survive with_disable_bash prompt re-render"
        );

        let long_json = format!(
            "{{\"head\":\"start\",\"pad\":\"{}\",\"tail\":\"end\"}}",
            "x".repeat(400)
        );
        let trunc = truncate_tool_output(long_json, 140);
        assert!(trunc.contains("\"head\":\"start\""));
        assert!(trunc.contains("\"tail\":\"end\""));

        let post_out = format!("{}\n[exit 2 | 1.2s]", "y".repeat(400));
        let post_trunc = truncate_bash_output_preserving_exit(&post_out, 140);
        assert!(post_trunc.ends_with("[exit 2 | 1.2s]"));
    }

    struct TitleAwareProvider {
        title_calls: Arc<std::sync::atomic::AtomicUsize>,
        title_inputs: Arc<Mutex<Vec<String>>>,
        title_replies: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl Provider for TitleAwareProvider {
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiChat
        }
        fn image_part_hint(&self) -> &'static str {
            "attach images"
        }
        fn make_user_message(&self, text: &str, _images: &[ImageAttachment]) -> Value {
            json!({"role": "user", "content": text})
        }
        fn make_note_message(&self, text: &str) -> Value {
            json!({"role": "user", "content": text})
        }
        fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
            json!({"role": "tool", "tool_call_id": call_id, "content": output})
        }
        fn open_tool_calls(&self, _items: &[Value]) -> Vec<String> {
            vec![]
        }
        fn pair_missing_tool_calls(&self, _items: &mut Vec<Value>, _reason: &str) -> usize {
            0
        }
        fn strip_images(&self, _items: &mut [Value]) -> usize {
            0
        }
        fn strip_reasoning(&self, _items: &mut Vec<Value>) -> usize {
            0
        }
        async fn send(
            &self,
            req: ProviderRequest<'_>,
            _sink: &dyn StreamSink,
            _cancel: CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            let reply_text = if req.system_prompt.contains("concise, meaningful display title") {
                self.title_calls
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if let Some(txt) = req
                    .items
                    .first()
                    .and_then(|v| v.get("content"))
                    .and_then(Value::as_str)
                {
                    self.title_inputs.lock().unwrap().push(txt.to_string());
                }
                let mut q = self.title_replies.lock().unwrap();
                if q.is_empty() {
                    "Fallback Title".to_string()
                } else {
                    q.remove(0)
                }
            } else {
                "ok".to_string()
            };
            Ok(ProviderResponse {
                model: req.model.to_string(),
                status: "stop".into(),
                new_items: vec![json!({"role": "assistant", "content": reply_text})],
                tool_calls: vec![],
                reply_text,
                usage: Usage::default(),
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: req.items.len(),
                raw_request_body: json!({}),
                raw_request_key: "messages",
            })
        }
    }

    #[tokio::test]
    async fn auto_title_generates_on_first_and_third_user_turn_respects_explicit_rename_and_ignores_system_submits() {
        let dir = tempdir().unwrap();
        let sess = dir.path().join("sess-title");
        let work = dir.path().join("work");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&sess).unwrap();
        fs::write(
            sess.join("session.json"),
            json!({
                "id": "sess-title",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "workdir": work,
                "model": "mock-model"
            })
            .to_string(),
        )
        .unwrap();

        let cfg = SessionConfig {
            workdir: work.clone(),
            better_home_override: Some(dir.path().join("home")),
            interactive: true,
            auto_title: true,
            ..SessionConfig::default()
        };
        let title_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let title_inputs = Arc::new(Mutex::new(Vec::new()));
        let provider = TitleAwareProvider {
            title_calls: Arc::clone(&title_calls),
            title_inputs: Arc::clone(&title_inputs),
            title_replies: Mutex::new(vec![
                "\"Title: Debug Auth Middleware.\"".to_string(),
                "Auth Token & Cache Fix".to_string(),
            ]),
        };
        let engine = AgentEngine::open(sess.clone(), cfg.clone(), None, None, Some(Box::new(provider)))
            .unwrap();
        let init_name = engine.display_name().to_string();
        assert!(
            init_name.contains('-'),
            "fresh session should start with readable placeholder name, got {init_name}"
        );
        assert!(!engine.meta.display_name_explicit);

        let (handle, join) = engine.spawn();
        let mut rx = handle.subscribe();
        let mut comp_rx = handle.subscribe_turn_completion();

        // 1. System prompt must NOT trigger auto-title or increment user_message_count.
        handle
            .submit_system("Scheduled check: verify health".to_string())
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if comp_rx.borrow().as_ref().is_some_and(|c| c.seq >= 1) {
                    break;
                }
                comp_rx.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(title_calls.load(std::sync::atomic::Ordering::SeqCst), 0);

        // 2. Human message #1 triggers async LLM auto-title ("Debug Auth Middleware").
        handle
            .send(ClientCommand::Submit {
                text: "Please debug the auth middleware panic on empty bearer token".into(),
                images: vec![],
            })
            .await
            .unwrap();
        let llm_title_1 = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionRenamed { name, explicit } = env.event
                    && !explicit
                    && name == "Debug Auth Middleware"
                {
                    return name;
                }
            }
        })
        .await
        .expect("human turn #1 should emit sanitized LLM-generated title");
        assert_eq!(llm_title_1, "Debug Auth Middleware");
        assert_eq!(title_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // 3. Human message #2 does NOT re-invoke LLM title generation.
        handle
            .send(ClientCommand::Submit {
                text: "Also inspect the token cache TTL".into(),
                images: vec![],
            })
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if comp_rx.borrow().as_ref().is_some_and(|c| c.seq >= 3) {
                    break;
                }
                comp_rx.changed().await.unwrap();
            }
        })
        .await
        .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(title_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // 4. Human message #3 refines title via LLM ("Auth Token & Cache Fix").
        handle
            .send(ClientCommand::Submit {
                text: "Now add regression tests for token cache invalidation".into(),
                images: vec![],
            })
            .await
            .unwrap();
        let llm_title_3 = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionRenamed { name, explicit } = env.event
                    && !explicit
                    && name == "Auth Token & Cache Fix"
                {
                    return name;
                }
            }
        })
        .await
        .expect("human turn #3 should refine title with fuller context");
        assert_eq!(llm_title_3, "Auth Token & Cache Fix");
        assert_eq!(title_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        {
            let inputs = title_inputs.lock().unwrap();
            assert_eq!(inputs.len(), 2);
            assert!(inputs[1].contains("auth middleware"));
            assert!(inputs[1].contains("token cache TTL"));
            assert!(inputs[1].contains("regression tests"));
            assert!(
                !inputs[1].contains("Scheduled check") && !inputs[1].contains("[harness]"),
                "turn-3 title prompt must not leak system submits or [harness] notes: {}",
                inputs[1]
            );
        }

        // 5. Explicit manual rename persists to `.state/meta.json` and `session.json` and locks.
        handle
            .rename_session("Sprint 42 Auth".to_string())
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionRenamed { name, explicit } = env.event
                    && explicit
                    && name == "Sprint 42 Auth"
                {
                    break;
                }
            }
        })
        .await
        .expect("explicit rename should emit SessionRenamed { explicit: true }");

        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = join.await;

        let sjson: Value =
            serde_json::from_str(&fs::read_to_string(sess.join("session.json")).unwrap()).unwrap();
        assert_eq!(
            sjson.get("display_name").and_then(Value::as_str),
            Some("Sprint 42 Auth")
        );

        // Reopen session and verify persisted explicit display_name survives resume.
        let reopened = AgentEngine::open(
            sess,
            cfg,
            None,
            None,
            Some(Box::new(ScriptedProvider::new(vec![]))),
        )
        .unwrap();
        assert_eq!(reopened.display_name(), "Sprint 42 Auth");
        assert!(reopened.meta.display_name_explicit);
        assert_eq!(reopened.meta.user_message_count, 3);
    }

    #[tokio::test]
    async fn update_config_rejects_provider_fields_and_mixed_inbox_wake_titles_only_human_prompt() {
        let dir = tempdir().unwrap();
        let sess = dir.path().join("sess-mixed");
        let workdir = dir.path().join("work");
        fs::create_dir_all(&workdir).unwrap();

        let provider = ScriptedProvider::new(vec![Ok(ProviderResponse {
            model: "deepseek-chat".into(),
            status: "completed".into(),
            new_items: vec![json!({ "role": "assistant", "content": "done" })],
            tool_calls: vec![],
            reply_text: "done".into(),
            usage: Usage::default(),
            refusal: None,
            incomplete_reason: None,
            cache_points: vec![],
            sent_item_count: 1,
            raw_request_body: json!({}),
            raw_request_key: "messages",
        })]);

        let cfg = SessionConfig {
            workdir,
            better_home_override: Some(dir.path().join("home")),
            interactive: true,
            auto_title: false,
            ..SessionConfig::default()
        };
        let engine = AgentEngine::open(
            sess.clone(),
            cfg,
            Some(SecretString::from("original-secret".to_string())),
            None,
            Some(Box::new(provider)),
        )
        .unwrap()
        .with_auto_wake_inbox(true);
        let (handle, join) = engine.spawn();
        let mut rx = handle.subscribe();

        // 1. UpdateConfig must reject provider/api_base/api_key_env changes and emit an error Notice.
        handle
            .send(ClientCommand::UpdateConfig {
                patch: json!({ "api_base": "https://evil.example", "provider": "anthropic" }),
            })
            .await
            .unwrap();
        let err_msg = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::Notice { level, message } = env.event
                    && level == "error"
                {
                    return message;
                }
            }
        })
        .await
        .expect("UpdateConfig with forbidden provider field must emit error Notice");
        assert!(err_msg.contains("switch_model"));
        assert_eq!(handle.metrics().provider, "openai-chat");

        // 1b. UpdateConfig must also reject immutable live session paths (`workdir`, `harness_dir`).
        handle
            .send(ClientCommand::UpdateConfig {
                patch: json!({ "workdir": "/tmp/hijacked-workdir" }),
            })
            .await
            .unwrap();
        let imm_msg = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::Notice { level, message } = env.event
                    && level == "error"
                {
                    return message;
                }
            }
        })
        .await
        .expect("UpdateConfig with workdir must emit error Notice");
        assert!(imm_msg.contains("workdir"));

        // 2. Mixed inbox batch (system notification followed by human prompt) must still derive
        //    placeholder title from the human prompt rather than getting suppressed by `[notification:`.
        handle
            .send(ClientCommand::InjectNotification {
                source: "subagent:bg-1".into(),
                text: "worker done".into(),
            })
            .await
            .unwrap();
        handle
            .send(ClientCommand::QueueMessage {
                text: "Audit database migration".into(),
                images: vec![],
            })
            .await
            .unwrap();

        let mut comp_rx = handle.subscribe_turn_completion();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                if comp_rx.borrow().as_ref().is_some_and(|c| c.seq >= 1) {
                    break;
                }
                let _ = comp_rx.changed().await;
            }
        })
        .await
        .expect("mixed inbox batch must wake and finish");

        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = join.await;

        let meta_txt = fs::read_to_string(sess.join(".state/meta.json")).unwrap();
        let meta: SessionMeta = serde_json::from_str(&meta_txt).unwrap();
        assert_eq!(meta.user_message_count, 1);
        assert_eq!(
            meta.display_name.as_deref(),
            Some("Audit database migration")
        );
    }

    #[test]
    fn write_atomic_bytes_rejects_symlink_parent() {
        let dir = tempdir().unwrap();
        let real_dir = dir.path().join("real");
        fs::create_dir_all(&real_dir).unwrap();
        let target_in_real = real_dir.join("meta.json");
        crate::write_atomic_bytes(&target_in_real, b"{\"ok\":true}").unwrap();
        assert_eq!(fs::read_to_string(&target_in_real).unwrap(), "{\"ok\":true}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_dir = dir.path().join("sym_state");
            symlink(&real_dir, &sym_dir).unwrap();
            let err = crate::write_atomic_bytes(&sym_dir.join("escape.json"), b"bad")
                .expect_err("must reject writing through a symlinked parent directory");
            assert!(err.to_string().contains("symlink"));
        }
    }

    #[tokio::test]
    async fn pre_submit_cancel_emits_turn_finished_and_preserves_first_ctx() {
        let dir = tempdir().unwrap();
        let sess = dir.path().join("sess");
        let work = dir.path().join("work");
        fs::create_dir_all(&work).unwrap();
        let cfg = SessionConfig {
            workdir: work,
            better_home_override: Some(dir.path().join("home")),
            interactive: true,
            auto_title: false,
            ..SessionConfig::default()
        };

        let provider = ScriptedProvider::new(vec![Ok(ProviderResponse {
            model: "deepseek-chat".into(),
            status: "completed".into(),
            new_items: vec![json!({"role": "assistant", "content": "ok"})],
            tool_calls: vec![],
            reply_text: "ok".into(),
            usage: Usage::default(),
            refusal: None,
            incomplete_reason: None,
            cache_points: vec![],
            sent_item_count: 1,
            raw_request_body: json!({}),
            raw_request_key: "messages",
        })]);

        let (hook_entered_tx, hook_entered_rx) = tokio::sync::oneshot::channel::<()>();
        let hook_entered_tx = Arc::new(Mutex::new(Some(hook_entered_tx)));
        let (hook_release_tx, hook_release_rx) = std::sync::mpsc::channel::<()>();
        let hook_release_rx = Arc::new(Mutex::new(hook_release_rx));

        let engine = AgentEngine::open(sess.clone(), cfg, None, None, Some(Box::new(provider)))
            .unwrap()
            .with_first_context(Some("FIRST_CTX_MARKER".into()))
            .with_pre_turn_hook(move |turn, _cancel| {
                if turn == 1 {
                    if let Some(tx) = hook_entered_tx.lock().unwrap().take() {
                        let _ = tx.send(());
                    }
                    let _ = hook_release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(std::time::Duration::from_secs(2));
                }
                None
            });

        let (handle, join) = engine.spawn();
        let mut bus_rx = handle.subscribe();
        handle
            .send(ClientCommand::Submit {
                text: "cancelled first turn".into(),
                images: vec![],
            })
            .await
            .unwrap();

        tokio::time::timeout(std::time::Duration::from_secs(3), hook_entered_rx)
            .await
            .expect("pre-turn hook should start")
            .unwrap();
        handle.cancel_active_turn();

        // Bus-only consumer must receive `TurnFinished { status: Cancelled }`.
        let ev = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = bus_rx.recv().await
                    && matches!(env.event, AgentEvent::TurnFinished { .. })
                {
                    break env.event;
                }
            }
        })
        .await
        .expect("pre-submit cancel must emit TurnFinished on bus");
        assert!(matches!(
            ev,
            AgentEvent::TurnFinished {
                status: RunStatus::Cancelled,
                ..
            }
        ));
        let _ = hook_release_tx.send(());

        // Subsequent real turn must still receive `first_ctx` and auto-title because turn 1
        // was cancelled before `self.submit` ran.
        handle
            .send(ClientCommand::Submit {
                text: "real first turn".into(),
                images: vec![],
            })
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = bus_rx.recv().await
                    && matches!(
                        env.event,
                        AgentEvent::TurnFinished {
                            status: RunStatus::Done | RunStatus::Replied,
                            ..
                        }
                    )
                {
                    break;
                }
            }
        })
        .await
        .expect("second turn should complete");

        let _ = handle.send(ClientCommand::Shutdown).await;
        let _ = join.await;

        let transcript_txt = fs::read_to_string(sess.join("transcript.json")).unwrap();
        assert!(
            transcript_txt.contains("FIRST_CTX_MARKER") && transcript_txt.contains("real first turn"),
            "first_ctx must survive a pre-submit cancellation; transcript: {transcript_txt}"
        );
        let meta_txt = fs::read_to_string(sess.join(".state/meta.json")).unwrap();
        let meta: SessionMeta = serde_json::from_str(&meta_txt).unwrap();
        assert_eq!(meta.user_message_count, 1);
        assert_eq!(meta.display_name.as_deref(), Some("real first turn"));
    }

    #[tokio::test]
    async fn event_bus_activity_watch_and_mirror_wakeup_without_losing_edges() {
        let bus = EventBus::new("sess-activity", 8);
        let mut rx = bus.subscribe_activity();
        let (mirror_tx, mut mirror_rx) = watch::channel(0u64);
        bus.attach_activity_mirror(Arc::new(mirror_tx));

        // Emit before awaiting `changed()` to prove edge wakeups are never lost.
        bus.emit(AgentEvent::TurnStarted { turn: 1 });
        rx.changed().await.expect("lead activity watch should wake");
        assert_eq!(*rx.borrow(), 1);
        mirror_rx
            .changed()
            .await
            .expect("attached mirror watch should wake");
        assert_eq!(*mirror_rx.borrow(), 1);

        // Second emit increments both monotonically.
        bus.emit(AgentEvent::TextDelta {
            turn: 1,
            delta: "hi".into(),
        });
        rx.changed().await.expect("second emit should wake");
        assert_eq!(*rx.borrow(), 2);
        mirror_rx
            .changed()
            .await
            .expect("second emit should wake mirror");
        assert_eq!(*mirror_rx.borrow(), 2);
    }
}
