//! Unified session-level runtime handle (`SessionHandle`) and background supervisor
//! (`spawn_session_supervisor`) shared by TUI, inline REPL, `--stdio-protocol`, and future
//! remote frontends.
//!
//! Responsibilities owned here (never duplicated in frontends):
//! - `/skill` reference expansion and per-turn git `Snapshots` capture / `/undo`
//! - `/goal` state machine, token-delta billing, and autonomous continuation / budget wrap-up
//! - `/loop` scheduling, initial-run `mark_fired`, and 1s idle due-task execution
//! - `/trust` workdir persistence, durable cron activation, and `first_ctx` / `AddContext` sync
//! - `TeamRuntime::sync_parent_model` and `IpcServer` `PeerDescriptor.model` synchronization
//! - Subagent messaging/stopping, cross-session peer messaging, and `QuerySessionState` snapshots
//! - Decoupled `SessionAttentionCoordinator` lifecycle tracking and reconciliation

use anyhow::{Context, Result};
use better_core::{AgentHandle, SessionMetrics, TurnCompletion, load_replay_messages};
use better_protocol::{AgentEvent, ClientCommand, EventEnvelope, ImageAttachment, RunStatus};
use better_providers::ProviderKind;
use better_session::{
    CronStore, GoalCommand, GoalCommandOutcome, GoalStatus, GoalSteeringAction, GoalStore,
    LoopCommandOutcome, SecretRedactor, SessionStore, SkillCatalog, SnapshotRecord, Snapshots,
    execute_goal_command, execute_loop_command, parse_goal_command, sanitize_terminal_compact,
    truncate_display_width,
};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::sync::{Mutex as AsyncMutex, broadcast, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::attention::{
    AttentionNotification, AttentionTransition, SessionAttentionCoordinator,
    sample_session_work_state,
};
use crate::ipc::{IpcClient, IpcPeerUpdater};
use crate::runtime::{LEADER_AGENT_NAME, ManageAction, TeamRuntime};
use crate::storage::MailboxKind;

const DEFAULT_REPLAY_MESSAGES: usize = 20;
const DEFAULT_REPLAY_IMAGES_PER_MSG: usize = 4;

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn compact_preview(raw: &str, max_width: usize) -> String {
    truncate_display_width(&sanitize_terminal_compact(raw), max_width)
}

struct PreemptGuard<'a>(&'a AtomicUsize);

impl<'a> PreemptGuard<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for PreemptGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct SupervisorState {
    user_typing: AtomicBool,
    shutting_down: AtomicBool,
    goal_op_lock: AsyncMutex<()>,
    pending_goal_preempts: AtomicUsize,
    goal_skip_next_continuation: AtomicBool,
    goal_last_meter_tokens: AtomicU64,
    last_completed_seq: AtomicU64,
    goal_min_completion_seq: AtomicU64,
    goal_epoch: AtomicU64,
    cancel_epoch: AtomicU64,
    last_emitted_loop_count: AtomicUsize,
    turn_evaluated_tx: watch::Sender<(u64, bool)>,
    pending_initial_loop_ids: StdMutex<VecDeque<(String, u64)>>,
}

impl SupervisorState {
    fn new(initial_tokens: u64, initial_completed_seq: u64, initial_loop_count: usize) -> Self {
        let (turn_evaluated_tx, _) = watch::channel((initial_completed_seq, false));
        Self {
            user_typing: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            goal_op_lock: AsyncMutex::new(()),
            pending_goal_preempts: AtomicUsize::new(0),
            goal_skip_next_continuation: AtomicBool::new(false),
            goal_last_meter_tokens: AtomicU64::new(initial_tokens),
            last_completed_seq: AtomicU64::new(initial_completed_seq),
            goal_min_completion_seq: AtomicU64::new(0),
            goal_epoch: AtomicU64::new(0),
            cancel_epoch: AtomicU64::new(0),
            last_emitted_loop_count: AtomicUsize::new(initial_loop_count),
            turn_evaluated_tx,
            pending_initial_loop_ids: StdMutex::new(VecDeque::new()),
        }
    }

    fn take_token_delta(&self, current_total: u64) -> u64 {
        loop {
            let prev = self.goal_last_meter_tokens.load(Ordering::Acquire);
            if current_total <= prev {
                return 0;
            }
            if self
                .goal_last_meter_tokens
                .compare_exchange(prev, current_total, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return current_total - prev;
            }
        }
    }

    fn rebaseline_tokens(&self, current_total: u64) {
        self.goal_last_meter_tokens
            .store(current_total, Ordering::Release);
    }

    fn push_pending_loop(&self, task_id: String, min_seq: u64) {
        if let Ok(mut q) = self.pending_initial_loop_ids.lock() {
            q.push_back((task_id, min_seq));
        }
    }

    fn set_pending_loop_seq(&self, task_id: &str, min_seq: u64) {
        if let Ok(mut q) = self.pending_initial_loop_ids.lock() {
            for (id, seq) in q.iter_mut() {
                if id == task_id {
                    *seq = min_seq;
                }
            }
        }
    }

    fn has_any_pending_loop(&self) -> bool {
        self.pending_initial_loop_ids
            .lock()
            .map(|q| !q.is_empty())
            .unwrap_or(false)
    }

    fn pop_due_initial_loops(&self, completed_seq: u64) -> Vec<String> {
        let Ok(mut q) = self.pending_initial_loop_ids.lock() else {
            return Vec::new();
        };
        let mut due = Vec::new();
        while let Some((_, min_seq)) = q.front() {
            if *min_seq <= completed_seq {
                if let Some((id, _)) = q.pop_front() {
                    due.push(id);
                }
            } else {
                break;
            }
        }
        due
    }

    fn remove_pending_loop(&self, task_id: &str) {
        if let Ok(mut q) = self.pending_initial_loop_ids.lock() {
            q.retain(|(id, _)| id != task_id);
        }
    }

    fn clear_pending_loops(&self) {
        if let Ok(mut q) = self.pending_initial_loop_ids.lock() {
            q.clear();
        }
    }
}

/// Construction parameters for [`SessionHandle`].
pub struct SessionHandleConfig {
    pub agent: AgentHandle,
    pub team_runtime: Arc<TeamRuntime>,
    pub attention: Arc<SessionAttentionCoordinator>,
    pub goal_store: Option<Arc<GoalStore>>,
    pub cron_store: Option<Arc<CronStore>>,
    pub snapshots: Arc<Snapshots>,
    pub skill_catalog: Arc<SkillCatalog>,
    pub store_home: PathBuf,
    pub session_dir: PathBuf,
    pub workdir: PathBuf,
    pub ipc_client: Arc<IpcClient>,
    pub redactor: SecretRedactor,
}

/// Transport-agnostic handle to a full Better session runtime.
///
/// Frontends (TUI, inline REPL, `--stdio-protocol`, or future remote clients) send standardized
/// `ClientCommand` messages through `SessionHandle::send` and consume `AgentEvent` updates from
/// `subscribe()`, without re-implementing orchestration, `/goal`, `/loop`, `/undo`, `/trust`,
/// `/skill` expansion, or model synchronization.
#[derive(Clone)]
pub struct SessionHandle {
    agent: AgentHandle,
    team_runtime: Arc<TeamRuntime>,
    attention: Arc<SessionAttentionCoordinator>,
    goal_store: Option<Arc<GoalStore>>,
    cron_store: Option<Arc<CronStore>>,
    snapshots: Arc<Snapshots>,
    skill_catalog: Arc<SkillCatalog>,
    store_home: PathBuf,
    session_dir: PathBuf,
    workdir: PathBuf,
    ipc_client: Arc<IpcClient>,
    _boot_redactor: SecretRedactor,
    state: Arc<SupervisorState>,
}

impl SessionHandle {
    pub fn new(cfg: SessionHandleConfig) -> Self {
        let initial_tokens = cfg.agent.total_tokens();
        let initial_seq = cfg
            .agent
            .subscribe_turn_completion()
            .borrow()
            .as_ref()
            .map_or(0, |c| c.seq);
        let initial_loop_count = cfg.cron_store.as_ref().map_or(0, |c| c.active_count());
        Self {
            agent: cfg.agent,
            team_runtime: cfg.team_runtime,
            attention: cfg.attention,
            goal_store: cfg.goal_store,
            cron_store: cfg.cron_store,
            snapshots: cfg.snapshots,
            skill_catalog: cfg.skill_catalog,
            store_home: cfg.store_home,
            session_dir: cfg.session_dir,
            workdir: cfg.workdir,
            ipc_client: cfg.ipc_client,
            _boot_redactor: cfg.redactor,
            state: Arc::new(SupervisorState::new(
                initial_tokens,
                initial_seq,
                initial_loop_count,
            )),
        }
    }

    pub fn session_id(&self) -> &str {
        self.agent.session_id()
    }

    pub fn agent_handle(&self) -> &AgentHandle {
        &self.agent
    }

    pub fn team_runtime(&self) -> &Arc<TeamRuntime> {
        &self.team_runtime
    }

    pub fn attention(&self) -> &Arc<SessionAttentionCoordinator> {
        &self.attention
    }

    pub fn goal_store(&self) -> Option<&Arc<GoalStore>> {
        self.goal_store.as_ref()
    }

    pub fn cron_store(&self) -> Option<&Arc<CronStore>> {
        self.cron_store.as_ref()
    }

    pub fn snapshots(&self) -> &Arc<Snapshots> {
        &self.snapshots
    }

    pub fn skill_catalog(&self) -> &Arc<SkillCatalog> {
        &self.skill_catalog
    }

    pub fn subscribe(&self) -> broadcast::Receiver<EventEnvelope> {
        self.agent.subscribe()
    }

    pub fn announce_ready(&self) {
        self.agent.announce_ready();
    }

    pub fn is_busy(&self) -> bool {
        self.agent.is_busy()
    }

    pub fn is_closed(&self) -> bool {
        self.agent.is_closed()
    }

    pub fn has_pending_inbox(&self) -> bool {
        self.agent.has_pending_inbox()
    }

    pub fn total_tokens(&self) -> u64 {
        self.agent.total_tokens()
    }

    pub fn metrics(&self) -> SessionMetrics {
        self.agent.metrics()
    }

    pub fn subscribe_metrics(&self) -> watch::Receiver<SessionMetrics> {
        self.agent.subscribe_metrics()
    }

    pub fn subscribe_turn_completion(&self) -> watch::Receiver<Option<TurnCompletion>> {
        self.agent.subscribe_turn_completion()
    }

    pub fn subscribe_attention(&self) -> watch::Receiver<Option<AttentionNotification>> {
        self.attention.subscribe()
    }

    pub fn set_user_typing(&self, typing: bool) {
        self.state.user_typing.store(typing, Ordering::Release);
    }

    pub fn is_user_typing(&self) -> bool {
        self.state.user_typing.load(Ordering::Acquire)
    }

    pub fn rebaseline_goal_tokens(&self) {
        self.state.rebaseline_tokens(self.agent.total_tokens());
    }

    /// Wait deterministically until `SessionSupervisor` has finished evaluating turn `completed_seq`
    /// (including `/loop` `mark_fired` and `/goal` continuation decision), returning `true` if the
    /// supervisor evaluated it or `false` if the supervisor shut down first.
    pub async fn wait_for_turn_evaluated(&self, completed_seq: u64) -> bool {
        let mut rx = self.state.turn_evaluated_tx.subscribe();
        loop {
            let (seq, stopped) = *rx.borrow_and_update();
            if seq >= completed_seq {
                return true;
            }
            if stopped {
                return false;
            }
            if rx.changed().await.is_err() {
                return false;
            }
        }
    }

    /// Submit a user message (automatically selecting `Submit` when idle or `QueueMessage` when
    /// busy, expanding `/skill` references, and marking attention work started). Pre-turn `/undo`
    /// snapshots are captured at the exact turn boundary by `AgentEngine`'s pre-turn hook.
    /// Returns `true` when queued behind an active turn.
    pub async fn submit_or_queue_user(
        &self,
        text: String,
        images: Vec<ImageAttachment>,
    ) -> Result<bool> {
        let is_busy = self.agent.is_busy();
        let cmd = if is_busy {
            ClientCommand::QueueMessage { text, images }
        } else {
            ClientCommand::Submit { text, images }
        };
        self.send(cmd).await?;
        Ok(is_busy)
    }

    /// Execute a `/goal` subcommand and return its structured outcome while emitting bus events
    /// and submitting any resulting steering prompt.
    pub async fn execute_goal(&self, args: &str) -> Result<std::result::Result<GoalCommandOutcome, String>> {
        let Some(ref gs) = self.goal_store else {
            let msg = "Autonomous /goal is disabled in this session.".to_string();
            self.agent.bus().emit(AgentEvent::Notice {
                level: "warn".into(),
                message: msg.clone(),
            });
            return Ok(Err(msg));
        };

        // Fast-path parse validation and read-only `/goal status` WITHOUT touching the goal
        // mutation lock or continuation gate so inspecting status or mistyping can never stall
        // an active autonomous goal.
        let parsed = match parse_goal_command(args) {
            Ok(cmd) => cmd,
            Err(err) => {
                let msg = err.to_string();
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "error".into(),
                    message: format!("Invalid /goal argument: {msg}"),
                });
                return Ok(Err(msg));
            }
        };
        if matches!(parsed, GoalCommand::Status) {
            let gs_clone = Arc::clone(gs);
            let outcome = tokio::task::spawn_blocking(move || {
                execute_goal_command(&gs_clone, "status", false, None)
            })
            .await
            .context("goal status task panicked")?;
            if let Ok(ref out) = outcome {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "goal".into(),
                    message: out.message.clone(),
                });
                self.emit_goal_updated();
            }
            return Ok(outcome);
        }

        // Register a pending preemption guard AND bump `goal_epoch` BEFORE acquiring
        // `goal_op_lock` for preempting commands (`Pause`, `Clear`, `Complete`, `Set`) so a
        // supervisor `comp_rx` acquiring `goal_op_lock` ahead of us never observes the bumped
        // epoch as a clean baseline and launches an unwanted auto-continuation.
        let _preempt_guard = if matches!(
            parsed,
            GoalCommand::Pause | GoalCommand::Clear | GoalCommand::Complete | GoalCommand::Set { .. }
        ) {
            self.state.goal_epoch.fetch_add(1, Ordering::AcqRel);
            Some(PreemptGuard::enter(&self.state.pending_goal_preempts))
        } else {
            None
        };
        let _goal_guard = self.state.goal_op_lock.lock().await;
        if self.state.shutting_down.load(Ordering::Acquire) {
            anyhow::bail!("session is shutting down");
        }

        let gs_clone = Arc::clone(gs);
        let rest = args.to_string();
        let lead_busy = self.agent.is_busy();
        let catalog = Arc::clone(&self.skill_catalog);
        let res = tokio::task::spawn_blocking(move || {
            execute_goal_command(&gs_clone, &rest, lead_busy, Some(&catalog))
        })
        .await
        .context("goal command task panicked")?;
        match &res {
            Err(err) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "error".into(),
                    message: format!("Invalid /goal argument: {err}"),
                });
            }
            Ok(outcome) => {
                if outcome.rebaseline_tokens {
                    self.rebaseline_goal_tokens();
                }
                if matches!(parsed, GoalCommand::Pause | GoalCommand::Clear) {
                    self.attention.mark_user_cancelled();
                }
                self.agent.bus().emit(AgentEvent::Notice {
                    level: if outcome.is_warning { "warn" } else { "goal" }.into(),
                    message: outcome.message.clone(),
                });
                self.emit_goal_updated();
                if let Some(ref payload) = outcome.submit_prompt {
                    let cur_seq = self
                        .agent
                        .subscribe_turn_completion()
                        .borrow()
                        .as_ref()
                        .map_or(0, |c| c.seq)
                        .max(self.state.last_completed_seq.load(Ordering::Acquire));
                    self.state
                        .goal_min_completion_seq
                        .store(cur_seq.saturating_add(1), Ordering::Release);
                    self.submit_system_internal(payload.clone()).await?;
                } else {
                    let _ = self.reconcile_attention().await;
                }
            }
        }
        Ok(res)
    }

    /// Execute a `/loop` subcommand and return its structured outcome while emitting bus events
    /// and launching any scheduled task's initial run.
    pub async fn execute_loop(&self, args: &str) -> Result<std::result::Result<LoopCommandOutcome, String>> {
        let Some(ref cs) = self.cron_store else {
            let msg = "Scheduled /loop is disabled in this session.".to_string();
            self.agent.bus().emit(AgentEvent::Notice {
                level: "warn".into(),
                message: msg.clone(),
            });
            return Ok(Err(msg));
        };
        let cs_clone = Arc::clone(cs);
        let rest = args.to_string();
        let res = tokio::task::spawn_blocking(move || execute_loop_command(&cs_clone, &rest))
            .await
            .context("loop command task panicked")?;
        match &res {
            Err(err) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "error".into(),
                    message: format!("Invalid /loop argument: {err}"),
                });
            }
            Ok(LoopCommandOutcome::List { report }) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "loop".into(),
                    message: report.clone(),
                });
            }
            Ok(LoopCommandOutcome::Cleared { message, .. }) => {
                self.state.clear_pending_loops();
                self.attention.mark_user_cancelled();
                self.emit_loops_updated();
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "loop".into(),
                    message: message.clone(),
                });
                let _ = self.reconcile_attention().await;
            }
            Ok(LoopCommandOutcome::Deleted { id, found, message }) => {
                self.state.remove_pending_loop(id);
                if *found {
                    self.attention.mark_user_cancelled();
                }
                self.emit_loops_updated();
                self.agent.bus().emit(AgentEvent::Notice {
                    level: if *found { "loop" } else { "warn" }.into(),
                    message: message.clone(),
                });
                let _ = self.reconcile_attention().await;
            }
            Ok(LoopCommandOutcome::Scheduled {
                task,
                prompt,
                confirm_message,
                ..
            }) => {
                self.emit_loops_updated();
                self.agent.bus().emit(AgentEvent::Notice {
                    level: format!("loop:{}", task.id),
                    message: confirm_message.clone(),
                });
                let expanded = self.skill_catalog.expand_skill_references(prompt);
                struct PendingLoopGuard {
                    state: Arc<SupervisorState>,
                    task_id: String,
                    armed: bool,
                }
                impl Drop for PendingLoopGuard {
                    fn drop(&mut self) {
                        if self.armed {
                            self.state.remove_pending_loop(&self.task_id);
                        }
                    }
                }
                // Register with sentinel `u64::MAX` BEFORE submitting so `tick_scheduled_tasks`
                // cannot double-fire across a minute boundary and an unrelated finishing turn
                // cannot prematurely mark this task fired before its initial run is enqueued.
                // Guard with RAII drop cleanup so cancelling this future cannot strand `u64::MAX`.
                self.state.push_pending_loop(task.id.clone(), u64::MAX);
                let mut loop_guard = PendingLoopGuard {
                    state: Arc::clone(&self.state),
                    task_id: task.id.clone(),
                    armed: true,
                };
                let cur_seq = self
                    .agent
                    .subscribe_turn_completion()
                    .borrow()
                    .as_ref()
                    .map_or(0, |c| c.seq)
                    .max(self.state.last_completed_seq.load(Ordering::Acquire));
                self.submit_system_internal(expanded).await?;
                self.state
                    .set_pending_loop_seq(&task.id, cur_seq.saturating_add(1));
                loop_guard.armed = false;
                self.flush_due_initial_loops().await;
            }
        }
        Ok(res)
    }

    /// Restore the most recent git working-directory snapshot (`/undo`) and emit a bus notice.
    pub async fn undo_last(&self) -> Result<Option<SnapshotRecord>> {
        let snap = Arc::clone(&self.snapshots);
        let res = tokio::task::spawn_blocking(move || snap.undo_last())
            .await
            .context("undo snapshot task panicked")?;
        match &res {
            Ok(Some(rec)) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "undo".into(),
                    message: format!(
                        "Restored working directory to turn {} snapshot ({}) [{}]",
                        rec.turn,
                        rec.label,
                        &rec.commit[..8.min(rec.commit.len())]
                    ),
                });
            }
            Ok(None) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "undo".into(),
                    message: "No snapshots available to undo.".into(),
                });
            }
            Err(err) => {
                self.agent.bus().emit(AgentEvent::Notice {
                    level: "error".into(),
                    message: format!("Undo failed: {err}"),
                });
            }
        }
        res
    }

    /// Trust this session's working directory persistently, unlock durable `/loop` tasks, update
    /// `TeamRuntime` project instructions, and sync `first_ctx` / incremental `AddContext`.
    pub async fn trust_workdir(&self) -> Result<()> {
        let store_home = self.store_home.clone();
        let workdir = self.workdir.clone();
        let (was_trusted, settings) = tokio::task::spawn_blocking(move || {
            let store = SessionStore::new(store_home);
            let prev = store.load_settings().ok();
            let was_trusted = prev
                .as_ref()
                .is_some_and(|st| store.is_trusted(st, &workdir));
            store.trust_dir(&workdir)?;
            let settings = store.load_settings()?;
            Ok::<_, anyhow::Error>((was_trusted, settings))
        })
        .await
        .context("trust workdir task panicked")??;

        self.sync_after_trust(was_trusted, &settings).await;

        let msg = if was_trusted {
            format!(
                "Workspace {} is already trusted (project instructions and durable /loop enabled).",
                self.workdir.display()
            )
        } else {
            format!(
                "Trusted {}. Project instructions (AGENTS.md) and durable /loop tasks are now enabled.",
                self.workdir.display()
            )
        };
        self.agent.bus().emit(AgentEvent::Notice {
            level: "trust".into(),
            message: msg,
        });
        Ok(())
    }

    /// Synchronize this live session's `CronStore`, `TeamRuntime` instructions, and `first_ctx` /
    /// incremental `AddContext` after `workdir` has been persisted as trusted.
    pub async fn sync_after_trust(
        &self,
        was_trusted_before: bool,
        settings: &better_session::UserSettings,
    ) {
        let store_home = self.store_home.clone();
        let workdir = self.workdir.clone();
        let cron_store = self.cron_store.clone();
        let settings_clone = settings.clone();
        let (proj_ctx, full_ctx, inc_ctx) = tokio::task::spawn_blocking(move || {
            let store = SessionStore::new(store_home);
            if let Some(ref cs) = cron_store {
                cs.enable_durable(&workdir);
            }
            let proj = store.build_project_instructions_context(&settings_clone, &workdir);
            let full = store.build_first_message_context(&settings_clone, &workdir);
            let inc = (!was_trusted_before).then(|| proj.clone()).flatten();
            (proj, full, inc)
        })
        .await
        .unwrap_or((None, String::new(), None));

        self.team_runtime.set_project_instructions(proj_ctx);
        let _ = self
            .agent
            .update_first_context((!full_ctx.is_empty()).then_some(full_ctx), inc_ctx)
            .await;
        self.emit_loops_updated();
    }

    /// Send a direct message to a subagent/teammate (expanding `/skill` references when the target
    /// agent has bash enabled) and mark session work started.
    pub async fn message_subagent(&self, agent_id: &str, text: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let expanded = if self.team_runtime.agent_has_bash(agent_id).await {
            self.skill_catalog.expand_skill_references(trimmed)
        } else {
            trimmed.to_string()
        };
        let target_valid = matches!(agent_id.trim(), "*" | "all")
            || self.team_runtime.has_registered_agent(agent_id).await;
        if target_valid {
            self.attention.mark_work_started();
        }
        let res = self
            .team_runtime
            .send_message(
                LEADER_AGENT_NAME,
                agent_id,
                MailboxKind::Text {
                    text: expanded,
                    summary: None,
                },
            )
            .await?;
        Ok(res)
    }

    /// Stop a managed subagent/teammate via `TeamRuntime`.
    pub async fn stop_subagent(&self, agent_id: &str, graceful: bool) -> Result<String> {
        self.team_runtime
            .manage_agent(
                ManageAction::Stop {
                    agent_id: agent_id.to_string(),
                    graceful,
                },
                CancellationToken::new(),
            )
            .await
    }

    /// Cancel the active lead turn and pause any active `/goal`, returning whether a goal was paused.
    pub async fn cancel_lead(&self) -> bool {
        // Cancel synchronously BEFORE any blocking disk I/O so active HTTP streams and bash
        // subprocesses abort immediately and in-flight supervisor goal continuations observe
        // the pending preemption / bumped `cancel_epoch` and abort before submitting.
        let _preempt_guard = self
            .goal_store
            .as_ref()
            .map(|_| PreemptGuard::enter(&self.state.pending_goal_preempts));
        self.state.cancel_epoch.fetch_add(1, Ordering::AcqRel);
        if self.agent.is_busy_or_has_inbox() {
            self.state
                .goal_skip_next_continuation
                .store(true, Ordering::Release);
        }
        self.attention.mark_user_cancelled();
        self.agent.cancel_active_turn();

        let paused_goal = if let Some(ref gs) = self.goal_store {
            let _goal_guard = self.state.goal_op_lock.lock().await;
            let gs = Arc::clone(gs);
            tokio::task::spawn_blocking(move || gs.handle_user_interrupt())
                .await
                .unwrap_or(false)
        } else {
            false
        };
        if paused_goal {
            // Cancel once more in case a continuation slipped in right before acquiring `goal_op_lock`.
            self.state.cancel_epoch.fetch_add(1, Ordering::AcqRel);
            self.agent.cancel_active_turn();
            self.emit_goal_updated();
            self.agent.bus().emit(AgentEvent::Notice {
                level: "goal".into(),
                message:
                    "Cancelled active turn and paused active Goal (run /goal resume to continue)"
                        .into(),
            });
        }
        paused_goal
    }

    /// Send a secret-redacted IPC message to another live Better session using `TeamRuntime`'s
    /// live redactor (so mid-session provider/API-key switches are scrubbed automatically).
    pub async fn send_peer_message(&self, peer_session_id: &str, text: &str) -> Result<String> {
        let clean = self.team_runtime.redact(text);
        self.ipc_client
            .send_text(peer_session_id, self.session_id(), &clean)
            .await
            .with_context(|| format!("failed to send IPC message to `{peer_session_id}`"))
    }

    async fn flush_due_initial_loops(&self) {
        let Some(ref cs) = self.cron_store else {
            return;
        };
        if self.agent.is_busy_or_has_inbox() {
            return;
        }
        let completed_seq = self
            .agent
            .subscribe_turn_completion()
            .borrow()
            .as_ref()
            .map_or(0, |c| c.seq)
            .max(self.state.last_completed_seq.load(Ordering::Acquire));
        let due_ids = self.state.pop_due_initial_loops(completed_seq);
        if !due_ids.is_empty() {
            let now_ms = now_epoch_ms();
            let cs_bg = Arc::clone(cs);
            let _ = tokio::task::spawn_blocking(move || {
                for id in due_ids {
                    cs_bg.mark_fired(&id, now_ms);
                }
            })
            .await;
        }
    }

    /// Poll scheduled `/loop` jobs and fire at most one due task if the session is idle, the user
    /// is not typing, no initial `/loop` run is still pending `mark_fired`, and no active `/goal`
    /// takes precedence.
    pub async fn tick_scheduled_tasks(&self) -> bool {
        if self.state.shutting_down.load(Ordering::Acquire) {
            return false;
        }
        let Some(ref cs) = self.cron_store else {
            return false;
        };
        self.flush_due_initial_loops().await;
        if self.agent.is_busy_or_has_inbox()
            || self.state.user_typing.load(Ordering::Acquire)
            || self.state.has_any_pending_loop()
        {
            return false;
        }
        if self.goal_store.as_ref().and_then(|g| g.get()).is_some_and(|g| {
            g.status == GoalStatus::Active
                || (g.status == GoalStatus::BudgetLimited && !g.budget_limit_prompted)
        }) {
            return false;
        }
        let cur_active = cs.active_count();
        if cur_active != self.state.last_emitted_loop_count.load(Ordering::Acquire) {
            self.emit_loops_updated();
        }
        if cur_active == 0 && !cs.durable_enabled() {
            return false;
        }
        let now_ms = now_epoch_ms();
        let cs_clone = Arc::clone(cs);
        let due = tokio::task::spawn_blocking(move || cs_clone.take_next_due_task(now_ms))
            .await
            .ok()
            .flatten();
        let Some(task) = due else {
            if cs.active_count() != self.state.last_emitted_loop_count.load(Ordering::Acquire) {
                self.emit_loops_updated();
            }
            return false;
        };
        if self.state.shutting_down.load(Ordering::Acquire) {
            return false;
        }
        let expanded = self.skill_catalog.expand_skill_references(&task.prompt);
        self.agent.bus().emit(AgentEvent::Notice {
            level: format!("loop:{}", task.id),
            message: format!("[{}] {}", task.cron, task.prompt),
        });
        self.emit_loops_updated();
        self.submit_system_internal(expanded).await.is_ok()
    }

    /// Force an immediate attention reconciliation pass (e.g. for tests or direct checks).
    pub async fn reconcile_attention(&self) -> bool {
        let work = sample_session_work_state(
            &self.agent,
            &self.team_runtime,
            self.goal_store.as_deref(),
            self.cron_store.as_deref(),
        )
        .await;
        let turn = self.agent.metrics().turn;
        matches!(
            self.attention.reconcile(work, turn, ""),
            Some(AttentionTransition::Raised(_) | AttentionTransition::Cleared { .. })
        )
    }

    /// Standard transport-agnostic command entrypoint handling every `ClientCommand` variant.
    pub async fn send(&self, cmd: ClientCommand) -> Result<()> {
        match cmd {
            ClientCommand::Submit { text, images } => {
                if self.agent.is_closed() {
                    anyhow::bail!("agent session is closed");
                }
                if text.trim().is_empty() && images.is_empty() {
                    return Ok(());
                }
                let expanded = if text.trim().is_empty() {
                    text
                } else {
                    self.skill_catalog.expand_skill_references(&text)
                };
                let prev_skip = self
                    .state
                    .goal_skip_next_continuation
                    .swap(false, Ordering::AcqRel);
                self.attention.mark_work_started();
                if let Err(err) = self
                    .agent
                    .send(ClientCommand::Submit {
                        text: expanded,
                        images,
                    })
                    .await
                {
                    if prev_skip {
                        self.state
                            .goal_skip_next_continuation
                            .store(true, Ordering::Release);
                    }
                    return Err(err);
                }
                Ok(())
            }
            ClientCommand::QueueMessage { text, images } => {
                if self.agent.is_closed() {
                    anyhow::bail!("agent session is closed");
                }
                if text.trim().is_empty() && images.is_empty() {
                    return Ok(());
                }
                let expanded = if text.trim().is_empty() {
                    text
                } else {
                    self.skill_catalog.expand_skill_references(&text)
                };
                let prev_skip = self
                    .state
                    .goal_skip_next_continuation
                    .swap(false, Ordering::AcqRel);
                self.attention.mark_work_started();
                if let Err(err) = self
                    .agent
                    .send(ClientCommand::QueueMessage {
                        text: expanded,
                        images,
                    })
                    .await
                {
                    if prev_skip {
                        self.state
                            .goal_skip_next_continuation
                            .store(true, Ordering::Release);
                    }
                    return Err(err);
                }
                Ok(())
            }
            ClientCommand::Cancel => {
                let _ = self.cancel_lead().await;
                Ok(())
            }
            ClientCommand::Goal { args } => {
                let _ = self.execute_goal(&args).await?;
                Ok(())
            }
            ClientCommand::Loop { args } => {
                let _ = self.execute_loop(&args).await?;
                Ok(())
            }
            ClientCommand::Undo => {
                let _ = self.undo_last().await;
                Ok(())
            }
            ClientCommand::TrustWorkdir => {
                if let Err(err) = self.trust_workdir().await {
                    self.agent.bus().emit(AgentEvent::Notice {
                        level: "error".into(),
                        message: format!("Failed to trust workspace: {err}"),
                    });
                }
                Ok(())
            }
            ClientCommand::StopSubagent { agent_id, graceful } => {
                match self.stop_subagent(&agent_id, graceful).await {
                    Ok(msg) => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "team".into(),
                            message: msg,
                        });
                    }
                    Err(err) => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "error".into(),
                            message: format!("Failed to stop subagent `{agent_id}`: {err}"),
                        });
                    }
                }
                Ok(())
            }
            ClientCommand::MessageSubagent { agent_id, text } => {
                match self.message_subagent(&agent_id, &text).await {
                    Ok(msg) if !msg.is_empty() => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "team".into(),
                            message: msg,
                        });
                    }
                    Ok(_) => {}
                    Err(err) => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "error".into(),
                            message: format!("Failed to message subagent `{agent_id}`: {err}"),
                        });
                    }
                }
                Ok(())
            }
            ClientCommand::SendPeerMessage {
                peer_session_id,
                text,
            } => {
                match self.send_peer_message(&peer_session_id, &text).await {
                    Ok(summary) => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "ipc".into(),
                            message: summary,
                        });
                    }
                    Err(err) => {
                        self.agent.bus().emit(AgentEvent::Notice {
                            level: "error".into(),
                            message: err.to_string(),
                        });
                    }
                }
                Ok(())
            }
            ClientCommand::SetViewingLatest { viewing } => {
                self.attention.set_viewing_latest(viewing);
                Ok(())
            }
            ClientCommand::AcknowledgeAttention { notification_id } => {
                self.attention.acknowledge(notification_id);
                Ok(())
            }
            ClientCommand::SetUserTyping { typing } => {
                self.set_user_typing(typing);
                Ok(())
            }
            ClientCommand::QuerySessionState => {
                self.emit_session_state_snapshot().await;
                Ok(())
            }
            ClientCommand::Shutdown => {
                let _preempt_guard = self
                    .goal_store
                    .as_ref()
                    .map(|_| PreemptGuard::enter(&self.state.pending_goal_preempts));
                self.state.shutting_down.store(true, Ordering::Release);
                self.state.cancel_epoch.fetch_add(1, Ordering::AcqRel);
                if let Some(ref gs) = self.goal_store {
                    let _goal_guard = self.state.goal_op_lock.lock().await;
                    let gs = Arc::clone(gs);
                    let _ = tokio::task::spawn_blocking(move || gs.pause()).await;
                }
                self.agent.send(ClientCommand::Shutdown).await
            }
            other => self.agent.send(other).await,
        }
    }

    async fn submit_system_internal(&self, payload: String) -> Result<()> {
        if self.state.shutting_down.load(Ordering::Acquire) {
            anyhow::bail!("session is shutting down");
        }
        if self.agent.is_closed() {
            anyhow::bail!("agent session is closed");
        }
        let prev_skip = self
            .state
            .goal_skip_next_continuation
            .swap(false, Ordering::AcqRel);
        self.attention.mark_work_started();
        let is_busy = self.agent.is_busy();
        let res = if is_busy {
            self.agent.queue_system_message(payload)
        } else {
            self.agent.submit_system(payload).await
        };
        if let Err(err) = res {
            if prev_skip {
                self.state
                    .goal_skip_next_continuation
                    .store(true, Ordering::Release);
            }
            return Err(err);
        }
        Ok(())
    }

    fn emit_goal_updated(&self) {
        let Some(ref gs) = self.goal_store else {
            return;
        };
        let goal = gs.get();
        let active = goal.as_ref().is_some_and(|g| {
            g.status == GoalStatus::Active
                || (g.status == GoalStatus::BudgetLimited && !g.budget_limit_prompted)
        });
        let status = goal.as_ref().map(|g| format!("{:?}", g.status).to_ascii_lowercase());
        let objective = goal.as_ref().map(|g| g.objective.clone());
        let badge = gs.format_badge();
        self.agent.bus().emit(AgentEvent::GoalUpdated {
            active,
            status,
            objective,
            badge,
        });
    }

    fn emit_loops_updated(&self) {
        let Some(ref cs) = self.cron_store else {
            return;
        };
        let active_count = cs.active_count();
        self.state
            .last_emitted_loop_count
            .store(active_count, Ordering::Release);
        let badge = (active_count > 0).then(|| {
            format!(
                "{active_count} loop{}",
                if active_count == 1 { "" } else { "s" }
            )
        });
        self.agent.bus().emit(AgentEvent::LoopsUpdated {
            active_count,
            badge,
        });
    }

    async fn emit_session_state_snapshot(&self) {
        // When idle, synchronize with `AgentEngine`'s FIFO `cmd_tx` queue so mutations like
        // `RenameSession`, `SwitchModel`, `UpdateConfig`, or `Compact` sent immediately before
        // `QuerySessionState` are reflected in the snapshot. When a turn is actively running,
        // respond immediately without blocking behind the turn.
        if !self.agent.is_busy_or_has_inbox() {
            let _ = tokio::time::timeout(
                Duration::from_millis(150),
                self.agent.sync_barrier(),
            )
            .await;
        }
        let sdir = self.session_dir.clone();
        let replay_messages = tokio::task::spawn_blocking(move || {
            load_replay_messages(&sdir, DEFAULT_REPLAY_MESSAGES, DEFAULT_REPLAY_IMAGES_PER_MSG)
        })
        .await
        .unwrap_or_default();
        let metrics = self.agent.metrics();
        let goal_badge = self.goal_store.as_ref().and_then(|g| g.format_badge());
        let active_loops = self.cron_store.as_ref().map_or(0, |c| c.active_count());
        let att = self.attention.current();
        self.agent.bus().emit(AgentEvent::SessionStateSnapshot {
            display_name: metrics.display_name,
            model: metrics.model,
            provider: metrics.provider,
            workdir: self.workdir.display().to_string(),
            busy: self.agent.is_busy_or_has_inbox(),
            goal_badge,
            active_loops,
            attention_id: att.as_ref().map(|a| a.id),
            attention_summary: att.map(|a| a.summary),
            replay_messages,
        });
    }
}

/// Spawn the unified session supervisor task that owns:
/// 1. `TeamRuntime` & `IpcServer` model/provider synchronization on `metrics_rx` changes
/// 2. Non-lossy `/goal` token billing, autonomous continuation, and budget wrap-up
/// 3. `/loop` initial-run `mark_fired` and 1s idle due-task execution
/// 4. Decoupled `SessionAttentionCoordinator` lifecycle tracking and reconciliation
///
/// Subscribes to `EventBus`, `TurnCompletion`, and `SessionMetrics` synchronously BEFORE spawning
/// so fast turns submitted immediately after `BootedSession::spawn()` can never race ahead.
pub fn spawn_session_supervisor(
    session: SessionHandle,
    ipc_updater: Option<IpcPeerUpdater>,
    cancel: CancellationToken,
) -> JoinHandle<()> {
    let mut bus_rx = session.subscribe();
    let mut comp_rx = session.subscribe_turn_completion();
    let mut metrics_rx = session.subscribe_metrics();

    let mut last_completed_seq = comp_rx.borrow().as_ref().map_or(0, |c| c.seq);
    let initial_metrics = metrics_rx.borrow().clone();
    let mut last_turn = initial_metrics.turn;
    let mut last_completed_turn = last_turn;
    let mut last_configured_model = initial_metrics.configured_model;
    let mut last_display_model = initial_metrics.model;
    let mut last_display_name = initial_metrics.display_name;
    let mut last_provider = initial_metrics.provider;
    let mut last_api_base = initial_metrics.api_base;
    let mut last_api_key_env = initial_metrics.api_key_env;

    tokio::spawn(async move {
        struct SupervisorStopGuard(watch::Sender<(u64, bool)>);
        impl Drop for SupervisorStopGuard {
            fn drop(&mut self) {
                self.0.send_modify(|v| v.1 = true);
            }
        }
        let _stop_guard = SupervisorStopGuard(session.state.turn_evaluated_tx.clone());

        let mut last_summary = String::new();
        let mut tick = tokio::time::interval_at(
            tokio::time::Instant::now() + Duration::from_secs(1),
            Duration::from_secs(1),
        );
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            let mut should_reconcile_attention = false;
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                changed = metrics_rx.changed() => {
                    match changed {
                        Ok(()) => {
                            let m = metrics_rx.borrow_and_update().clone();
                            last_turn = last_turn.max(m.turn);

                            // Sync `TeamRuntime` strictly on configured request model / provider /
                            // endpoint / key-env changes — NEVER on API-resolved backend snapshot
                            // IDs (`m.model`), which can break proxies/OpenRouter and wipe custom
                            // context_window/pricing overrides.
                            let cfg_model_changed =
                                !m.configured_model.is_empty() && m.configured_model != last_configured_model;
                            let display_model_changed =
                                !m.model.is_empty() && m.model != last_display_model;
                            let provider_changed = !m.provider.is_empty() && m.provider != last_provider;
                            let base_changed = !m.api_base.is_empty() && m.api_base != last_api_base;
                            let key_env_changed = !m.api_key_env.is_empty() && m.api_key_env != last_api_key_env;

                            if cfg_model_changed || provider_changed || base_changed || key_env_changed {
                                if !m.configured_model.is_empty() {
                                    last_configured_model = m.configured_model.clone();
                                }
                                if !m.provider.is_empty() {
                                    last_provider = m.provider.clone();
                                }
                                if !m.api_base.is_empty() {
                                    last_api_base = m.api_base.clone();
                                }
                                if !m.api_key_env.is_empty() {
                                    last_api_key_env = m.api_key_env.clone();
                                }
                                let kind = ProviderKind::parse(&last_provider);
                                let api_base_opt = (!last_api_base.is_empty()).then_some(last_api_base.as_str());
                                let api_key_env_opt = (!last_api_key_env.is_empty()).then_some(last_api_key_env.as_str());
                                session.team_runtime.sync_parent_model(
                                    &last_configured_model,
                                    kind,
                                    api_base_opt,
                                    api_key_env_opt,
                                );
                            }
                            if display_model_changed {
                                last_display_model = m.model.clone();
                                if let Some(ref updater) = ipc_updater {
                                    updater.update_model(&last_display_model).await;
                                }
                            }
                            if !m.display_name.is_empty() && m.display_name != last_display_name {
                                last_display_name = m.display_name.clone();
                                if let Some(ref updater) = ipc_updater {
                                    updater.update_display_name(&last_display_name).await;
                                }
                            }

                            if let Some(ref gs) = session.goal_store
                                && m.total_tokens
                                    > session
                                        .state
                                        .goal_last_meter_tokens
                                        .load(Ordering::Acquire)
                            {
                                let _goal_guard = session.state.goal_op_lock.lock().await;
                                let delta = session.state.take_token_delta(m.total_tokens);
                                if delta > 0 {
                                    let had_goal = gs.get().is_some();
                                    let gs_bg = Arc::clone(gs);
                                    let _ = tokio::task::spawn_blocking(move || {
                                        gs_bg.record_tokens(delta)
                                    })
                                    .await;
                                    if had_goal {
                                        session.emit_goal_updated();
                                    }
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                changed = comp_rx.changed() => {
                    match changed {
                        Ok(()) => {
                            // Drain buffered bus events emitted during this turn BEFORE reconciling
                            // so a stale `TurnStarted` from the just-finished turn cannot arrive
                            // afterward and clear a newly raised completion alert.
                            loop {
                                match bus_rx.try_recv() {
                                    Ok(env) => match env.event {
                                        AgentEvent::TurnStarted { turn } => {
                                            last_turn = last_turn.max(turn);
                                        }
                                        AgentEvent::TurnFinished { turn, summary, .. } => {
                                            last_turn = last_turn.max(turn);
                                            if !summary.trim().is_empty() {
                                                last_summary = summary;
                                            }
                                        }
                                        _ => {}
                                    },
                                    Err(TryRecvError::Lagged(_)) => continue,
                                    Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                                }
                            }
                            let maybe_comp = comp_rx.borrow_and_update().clone();
                            if let Some(comp) = maybe_comp
                                && comp.seq > last_completed_seq
                            {
                                last_completed_seq = comp.seq;
                                session.state.last_completed_seq.store(comp.seq, Ordering::Release);
                                last_turn = last_turn.max(comp.turn);
                                last_completed_turn = last_completed_turn.max(comp.turn);

                                if comp.status == RunStatus::Cancelled {
                                    session
                                        .state
                                        .goal_skip_next_continuation
                                        .store(false, Ordering::Release);
                                    session.attention.mark_user_cancelled();
                                } else {
                                    if !comp.summary.trim().is_empty() {
                                        last_summary = comp.summary.clone();
                                    }
                                    session.attention.mark_work_started();
                                }

                                // Hold `goal_op_lock` across token reconciliation + continuation
                                // evaluation so concurrent `/goal` commands and `cancel_lead`
                                // never interleave with continuation submission.
                                {
                                    let _goal_guard = session.state.goal_op_lock.lock().await;
                                    let cancel_ep = session.state.cancel_epoch.load(Ordering::Acquire);
                                    let goal_ep = session.state.goal_epoch.load(Ordering::Acquire);

                                    if let Some(ref gs) = session.goal_store {
                                        let delta = session.state.take_token_delta(session.agent.total_tokens());
                                        if delta > 0 {
                                            let had_goal = gs.get().is_some();
                                            let gs_bg = Arc::clone(gs);
                                            let _ = tokio::task::spawn_blocking(move || gs_bg.record_tokens(delta)).await;
                                            if had_goal {
                                                session.emit_goal_updated();
                                            }
                                        }
                                    }

                                    let still_busy = session.agent.is_busy_or_has_inbox();
                                    if !still_busy {
                                        // Mark initial `/loop` runs as fired so slow initial runs never double-fire.
                                        if let Some(ref cs) = session.cron_store {
                                            let due_ids = session.state.pop_due_initial_loops(comp.seq);
                                            if !due_ids.is_empty() {
                                                let now_ms = now_epoch_ms();
                                                let cs_bg = Arc::clone(cs);
                                                let _ = tokio::task::spawn_blocking(move || {
                                                    for id in due_ids {
                                                        cs_bg.mark_fired(&id, now_ms);
                                                    }
                                                })
                                                .await;
                                            }
                                        }

                                        // Drive `/goal` auto-continuation strictly on clean completions
                                        // when idle, not suppressed by user cancel, and belonging to
                                        // a turn at or after the current goal's starting sequence.
                                        let skip = session
                                            .state
                                            .goal_skip_next_continuation
                                            .swap(false, Ordering::AcqRel);
                                        let min_goal_seq = session
                                            .state
                                            .goal_min_completion_seq
                                            .load(Ordering::Acquire);
                                        if !skip
                                            && comp.seq >= min_goal_seq
                                            && matches!(comp.status, RunStatus::Done | RunStatus::Replied)
                                            && let Some(ref gs) = session.goal_store
                                        {
                                            let pre_epochs_unchanged = !session
                                                .state
                                                .shutting_down
                                                .load(Ordering::Acquire)
                                                && !session.agent.is_busy_or_has_inbox()
                                                && session
                                                    .state
                                                    .pending_goal_preempts
                                                    .load(Ordering::Acquire)
                                                    == 0
                                                && cancel_ep
                                                    == session.state.cancel_epoch.load(Ordering::Acquire)
                                                && goal_ep
                                                    == session.state.goal_epoch.load(Ordering::Acquire);
                                            let steering = if pre_epochs_unchanged {
                                                let gs_bg = Arc::clone(gs);
                                                tokio::task::spawn_blocking(move || {
                                                    gs_bg.next_steering_action()
                                                })
                                                .await
                                                .ok()
                                                .flatten()
                                            } else {
                                                None
                                            };
                                            let epochs_unchanged = pre_epochs_unchanged
                                                && !session
                                                    .state
                                                    .shutting_down
                                                    .load(Ordering::Acquire)
                                                && session
                                                    .state
                                                    .pending_goal_preempts
                                                    .load(Ordering::Acquire)
                                                    == 0
                                                && cancel_ep
                                                    == session.state.cancel_epoch.load(Ordering::Acquire)
                                                && goal_ep
                                                    == session.state.goal_epoch.load(Ordering::Acquire);
                                            if epochs_unchanged {
                                                match steering {
                                                    Some(GoalSteeringAction::Continue {
                                                        turn,
                                                        objective,
                                                        prompt,
                                                    }) => {
                                                        session.agent.bus().emit(AgentEvent::Notice {
                                                            level: "goal".into(),
                                                            message: format!(
                                                                "auto-continue #{turn} · {}",
                                                                compact_preview(&objective, 72)
                                                            ),
                                                        });
                                                        session.emit_goal_updated();
                                                        let _ = session.submit_system_internal(prompt).await;
                                                    }
                                                    Some(GoalSteeringAction::BudgetLimitWrapUp { prompt }) => {
                                                        session.agent.bus().emit(AgentEvent::Notice {
                                                            level: "goal".into(),
                                                            message: "token budget reached — requesting final summary".into(),
                                                        });
                                                        session.emit_goal_updated();
                                                        let _ = session.submit_system_internal(prompt).await;
                                                    }
                                                    Some(GoalSteeringAction::MaxTurnsReached { max_turns }) => {
                                                        session.agent.bus().emit(AgentEvent::Notice {
                                                            level: "warn".into(),
                                                            message: format!(
                                                                "Reached max consecutive continuation turns ({max_turns}); run /goal continue to reset and resume"
                                                            ),
                                                        });
                                                        session.emit_goal_updated();
                                                    }
                                                    None => {
                                                        if gs.get().is_some() {
                                                            session.emit_goal_updated();
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    // Always propagate tool-driven `GoalTool` / `CronCreateTool` /
                                    // `CronDeleteTool` mutations even when a turn was cancelled or
                                    // another message is queued (`still_busy`).
                                    if session
                                        .goal_store
                                        .as_ref()
                                        .is_some_and(|gs| gs.get().is_some())
                                    {
                                        session.emit_goal_updated();
                                    }
                                    if let Some(ref cs) = session.cron_store {
                                        let cur_loops = cs.active_count();
                                        if cur_loops
                                            != session
                                                .state
                                                .last_emitted_loop_count
                                                .load(Ordering::Acquire)
                                        {
                                            session.emit_loops_updated();
                                        }
                                    }
                                }

                                // Publish deterministic turn-evaluation watermark AFTER any goal
                                // continuation has been submitted so frontends (e.g. REPL) know
                                // immediately whether a follow-up turn started.
                                session.state.turn_evaluated_tx.send_modify(|v| {
                                    v.0 = v.0.max(comp.seq);
                                });
                                should_reconcile_attention = true;
                            }
                        }
                        Err(_) => break,
                    }
                }
                msg = bus_rx.recv() => {
                    match msg {
                        Ok(env) => match env.event {
                            AgentEvent::TurnStarted { turn } => {
                                if turn > last_completed_turn {
                                    last_turn = turn;
                                    session.attention.mark_work_started();
                                }
                            }
                            AgentEvent::SubagentSpawned { .. } => {
                                session.attention.mark_work_started();
                            }
                            AgentEvent::TurnFinished { turn, status, summary } => {
                                last_turn = last_turn.max(turn);
                                if status == RunStatus::Cancelled {
                                    session.attention.mark_user_cancelled();
                                } else if !summary.trim().is_empty() {
                                    last_summary = summary;
                                }
                            }
                            AgentEvent::SubagentFinished { .. }
                            | AgentEvent::TaskBoardChanged { .. } => {
                                should_reconcile_attention = true;
                            }
                            _ => {}
                        },
                        Err(RecvError::Lagged(_)) => {
                            if session.attention.has_pending_work_or_alert() {
                                should_reconcile_attention = true;
                            }
                        }
                        Err(RecvError::Closed) => break,
                    }
                }
                _ = tick.tick() => {
                    let fired_loop = session.tick_scheduled_tasks().await;
                    if !fired_loop && session.attention.has_pending_work_or_alert() {
                        should_reconcile_attention = true;
                    }
                }
            }

            if should_reconcile_attention {
                let work = sample_session_work_state(
                    &session.agent,
                    &session.team_runtime,
                    session.goal_store.as_deref(),
                    session.cron_store.as_deref(),
                )
                .await;
                let _ = session
                    .attention
                    .reconcile(work, last_turn, &last_summary);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use better_core::SessionConfig;
    use better_providers::{
        Provider, ProviderError, ProviderRequest, ProviderResponse, StreamSink, Usage,
    };
    use better_session::{AuthStore, UserSettings};
    use serde_json::{Value, json};
    use std::sync::atomic::AtomicUsize;
    use tempfile::tempdir;

    use crate::bootstrap::{ResumeOverrides, SessionBootRequest, SessionOpenMode, boot_session_runtime};

    struct MockSupervisorProvider {
        calls: Arc<AtomicUsize>,
        seen_inputs: Arc<StdMutex<Vec<String>>>,
        mutate_file: Option<PathBuf>,
    }

    #[async_trait]
    impl Provider for MockSupervisorProvider {
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiChat
        }
        fn image_part_hint(&self) -> &'static str {
            "image_url"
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
            req: ProviderRequest<'_>,
            _sink: &dyn StreamSink,
            _cancel: CancellationToken,
        ) -> std::result::Result<ProviderResponse, ProviderError> {
            let n = self.calls.fetch_add(1, Ordering::AcqRel) + 1;
            if let Some(last) = req.items.last().and_then(|v| v.get("content")).and_then(Value::as_str) {
                self.seen_inputs.lock().unwrap().push(last.to_string());
            }
            if let Some(ref target) = self.mutate_file {
                let _ = std::fs::write(target, format!("mutated-turn-{n}\n"));
            }
            Ok(ProviderResponse {
                model: req.model.to_string(),
                status: "completed".into(),
                new_items: vec![json!({ "role": "assistant", "content": format!("reply-{n}") })],
                tool_calls: vec![],
                reply_text: format!("reply-{n}"),
                usage: Usage {
                    input_tokens: 20,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 10,
                    reasoning_tokens: 0,
                },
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
    async fn canonical_session_id_idle_inbox_autowake_ipc_model_sync_and_undo() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workdir = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&workdir).unwrap();
        let tracked_file = workdir.join("notes.txt");
        std::fs::write(&tracked_file, "initial-content\n").unwrap();

        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = UserSettings::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_inputs = Arc::new(StdMutex::new(Vec::<String>::new()));
        let provider: Arc<dyn Provider> = Arc::new(MockSupervisorProvider {
            calls: Arc::clone(&calls),
            seen_inputs: Arc::clone(&seen_inputs),
            mutate_file: Some(tracked_file.clone()),
        });
        let factory: better_providers::SharedProviderFactory =
            Arc::new(move |_| Arc::clone(&provider));

        let cfg = SessionConfig {
            model: "initial-model".into(),
            provider: ProviderKind::OpenAiChat,
            workdir: workdir.clone(),
            better_home_override: Some(home.clone()),
            auto_title: false,
            ..SessionConfig::default()
        };

        let booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: cfg,
            workdir: workdir.clone(),
            interactive: true,
            enable_autonomy: true,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: Some(factory),
            ipc_client: None,
            initial_display_name: None,
            start_ipc: true,
        })
        .await
        .unwrap();

        let spawned = booted.spawn();

        // 1. Canonical single session_id across SessionStore, session.json, meta.json, IpcServer, and SessionHandle.
        let (found_info, found_dir) = store
            .find_session(&spawned.session_id)
            .expect("store.find_session must resolve spawned.session_id directly");
        assert_eq!(found_info.id, spawned.session_id);
        assert_eq!(found_dir, spawned.session_dir);
        assert_eq!(spawned.session.session_id(), spawned.session_id);
        assert_eq!(spawned.team_runtime.session_id(), spawned.session_id);
        let ipc_srv = spawned.ipc_server.as_ref().expect("IPC server must start");
        assert_eq!(ipc_srv.session_id(), spawned.session_id);

        // 2. Idle `pending_inbox` auto-wake: InjectNotification while completely idle runs a turn
        //    automatically without any frontend polling, and prepends `first_ctx` once.
        let mut comp_rx = spawned.session.subscribe_turn_completion();
        spawned
            .session
            .send(ClientCommand::InjectNotification {
                source: "subagent:worker-1".into(),
                text: "worker completed analysis".into(),
            })
            .await
            .unwrap();

        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if comp_rx.borrow().as_ref().is_some_and(|c| c.seq >= 1) {
                    break;
                }
                let _ = comp_rx.changed().await;
            }
        })
        .await
        .expect("idle AgentEngine must auto-wake on pending_inbox without frontend polling");
        assert_eq!(calls.load(Ordering::Acquire), 1);
        {
            let inputs = seen_inputs.lock().unwrap();
            assert!(inputs[0].contains("[environment]"), "first_ctx must be prepended once inside AgentEngine");
            assert!(inputs[0].contains("worker completed analysis"));
        }

        // 3. Cross-surface `/undo` snapshot capture via `SessionHandle`:
        //    Reset file to clean baseline, run a user `Submit` (which snapshots BEFORE mutating),
        //    then send `ClientCommand::Undo` and verify restoration.
        std::fs::write(&tracked_file, "before-user-turn\n").unwrap();
        spawned
            .session
            .send(ClientCommand::Submit {
                text: "edit notes".into(),
                images: vec![],
            })
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if comp_rx.borrow().as_ref().is_some_and(|c| c.seq >= 2) {
                    break;
                }
                let _ = comp_rx.changed().await;
            }
        })
        .await
        .expect("user Submit turn must complete");
        assert_eq!(
            std::fs::read_to_string(&tracked_file).unwrap(),
            "mutated-turn-2\n"
        );
        spawned.session.send(ClientCommand::Undo).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(&tracked_file).unwrap(),
            "before-user-turn\n",
            "ClientCommand::Undo through SessionHandle must restore pre-turn snapshot"
        );

        // 4. `IpcServer` PeerDescriptor.model automatic sync via SessionSupervisor on `SwitchModel`.
        spawned
            .session
            .send(ClientCommand::SwitchModel {
                model: "switched-supervisor-model".into(),
                provider: None,
                api_base: None,
                api_key_env: None,
                reasoning_effort: None,
            })
            .await
            .unwrap();
        let peer_json = home
            .join("ipc")
            .join("peers")
            .join(format!("{}.json", spawned.session_id));
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(txt) = std::fs::read_to_string(&peer_json)
                    && let Ok(desc) = serde_json::from_str::<crate::ipc::PeerDescriptor>(&txt)
                    && desc.model == "switched-supervisor-model"
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("SessionSupervisor must sync PeerDescriptor.model on disk after SwitchModel");

        // 5. `QuerySessionState` emits normalized `SessionStateSnapshot` with replay messages.
        let mut bus_rx = spawned.session.subscribe();
        spawned
            .session
            .send(ClientCommand::QuerySessionState)
            .await
            .unwrap();
        let snap_ev = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(env) = bus_rx.recv().await
                    && let AgentEvent::SessionStateSnapshot {
                        model,
                        replay_messages,
                        ..
                    } = env.event
                {
                    return (model, replay_messages);
                }
            }
        })
        .await
        .expect("QuerySessionState must emit SessionStateSnapshot");
        assert_eq!(snap_ev.0, "switched-supervisor-model");
        assert!(
            snap_ev.1.iter().any(|m| m.role == "assistant" && m.text.contains("reply-2")),
            "SessionStateSnapshot must include normalized replay_messages"
        );

        let _ = spawned.session.send(ClientCommand::Shutdown).await;
        spawned.team_runtime.shutdown(Duration::from_secs(2)).await;
        if let Some(srv) = spawned.ipc_server {
            srv.shutdown().await;
        }
        let _ = spawned.worker.await;
    }

    #[tokio::test]
    async fn ipc_peer_updater_never_resurrects_file_after_shutdown_and_nested_depth_skips_autonomy()
    {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workdir = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&workdir).unwrap();

        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = UserSettings::default();
        let provider: Arc<dyn Provider> = Arc::new(MockSupervisorProvider {
            calls: Arc::new(AtomicUsize::new(0)),
            seen_inputs: Arc::new(StdMutex::new(Vec::new())),
            mutate_file: None,
        });
        let factory: better_providers::SharedProviderFactory =
            Arc::new(move |_| Arc::clone(&provider));

        // 1. Nested depth (`inherited_depth = 1`) with `enable_autonomy = true` must NOT open
        //    GoalStore or CronStore so child processes cannot hijack parent workspace durable loops.
        let nested_cfg = SessionConfig {
            model: "m1".into(),
            provider: ProviderKind::OpenAiChat,
            workdir: workdir.clone(),
            better_home_override: Some(home.clone()),
            auto_title: false,
            ..SessionConfig::default()
        };
        let nested_booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: nested_cfg,
            workdir: workdir.clone(),
            interactive: false,
            enable_autonomy: true,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 1,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: Some(Arc::clone(&factory)),
            ipc_client: None,
            initial_display_name: None,
            start_ipc: true,
        })
        .await
        .unwrap();
        assert!(nested_booted.goal_store.is_none());
        assert!(nested_booted.cron_store.is_none());

        let spawned = nested_booted.spawn();
        let ipc_srv = spawned.ipc_server.expect("IPC server must start");
        let updater = ipc_srv.peer_updater();
        let peer_json = home
            .join("ipc")
            .join("peers")
            .join(format!("{}.json", spawned.session_id));
        assert!(peer_json.is_file());

        // 2. Shut down IPC server, then invoke `updater.update_model(...)`: must NEVER resurrect `peer.json`.
        ipc_srv.shutdown().await;
        assert!(!peer_json.exists());
        updater.update_model("late-model-after-shutdown").await;
        assert!(
            !peer_json.exists(),
            "IpcPeerUpdater must never resurrect peers/<id>.json after IpcServer::shutdown()"
        );

        let _ = spawned.session.send(ClientCommand::Shutdown).await;
        spawned.team_runtime.shutdown(Duration::from_secs(2)).await;
        let _ = spawned.worker.await;
    }

    #[tokio::test]
    async fn goal_status_and_invalid_args_do_not_stall_active_goal_continuation() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workdir = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&workdir).unwrap();

        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = UserSettings::default();
        let calls = Arc::new(AtomicUsize::new(0));
        let provider: Arc<dyn Provider> = Arc::new(MockSupervisorProvider {
            calls: Arc::clone(&calls),
            seen_inputs: Arc::new(StdMutex::new(Vec::new())),
            mutate_file: None,
        });
        let factory: better_providers::SharedProviderFactory =
            Arc::new(move |_| Arc::clone(&provider));

        let cfg = SessionConfig {
            model: "goal-test".into(),
            provider: ProviderKind::OpenAiChat,
            workdir: workdir.clone(),
            better_home_override: Some(home.clone()),
            auto_title: false,
            ..SessionConfig::default()
        };
        let booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: cfg,
            workdir,
            interactive: true,
            enable_autonomy: true,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: Some(factory),
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await
        .unwrap();
        let spawned = booted.spawn();

        // Start a goal with budget=100 (each mock turn consumes 30 tokens -> 4 turns hit budget).
        assert!(
            spawned
                .session
                .execute_goal("--budget 100 keep progressing")
                .await
                .unwrap()
                .is_ok()
        );
        // Immediately spam `/goal status` and invalid `/goal --budget nope x` while active:
        // neither may stall continuation or brick `goal_min_completion_seq`.
        for _ in 0..5 {
            assert!(spawned.session.execute_goal("status").await.unwrap().is_ok());
            assert!(
                spawned
                    .session
                    .execute_goal("--budget notanumber x")
                    .await
                    .unwrap()
                    .is_err()
            );
        }

        // Goal must continue autonomously until BudgetLimited + wrap-up turn completes.
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if spawned.goal_store.as_ref().unwrap().get().is_some_and(|g| {
                    g.status == GoalStatus::BudgetLimited && g.budget_limit_prompted
                }) && !spawned.session.is_busy()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("read-only /goal status and typos must never stall active goal continuation");

        // Verify `RenameSession` immediately followed by `QuerySessionState` returns the updated
        // `display_name` (FIFO sync_barrier consistency), and `SetViewingLatest`/`AcknowledgeAttention`
        // work directly through `SessionHandle::send`.
        let mut bus_rx = spawned.session.subscribe();
        spawned
            .session
            .send(ClientCommand::RenameSession {
                name: "Barrier Verified".into(),
            })
            .await
            .unwrap();
        spawned
            .session
            .send(ClientCommand::QuerySessionState)
            .await
            .unwrap();
        let snap_name = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Ok(env) = bus_rx.recv().await
                    && let AgentEvent::SessionStateSnapshot { display_name, .. } = env.event
                {
                    break display_name;
                }
            }
        })
        .await
        .expect("QuerySessionState must emit SessionStateSnapshot");
        assert_eq!(snap_name, "Barrier Verified");

        // Verify `SetViewingLatest` + `AcknowledgeAttention` work via `SessionHandle::send`.
        spawned
            .session
            .send(ClientCommand::SetViewingLatest { viewing: false })
            .await
            .unwrap();
        spawned.attention.mark_work_started();
        spawned.session.reconcile_attention().await;
        assert!(spawned.attention.current().is_some());
        spawned
            .session
            .send(ClientCommand::AcknowledgeAttention {
                notification_id: None,
            })
            .await
            .unwrap();
        assert!(spawned.attention.current().is_none());

        let _ = spawned.session.send(ClientCommand::Shutdown).await;
        spawned.team_runtime.shutdown(Duration::from_secs(2)).await;
        let _ = spawned.worker.await;

        // Once the supervisor task has exited, `wait_for_turn_evaluated` for any future seq
        // must immediately return `false` instead of hanging forever.
        let waited = tokio::time::timeout(
            Duration::from_secs(2),
            spawned.session.wait_for_turn_evaluated(u64::MAX),
        )
        .await
        .expect("wait_for_turn_evaluated must not hang after supervisor shutdown");
        assert!(!waited);
    }
}
