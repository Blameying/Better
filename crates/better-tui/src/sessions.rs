//! Multi-session runtime registry for `better-tui`.
//! Manages live in-process sessions (each with its own `AgentEngine`, `TeamRuntime`,
//! `IpcServer`, and `SessionLock`), live subagent event streams, shared `board.json` /
//! mailbox snapshots, and external IPC peer discovery.

use anyhow::{Context, Result, anyhow};
use better_core::{AgentHandle, SessionConfig, SessionMetrics, TurnCompletion};
use better_protocol::{AgentEvent, ClientCommand, EventEnvelope, ReplayMessage};
use better_session::{
    AuthStore, CompletionItem, CronStore, ExternalCacheLookup, ExternalDirCache, ExternalQueryPlan,
    GoalStatus, GoalStore, SecretRedactor, SessionLock, SessionStore, SkillCatalog, UserSettings,
    WorkspaceFileIndex, complete_external_entries, plan_external_path_query, scan_external_dir,
};
use better_team::{
    AgentSnapshot, AttentionNotification, AttentionTransition, IncomingIpcMessage, IpcClient,
    IpcServer, LEADER_AGENT_NAME, MailboxMessage, PeerDescriptor, ResumeOverrides,
    SessionAttentionCoordinator, SessionBootRequest, SessionHandle, SessionOpenMode, TaskItem,
    TeamRuntime, boot_session_runtime, collect_extra_secrets,
};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock as StdRwLock};
use std::time::Duration;
use tokio::sync::{Notify, broadcast, watch};
use tokio::task::JoinHandle;

use crate::media::{AttachedImage, GalleryImage, load_gallery_image_from_base64};
use crate::transcript::{TranscriptBuffer, sanitize_single_line, truncate_chars};

/// Explicit CLI overrides forwarded to resumed initial sessions in `better tui`.
pub type TuiResumeOverrides = ResumeOverrides;

/// Launch configuration passed from `better-cli` into `better-tui::run_tui`.
#[derive(Clone)]
pub struct TuiLaunchConfig {
    pub better_home: PathBuf,
    pub auth: AuthStore,
    pub settings: UserSettings,
    pub base_cfg: SessionConfig,
    pub workdir: PathBuf,
    pub continue_last: bool,
    pub session_id: Option<String>,
    pub session_dir: Option<PathBuf>,
    pub explicit_team: Option<String>,
    pub ipc_auto_wake: bool,
    pub inherited_depth: u8,
    pub resume_overrides: TuiResumeOverrides,
}

/// Live stream state for a single managed subagent/teammate under a session.
pub struct SubagentStream {
    pub snapshot: AgentSnapshot,
    pub snapshot_rx: Option<watch::Receiver<AgentSnapshot>>,
    pub generation: u64,
    pub rx: Option<broadcast::Receiver<EventEnvelope>>,
    pub transcript: TranscriptBuffer,
}

/// One live managed Better session inside the TUI workspace.
pub struct LiveSession {
    pub session_id: String,
    pub display_name: String,
    pub session_dir: PathBuf,
    pub workdir: PathBuf,
    pub git_branch: Option<String>,
    pub model: String,
    pub provider: String,
    pub api_key_env: String,
    pub team_slug: String,
    pub session: SessionHandle,
    pub handle: AgentHandle,
    worker: Option<JoinHandle<()>>,
    wakeup_task: Option<JoinHandle<()>>,
    pub team_runtime: Arc<TeamRuntime>,
    pub ipc_server: Option<IpcServer>,
    _lock: SessionLock,
    lead_rx: broadcast::Receiver<EventEnvelope>,
    turn_completion_rx: watch::Receiver<Option<TurnCompletion>>,
    metrics_rx: watch::Receiver<SessionMetrics>,
    pub lead_transcript: TranscriptBuffer,
    pub subagents: HashMap<String, SubagentStream>,
    pub subagent_order: Vec<String>,
    pub tasks: Vec<TaskItem>,
    pub inbox_messages: Vec<MailboxMessage>,
    pub ipc_messages: Vec<IncomingIpcMessage>,
    pub skill_catalog: SkillCatalog,
    pub file_index: Arc<StdRwLock<WorkspaceFileIndex>>,
    file_index_refreshing: Arc<AtomicBool>,
    external_dir_cache: Arc<StdRwLock<ExternalDirCache>>,
    completion_notify: Arc<Notify>,
    pub goal_store: Arc<GoalStore>,
    pub cron_store: Arc<CronStore>,
    pub attention: Arc<SessionAttentionCoordinator>,
    attention_rx: watch::Receiver<Option<AttentionNotification>>,
    pub expanded: bool,
}

struct AtomicFlagReset(Arc<AtomicBool>);
impl Drop for AtomicFlagReset {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct ExternalScanGuard(Option<(Arc<StdRwLock<ExternalDirCache>>, PathBuf)>);
impl ExternalScanGuard {
    fn finish(mut self, entries: Vec<better_session::ExternalDirEntry>) {
        if let Some((cache, dir)) = self.0.take()
            && let Ok(mut guard) = cache.write()
        {
            guard.finish_scan(&dir, entries);
        }
    }
}
impl Drop for ExternalScanGuard {
    fn drop(&mut self) {
        if let Some((cache, dir)) = self.0.take()
            && let Ok(mut guard) = cache.write()
        {
            guard.cancel_scan(&dir);
        }
    }
}

impl LiveSession {
    /// Submit user text and optional image attachments to this session's lead agent via
    /// [`SessionHandle`], which handles `/skill` expansion, pre-turn `/undo` snapshots,
    /// `first_ctx` prepending, and attention state automatically.
    ///
    /// Returns an optional status toast explaining when the message was queued behind an
    /// active tool call or blocking `sync` subagent batch.
    pub async fn submit_to_lead(
        &mut self,
        text: String,
        images: &mut Vec<AttachedImage>,
    ) -> Result<Option<String>> {
        let trimmed = text.trim();
        if trimmed.is_empty() && images.is_empty() {
            return Ok(None);
        }
        let display_text = if trimmed.is_empty() {
            "Please analyze the attached image(s)."
        } else {
            trimmed
        };
        let protocol_images: Vec<better_protocol::ImageAttachment> =
            images.iter().map(|i| i.attachment.clone()).collect();
        let queued = self
            .session
            .submit_or_queue_user(display_text.to_string(), protocol_images)
            .await
            .map_err(|err| anyhow!("session `{}` engine channel closed: {err}", self.session_id))?;
        let queued_toast = if queued {
            let sync_running = self
                .subagents
                .values()
                .filter(|s| {
                    s.snapshot.mode == better_team::AgentMode::Sync
                        && s.snapshot.state == better_team::AgentState::Running
                })
                .count();
            if sync_running > 0 {
                Some(format!(
                    "Queued: waiting for {sync_running} sync subagent(s) to finish"
                ))
            } else {
                Some("Queued: lead will reply after current tool step".to_string())
            }
        } else {
            None
        };
        let sent_images = std::mem::take(images);
        self.lead_transcript
            .push_user_prompt_with_images(display_text, sent_images);
        self.lead_transcript.busy = true;
        Ok(queued_toast)
    }

    /// Send a direct message to a subagent/teammate (auto-resumes background subagents or wakes teammates).
    pub async fn send_to_subagent(&mut self, agent_id: &str, text: String) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }
        let prev_gen = self.subagents.get(agent_id).map(|s| s.generation);
        let res = self.session.message_subagent(agent_id, trimmed).await?;
        if let Some(sub) = self.subagents.get_mut(agent_id) {
            sub.transcript.push_user_prompt(trimmed);
        }
        // Authoritatively detect generation bumps (auto-resume) or detached streams.
        let current_gen = self.team_runtime.agent_generation(agent_id).await;
        let gen_changed = current_gen.is_some() && current_gen != prev_gen;
        let detached = self
            .subagents
            .get(agent_id)
            .map(|s| s.rx.is_none())
            .unwrap_or(true);
        if gen_changed || detached {
            self.ensure_subagent_subscription(agent_id, true).await;
        }
        Ok(res)
    }

    /// Explicitly rename this session via `SessionHandle` (persists & locks against auto-title).
    pub async fn rename(&mut self, name: String) -> Result<()> {
        self.session
            .send(ClientCommand::RenameSession { name })
            .await
            .map_err(|err| anyhow!("session `{}` engine channel closed: {err}", self.session_id))
    }

    /// Cancel active turn on lead (pausing any active `/goal`), or stop a specific subagent.
    pub async fn stop_target(&mut self, agent_id: Option<&str>) -> Result<String> {
        match agent_id {
            None => {
                let paused_goal = self.session.cancel_lead().await;
                if paused_goal {
                    Ok(format!(
                        "Cancelled active turn in `{}` (Goal paused)",
                        self.display_name
                    ))
                } else {
                    Ok(format!("Cancelled active turn in `{}`", self.display_name))
                }
            }
            Some(aid) => self.session.stop_subagent(aid, false).await,
        }
    }

    /// Drain all pending events from lead and all subscribed subagents without blocking.
    /// Returns `true` if any state changed and a redraw is needed.
    pub async fn drain_events(&mut self) -> bool {
        let mut changed = false;
        let mut new_subagents = Vec::new();
        let mut board_dirty = false;
        let mut mail_dirty = false;

        // 1. Drain authoritative buffered IPC messages BEFORE broadcast events so full
        //    `IncomingIpcMessage` records are never shadowed by truncated event previews.
        if let Some(ref srv) = self.ipc_server {
            let incoming = srv.take_unread_messages();
            if !incoming.is_empty() {
                changed = true;
                for msg in incoming {
                    upsert_ipc_message(&mut self.ipc_messages, msg, true);
                }
            }
        }

        // 2. Drain lead EventBus.
        loop {
            match self.lead_rx.try_recv() {
                Ok(env) => {
                    changed = true;
                    match &env.event {
                        AgentEvent::SubagentSpawned { agent_id, .. } => {
                            new_subagents.push(agent_id.clone());
                        }
                        AgentEvent::SubagentFinished { .. } => {
                            board_dirty = true;
                            mail_dirty = true;
                        }
                        AgentEvent::TaskBoardChanged { .. } => {
                            board_dirty = true;
                        }
                        AgentEvent::TeamMessage { .. } => {
                            mail_dirty = true;
                        }
                        AgentEvent::SessionRenamed { name, .. } => {
                            let clean = sanitize_single_line(name);
                            if !clean.is_empty() && clean != self.display_name {
                                self.display_name = clean;
                            }
                        }
                        AgentEvent::SessionAttentionRaised { .. }
                        | AgentEvent::SessionAttentionCleared { .. } => {}
                        AgentEvent::IpcMessageReceived {
                            from_session,
                            msg_id,
                            preview,
                        } => {
                            let synthetic = IncomingIpcMessage {
                                msg_id: msg_id.clone(),
                                from_session: from_session.clone(),
                                preview: preview.clone(),
                                wrapped_text: preview.clone(),
                                received_at: chrono::Utc::now().to_rfc3339(),
                            };
                            upsert_ipc_message(&mut self.ipc_messages, synthetic, false);
                        }
                        AgentEvent::ModelSwitched {
                            to_model,
                            to_provider,
                            api_key_env,
                            ..
                        } => {
                            self.model = to_model.clone();
                            self.provider = to_provider.clone();
                            if let Some(env_name) = api_key_env {
                                self.api_key_env = env_name.clone();
                            }
                        }
                        AgentEvent::MeterUpdated { .. } | AgentEvent::StatusSnapshot { .. } => {}
                        _ => {}
                    }
                    self.lead_transcript.apply_envelope(&env);
                }
                Err(broadcast::error::TryRecvError::Lagged(n)) => {
                    changed = true;
                    self.lead_transcript.push_notice(
                        "lag",
                        &format!("dropped {n} buffered events"),
                        true,
                    );
                }
                Err(broadcast::error::TryRecvError::Empty)
                | Err(broadcast::error::TryRecvError::Closed) => break,
            }
        }

        // 3. Pull authoritative non-lossy runtime metrics + turn completion from `SessionHandle`
        //    so broadcast lag can never leave cost, turn count, model, or busy state stale.
        //    (`SessionSupervisor` owns model sync, `/goal` billing/continuation, `/loop`, and
        //    idle `pending_inbox` wakeups automatically.)
        if self.metrics_rx.has_changed().unwrap_or(false) {
            let m = self.metrics_rx.borrow_and_update().clone();
            self.lead_transcript.total_cost_usd = m.cost_usd;
            self.lead_transcript.active_turn = m.turn;
            if !m.model.is_empty() {
                self.model = m.model;
            }
            if !m.provider.is_empty() {
                self.provider = m.provider;
            }
            if !m.api_key_env.is_empty() {
                self.api_key_env = m.api_key_env;
            }
            let clean_name = sanitize_single_line(&m.display_name);
            if !clean_name.is_empty() && clean_name != self.display_name {
                self.display_name = clean_name;
            }
            changed = true;
        }
        if self.turn_completion_rx.has_changed().unwrap_or(false)
            && let Some(comp) = self.turn_completion_rx.borrow_and_update().clone()
        {
            self.lead_transcript.last_status = Some(comp.status);
            changed = true;
        }
        let actual_busy = self.session.agent_handle().is_busy_or_has_inbox();
        if self.lead_transcript.busy != actual_busy {
            self.lead_transcript.busy = actual_busy;
            if !actual_busy {
                // Reconcile any streaming cursor left open if `EventBus` lagged past `TurnEnd`.
                self.lead_transcript.finalize_streaming_assistant();
            }
            changed = true;
        }

        for aid in new_subagents {
            self.ensure_subagent_subscription(&aid, false).await;
        }

        // 4. Pull authoritative subagent `watch::Receiver<AgentSnapshot>` updates and drain
        //    event streams (re-subscribing immediately on channel close).
        let mut closed_subagents = Vec::new();
        for (aid, sub) in &mut self.subagents {
            if let Some(ref mut srx) = sub.snapshot_rx
                && srx.has_changed().unwrap_or(false)
            {
                sub.snapshot = srx.borrow_and_update().clone();
                changed = true;
            }
            let mut hit_closed = false;
            if let Some(ref mut rx) = sub.rx {
                loop {
                    match rx.try_recv() {
                        Ok(env) => {
                            changed = true;
                            sub.transcript.apply_envelope(&env);
                        }
                        Err(broadcast::error::TryRecvError::Lagged(n)) => {
                            changed = true;
                            sub.transcript.push_notice(
                                "lag",
                                &format!("dropped {n} subagent events"),
                                true,
                            );
                        }
                        Err(broadcast::error::TryRecvError::Closed) => {
                            hit_closed = true;
                            break;
                        }
                        Err(broadcast::error::TryRecvError::Empty) => break,
                    }
                }
            }
            if hit_closed {
                sub.rx = None;
                closed_subagents.push(aid.clone());
            }
            if sub.snapshot.state != better_team::AgentState::Running
                && (sub.transcript.busy || hit_closed)
            {
                sub.transcript.busy = false;
                sub.transcript.finalize_streaming_assistant();
                changed = true;
            }
        }
        for aid in closed_subagents {
            self.ensure_subagent_subscription(&aid, true).await;
        }

        if board_dirty || mail_dirty {
            self.refresh_team_artifacts().await;
        }

        // Observe non-lossy attention watch updates produced by the runtime-owned watcher.
        if self.attention_rx.has_changed().unwrap_or(false) {
            let _ = self.attention_rx.borrow_and_update();
            changed = true;
        }

        changed
    }

    /// Force an immediate attention reconciliation pass (e.g. for tests or direct checks).
    pub async fn reconcile_attention(&self) -> bool {
        self.session.reconcile_attention().await
    }

    /// Refresh snapshots for all subagents, task board (`board.json`), and leader mailbox.
    /// Returns `true` only if any rendered state changed (prevents idle 2s repaints).
    pub async fn refresh_team_artifacts(&mut self) -> bool {
        let mut changed = false;
        let snapshots = self.team_runtime.list_agents_with_gen().await;
        let mut order = Vec::with_capacity(snapshots.len());
        for (current_gen, snap) in snapshots {
            let aid = snap.agent_id.clone();
            order.push(aid.clone());
            if let Some(existing) = self.subagents.get_mut(&aid) {
                let gen_bumped = current_gen != existing.generation;
                let reactivated = existing.snapshot.state.is_terminal() && snap.state.is_active();
                let needs_resub =
                    gen_bumped || reactivated || (existing.rx.is_none() && snap.state.is_active());
                let mut latest_snap = snap;
                if existing.snapshot_rx.is_none() || gen_bumped {
                    existing.snapshot_rx = self.team_runtime.subscribe_agent_snapshot(&aid).await;
                    // Read from the freshly subscribed watch receiver so no state transition
                    // between `list_agents_with_gen` and `subscribe` can be missed (TOCTOU fix).
                    if let Some(ref srx) = existing.snapshot_rx {
                        latest_snap = srx.borrow().clone();
                    }
                }
                if !existing.snapshot.same_as(&latest_snap) {
                    existing.snapshot = latest_snap;
                    if existing.snapshot.state != better_team::AgentState::Running
                        && existing.transcript.busy
                    {
                        existing.transcript.busy = false;
                        existing.transcript.finalize_streaming_assistant();
                    }
                    changed = true;
                }
                if needs_resub
                    && let Some((new_gen, new_rx)) =
                        self.team_runtime.subscribe_agent_events_with_gen(&aid).await
                {
                    existing.generation = new_gen;
                    existing.rx = Some(new_rx);
                    changed = true;
                }
            } else {
                let (generation, rx) =
                    match self.team_runtime.subscribe_agent_events_with_gen(&aid).await {
                        Some((g, r)) => (g, Some(r)),
                        None => (current_gen, None),
                    };
                let snapshot_rx = self.team_runtime.subscribe_agent_snapshot(&aid).await;
                let latest_snap = snapshot_rx
                    .as_ref()
                    .map(|srx| srx.borrow().clone())
                    .unwrap_or(snap);
                let mut transcript = TranscriptBuffer::new();
                transcript.push_notice(
                    "subagent",
                    &format!(
                        "{} ({}) · {}",
                        latest_snap.role,
                        latest_snap.mode.as_str(),
                        latest_snap.workdir.display()
                    ),
                    false,
                );
                self.subagents.insert(
                    aid,
                    SubagentStream {
                        snapshot: latest_snap,
                        snapshot_rx,
                        generation,
                        rx,
                        transcript,
                    },
                );
                changed = true;
            }
        }
        if self.subagent_order != order {
            self.subagent_order = order;
            changed = true;
        }

        if let Ok(tasks) = self.team_runtime.task_board().list_tasks().await
            && self.tasks != tasks
        {
            self.tasks = tasks;
            changed = true;
        }

        if let Ok(msgs) = self
            .team_runtime
            .mailbox()
            .list_all(LEADER_AGENT_NAME)
            .await
            && self.inbox_messages != msgs
        {
            self.inbox_messages = msgs;
            changed = true;
        }
        changed
    }

    async fn ensure_subagent_subscription(&mut self, agent_id: &str, force_resub: bool) {
        let needs_sub = force_resub
            || self
                .subagents
                .get(agent_id)
                .map(|s| s.rx.is_none())
                .unwrap_or(true);
        let new_sub = if needs_sub {
            self.team_runtime
                .subscribe_agent_events_with_gen(agent_id)
                .await
        } else {
            None
        };
        // Subscribe snapshot watch FIRST, then read the current snapshot from it so rapid
        // state transitions before subscribe can never be marked seen-and-stale (TOCTOU fix).
        let new_snap_rx = self.team_runtime.subscribe_agent_snapshot(agent_id).await;
        let snap = if let Some(ref srx) = new_snap_rx {
            srx.borrow().clone()
        } else {
            match self.team_runtime.agent_status(agent_id).await {
                Ok(s) => s,
                Err(_) => return,
            }
        };

        if let Some(existing) = self.subagents.get_mut(agent_id) {
            existing.snapshot = snap;
            if existing.snapshot.state != better_team::AgentState::Running
                && existing.transcript.busy
            {
                existing.transcript.busy = false;
                existing.transcript.finalize_streaming_assistant();
            }
            if new_snap_rx.is_some() {
                existing.snapshot_rx = new_snap_rx;
            }
            if let Some((new_gen, new_rx)) = new_sub {
                existing.generation = new_gen;
                existing.rx = Some(new_rx);
            }
        } else {
            let (generation, rx) = match new_sub {
                Some((g, r)) => (g, Some(r)),
                None => (0, None),
            };
            let mut transcript = TranscriptBuffer::new();
            transcript.push_notice(
                "subagent",
                &format!(
                    "{} ({}) · {}",
                    snap.role,
                    snap.mode.as_str(),
                    snap.workdir.display()
                ),
                false,
            );
            self.subagents.insert(
                agent_id.to_string(),
                SubagentStream {
                    snapshot: snap,
                    snapshot_rx: new_snap_rx,
                    generation,
                    rx,
                    transcript,
                },
            );
            if !self.subagent_order.iter().any(|s| s == agent_id) {
                self.subagent_order.push(agent_id.to_string());
                self.subagent_order.sort();
            }
        }
    }

    pub fn active_worktree_count(&self) -> usize {
        self.subagents
            .values()
            .filter(|s| s.snapshot.worktree_path.is_some())
            .count()
    }

    pub fn task_counts(&self) -> (usize, usize) {
        let done = self
            .tasks
            .iter()
            .filter(|t| matches!(t.status, better_team::TaskStatus::Completed))
            .count();
        (done, self.tasks.len())
    }

    pub fn total_cost_usd(&self) -> f64 {
        let sub_cost: f64 = self.subagents.values().map(|s| s.snapshot.cost_usd).sum();
        self.handle.metrics().cost_usd + sub_cost
    }

    /// Trigger a non-blocking background scan of this session's `workdir` when the cached
    /// file index is stale (never blocks the UI render loop).
    pub fn trigger_file_index_refresh(&self) {
        let stale = self
            .file_index
            .read()
            .map(|idx| idx.is_stale())
            .unwrap_or(true);
        if !stale {
            return;
        }
        if self
            .file_index_refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let workdir = self.workdir.clone();
        let store = Arc::clone(&self.file_index);
        let flag = Arc::clone(&self.file_index_refreshing);
        let notify = Arc::clone(&self.completion_notify);
        tokio::task::spawn_blocking(move || {
            let _reset = AtomicFlagReset(flag);
            let scanned = WorkspaceFileIndex::scan_workdir(&workdir);
            if let Ok(mut guard) = store.write() {
                *guard = scanned;
            }
            notify.notify_one();
        });
    }

    fn trigger_external_dir_scan(&self, dir: PathBuf) -> bool {
        let started = self
            .external_dir_cache
            .write()
            .map(|mut cache| cache.try_begin_scan(&dir))
            .unwrap_or(false);
        if !started {
            return false;
        }
        let cache = Arc::clone(&self.external_dir_cache);
        let notify = Arc::clone(&self.completion_notify);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let guard = ExternalScanGuard(Some((cache, dir.clone())));
            handle.spawn_blocking(move || {
                let entries = scan_external_dir(&dir);
                guard.finish(entries);
                notify.notify_one();
            });
            false
        } else {
            let guard = ExternalScanGuard(Some((cache, dir.clone())));
            let entries = scan_external_dir(&dir);
            guard.finish(entries);
            true
        }
    }

    /// Query cached workspace files or external filesystem paths (`@../`, `@/`, `@~/`)
    /// matching `@query` (triggers an async background scan if missing or stale).
    pub fn complete_files(&self, query: &str, limit: usize) -> Vec<CompletionItem> {
        if let Some(plan) = plan_external_path_query(query, &self.workdir) {
            return match plan {
                ExternalQueryPlan::Instant(mut items) => {
                    items.truncate(limit);
                    items
                }
                ExternalQueryPlan::ScanDir(target) => {
                    let lookup = self
                        .external_dir_cache
                        .read()
                        .map(|cache| cache.lookup(&target.parent_fs))
                        .unwrap_or(ExternalCacheLookup::Miss);
                    match lookup {
                        ExternalCacheLookup::Fresh(entries) => {
                            complete_external_entries(&target, &entries, limit)
                        }
                        ExternalCacheLookup::Stale(entries) => {
                            self.trigger_external_dir_scan(target.parent_fs.clone());
                            complete_external_entries(&target, &entries, limit)
                        }
                        ExternalCacheLookup::Miss => {
                            if self.trigger_external_dir_scan(target.parent_fs.clone())
                                && let Ok(cache) = self.external_dir_cache.read()
                                && let ExternalCacheLookup::Fresh(entries)
                                | ExternalCacheLookup::Stale(entries) =
                                    cache.lookup(&target.parent_fs)
                            {
                                return complete_external_entries(&target, &entries, limit);
                            }
                            Vec::new()
                        }
                    }
                }
            };
        }
        self.trigger_file_index_refresh();
        self.file_index
            .read()
            .map(|idx| idx.complete_files(query, limit))
            .unwrap_or_default()
    }

    /// Poll scheduled `/loop` / cron jobs for this session and fire at most one due task
    /// when the lead agent is idle (delegated directly to `SessionHandle`).
    pub async fn tick_scheduled_tasks(&mut self) -> bool {
        self.session.tick_scheduled_tasks().await
    }

    /// Collect human-readable reasons why closing this session requires confirmation.
    pub fn active_work_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.lead_transcript.busy || self.handle.is_busy() {
            reasons.push(format!("`{}` lead turn is currently running", self.display_name));
        }
        let active_subs = self
            .subagents
            .values()
            .filter(|sub| sub.snapshot.state == better_team::AgentState::Running)
            .count();
        if active_subs > 0 {
            reasons.push(format!("{active_subs} running subagent(s)"));
        }
        if let Some(goal) = self.goal_store.get()
            && goal.status == GoalStatus::Active
        {
            reasons.push(format!(
                "active /goal ({}/{})",
                goal.turns_executed,
                better_session::MAX_GOAL_TURNS
            ));
        }
        let loops = self.cron_store.active_count();
        if loops > 0 {
            reasons.push(format!("{loops} active /loop scheduled job(s)"));
        }
        reasons
    }

    pub fn has_active_work(&self) -> bool {
        !self.active_work_reasons().is_empty()
    }

    /// Gracefully cancel, shut down engine, subagents, teammates, and IPC server.
    pub async fn shutdown(mut self, store: &SessionStore) {
        if let Some(wakeup) = self.wakeup_task.take() {
            wakeup.abort();
        }
        let _ = self.session.cancel_lead().await;
        let _ = tokio::time::timeout(
            Duration::from_secs(1),
            self.session.send(ClientCommand::Shutdown),
        )
        .await;
        // Cancel once more after `Shutdown` is queued in case a `/loop` or inbox turn slipped in.
        self.handle.cancel_active_turn();
        // Unregister IPC socket immediately so other sessions / external peer lists stop seeing
        // this closing session right away rather than waiting up to 3s on subagent teardown.
        if let Some(srv) = self.ipc_server.take() {
            srv.shutdown().await;
        }
        self.team_runtime.shutdown(Duration::from_secs(3)).await;
        if let Some(worker) = self.worker.take() {
            let abort_handle = worker.abort_handle();
            if tokio::time::timeout(Duration::from_secs(3), worker)
                .await
                .is_err()
            {
                abort_handle.abort();
            }
        }
        let home = store.home.clone();
        let sdir = self.session_dir.clone();
        let _ = tokio::task::spawn_blocking(move || {
            let st = SessionStore::new(home);
            let _ = st.touch_session(&sdir);
        })
        .await;
    }
}

impl Drop for LiveSession {
    fn drop(&mut self) {
        if let Some(wakeup) = self.wakeup_task.take() {
            wakeup.abort();
        }
        // Always cancel TeamRuntime synchronously on ungraceful drop/panic so subagents and
        // persistent teammates never continue burning paid API calls.
        self.team_runtime.cancel_all_sync();
        if let Some(worker) = self.worker.take() {
            self.handle.cancel_active_turn();
            worker.abort();
        }
    }
}

fn upsert_ipc_message(list: &mut Vec<IncomingIpcMessage>, msg: IncomingIpcMessage, prefer_new: bool) {
    if let Some(existing) = list.iter_mut().find(|m| m.msg_id == msg.msg_id) {
        if prefer_new {
            *existing = msg;
        }
        return;
    }
    list.push(msg);
    if list.len() > 100 {
        let drop_n = list.len() - 100;
        list.drain(0..drop_n);
    }
}

/// Source metadata for a unified BoardInbox inbox item (team mailbox or external IPC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InboxItemSource {
    Mailbox { from: String, to: String },
    Ipc { from_session: String },
}

/// Unified chronological entry displayed in the BoardInbox Inbox pane.
#[derive(Debug, Clone)]
pub struct InboxItem {
    pub ts_ms: i64,
    pub time_label: String,
    pub source: InboxItemSource,
    pub summary: String,
    pub full_body: String,
}

/// Unified chronological entry displayed in an ExternalPeer two-way conversation pane.
#[derive(Debug, Clone)]
pub struct PeerChatEntry {
    pub ts_ms: i64,
    pub time_label: String,
    pub outbound: bool,
    pub sender_label: String,
    pub body: String,
}

fn parse_rfc3339_ms(raw: &str) -> (i64, String) {
    if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(raw) {
        let utc = dt.with_timezone(&chrono::Utc);
        return (utc.timestamp_millis(), utc.format("%H:%M:%S").to_string());
    }
    let fallback = sanitize_single_line(raw.get(11..19).unwrap_or(raw));
    (0, fallback)
}

/// Merge a session's mailbox messages and inbound external IPC messages into a single
/// newest-first chronological stream so BoardInbox rendering and selection stay identical.
pub fn merged_inbox_items(sess: &LiveSession) -> Vec<InboxItem> {
    let mut items = Vec::with_capacity(sess.inbox_messages.len() + sess.ipc_messages.len());
    for msg in &sess.inbox_messages {
        let ts_ms = msg.ts_ms as i64;
        let time_label = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(ts_ms)
            .map(|dt| dt.format("%H:%M:%S").to_string())
            .unwrap_or_else(|| "--:--:--".to_string());
        let (summary, full_body) = match &msg.kind {
            better_team::MailboxKind::Text { text, summary } => (
                summary.as_deref().unwrap_or(text.as_str()).to_string(),
                text.clone(),
            ),
            better_team::MailboxKind::IdleNotification {
                summary,
                completed_task_id,
            } => {
                let s = format!(
                    "idle{}",
                    completed_task_id
                        .map(|id| format!(" (done #{id})"))
                        .or_else(|| summary.as_ref().map(|s| format!(": {s}")))
                        .unwrap_or_default()
                );
                (s.clone(), s)
            }
            better_team::MailboxKind::ShutdownRequest { reason, .. } => {
                let s = format!("shutdown_req: {reason}");
                (s.clone(), s)
            }
            better_team::MailboxKind::ShutdownResponse { approve, reason, .. } => {
                let s = format!(
                    "shutdown_resp({}): {}",
                    if *approve { "ok" } else { "no" },
                    reason.as_deref().unwrap_or("")
                );
                (s.clone(), s)
            }
            better_team::MailboxKind::TaskAssignment { task_id, subject } => {
                let s = format!("assign #{task_id}: {subject}");
                (s.clone(), s)
            }
        };
        items.push(InboxItem {
            ts_ms,
            time_label,
            source: InboxItemSource::Mailbox {
                from: msg.from.clone(),
                to: msg.to.clone(),
            },
            summary,
            full_body,
        });
    }
    for ipc in &sess.ipc_messages {
        let (ts_ms, time_label) = parse_rfc3339_ms(&ipc.received_at);
        let full = if ipc.wrapped_text.trim().is_empty() {
            ipc.preview.clone()
        } else {
            ipc.wrapped_text.clone()
        };
        items.push(InboxItem {
            ts_ms,
            time_label,
            source: InboxItemSource::Ipc {
                from_session: ipc.from_session.clone(),
            },
            summary: ipc.preview.clone(),
            full_body: full,
        });
    }
    // Newest first (stable tie-break preserves insertion order).
    items.sort_by_key(|a| std::cmp::Reverse(a.ts_ms));
    items
}

/// Outbound IPC message sent from this TUI to an external peer session.
#[derive(Debug, Clone)]
pub struct OutgoingPeerMessage {
    pub ts_ms: i64,
    pub sent_at: String,
    pub from_session_id: String,
    pub from_name: String,
    pub text: String,
}

/// Manages all live in-process sessions plus external local IPC peers.
pub struct SessionRegistry {
    pub launch: TuiLaunchConfig,
    pub store: SessionStore,
    pub sessions: Vec<LiveSession>,
    pub external_peers: Vec<PeerDescriptor>,
    /// Peer session IDs whose `workdir` was verified off-thread as an existing directory.
    pub external_peer_valid_workdirs: HashSet<String>,
    /// Chronological outbound messages sent to external peers (keyed by peer `session_id`).
    pub external_peer_outgoing: HashMap<String, Vec<OutgoingPeerMessage>>,
    pub ipc_client: Arc<IpcClient>,
    pub git_branch: Option<String>,
    pub completion_notify: Arc<Notify>,
    pub runtime_notify: Arc<Notify>,
    /// Cached secret redactor refreshed off-thread on startup and provider switches so prompt
    /// submission on the UI loop never blocks on `auth.json` disk reads.
    cached_redactor: SecretRedactor,
    /// In-flight background session shutdowns keyed by `session_id` (awaited before reopening
    /// the same session or during `shutdown_all`).
    closing_sessions: HashMap<String, tokio::task::JoinHandle<()>>,
}

impl SessionRegistry {
    pub async fn init(launch: TuiLaunchConfig) -> Result<Self> {
        let store = SessionStore::new(launch.better_home.clone());
        let ipc_client = Arc::new(IpcClient::new(store.home.clone()));
        let wd_for_git = launch.workdir.clone();
        let auth_for_redactor = launch.auth.clone();
        let base_key_env = launch.base_cfg.api_key_env.clone();
        let (git_branch, cached_redactor) = tokio::task::spawn_blocking(move || {
            let branch = detect_git_branch(&wd_for_git);
            let extra = collect_extra_secrets(&auth_for_redactor, &[base_key_env.as_str()]);
            let redactor = SecretRedactor::from_auth_and_env(Some(&auth_for_redactor), &extra);
            (branch, redactor)
        })
        .await
        .unwrap_or_else(|_| (None, SecretRedactor::from_auth_and_env(None, &[])));
        let mut reg = Self {
            launch,
            store,
            sessions: Vec::new(),
            external_peers: Vec::new(),
            external_peer_valid_workdirs: HashSet::new(),
            external_peer_outgoing: HashMap::new(),
            ipc_client,
            git_branch,
            completion_notify: Arc::new(Notify::new()),
            runtime_notify: Arc::new(Notify::new()),
            cached_redactor,
            closing_sessions: HashMap::new(),
        };
        reg.open_initial_session().await?;
        reg.refresh_redactor().await;
        reg.refresh_external_peers().await;
        Ok(reg)
    }

    /// Refresh the cached `SecretRedactor` off the Tokio worker thread after session/provider changes.
    pub async fn refresh_redactor(&mut self) {
        let auth = self.launch.auth.clone();
        let mut key_envs: Vec<String> = vec![self.launch.base_cfg.api_key_env.clone()];
        for sess in &self.sessions {
            if !key_envs.iter().any(|e| e == &sess.api_key_env) {
                key_envs.push(sess.api_key_env.clone());
            }
        }
        if let Ok(redactor) = tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = key_envs.iter().map(String::as_str).collect();
            let extra = collect_extra_secrets(&auth, &refs);
            SecretRedactor::from_auth_and_env(Some(&auth), &extra)
        })
        .await
        {
            self.cached_redactor = redactor;
        }
    }

    async fn open_initial_session(&mut self) -> Result<()> {
        let l = self.launch.clone();
        let sess = self
            .boot_session(
                SessionOpenMode::Resolve {
                    continue_last: l.continue_last,
                    session_id: l.session_id,
                    session_dir: l.session_dir,
                },
                l.workdir,
                None,
                l.explicit_team,
                l.resume_overrides,
            )
            .await?;
        self.sessions.push(sess);
        Ok(())
    }

    /// Create a brand-new live independent session inside the TUI.
    pub async fn spawn_new_session(
        &mut self,
        label: Option<String>,
        workdir_override: Option<PathBuf>,
    ) -> Result<usize> {
        let workdir = workdir_override.unwrap_or_else(|| self.launch.workdir.clone());
        let sess = self
            .boot_session(
                SessionOpenMode::Resolve {
                    continue_last: false,
                    session_id: None,
                    session_dir: None,
                },
                workdir,
                label,
                None,
                ResumeOverrides::default(),
            )
            .await?;
        self.sessions.push(sess);
        self.refresh_redactor().await;
        Ok(self.sessions.len() - 1)
    }

    /// Resume a persisted historical session inside the TUI by `session_id`.
    /// Returns the live session index (reusing the existing index if already open).
    pub async fn resume_existing_session(
        &mut self,
        session_id: String,
        workdir: PathBuf,
    ) -> Result<usize> {
        if let Some(existing_idx) = self
            .sessions
            .iter()
            .position(|s| s.session_id == session_id)
        {
            return Ok(existing_idx);
        }
        if let Some(closing) = self.closing_sessions.remove(&session_id) {
            let _ = closing.await;
        }
        let sess = self
            .boot_session(
                SessionOpenMode::Resolve {
                    continue_last: false,
                    session_id: Some(session_id),
                    session_dir: None,
                },
                workdir,
                None,
                None,
                ResumeOverrides::default(),
            )
            .await?;
        self.sessions.push(sess);
        self.refresh_redactor().await;
        Ok(self.sessions.len() - 1)
    }

    /// Close a single live session, detaching graceful shutdown onto a tracked background task so
    /// the TUI event loop remains responsive while `SessionLock`, subagents, and IPC shut down.
    pub async fn close_session(&mut self, idx: usize) -> Result<String> {
        if idx >= self.sessions.len() {
            anyhow::bail!("session index {idx} out of bounds");
        }
        if self.sessions.len() <= 1 {
            anyhow::bail!("cannot close the last remaining session");
        }
        self.closing_sessions.retain(|_, handle| !handle.is_finished());
        let sess = self.sessions.remove(idx);
        let closed_name = sess.display_name.clone();
        let sid = sess.session_id.clone();
        let home = self.store.home.clone();
        let handle = tokio::spawn(async move {
            let store = SessionStore::new(home);
            sess.shutdown(&store).await;
        });
        self.closing_sessions.insert(sid, handle);
        Ok(closed_name)
    }

    async fn boot_session(
        &self,
        open_mode: SessionOpenMode,
        workdir: PathBuf,
        custom_label: Option<String>,
        explicit_team: Option<String>,
        resume_overrides: ResumeOverrides,
    ) -> Result<LiveSession> {
        let booted = boot_session_runtime(SessionBootRequest {
            store: &self.store,
            auth: &self.launch.auth,
            settings: &self.launch.settings,
            base_cfg: self.launch.base_cfg.clone(),
            workdir,
            interactive: true,
            enable_autonomy: true,
            open_mode,
            initial_display_name: custom_label,
            explicit_team,
            ipc_auto_wake: self.launch.ipc_auto_wake,
            inherited_depth: self.launch.inherited_depth,
            resume_overrides,
            provider_factory: None,
            ipc_client: Some(Arc::clone(&self.ipc_client)),
            start_ipc: true,
        })
        .await?;

        let mut lead_transcript = TranscriptBuffer::new();
        lead_transcript.active_turn = booted.engine.meta.turn;
        if booted.engine.meta.cost_known && booted.engine.meta.cost_usd.is_finite() {
            lead_transcript.total_cost_usd = booted.engine.meta.cost_usd;
        }
        lead_transcript.push_notice(
            if booted.resumed { "resumed" } else { "session" },
            &format!(
                "{} · {}/{} · {}",
                booted.session_id,
                booted.provider,
                booted.model,
                booted.workdir.display()
            ),
            false,
        );
        if booted.resumed && !booted.replay_messages.is_empty() {
            let raw_replay = booted.replay_messages.clone();
            let decoded = tokio::task::spawn_blocking(move || decode_replay_messages(raw_replay))
                .await
                .unwrap_or_default();
            for (is_user, text, images) in decoded {
                if is_user {
                    lead_transcript.push_user_prompt_with_gallery(&text, images);
                } else {
                    lead_transcript.apply_event(&AgentEvent::AssistantMessage { turn: 0, text });
                }
            }
        }
        if let Some(ref warn) = booted.ipc_warn {
            lead_transcript.push_notice("ipc", warn, true);
        }
        if booted.resumed
            && let Some(ref goal_store) = booted.goal_store
            && let Some(goal) = goal_store.get()
            && goal.status != GoalStatus::Complete
        {
            lead_transcript.push_notice(
                "goal",
                &format!(
                    "Resumed goal [{} · {}/{}]: {}",
                    goal.status.label(),
                    goal.turns_executed,
                    better_session::MAX_GOAL_TURNS,
                    truncate_chars(&goal.objective, 90)
                ),
                false,
            );
        }

        let spawned = booted.spawn();
        let skill_catalog = (*spawned.skill_catalog).clone();
        let turn_completion_rx = spawned.session.subscribe_turn_completion();
        let metrics_rx = spawned.session.subscribe_metrics();
        let goal_store = spawned.goal_store.unwrap_or_else(GoalStore::in_memory);
        let cron_store = spawned.cron_store.unwrap_or_else(|| {
            CronStore::open(&spawned.workdir, false, SecretRedactor::default())
        });

        let display_name = sanitize_single_line(&spawned.display_name);

        let wd_for_git = spawned.workdir.clone();
        let session_git_branch =
            tokio::task::spawn_blocking(move || detect_git_branch(&wd_for_git))
                .await
                .ok()
                .flatten();

        let wakeup_task = spawn_session_wakeup_bridge(
            spawned.handle.subscribe_activity(),
            spawned.handle.subscribe_metrics(),
            spawned.handle.subscribe_turn_completion(),
            spawned.attention.subscribe(),
            spawned.team_runtime.subscribe_activity(),
            spawned
                .ipc_server
                .as_ref()
                .map(IpcServer::subscribe_activity),
            Arc::clone(&self.runtime_notify),
        );
        let mut live = LiveSession {
            session_id: spawned.session_id,
            display_name,
            session_dir: spawned.session_dir,
            workdir: spawned.workdir,
            git_branch: session_git_branch,
            model: spawned.model,
            provider: spawned.provider,
            api_key_env: spawned.api_key_env,
            team_slug: spawned.team_slug,
            session: spawned.session,
            handle: spawned.handle,
            worker: Some(spawned.worker),
            wakeup_task: Some(wakeup_task),
            team_runtime: spawned.team_runtime,
            ipc_server: spawned.ipc_server,
            _lock: spawned.lock,
            lead_rx: spawned.lead_rx,
            turn_completion_rx,
            metrics_rx,
            lead_transcript,
            subagents: HashMap::new(),
            subagent_order: Vec::new(),
            tasks: Vec::new(),
            inbox_messages: Vec::new(),
            ipc_messages: Vec::new(),
            skill_catalog,
            file_index: Arc::new(StdRwLock::new(WorkspaceFileIndex::default())),
            file_index_refreshing: Arc::new(AtomicBool::new(false)),
            external_dir_cache: Arc::new(StdRwLock::new(ExternalDirCache::default())),
            completion_notify: Arc::clone(&self.completion_notify),
            goal_store,
            cron_store,
            attention_rx: spawned.attention.subscribe(),
            attention: spawned.attention,
            expanded: true,
        };
        live.trigger_file_index_refresh();
        live.refresh_team_artifacts().await;
        Ok(live)
    }

    /// Access the shared runtime activity notifier woken immediately whenever any live session,
    /// subagent, metrics/completion/attention watch channel, or inbound IPC server emits updates.
    pub fn runtime_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.runtime_notify)
    }

    pub async fn drain_all_events(&mut self) -> bool {
        let mut changed = false;
        let mut env_changed = false;
        for sess in &mut self.sessions {
            let prev_env = sess.api_key_env.clone();
            if sess.drain_events().await {
                changed = true;
            }
            if sess.api_key_env != prev_env {
                env_changed = true;
            }
        }
        if env_changed {
            self.refresh_redactor().await;
        }
        changed
    }

    /// Report per-session viewport visibility ("viewing latest message") to each decoupled
    /// [`SessionAttentionCoordinator`], returning `true` if any active reminder was cleared.
    pub fn sync_attention_view_state<F>(&self, mut is_viewing: F) -> bool
    where
        F: FnMut(usize) -> bool,
    {
        let mut cleared_any = false;
        for (idx, sess) in self.sessions.iter().enumerate() {
            if matches!(
                sess.attention.set_viewing_latest(is_viewing(idx)),
                Some(AttentionTransition::Cleared { .. })
            ) {
                cleared_any = true;
            }
        }
        cleared_any
    }

    /// Return all sessions that currently have an active completion attention reminder, ordered
    /// oldest-first by creation timestamp.
    pub fn active_attention_notifications(&self) -> Vec<(usize, String, AttentionNotification)> {
        let mut alerts: Vec<(usize, String, AttentionNotification)> = self
            .sessions
            .iter()
            .enumerate()
            .filter_map(|(idx, sess)| {
                sess.attention
                    .current()
                    .map(|notif| (idx, sess.display_name.clone(), notif))
            })
            .collect();
        alerts.sort_by_key(|(idx, _, n)| (n.created_at_ms, *idx, n.id));
        alerts
    }

    pub async fn tick_all_scheduled_tasks(&mut self) -> bool {
        self.tick_all_scheduled_tasks_except(None).await
    }

    /// Trust `workdir` persistently off the UI thread, refresh cached `UserSettings`, and
    /// synchronize all live sessions sharing `workdir` via `SessionHandle::sync_after_trust`.
    pub async fn trust_workdir(&mut self, workdir: &Path) -> Result<()> {
        let home = self.store.home.clone();
        let wd = workdir.to_path_buf();
        let session_workdirs: Vec<(usize, PathBuf)> = self
            .sessions
            .iter()
            .enumerate()
            .map(|(idx, s)| (idx, s.workdir.clone()))
            .collect();
        let (prev_trusted, settings) = tokio::task::spawn_blocking(move || {
            let store = SessionStore::new(home);
            let target_canon = std::fs::canonicalize(&wd).unwrap_or_else(|_| wd.clone());
            let prev = store.load_settings().ok();
            let prev_trusted: Vec<(usize, bool)> = session_workdirs
                .iter()
                .filter_map(|(idx, sw)| {
                    let sc = std::fs::canonicalize(sw).unwrap_or_else(|_| sw.clone());
                    if sc.starts_with(&target_canon) {
                        let was = prev.as_ref().is_some_and(|st| store.is_trusted(st, sw));
                        Some((*idx, was))
                    } else {
                        None
                    }
                })
                .collect();
            store.trust_dir(&wd)?;
            let settings = store.load_settings()?;
            Ok::<_, anyhow::Error>((prev_trusted, settings))
        })
        .await
        .context("trust_workdir task panicked")??;
        self.launch.settings = settings.clone();
        for (idx, was_trusted) in prev_trusted {
            if let Some(sess) = self.sessions.get(idx) {
                sess.session.sync_after_trust(was_trusted, &settings).await;
            }
        }
        Ok(())
    }

    pub async fn tick_all_scheduled_tasks_except(
        &mut self,
        skip_session_idx: Option<usize>,
    ) -> bool {
        let mut changed = false;
        for (idx, sess) in self.sessions.iter_mut().enumerate() {
            if skip_session_idx == Some(idx) {
                continue;
            }
            if sess.tick_scheduled_tasks().await {
                changed = true;
            }
        }
        changed
    }

    pub async fn refresh_all_artifacts(&mut self) -> bool {
        let mut changed = false;
        for sess in &mut self.sessions {
            if sess.refresh_team_artifacts().await {
                changed = true;
            }
        }
        if self.refresh_external_peers().await {
            changed = true;
        }
        changed
    }

    pub async fn refresh_external_peers(&mut self) -> bool {
        self.closing_sessions.retain(|_, handle| !handle.is_finished());
        let own_ids: HashSet<&str> = self
            .sessions
            .iter()
            .map(|s| s.session_id.as_str())
            .chain(self.closing_sessions.keys().map(String::as_str))
            .collect();
        if let Ok(peers) = self.ipc_client.list_live_peers().await {
            let filtered: Vec<PeerDescriptor> = peers
                .into_iter()
                .filter(|p| !own_ids.contains(p.session_id.as_str()))
                .collect();
            let changed = self.external_peers != filtered;
            if changed {
                let probes: Vec<(String, PathBuf)> = filtered
                    .iter()
                    .map(|p| (p.session_id.clone(), PathBuf::from(&p.workdir)))
                    .collect();
                let valid = tokio::task::spawn_blocking(move || {
                    probes
                        .into_iter()
                        .filter(|(_, p)| p.is_dir())
                        .map(|(id, _)| id)
                        .collect::<HashSet<String>>()
                })
                .await
                .unwrap_or_default();
                self.external_peer_valid_workdirs = valid;
                self.external_peers = filtered;
            }
            return changed;
        }
        false
    }

    pub fn is_external_peer_online(&self, peer_session_id: &str) -> bool {
        self.external_peers
            .iter()
            .any(|p| p.session_id == peer_session_id)
    }

    pub fn external_peer_label<'a>(&'a self, peer_session_id: &'a str) -> &'a str {
        self.external_peers
            .iter()
            .find(|p| p.session_id == peer_session_id)
            .map(PeerDescriptor::label)
            .unwrap_or(peer_session_id)
    }

    /// Merge outbound messages sent to `peer_session_id` with inbound IPC messages received from it
    /// across all live TUI sessions, sorted chronologically oldest-first.
    pub fn peer_conversation(&self, peer_session_id: &str) -> Vec<PeerChatEntry> {
        let mut entries = Vec::new();
        if let Some(sent) = self.external_peer_outgoing.get(peer_session_id) {
            for m in sent {
                let time_label = chrono::DateTime::<chrono::Utc>::from_timestamp_millis(m.ts_ms)
                    .map(|dt| dt.format("%H:%M:%S").to_string())
                    .unwrap_or_else(|| "--:--:--".to_string());
                entries.push(PeerChatEntry {
                    ts_ms: m.ts_ms,
                    time_label,
                    outbound: true,
                    sender_label: m.from_name.clone(),
                    body: m.text.clone(),
                });
            }
        }
        let peer_label = self.external_peer_label(peer_session_id).to_string();
        let mut seen_msg_ids: HashSet<&str> = HashSet::new();
        for sess in &self.sessions {
            for m in &sess.ipc_messages {
                if m.from_session != peer_session_id || !seen_msg_ids.insert(m.msg_id.as_str()) {
                    continue;
                }
                let (ts_ms, time_label) = parse_rfc3339_ms(&m.received_at);
                let body = if m.wrapped_text.trim().is_empty() {
                    m.preview.clone()
                } else {
                    m.wrapped_text.clone()
                };
                entries.push(PeerChatEntry {
                    ts_ms,
                    time_label,
                    outbound: false,
                    sender_label: peer_label.clone(),
                    body,
                });
            }
        }
        entries.sort_by_key(|e| e.ts_ms);
        entries
    }

    /// Redact known credentials and session API keys from arbitrary user/IPC text using the
    /// cached redactor (zero disk I/O on the UI loop).
    pub fn redact_text(&self, text: &str) -> String {
        self.cached_redactor.redact(text)
    }

    pub fn record_outgoing_peer_message(
        &mut self,
        peer_session_id: &str,
        from_session_id: &str,
        from_name: &str,
        text: &str,
    ) {
        let clean = self.redact_text(text);
        let now = chrono::Utc::now();
        let entry = self
            .external_peer_outgoing
            .entry(peer_session_id.to_string())
            .or_default();
        entry.push(OutgoingPeerMessage {
            ts_ms: now.timestamp_millis(),
            sent_at: now.to_rfc3339(),
            from_session_id: from_session_id.to_string(),
            from_name: from_name.to_string(),
            text: clean,
        });
        if entry.len() > 200 {
            let drop_n = entry.len() - 200;
            entry.drain(0..drop_n);
        }
    }

    pub async fn send_to_external_peer(
        &self,
        peer_session_id: &str,
        from_session_id: &str,
        text: &str,
    ) -> Result<String> {
        let clean = self.redact_text(text);
        self.ipc_client
            .send_text(peer_session_id, from_session_id, &clean)
            .await
            .with_context(|| format!("failed to send IPC message to `{peer_session_id}`"))
    }

    /// Shut down all live sessions concurrently (plus any already-closing sessions) so
    /// multi-session teardown stays fast and deterministic.
    pub async fn shutdown_all(mut self) {
        let mut join_set = tokio::task::JoinSet::new();
        for sess in self.sessions.drain(..) {
            let home = self.store.home.clone();
            join_set.spawn(async move {
                let store = SessionStore::new(home);
                sess.shutdown(&store).await;
            });
        }
        for (_, handle) in self.closing_sessions.drain() {
            join_set.spawn(async move {
                let _ = handle.await;
            });
        }
        while join_set.join_next().await.is_some() {}
    }
}

/// Decode normalized protocol `ReplayMessage` entries (produced by `better-core`) into
/// TUI transcript tuples with `GalleryImage` previews.
fn decode_replay_messages(
    messages: Vec<ReplayMessage>,
) -> Vec<(bool, String, Vec<GalleryImage>)> {
    messages
        .into_iter()
        .filter_map(|msg| {
            let is_user = msg.role == "user";
            let images: Vec<GalleryImage> = if is_user {
                msg.images
                    .into_iter()
                    .filter_map(|img| {
                        load_gallery_image_from_base64(
                            &img.media_type,
                            &img.base64_data,
                            img.label,
                        )
                        .ok()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if msg.text.trim().is_empty() && images.is_empty() {
                return None;
            }
            Some((is_user, msg.text, images))
        })
        .collect()
}

fn detect_git_branch(workdir: &Path) -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(workdir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

async fn watch_changed_opt<T>(
    rx: &mut Option<watch::Receiver<T>>,
) -> Option<Result<(), watch::error::RecvError>> {
    match rx {
        Some(r) => Some(r.changed().await),
        None => std::future::pending().await,
    }
}

/// Bridge all non-blocking runtime activity channels of one live session onto the shared TUI
/// `runtime_notify` without cloning any `EventEnvelope` payloads.
fn spawn_session_wakeup_bridge(
    lead_activity_rx: watch::Receiver<u64>,
    metrics_rx: watch::Receiver<SessionMetrics>,
    completion_rx: watch::Receiver<Option<TurnCompletion>>,
    attention_rx: watch::Receiver<Option<AttentionNotification>>,
    team_activity_rx: watch::Receiver<u64>,
    ipc_activity_rx: Option<watch::Receiver<u64>>,
    runtime_notify: Arc<Notify>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut lead_rx = Some(lead_activity_rx);
        let mut metrics_rx = Some(metrics_rx);
        let mut completion_rx = Some(completion_rx);
        let mut attention_rx = Some(attention_rx);
        let mut team_rx = Some(team_activity_rx);
        let mut ipc_rx = ipc_activity_rx;

        loop {
            if lead_rx.is_none()
                && metrics_rx.is_none()
                && completion_rx.is_none()
                && attention_rx.is_none()
                && team_rx.is_none()
                && ipc_rx.is_none()
            {
                break;
            }
            let woke = tokio::select! {
                Some(res) = watch_changed_opt(&mut lead_rx) => {
                    if res.is_err() {
                        lead_rx = None;
                        false
                    } else {
                        true
                    }
                }
                Some(res) = watch_changed_opt(&mut metrics_rx) => {
                    if res.is_err() {
                        metrics_rx = None;
                        false
                    } else {
                        true
                    }
                }
                Some(res) = watch_changed_opt(&mut completion_rx) => {
                    if res.is_err() {
                        completion_rx = None;
                        false
                    } else {
                        true
                    }
                }
                Some(res) = watch_changed_opt(&mut attention_rx) => {
                    if res.is_err() {
                        attention_rx = None;
                        false
                    } else {
                        true
                    }
                }
                Some(res) = watch_changed_opt(&mut team_rx) => {
                    if res.is_err() {
                        team_rx = None;
                        false
                    } else {
                        true
                    }
                }
                Some(res) = watch_changed_opt(&mut ipc_rx) => {
                    if res.is_err() {
                        ipc_rx = None;
                        false
                    } else {
                        true
                    }
                }
            };
            if woke {
                runtime_notify.notify_one();
            }
        }
    })
}

#[cfg(test)]
mod wakeup_tests {
    use super::*;

    fn dummy_metrics() -> SessionMetrics {
        SessionMetrics {
            turn: 0,
            cost_usd: 0.0,
            cost_known: false,
            total_tokens: 0,
            last_context_tokens: 0,
            context_window: None,
            model: String::new(),
            configured_model: String::new(),
            provider: String::new(),
            api_base: String::new(),
            api_key_env: String::new(),
            display_name: String::new(),
        }
    }

    #[tokio::test]
    async fn session_wakeup_bridge_wakes_on_activity_and_survives_partial_close() {
        let (lead_tx, lead_rx) = watch::channel(0u64);
        let (metrics_tx, metrics_rx) = watch::channel(dummy_metrics());
        let (comp_tx, comp_rx) = watch::channel(None);
        let (attn_tx, attn_rx) = watch::channel(None);
        let (team_tx, team_rx) = watch::channel(0u64);
        let (ipc_tx, ipc_rx) = watch::channel(0u64);
        let notify = Arc::new(Notify::new());

        let bridge = spawn_session_wakeup_bridge(
            lead_rx,
            metrics_rx,
            comp_rx,
            attn_rx,
            team_rx,
            Some(ipc_rx),
            Arc::clone(&notify),
        );

        // Close IPC sender early; bridge must keep running without spinning or exiting.
        drop(ipc_tx);
        tokio::task::yield_now().await;

        // Lead activity wakes the shared notify immediately.
        lead_tx.send_replace(1);
        tokio::time::timeout(Duration::from_secs(1), notify.notified())
            .await
            .expect("lead activity should wake runtime_notify");

        // Team / subagent activity wakes the shared notify immediately.
        team_tx.send_replace(1);
        tokio::time::timeout(Duration::from_secs(1), notify.notified())
            .await
            .expect("team activity should wake runtime_notify");

        // Dropping all remaining senders terminates the bridge task cleanly.
        drop(lead_tx);
        drop(metrics_tx);
        drop(comp_tx);
        drop(attn_tx);
        drop(team_tx);
        tokio::time::timeout(Duration::from_secs(1), bridge)
            .await
            .expect("bridge should exit once all channels close")
            .expect("bridge task should not panic");
    }
}
