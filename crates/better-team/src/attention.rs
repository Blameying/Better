//! UI-agnostic session completion attention (notification send & cancel) state machine.
//!
//! Tracks whether all work inside a session — lead agent turn, pending inbox, running subagents,
//! unfinished DAG tasks, active `/goal`, and active `/loop` schedules — has settled from busy to
//! completely idle. Emits standardized `better_protocol::AgentEvent::{SessionAttentionRaised,
//! SessionAttentionCleared}` events and exposes a non-lossy `tokio::sync::watch` stream so any
//! frontend (TUI, CLI REPL, headless JSONL client, or remote UI) can render notifications without
//! owning notification lifecycle logic.

use better_core::{AgentHandle, EventBus};
use better_protocol::AgentEvent;
use better_session::{CronStore, GoalStatus, GoalStore};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tokio::sync::watch;

use crate::runtime::{AgentState, TeamRuntime};
use crate::storage::TaskStatus;

/// Snapshot of every active work source inside a single Better session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionWorkState {
    pub lead_busy: bool,
    pub has_pending_inbox: bool,
    pub running_subagents: usize,
    pub unfinished_tasks: usize,
    pub goal_active: bool,
    pub active_loops: usize,
}

impl SessionWorkState {
    /// Return `true` while ANY tracked work source is still active or pending.
    ///
    /// Note: persistent teammates in `AgentState::Idle` are NOT counted in `running_subagents`,
    /// whereas any active un-deleted `/loop` schedule keeps `active_loops > 0` until it completes
    /// or is cleared.
    pub fn is_busy(&self) -> bool {
        self.lead_busy
            || self.has_pending_inbox
            || self.running_subagents > 0
            || self.unfinished_tasks > 0
            || self.goal_active
            || self.active_loops > 0
    }
}

/// Active attention notification awaiting user acknowledgement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionNotification {
    pub id: u64,
    pub session_id: String,
    pub summary: String,
    pub completed_turn: u64,
    pub created_at_ms: i64,
}

/// State transition produced by [`SessionAttentionCoordinator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionTransition {
    /// All work settled while the user was not viewing the session's latest messages.
    Raised(AttentionNotification),
    /// Active notification was cleared (user viewed latest messages, explicitly acknowledged, or
    /// new work resumed in the session).
    Cleared { id: u64, reason: &'static str },
    /// All work settled while the user was already viewing the session's latest messages; no
    /// sticky notification is retained.
    SuppressedAlreadyViewed { summary: String },
}

#[derive(Debug, Default)]
struct Inner {
    seen_work_since_clear: bool,
    last_cancel_only: bool,
    user_viewing_latest: bool,
    next_id: u64,
    active: Option<AttentionNotification>,
}

/// Decoupled per-session notification sender and canceller.
///
/// Frontends only report view state (`set_viewing_latest`) or explicit cancellation
/// (`acknowledge` / `ClientCommand::AcknowledgeAttention`) and subscribe to `current()` /
/// `subscribe()` / `EventBus`.
pub struct SessionAttentionCoordinator {
    session_id: String,
    bus: EventBus,
    inner: Mutex<Inner>,
    watch_tx: watch::Sender<Option<AttentionNotification>>,
}

impl SessionAttentionCoordinator {
    pub fn new(session_id: impl Into<String>, bus: EventBus) -> Arc<Self> {
        let (watch_tx, _) = watch::channel(None);
        Arc::new(Self {
            session_id: session_id.into(),
            bus,
            inner: Mutex::new(Inner::default()),
            watch_tx,
        })
    }

    /// Return the currently active notification, if any (lock-free via `watch`).
    pub fn current(&self) -> Option<AttentionNotification> {
        self.watch_tx.borrow().clone()
    }

    /// Subscribe to reactive updates whenever an attention notification is raised or cleared.
    pub fn subscribe(&self) -> watch::Receiver<Option<AttentionNotification>> {
        self.watch_tx.subscribe()
    }

    /// Return `true` when work has been observed since the last settlement or an alert is active.
    /// Used by the background watcher to skip idle `board.json` disk reads completely.
    pub fn has_pending_work_or_alert(&self) -> bool {
        self.inner
            .lock()
            .map(|g| g.seen_work_since_clear || g.active.is_some())
            .unwrap_or(false)
    }

    /// Record that new work has been initiated in this session so even a very fast turn that
    /// finishes before the next work-state poll still triggers a busy -> settled transition.
    pub fn mark_work_started(&self) -> Option<AttentionTransition> {
        let Ok(mut g) = self.inner.lock() else {
            return None;
        };
        g.seen_work_since_clear = true;
        g.last_cancel_only = false;
        let cleared = g.active.take();
        if let Some(notif) = cleared {
            self.watch_tx.send_replace(None);
            self.bus.emit(AgentEvent::SessionAttentionCleared {
                notification_id: notif.id,
                reason: "work_resumed".to_string(),
            });
            return Some(AttentionTransition::Cleared {
                id: notif.id,
                reason: "work_resumed",
            });
        }
        None
    }

    /// Mark that the user explicitly cancelled the active turn/target so the immediate transition
    /// back to idle does not raise an unread completion alert.
    pub fn mark_user_cancelled(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.last_cancel_only = true;
        }
    }

    /// Inform the coordinator whether the user is currently viewing this session's latest messages
    /// (e.g., active Lead pane scrolled to the bottom in TUI, or foreground REPL).
    ///
    /// Transitioning to `viewing == true` automatically clears any active notification and emits
    /// `AgentEvent::SessionAttentionCleared { reason: "viewed" }`.
    pub fn set_viewing_latest(&self, viewing: bool) -> Option<AttentionTransition> {
        let Ok(mut g) = self.inner.lock() else {
            return None;
        };
        g.user_viewing_latest = viewing;
        let cleared = if viewing { g.active.take() } else { None };
        if let Some(notif) = cleared {
            self.watch_tx.send_replace(None);
            self.bus.emit(AgentEvent::SessionAttentionCleared {
                notification_id: notif.id,
                reason: "viewed".to_string(),
            });
            return Some(AttentionTransition::Cleared {
                id: notif.id,
                reason: "viewed",
            });
        }
        None
    }

    /// Explicitly cancel/acknowledge an active notification (used by `ClientCommand::AcknowledgeAttention`
    /// and headless/remote frontends).
    pub fn acknowledge(&self, notification_id: Option<u64>) -> Option<AttentionTransition> {
        let Ok(mut g) = self.inner.lock() else {
            return None;
        };
        let matches = match (&g.active, notification_id) {
            (Some(_), None) => true,
            (Some(n), Some(target)) => n.id == target,
            (None, _) => false,
        };
        let cleared = if matches { g.active.take() } else { None };
        if let Some(notif) = cleared {
            self.watch_tx.send_replace(None);
            self.bus.emit(AgentEvent::SessionAttentionCleared {
                notification_id: notif.id,
                reason: "acknowledged".to_string(),
            });
            return Some(AttentionTransition::Cleared {
                id: notif.id,
                reason: "acknowledged",
            });
        }
        None
    }

    /// Reconcile the latest sampled [`SessionWorkState`].
    ///
    /// - Any busy state records `seen_work_since_clear = true` and clears any stale prior alert
    ///   with reason `"work_resumed"`.
    /// - The first transition from busy -> completely settled raises an alert (unless suppressed by
    ///   explicit user cancellation or because `user_viewing_latest == true`).
    pub fn reconcile(
        &self,
        work: SessionWorkState,
        completed_turn: u64,
        summary: &str,
    ) -> Option<AttentionTransition> {
        // Hold `self.inner` across `watch_tx.send_replace` and `bus.emit` (both synchronous and
        // non-blocking) so concurrent `reconcile`/`set_viewing_latest`/`acknowledge` calls can
        // never publish out-of-order events or leave ghost notifications in `watch_tx`.
        let Ok(mut g) = self.inner.lock() else {
            return None;
        };
        let transition = if work.is_busy() {
            g.seen_work_since_clear = true;
            g.last_cancel_only = false;
            if let Some(prev) = g.active.take() {
                Some(AttentionTransition::Cleared {
                    id: prev.id,
                    reason: "work_resumed",
                })
            } else {
                None
            }
        } else {
            if !g.seen_work_since_clear {
                return None;
            }
            g.seen_work_since_clear = false;
            if g.last_cancel_only {
                g.last_cancel_only = false;
                return None;
            }
            let clean_summary = compact_summary(summary);
            if g.user_viewing_latest {
                Some(AttentionTransition::SuppressedAlreadyViewed {
                    summary: clean_summary,
                })
            } else {
                g.next_id = g.next_id.saturating_add(1);
                let notif = AttentionNotification {
                    id: g.next_id,
                    session_id: self.session_id.clone(),
                    summary: clean_summary,
                    completed_turn,
                    created_at_ms: chrono::Utc::now().timestamp_millis(),
                };
                g.active = Some(notif.clone());
                Some(AttentionTransition::Raised(notif))
            }
        };

        match &transition {
            Some(AttentionTransition::Raised(notif)) => {
                self.watch_tx.send_replace(Some(notif.clone()));
                self.bus.emit(AgentEvent::SessionAttentionRaised {
                    notification_id: notif.id,
                    summary: notif.summary.clone(),
                    completed_turn: notif.completed_turn,
                });
            }
            Some(AttentionTransition::Cleared { id, reason }) => {
                self.watch_tx.send_replace(None);
                self.bus.emit(AgentEvent::SessionAttentionCleared {
                    notification_id: *id,
                    reason: (*reason).to_string(),
                });
            }
            Some(AttentionTransition::SuppressedAlreadyViewed { .. }) | None => {}
        }

        transition
    }
}

/// Sample the authoritative [`SessionWorkState`] from live runtime primitives without any UI state.
pub async fn sample_session_work_state(
    handle: &AgentHandle,
    team_runtime: &TeamRuntime,
    goal_store: Option<&GoalStore>,
    cron_store: Option<&CronStore>,
) -> SessionWorkState {
    // Always check `has_pending_inbox()` BEFORE `is_busy()` (matching `is_busy_or_has_inbox()`)
    // because `inbox_wake` sets `turn_active = true` before draining `pending_inbox`.
    let inbox_before = handle.has_pending_inbox();
    let lead_busy_before = handle.is_busy();
    let running_subagents = team_runtime
        .list_agents()
        .await
        .into_iter()
        .filter(|s| s.state == AgentState::Running)
        .count();
    let unfinished_tasks = team_runtime
        .task_board()
        .list_tasks()
        .await
        .map(|tasks| {
            tasks
                .into_iter()
                .filter(|t| t.status != TaskStatus::Completed)
                .count()
        })
        .unwrap_or(0);
    let goal_active = goal_store.and_then(|g| g.get()).is_some_and(|g| {
        g.status == GoalStatus::Active
            || (g.status == GoalStatus::BudgetLimited && !g.budget_limit_prompted)
    });
    let active_loops = cron_store.map_or(0, |c| c.active_count());
    // Re-check inbox BEFORE lead_busy after async awaits to close the `inbox_wake` TOCTOU window.
    let has_pending_inbox = inbox_before || handle.has_pending_inbox();
    let lead_busy = lead_busy_before || handle.is_busy();

    SessionWorkState {
        lead_busy,
        has_pending_inbox,
        running_subagents,
        unfinished_tasks,
        goal_active,
        active_loops,
    }
}

fn compact_summary(raw: &str) -> String {
    let clean = better_session::sanitize_terminal_compact(raw);
    if clean.is_empty() {
        return "All session work completed".to_string();
    }
    better_session::truncate_display_width(&clean, 80)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    #[test]
    fn attention_coordinator_raises_on_full_idle_and_clears_when_viewed_or_resumed() {
        let bus = EventBus::new("sess-1", 32);
        let mut rx = bus.subscribe();
        let coord = SessionAttentionCoordinator::new("sess-1", bus);
        let watch_rx = coord.subscribe();

        // Initially idle -> no spurious notification.
        assert!(coord.reconcile(SessionWorkState::default(), 0, "").is_none());
        assert!(coord.current().is_none());

        // Start lead + subagent + loop -> busy.
        assert!(
            coord
                .reconcile(
                    SessionWorkState {
                        lead_busy: true,
                        running_subagents: 1,
                        active_loops: 1,
                        ..Default::default()
                    },
                    1,
                    "",
                )
                .is_none()
        );

        // Lead and subagent finish, but active `/loop` still exists -> must NOT raise yet!
        assert!(
            coord
                .reconcile(
                    SessionWorkState {
                        active_loops: 1,
                        ..Default::default()
                    },
                    1,
                    "loop pending",
                )
                .is_none()
        );
        assert!(coord.current().is_none());

        // Loop cleared while user is NOT viewing -> raises notification + emits protocol event.
        let raised = coord.reconcile(SessionWorkState::default(), 1, "Build green");
        let notif_id = match raised {
            Some(AttentionTransition::Raised(n)) => {
                assert_eq!(n.summary, "Build green");
                assert_eq!(n.completed_turn, 1);
                n.id
            }
            other => panic!("expected Raised, got {other:?}"),
        };
        assert_eq!(watch_rx.borrow().as_ref().unwrap().id, notif_id);
        let ev1 = rx.try_recv().unwrap().event;
        assert!(matches!(
            ev1,
            AgentEvent::SessionAttentionRaised { notification_id, .. } if notification_id == notif_id
        ));

        // User switches to session and views latest message -> automatically clears!
        let cleared = coord.set_viewing_latest(true);
        assert_eq!(
            cleared,
            Some(AttentionTransition::Cleared {
                id: notif_id,
                reason: "viewed"
            })
        );
        assert!(coord.current().is_none());
        let ev2 = rx.try_recv().unwrap().event;
        assert!(matches!(
            ev2,
            AgentEvent::SessionAttentionCleared { notification_id, ref reason }
                if notification_id == notif_id && reason == "viewed"
        ));

        // Subsequent work completes while user IS ALREADY viewing latest -> suppressed, no sticky icon!
        assert!(
            coord
                .reconcile(
                    SessionWorkState {
                        lead_busy: true,
                        ..Default::default()
                    },
                    2,
                    "",
                )
                .is_none()
        );
        let suppressed = coord.reconcile(SessionWorkState::default(), 2, "Quick reply");
        assert!(matches!(
            suppressed,
            Some(AttentionTransition::SuppressedAlreadyViewed { .. })
        ));
        assert!(coord.current().is_none());

        // Explicit cancellation does not raise an unread alert even when not viewing.
        coord.set_viewing_latest(false);
        assert!(
            coord
                .reconcile(
                    SessionWorkState {
                        lead_busy: true,
                        ..Default::default()
                    },
                    3,
                    "",
                )
                .is_none()
        );
        coord.mark_user_cancelled();
        assert!(coord.reconcile(SessionWorkState::default(), 3, "cancelled").is_none());
        assert!(coord.current().is_none());

        // New work starting clears an unacknowledged notification with reason "work_resumed".
        assert!(
            coord
                .reconcile(
                    SessionWorkState {
                        goal_active: true,
                        ..Default::default()
                    },
                    4,
                    "",
                )
                .is_none()
        );
        let r2 = coord.reconcile(SessionWorkState::default(), 4, "Goal done");
        let id2 = match r2 {
            Some(AttentionTransition::Raised(n)) => n.id,
            other => panic!("expected Raised, got {other:?}"),
        };
        let resumed_clear = coord.reconcile(
            SessionWorkState {
                unfinished_tasks: 1,
                ..Default::default()
            },
            4,
            "",
        );
        assert_eq!(
            resumed_clear,
            Some(AttentionTransition::Cleared {
                id: id2,
                reason: "work_resumed"
            })
        );
        assert!(coord.current().is_none());
    }

    #[tokio::test]
    async fn acknowledge_attention_command_over_agent_handle_clears_active_notification() {
        use crate::bootstrap::{SessionBootRequest, SessionOpenMode, boot_session_runtime};
        use better_core::SessionConfig;
        use better_protocol::ClientCommand;
        use better_session::{AuthStore, SessionStore, UserSettings};

        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        let work = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = UserSettings::default();
        let cfg = SessionConfig {
            workdir: work.clone(),
            better_home_override: Some(home),
            ..SessionConfig::default()
        };

        let booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: cfg,
            workdir: work,
            interactive: true,
            enable_autonomy: false,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            initial_display_name: Some("Protocol Test".into()),
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: Default::default(),
            provider_factory: None,
            ipc_client: None,
            start_ipc: false,
        })
        .await
        .unwrap();
        let spawned = booted.spawn();
        assert_eq!(spawned.display_name, "Protocol Test");

        let mut rx = spawned.handle.subscribe();
        spawned.attention.set_viewing_latest(false);
        spawned.attention.mark_work_started();
        let raised = spawned
            .attention
            .reconcile(SessionWorkState::default(), 1, "All done");
        let notif_id = match raised {
            Some(AttentionTransition::Raised(n)) => n.id,
            other => panic!("expected Raised, got {other:?}"),
        };
        assert!(spawned.attention.current().is_some());

        // Clear via pure protocol `ClientCommand::AcknowledgeAttention` (no frontend involved).
        spawned
            .handle
            .acknowledge_attention(Some(notif_id))
            .await
            .unwrap();

        let cleared_ev = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionAttentionCleared {
                        notification_id,
                        reason,
                    } = env.event
                {
                    return (notification_id, reason);
                }
            }
        })
        .await
        .expect("AcknowledgeAttention command must emit SessionAttentionCleared");
        assert_eq!(cleared_ev, (notif_id, "acknowledged".to_string()));
        assert!(spawned.attention.current().is_none());

        let _ = spawned.handle.send(ClientCommand::Shutdown).await;
        let _ = spawned.worker.await;
    }

    #[tokio::test]
    async fn runtime_watcher_raises_and_clears_via_set_viewing_latest_without_any_frontend() {
        use crate::bootstrap::{SessionBootRequest, SessionOpenMode, boot_session_runtime};
        use async_trait::async_trait;
        use better_core::SessionConfig;
        use better_protocol::{ClientCommand, ImageAttachment};
        use better_providers::{
            Provider, ProviderError, ProviderKind, ProviderRequest, ProviderResponse, StreamSink,
            Usage,
        };
        use better_session::{AuthStore, SessionStore, UserSettings};
        use serde_json::{Value, json};

        struct InstantOkProvider;
        #[async_trait]
        impl Provider for InstantOkProvider {
            fn kind(&self) -> ProviderKind {
                ProviderKind::OpenAiChat
            }
            fn image_part_hint(&self) -> &'static str {
                "images"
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
                Ok(ProviderResponse {
                    model: req.model.to_string(),
                    status: "stop".into(),
                    new_items: vec![json!({"role": "assistant", "content": "Finished task."})],
                    tool_calls: vec![],
                    reply_text: "Finished task.".into(),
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

        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("home");
        let work = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = UserSettings::default();
        let cfg = SessionConfig {
            workdir: work.clone(),
            better_home_override: Some(home),
            interactive: true,
            auto_title: false,
            ..SessionConfig::default()
        };

        let factory: better_providers::SharedProviderFactory =
            Arc::new(|_| Arc::new(InstantOkProvider));
        let booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: cfg,
            workdir: work,
            interactive: true,
            enable_autonomy: false,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            initial_display_name: Some("Headless Watcher".into()),
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: Default::default(),
            provider_factory: Some(factory),
            ipc_client: None,
            start_ipc: false,
        })
        .await
        .unwrap();
        let spawned = booted.spawn();
        let mut rx = spawned.handle.subscribe();

        // Pure protocol client: no TUI/REPL polling at all. Submit while not viewing -> watcher
        // must automatically emit SessionAttentionRaised once work settles.
        spawned.handle.set_viewing_latest(false).await.unwrap();
        spawned
            .handle
            .send(ClientCommand::Submit {
                text: "Run report".into(),
                images: vec![],
            })
            .await
            .unwrap();

        let raised_id = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionAttentionRaised { notification_id, .. } = env.event
                {
                    return notification_id;
                }
            }
        })
        .await
        .expect("runtime watcher must emit SessionAttentionRaised without frontend polling");
        assert_eq!(spawned.attention.current().map(|n| n.id), Some(raised_id));

        // Reporting SetViewingLatest { viewing: true } over protocol clears it synchronously.
        spawned.handle.set_viewing_latest(true).await.unwrap();
        let cleared = tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if let Ok(env) = rx.recv().await
                    && let AgentEvent::SessionAttentionCleared {
                        notification_id,
                        reason,
                    } = env.event
                {
                    return (notification_id, reason);
                }
            }
        })
        .await
        .expect("SetViewingLatest(true) must emit SessionAttentionCleared");
        assert_eq!(cleared, (raised_id, "viewed".to_string()));
        assert!(spawned.attention.current().is_none());

        let _ = spawned.handle.send(ClientCommand::Shutdown).await;
        let _ = spawned.worker.await;
    }
}
