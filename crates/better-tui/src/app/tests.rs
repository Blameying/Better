use super::effects::{EffectResult, apply_effect_result};
use super::event_loop::{
    EXTERNAL_PEER_REFRESH_INTERVAL, SPINNER_FRAME_INTERVAL, next_timer_deadline,
    process_on_demand_timers,
};
use super::input_modals::{ModalKeyPrecheck, precheck_modal_key};
use super::{dispatch_terminal_event_inner, is_ctrl_backslash};
use crate::keymap::{WHICH_KEY_DELAY, tui_keymap};
use crate::pty::FloatingPtyManager;
use crate::sessions::{SessionRegistry, TuiLaunchConfig};
use crate::state::{AppState, BaseMode, NewSessionField, OverlayKind, ToastLevel};
use better_core::SessionConfig;
use better_session::{AuthStore, SessionInfo, UserSettings};
use crossterm::event::{Event, KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{Notify, mpsc};

fn test_registry_launch(better_home: PathBuf, workdir: PathBuf) -> TuiLaunchConfig {
    TuiLaunchConfig {
        better_home: better_home.clone(),
        auth: AuthStore::new(&better_home),
        settings: UserSettings {
            api_key_env: "BETTER_TEST_UNSET_KEY".into(),
            ..UserSettings::default()
        },
        base_cfg: SessionConfig {
            workdir: workdir.clone(),
            model: "deepseek-flash".into(),
            api_key_env: "BETTER_TEST_UNSET_KEY".into(),
            ..SessionConfig::default()
        },
        workdir,
        continue_last: false,
        session_id: None,
        session_dir: None,
        explicit_team: None,
        ipc_auto_wake: false,
        inherited_depth: 0,
        resume_overrides: better_team::ResumeOverrides::default(),
    }
}

#[test]
fn idle_timer_schedules_only_low_freq_peer_refresh_and_busy_schedules_spinner() {
    let mut state = AppState::new();
    let base = Instant::now();
    let mut next_spinner = None;

    // Completely idle: only the 5s external IPC peer refresh deadline exists (no 40ms poll).
    assert!(!process_on_demand_timers(
        base,
        false,
        &mut state,
        &mut next_spinner
    ));
    assert!(next_spinner.is_none());
    assert_eq!(
        next_timer_deadline(&state, next_spinner, base, EXTERNAL_PEER_REFRESH_INTERVAL),
        Some(base + EXTERNAL_PEER_REFRESH_INTERVAL)
    );

    // Becoming busy arms a 120ms spinner deadline that preempts the 5s refresh.
    assert!(!process_on_demand_timers(
        base,
        true,
        &mut state,
        &mut next_spinner
    ));
    assert_eq!(next_spinner, Some(base + SPINNER_FRAME_INTERVAL));
    assert_eq!(
        next_timer_deadline(&state, next_spinner, base, EXTERNAL_PEER_REFRESH_INTERVAL),
        Some(base + SPINNER_FRAME_INTERVAL)
    );

    // Once 120ms elapses, spinner advances and schedules strictly in the future.
    let t1 = base + SPINNER_FRAME_INTERVAL;
    assert!(process_on_demand_timers(
        t1,
        true,
        &mut state,
        &mut next_spinner
    ));
    assert_eq!(state.spinner_tick, 1);
    assert_eq!(next_spinner, Some(t1 + SPINNER_FRAME_INTERVAL));

    // Returning to idle clears the spinner timer.
    assert!(!process_on_demand_timers(
        t1,
        false,
        &mut state,
        &mut next_spinner
    ));
    assert!(next_spinner.is_none());
}

#[test]
fn toast_and_which_key_deadlines_preempt_peer_refresh_without_tight_loop() {
    let mut state = AppState::new();
    let start = Instant::now();
    let mut next_spinner = None;

    // Pending which-key arms a 200ms deadline preempting the 5s peer refresh.
    state.begin_which_key(tui_keymap().leader());
    let wk_due = state
        .which_key
        .popup_deadline()
        .expect("pending which-key must expose deadline");
    assert_eq!(
        next_timer_deadline(&state, next_spinner, start, EXTERNAL_PEER_REFRESH_INTERVAL),
        Some(wk_due)
    );

    // Promoting at >= wk_due sets popup visible and clears the which-key timer.
    let after_wk = wk_due + Duration::from_millis(1);
    assert!(process_on_demand_timers(
        after_wk,
        false,
        &mut state,
        &mut next_spinner
    ));
    assert!(state.which_key.is_popup_visible());
    assert!(state.which_key.popup_deadline().is_none());

    // Short TTL toast preempts the 5s refresh and expires cleanly without leaving a past deadline.
    state
        .toast_queue
        .push_with_ttl(ToastLevel::Info, "saved", Duration::from_millis(500));
    let toast_due = state
        .toast_queue
        .next_expiry()
        .expect("toast queue must expose expiry");
    assert_eq!(
        next_timer_deadline(&state, next_spinner, start, EXTERNAL_PEER_REFRESH_INTERVAL),
        Some(toast_due)
    );
    let after_toast = toast_due + Duration::from_millis(1);
    assert!(process_on_demand_timers(
        after_toast,
        false,
        &mut state,
        &mut next_spinner
    ));
    assert!(state.toast_queue.next_expiry().is_none());
    let next_after =
        next_timer_deadline(&state, next_spinner, start, EXTERNAL_PEER_REFRESH_INTERVAL)
            .expect("peer refresh deadline remains");
    assert!(
        next_after > after_toast,
        "next deadline must remain strictly in the future after processing due timers (delay={WHICH_KEY_DELAY:?})"
    );
}

#[test]
fn precheck_modal_key_handles_cancel_ctrl_altgr_and_blocks_unknown_modifiers() {
    assert_eq!(
        precheck_modal_key(
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL),
            false
        ),
        ModalKeyPrecheck::Cancel
    );
    assert_eq!(
        precheck_modal_key(
            KeyEvent::new(KeyCode::Char('C'), KeyModifiers::CONTROL),
            true
        ),
        ModalKeyPrecheck::Cancel
    );
    assert_eq!(
        precheck_modal_key(
            KeyEvent::new(KeyCode::Char('U'), KeyModifiers::CONTROL),
            true
        ),
        ModalKeyPrecheck::Ctrl('u')
    );
    assert_eq!(
        precheck_modal_key(
            KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL),
            false
        ),
        ModalKeyPrecheck::Ignore
    );
    // AltGr (`CONTROL | ALT` + printable char) passes in text modals, ignored in non-text modals.
    let altgr_tilde = KeyEvent::new(
        KeyCode::Char('~'),
        KeyModifiers::CONTROL | KeyModifiers::ALT,
    );
    assert_eq!(
        precheck_modal_key(altgr_tilde, true),
        ModalKeyPrecheck::Pass
    );
    assert_eq!(
        precheck_modal_key(altgr_tilde, false),
        ModalKeyPrecheck::Ignore
    );
    assert_eq!(
        precheck_modal_key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::ALT), true),
        ModalKeyPrecheck::Ignore
    );
    assert_eq!(
        precheck_modal_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE), false),
        ModalKeyPrecheck::Pass
    );
    // AltGr `\` (`CONTROL | ALT + '\\'`) must NOT trigger global `Ctrl+\` PTY toggle.
    assert!(is_ctrl_backslash(KeyEvent::new(
        KeyCode::Char('\\'),
        KeyModifiers::CONTROL
    )));
    assert!(!is_ctrl_backslash(KeyEvent::new(
        KeyCode::Char('\\'),
        KeyModifiers::CONTROL | KeyModifiers::ALT
    )));
}

#[tokio::test]
async fn async_ui_effects_are_non_blocking_reject_stale_generations_and_route_by_session_id() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let workdir = dir.path().join("ws");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&workdir).unwrap();

    let mut registry = SessionRegistry::init(test_registry_launch(home, workdir))
        .await
        .unwrap();
    let mut state = AppState::new();
    state.rebuild_tree(&registry);
    let mut pty = FloatingPtyManager::new(Arc::new(Notify::new()));
    let rect = Rect::new(0, 0, 120, 32);
    let (effect_tx, mut effect_rx) = mpsc::unbounded_channel::<EffectResult>();

    // 1. Pressing `o` with an active effect channel opens `OpenSession` immediately and dispatches
    //    `LoadHistoricalSessions` asynchronously.
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE)),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert_eq!(state.active_overlay(), Some(OverlayKind::OpenSession));
    let first_gen = state.open_session_gen;

    let loaded = tokio::time::timeout(Duration::from_secs(2), effect_rx.recv())
        .await
        .expect("async LoadHistoricalSessions should complete")
        .expect("channel open");

    // 2. Closing OpenSession bumps `open_session_gen`; applying the stale result must return false
    //    and leave `open_session_entries` untouched.
    assert!(state.is_open_session_loading());
    assert_eq!(state.pop_overlay(), Some(OverlayKind::OpenSession));
    assert_ne!(state.open_session_gen, first_gen);
    assert!(
        !apply_effect_result(loaded, rect, &mut state, &mut registry, Some(&effect_tx)).await,
        "stale OpenSession effect after modal close must be discarded"
    );

    // 3. Reopening OpenSession rejects a manually injected stale generation while accepting the
    //    current generation and clearing any loading-phase error.
    state.push_overlay(OverlayKind::OpenSession);
    state.open_session_error = Some("Still loading historical sessions...".into());
    let cur_gen = state.open_session_gen;
    let fake_entry = SessionInfo {
        id: "hist-1".into(),
        display_name: Some("Historical".into()),
        workdir: dir.path().to_path_buf(),
        created_at: String::new(),
        updated_at: None,
        interactive: true,
        forked_from: None,
    };
    assert!(!apply_effect_result(
        EffectResult::HistoricalSessionsLoaded {
            generation: cur_gen.wrapping_sub(1),
            entries: vec![fake_entry.clone()],
        },
        rect,
        &mut state,
        &mut registry,
        Some(&effect_tx),
    )
    .await);
    assert!(state.open_session_entries.is_empty());
    assert!(apply_effect_result(
        EffectResult::HistoricalSessionsLoaded {
            generation: cur_gen,
            entries: vec![fake_entry],
        },
        rect,
        &mut state,
        &mut registry,
        Some(&effect_tx),
    )
    .await);
    assert_eq!(state.open_session_entries.len(), 1);
    assert!(!state.is_open_session_loading());
    assert!(state.open_session_error.is_none());
    state.pop_overlay();

    // 4. Stale ProviderPicker generation is rejected when modal was closed.
    let stale_pp_gen = state.provider_picker_gen;
    state.push_overlay(OverlayKind::ProviderPicker);
    state.pop_overlay();
    assert!(!apply_effect_result(
        EffectResult::ProviderPickerLoaded {
            generation: stale_pp_gen,
            configured_envs: HashSet::from(["OPENAI_API_KEY".to_string()]),
        },
        rect,
        &mut state,
        &mut registry,
        Some(&effect_tx),
    )
    .await);
    assert!(state.provider_picker_configured_envs.is_empty());

    // 5. SessionExported routes strictly by stable `session_id`: a result for a closed/unknown
    //    session ID shows a toast without writing notices onto a different live session.
    let before_blocks = registry.sessions[0].lead_transcript.blocks.len();
    assert!(apply_effect_result(
        EffectResult::SessionExported {
            session_id: "closed-session-id".into(),
            out_path: PathBuf::from("/tmp/export.md"),
            result: Ok(()),
        },
        rect,
        &mut state,
        &mut registry,
        Some(&effect_tx),
    )
    .await);
    assert_eq!(
        registry.sessions[0].lead_transcript.blocks.len(),
        before_blocks,
        "export notice for closed session must not pollute another live session's transcript"
    );

    // 6. NewSession: (a) live Tab while dir scan is in flight defers completion instead of jumping
    //    to Name; (b) editing workdir invalidates in-flight submit validation; (c) stacked
    //    ConfirmQuit prevents NewSessionWorkdirValidated from clobbering ConfirmQuit.
    let sub_dir = dir.path().join("ws").join("alpha");
    std::fs::create_dir_all(&sub_dir).unwrap();
    state.open_new_session_modal_no_scan(&dir.path().join("ws"));
    let dir_gen = state.new_session_dir_gen;
    assert!(!state.is_new_session_dir_fresh());
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert_eq!(
        state.new_session_field,
        NewSessionField::Workdir,
        "Tab while async dir scan is in flight must not jump focus to Name"
    );
    assert_eq!(state.new_session_dir_pending_tab_gen, Some(dir_gen));
    assert!(apply_effect_result(
        EffectResult::NewSessionDirCandidates {
            generation: dir_gen,
            candidates: vec![format!("{}/", sub_dir.display())],
        },
        rect,
        &mut state,
        &mut registry,
        Some(&effect_tx),
    )
    .await);
    assert!(state.new_session_workdir.text.ends_with("alpha/"));
    assert!(state.new_session_dir_pending_tab_gen.is_none());

    // Editing after Enter invalidates `new_session_submit_gen` so stale validation is ignored.
    let submit_gen_before = state.new_session_submit_gen;
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE)),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert_ne!(state.new_session_submit_gen, submit_gen_before);
    let cur_submit = state.new_session_submit_gen;
    state.push_overlay(OverlayKind::ConfirmQuit);
    assert!(
        !apply_effect_result(
            EffectResult::NewSessionWorkdirValidated {
                generation: cur_submit,
                result: Ok(sub_dir),
                label: None,
            },
            rect,
            &mut state,
            &mut registry,
            Some(&effect_tx),
        )
        .await,
        "NewSessionWorkdirValidated must not execute while ConfirmQuit is stacked above NewSession"
    );
    assert_eq!(state.active_overlay(), Some(OverlayKind::ConfirmQuit));
    state.reset_to_base_mode(BaseMode::Normal);

    // 7. AltGr symbols work in both Normal (`?` opens Help; `Ctrl+Alt+W` ignored) and Insert (`@`).
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(
            KeyCode::Char('w'),
            KeyModifiers::CONTROL | KeyModifiers::ALT,
        )),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert!(!state.which_key.is_active());
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(
            KeyCode::Char('?'),
            KeyModifiers::CONTROL | KeyModifiers::ALT,
        )),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert_eq!(state.active_overlay(), Some(OverlayKind::Help));
    state.reset_to_base_mode(BaseMode::Insert);
    dispatch_terminal_event_inner(
        Event::Key(KeyEvent::new(
            KeyCode::Char('@'),
            KeyModifiers::CONTROL | KeyModifiers::ALT,
        )),
        rect,
        &mut state,
        &mut registry,
        &mut pty,
        Some(&effect_tx),
    )
    .await;
    assert_eq!(state.composer.text, "@");

    pty.shutdown_all();
    registry.shutdown_all().await;
}
