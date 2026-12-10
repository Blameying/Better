//! Terminal lifecycle guard, dedicated input reader thread, on-demand timer scheduling,
//! and the main event-driven `run_tui` loop.

use anyhow::{Context, Result};
use crossterm::cursor;
use crossterm::event::{
    self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture,
    Event,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use ratatui_image::picker::ProtocolType;
use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, mpsc};

use crate::media::ImagePreviewState;
use crate::pty::FloatingPtyManager;
use crate::render::{layout_visibility, render_app};
use crate::sessions::{SessionRegistry, TuiLaunchConfig};
use crate::state::{AppState, FocusArea, OverlayKind, PaneTarget};

use super::dispatch_terminal_event_inner;
use super::effects::{EffectResult, apply_effect_result};

pub(super) const EXTERNAL_PEER_REFRESH_INTERVAL: Duration = Duration::from_secs(5);
pub(super) const SPINNER_FRAME_INTERVAL: Duration = Duration::from_millis(120);
const INPUT_POLL_SLICE: Duration = Duration::from_millis(50);

/// Global flag gating the one-time panic hook so it only restores terminal state while TUI is active.
static TUI_ACTIVE: AtomicBool = AtomicBool::new(false);
static PANIC_HOOK_INIT: Once = Once::new();

fn install_panic_hook_once() {
    PANIC_HOOK_INIT.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if TUI_ACTIVE.swap(false, Ordering::AcqRel) {
                let _ = execute!(
                    io::stdout(),
                    DisableMouseCapture,
                    DisableBracketedPaste,
                    cursor::Show,
                    LeaveAlternateScreen
                );
                let _ = disable_raw_mode();
            }
            prev(info);
        }));
    });
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        install_panic_hook_once();
        enable_raw_mode().context("failed to enable raw terminal mode")?;
        let mut out = io::stdout();
        if let Err(err) = execute!(
            out,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableMouseCapture
        ) {
            let _ = disable_raw_mode();
            return Err(err).context("failed to enter alternate screen");
        }
        TUI_ACTIVE.store(true, Ordering::Release);
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if TUI_ACTIVE.swap(false, Ordering::AcqRel) {
            let mut out = io::stdout();
            let _ = execute!(
                out,
                DisableMouseCapture,
                DisableBracketedPaste,
                cursor::Show,
                LeaveAlternateScreen
            );
            let _ = disable_raw_mode();
        }
    }
}

/// Dedicated OS thread reading blocking `crossterm` events and pushing them over a bounded
/// Tokio channel so the async event loop can react with zero polling latency and never starve
/// runtime workers.
fn spawn_input_reader(
    stop: Arc<AtomicBool>,
) -> Result<(
    mpsc::Receiver<io::Result<Event>>,
    std::thread::JoinHandle<()>,
)> {
    let (tx, rx) = mpsc::channel::<io::Result<Event>>(256);
    let join = std::thread::Builder::new()
        .name("better-tui-input".to_string())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                match event::poll(INPUT_POLL_SLICE) {
                    Ok(true) => match event::read() {
                        Ok(ev) => {
                            if tx.blocking_send(Ok(ev)).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = tx.blocking_send(Err(err));
                            break;
                        }
                    },
                    Ok(false) => continue,
                    Err(err) => {
                        let _ = tx.blocking_send(Err(err));
                        break;
                    }
                }
            }
        })
        .context("failed to spawn TUI input reader thread")?;
    Ok((rx, join))
}

/// Launch the full-screen Better TUI workspace.
pub async fn run_tui(launch: TuiLaunchConfig) -> Result<i32> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        anyhow::bail!("`better tui` requires an interactive TTY terminal");
    }

    // Enter terminal BEFORE spawning live sessions so any terminal setup error never leaks locks/workers.
    let guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).context("failed to initialize ratatui terminal")?;
    terminal.clear()?;

    // Pre-warm syntect syntax/theme tables off the UI thread so first code block has zero hitch.
    tokio::task::spawn_blocking(crate::markdown::prewarm_syntect);

    // Detect iTerm2/Kitty/Sixel graphics protocol BEFORE starting the input reader thread
    // so stdio protocol query never contends with `crossterm::event::read`.
    let mut image_preview = ImagePreviewState::detect_stdio();

    let mut registry = match SessionRegistry::init(launch).await {
        Ok(reg) => reg,
        Err(err) => {
            drop(terminal);
            drop(guard);
            return Err(err);
        }
    };

    let input_stop = Arc::new(AtomicBool::new(false));
    let (mut input_rx, input_join) = match spawn_input_reader(Arc::clone(&input_stop)) {
        Ok(pair) => pair,
        Err(err) => {
            drop(terminal);
            drop(guard);
            registry.shutdown_all().await;
            return Err(err);
        }
    };

    let pty_notify = Arc::new(Notify::new());
    let completion_notify = Arc::clone(&registry.completion_notify);
    let runtime_notify = registry.runtime_notify();
    let (effect_tx, mut effect_rx) = mpsc::unbounded_channel::<EffectResult>();
    let mut pty = FloatingPtyManager::new(Arc::clone(&pty_notify));
    let mut state = AppState::new();
    {
        let hist_path = registry.store.home.join("history.txt");
        let hist_path_bg = hist_path.clone();
        let entries =
            tokio::task::spawn_blocking(move || crate::state::load_history_file(&hist_path_bg))
                .await
                .unwrap_or_default();
        state.input_history = crate::state::InputHistory::from_loaded(hist_path, entries);
    }
    let history_writer = state.input_history.attach_writer();
    state.rebuild_tree(&registry);

    let init_size = terminal.size().unwrap_or_default();
    let init_rect = Rect::new(0, 0, init_size.width, init_size.height);
    state.coerce_focus(layout_visibility(init_rect, &state));
    sync_attention_view_state(init_rect, &state, &registry, pty.visible);

    let mut last_peer_refresh = Instant::now();
    let mut next_spinner_at: Option<Instant> = None;
    let mut prev_focus = state.focus;
    let mut prev_show_tree = state.show_tree;
    let mut dirty = true;
    let mut was_preview_open = false;
    let mut last_preview_key: Option<(usize, usize)> = None;

    let loop_res: Result<()> = 'event_loop: loop {
        // 0. Keep each session's decoupled attention coordinator and typing state synchronized
        //    BEFORE draining events so viewed completions suppress cleanly and `/loop` pauses
        //    while the user is composing input.
        let cur_sz = terminal.size().unwrap_or_default();
        let cur_rect = Rect::new(0, 0, cur_sz.width, cur_sz.height);
        if sync_attention_view_state(cur_rect, &state, &registry, pty.visible) {
            dirty = true;
        }
        sync_user_typing_state(&state, &registry);

        // 1. Drain live AgentEvents and any completed background UiEffects BEFORE drawing
        //    so sustained streaming can never starve effect results.
        if registry.drain_all_events().await {
            state.rebuild_tree(&registry);
            dirty = true;
        }
        let mut applied_any_effect = false;
        while let Ok(res) = effect_rx.try_recv() {
            if apply_effect_result(res, cur_rect, &mut state, &mut registry, Some(&effect_tx))
                .await
            {
                dirty = true;
                applied_any_effect = true;
            }
        }
        if applied_any_effect {
            if sync_attention_view_state(cur_rect, &state, &registry, pty.visible) {
                dirty = true;
            }
            sync_user_typing_state(&state, &registry);
        }

        // 2. Refresh all artifacts on the 5s low-frequency timer (includes external IPC peers),
        //    or immediately refresh external IPC peers upon entering/expanding the sidebar without
        //    resetting the 5s team-artifact timer.
        let entered_sidebar = (state.focus == FocusArea::Tree && prev_focus != FocusArea::Tree)
            || (state.show_tree && !prev_show_tree);
        prev_focus = state.focus;
        prev_show_tree = state.show_tree;

        if last_peer_refresh.elapsed() >= EXTERNAL_PEER_REFRESH_INTERVAL {
            if registry.refresh_all_artifacts().await {
                state.rebuild_tree(&registry);
                dirty = true;
            }
            last_peer_refresh = Instant::now();
        } else if entered_sidebar && registry.refresh_external_peers().await {
            state.rebuild_tree(&registry);
            dirty = true;
        }

        // 2b. Process on-demand timers (toast expiry, which-key 200ms promotion, busy spinner).
        let now = Instant::now();
        let any_busy = any_session_busy(&registry);
        if process_on_demand_timers(now, any_busy, &mut state, &mut next_spinner_at) {
            dirty = true;
        }

        // 3. Ensure focus never targets a hidden panel and redraw immediately when dirty.
        if dirty {
            let preview_open =
                !pty.visible && state.active_overlay() == Some(OverlayKind::ImagePreview);
            let cur_preview_key =
                preview_open.then_some((state.preview_generation, state.preview_index));
            let needs_graphics_clear = (was_preview_open && !preview_open)
                || (preview_open
                    && last_preview_key.is_some()
                    && last_preview_key != cur_preview_key);
            if needs_graphics_clear
                && let Err(err) = clear_graphics_overlay(&mut terminal, &mut image_preview)
            {
                break Err(err);
            }
            was_preview_open = preview_open;
            last_preview_key = cur_preview_key;

            let sz = terminal.size().unwrap_or_default();
            let rect = Rect::new(0, 0, sz.width, sz.height);
            state.coerce_focus(layout_visibility(rect, &state));
            if std::mem::take(&mut state.force_full_redraw)
                && let Err(err) = terminal.clear()
            {
                break Err(err.into());
            }
            if let Err(err) =
                terminal.draw(|f| render_app(f, &state, &registry, &pty, &mut image_preview))
            {
                break Err(err.into());
            }
            dirty = false;
        }

        if state.should_quit {
            break Ok(());
        }

        // 4. Event-driven select: wakes immediately on terminal input, completed UI effects,
        //    PTY output, completions, runtime activity, or the earliest active timer deadline.
        let next_deadline = next_timer_deadline(
            &state,
            next_spinner_at,
            last_peer_refresh,
            EXTERNAL_PEER_REFRESH_INTERVAL,
        );
        tokio::select! {
            biased;
            maybe_ev = input_rx.recv() => {
                match maybe_ev {
                    Some(Ok(first)) => {
                        dirty = true;
                        let mut batch = vec![first];
                        while batch.len() < 64 {
                            match input_rx.try_recv() {
                                Ok(Ok(ev)) => batch.push(ev),
                                Ok(Err(err)) => {
                                    break 'event_loop Err(err.into());
                                }
                                Err(_) => break,
                            }
                        }
                        for ev in batch {
                            let sz = terminal.size().unwrap_or_default();
                            let full_rect = Rect::new(0, 0, sz.width, sz.height);
                            dispatch_terminal_event_inner(
                                ev,
                                full_rect,
                                &mut state,
                                &mut registry,
                                &mut pty,
                                Some(&effect_tx),
                            )
                            .await;
                            if state.should_quit {
                                break 'event_loop Ok(());
                            }
                        }
                    }
                    Some(Err(err)) => break Err(err.into()),
                    None => break Ok(()),
                }
            }
            Some(res) = effect_rx.recv() => {
                let sz = terminal.size().unwrap_or_default();
                let rect = Rect::new(0, 0, sz.width, sz.height);
                if apply_effect_result(res, rect, &mut state, &mut registry, Some(&effect_tx)).await
                {
                    dirty = true;
                }
            }
            _ = pty_notify.notified() => {
                dirty = true;
            }
            _ = completion_notify.notified() => {
                if state.is_insert_workspace() {
                    state.refresh_completion(&registry);
                    dirty = true;
                }
            }
            _ = runtime_notify.notified() => {}
            _ = sleep_until_opt(next_deadline) => {}
        }
    };

    input_stop.store(true, Ordering::Release);
    drop(input_rx);
    let _ = input_join.join();
    // Restore the main terminal screen BEFORE reaping PTY child shells so a slow-exiting
    // interactive shell can never delay leaving alternate-screen / raw mode.
    drop(terminal);
    drop(guard);
    pty.shutdown_all();
    registry.shutdown_all().await;
    state.input_history.close_writer();
    let _ = tokio::time::timeout(Duration::from_secs(2), history_writer).await;

    loop_res?;
    Ok(0)
}

fn sync_user_typing_state(state: &AppState, registry: &SessionRegistry) {
    let typing_active_session = if state.is_user_interacting_with_session() {
        match state.composer_target() {
            PaneTarget::Lead { session_idx } | PaneTarget::Subagent { session_idx, .. } => {
                Some(session_idx)
            }
            PaneTarget::ExternalPeer { .. } => None,
        }
    } else {
        None
    };
    for (idx, sess) in registry.sessions.iter().enumerate() {
        sess.session
            .set_user_typing(typing_active_session == Some(idx));
    }
}

fn any_session_busy(registry: &SessionRegistry) -> bool {
    registry.sessions.iter().any(|s| {
        s.lead_transcript.busy
            || s.subagents
                .values()
                .any(|sub| sub.snapshot.state == better_team::AgentState::Running)
    })
}

/// Process all timer-driven UI state transitions due at `now` (toast expiry, delayed `which-key`
/// popup promotion, and busy spinner frames), updating `next_spinner_at` so callers can schedule
/// the exact next wakeup without periodic polling.
pub(super) fn process_on_demand_timers(
    now: Instant,
    any_busy: bool,
    state: &mut AppState,
    next_spinner_at: &mut Option<Instant>,
) -> bool {
    let mut changed = false;
    if state.expire_toasts_at(now) {
        changed = true;
    }
    if state.is_normal_workspace() && state.which_key.promote_if_due_at(now) {
        changed = true;
    }
    if any_busy {
        match *next_spinner_at {
            Some(due) if now >= due => {
                state.spinner_tick = state.spinner_tick.wrapping_add(1);
                *next_spinner_at = Some(now + SPINNER_FRAME_INTERVAL);
                changed = true;
            }
            None => {
                *next_spinner_at = Some(now + SPINNER_FRAME_INTERVAL);
            }
            Some(_) => {}
        }
    } else {
        *next_spinner_at = None;
    }
    changed
}

/// Compute the earliest active timer deadline across busy spinner frames, toast expirations,
/// pending `which-key` popup delay, and the low-frequency external IPC peer refresh.
pub(super) fn next_timer_deadline(
    state: &AppState,
    next_spinner_at: Option<Instant>,
    last_peer_refresh: Instant,
    peer_refresh_interval: Duration,
) -> Option<Instant> {
    let mut earliest = Some(last_peer_refresh + peer_refresh_interval);
    let mut consider = |candidate: Option<Instant>| {
        if let Some(c) = candidate {
            earliest = Some(match earliest {
                Some(cur) => cur.min(c),
                None => c,
            });
        }
    };
    consider(next_spinner_at);
    consider(state.toast_queue.next_expiry());
    if state.is_normal_workspace() {
        consider(state.which_key.popup_deadline());
    }
    earliest
}

async fn sleep_until_opt(deadline: Option<Instant>) {
    match deadline {
        Some(t) => tokio::time::sleep_until(tokio::time::Instant::from_std(t)).await,
        None => std::future::pending::<()>().await,
    }
}

/// Clear active terminal graphics protocol state and force a full screen repaint so
/// iTerm2 / Kitty / Sixel overlays never leave ghost pixel slices when switching or closing preview.
fn clear_graphics_overlay(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    image_preview: &mut ImagePreviewState,
) -> Result<()> {
    image_preview.clear_active();
    if image_preview.protocol_type() == ProtocolType::Kitty {
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b_Ga=d,d=A,q=2\x1b\\");
        let _ = out.flush();
    }
    terminal
        .clear()
        .context("failed to clear terminal after image preview")?;
    Ok(())
}

/// Synchronize each live session's decoupled `SessionAttentionCoordinator` with whether the user
/// is currently viewing that session's latest Lead messages on screen.
pub fn sync_attention_view_state(
    full_rect: Rect,
    state: &AppState,
    registry: &SessionRegistry,
    pty_visible: bool,
) -> bool {
    let vis = layout_visibility(full_rect, state);
    registry.sync_attention_view_state(|idx| {
        state.is_viewing_session_latest(idx, pty_visible, vis.right_pane)
    })
}
