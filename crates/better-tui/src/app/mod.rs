//! Async event loop, unified UI actions, non-blocking async effects, and input routing for
//! `better-tui`.

mod actions;
mod effects;
mod event_loop;
mod input_insert;
mod input_modals;
mod input_normal;
mod mouse;
#[cfg(test)]
mod tests;

use anyhow::Result;
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::Rect;

use crate::keymap::UiAction;
use crate::pty::FloatingPtyManager;
use crate::render::{floating_pty_inner_size_pct, layout_visibility};
use crate::sessions::SessionRegistry;
use crate::state::{AppState, BaseMode, OverlayKind};

use self::actions::execute_ui_action;
use self::effects::EffectChannel;
pub use self::event_loop::{run_tui, sync_attention_view_state};
use self::input_insert::{handle_insert_key, handle_paste};
use self::input_modals::{
    handle_attention_list_key, handle_autonomy_manager_key, handle_confirm_close_session_key,
    handle_confirm_quit_key, handle_help_key, handle_image_preview_key, handle_new_session_key,
    handle_open_session_key, handle_provider_picker_key, handle_rename_session_key,
    handle_terminal_key,
};
use self::input_normal::handle_normal_key;
use self::mouse::handle_mouse;

/// Dispatch a single terminal event (used both by the live loop and integration/unit tests).
/// When called directly without an active effect channel, async `UiEffect`s execute inline so
/// tests remain deterministic.
pub async fn dispatch_terminal_event(
    ev: Event,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
) {
    dispatch_terminal_event_inner(ev, full_rect, state, registry, pty, None).await;
}

/// Dispatch a single key event (used by tests).
pub async fn handle_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
) -> Result<()> {
    let res = handle_key_inner(key, full_rect, state, registry, pty, None).await;
    sync_attention_view_state(full_rect, state, registry, pty.visible);
    res
}

pub(crate) fn is_ctrl_backslash(key: KeyEvent) -> bool {
    key.modifiers.contains(KeyModifiers::CONTROL)
        && !key.modifiers.contains(KeyModifiers::ALT)
        && matches!(key.code, KeyCode::Char('\\') | KeyCode::Char('4'))
}

pub(crate) async fn dispatch_terminal_event_inner(
    ev: Event,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
    effects: Option<&EffectChannel>,
) {
    let mut effective_rect = full_rect;
    match ev {
        Event::Resize(w, h) => {
            let new_rect = Rect::new(0, 0, w, h);
            effective_rect = new_rect;
            let (r, c) =
                floating_pty_inner_size_pct(new_rect, state.pty_width_pct, state.pty_height_pct);
            pty.resize_all(r, c);
            state.coerce_focus(layout_visibility(new_rect, state));
            state.frame_cache.borrow_mut().invalidate_layout();
            state.force_full_redraw = true;
            if state.has_overlay_kind(OverlayKind::ImagePreview) {
                state.bump_preview_gen();
            } else if state.is_insert_workspace() {
                state.refresh_completion(registry);
            }
        }
        Event::Paste(text) => {
            if let Err(err) = handle_paste(&text, full_rect, state, registry, pty, effects).await {
                state.toast_error(format!("err: {err}"));
            }
        }
        Event::Mouse(mouse) => {
            handle_mouse(mouse, full_rect, state, registry, pty).await;
        }
        Event::Key(key) if key.kind != KeyEventKind::Release => {
            if let Err(err) =
                handle_key_inner(key, full_rect, state, registry, pty, effects).await
            {
                state.toast_error(format!("err: {err}"));
            }
        }
        _ => {}
    }
    sync_attention_view_state(effective_rect, state, registry, pty.visible);
}

async fn handle_key_inner(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    let vis = layout_visibility(full_rect, state);
    state.coerce_focus(vis);
    let policy = state.active_layer_policy();

    // Global shortcuts routed through unified `UiAction` and gated by the top layer's `LayerPolicy`.
    if is_ctrl_backslash(key) {
        if !policy.allow_global_pty_toggle {
            return Ok(());
        }
        return execute_ui_action(
            UiAction::ToggleFloatingShell,
            full_rect,
            vis,
            state,
            registry,
            pty,
            effects,
        )
        .await;
    }

    if key.modifiers.contains(KeyModifiers::CONTROL) && !key.modifiers.contains(KeyModifiers::ALT) {
        let global_action = match key.code {
            KeyCode::Char('o' | 'O') if policy.allow_workspace_shortcuts => {
                Some(UiAction::ToggleDetails)
            }
            KeyCode::Char('q' | 'Q') if policy.allow_global_quit => Some(UiAction::RequestQuit),
            KeyCode::Char('b' | 'B') if policy.allow_workspace_shortcuts => {
                Some(UiAction::ToggleTree)
            }
            KeyCode::Char('v' | 'V') if policy.allow_workspace_shortcuts => {
                Some(UiAction::AttachClipboardImage)
            }
            _ => None,
        };
        if let Some(action) = global_action {
            state.clear_which_key();
            return execute_ui_action(action, full_rect, vis, state, registry, pty, effects).await;
        }
    }

    match state.active_overlay() {
        Some(OverlayKind::FloatingPty) => handle_terminal_key(key, full_rect, state, registry, pty),
        Some(OverlayKind::ImagePreview) => handle_image_preview_key(key, state, registry),
        Some(OverlayKind::ConfirmQuit) => handle_confirm_quit_key(key, state, registry),
        Some(OverlayKind::ConfirmCloseSession) => {
            handle_confirm_close_session_key(key, full_rect, state, registry).await
        }
        Some(OverlayKind::AttentionList) => {
            handle_attention_list_key(key, full_rect, state, registry)
        }
        Some(OverlayKind::OpenSession) => {
            handle_open_session_key(key, full_rect, state, registry).await
        }
        Some(OverlayKind::ProviderPicker) => {
            handle_provider_picker_key(key, state, registry).await
        }
        Some(OverlayKind::AutonomyManager) => {
            handle_autonomy_manager_key(key, state, registry).await
        }
        Some(OverlayKind::Help) => handle_help_key(key, state, registry),
        Some(OverlayKind::NewSession) => {
            handle_new_session_key(key, full_rect, state, registry, effects).await
        }
        Some(OverlayKind::RenameSession) => handle_rename_session_key(key, state, registry).await,
        None => match state.base_mode() {
            BaseMode::Insert => {
                handle_insert_key(key, full_rect, state, registry, pty, effects).await
            }
            BaseMode::Normal => {
                handle_normal_key(key, full_rect, state, registry, pty, effects).await
            }
        },
    }
}
