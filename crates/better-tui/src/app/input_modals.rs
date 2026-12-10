//! Modal overlay openers, unified `precheck_modal_key`, and keyboard handlers for all 11
//! `OverlayKind` layers (`FloatingPty` + 10 non-PTY modals).

use anyhow::Result;
use better_protocol::ClientCommand;
use better_session::{LoopCommandOutcome, parse_rename_command, service_presets};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use crate::pty::FloatingPtyManager;
use crate::render::{floating_pty_inner_size_pct, layout_visibility};
use crate::sessions::SessionRegistry;
use crate::state::{
    ActiveTab, AppState, BaseMode, FocusArea, NewSessionField, OverlayKind, PaneTarget,
};

use super::actions::{
    dismiss_attention_session, execute_close_session, jump_to_attention_session,
    selected_shell_label, selected_workdir,
};
use super::effects::{EffectChannel, UiEffect, dispatch_effect};

/// Pop the top overlay (running its centralized exit cleanup) and refresh Insert completion
/// if the stack returned to the Insert workspace.
pub(super) fn close_top_overlay(state: &mut AppState, registry: &SessionRegistry) {
    state.pop_overlay();
    if state.is_insert_workspace() {
        state.refresh_completion(registry);
    }
}

/// Allow AltGr printable characters (`CONTROL | ALT` + non-control `KeyCode::Char`) on non-US
/// keyboard layouts (e.g. `~`, `\`, `@`, `{`, `}` on DE/FR/ES/PL/UK layouts).
pub(super) fn is_modal_altgr_char(key: KeyEvent) -> bool {
    key.modifiers
        .contains(KeyModifiers::CONTROL | KeyModifiers::ALT)
        && matches!(key.code, KeyCode::Char(c) if !c.is_control())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ModalKeyPrecheck {
    Cancel,
    Ctrl(char),
    Ignore,
    Pass,
}

/// Shared keyboard pre-guard for all non-PTY modal overlays: handles `Ctrl+C` cancellation,
/// optional `Ctrl+<char>` text-editing chords, AltGr printable characters, and blocks unhandled
/// `Ctrl`/`Alt` modifiers.
pub(super) fn precheck_modal_key(key: KeyEvent, allow_text_input: bool) -> ModalKeyPrecheck {
    if key.modifiers.contains(KeyModifiers::CONTROL) && !key.modifiers.contains(KeyModifiers::ALT) {
        if let KeyCode::Char(c) = key.code {
            let low = c.to_ascii_lowercase();
            if low == 'c' {
                return ModalKeyPrecheck::Cancel;
            }
            if allow_text_input {
                return ModalKeyPrecheck::Ctrl(low);
            }
        }
        return ModalKeyPrecheck::Ignore;
    }
    if allow_text_input && is_modal_altgr_char(key) {
        return ModalKeyPrecheck::Pass;
    }
    if key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
        return ModalKeyPrecheck::Ignore;
    }
    ModalKeyPrecheck::Pass
}

/// Trigger a generation-tagged directory completion `UiEffect` for the New Session modal.
pub(super) async fn trigger_dir_completion(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    base_dir: PathBuf,
    effects: Option<&EffectChannel>,
) {
    state.new_session_dir_gen = state.new_session_dir_gen.wrapping_add(1);
    let generation = state.new_session_dir_gen;
    let raw = state.new_session_workdir.text.clone();
    dispatch_effect(
        UiEffect::CompleteNewSessionDir {
            generation,
            raw,
            base_dir,
        },
        effects,
        full_rect,
        state,
        registry,
    )
    .await;
}

pub(super) async fn open_historical_session_modal(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    effects: Option<&EffectChannel>,
) {
    let open_ids: HashSet<String> = registry
        .sessions
        .iter()
        .map(|s| s.session_id.clone())
        .collect();
    let home = registry.store.home.clone();
    state.open_session_filter.clear();
    state.open_session_entries.clear();
    state.open_session_selected = 0;
    state.open_session_error = None;
    state.open_session_gen = state.open_session_gen.wrapping_add(1);
    let generation = state.open_session_gen;
    state.push_overlay(OverlayKind::OpenSession);
    dispatch_effect(
        UiEffect::LoadHistoricalSessions {
            generation,
            home,
            open_ids,
        },
        effects,
        full_rect,
        state,
        registry,
    )
    .await;
}

pub(super) async fn open_provider_picker(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    effects: Option<&EffectChannel>,
) {
    let presets = service_presets();
    let cur_env = registry
        .sessions
        .get(state.active_session_idx)
        .map(|s| s.api_key_env.as_str())
        .unwrap_or("");
    state.provider_picker_selected = presets
        .iter()
        .position(|p| p.api_key_env == cur_env)
        .unwrap_or(0);
    state.provider_picker_configured_envs.clear();
    state.provider_picker_gen = state.provider_picker_gen.wrapping_add(1);
    let generation = state.provider_picker_gen;
    let auth = registry.launch.auth.clone();
    state.push_overlay(OverlayKind::ProviderPicker);
    dispatch_effect(
        UiEffect::LoadProviderPicker { generation, auth },
        effects,
        full_rect,
        state,
        registry,
    )
    .await;
}

pub(super) async fn open_autonomy_manager(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    effects: Option<&EffectChannel>,
) {
    state.autonomy_loop_selected = 0;
    state.autonomy_gen = state.autonomy_gen.wrapping_add(1);
    let generation = state.autonomy_gen;
    let cron_store = registry
        .sessions
        .get(state.active_session_idx)
        .map(|s| Arc::clone(&s.cron_store));
    state.push_overlay(OverlayKind::AutonomyManager);
    if let Some(cron_store) = cron_store {
        dispatch_effect(
            UiEffect::RefreshAutonomyLoops {
                generation,
                cron_store,
            },
            effects,
            full_rect,
            state,
            registry,
        )
        .await;
    }
}

pub(super) fn handle_help_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    match key.code {
        KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') => {
            close_top_overlay(state, registry);
        }
        KeyCode::Char('j') | KeyCode::Down => state.help_scroll.scroll_down(1),
        KeyCode::Char('k') | KeyCode::Up => state.help_scroll.scroll_up(1),
        KeyCode::PageDown => state.help_scroll.scroll_down(8),
        KeyCode::PageUp => state.help_scroll.scroll_up(8),
        _ => {}
    }
    Ok(())
}

pub(super) fn handle_confirm_quit_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            state.toast_info("Quit cancelled");
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    match key.code {
        KeyCode::Enter | KeyCode::Char('y' | 'Y') => {
            state.should_quit = true;
        }
        KeyCode::Esc | KeyCode::Char('n' | 'N' | 'q') => {
            close_top_overlay(state, registry);
            state.toast_info("Quit cancelled");
        }
        _ => {}
    }
    Ok(())
}

pub(super) async fn handle_confirm_close_session_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            state.toast_info("Session close cancelled");
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    match key.code {
        KeyCode::Enter | KeyCode::Char('y' | 'Y') => {
            let idx = state.close_session_idx;
            if idx < registry.sessions.len() && registry.sessions.len() > 1 {
                execute_close_session(idx, full_rect, state, registry).await?;
            } else {
                close_top_overlay(state, registry);
            }
        }
        KeyCode::Esc | KeyCode::Char('n' | 'N' | 'q') => {
            close_top_overlay(state, registry);
            state.toast_info("Session close cancelled");
        }
        _ => {}
    }
    Ok(())
}

pub(super) async fn handle_open_session_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, true) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('u') => {
            state.open_session_filter.clear();
            state.open_session_selected = 0;
            state.open_session_error = None;
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('n') => {
            let len = state.filtered_open_sessions().len();
            if len > 0 {
                state.open_session_selected = (state.open_session_selected + 1) % len;
            }
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('p') => {
            let len = state.filtered_open_sessions().len();
            if len > 0 {
                state.open_session_selected = (state.open_session_selected + len - 1) % len;
            }
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl(_) | ModalKeyPrecheck::Ignore => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }

    match key.code {
        KeyCode::Esc => {
            close_top_overlay(state, registry);
        }
        KeyCode::Down => {
            let len = state.filtered_open_sessions().len();
            if len > 0 {
                state.open_session_selected = (state.open_session_selected + 1) % len;
            }
        }
        KeyCode::Up => {
            let len = state.filtered_open_sessions().len();
            if len > 0 {
                state.open_session_selected = (state.open_session_selected + len - 1) % len;
            }
        }
        KeyCode::Enter => {
            if state.is_open_session_loading() {
                state.open_session_error = Some("Still loading historical sessions...".to_string());
                return Ok(());
            }
            let chosen = {
                let filtered = state.filtered_open_sessions();
                if filtered.is_empty() {
                    None
                } else {
                    let sel = state.open_session_selected.min(filtered.len() - 1);
                    let info = filtered[sel];
                    Some((info.id.clone(), info.workdir.clone()))
                }
            };
            let Some((sid, workdir)) = chosen else {
                state.open_session_error = Some("No matching historical session".to_string());
                return Ok(());
            };
            match registry.resume_existing_session(sid, workdir).await {
                Ok(idx) => {
                    state.reset_to_base_mode(BaseMode::Normal);
                    state.left_pane = PaneTarget::Lead { session_idx: idx };
                    state.left_scroll.jump_bottom();
                    state.focus = FocusArea::LeftPane;
                    state.last_stage_focus = FocusArea::LeftPane;
                    state.tab = ActiveTab::Workspace;
                    state.rebuild_tree(registry);
                    state.coerce_focus(layout_visibility(full_rect, state));
                    state.toast_info(format!(
                        "Resumed session: {}",
                        registry.sessions[idx].display_name
                    ));
                }
                Err(err) => {
                    state.open_session_error = Some(format!("Failed to resume session: {err}"));
                }
            }
        }
        KeyCode::Backspace => {
            state.open_session_filter.backspace();
            state.open_session_selected = 0;
            state.open_session_error = None;
        }
        KeyCode::Delete => {
            state.open_session_filter.delete();
            state.open_session_selected = 0;
            state.open_session_error = None;
        }
        KeyCode::Left => state.open_session_filter.move_left(),
        KeyCode::Right => state.open_session_filter.move_right(),
        KeyCode::Home => state.open_session_filter.move_home(),
        KeyCode::End => state.open_session_filter.move_end(),
        KeyCode::Char(c) => {
            state.open_session_filter.insert_char(c);
            state.open_session_selected = 0;
            state.open_session_error = None;
        }
        _ => {}
    }
    Ok(())
}

pub(super) async fn handle_provider_picker_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    let presets = service_presets();
    let len = presets.len();
    if len == 0 {
        close_top_overlay(state, registry);
        return Ok(());
    }
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    state.provider_picker_selected = state.provider_picker_selected.min(len - 1);
    match key.code {
        KeyCode::Esc | KeyCode::Char('q') => {
            close_top_overlay(state, registry);
        }
        KeyCode::Char('j') | KeyCode::Down => {
            state.provider_picker_selected = (state.provider_picker_selected + 1) % len;
        }
        KeyCode::Char('k') | KeyCode::Up => {
            state.provider_picker_selected = if state.provider_picker_selected == 0 {
                len - 1
            } else {
                state.provider_picker_selected - 1
            };
        }
        KeyCode::Enter => {
            let preset = &presets[state.provider_picker_selected];
            let loading = state.is_provider_picker_loading();
            let has_key = state
                .provider_picker_configured_envs
                .contains(preset.api_key_env);
            if let Some(sess) = registry.sessions.get(state.active_session_idx) {
                sess.session
                    .send(ClientCommand::SwitchModel {
                        model: preset.default_model.to_string(),
                        provider: Some(preset.provider.as_str().to_string()),
                        api_base: Some(preset.api_base.to_string()),
                        api_key_env: Some(preset.api_key_env.to_string()),
                        reasoning_effort: None,
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to switch provider: {e}"))?;
            }
            registry.refresh_redactor().await;
            close_top_overlay(state, registry);
            if loading || has_key {
                state.toast_info(format!(
                    "Switched provider to {} ({})",
                    preset.label, preset.default_model
                ));
            } else {
                state.toast_warn(format!(
                    "Switched to {} ({}) — {} not configured (run `better login {}`)",
                    preset.label, preset.default_model, preset.api_key_env, preset.id
                ));
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) async fn handle_autonomy_manager_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    let Some(sess) = registry.sessions.get_mut(state.active_session_idx) else {
        close_top_overlay(state, registry);
        return Ok(());
    };
    let loops = sess.cron_store.list_tasks_cached();
    let loop_len = loops.len();
    if loop_len > 0 {
        state.autonomy_loop_selected = state.autonomy_loop_selected.min(loop_len - 1);
    } else {
        state.autonomy_loop_selected = 0;
    }

    match key.code {
        KeyCode::Esc | KeyCode::Char('q' | 'M') => {
            close_top_overlay(state, registry);
        }
        KeyCode::Char('j') | KeyCode::Down => {
            if loop_len > 0 {
                state.autonomy_loop_selected = (state.autonomy_loop_selected + 1) % loop_len;
            }
        }
        KeyCode::Char('k') | KeyCode::Up => {
            if loop_len > 0 {
                state.autonomy_loop_selected = if state.autonomy_loop_selected == 0 {
                    loop_len - 1
                } else {
                    state.autonomy_loop_selected - 1
                };
            }
        }
        KeyCode::Char('p') => match sess.session.execute_goal("pause").await? {
            Ok(outcome) => state.toast_info(outcome.toast),
            Err(err) => state.toast_warn(err),
        },
        KeyCode::Char('r') => match sess.session.execute_goal("resume").await? {
            Ok(outcome) => {
                if outcome.submit_prompt.is_some() {
                    sess.lead_transcript.busy = true;
                }
                state.toast_info(outcome.toast);
            }
            Err(err) => state.toast_warn(err),
        },
        KeyCode::Char('c') => match sess.session.execute_goal("clear").await? {
            Ok(outcome) => state.toast_info(outcome.toast),
            Err(err) => state.toast_warn(err),
        },
        KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace => {
            if let Some(job) = loops.get(state.autonomy_loop_selected) {
                let arg = format!("delete {}", job.id);
                match sess.session.execute_loop(&arg).await? {
                    Ok(LoopCommandOutcome::Deleted { message, .. })
                    | Ok(LoopCommandOutcome::Cleared { message, .. }) => {
                        state.toast_info(message);
                    }
                    Ok(_) => {}
                    Err(err) => state.toast_warn(err),
                }
            } else {
                state.toast_info("No scheduled /loop jobs to delete");
            }
        }
        KeyCode::Char('C') => match sess.session.execute_loop("clear").await? {
            Ok(LoopCommandOutcome::Cleared { message, .. })
            | Ok(LoopCommandOutcome::Deleted { message, .. }) => {
                state.toast_info(message);
            }
            Ok(_) => {}
            Err(err) => state.toast_warn(err),
        },
        _ => {}
    }
    Ok(())
}

pub(super) fn handle_attention_list_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    let alerts = registry.active_attention_notifications();
    if alerts.is_empty() {
        close_top_overlay(state, registry);
        return Ok(());
    }
    let len = alerts.len();
    state.attention_list_selected = state.attention_list_selected.min(len - 1);

    match key.code {
        KeyCode::Esc | KeyCode::Char('q' | 'N') => {
            close_top_overlay(state, registry);
        }
        KeyCode::Char('j') | KeyCode::Down => {
            state.attention_list_selected = (state.attention_list_selected + 1) % len;
        }
        KeyCode::Char('k') | KeyCode::Up => {
            state.attention_list_selected = if state.attention_list_selected == 0 {
                len - 1
            } else {
                state.attention_list_selected - 1
            };
        }
        KeyCode::Enter => {
            let target_idx = alerts[state.attention_list_selected].0;
            jump_to_attention_session(target_idx, full_rect, state, registry);
        }
        KeyCode::Char(c @ '1'..='9') => {
            let idx = (c as usize) - ('1' as usize);
            if let Some((target_idx, _, _)) = alerts.get(idx) {
                jump_to_attention_session(*target_idx, full_rect, state, registry);
            }
        }
        KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace => {
            let target_idx = alerts[state.attention_list_selected].0;
            dismiss_attention_session(target_idx, state, registry);
            let remaining = registry.active_attention_notifications().len();
            if remaining == 0 {
                close_top_overlay(state, registry);
            } else {
                state.attention_list_selected = state.attention_list_selected.min(remaining - 1);
            }
        }
        KeyCode::Char('c' | 'a' | 'A') => {
            let mut cleared = 0usize;
            for (sess_idx, _, notif) in &alerts {
                if let Some(sess) = registry.sessions.get(*sess_idx)
                    && sess.attention.acknowledge(Some(notif.id)).is_some()
                {
                    cleared += 1;
                }
            }
            close_top_overlay(state, registry);
            state.toast_info(format!("Cleared {cleared} session completion alert(s)"));
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn handle_image_preview_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, false) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ignore | ModalKeyPrecheck::Ctrl(_) => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    let items_len = state.preview_items(registry).len();
    match key.code {
        KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('p') => {
            close_top_overlay(state, registry);
        }
        KeyCode::Right | KeyCode::Char('l') | KeyCode::Char('j') | KeyCode::Down => {
            if items_len > 0 {
                state.preview_index = (state.preview_index + 1) % items_len;
                state.bump_preview_gen();
            }
        }
        KeyCode::Left | KeyCode::Char('h') | KeyCode::Char('k') | KeyCode::Up => {
            if items_len > 0 {
                state.preview_index = if state.preview_index == 0 {
                    items_len - 1
                } else {
                    state.preview_index - 1
                };
                state.bump_preview_gen();
            }
        }
        KeyCode::Char('d') | KeyCode::Delete | KeyCode::Backspace => {
            let pending_idx = state
                .preview_items(registry)
                .get(state.preview_index)
                .and_then(|(_, _, p)| *p);
            if let Some(pidx) = pending_idx {
                state.pending_images.remove(pidx);
                state.bump_preview_gen();
                let new_len = state.preview_items(registry).len();
                if new_len == 0 {
                    close_top_overlay(state, registry);
                } else {
                    state.preview_index = state.preview_index.min(new_len - 1);
                }
            } else {
                state.toast_info("Sent history images are read-only");
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn handle_terminal_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &SessionRegistry,
    pty: &mut FloatingPtyManager,
) -> Result<()> {
    // Scrollback navigation via Shift+PageUp / Shift+PageDown.
    if key.modifiers.contains(KeyModifiers::SHIFT) && !key.modifiers.contains(KeyModifiers::CONTROL)
    {
        match key.code {
            KeyCode::PageUp => {
                if let Some(tab) = pty.active_tab_mut() {
                    tab.scroll_back(10);
                }
                return Ok(());
            }
            KeyCode::PageDown => {
                if let Some(tab) = pty.active_tab_mut() {
                    tab.scroll_forward(10);
                }
                return Ok(());
            }
            _ => {}
        }
    }

    // Tab management & LunarVim macOS Alt+Arrow resize shortcuts (only without Control).
    if key.modifiers.contains(KeyModifiers::ALT) && !key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('t') | KeyCode::Char('T') => {
                let (rows, cols) = floating_pty_inner_size_pct(
                    full_rect,
                    state.pty_width_pct,
                    state.pty_height_pct,
                );
                let cwd = selected_workdir(state, registry);
                let label = selected_shell_label(state, registry);
                pty.open_tab(label, cwd, rows, cols)?;
                return Ok(());
            }
            KeyCode::Left => {
                state.pty_width_pct = state.pty_width_pct.saturating_sub(4).max(40);
                let (rows, cols) = floating_pty_inner_size_pct(
                    full_rect,
                    state.pty_width_pct,
                    state.pty_height_pct,
                );
                pty.resize_all(rows, cols);
                return Ok(());
            }
            KeyCode::Right => {
                state.pty_width_pct = (state.pty_width_pct + 4).min(96);
                let (rows, cols) = floating_pty_inner_size_pct(
                    full_rect,
                    state.pty_width_pct,
                    state.pty_height_pct,
                );
                pty.resize_all(rows, cols);
                return Ok(());
            }
            KeyCode::Up => {
                state.pty_height_pct = state.pty_height_pct.saturating_sub(4).max(35);
                let (rows, cols) = floating_pty_inner_size_pct(
                    full_rect,
                    state.pty_width_pct,
                    state.pty_height_pct,
                );
                pty.resize_all(rows, cols);
                return Ok(());
            }
            KeyCode::Down => {
                state.pty_height_pct = (state.pty_height_pct + 4).min(94);
                let (rows, cols) = floating_pty_inner_size_pct(
                    full_rect,
                    state.pty_width_pct,
                    state.pty_height_pct,
                );
                pty.resize_all(rows, cols);
                return Ok(());
            }
            KeyCode::Char(']') => {
                pty.next_tab();
                return Ok(());
            }
            KeyCode::Char('[') => {
                pty.prev_tab();
                return Ok(());
            }
            KeyCode::Char('w') | KeyCode::Char('W') => {
                pty.close_active_tab();
                if !pty.visible {
                    state.remove_overlay(OverlayKind::FloatingPty);
                    if state.is_insert_workspace() {
                        state.refresh_completion(registry);
                    }
                }
                return Ok(());
            }
            _ => {}
        }
    }

    if let Some(tab) = pty.active_tab_mut() {
        if tab.is_exited() {
            if matches!(key.code, KeyCode::Enter) {
                pty.restart_active_tab()?;
            }
            return Ok(());
        }
        tab.handle_key(key)?;
    }
    Ok(())
}

pub(super) async fn handle_new_session_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    let base_dir = if state.new_session_base_dir.as_os_str().is_empty() {
        selected_workdir(state, registry)
    } else {
        state.new_session_base_dir.clone()
    };
    let switch_field = |st: &mut AppState| {
        st.new_session_dir_user_navigated = false;
        st.new_session_dir_pending_tab_gen = None;
        st.new_session_field = match st.new_session_field {
            NewSessionField::Workdir => NewSessionField::Name,
            NewSessionField::Name => NewSessionField::Workdir,
        };
    };

    match precheck_modal_key(key, true) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('u') => {
            state.invalidate_new_session_submit();
            state.new_session_dir_pending_tab_gen = None;
            match state.new_session_field {
                NewSessionField::Workdir => {
                    state.new_session_workdir.clear();
                    state.new_session_error = None;
                    trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                }
                NewSessionField::Name => state.new_session_input.clear(),
            }
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('n') => {
            if state.new_session_field == NewSessionField::Workdir
                && !state.new_session_dir_candidates.is_empty()
            {
                state.new_session_dir_selected =
                    (state.new_session_dir_selected + 1) % state.new_session_dir_candidates.len();
                state.new_session_dir_user_navigated = true;
            } else {
                switch_field(state);
            }
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('p') => {
            if state.new_session_field == NewSessionField::Workdir
                && !state.new_session_dir_candidates.is_empty()
            {
                let len = state.new_session_dir_candidates.len();
                state.new_session_dir_selected = (state.new_session_dir_selected + len - 1) % len;
                state.new_session_dir_user_navigated = true;
            } else {
                switch_field(state);
            }
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('j' | 'k') => {
            switch_field(state);
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl(_) | ModalKeyPrecheck::Ignore => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }

    match key.code {
        KeyCode::Esc => {
            close_top_overlay(state, registry);
        }
        KeyCode::BackTab => {
            switch_field(state);
        }
        KeyCode::Tab => {
            if state.new_session_field == NewSessionField::Workdir {
                if !state.is_new_session_dir_fresh() {
                    if effects.is_some() {
                        // Do not spawn a duplicate scan or prematurely jump fields while the
                        // in-flight scan for `new_session_dir_gen` is running; defer Tab
                        // acceptance until `NewSessionDirCandidates` arrives.
                        state.new_session_dir_pending_tab_gen = Some(state.new_session_dir_gen);
                        return Ok(());
                    }
                    let generation = state.new_session_dir_gen;
                    let raw = state.new_session_workdir.text.clone();
                    dispatch_effect(
                        UiEffect::CompleteNewSessionDir {
                            generation,
                            raw,
                            base_dir: base_dir.clone(),
                        },
                        None,
                        full_rect,
                        state,
                        registry,
                    )
                    .await;
                }
                if state.accept_new_session_dir_candidate_only() {
                    state.invalidate_new_session_submit();
                    state.new_session_dir_pending_tab_gen = None;
                    trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                } else {
                    switch_field(state);
                }
            } else {
                switch_field(state);
            }
        }
        KeyCode::Down => {
            if state.new_session_field == NewSessionField::Workdir
                && !state.new_session_dir_candidates.is_empty()
            {
                state.new_session_dir_selected =
                    (state.new_session_dir_selected + 1) % state.new_session_dir_candidates.len();
                state.new_session_dir_user_navigated = true;
            } else {
                switch_field(state);
            }
        }
        KeyCode::Up => {
            if state.new_session_field == NewSessionField::Workdir
                && !state.new_session_dir_candidates.is_empty()
            {
                let len = state.new_session_dir_candidates.len();
                state.new_session_dir_selected = (state.new_session_dir_selected + len - 1) % len;
                state.new_session_dir_user_navigated = true;
            } else {
                switch_field(state);
            }
        }
        KeyCode::Enter => {
            // Aligned with `@`/`/` completion popup: when the user explicitly navigated a directory
            // candidate with ↑/↓ or Ctrl+N/P, Enter accepts that candidate instead of submitting.
            if state.new_session_field == NewSessionField::Workdir
                && state.new_session_dir_user_navigated
                && state.accept_new_session_dir_candidate_only()
            {
                state.invalidate_new_session_submit();
                state.new_session_dir_pending_tab_gen = None;
                trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                return Ok(());
            }
            let label_trim = state.new_session_input.text.trim();
            let label_opt = if label_trim.is_empty() {
                None
            } else {
                match parse_rename_command(label_trim) {
                    Ok(Some(clean)) => Some(clean),
                    Ok(None) => {
                        state.invalidate_new_session_submit();
                        state.new_session_error =
                            Some("Session name must contain visible characters".to_string());
                        state.new_session_field = NewSessionField::Name;
                        return Ok(());
                    }
                    Err(err) => {
                        state.invalidate_new_session_submit();
                        state.new_session_error = Some(err);
                        state.new_session_field = NewSessionField::Name;
                        return Ok(());
                    }
                }
            };
            state.invalidate_new_session_submit();
            let generation = state.new_session_submit_gen;
            let raw_workdir = state.new_session_workdir.text.clone();
            dispatch_effect(
                UiEffect::ValidateNewSessionWorkdir {
                    generation,
                    raw_workdir,
                    base_dir,
                    label: label_opt,
                },
                effects,
                full_rect,
                state,
                registry,
            )
            .await;
        }
        KeyCode::Backspace => {
            state.invalidate_new_session_submit();
            state.new_session_dir_pending_tab_gen = None;
            match state.new_session_field {
                NewSessionField::Workdir => {
                    state.new_session_workdir.backspace();
                    state.new_session_error = None;
                    trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                }
                NewSessionField::Name => state.new_session_input.backspace(),
            }
        }
        KeyCode::Delete => {
            state.invalidate_new_session_submit();
            state.new_session_dir_pending_tab_gen = None;
            match state.new_session_field {
                NewSessionField::Workdir => {
                    state.new_session_workdir.delete();
                    state.new_session_error = None;
                    trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                }
                NewSessionField::Name => state.new_session_input.delete(),
            }
        }
        KeyCode::Left => match state.new_session_field {
            NewSessionField::Workdir => state.new_session_workdir.move_left(),
            NewSessionField::Name => state.new_session_input.move_left(),
        },
        KeyCode::Right => match state.new_session_field {
            NewSessionField::Workdir => state.new_session_workdir.move_right(),
            NewSessionField::Name => state.new_session_input.move_right(),
        },
        KeyCode::Home => match state.new_session_field {
            NewSessionField::Workdir => state.new_session_workdir.move_home(),
            NewSessionField::Name => state.new_session_input.move_home(),
        },
        KeyCode::End => match state.new_session_field {
            NewSessionField::Workdir => state.new_session_workdir.move_end(),
            NewSessionField::Name => state.new_session_input.move_end(),
        },
        KeyCode::Char(c) => {
            state.invalidate_new_session_submit();
            state.new_session_dir_pending_tab_gen = None;
            match state.new_session_field {
                NewSessionField::Workdir => {
                    state.new_session_workdir.insert_char(c);
                    state.new_session_error = None;
                    trigger_dir_completion(full_rect, state, registry, base_dir, effects).await;
                }
                NewSessionField::Name => state.new_session_input.insert_char(c),
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) async fn handle_rename_session_key(
    key: KeyEvent,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    match precheck_modal_key(key, true) {
        ModalKeyPrecheck::Cancel => {
            close_top_overlay(state, registry);
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl('u') => {
            state.rename_session_input.clear();
            state.rename_session_error = None;
            return Ok(());
        }
        ModalKeyPrecheck::Ctrl(_) | ModalKeyPrecheck::Ignore => return Ok(()),
        ModalKeyPrecheck::Pass => {}
    }
    match key.code {
        KeyCode::Esc => {
            close_top_overlay(state, registry);
        }
        KeyCode::Enter => match parse_rename_command(&state.rename_session_input.text) {
            Ok(Some(clean)) => {
                if let Some(sess) = registry.sessions.get_mut(state.rename_session_idx)
                    && let Err(err) = sess.rename(clean.clone()).await
                {
                    state.rename_session_error = Some(format!("Failed to rename: {err}"));
                    return Ok(());
                }
                close_top_overlay(state, registry);
                state.toast_info(format!("Renaming session to `{clean}`..."));
            }
            Ok(None) => {
                state.rename_session_error = Some("Session name cannot be empty".to_string());
            }
            Err(err) => {
                state.rename_session_error = Some(err);
            }
        },
        KeyCode::Backspace => {
            state.rename_session_input.backspace();
            state.rename_session_error = None;
        }
        KeyCode::Delete => {
            state.rename_session_input.delete();
            state.rename_session_error = None;
        }
        KeyCode::Left => state.rename_session_input.move_left(),
        KeyCode::Right => state.rename_session_input.move_right(),
        KeyCode::Home => state.rename_session_input.move_home(),
        KeyCode::End => state.rename_session_input.move_end(),
        KeyCode::Char(c) => {
            state.rename_session_input.insert_char(c);
            state.rename_session_error = None;
        }
        _ => {}
    }
    Ok(())
}
