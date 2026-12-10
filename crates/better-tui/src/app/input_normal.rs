//! Normal-mode keymap resolution (`which-key` prefix Trie + `Ctrl`/`Alt`/single-key mappings
//! unified onto `UiAction` + pane/tree scrolling).

use anyhow::Result;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;

use crate::keymap::{UiAction, key_event_to_chord, tui_keymap};
use crate::pty::FloatingPtyManager;
use crate::render::layout_visibility;
use crate::sessions::{SessionRegistry, merged_inbox_items};
use crate::state::{ActiveTab, AppState, FocusArea, TreeEntry};

use super::actions::{
    activate_board_inbox_selection, activate_session_header, execute_ui_action, open_entry_in_pane,
    reply_selected_inbox_item, toggle_session_header_expanded,
};
use super::effects::EffectChannel;
use super::input_modals::is_modal_altgr_char;

pub(super) async fn handle_normal_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    let vis = layout_visibility(full_rect, state);

    // 1. Multi-level LunarVim `which-key` prefix sequence (`<leader>` / `<C-w>`).
    if state.which_key.is_active() {
        // Standalone modifier press events (Kitty keyboard protocol) must not cancel an active prefix.
        if matches!(key.code, KeyCode::Modifier(_)) {
            return Ok(());
        }
        if key.code == KeyCode::Esc
            || (key.modifiers.contains(KeyModifiers::CONTROL)
                && matches!(key.code, KeyCode::Char('c' | 'C')))
        {
            state.clear_which_key();
            return Ok(());
        }
        if key.code == KeyCode::Backspace {
            state.pop_which_key_level();
            return Ok(());
        }
        if let Some(chord) = key_event_to_chord(key) {
            let mut candidate = state.which_key.path().to_vec();
            candidate.push(chord);
            let mut resolved_chord = chord;
            let mut step = tui_keymap().resolve(&candidate);
            if matches!(step, better_ui::keymap::TrieStep::NoMatch)
                && is_modal_altgr_char(key)
                && let KeyCode::Char(c) = key.code
            {
                let plain = better_ui::keymap::KeyChord::char(c);
                *candidate.last_mut().expect("non-empty candidate") = plain;
                let alt_step = tui_keymap().resolve(&candidate);
                if !matches!(alt_step, better_ui::keymap::TrieStep::NoMatch) {
                    resolved_chord = plain;
                    step = alt_step;
                }
            }
            match step {
                better_ui::keymap::TrieStep::Pending => {
                    state.push_which_key(resolved_chord);
                }
                better_ui::keymap::TrieStep::Exact(action) => {
                    state.clear_which_key();
                    execute_ui_action(action, full_rect, vis, state, registry, pty, effects)
                        .await?;
                }
                better_ui::keymap::TrieStep::NoMatch => {
                    state.clear_which_key();
                }
            }
        } else {
            state.clear_which_key();
        }
        return Ok(());
    }

    // 2. LunarVim window movement & resizing with Ctrl (`<C-h/j/k/l>`, `<C-Left/Right>`, `<C-w>`).
    if key.modifiers.contains(KeyModifiers::CONTROL) && !key.modifiers.contains(KeyModifiers::ALT) {
        if matches!(key.code, KeyCode::Char('w' | 'W')) {
            state.begin_which_key(better_ui::keymap::KeyChord::ctrl('w'));
            return Ok(());
        }
        let action = match key.code {
            KeyCode::Char('c' | 'C') => Some(UiAction::StopCurrentTarget),
            KeyCode::Char('h' | 'H') => Some(UiAction::FocusLeft),
            KeyCode::Char('l' | 'L') => Some(UiAction::FocusRight),
            KeyCode::Char('j' | 'J') => Some(UiAction::FocusDownOrInput),
            KeyCode::Char('k' | 'K') => Some(UiAction::FocusUp),
            KeyCode::Left => Some(UiAction::ResizeHorizontal(-3)),
            KeyCode::Right => Some(UiAction::ResizeHorizontal(3)),
            KeyCode::Up => Some(UiAction::VerticalNavOrResize(false)),
            KeyCode::Down => Some(UiAction::VerticalNavOrResize(true)),
            _ => None,
        };
        if let Some(act) = action {
            execute_ui_action(act, full_rect, vis, state, registry, pty, effects).await?;
        }
        return Ok(());
    }

    // 3. LunarVim macOS Alt+Arrow window resizing (`<A-Left/Right/Up/Down>`) + Alt+P/X media keys.
    if key.modifiers.contains(KeyModifiers::ALT) && !key.modifiers.contains(KeyModifiers::CONTROL) {
        let action = match key.code {
            KeyCode::Char('p' | 'P') => Some(UiAction::OpenImagePreview),
            KeyCode::Char('x' | 'X') => Some(UiAction::ClearPendingImages),
            KeyCode::Left => Some(UiAction::ResizeHorizontal(-3)),
            KeyCode::Right => Some(UiAction::ResizeHorizontal(3)),
            KeyCode::Up => Some(UiAction::VerticalNavOrResize(false)),
            KeyCode::Down => Some(UiAction::VerticalNavOrResize(true)),
            _ => None,
        };
        if let Some(act) = action {
            execute_ui_action(act, full_rect, vis, state, registry, pty, effects).await?;
        }
        return Ok(());
    }

    // Reject `Ctrl+Alt+<letter/arrow>` while allowing AltGr symbols (e.g. `?`, `=`) on non-US layouts.
    if key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
        && !(is_modal_altgr_char(key)
            && matches!(key.code, KeyCode::Char(c) if !c.is_ascii_alphanumeric()))
    {
        return Ok(());
    }

    // 4. Unified Normal-mode semantic actions mapped onto `UiAction`.
    let mapped_action = match key.code {
        KeyCode::Char('=') => Some(UiAction::ResetLayoutSizes),
        KeyCode::Char('?') => Some(UiAction::OpenHelp),
        KeyCode::Char('i' | 'a') => Some(UiAction::EnterInsertMode),
        KeyCode::Char('p') => Some(UiAction::OpenImagePreview),
        KeyCode::Char('n') => Some(UiAction::NewSession),
        KeyCode::Char('o') => Some(UiAction::OpenHistoricalSession),
        KeyCode::Char('W') => Some(UiAction::CloseSession),
        KeyCode::Char('M') => Some(UiAction::OpenAutonomyManager),
        KeyCode::Char('N') => Some(UiAction::JumpToAlert),
        KeyCode::Char('D') => Some(UiAction::DismissTopAlert),
        KeyCode::Char('R') => Some(UiAction::RenameSession),
        KeyCode::Char('1') => Some(UiAction::SwitchTabWorkspace),
        KeyCode::Char('2') => Some(UiAction::SwitchTabBoardInbox),
        KeyCode::Char('H' | 'L') => Some(UiAction::ToggleTab),
        KeyCode::Char('r') => Some(UiAction::RefreshAndRedraw),
        KeyCode::Char('x') => Some(UiAction::StopCurrentTarget),
        KeyCode::Char('V' | 'S') => Some(UiAction::ClosePane),
        KeyCode::Char('v') => Some(UiAction::SplitSideBySide),
        KeyCode::Char('s') => Some(UiAction::SplitStacked),
        KeyCode::Char('z') => Some(UiAction::ToggleTreeFold),
        KeyCode::Tab | KeyCode::Char('l') => Some(UiAction::FocusRight),
        KeyCode::BackTab | KeyCode::Char('h') => Some(UiAction::FocusLeft),
        _ => None,
    };
    if let Some(act) = mapped_action {
        return execute_ui_action(act, full_rect, vis, state, registry, pty, effects).await;
    }

    // 5. Prefix start, contextual tree/BoardInbox actions, and viewport scrolling.
    match key.code {
        KeyCode::Char(' ') => {
            state.begin_which_key(tui_keymap().leader());
        }
        KeyCode::Char('q') => {
            state.toast_info("Use Ctrl+Q, Space q, or /quit to exit");
        }
        KeyCode::Char('m')
            if state.tab == ActiveTab::BoardInbox && state.focus == FocusArea::RightPane =>
        {
            reply_selected_inbox_item(full_rect, state, registry);
        }
        KeyCode::Enter => {
            if state.focus == FocusArea::Tree
                && let Some(entry) = state.selected_tree_entry().cloned()
            {
                if let TreeEntry::SessionHeader { session_idx } = entry {
                    activate_session_header(session_idx, full_rect, state, registry);
                } else {
                    open_entry_in_pane(entry, None, full_rect, state);
                }
            } else if state.tab == ActiveTab::BoardInbox {
                activate_board_inbox_selection(full_rect, state, registry);
            }
        }
        KeyCode::Right => {
            if state.focus == FocusArea::Tree
                && let Some(TreeEntry::SessionHeader { session_idx }) =
                    state.selected_tree_entry().cloned()
                && registry
                    .sessions
                    .get(session_idx)
                    .is_some_and(|s| !s.subagent_order.is_empty() && !s.expanded)
            {
                toggle_session_header_expanded(session_idx, state, registry);
            } else {
                state.cycle_focus_right(vis);
            }
        }
        KeyCode::Left => {
            if state.focus == FocusArea::Tree
                && let Some(TreeEntry::SessionHeader { session_idx }) =
                    state.selected_tree_entry().cloned()
                && registry
                    .sessions
                    .get(session_idx)
                    .is_some_and(|s| !s.subagent_order.is_empty() && s.expanded)
            {
                toggle_session_header_expanded(session_idx, state, registry);
            } else {
                state.cycle_focus_left(vis);
            }
        }
        KeyCode::Char('j') | KeyCode::Down => match (state.tab, state.focus) {
            (_, FocusArea::Tree) => state.tree_move_down(),
            (ActiveTab::Workspace, FocusArea::LeftPane) => state.left_scroll.scroll_down(3),
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.scroll_down(3),
            (ActiveTab::BoardInbox, FocusArea::LeftPane) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.tasks.len())
                    .unwrap_or(0);
                if len > 0 {
                    state.board_selected = (state.board_selected + 1).min(len - 1);
                    state.board_follow_selection.set(true);
                } else {
                    state.board_follow_selection.set(false);
                    state.board_scroll.scroll_down(1);
                }
            }
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                if state.inbox_expanded {
                    state.inbox_follow_selection.set(false);
                    state.inbox_scroll.scroll_down(1);
                } else {
                    let len = registry
                        .sessions
                        .get(state.active_session_idx)
                        .map(|s| merged_inbox_items(s).len())
                        .unwrap_or(0);
                    if len > 0 && state.inbox_selected + 1 < len {
                        state.inbox_selected += 1;
                        state.inbox_follow_selection.set(true);
                    } else {
                        state.inbox_follow_selection.set(false);
                        state.inbox_scroll.scroll_down(2);
                    }
                }
            }
        },
        KeyCode::Char('k') | KeyCode::Up => match (state.tab, state.focus) {
            (_, FocusArea::Tree) => state.tree_move_up(),
            (ActiveTab::Workspace, FocusArea::LeftPane) => state.left_scroll.scroll_up(3),
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.scroll_up(3),
            (ActiveTab::BoardInbox, FocusArea::LeftPane) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.tasks.len())
                    .unwrap_or(0);
                if len > 0 {
                    state.board_selected = state.board_selected.min(len - 1);
                    if state.board_selected > 0 {
                        state.board_selected -= 1;
                        state.board_follow_selection.set(true);
                    } else {
                        state.board_follow_selection.set(false);
                        state.board_scroll.scroll_up(1);
                    }
                } else {
                    state.board_selected = 0;
                    state.board_follow_selection.set(false);
                    state.board_scroll.scroll_up(1);
                }
            }
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                if state.inbox_expanded {
                    state.inbox_follow_selection.set(false);
                    state.inbox_scroll.scroll_up(1);
                } else {
                    let len = registry
                        .sessions
                        .get(state.active_session_idx)
                        .map(|s| merged_inbox_items(s).len())
                        .unwrap_or(0);
                    if len > 0 {
                        state.inbox_selected = state.inbox_selected.min(len - 1);
                        if state.inbox_selected > 0 {
                            state.inbox_selected -= 1;
                            state.inbox_follow_selection.set(true);
                        } else {
                            state.inbox_follow_selection.set(false);
                            state.inbox_scroll.scroll_up(2);
                        }
                    } else {
                        state.inbox_selected = 0;
                        state.inbox_follow_selection.set(false);
                        state.inbox_scroll.scroll_up(2);
                    }
                }
            }
        },
        KeyCode::Esc if state.tab == ActiveTab::BoardInbox && state.inbox_expanded => {
            state.inbox_expanded = false;
            state.inbox_follow_selection.set(true);
        }
        KeyCode::PageUp => match (state.tab, state.effective_stage_focus()) {
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.scroll_up(14),
            (ActiveTab::Workspace, _) => state.left_scroll.scroll_up(14),
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                if state.inbox_expanded {
                    state.inbox_follow_selection.set(false);
                    state.inbox_scroll.scroll_up(6);
                } else {
                    let len = registry
                        .sessions
                        .get(state.active_session_idx)
                        .map(|s| merged_inbox_items(s).len())
                        .unwrap_or(0);
                    state.inbox_selected = state
                        .inbox_selected
                        .min(len.saturating_sub(1))
                        .saturating_sub(4);
                    state.inbox_follow_selection.set(true);
                }
            }
            (ActiveTab::BoardInbox, _) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.tasks.len())
                    .unwrap_or(0);
                state.board_selected = state
                    .board_selected
                    .min(len.saturating_sub(1))
                    .saturating_sub(8);
                state.board_follow_selection.set(true);
            }
        },
        KeyCode::PageDown => match (state.tab, state.effective_stage_focus()) {
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.scroll_down(14),
            (ActiveTab::Workspace, _) => state.left_scroll.scroll_down(14),
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                if state.inbox_expanded {
                    state.inbox_follow_selection.set(false);
                    state.inbox_scroll.scroll_down(6);
                } else {
                    let len = registry
                        .sessions
                        .get(state.active_session_idx)
                        .map(|s| merged_inbox_items(s).len())
                        .unwrap_or(0);
                    if len > 0 {
                        state.inbox_selected = (state.inbox_selected + 4).min(len - 1);
                        state.inbox_follow_selection.set(true);
                    }
                }
            }
            (ActiveTab::BoardInbox, _) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.tasks.len())
                    .unwrap_or(0);
                if len > 0 {
                    state.board_selected = (state.board_selected + 8).min(len - 1);
                    state.board_follow_selection.set(true);
                }
            }
        },
        KeyCode::Char('g') => match (state.tab, state.effective_stage_focus()) {
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.jump_top(),
            (ActiveTab::Workspace, _) => state.left_scroll.jump_top(),
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                state.inbox_selected = 0;
                state.inbox_expanded = false;
                state.inbox_follow_selection.set(true);
                state.inbox_scroll.jump_top();
            }
            (ActiveTab::BoardInbox, _) => {
                state.board_selected = 0;
                state.board_follow_selection.set(true);
                state.board_scroll.jump_top();
            }
        },
        KeyCode::Char('G') => match (state.tab, state.effective_stage_focus()) {
            (ActiveTab::Workspace, FocusArea::RightPane) => state.right_scroll.jump_bottom(),
            (ActiveTab::Workspace, _) => state.left_scroll.jump_bottom(),
            (ActiveTab::BoardInbox, FocusArea::RightPane) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| merged_inbox_items(s).len())
                    .unwrap_or(0);
                state.inbox_selected = len.saturating_sub(1);
                state.inbox_expanded = false;
                state.inbox_follow_selection.set(true);
                state.inbox_scroll.jump_bottom();
            }
            (ActiveTab::BoardInbox, _) => {
                let len = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.tasks.len())
                    .unwrap_or(0);
                state.board_selected = len.saturating_sub(1);
                state.board_follow_selection.set(true);
                state.board_scroll.jump_bottom();
            }
        },
        _ => {}
    }
    Ok(())
}
