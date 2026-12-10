//! Workspace mouse hit-testing, completion/banner popup interception, and divider dragging.

use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

use crate::pty::FloatingPtyManager;
use crate::render::compute_layout_geometry_with_registry;
use crate::sessions::SessionRegistry;
use crate::state::{ActiveTab, AppState, BaseMode, DragTarget, FocusArea, TreeEntry};

use super::actions::{
    activate_session_header, dismiss_attention_session, jump_to_attention_session,
    open_attention_list, open_entry_in_pane, toggle_session_header_expanded, toggle_tab_switch,
};
use super::input_insert::accept_tui_completion;

fn rect_contains(r: Rect, col: u16, row: u16) -> bool {
    col >= r.x && col < r.right() && row >= r.y && row < r.bottom()
}

pub(super) async fn handle_mouse(
    mouse: MouseEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
) {
    // Do not intercept mouse events when terminal is too small or an active layer captures mouse.
    if full_rect.width < 32
        || full_rect.height < 10
        || pty.visible
        || state.active_layer_policy().captures_mouse
    {
        state.drag_target = None;
        return;
    }

    if matches!(mouse.kind, MouseEventKind::Down(MouseButton::Left))
        && (state.which_key.is_active() || state.pending_prefix.is_some())
    {
        let clicked_popup = state.which_key.is_popup_visible()
            && state
                .frame_cache
                .borrow()
                .which_key_rect
                .is_some_and(|r| rect_contains(r, mouse.column, mouse.row));
        state.clear_which_key();
        if clicked_popup {
            return;
        }
    }

    let geom = compute_layout_geometry_with_registry(full_rect, state, Some(registry));
    let col = mouse.column;
    let row = mouse.row;

    // 0. If the `@`/`/` completion popup is open (and no divider drag is in progress), intercept
    //    clicks & wheel scrolls inside its hitbox so they operate on candidates instead of clicking
    //    through to the panes behind it.
    if state.drag_target.is_none() && state.is_insert_workspace() && state.completion.is_open() {
        let (comp_rect, comp_list_rect, comp_scroll_top) = {
            let cache = state.frame_cache.borrow();
            (
                cache.completion_rect,
                cache.completion_list_rect,
                cache.completion_scroll_top,
            )
        };
        if comp_rect.is_some_and(|r| rect_contains(r, col, row)) {
            match mouse.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    if let Some(list_rect) = comp_list_rect
                        && rect_contains(list_rect, col, row)
                    {
                        let target_idx =
                            comp_scroll_top + row.saturating_sub(list_rect.y) as usize;
                        if target_idx < state.completion.items.len() {
                            state.completion.selected = target_idx;
                            accept_tui_completion(state, registry);
                        }
                    }
                    return;
                }
                MouseEventKind::ScrollUp => {
                    state.completion.select_prev();
                    return;
                }
                MouseEventKind::ScrollDown => {
                    state.completion.select_next();
                    return;
                }
                _ => return,
            }
        }
    }

    // 0b. Click inside the floating attention notification banner: clicking `[×]` dismisses
    //     without jumping; clicking the card body jumps (1 alert) or opens the alert list (>=2).
    if state.drag_target.is_none()
        && state.is_normal_workspace()
        && matches!(mouse.kind, MouseEventKind::Down(MouseButton::Left))
    {
        let (banner_rect, dismiss_rect, banner_sess_idx, alert_count) = {
            let cache = state.frame_cache.borrow();
            (
                cache.attention_banner_rect,
                cache.attention_banner_dismiss_rect,
                cache.attention_banner_session_idx,
                cache.attention_banner_alert_count,
            )
        };
        if dismiss_rect.is_some_and(|r| rect_contains(r, col, row))
            && let Some(target_idx) = banner_sess_idx
        {
            state.clear_which_key();
            dismiss_attention_session(target_idx, state, registry);
            return;
        }
        if banner_rect.is_some_and(|r| rect_contains(r, col, row)) {
            state.clear_which_key();
            if alert_count >= 2 {
                open_attention_list(state, registry);
            } else if let Some(target_idx) = banner_sess_idx {
                if registry
                    .sessions
                    .get(target_idx)
                    .is_some_and(|s| s.attention.current().is_some())
                {
                    jump_to_attention_session(target_idx, full_rect, state, registry);
                } else {
                    state.frame_cache.borrow_mut().clear_attention_banner();
                }
            }
            return;
        }
    }

    match mouse.kind {
        MouseEventKind::Down(MouseButton::Left) => {
            state.clear_which_key();
            // 1. Check draggable dividers first (±1 column grab zone on vertical dividers).
            if let Some(div_x) = geom.tree_divider_x
                && col.abs_diff(div_x) <= 1
                && row < geom.status_rect.y
            {
                state.drag_target = Some(DragTarget::TreeDivider);
                return;
            }
            if let Some(div_x) = geom.split_divider_x
                && col.abs_diff(div_x) <= 1
                && row >= geom.panes_rect.y
                && row < geom.panes_rect.bottom()
            {
                state.drag_target = Some(DragTarget::SplitDivider);
                return;
            }
            if let Some(div_y) = geom.split_divider_y
                && row == div_y
                && col >= geom.panes_rect.x
                && col < geom.panes_rect.right()
            {
                state.drag_target = Some(DragTarget::SplitDivider);
                return;
            }

            // 2. Click inside bufferline toggles Workspace / BoardInbox tab using exact rendered ranges.
            if rect_contains(geom.bufferline_rect, col, row) {
                let [ws_range, board_range] = state.frame_cache.borrow().tab_x_ranges;
                let clicked_tab = if ws_range != (0, 0) || board_range != (0, 0) {
                    if col >= ws_range.0 && col < ws_range.1 {
                        Some(ActiveTab::Workspace)
                    } else if col >= board_range.0 && col < board_range.1 {
                        Some(ActiveTab::BoardInbox)
                    } else {
                        None
                    }
                } else {
                    let rel_x = col.saturating_sub(geom.bufferline_rect.x);
                    let split_x = (geom.bufferline_rect.width / 2).min(38);
                    if rel_x > split_x {
                        Some(ActiveTab::BoardInbox)
                    } else {
                        Some(ActiveTab::Workspace)
                    }
                };
                if let Some(target_tab) = clicked_tab {
                    if target_tab != state.tab {
                        toggle_tab_switch(target_tab, full_rect, state, registry).await;
                    }
                    state.set_base_mode(BaseMode::Normal);
                }
                return;
            }

            // 3. Click inside composer enters Insert mode.
            if rect_contains(geom.composer_rect, col, row) {
                state.set_base_mode(BaseMode::Insert);
                state.refresh_completion(registry);
                return;
            }

            // 4. Click inside Tree rail focuses Tree & selects/opens clicked row via FrameLayoutCache.
            if let Some(tree_rect) = geom.tree_rect
                && rect_contains(tree_rect, col, row)
            {
                state.set_base_mode(BaseMode::Normal);
                state.focus = FocusArea::Tree;
                if let Some(list_rect) = geom.tree_list_rect
                    && rect_contains(list_rect, col, row)
                {
                    let vis_row = row.saturating_sub(list_rect.y) as usize;
                    let clicked_idx = state
                        .frame_cache
                        .borrow()
                        .tree_row_map
                        .get(vis_row)
                        .copied()
                        .flatten();
                    if let Some(idx) = clicked_idx {
                        state.tree_selected = idx;
                        if let Some(entry) = state.tree_entries.get(idx).cloned() {
                            if let TreeEntry::SessionHeader { session_idx } = entry {
                                let clicked_caret = col < list_rect.x.saturating_add(3);
                                if clicked_caret
                                    && toggle_session_header_expanded(session_idx, state, registry)
                                {
                                    // Keep focus in Tree when toggling the fold caret.
                                } else {
                                    activate_session_header(session_idx, full_rect, state, registry);
                                }
                            } else {
                                open_entry_in_pane(entry, None, full_rect, state);
                            }
                        }
                    }
                }
                return;
            }

            // 5. Click inside Left / Right pane focuses that pane and syncs active_session_idx.
            if rect_contains(geom.left_pane_rect, col, row) {
                state.set_base_mode(BaseMode::Normal);
                state.focus = FocusArea::LeftPane;
                state.sync_active_session_from_stage();
            } else if let Some(right_rect) = geom.right_pane_rect
                && rect_contains(right_rect, col, row)
            {
                state.set_base_mode(BaseMode::Normal);
                state.focus = FocusArea::RightPane;
                state.sync_active_session_from_stage();
            }
        }
        MouseEventKind::Drag(MouseButton::Left) => {
            if state.drag_target.is_some() {
                state.frame_cache.borrow_mut().clear_attention_banner();
            }
            match state.drag_target {
                Some(DragTarget::TreeDivider) => {
                    let max_w = (full_rect.width / 2)
                        .max(18)
                        .min(full_rect.width.saturating_sub(24));
                    state.tree_width = col.clamp(18.min(max_w), max_w.max(18));
                }
                Some(DragTarget::SplitDivider) => {
                    if geom.split_divider_y.is_some() {
                        if geom.panes_rect.height > 4 {
                            let rel = row.saturating_sub(geom.panes_rect.y) as u32;
                            let pct =
                                ((rel * 100) / geom.panes_rect.height as u32).clamp(20, 80) as u16;
                            state.v_split_pct = pct;
                        }
                    } else if geom.split_divider_x.is_some() && geom.panes_rect.width > 12 {
                        let rel = col.saturating_sub(geom.panes_rect.x) as u32;
                        let pct =
                            ((rel * 100) / geom.panes_rect.width as u32).clamp(20, 80) as u16;
                        *state.active_split_pct_mut() = pct;
                    }
                }
                _ => {}
            }
        }
        MouseEventKind::Up(MouseButton::Left) => {
            state.drag_target = None;
        }
        MouseEventKind::ScrollUp => {
            if let Some(tree_rect) = geom.tree_rect
                && rect_contains(tree_rect, col, row)
            {
                state.tree_move_up();
            } else if let Some(right_rect) = geom.right_pane_rect
                && rect_contains(right_rect, col, row)
            {
                match state.tab {
                    ActiveTab::Workspace => state.right_scroll.scroll_up(3),
                    ActiveTab::BoardInbox => {
                        state.inbox_follow_selection.set(false);
                        state.inbox_scroll.scroll_up(3);
                    }
                }
            } else if rect_contains(geom.left_pane_rect, col, row) {
                match state.tab {
                    ActiveTab::Workspace => state.left_scroll.scroll_up(3),
                    ActiveTab::BoardInbox => {
                        state.board_follow_selection.set(false);
                        state.board_scroll.scroll_up(3);
                    }
                }
            }
        }
        MouseEventKind::ScrollDown => {
            if let Some(tree_rect) = geom.tree_rect
                && rect_contains(tree_rect, col, row)
            {
                state.tree_move_down();
            } else if let Some(right_rect) = geom.right_pane_rect
                && rect_contains(right_rect, col, row)
            {
                match state.tab {
                    ActiveTab::Workspace => state.right_scroll.scroll_down(3),
                    ActiveTab::BoardInbox => {
                        state.inbox_follow_selection.set(false);
                        state.inbox_scroll.scroll_down(3);
                    }
                }
            } else if rect_contains(geom.left_pane_rect, col, row) {
                match state.tab {
                    ActiveTab::Workspace => state.left_scroll.scroll_down(3),
                    ActiveTab::BoardInbox => {
                        state.board_follow_selection.set(false);
                        state.board_scroll.scroll_down(3);
                    }
                }
            }
        }
        _ => {}
    }
}
