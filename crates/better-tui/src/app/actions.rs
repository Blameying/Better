//! Unified semantic UI action executor (`execute_ui_action`) and shared workspace/pane/session
//! mutation helpers.

use anyhow::Result;
use ratatui::layout::Rect;
use std::path::PathBuf;

use crate::keymap::UiAction;
use crate::media::MAX_IMAGES_PER_PROMPT;
use crate::pty::FloatingPtyManager;
use crate::render::{floating_pty_inner_size_pct, is_stacked_split, layout_visibility};
use crate::sessions::{InboxItemSource, SessionRegistry, merged_inbox_items};
use crate::state::{
    ActiveTab, AppState, BaseMode, FocusArea, LayoutVisibility, OverlayKind, PaneScroll,
    PaneTarget, SplitLayout, TreeEntry,
};

use super::effects::{EffectChannel, UiEffect, dispatch_effect};
use super::event_loop::sync_attention_view_state;
use super::input_modals::{
    open_autonomy_manager, open_historical_session_modal, open_provider_picker,
    trigger_dir_completion,
};

/// Single authoritative executor for every semantic `UiAction` (shared across global shortcuts,
/// Normal-mode single keys/`Ctrl`/`Alt` chords, and `KeymapTrie` sequences).
pub(super) async fn execute_ui_action(
    action: UiAction,
    full_rect: Rect,
    vis: LayoutVisibility,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    match action {
        UiAction::ToggleTree => {
            state.show_tree = !state.show_tree;
            state.frame_cache.borrow_mut().invalidate_layout();
            state.coerce_focus(layout_visibility(full_rect, state));
            if state.is_insert_workspace() {
                state.refresh_completion(registry);
            }
        }
        UiAction::ToggleTreeFold => {
            if state.focus == FocusArea::Tree
                && let Some(TreeEntry::SessionHeader { session_idx }) =
                    state.selected_tree_entry().cloned()
            {
                toggle_session_header_expanded(session_idx, state, registry);
            }
        }
        UiAction::ToggleDetails => {
            state.expand_details = !state.expand_details;
            state.toast_info(if state.expand_details {
                "Expanded reasoning & tool outputs (Ctrl+O to fold)"
            } else {
                "Folded reasoning & tool outputs (Ctrl+O to expand)"
            });
        }
        UiAction::ClosePane => close_focused_pane_view(full_rect, state),
        UiAction::OpenAutonomyManager => {
            open_autonomy_manager(full_rect, state, registry, effects).await;
        }
        UiAction::RequestQuit => request_quit(state, registry, pty),
        UiAction::OpenHelp => {
            state.help_scroll.jump_top();
            state.push_overlay(OverlayKind::Help);
        }
        UiAction::NewSession => {
            let default_wd = selected_workdir(state, registry);
            state.open_new_session_modal_no_scan(&default_wd);
            trigger_dir_completion(full_rect, state, registry, default_wd, effects).await;
        }
        UiAction::OpenHistoricalSession => {
            open_historical_session_modal(full_rect, state, registry, effects).await;
        }
        UiAction::RenameSession => match state.composer_target() {
            PaneTarget::ExternalPeer { .. } => {
                state.toast_warn("Cannot rename an external process session");
            }
            PaneTarget::Lead { session_idx } | PaneTarget::Subagent { session_idx, .. } => {
                if let Some(sess) = registry.sessions.get(session_idx) {
                    let current_name = sess.display_name.clone();
                    state.open_rename_session_modal(session_idx, &current_name);
                }
            }
        },
        UiAction::CloseSession => {
            request_close_session(full_rect, state, registry, pty).await?;
        }
        UiAction::OpenProviderPicker => {
            open_provider_picker(full_rect, state, registry, effects).await;
        }
        UiAction::SplitSideBySide => {
            trigger_split_layout(SplitLayout::SideBySide, full_rect, state);
        }
        UiAction::SplitStacked => {
            trigger_split_layout(SplitLayout::Stacked, full_rect, state);
        }
        UiAction::ResetLayoutSizes => {
            state.reset_layout_sizes();
            state.toast_info("Reset pane widths and split ratio");
        }
        UiAction::FocusLeft => state.cycle_focus_left(vis),
        UiAction::FocusDownOrInput => {
            focus_stacked_or_composer(true, full_rect, vis, state, registry);
        }
        UiAction::FocusUp => {
            focus_stacked_or_composer(false, full_rect, vis, state, registry);
        }
        UiAction::FocusRight => state.cycle_focus_right(vis),
        UiAction::ResizeHorizontal(delta) => {
            resize_focused_pane_horizontal(delta, full_rect, state);
        }
        UiAction::VerticalNavOrResize(down) => {
            handle_vertical_arrow_nav_or_resize(down, full_rect, state);
        }
        UiAction::SwitchTabWorkspace => {
            toggle_tab_switch(ActiveTab::Workspace, full_rect, state, registry).await;
        }
        UiAction::SwitchTabBoardInbox => {
            toggle_tab_switch(ActiveTab::BoardInbox, full_rect, state, registry).await;
        }
        UiAction::ToggleTab => {
            let next = if state.tab == ActiveTab::Workspace {
                ActiveTab::BoardInbox
            } else {
                ActiveTab::Workspace
            };
            toggle_tab_switch(next, full_rect, state, registry).await;
        }
        UiAction::EnterInsertMode => {
            state.set_base_mode(BaseMode::Insert);
            state.refresh_completion(registry);
        }
        UiAction::StopCurrentTarget => {
            stop_current_target(state, registry).await?;
        }
        UiAction::OpenImagePreview => open_image_preview(state, registry),
        UiAction::AttachClipboardImage => {
            if state.pending_images.len() >= MAX_IMAGES_PER_PROMPT {
                state.toast_warn(format!("Max {MAX_IMAGES_PER_PROMPT} images per message"));
            } else {
                dispatch_effect(
                    UiEffect::AttachClipboardImage,
                    effects,
                    full_rect,
                    state,
                    registry,
                )
                .await;
            }
        }
        UiAction::ClearPendingImages => {
            if !state.pending_images.is_empty() {
                state.pending_images.clear();
                state.bump_preview_gen();
                state.toast_info("Cleared pending image attachments");
            }
        }
        UiAction::ToggleFloatingShell => {
            toggle_floating_pty(full_rect, state, registry, pty)?;
        }
        UiAction::RefreshAndRedraw => {
            registry.refresh_all_artifacts().await;
            state.rebuild_tree(registry);
            state.force_full_redraw = true;
            state.toast_info("Refreshed tasks, inbox, and external IPC peers");
        }
        UiAction::JumpToAlert => trigger_attention_action(full_rect, state, registry),
        UiAction::DismissTopAlert => dismiss_top_attention_session(state, registry),
    }
    Ok(())
}

pub(super) fn toggle_session_header_expanded(
    session_idx: usize,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> bool {
    if let Some(sess) = registry.sessions.get_mut(session_idx)
        && !sess.subagent_order.is_empty()
    {
        sess.expanded = !sess.expanded;
        state.rebuild_tree(registry);
        return true;
    }
    false
}

pub(super) fn activate_session_header(
    session_idx: usize,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) {
    let switched_session = state.active_session_idx != session_idx;
    state.active_session_idx = session_idx;
    state.tab = ActiveTab::Workspace;
    state.left_pane = PaneTarget::Lead { session_idx };
    state.left_scroll.jump_bottom();
    state.focus = FocusArea::LeftPane;
    state.last_stage_focus = FocusArea::LeftPane;
    if switched_session {
        state.board_scroll.jump_top();
        state.inbox_scroll.jump_top();
        state.board_selected = 0;
        state.inbox_selected = 0;
        state.inbox_expanded = false;
        state.board_follow_selection.set(true);
        state.inbox_follow_selection.set(true);
    }
    state.rebuild_tree(registry);
    state.coerce_focus(layout_visibility(full_rect, state));
}

pub(super) fn jump_to_attention_session(
    session_idx: usize,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) {
    if session_idx >= registry.sessions.len() {
        return;
    }
    let switched_session = state.active_session_idx != session_idx;
    state.active_session_idx = session_idx;
    state.tab = ActiveTab::Workspace;
    let vis = layout_visibility(full_rect, state);
    if vis.right_pane && state.right_pane == Some(PaneTarget::Lead { session_idx }) {
        state.right_scroll.jump_bottom();
        state.focus = FocusArea::RightPane;
        state.last_stage_focus = FocusArea::RightPane;
    } else {
        state.left_pane = PaneTarget::Lead { session_idx };
        state.left_scroll.jump_bottom();
        state.focus = FocusArea::LeftPane;
        state.last_stage_focus = FocusArea::LeftPane;
    }
    state.reset_to_base_mode(BaseMode::Normal);
    if switched_session {
        state.board_scroll.jump_top();
        state.inbox_scroll.jump_top();
        state.board_selected = 0;
        state.inbox_selected = 0;
        state.inbox_expanded = false;
        state.board_follow_selection.set(true);
        state.inbox_follow_selection.set(true);
    }
    state.rebuild_tree(registry);
    if let Some(pos) = state
        .tree_entries
        .iter()
        .position(|e| matches!(e, TreeEntry::SessionHeader { session_idx: i } if *i == session_idx))
    {
        state.tree_selected = pos;
    }
    state.coerce_focus(layout_visibility(full_rect, state));
    sync_attention_view_state(full_rect, state, registry, false);
    if let Some(sess) = registry.sessions.get(session_idx) {
        state.toast_info(format!("Viewing completed session: {}", sess.display_name));
    }
}

pub(super) fn dismiss_attention_session(
    session_idx: usize,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> bool {
    let Some(sess) = registry.sessions.get(session_idx) else {
        return false;
    };
    let Some(notif) = sess.attention.current() else {
        return false;
    };
    let cleared = sess.attention.acknowledge(Some(notif.id)).is_some();
    if cleared {
        state.frame_cache.borrow_mut().clear_attention_banner();
        state.toast_info(format!("Dismissed alert: {}", sess.display_name));
    }
    cleared
}

fn dismiss_top_attention_session(state: &mut AppState, registry: &mut SessionRegistry) {
    let alerts = registry.active_attention_notifications();
    if let Some((target_idx, _, _)) = alerts.first() {
        dismiss_attention_session(*target_idx, state, registry);
    } else {
        state.toast_info("No pending session completion alerts");
    }
}

pub(super) fn open_attention_list(state: &mut AppState, registry: &SessionRegistry) {
    let alerts = registry.active_attention_notifications();
    if alerts.is_empty() {
        state.toast_info("No pending session completion alerts");
        return;
    }
    state.attention_list_selected = 0;
    state.push_overlay(OverlayKind::AttentionList);
}

fn trigger_attention_action(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) {
    let alerts = registry.active_attention_notifications();
    match alerts.len() {
        0 => {
            state.toast_info("No pending session completion alerts");
        }
        1 => {
            let target_idx = alerts[0].0;
            jump_to_attention_session(target_idx, full_rect, state, registry);
        }
        _ => {
            open_attention_list(state, registry);
        }
    }
}

fn quit_confirmation_reasons(
    registry: &SessionRegistry,
    pty: &FloatingPtyManager,
) -> Vec<String> {
    let mut reasons = Vec::new();
    if registry.sessions.len() > 1 {
        reasons.push(format!("{} live sessions open", registry.sessions.len()));
    }
    let busy_leads = registry
        .sessions
        .iter()
        .filter(|s| s.lead_transcript.busy || s.session.is_busy())
        .count();
    let running_subs: usize = registry
        .sessions
        .iter()
        .map(|s| {
            s.subagents
                .values()
                .filter(|sub| sub.snapshot.state == better_team::AgentState::Running)
                .count()
        })
        .sum();
    if busy_leads + running_subs > 0 {
        reasons.push(format!(
            "{} active agent turn(s) / running subagent(s)",
            busy_leads + running_subs
        ));
    }
    let active_goals = registry
        .sessions
        .iter()
        .filter(|s| {
            s.goal_store.get().is_some_and(|g| {
                g.status == better_session::GoalStatus::Active
                    || (g.status == better_session::GoalStatus::BudgetLimited
                        && !g.budget_limit_prompted)
            })
        })
        .count();
    let active_loops: usize = registry
        .sessions
        .iter()
        .map(|s| s.cron_store.active_count())
        .sum();
    if active_goals + active_loops > 0 {
        reasons.push(format!(
            "{} active /goal or /loop schedule(s)",
            active_goals + active_loops
        ));
    }
    let active_ptys = pty.tabs.iter().filter(|t| !t.is_exited()).count();
    if active_ptys > 0 {
        reasons.push(format!("{active_ptys} running floating shell tab(s)"));
    }
    reasons
}

pub(super) fn request_quit(
    state: &mut AppState,
    registry: &SessionRegistry,
    pty: &FloatingPtyManager,
) {
    if state.active_overlay() == Some(OverlayKind::ConfirmQuit) {
        state.should_quit = true;
        return;
    }
    let reasons = quit_confirmation_reasons(registry, pty);
    if reasons.is_empty() {
        state.should_quit = true;
    } else {
        state.quit_confirm_reasons = reasons;
        state.push_overlay(OverlayKind::ConfirmQuit);
    }
}

async fn request_close_session(
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &FloatingPtyManager,
) -> Result<()> {
    if registry.sessions.len() <= 1 {
        request_quit(state, registry, pty);
        return Ok(());
    }
    let target_idx = match state.composer_target() {
        PaneTarget::Lead { session_idx } | PaneTarget::Subagent { session_idx, .. } => session_idx,
        PaneTarget::ExternalPeer { .. } => state.active_session_idx,
    }
    .min(registry.sessions.len() - 1);

    let reasons = registry.sessions[target_idx].active_work_reasons();
    if reasons.is_empty() {
        execute_close_session(target_idx, full_rect, state, registry).await?;
    } else {
        state.close_session_idx = target_idx;
        state.close_session_reasons = reasons;
        state.push_overlay(OverlayKind::ConfirmCloseSession);
    }
    Ok(())
}

pub(super) async fn execute_close_session(
    idx: usize,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    let closed_name = registry.close_session(idx).await?;
    state.remap_after_session_removed(idx, registry.sessions.len());
    state.reset_to_base_mode(BaseMode::Normal);
    state.rebuild_tree(registry);
    state.coerce_focus(layout_visibility(full_rect, state));
    state.toast_info(format!("Closed session `{closed_name}`"));
    Ok(())
}

pub(super) fn open_image_preview(state: &mut AppState, registry: &SessionRegistry) {
    let count = state.preview_items(registry).len();
    if count == 0 {
        state.toast_info("No images to preview (Ctrl+V to paste or drop an image file)");
        return;
    }
    state.preview_index = 0;
    state.bump_preview_gen();
    state.push_overlay(OverlayKind::ImagePreview);
}

pub(super) async fn stop_current_target(
    state: &mut AppState,
    registry: &mut SessionRegistry,
) -> Result<()> {
    let target = state.composer_target();
    match target {
        PaneTarget::Lead { session_idx } => {
            if let Some(sess) = registry.sessions.get_mut(session_idx) {
                let msg = sess.stop_target(None).await?;
                state.toast_info(msg);
            }
        }
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => {
            if let Some(sess) = registry.sessions.get_mut(session_idx) {
                let msg = sess.stop_target(Some(&agent_id)).await?;
                sess.refresh_team_artifacts().await;
                state.rebuild_tree(registry);
                state.toast_info(msg);
            }
        }
        PaneTarget::ExternalPeer { .. } => {
            state.toast_warn("Cannot stop an external process session");
        }
    }
    Ok(())
}

fn resize_focused_pane_horizontal(delta: i16, full_rect: Rect, state: &mut AppState) {
    let vis = layout_visibility(full_rect, state);
    let stacked = is_stacked_split(full_rect, state);
    if state.focus == FocusArea::Tree && vis.tree {
        let max_w = (full_rect.width / 2)
            .max(18)
            .min(full_rect.width.saturating_sub(24));
        let next = (state.tree_width as i16 + delta).clamp(18.min(max_w as i16), max_w as i16);
        state.tree_width = next as u16;
        state.toast_info(format!("Sidebar width: {} cols (= to reset)", state.tree_width));
    } else if vis.right_pane && !stacked {
        // Right pane resize feels natural: `Right` widens left or shrinks right consistently with
        // LunarVim `:vertical resize +/-` direction.
        let pct_delta = if delta > 0 { 5i16 } else { -5i16 };
        let pct_slot = state.active_split_pct_mut();
        let next = (*pct_slot as i16 + pct_delta).clamp(20, 80) as u16;
        *pct_slot = next;
        state.toast_info(format!(
            "Split ratio: {next}% / {}% (= to reset)",
            100 - next
        ));
    } else if vis.tree {
        let max_w = (full_rect.width / 2)
            .max(18)
            .min(full_rect.width.saturating_sub(24));
        let next = (state.tree_width as i16 + delta).clamp(18.min(max_w as i16), max_w as i16);
        state.tree_width = next as u16;
        state.toast_info(format!("Sidebar width: {} cols (= to reset)", state.tree_width));
    }
}

fn resize_stacked_split_vertical(pct_delta: i16, state: &mut AppState) {
    let next = (state.v_split_pct as i16 + pct_delta).clamp(20, 80) as u16;
    state.v_split_pct = next;
    state.toast_info(format!(
        "Top/Bottom split: {next}% / {}% (= to reset)",
        100 - next
    ));
}

fn focus_stacked_or_composer(
    down: bool,
    full_rect: Rect,
    vis: LayoutVisibility,
    state: &mut AppState,
    registry: &SessionRegistry,
) {
    let stacked = is_stacked_split(full_rect, state);
    if down {
        if stacked && state.focus == FocusArea::LeftPane {
            state.focus = FocusArea::RightPane;
            state.sync_active_session_from_stage();
        } else {
            state.set_base_mode(BaseMode::Insert);
            state.refresh_completion(registry);
        }
    } else if stacked && state.focus == FocusArea::RightPane {
        state.focus = FocusArea::LeftPane;
        state.sync_active_session_from_stage();
    } else {
        state.cycle_focus_left(vis);
    }
}

fn handle_vertical_arrow_nav_or_resize(down: bool, full_rect: Rect, state: &mut AppState) {
    if is_stacked_split(full_rect, state)
        && matches!(state.focus, FocusArea::LeftPane | FocusArea::RightPane)
    {
        resize_stacked_split_vertical(if down { 5 } else { -5 }, state);
        return;
    }
    match (state.tab, state.effective_stage_focus(), down) {
        (ActiveTab::Workspace, FocusArea::RightPane, false) => state.right_scroll.scroll_up(6),
        (ActiveTab::Workspace, FocusArea::RightPane, true) => state.right_scroll.scroll_down(6),
        (ActiveTab::Workspace, _, false) => state.left_scroll.scroll_up(6),
        (ActiveTab::Workspace, _, true) => state.left_scroll.scroll_down(6),
        (ActiveTab::BoardInbox, FocusArea::RightPane, false) => {
            state.inbox_follow_selection.set(false);
            state.inbox_scroll.scroll_up(4);
        }
        (ActiveTab::BoardInbox, FocusArea::RightPane, true) => {
            state.inbox_follow_selection.set(false);
            state.inbox_scroll.scroll_down(4);
        }
        (ActiveTab::BoardInbox, _, false) => {
            state.board_follow_selection.set(false);
            state.board_scroll.scroll_up(3);
        }
        (ActiveTab::BoardInbox, _, true) => {
            state.board_follow_selection.set(false);
            state.board_scroll.scroll_down(3);
        }
    }
}

pub(super) async fn toggle_tab_switch(
    target: ActiveTab,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) {
    if target == ActiveTab::BoardInbox {
        registry.refresh_all_artifacts().await;
        state.rebuild_tree(registry);
        state.tab = ActiveTab::BoardInbox;
        state.board_scroll.jump_top();
        state.inbox_scroll.jump_top();
    } else {
        state.tab = ActiveTab::Workspace;
    }
    state.coerce_focus(layout_visibility(full_rect, state));
}

fn toggle_floating_pty(
    full_rect: Rect,
    state: &mut AppState,
    registry: &SessionRegistry,
    pty: &mut FloatingPtyManager,
) -> Result<()> {
    let (rows, cols) =
        floating_pty_inner_size_pct(full_rect, state.pty_width_pct, state.pty_height_pct);
    let default_cwd = selected_workdir(state, registry);
    let opened = if !pty.visible && pty.tabs.is_empty() {
        let label = selected_shell_label(state, registry);
        pty.open_tab(label, default_cwd, rows, cols)?;
        true
    } else {
        pty.toggle(&default_cwd, rows, cols)?
    };
    if opened {
        state.push_overlay(OverlayKind::FloatingPty);
    } else {
        state.remove_overlay(OverlayKind::FloatingPty);
        if state.is_insert_workspace() {
            state.refresh_completion(registry);
        }
    }
    debug_assert_eq!(
        pty.visible,
        state.active_overlay() == Some(OverlayKind::FloatingPty)
    );
    Ok(())
}

fn close_focused_pane_view(full_rect: Rect, state: &mut AppState) {
    let closed = if state.tab == ActiveTab::BoardInbox {
        state.tab = ActiveTab::Workspace;
        true
    } else if state.effective_stage_focus() == FocusArea::LeftPane
        && let Some(promoted) = state.right_pane.take()
    {
        state.left_pane = promoted;
        state.left_scroll = std::mem::take(&mut state.right_scroll);
        true
    } else {
        let had_right = state.right_pane.take().is_some();
        if had_right {
            state.right_scroll = PaneScroll::bottom();
        }
        had_right
    };
    state.coerce_focus(layout_visibility(full_rect, state));
    if closed {
        state.toast_info("Closed pane view (running tasks stay active)");
    }
}

fn trigger_split_layout(layout: SplitLayout, full_rect: Rect, state: &mut AppState) {
    // Only open a sidebar entry into a split pane when the sidebar `Tree` is actually focused.
    if state.focus == FocusArea::Tree {
        if let Some(entry) = state.selected_tree_entry().cloned() {
            open_entry_in_pane(entry, Some(layout), full_rect, state);
        }
        return;
    }

    // If focused on an already-split workspace pane, switch its orientation in place.
    if state.tab == ActiveTab::Workspace && state.right_pane.is_some() {
        state.split_layout = layout;
        let vis = layout_visibility(full_rect, state);
        state.coerce_focus(vis);
        let label = if !vis.right_pane {
            match layout {
                SplitLayout::SideBySide => {
                    "Terminal too narrow for side-by-side split (hide sidebar with Ctrl+B or widen terminal)"
                }
                SplitLayout::Stacked => {
                    "Terminal too short for stacked split (need >= 18 rows)"
                }
            }
        } else {
            match layout {
                SplitLayout::SideBySide => "Switched split to side-by-side (left/right)",
                SplitLayout::Stacked => "Switched split to stacked (top/bottom)",
            }
        };
        state.toast_info(label);
        return;
    }

    state.toast_info(if state.tab == ActiveTab::BoardInbox {
        "Switch to Workspace (1) or focus sidebar (h) to open a split pane"
    } else {
        "Focus sidebar (h) and select a session or subagent, then press v/s to split"
    });
}

pub(super) fn open_entry_in_pane(
    entry: TreeEntry,
    split: Option<SplitLayout>,
    full_rect: Rect,
    state: &mut AppState,
) {
    match entry {
        TreeEntry::SessionHeader { session_idx } => {
            state.tab = ActiveTab::Workspace;
            let target = PaneTarget::Lead { session_idx };
            if let Some(layout) = split {
                state.split_layout = layout;
                state.right_pane = Some(target);
                state.right_scroll.jump_bottom();
                state.focus = FocusArea::RightPane;
            } else {
                state.left_pane = target;
                state.left_scroll.jump_bottom();
                state.focus = FocusArea::LeftPane;
            }
        }
        TreeEntry::Subagent {
            session_idx,
            agent_id,
        } => {
            state.tab = ActiveTab::Workspace;
            let target = PaneTarget::Subagent {
                session_idx,
                agent_id,
            };
            if let Some(layout) = split {
                state.split_layout = layout;
                state.right_pane = Some(target);
                state.right_scroll.jump_bottom();
                state.focus = FocusArea::RightPane;
            } else {
                state.left_pane = target;
                state.left_scroll.jump_bottom();
                state.focus = FocusArea::LeftPane;
            }
        }
        TreeEntry::Tasks => {
            state.tab = ActiveTab::BoardInbox;
            state.board_scroll.jump_top();
            state.focus = FocusArea::LeftPane;
        }
        TreeEntry::Inbox => {
            state.tab = ActiveTab::BoardInbox;
            state.inbox_scroll.jump_top();
            state.focus = FocusArea::RightPane;
        }
        TreeEntry::ExternalPeer { session_id } => {
            state.tab = ActiveTab::Workspace;
            let target = PaneTarget::ExternalPeer { session_id };
            if let Some(layout) = split {
                state.split_layout = layout;
                state.right_pane = Some(target);
                state.right_scroll.jump_bottom();
                state.focus = FocusArea::RightPane;
            } else {
                state.left_pane = target;
                state.left_scroll.jump_bottom();
                state.focus = FocusArea::LeftPane;
            }
        }
    }
    state.coerce_focus(layout_visibility(full_rect, state));
}

pub(super) fn activate_board_inbox_selection(
    full_rect: Rect,
    state: &mut AppState,
    registry: &SessionRegistry,
) {
    let sess_idx = state.active_session_idx;
    let Some(sess) = registry.sessions.get(sess_idx) else {
        return;
    };
    if state.focus == FocusArea::RightPane {
        let items = merged_inbox_items(sess);
        if items.is_empty() {
            return;
        }
        state.inbox_selected = state.inbox_selected.min(items.len() - 1);
        state.inbox_expanded = !state.inbox_expanded;
        state.inbox_follow_selection.set(true);
        return;
    }
    if sess.tasks.is_empty() {
        return;
    }
    let idx = state.board_selected.min(sess.tasks.len() - 1);
    let task = &sess.tasks[idx];
    if let Some(ref owner) = task.owner
        && sess.subagents.contains_key(owner)
    {
        let target = PaneTarget::Subagent {
            session_idx: sess_idx,
            agent_id: owner.clone(),
        };
        state.tab = ActiveTab::Workspace;
        let vis = layout_visibility(full_rect, state);
        if vis.right_pane && state.right_pane.as_ref() == Some(&target) {
            state.right_scroll.jump_bottom();
            state.focus = FocusArea::RightPane;
            state.last_stage_focus = FocusArea::RightPane;
        } else {
            state.left_pane = target;
            state.left_scroll.jump_bottom();
            state.focus = FocusArea::LeftPane;
            state.last_stage_focus = FocusArea::LeftPane;
        }
        state.coerce_focus(vis);
        state.toast_info(format!("Jumped to subagent `{owner}` for task #{}", task.id));
    } else {
        let owner_lbl = task.owner.as_deref().unwrap_or("unassigned");
        let desc = task.description.trim();
        if desc.is_empty() {
            state.toast_info(format!("#{} [{}] {}", task.id, owner_lbl, task.subject));
        } else {
            state.toast_info(format!(
                "#{} [{}] {}: {}",
                task.id, owner_lbl, task.subject, desc
            ));
        }
    }
}

pub(super) fn reply_selected_inbox_item(
    full_rect: Rect,
    state: &mut AppState,
    registry: &SessionRegistry,
) {
    let sess_idx = state.active_session_idx;
    let Some(sess) = registry.sessions.get(sess_idx) else {
        return;
    };
    let items = merged_inbox_items(sess);
    if items.is_empty() {
        state.toast_info("No inbox messages to reply to");
        return;
    }
    let idx = state.inbox_selected.min(items.len() - 1);
    let target = match &items[idx].source {
        InboxItemSource::Ipc { from_session } => {
            if let Some(local_idx) = registry
                .sessions
                .iter()
                .position(|s| s.session_id == *from_session)
            {
                PaneTarget::Lead {
                    session_idx: local_idx,
                }
            } else {
                if !registry.is_external_peer_online(from_session) {
                    state.toast_warn(format!(
                        "External peer `{from_session}` is offline (press r to refresh)"
                    ));
                    return;
                }
                PaneTarget::ExternalPeer {
                    session_id: from_session.clone(),
                }
            }
        }
        InboxItemSource::Mailbox { from, .. } => {
            if sess.subagents.contains_key(from) {
                PaneTarget::Subagent {
                    session_idx: sess_idx,
                    agent_id: from.clone(),
                }
            } else {
                PaneTarget::Lead {
                    session_idx: sess_idx,
                }
            }
        }
    };
    state.tab = ActiveTab::Workspace;
    state.left_pane = target;
    state.left_scroll.jump_bottom();
    state.focus = FocusArea::LeftPane;
    state.coerce_focus(layout_visibility(full_rect, state));
    state.set_base_mode(BaseMode::Insert);
    state.refresh_completion(registry);
    state.toast_info("Replying to selected inbox sender");
}

pub(super) fn selected_workdir(state: &AppState, registry: &SessionRegistry) -> PathBuf {
    match state.composer_target() {
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => registry
            .sessions
            .get(session_idx)
            .and_then(|s| s.subagents.get(&agent_id))
            .map(|sub| {
                sub.snapshot
                    .worktree_path
                    .clone()
                    .unwrap_or_else(|| sub.snapshot.workdir.clone())
            })
            .unwrap_or_else(|| registry.launch.workdir.clone()),
        PaneTarget::Lead { session_idx } => registry
            .sessions
            .get(session_idx)
            .map(|s| s.workdir.clone())
            .unwrap_or_else(|| registry.launch.workdir.clone()),
        PaneTarget::ExternalPeer { session_id } => registry
            .external_peers
            .iter()
            .find(|p| {
                p.session_id == session_id
                    && registry.external_peer_valid_workdirs.contains(&p.session_id)
            })
            .map(|p| PathBuf::from(&p.workdir))
            .unwrap_or_else(|| registry.launch.workdir.clone()),
    }
}

pub(super) fn selected_shell_label(state: &AppState, registry: &SessionRegistry) -> Option<String> {
    match state.composer_target() {
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => {
            let is_wt = registry
                .sessions
                .get(session_idx)
                .and_then(|s| s.subagents.get(&agent_id))
                .is_some_and(|sub| sub.snapshot.worktree_path.is_some());
            if is_wt {
                Some(format!("wt/{agent_id}"))
            } else {
                Some(agent_id)
            }
        }
        PaneTarget::Lead { session_idx } => registry
            .sessions
            .get(session_idx)
            .map(|s| s.display_name.clone()),
        PaneTarget::ExternalPeer { session_id } => {
            Some(registry.external_peer_label(&session_id).to_string())
        }
    }
}
