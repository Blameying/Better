//! Ratatui renderer implementing Direction A ("Lunar Surface").

use better_session::{CompletionItemKind, CompletionTriggerKind, service_presets};
use better_team::{AgentState, TaskStatus};
use ratatui::Frame;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Cell, Clear, Paragraph, Row, Table};
use ratatui_image::StatefulImage;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::markdown::render_markdown_for_block;
use crate::media::{ImagePreviewState, format_bytes_human};
use crate::pty::{FloatingPtyManager, vt100_cell_style};
use crate::sessions::{InboxItemSource, LiveSession, SessionRegistry, merged_inbox_items};
use crate::state::{
    ActiveTab, AppState, BaseMode, DragTarget, FocusArea, LayoutVisibility, NewSessionField,
    OverlayKind, PaneScroll, PaneTarget, PendingPrefix, SplitLayout, TextInput, ToastLevel,
    TreeEntry,
};
use crate::theme;
use crate::transcript::{
    ToolRunState, TranscriptBlock, TranscriptBuffer, sanitize_single_line, truncate_display_width,
};

/// Classic BMP Nerd Font Mono icons (1-cell width in both `unicode-width` and Nerd Font Mono).
const NF_LEAD: &str = "\u{f489}"; // Octicons terminal (lead agent / session)
const NF_SUBAGENT: &str = "\u{f085}"; // FontAwesome cogs (subagent / teammate)
const NF_TASKS: &str = "\u{f0ae}"; // FontAwesome tasks (DAG task board)
const NF_INBOX: &str = "\u{f01c}"; // FontAwesome inbox (mailbox & IPC)
const NF_PEER: &str = "\u{f0c1}"; // FontAwesome link (external IPC peer)
const NF_GIT: &str = "\u{f126}"; // FontAwesome git branch
const NF_LOOP: &str = "\u{f017}"; // FontAwesome clock (scheduled /loop)

/// 1-cell rotating Braille spinner frames (includes `⣟`) shown while responses/tools are running.
const SPINNER_FRAMES: &[&str] = &["⣾", "⣽", "⣻", "⢿", "⡿", "⣟", "⣯", "⣷"];

fn spinner_glyph(state: &AppState) -> &'static str {
    SPINNER_FRAMES[state.spinner_tick % SPINNER_FRAMES.len()]
}

/// Exact computed screen geometry shared by `render_app` and mouse hit-testing / drag-resize.
#[derive(Debug, Clone, Copy)]
pub struct LayoutGeometry {
    pub vis: LayoutVisibility,
    pub tree_rect: Option<Rect>,
    pub tree_list_rect: Option<Rect>,
    pub tree_divider_x: Option<u16>,
    pub stage_rect: Rect,
    pub bufferline_rect: Rect,
    pub panes_rect: Rect,
    pub left_pane_rect: Rect,
    pub split_divider_x: Option<u16>,
    pub split_divider_y: Option<u16>,
    pub right_pane_rect: Option<Rect>,
    pub attach_rect: Option<Rect>,
    pub composer_rect: Rect,
    pub status_rect: Rect,
}

fn effective_tree_width(area_width: u16, requested: u16) -> u16 {
    let max_w = (area_width / 2).max(18).min(area_width.saturating_sub(24));
    requested.clamp(18.min(max_w), max_w.max(18.min(area_width)))
}

/// Single source of truth for whether the left tree rail and right split column are rendered
/// at the given terminal dimensions.
pub fn layout_visibility(area: Rect, state: &AppState) -> LayoutVisibility {
    let tree = state.show_tree && area.width >= 72;
    let gutter_w: u16 = if area.width >= 104 { 3 } else { 1 };
    let stage_w = if tree {
        let tree_w = effective_tree_width(area.width, state.tree_width);
        area.width.saturating_sub(tree_w + gutter_w)
    } else {
        area.width
    };
    let right_pane = match state.tab {
        ActiveTab::Workspace => match state.split_layout {
            SplitLayout::SideBySide => state.right_pane.is_some() && stage_w >= 60,
            SplitLayout::Stacked => state.right_pane.is_some() && area.height >= 18,
        },
        ActiveTab::BoardInbox => stage_w >= 56 || (!tree && area.height >= 18),
    };
    LayoutVisibility { tree, right_pane }
}

/// Single source of truth for whether the active stage is split vertically (top/bottom panes):
/// true for Workspace `SplitLayout::Stacked` and for narrow `BoardInbox` terminals where the
/// stage is narrower than 56 columns with at least 18 rows.
pub fn is_stacked_split(area: Rect, state: &AppState) -> bool {
    let vis = layout_visibility(area, state);
    if !vis.right_pane {
        return false;
    }
    match state.tab {
        ActiveTab::Workspace => state.split_layout == SplitLayout::Stacked,
        ActiveTab::BoardInbox => {
            let gutter_w: u16 = if area.width >= 104 { 3 } else { 1 };
            let stage_w = if vis.tree {
                let tree_w = effective_tree_width(area.width, state.tree_width);
                area.width.saturating_sub(tree_w + gutter_w)
            } else {
                area.width
            };
            stage_w < 56
        }
    }
}

/// Compute the complete layout geometry for both rendering and mouse interaction.
pub fn compute_layout_geometry(area: Rect, state: &AppState) -> LayoutGeometry {
    compute_layout_geometry_with_registry(area, state, None)
}

/// Compute exact layout geometry using live session names from `registry` so composer height
/// matches `render_composer` column-for-column.
pub fn compute_layout_geometry_with_registry(
    area: Rect,
    state: &AppState,
    registry: Option<&SessionRegistry>,
) -> LayoutGeometry {
    let vis = layout_visibility(area, state);
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(1)])
        .split(area);
    let body_area = outer[0];
    let status_rect = outer[1];

    let tree_gutter_w: u16 = if body_area.width >= 104 { 3 } else { 1 };
    let (tree_rect, tree_list_rect, tree_divider_x, stage_rect) = if vis.tree {
        let tree_w = effective_tree_width(body_area.width, state.tree_width);
        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(tree_w),
                Constraint::Length(tree_gutter_w),
                Constraint::Min(20),
            ])
            .split(body_area);
        let t_rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Length(1),
                Constraint::Min(1),
                Constraint::Length(1),
                Constraint::Length(1),
            ])
            .split(cols[0]);
        let div_x = cols[1].x + cols[1].width / 2;
        (Some(cols[0]), Some(t_rows[2]), Some(div_x), cols[2])
    } else {
        (None, None, None, body_area)
    };

    let attach_h = if state.pending_images.is_empty() { 0 } else { 1 };
    let stacked_split = is_stacked_split(area, state);
    let composer_h = compute_composer_height(
        stage_rect.width,
        stage_rect.height,
        attach_h,
        stacked_split,
        state,
        registry,
    );
    let stage_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(3),
            Constraint::Length(1),
            Constraint::Length(attach_h),
            Constraint::Length(composer_h),
        ])
        .split(stage_rect);

    let panes_rect = stage_rows[2];
    let split_gutter_w: u16 = if panes_rect.width >= 84 { 3 } else { 1 };
    let (left_pane_rect, split_divider_x, split_divider_y, right_pane_rect) = if vis.right_pane {
        if stacked_split {
            let pct = state.v_split_pct.clamp(20, 80);
            let avail = panes_rect.height.saturating_sub(1);
            let min_pane = 3u32.min(avail as u32 / 2).max(1.min(avail as u32));
            let max_top = (avail as u32).saturating_sub(min_pane).max(min_pane);
            let top_h = ((avail as u32 * pct as u32) / 100).clamp(min_pane, max_top) as u16;
            let v_rows = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(top_h),
                    Constraint::Length(1),
                    Constraint::Min(min_pane as u16),
                ])
                .split(panes_rect);
            (v_rows[0], None, Some(v_rows[1].y), Some(v_rows[2]))
        } else {
            let pct = state.active_split_pct().clamp(20, 80);
            let avail = panes_rect.width.saturating_sub(split_gutter_w);
            let left_w = ((avail as u32 * pct as u32) / 100)
                .clamp(12.min(avail as u32), avail.saturating_sub(12).max(12) as u32)
                as u16;
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Length(left_w),
                    Constraint::Length(split_gutter_w),
                    Constraint::Min(10),
                ])
                .split(panes_rect);
            let div_x = cols[1].x + cols[1].width / 2;
            (cols[0], Some(div_x), None, Some(cols[2]))
        }
    } else {
        (panes_rect, None, None, None)
    };

    LayoutGeometry {
        vis,
        tree_rect,
        tree_list_rect,
        tree_divider_x,
        stage_rect,
        bufferline_rect: stage_rows[0],
        panes_rect,
        left_pane_rect,
        split_divider_x,
        split_divider_y,
        right_pane_rect,
        attach_rect: (attach_h > 0).then_some(stage_rows[4]),
        composer_rect: stage_rows[5],
        status_rect,
    }
}

/// Compute the inner `(rows, cols)` of the centered floating PTY window using default size (84%×80%).
pub fn floating_pty_inner_size(area: Rect) -> (u16, u16) {
    floating_pty_inner_size_pct(area, 84, 80)
}

/// Compute the inner `(rows, cols)` of the centered floating PTY window at custom percentage dimensions.
pub fn floating_pty_inner_size_pct(area: Rect, w_pct: u16, h_pct: u16) -> (u16, u16) {
    let rect = centered_rect(w_pct.clamp(40, 96), h_pct.clamp(35, 94), area);
    // 2 border rows + 1 header row + 1 footer hint row = 4 vertical chrome rows; 2 border cols.
    let rows = rect.height.saturating_sub(4).max(4);
    let cols = rect.width.saturating_sub(2).max(20);
    (rows, cols)
}

pub fn render_app(
    frame: &mut Frame,
    state: &AppState,
    registry: &SessionRegistry,
    pty: &FloatingPtyManager,
    preview: &mut ImagePreviewState,
) {
    let area = frame.area();
    frame.render_widget(Block::default().style(theme::main_bg()), area);

    if area.width < 32 || area.height < 10 {
        state.frame_cache.borrow_mut().invalidate_layout();
        let warn = Paragraph::new("Terminal too small (need >= 32x10)")
            .style(Style::default().fg(theme::AMBER).bg(theme::BG_MAIN));
        frame.render_widget(warn, area);
        return;
    }

    let geom = compute_layout_geometry_with_registry(area, state, Some(registry));

    if let Some(tree_rect) = geom.tree_rect {
        render_tree_rail(frame, tree_rect, state, registry);
        if let Some(div_x) = geom.tree_divider_x {
            let gutter = Rect::new(
                tree_rect.right(),
                tree_rect.y,
                geom.stage_rect.x.saturating_sub(tree_rect.right()),
                tree_rect.height,
            );
            render_v_gutter(
                frame.buffer_mut(),
                gutter,
                div_x,
                theme::BG_RAIL,
                theme::BG_MAIN,
                state.drag_target == Some(DragTarget::TreeDivider),
                state.focus == FocusArea::Tree,
            );
        }
    } else {
        state.frame_cache.borrow_mut().tree_row_map.clear();
    }

    let stage_top_hair = Rect::new(
        geom.stage_rect.x,
        geom.bufferline_rect.y + 1,
        geom.stage_rect.width,
        1,
    );
    let composer_top_hair_y = geom
        .attach_rect
        .map(|r| r.y.saturating_sub(1))
        .unwrap_or_else(|| geom.composer_rect.y.saturating_sub(1));
    let composer_top_hair = Rect::new(geom.stage_rect.x, composer_top_hair_y, geom.stage_rect.width, 1);

    render_bufferline(frame, geom.bufferline_rect, state, registry, pty);
    render_h_hairline(frame.buffer_mut(), stage_top_hair, theme::BG_MAIN);

    match state.tab {
        ActiveTab::Workspace => render_workspace_panes(frame, &geom, state, registry),
        ActiveTab::BoardInbox => render_board_and_inbox(frame, &geom, state, registry),
    }

    render_h_hairline(frame.buffer_mut(), composer_top_hair, theme::BG_INPUT);
    if let Some(attach_rect) = geom.attach_rect {
        render_pending_images_bar(frame, attach_rect, state);
    }
    let trigger_anchor_x = render_composer(frame, geom.composer_rect, state, registry);
    render_statusline(frame, geom.status_rect, state, registry);

    state.frame_cache.borrow_mut().invalidate_overlays();

    // Overlays (highest z-order determined by top of `overlay_stack`)
    match state.active_overlay() {
        Some(OverlayKind::FloatingPty) => render_floating_pty(frame, area, state, pty),
        Some(OverlayKind::ImagePreview) => {
            render_image_preview_modal(frame, area, state, registry, preview)
        }
        Some(OverlayKind::ConfirmQuit) => render_confirm_quit_modal(frame, area, state),
        Some(OverlayKind::ConfirmCloseSession) => {
            render_confirm_close_session_modal(frame, area, state, registry)
        }
        Some(OverlayKind::AttentionList) => {
            render_attention_list_modal(frame, area, state, registry)
        }
        Some(OverlayKind::Help) => render_help_modal(frame, area, state),
        Some(OverlayKind::NewSession) => render_new_session_modal(frame, area, state),
        Some(OverlayKind::OpenSession) => render_open_session_modal(frame, area, state),
        Some(OverlayKind::RenameSession) => {
            render_rename_session_modal(frame, area, state, registry)
        }
        Some(OverlayKind::ProviderPicker) => {
            render_provider_picker_modal(frame, area, state, registry)
        }
        Some(OverlayKind::AutonomyManager) => {
            render_autonomy_manager_modal(frame, area, state, registry)
        }
        None => match state.base_mode() {
            BaseMode::Normal => {
                render_attention_banner(frame, geom.panes_rect, state, registry);
                if state.which_key.is_popup_visible() {
                    render_which_key_popup(frame, area, geom.status_rect, state);
                }
            }
            BaseMode::Insert => {
                if state.completion.is_open() {
                    let anchor_bottom_y = geom
                        .attach_rect
                        .map(|r| r.y)
                        .unwrap_or(geom.composer_rect.y);
                    render_completion_popup(
                        frame,
                        geom.stage_rect,
                        anchor_bottom_y,
                        trigger_anchor_x,
                        state,
                    );
                }
            }
        },
    }
}

fn render_tree_rail(frame: &mut Frame, area: Rect, state: &AppState, registry: &SessionRegistry) {
    frame.render_widget(Block::default().style(theme::rail_bg()), area);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(area);

    // Header
    let header_left = Span::styled(
        " Workspace",
        Style::default()
            .fg(if state.focus == FocusArea::Tree {
                theme::BRAND
            } else {
                theme::TEXT_BRIGHT
            })
            .add_modifier(Modifier::BOLD),
    );
    let header_right = Span::styled("n new · v/s split ", Style::default().fg(theme::TEXT_DIM));
    let pad = (rows[0].width as usize)
        .saturating_sub(header_left.content.width() + header_right.content.width());
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            header_left,
            Span::raw(" ".repeat(pad)),
            header_right,
        ]))
        .style(theme::rail_bg()),
        rows[0],
    );

    render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_RAIL);

    // Scrollable tree content (records exact visual-row -> TreeEntry mapping for mouse hit-testing)
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut row_map: Vec<Option<usize>> = Vec::new();
    let w = rows[2].width as usize;

    lines.push(Line::from(vec![Span::styled(
        format!(" SESSIONS ({})", registry.sessions.len()),
        Style::default()
            .fg(theme::TEXT_DIM)
            .add_modifier(Modifier::BOLD),
    )]));
    row_map.push(None);

    let mut rendered_views_header = false;
    let mut rendered_ipc_header = false;
    let mut selected_line_idx: Option<usize> = None;

    for (idx, entry) in state.tree_entries.iter().enumerate() {
        let is_selected = idx == state.tree_selected;
        if matches!(entry, TreeEntry::Tasks | TreeEntry::Inbox) && !rendered_views_header {
            rendered_views_header = true;
            lines.push(Line::from(""));
            row_map.push(None);
            lines.push(Line::from(vec![Span::styled(
                " WORKSPACE VIEWS",
                Style::default()
                    .fg(theme::TEXT_DIM)
                    .add_modifier(Modifier::BOLD),
            )]));
            row_map.push(None);
        }
        if matches!(entry, TreeEntry::ExternalPeer { .. }) && !rendered_ipc_header {
            rendered_ipc_header = true;
            lines.push(Line::from(""));
            row_map.push(None);
            lines.push(Line::from(vec![Span::styled(
                format!(" EXTERNAL PEERS ({})", registry.external_peers.len()),
                Style::default()
                    .fg(theme::TEXT_DIM)
                    .add_modifier(Modifier::BOLD),
            )]));
            row_map.push(None);
        }

        if is_selected {
            selected_line_idx = Some(lines.len());
        }

        let row_bg = if is_selected {
            theme::BG_ACTIVE_ROW
        } else {
            theme::BG_RAIL
        };
        let accent = if is_selected {
            Span::styled("▎", Style::default().fg(theme::BRAND).bg(row_bg))
        } else {
            Span::styled(" ", Style::default().bg(row_bg))
        };

        let line = match entry {
            TreeEntry::SessionHeader { session_idx } => {
                let Some(sess) = registry.sessions.get(*session_idx) else {
                    continue;
                };
                let is_active_sess = *session_idx == state.active_session_idx;
                let has_children = !sess.subagent_order.is_empty();
                let caret = if has_children {
                    if sess.expanded { "▾" } else { "▸" }
                } else {
                    " "
                };
                let busy = sess.lead_transcript.busy
                    || sess
                        .subagents
                        .values()
                        .any(|s| s.snapshot.state == AgentState::Running);
                let has_attention = sess.attention.current().is_some();
                let icon_color = if busy {
                    theme::BRAND
                } else if is_active_sess {
                    theme::BLUE
                } else {
                    theme::TEXT_DIM
                };
                let mut row_spans: Vec<Span<'static>> = if has_attention {
                    vec![
                        accent,
                        Span::styled(
                            format!("{caret} "),
                            Style::default().fg(theme::TEXT_DIM).bg(row_bg),
                        ),
                        Span::styled(
                            "❕",
                            Style::default()
                                .fg(theme::AMBER)
                                .bg(row_bg)
                                .add_modifier(Modifier::BOLD),
                        ),
                    ]
                } else {
                    vec![
                        accent,
                        Span::styled(
                            format!("{caret} "),
                            Style::default().fg(theme::TEXT_DIM).bg(row_bg),
                        ),
                        Span::styled(
                            format!("{NF_LEAD} "),
                            Style::default().fg(icon_color).bg(row_bg),
                        ),
                    ]
                };
                let prefix_w: usize = row_spans.iter().map(|s| s.content.width()).sum();
                let meta = if busy {
                    format!("{} run", spinner_glyph(state))
                } else if has_attention {
                    "done".to_string()
                } else {
                    format!("t{}", sess.lead_transcript.active_turn)
                };
                let meta_fg = if busy {
                    theme::BRAND
                } else if has_attention {
                    theme::AMBER
                } else {
                    theme::TEXT_DIM
                };
                let label_budget = w.saturating_sub(prefix_w + meta.width() + 2);
                let name = truncate_display_width(&sess.display_name, label_budget);
                let filler = w.saturating_sub(prefix_w + name.width() + meta.width() + 1);
                row_spans.push(Span::styled(
                    name,
                    Style::default()
                        .fg(if has_attention {
                            theme::AMBER
                        } else if is_selected || is_active_sess {
                            theme::TEXT_BRIGHT
                        } else {
                            theme::TEXT_PRIMARY
                        })
                        .bg(row_bg)
                        .add_modifier(Modifier::BOLD),
                ));
                row_spans.push(Span::styled(" ".repeat(filler), Style::default().bg(row_bg)));
                row_spans.push(Span::styled(
                    format!("{meta} "),
                    Style::default().fg(meta_fg).bg(row_bg),
                ));
                Line::from(row_spans)
            }
            TreeEntry::Subagent {
                session_idx,
                agent_id,
            } => {
                let Some(sess) = registry.sessions.get(*session_idx) else {
                    continue;
                };
                let is_last_sub = sess
                    .subagent_order
                    .last()
                    .is_some_and(|last| last == agent_id);
                let branch = if is_last_sub { "└─" } else { "├─" };
                let sub = sess.subagents.get(agent_id);
                let (icon_fg, badge, badge_fg) = if let Some(s) = sub {
                    let fg = match s.snapshot.state {
                        AgentState::Running => theme::BRAND,
                        AgentState::Idle => theme::AMBER,
                        AgentState::Finished => theme::GREEN,
                        AgentState::Stopped => theme::TEXT_DIM,
                        AgentState::Failed => theme::RED,
                    };
                    let (b, bfg) = if s.snapshot.worktree_path.is_some() {
                        ("wt", theme::ORANGE)
                    } else {
                        match s.snapshot.mode {
                            better_team::AgentMode::Sync => ("sync", theme::TEXT_DIM),
                            better_team::AgentMode::Background => ("bg", theme::CYAN),
                            better_team::AgentMode::Persistent => ("mate", theme::PURPLE),
                        }
                    };
                    (fg, b, bfg)
                } else {
                    (theme::TEXT_DIM, "", theme::TEXT_DIM)
                };
                let name_budget = w.saturating_sub(9 + badge.width());
                let name = truncate_display_width(agent_id, name_budget);
                let filler = w.saturating_sub(8 + name.width() + badge.width());
                let sub_icon = if sub.is_some_and(|s| s.snapshot.state == AgentState::Running) {
                    spinner_glyph(state)
                } else {
                    NF_SUBAGENT
                };
                Line::from(vec![
                    accent,
                    Span::styled(
                        format!("  {branch}"),
                        Style::default().fg(theme::BORDER_HAIR).bg(row_bg),
                    ),
                    Span::styled(
                        format!(" {sub_icon} "),
                        Style::default().fg(icon_fg).bg(row_bg),
                    ),
                    Span::styled(
                        name,
                        Style::default()
                            .fg(if is_selected {
                                theme::TEXT_BRIGHT
                            } else {
                                theme::TEXT_PRIMARY
                            })
                            .bg(row_bg),
                    ),
                    Span::styled(" ".repeat(filler), Style::default().bg(row_bg)),
                    Span::styled(format!("{badge} "), Style::default().fg(badge_fg).bg(row_bg)),
                ])
            }
            TreeEntry::Tasks => {
                let (done, total) = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.task_counts())
                    .unwrap_or((0, 0));
                let active_view = state.tab == ActiveTab::BoardInbox;
                let meta = format!("{done}/{total}");
                let filler = w.saturating_sub(11 + meta.width());
                let mut text_style = Style::default()
                    .fg(if is_selected || active_view {
                        theme::PURPLE
                    } else {
                        theme::TEXT_PRIMARY
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::ITALIC);
                if is_selected || active_view {
                    text_style = text_style.add_modifier(Modifier::BOLD);
                }
                Line::from(vec![
                    accent,
                    Span::styled(
                        format!(" {NF_TASKS}  "),
                        Style::default().fg(theme::PURPLE).bg(row_bg),
                    ),
                    Span::styled("Tasks", text_style),
                    Span::styled(" ".repeat(filler), Style::default().bg(row_bg)),
                    Span::styled(
                        format!("{meta} "),
                        Style::default()
                            .fg(if total > 0 {
                                theme::PURPLE
                            } else {
                                theme::TEXT_DIM
                            })
                            .bg(row_bg),
                    ),
                ])
            }
            TreeEntry::Inbox => {
                let count = registry
                    .sessions
                    .get(state.active_session_idx)
                    .map(|s| s.inbox_messages.len() + s.ipc_messages.len())
                    .unwrap_or(0);
                let active_view =
                    state.tab == ActiveTab::BoardInbox && state.focus == FocusArea::RightPane;
                let meta = count.to_string();
                let meta_fg = if count > 0 {
                    theme::CYAN
                } else {
                    theme::TEXT_DIM
                };
                let filler = w.saturating_sub(11 + meta.width());
                let mut text_style = Style::default()
                    .fg(if is_selected || active_view {
                        theme::CYAN
                    } else {
                        theme::TEXT_PRIMARY
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::ITALIC);
                if is_selected || active_view {
                    text_style = text_style.add_modifier(Modifier::BOLD);
                }
                Line::from(vec![
                    accent,
                    Span::styled(
                        format!(" {NF_INBOX}  "),
                        Style::default().fg(theme::CYAN).bg(row_bg),
                    ),
                    Span::styled("Inbox", text_style),
                    Span::styled(" ".repeat(filler), Style::default().bg(row_bg)),
                    Span::styled(format!("{meta} "), Style::default().fg(meta_fg).bg(row_bg)),
                ])
            }
            TreeEntry::ExternalPeer { session_id } => {
                let peer = registry
                    .external_peers
                    .iter()
                    .find(|p| p.session_id == *session_id);
                let pid_str = peer.map(|p| format!("p{}", p.pid)).unwrap_or_default();
                let label = peer.map(|p| p.label()).unwrap_or(session_id.as_str());
                let name_budget = w.saturating_sub(6 + pid_str.width());
                let name = truncate_display_width(label, name_budget);
                let filler = w.saturating_sub(5 + name.width() + pid_str.width());
                Line::from(vec![
                    accent,
                    Span::styled(
                        format!(" {NF_PEER} "),
                        Style::default().fg(theme::BLUE).bg(row_bg),
                    ),
                    Span::styled(
                        name,
                        Style::default()
                            .fg(if is_selected {
                                theme::TEXT_BRIGHT
                            } else {
                                theme::TEXT_MUTED
                            })
                            .bg(row_bg),
                    ),
                    Span::styled(" ".repeat(filler), Style::default().bg(row_bg)),
                    Span::styled(
                        format!("{pid_str} "),
                        Style::default().fg(theme::TEXT_DIM).bg(row_bg),
                    ),
                ])
            }
        };
        lines.push(line);
        row_map.push(Some(idx));
    }

    if registry.external_peers.is_empty() {
        lines.push(Line::from(""));
        row_map.push(None);
        lines.push(Line::from(vec![Span::styled(
            " EXTERNAL PEERS (0)",
            Style::default()
                .fg(theme::TEXT_DIM)
                .add_modifier(Modifier::BOLD),
        )]));
        row_map.push(None);
        lines.push(Line::from(vec![Span::styled(
            "   (no active external peers)",
            Style::default().fg(theme::TEXT_DIM),
        )]));
        row_map.push(None);
    }

    let visible_h = rows[2].height as usize;
    let scroll_y = selected_line_idx
        .map(|sel| sel.saturating_sub(visible_h.saturating_sub(3)))
        .unwrap_or(0);
    state.frame_cache.borrow_mut().tree_row_map =
        row_map.into_iter().skip(scroll_y).take(visible_h).collect();
    let visible: Vec<Line<'static>> = lines.into_iter().skip(scroll_y).take(visible_h).collect();
    frame.render_widget(Paragraph::new(visible).style(theme::rail_bg()), rows[2]);

    render_h_hairline(frame.buffer_mut(), rows[3], theme::BG_RAIL);

    let foot = Line::from(vec![
        Span::styled(" Ctrl+\\ Shell", Style::default().fg(theme::TEXT_DIM)),
        Span::raw("  "),
        Span::styled("Ctrl+B Hide", Style::default().fg(theme::TEXT_DIM)),
    ]);
    frame.render_widget(Paragraph::new(foot).style(theme::rail_bg()), rows[4]);
}

fn short_pane_label(target: &PaneTarget, registry: &SessionRegistry) -> String {
    match target {
        PaneTarget::Lead { session_idx } => registry
            .sessions
            .get(*session_idx)
            .map(|s| format!("{} · lead", sanitize_single_line(&s.display_name)))
            .unwrap_or_else(|| "lead".to_string()),
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => {
            let sess = registry
                .sessions
                .get(*session_idx)
                .map(|s| sanitize_single_line(&s.display_name))
                .unwrap_or_else(|| "sess".to_string());
            format!("{sess} · {}", sanitize_single_line(agent_id))
        }
        PaneTarget::ExternalPeer { session_id } => {
            format!(
                "ipc:{}",
                sanitize_single_line(registry.external_peer_label(session_id))
            )
        }
    }
}

fn render_bufferline(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
    pty: &FloatingPtyManager,
) {
    frame.render_widget(Block::default().style(theme::rail_bg()), area);
    let left_lbl = short_pane_label(&state.left_pane, registry);
    let ws_raw = match &state.right_pane {
        Some(right) => format!("{left_lbl} + {}", short_pane_label(right, registry)),
        None => left_lbl,
    };
    let ws_label = truncate_display_width(&ws_raw, (area.width as usize / 2).max(12));

    let sess = registry.sessions.get(state.active_session_idx);
    let (done, total) = sess.map(|s| s.task_counts()).unwrap_or((0, 0));
    let inbox_cnt = sess
        .map(|s| s.inbox_messages.len() + s.ipc_messages.len())
        .unwrap_or(0);
    let board_label = format!("Tasks ({done}/{total}) & {NF_INBOX} Inbox ({inbox_cnt})");

    let mut spans = Vec::new();
    if state.tab == ActiveTab::Workspace {
        spans.push(Span::styled(
            "▎",
            Style::default().fg(theme::BRAND).bg(theme::BG_MAIN),
        ));
        spans.push(Span::styled(
            format!(" {NF_LEAD} "),
            Style::default().fg(theme::BRAND).bg(theme::BG_MAIN),
        ));
        spans.push(Span::styled(
            format!("{ws_label}  "),
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::BG_MAIN)
                .add_modifier(Modifier::BOLD),
        ));
    } else {
        spans.push(Span::styled(
            format!("  {NF_LEAD} {ws_label}  "),
            Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_RAIL),
        ));
    }

    let ws_tab_w: usize = spans.iter().map(|s| s.content.width()).sum();
    let ws_tab_start = area.x;
    let ws_tab_end = area.x.saturating_add(ws_tab_w as u16).min(area.right());

    spans.push(Span::styled(
        "│",
        Style::default().fg(theme::BORDER_HAIR).bg(theme::BG_RAIL),
    ));
    let board_tab_start = ws_tab_end.saturating_add(1).min(area.right());

    if state.tab == ActiveTab::BoardInbox {
        spans.push(Span::styled(
            "▎",
            Style::default().fg(theme::PURPLE).bg(theme::BG_MAIN),
        ));
        spans.push(Span::styled(
            format!(" {NF_TASKS} {board_label}  "),
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::BG_MAIN)
                .add_modifier(Modifier::BOLD | Modifier::ITALIC),
        ));
    } else {
        spans.push(Span::styled(
            format!("  {NF_TASKS} {board_label}  "),
            Style::default()
                .fg(theme::TEXT_MUTED)
                .bg(theme::BG_RAIL)
                .add_modifier(Modifier::ITALIC),
        ));
    }
    let board_tab_end = area
        .x
        .saturating_add(spans.iter().map(|s| s.content.width()).sum::<usize>() as u16)
        .min(area.right());
    state.frame_cache.borrow_mut().tab_x_ranges = [
        (ws_tab_start, ws_tab_end),
        (board_tab_start, board_tab_end),
    ];

    let right_hint = if pty.has_live_tab() {
        format!("Ctrl+\\ Shell ({} live) ", pty.tabs.len())
    } else {
        "Ctrl+\\ Shell ".to_string()
    };
    let left_w: usize = spans.iter().map(|s| s.content.width()).sum();
    if left_w + right_hint.width() <= area.width as usize {
        let pad = (area.width as usize).saturating_sub(left_w + right_hint.width());
        if pad > 0 {
            spans.push(Span::styled(" ".repeat(pad), theme::rail_bg()));
        }
        spans.push(Span::styled(
            right_hint,
            Style::default()
                .fg(if pty.has_live_tab() {
                    theme::CYAN
                } else {
                    theme::TEXT_DIM
                })
                .bg(theme::BG_RAIL),
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)).style(theme::rail_bg()), area);
}

fn render_workspace_panes(
    frame: &mut Frame,
    geom: &LayoutGeometry,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let spin = spinner_glyph(state);
    if let (Some(right_rect), Some(right_target)) = (geom.right_pane_rect, state.right_pane.as_ref()) {
        render_single_pane(
            frame,
            geom.left_pane_rect,
            &state.left_pane,
            &state.left_scroll,
            state.focus == FocusArea::LeftPane,
            state.expand_details,
            spin,
            registry,
        );
        if let Some(div_x) = geom.split_divider_x {
            let gutter = Rect::new(
                geom.left_pane_rect.right(),
                geom.panes_rect.y,
                right_rect.x.saturating_sub(geom.left_pane_rect.right()),
                geom.panes_rect.height,
            );
            render_v_gutter(
                frame.buffer_mut(),
                gutter,
                div_x,
                theme::BG_MAIN,
                theme::BG_MAIN,
                state.drag_target == Some(DragTarget::SplitDivider),
                matches!(state.focus, FocusArea::LeftPane | FocusArea::RightPane),
            );
        } else if let Some(div_y) = geom.split_divider_y {
            let divider_rect = Rect::new(geom.panes_rect.x, div_y, geom.panes_rect.width, 1);
            render_h_split_divider(
                frame.buffer_mut(),
                divider_rect,
                state.drag_target == Some(DragTarget::SplitDivider),
                matches!(state.focus, FocusArea::LeftPane | FocusArea::RightPane),
            );
        }
        render_single_pane(
            frame,
            right_rect,
            right_target,
            &state.right_scroll,
            state.focus == FocusArea::RightPane,
            state.expand_details,
            spin,
            registry,
        );
    } else {
        render_single_pane(
            frame,
            geom.left_pane_rect,
            &state.left_pane,
            &state.left_scroll,
            state.focus == FocusArea::LeftPane,
            state.expand_details,
            spin,
            registry,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_pane(
    frame: &mut Frame,
    area: Rect,
    target: &PaneTarget,
    scroll: &PaneScroll,
    focused: bool,
    expand_details: bool,
    spin: &str,
    registry: &SessionRegistry,
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);

    match target {
        PaneTarget::Lead { session_idx } => {
            if let Some(sess) = registry.sessions.get(*session_idx) {
                render_lead_winbar(frame, rows[0], sess, focused, spin);
                render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);
                render_transcript_stream(
                    frame,
                    rows[2],
                    &sess.lead_transcript,
                    scroll,
                    expand_details,
                    spin,
                );
            } else {
                scroll.record_max_scroll(0);
            }
        }
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => {
            if let Some(sess) = registry.sessions.get(*session_idx)
                && let Some(sub) = sess.subagents.get(agent_id)
            {
                render_subagent_winbar(
                    frame,
                    rows[0],
                    sess,
                    &sub.snapshot,
                    &sub.transcript,
                    focused,
                    spin,
                );
                render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);
                render_transcript_stream(
                    frame,
                    rows[2],
                    &sub.transcript,
                    scroll,
                    expand_details,
                    spin,
                );
            } else {
                scroll.record_max_scroll(0);
                render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);
                frame.render_widget(
                    Paragraph::new(" (subagent unavailable)")
                        .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_MAIN)),
                    rows[2],
                );
            }
        }
        PaneTarget::ExternalPeer { session_id } => {
            render_external_peer_pane(frame, area, session_id, scroll, focused, registry);
        }
    }
}

fn render_lead_winbar(
    frame: &mut Frame,
    area: Rect,
    sess: &LiveSession,
    focused: bool,
    spin: &str,
) {
    let wb_bg = if focused {
        theme::BG_WINBAR_ACTIVE
    } else {
        theme::BG_WINBAR_INACTIVE
    };
    let focus_bar = if focused { "▎ " } else { "  " };
    let left_spans = vec![
        Span::styled(focus_bar, Style::default().fg(theme::BRAND).bg(wb_bg)),
        Span::styled(
            format!("{NF_LEAD} "),
            Style::default().fg(theme::BRAND).bg(wb_bg),
        ),
        Span::styled(
            format!("{} ", truncate_display_width(&sess.display_name, 20)),
            Style::default().fg(theme::TEXT_MUTED).bg(wb_bg),
        ),
        Span::styled("> ", Style::default().fg(theme::TEXT_DIM).bg(wb_bg)),
        Span::styled(
            "Lead",
            Style::default()
                .fg(if focused {
                    theme::BRAND
                } else {
                    theme::TEXT_MUTED
                })
                .bg(wb_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                " | {}",
                truncate_display_width(&sess.workdir.display().to_string(), 28)
            ),
            Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
        ),
    ];
    let status_dot = if sess.lead_transcript.busy {
        Span::styled(
            format!("{spin} running  "),
            Style::default().fg(theme::BRAND).bg(wb_bg),
        )
    } else {
        Span::styled("", Style::default().bg(wb_bg))
    };
    let right_meta = Span::styled(
        format!(
            "{} ${:.4} ",
            truncate_display_width(&sess.model, 16),
            sess.lead_transcript.total_cost_usd
        ),
        Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
    );
    let left_w: usize = left_spans.iter().map(|s| s.content.width()).sum();
    let right_w = status_dot.content.width() + right_meta.content.width();
    let pad = (area.width as usize).saturating_sub(left_w + right_w);
    let mut all = left_spans;
    all.push(Span::styled(" ".repeat(pad), Style::default().bg(wb_bg)));
    all.push(status_dot);
    all.push(right_meta);
    frame.render_widget(
        Paragraph::new(Line::from(all)).style(Style::default().bg(wb_bg)),
        area,
    );
}

fn render_subagent_winbar(
    frame: &mut Frame,
    area: Rect,
    sess: &LiveSession,
    snap: &better_team::AgentSnapshot,
    transcript: &TranscriptBuffer,
    focused: bool,
    spin: &str,
) {
    let wb_bg = if focused {
        theme::BG_WINBAR_ACTIVE
    } else {
        theme::BG_WINBAR_INACTIVE
    };
    let live_cost = if snap.cost_usd.is_finite() && snap.cost_usd >= 0.0 {
        snap.cost_usd
    } else {
        0.0
    };
    let ctx_part = transcript
        .meter
        .as_ref()
        .map(|m| format!("ctx {} | ", format_k(m.last_context_tokens)))
        .unwrap_or_default();
    let (st_label, st_color) = match snap.state {
        AgentState::Running => (format!("{spin} running"), theme::BRAND),
        AgentState::Idle => ("o idle".to_string(), theme::AMBER),
        AgentState::Finished => ("ok done".to_string(), theme::GREEN),
        AgentState::Stopped => ("- stopped".to_string(), theme::TEXT_DIM),
        AgentState::Failed => ("x failed".to_string(), theme::RED),
    };
    let total_w = area.width as usize;
    let full_right = format!("{st_label} | {ctx_part}${live_cost:.4}  x stop ");
    let compact_right = format!("{st_label} | ${live_cost:.4} ");
    let right_text = if total_w >= full_right.width() + 14 {
        full_right
    } else if total_w >= compact_right.width() + 10 {
        compact_right
    } else {
        truncate_display_width(&compact_right, total_w / 2)
    };
    let right_span = Span::styled(right_text, Style::default().fg(st_color).bg(wb_bg));
    let right_w = right_span.content.width();
    let left_budget = total_w.saturating_sub(right_w + 1);

    let focus_bar = if focused { "▎ " } else { "  " };
    let mut left_spans = vec![
        Span::styled(focus_bar, Style::default().fg(theme::BRAND).bg(wb_bg)),
        Span::styled(
            format!("{NF_SUBAGENT} "),
            Style::default().fg(theme::CYAN).bg(wb_bg),
        ),
    ];
    let mut left_used: usize = left_spans.iter().map(|s| s.content.width()).sum();

    let sess_prefix = format!("{} > ", truncate_display_width(&sess.display_name, 14));
    let agent_min_w = snap.agent_id.width().min(10);
    if left_used + sess_prefix.width() + agent_min_w <= left_budget {
        left_spans.push(Span::styled(
            format!("{} ", truncate_display_width(&sess.display_name, 14)),
            Style::default().fg(theme::TEXT_MUTED).bg(wb_bg),
        ));
        left_spans.push(Span::styled(
            "> ",
            Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
        ));
        left_used += sess_prefix.width();
    }

    let agent_budget = left_budget.saturating_sub(left_used).min(20);
    if agent_budget > 0 {
        let agent_lbl = truncate_display_width(&snap.agent_id, agent_budget);
        left_used += agent_lbl.width();
        left_spans.push(Span::styled(
            agent_lbl,
            Style::default()
                .fg(if focused {
                    theme::TEXT_BRIGHT
                } else {
                    theme::TEXT_MUTED
                })
                .bg(wb_bg)
                .add_modifier(Modifier::BOLD),
        ));
    }

    if !snap.model.is_empty() && snap.model != sess.model {
        let rem = left_budget.saturating_sub(left_used);
        if rem >= 7 {
            let m_txt = format!(" | {}", truncate_display_width(&snap.model, (rem - 3).min(18)));
            left_used += m_txt.width();
            left_spans.push(Span::styled(m_txt, Style::default().fg(theme::CYAN).bg(wb_bg)));
        }
    }
    if let Some(ref br) = snap.worktree_branch {
        let rem = left_budget.saturating_sub(left_used);
        if rem >= 10 {
            let wt_txt = format!(" [wt: {}]", truncate_display_width(br, (rem - 7).min(18)));
            left_used += wt_txt.width();
            left_spans.push(Span::styled(wt_txt, Style::default().fg(theme::ORANGE).bg(wb_bg)));
        }
    }

    let pad = total_w.saturating_sub(left_used + right_w);
    left_spans.push(Span::styled(" ".repeat(pad), Style::default().bg(wb_bg)));
    left_spans.push(right_span);
    frame.render_widget(
        Paragraph::new(Line::from(left_spans)).style(Style::default().bg(wb_bg)),
        area,
    );
}

fn render_external_peer_pane(
    frame: &mut Frame,
    area: Rect,
    peer_id: &str,
    scroll: &PaneScroll,
    focused: bool,
    registry: &SessionRegistry,
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);
    let wb_bg = if focused {
        theme::BG_WINBAR_ACTIVE
    } else {
        theme::BG_WINBAR_INACTIVE
    };
    let focus_bar = if focused { "▎ " } else { "  " };
    let peer = registry
        .external_peers
        .iter()
        .find(|p| p.session_id == peer_id);
    let display_label = peer.map(|p| p.label()).unwrap_or(peer_id);
    let mut header_spans = vec![
        Span::styled(focus_bar, Style::default().fg(theme::BLUE).bg(wb_bg)),
        Span::styled(format!("{NF_PEER} IPC > "), Style::default().fg(theme::TEXT_MUTED).bg(wb_bg)),
        Span::styled(
            sanitize_single_line(display_label),
            theme::bold_fg(theme::CYAN).bg(wb_bg),
        ),
    ];
    if display_label != peer_id {
        header_spans.push(Span::styled(
            format!(" ({})", sanitize_single_line(peer_id)),
            Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
        ));
    }
    if peer.is_none() {
        header_spans.push(Span::styled(
            " [offline]",
            Style::default()
                .fg(theme::RED)
                .bg(wb_bg)
                .add_modifier(Modifier::BOLD),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(header_spans)).style(Style::default().bg(wb_bg)),
        rows[0],
    );
    render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);

    let view_h = rows[2].height as usize;
    if view_h == 0 {
        scroll.record_max_scroll(0);
        return;
    }
    let content_w = rows[2].width.saturating_sub(4).max(12) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    // Compact metadata summary at the top of the conversation stream.
    if let Some(p) = peer {
        let team_part = p
            .team
            .as_deref()
            .map(|t| format!(" · team {}", sanitize_single_line(t)))
            .unwrap_or_default();
        lines.push(Line::from(vec![
            Span::styled("  ", Style::default()),
            Span::styled(
                truncate_display_width(
                    &format!(
                        "pid {} · {}{team_part} · {}",
                        p.pid,
                        sanitize_single_line(&p.model),
                        sanitize_single_line(&p.workdir)
                    ),
                    content_w,
                ),
                Style::default().fg(theme::TEXT_DIM),
            ),
        ]));
    } else {
        lines.push(Line::from(vec![Span::styled(
            "  External session is offline — sending is disabled (press r to refresh).",
            Style::default().fg(theme::AMBER).add_modifier(Modifier::BOLD),
        )]));
    }
    lines.push(Line::from(""));

    let conversation = registry.peer_conversation(peer_id);
    if conversation.is_empty() {
        let hint = if peer.is_some() {
            "  No IPC messages yet. Press i in the composer to message this external session."
        } else {
            "  No recorded IPC messages with this offline session."
        };
        lines.push(Line::from(Span::styled(
            hint,
            Style::default().fg(theme::TEXT_DIM),
        )));
    } else {
        for entry in conversation {
            let (bar_fg, role_tag, role_fg, body_bg) = if entry.outbound {
                (
                    theme::BLUE,
                    format!("{} -> {}", sanitize_single_line(&entry.sender_label), sanitize_single_line(display_label)),
                    theme::BLUE,
                    theme::PROMPT_BG,
                )
            } else {
                (
                    theme::AMBER,
                    format!("{} -> You", sanitize_single_line(&entry.sender_label)),
                    theme::AMBER,
                    theme::BG_MAIN,
                )
            };
            lines.push(Line::from(vec![
                Span::styled("  ▎ ", Style::default().fg(bar_fg)),
                Span::styled(
                    format!("[{}] ", entry.time_label),
                    Style::default().fg(theme::TEXT_DIM),
                ),
                Span::styled(
                    truncate_display_width(&role_tag, content_w.saturating_sub(14)),
                    theme::bold_fg(role_fg),
                ),
            ]));
            for body_line in entry.body.lines() {
                for wrapped in wrap_text(&sanitize_single_line(body_line), content_w.saturating_sub(2)) {
                    lines.push(Line::from(vec![
                        Span::styled("  ▎ ", Style::default().fg(bar_fg).bg(body_bg)),
                        Span::styled(
                            wrapped,
                            Style::default().fg(theme::TEXT_PRIMARY).bg(body_bg),
                        ),
                    ]));
                }
            }
            lines.push(Line::from(""));
        }
    }

    let max_scroll = lines.len().saturating_sub(view_h);
    let top_row = scroll.clamped_top_row(max_scroll);
    let visible: Vec<Line<'static>> = lines.into_iter().skip(top_row).take(view_h).collect();
    frame.render_widget(Paragraph::new(visible).style(theme::main_bg()), rows[2]);
}

/// Maximum output lines shown per tool call when `expand_details == false`.
const FOLDED_TOOL_OUTPUT_LINES: usize = 4;

/// Render a `TranscriptBuffer` with LunarVim-style right-aligned gutter numbers and diff colors.
/// Uses a two-pass layout so off-screen blocks are never cloned into `Line`/`Span` vectors.
fn render_transcript_stream(
    frame: &mut Frame,
    area: Rect,
    buf: &TranscriptBuffer,
    scroll: &PaneScroll,
    expand_details: bool,
    spin: &str,
) {
    let view_h = area.height as usize;
    if view_h == 0 {
        return;
    }
    let content_w = area.width.saturating_sub(6).max(12) as usize;
    let blank_gutter = "    ";

    enum BlockMeasure {
        User {
            wrapped: Vec<String>,
        },
        Reasoning {
            wrapped: Vec<String>,
        },
        ToolCall {
            shown_lines: usize,
            hidden_lines: usize,
        },
        Assistant(std::sync::Arc<Vec<Line<'static>>>),
        Notice {
            wrapped: Vec<String>,
        },
    }

    struct BlockSlot {
        block_idx: usize,
        start_row: usize,
        row_count: usize,
        measure: BlockMeasure,
    }

    let mut slots: Vec<BlockSlot> = Vec::with_capacity(buf.blocks.len());
    let mut total_lines = 0usize;

    // Pass 1: measure total line height without materializing or cloning spans for off-screen blocks.
    for (block_idx, block) in buf.blocks.iter().enumerate() {
        let start_row = total_lines;
        let (row_count, measure) = match block {
            TranscriptBlock::UserPrompt { text, images } => {
                let wrapped = wrap_text(text, content_w.saturating_sub(2));
                let thumb_rows: usize = images
                    .iter()
                    .map(|img| {
                        if img.inline_thumb.is_empty() || content_w < 26 {
                            1
                        } else {
                            img.inline_thumb.len()
                        }
                    })
                    .sum();
                let count = wrapped.len() + thumb_rows + 1;
                (count, BlockMeasure::User { wrapped })
            }
            TranscriptBlock::Reasoning { text } => {
                if expand_details {
                    let wrapped = wrap_text(text, content_w.saturating_sub(3));
                    let count = wrapped.len().max(1);
                    (count, BlockMeasure::Reasoning { wrapped })
                } else {
                    (1, BlockMeasure::Reasoning { wrapped: Vec::new() })
                }
            }
            TranscriptBlock::ToolCall { output_lines, .. } => {
                if !expand_details && output_lines.len() > FOLDED_TOOL_OUTPUT_LINES {
                    let hidden = output_lines.len() - FOLDED_TOOL_OUTPUT_LINES;
                    (
                        1 + FOLDED_TOOL_OUTPUT_LINES + 1,
                        BlockMeasure::ToolCall {
                            shown_lines: FOLDED_TOOL_OUTPUT_LINES,
                            hidden_lines: hidden,
                        },
                    )
                } else {
                    (
                        1 + output_lines.len(),
                        BlockMeasure::ToolCall {
                            shown_lines: output_lines.len(),
                            hidden_lines: 0,
                        },
                    )
                }
            }
            TranscriptBlock::Assistant { text, .. } => {
                let (block_id, rev) = buf.block_id_rev(block_idx);
                let md_lines = render_markdown_for_block(block_id, rev, text, content_w);
                let count = md_lines.len() + 1;
                (count, BlockMeasure::Assistant(md_lines))
            }
            TranscriptBlock::Notice { badge, text, .. } => {
                let short_badge = truncate_display_width(badge, (content_w / 3).max(6));
                let full_notice = format!("[{short_badge}] {text}");
                let wrapped = wrap_text(&full_notice, content_w.saturating_sub(2));
                let count = wrapped.len();
                (count, BlockMeasure::Notice { wrapped })
            }
        };
        total_lines += row_count;
        slots.push(BlockSlot {
            block_idx,
            start_row,
            row_count,
            measure,
        });
    }

    let busy_row = if buf.busy {
        let r = total_lines;
        total_lines += 1;
        Some(r)
    } else {
        None
    };

    if total_lines == 0 {
        let _ = scroll.clamped_top_row(0);
        let hint = vec![Line::from(vec![Span::styled(
            "  Press i to type a message; Ctrl+\\ for floating interactive shell; ? for keybindings.",
            Style::default().fg(theme::TEXT_DIM),
        )])];
        frame.render_widget(Paragraph::new(hint).style(theme::main_bg()), area);
        return;
    }

    let max_scroll = total_lines.saturating_sub(view_h);
    let top_row = scroll.clamped_top_row(max_scroll);
    let end_row = top_row + view_h;

    // Pass 2: materialize ONLY lines intersecting `[top_row, end_row)`.
    let mut visible: Vec<Line<'static>> = Vec::with_capacity(view_h);
    let push_if_visible = |visible: &mut Vec<Line<'static>>, row: usize, line: Line<'static>| {
        if row >= top_row && row < end_row {
            visible.push(line);
        }
    };

    for slot in slots {
        let block_end = slot.start_row + slot.row_count;
        if block_end <= top_row {
            continue;
        }
        if slot.start_row >= end_row {
            break;
        }
        let block_num = slot.block_idx + 1;
        let num_str = format!("{block_num:>3} ");
        let mut cur_row = slot.start_row;

        match (&buf.blocks[slot.block_idx], slot.measure) {
            (
                TranscriptBlock::UserPrompt { images, .. },
                BlockMeasure::User { wrapped },
            ) => {
                for (i, raw_line) in wrapped.into_iter().enumerate() {
                    if cur_row >= top_row && cur_row < end_row {
                        let g = if i == 0 {
                            num_str.clone()
                        } else {
                            blank_gutter.to_string()
                        };
                        visible.push(Line::from(vec![
                            Span::styled(g, Style::default().fg(theme::TEXT_DIM).bg(theme::BG_MAIN)),
                            Span::styled("▎ ", Style::default().fg(theme::BLUE).bg(theme::PROMPT_BG)),
                            Span::styled(
                                raw_line,
                                Style::default().fg(theme::TEXT_BRIGHT).bg(theme::PROMPT_BG),
                            ),
                        ]));
                    }
                    cur_row += 1;
                }
                for (img_idx, img) in images.iter().enumerate() {
                    if img.inline_thumb.is_empty() || content_w < 26 {
                        if cur_row >= top_row && cur_row < end_row {
                            visible.push(Line::from(vec![
                                Span::styled(blank_gutter, Style::default().fg(theme::TEXT_DIM)),
                                Span::styled("▎ ", Style::default().fg(theme::CYAN)),
                                Span::styled(
                                    format!(
                                        "[IMG] #{} {} ({}×{}, {})",
                                        img_idx + 1,
                                        truncate_display_width(&img.label, 20),
                                        img.width,
                                        img.height,
                                        format_bytes_human(img.raw_bytes_len)
                                    ),
                                    Style::default().fg(theme::CYAN),
                                ),
                            ]));
                        }
                        cur_row += 1;
                    } else {
                        let meta_lines = [
                            format!(
                                "  [IMG] #{} {}",
                                img_idx + 1,
                                truncate_display_width(&img.label, content_w.saturating_sub(28).max(8))
                            ),
                            format!(
                                "     {}×{} · {} · {}",
                                img.width,
                                img.height,
                                format_bytes_human(img.raw_bytes_len),
                                img.media_type
                            ),
                            "     Press p for HD preview".to_string(),
                        ];
                        for (row_i, thumb_line) in img.inline_thumb.iter().enumerate() {
                            if cur_row >= top_row && cur_row < end_row {
                                let mut spans = vec![
                                    Span::styled(blank_gutter, Style::default().fg(theme::TEXT_DIM)),
                                    Span::styled("▎ ", Style::default().fg(theme::CYAN)),
                                ];
                                spans.extend(thumb_line.spans.iter().cloned());
                                if let Some(meta) = meta_lines.get(row_i) {
                                    let fg = if row_i == 0 {
                                        theme::CYAN
                                    } else {
                                        theme::TEXT_DIM
                                    };
                                    spans.push(Span::styled(meta.clone(), Style::default().fg(fg)));
                                }
                                visible.push(Line::from(spans));
                            }
                            cur_row += 1;
                        }
                    }
                }
                push_if_visible(&mut visible, cur_row, Line::from(""));
            }
            (TranscriptBlock::Reasoning { text }, BlockMeasure::Reasoning { wrapped }) => {
                if expand_details {
                    for (i, line_txt) in wrapped.into_iter().enumerate() {
                        let g = if i == 0 {
                            num_str.clone()
                        } else {
                            blank_gutter.to_string()
                        };
                        let prefix = if i == 0 { "◌ " } else { "│ " };
                        push_if_visible(
                            &mut visible,
                            cur_row,
                            Line::from(vec![
                                Span::styled(g, Style::default().fg(theme::TEXT_DIM)),
                                Span::styled(prefix, Style::default().fg(theme::PURPLE)),
                                Span::styled(line_txt, Style::default().fg(theme::PURPLE)),
                            ]),
                        );
                        cur_row += 1;
                    }
                } else {
                    let single = text.replace('\n', " ");
                    let hint = if text.contains('\n') || single.width() > content_w.saturating_sub(4)
                    {
                        " [Ctrl+O]"
                    } else {
                        ""
                    };
                    let preview_budget = content_w.saturating_sub(4 + hint.width());
                    let preview = truncate_display_width(&single, preview_budget);
                    push_if_visible(
                        &mut visible,
                        cur_row,
                        Line::from(vec![
                            Span::styled(num_str, Style::default().fg(theme::TEXT_DIM)),
                            Span::styled("◌ ", Style::default().fg(theme::PURPLE)),
                            Span::styled(preview, Style::default().fg(theme::PURPLE)),
                            Span::styled(hint, Style::default().fg(theme::TEXT_DIM)),
                        ]),
                    );
                }
            }
            (
                TranscriptBlock::ToolCall {
                    tool,
                    command,
                    state,
                    duration_s,
                    output_lines,
                    ..
                },
                BlockMeasure::ToolCall {
                    shown_lines,
                    hidden_lines,
                },
            ) => {
                if cur_row >= top_row && cur_row < end_row {
                    let (icon, icon_fg) = match state {
                        ToolRunState::Running => (spin, theme::BRAND),
                        ToolRunState::Succeeded => ("✓", theme::GREEN),
                        ToolRunState::Failed(_) => ("×", theme::RED),
                    };
                    let dur = duration_s
                        .map(|d| format!(" {d:.2}s"))
                        .unwrap_or_else(|| " running".to_string());
                    let cmd_budget = content_w.saturating_sub(tool.width() + dur.width() + 4);
                    visible.push(Line::from(vec![
                        Span::styled(num_str, Style::default().fg(theme::TEXT_DIM)),
                        Span::styled(format!("{icon} "), Style::default().fg(icon_fg)),
                        Span::styled(tool.clone(), theme::bold_fg(theme::BLUE)),
                        Span::raw(" "),
                        Span::styled(
                            truncate_display_width(command, cmd_budget),
                            Style::default().fg(theme::TEXT_PRIMARY),
                        ),
                        Span::styled(dur, Style::default().fg(theme::TEXT_DIM)),
                    ]));
                }
                cur_row += 1;
                if cur_row < end_row && cur_row + shown_lines > top_row {
                    let looks_like_diff = output_lines.iter().any(|l| {
                        l.starts_with("@@")
                            || l.starts_with("diff --git")
                            || l.starts_with("--- ")
                            || l.starts_with("+++ ")
                    });
                    let skip_out = top_row.saturating_sub(cur_row);
                    let take_out = shown_lines
                        .saturating_sub(skip_out)
                        .min(end_row.saturating_sub(cur_row + skip_out));
                    for out_line in output_lines.iter().skip(skip_out).take(take_out) {
                        let trimmed = truncate_display_width(out_line, content_w.saturating_sub(3));
                        let (fg, bg) = if looks_like_diff
                            && trimmed.starts_with('+')
                            && !trimmed.starts_with("+++")
                        {
                            (theme::GREEN, theme::DIFF_ADD_BG)
                        } else if looks_like_diff
                            && trimmed.starts_with('-')
                            && !trimmed.starts_with("---")
                        {
                            (theme::RED, theme::DIFF_DEL_BG)
                        } else if looks_like_diff && trimmed.starts_with("@@") {
                            (theme::CYAN, theme::BG_CODE)
                        } else {
                            (theme::TEXT_MUTED, theme::BG_CODE)
                        };
                        visible.push(Line::from(vec![
                            Span::styled(blank_gutter, Style::default().fg(theme::TEXT_DIM)),
                            Span::styled("│ ", Style::default().fg(theme::BORDER_HAIR).bg(bg)),
                            Span::styled(trimmed, Style::default().fg(fg).bg(bg)),
                        ]));
                    }
                }
                cur_row += shown_lines;
                if hidden_lines > 0 {
                    push_if_visible(
                        &mut visible,
                        cur_row,
                        Line::from(vec![
                            Span::styled(blank_gutter, Style::default().fg(theme::TEXT_DIM)),
                            Span::styled(
                                "│ ",
                                Style::default()
                                    .fg(theme::BORDER_HAIR)
                                    .bg(theme::BG_CODE),
                            ),
                            Span::styled(
                                format!("… +{hidden_lines} more line(s) (Ctrl+O expand)"),
                                Style::default()
                                    .fg(theme::CYAN)
                                    .bg(theme::BG_CODE)
                                    .add_modifier(Modifier::ITALIC),
                            ),
                        ]),
                    );
                }
            }
            (TranscriptBlock::Assistant { streaming, .. }, BlockMeasure::Assistant(md_lines)) => {
                let last_idx = md_lines.len().saturating_sub(1);
                let skip_md = top_row.saturating_sub(cur_row);
                let take_md = end_row.saturating_sub(cur_row + skip_md);
                for (i, md_line) in md_lines.iter().enumerate().skip(skip_md).take(take_md) {
                    let g = if i == 0 {
                        num_str.clone()
                    } else {
                        blank_gutter.to_string()
                    };
                    let mut spans = Vec::with_capacity(md_line.spans.len() + 2);
                    spans.push(Span::styled(g, Style::default().fg(theme::TEXT_DIM)));
                    spans.extend(md_line.spans.iter().cloned());
                    if *streaming && i == last_idx {
                        spans.push(Span::styled(" ▍", Style::default().fg(theme::BRAND)));
                    }
                    visible.push(Line::from(spans));
                }
                push_if_visible(&mut visible, cur_row + md_lines.len(), Line::from(""));
            }
            (TranscriptBlock::Notice { is_error, .. }, BlockMeasure::Notice { wrapped }) => {
                let bar_fg = if *is_error { theme::RED } else { theme::BRAND };
                let bg = if *is_error {
                    theme::DIFF_DEL_BG
                } else {
                    theme::NOTICE_BG
                };
                for (i, wrapped_line) in wrapped.into_iter().enumerate() {
                    if cur_row >= top_row && cur_row < end_row {
                        let g = if i == 0 {
                            num_str.clone()
                        } else {
                            blank_gutter.to_string()
                        };
                        visible.push(Line::from(vec![
                            Span::styled(g, Style::default().fg(theme::TEXT_DIM)),
                            Span::styled("▎ ", Style::default().fg(bar_fg).bg(bg)),
                            Span::styled(
                                wrapped_line,
                                Style::default().fg(theme::TEXT_PRIMARY).bg(bg),
                            ),
                        ]));
                    }
                    cur_row += 1;
                }
            }
            _ => {}
        }
    }

    if let Some(r) = busy_row
        && r >= top_row
        && r < end_row
    {
        let status_msg = match buf.blocks.back() {
            Some(TranscriptBlock::ToolCall {
                state: ToolRunState::Running,
                ..
            }) => "Running tool...",
            Some(TranscriptBlock::Reasoning { .. }) => "Thinking...",
            Some(TranscriptBlock::Assistant {
                streaming: true, ..
            }) => "Streaming response...",
            _ => "Waiting for response...",
        };
        visible.push(Line::from(vec![
            Span::styled("    ", Style::default().fg(theme::TEXT_DIM)),
            Span::styled(
                format!("{spin} "),
                Style::default()
                    .fg(theme::BRAND)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                status_msg,
                Style::default()
                    .fg(theme::CYAN)
                    .add_modifier(Modifier::ITALIC),
            ),
        ]));
    }

    frame.render_widget(Paragraph::new(visible).style(theme::main_bg()), area);
}

fn render_board_and_inbox(
    frame: &mut Frame,
    geom: &LayoutGeometry,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let Some(sess) = registry.sessions.get(state.active_session_idx) else {
        return;
    };

    if let Some(right_rect) = geom.right_pane_rect {
        render_task_board_column(
            frame,
            geom.left_pane_rect,
            sess,
            &state.board_scroll,
            state.board_selected,
            state.board_follow_selection.get(),
            state.focus == FocusArea::LeftPane,
            false,
        );
        if let Some(div_x) = geom.split_divider_x {
            let gutter = Rect::new(
                geom.left_pane_rect.right(),
                geom.panes_rect.y,
                right_rect.x.saturating_sub(geom.left_pane_rect.right()),
                geom.panes_rect.height,
            );
            render_v_gutter(
                frame.buffer_mut(),
                gutter,
                div_x,
                theme::BG_MAIN,
                theme::BG_MAIN,
                state.drag_target == Some(DragTarget::SplitDivider),
                matches!(state.focus, FocusArea::LeftPane | FocusArea::RightPane),
            );
        } else if let Some(div_y) = geom.split_divider_y {
            let divider_rect = Rect::new(geom.panes_rect.x, div_y, geom.panes_rect.width, 1);
            render_h_split_divider(
                frame.buffer_mut(),
                divider_rect,
                state.drag_target == Some(DragTarget::SplitDivider),
                matches!(state.focus, FocusArea::LeftPane | FocusArea::RightPane),
            );
        }
        render_mailbox_column(
            frame,
            right_rect,
            sess,
            &state.inbox_scroll,
            state.inbox_selected,
            state.inbox_expanded,
            state.inbox_follow_selection.get(),
            state.focus == FocusArea::RightPane,
        );
    } else {
        render_task_board_column(
            frame,
            geom.left_pane_rect,
            sess,
            &state.board_scroll,
            state.board_selected,
            state.board_follow_selection.get(),
            state.focus == FocusArea::LeftPane,
            geom.vis.tree,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_task_board_column(
    frame: &mut Frame,
    area: Rect,
    sess: &LiveSession,
    scroll: &PaneScroll,
    selected: usize,
    follow_selection: bool,
    focused: bool,
    hint_expand_inbox: bool,
) {
    let wb_bg = if focused {
        theme::BG_WINBAR_ACTIVE
    } else {
        theme::BG_WINBAR_INACTIVE
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);
    let bar = if focused { "▎ " } else { "  " };
    let name_cap = if rows[0].width < 48 { 10 } else { 16 };
    let title = if rows[0].width < 46 {
        "Task Board"
    } else {
        "Task Board (board.json)"
    };
    let mut wb_spans = vec![
        Span::styled(bar, Style::default().fg(theme::PURPLE).bg(wb_bg)),
        Span::styled(
            format!("{NF_TASKS} "),
            Style::default().fg(theme::PURPLE).bg(wb_bg),
        ),
        Span::styled(
            format!("{} > ", truncate_display_width(&sess.display_name, name_cap)),
            Style::default().fg(theme::TEXT_MUTED).bg(wb_bg),
        ),
        Span::styled(
            title,
            theme::bold_fg(theme::PURPLE)
                .bg(wb_bg)
                .add_modifier(Modifier::ITALIC),
        ),
        Span::styled(
            format!(" ({})", sess.tasks.len()),
            Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
        ),
    ];
    if hint_expand_inbox {
        wb_spans.push(Span::styled(
            " | Ctrl+B expand inbox",
            Style::default().fg(theme::CYAN).bg(wb_bg),
        ));
    }
    let wb = Line::from(wb_spans);
    frame.render_widget(Paragraph::new(wb).style(Style::default().bg(wb_bg)), rows[0]);
    render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);

    if sess.tasks.is_empty() {
        scroll.record_max_scroll(0);
        frame.render_widget(
            Paragraph::new("  Task board is empty (DAG tasks created via `task_board` appear here live).")
                .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_MAIN)),
            rows[2],
        );
        return;
    }

    let compact = rows[2].width < 58;
    let body_h = (rows[2].height.saturating_sub(2) as usize).max(1);
    let sel_clamped = selected.min(sess.tasks.len().saturating_sub(1));
    let max_scroll = sess.tasks.len().saturating_sub(body_h);
    let top_row = scroll.clamped_top_row_for_selection(
        sel_clamped,
        sel_clamped + 1,
        body_h,
        max_scroll,
        follow_selection,
    );

    let header = if compact {
        Row::new(vec!["ID", "Status", "Task"])
    } else {
        Row::new(vec!["ID", "Status", "Owner", "Deps", "Task"])
    }
    .style(Style::default().fg(theme::TEXT_DIM).add_modifier(Modifier::BOLD))
    .bottom_margin(1);

    let subj_budget = if compact {
        rows[2].width.saturating_sub(14).max(10) as usize
    } else {
        rows[2].width.saturating_sub(38).max(14) as usize
    };

    let table_rows: Vec<Row> = sess
        .tasks
        .iter()
        .enumerate()
        .skip(top_row)
        .take(body_h)
        .map(|(abs_idx, t)| {
            let is_sel = focused && abs_idx == sel_clamped;
            let row_bg = if is_sel {
                theme::BG_ACTIVE_ROW
            } else {
                theme::BG_MAIN
            };
            let (st_text, st_color) = match t.status {
                TaskStatus::Completed => (if compact { "✓ ok" } else { "✓ completed" }, theme::GREEN),
                TaskStatus::InProgress => {
                    (if compact { "● run" } else { "● in_progress" }, theme::BRAND)
                }
                TaskStatus::Pending => {
                    if !t.blocked_by.is_empty() {
                        (if compact { "◌ blk" } else { "◌ blocked" }, theme::AMBER)
                    } else {
                        (if compact { "○ pend" } else { "○ pending" }, theme::TEXT_PRIMARY)
                    }
                }
            };
            let id_cell = if is_sel {
                format!("▸#{}", t.id)
            } else {
                format!("#{}", t.id)
            };
            let row = if compact {
                Row::new(vec![
                    Cell::from(id_cell).style(Style::default().fg(if is_sel { theme::BRAND } else { theme::TEXT_DIM })),
                    Cell::from(st_text).style(Style::default().fg(st_color)),
                    Cell::from(truncate_display_width(&t.subject, subj_budget))
                        .style(Style::default().fg(theme::TEXT_BRIGHT)),
                ])
            } else {
                let deps = if t.blocked_by.is_empty() {
                    "-".to_string()
                } else {
                    t.blocked_by
                        .iter()
                        .map(|id| format!("#{id}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                Row::new(vec![
                    Cell::from(id_cell).style(Style::default().fg(if is_sel { theme::BRAND } else { theme::TEXT_DIM })),
                    Cell::from(st_text).style(Style::default().fg(st_color)),
                    Cell::from(truncate_display_width(
                        t.owner.as_deref().unwrap_or("-"),
                        10,
                    ))
                    .style(Style::default().fg(theme::TEXT_PRIMARY)),
                    Cell::from(truncate_display_width(&deps, 7))
                        .style(Style::default().fg(theme::TEXT_DIM)),
                    Cell::from(truncate_display_width(&t.subject, subj_budget))
                        .style(Style::default().fg(theme::TEXT_BRIGHT)),
                ])
            };
            row.style(Style::default().bg(row_bg))
        })
        .collect();

    let widths: Vec<Constraint> = if compact {
        vec![
            Constraint::Length(4),
            Constraint::Length(7),
            Constraint::Min(10),
        ]
    } else {
        vec![
            Constraint::Length(4),
            Constraint::Length(13),
            Constraint::Length(10),
            Constraint::Length(7),
            Constraint::Min(14),
        ]
    };
    let table = Table::new(table_rows, widths)
        .header(header)
        .style(theme::main_bg());
    frame.render_widget(table, rows[2]);
}

#[allow(clippy::too_many_arguments)]
fn render_mailbox_column(
    frame: &mut Frame,
    area: Rect,
    sess: &LiveSession,
    scroll: &PaneScroll,
    selected: usize,
    expanded: bool,
    follow_selection: bool,
    focused: bool,
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ])
        .split(area);
    let wb_bg = if focused {
        theme::BG_WINBAR_ACTIVE
    } else {
        theme::BG_WINBAR_INACTIVE
    };
    let bar = if focused { "▎ " } else { "  " };
    let name_cap = if rows[0].width < 36 { 8 } else { 14 };
    let title = if rows[0].width < 34 {
        "Mailbox & IPC"
    } else {
        "Mailbox & IPC Inbox"
    };
    let mut wb_spans = vec![
        Span::styled(bar, Style::default().fg(theme::CYAN).bg(wb_bg)),
        Span::styled(
            format!("{NF_INBOX} "),
            Style::default().fg(theme::CYAN).bg(wb_bg),
        ),
        Span::styled(
            format!("{} > ", truncate_display_width(&sess.display_name, name_cap)),
            Style::default().fg(theme::TEXT_MUTED).bg(wb_bg),
        ),
        Span::styled(
            title,
            theme::bold_fg(theme::CYAN)
                .bg(wb_bg)
                .add_modifier(Modifier::ITALIC),
        ),
    ];
    if focused && rows[0].width >= 44 {
        wb_spans.push(Span::styled(
            " · ↵ expand · m reply",
            Style::default().fg(theme::TEXT_DIM).bg(wb_bg),
        ));
    }
    let wb = Line::from(wb_spans);
    frame.render_widget(Paragraph::new(wb).style(Style::default().bg(wb_bg)), rows[0]);
    render_h_hairline(frame.buffer_mut(), rows[1], theme::BG_MAIN);

    let items = merged_inbox_items(sess);
    let mut mail_lines: Vec<Line<'static>> = Vec::new();
    let line_w = rows[2].width.saturating_sub(4).max(12) as usize;
    let sel_clamped = selected.min(items.len().saturating_sub(1));
    let mut sel_line_range: Option<(usize, usize)> = None;

    for (idx, item) in items.iter().enumerate() {
        let item_start = mail_lines.len();
        let is_sel = focused && idx == sel_clamped;
        let is_expanded = idx == sel_clamped && expanded;
        let row_bg = if is_sel {
            theme::BG_ACTIVE_ROW
        } else {
            theme::BG_MAIN
        };
        let (bar_fg, hdr_label, hdr_fg) = match &item.source {
            InboxItemSource::Mailbox { from, to } => {
                (theme::BRAND, format!("{from} -> {to}"), theme::CYAN)
            }
            InboxItemSource::Ipc { from_session } => {
                (theme::AMBER, format!("IPC {from_session}"), theme::AMBER)
            }
        };
        let expand_tag = if is_expanded {
            " [full]"
        } else if item.full_body.len() > item.summary.len() {
            " [+]"
        } else {
            ""
        };
        mail_lines.push(Line::from(vec![
            Span::styled(
                if is_sel { "▸ " } else { "▎ " },
                Style::default().fg(bar_fg).bg(row_bg),
            ),
            Span::styled(
                format!("[{}] ", item.time_label),
                Style::default().fg(theme::TEXT_DIM).bg(row_bg),
            ),
            Span::styled(
                truncate_display_width(&hdr_label, line_w.saturating_sub(11 + expand_tag.width())),
                theme::bold_fg(hdr_fg).bg(row_bg),
            ),
            Span::styled(expand_tag, Style::default().fg(theme::TEXT_DIM).bg(row_bg)),
        ]));
        if is_expanded {
            for raw_line in item.full_body.lines() {
                for wrapped in wrap_text(&sanitize_single_line(raw_line), line_w) {
                    mail_lines.push(Line::from(vec![
                        Span::styled("  ", Style::default().bg(row_bg)),
                        Span::styled(wrapped, Style::default().fg(theme::TEXT_BRIGHT).bg(row_bg)),
                    ]));
                }
            }
        } else {
            for wrapped in wrap_text(&sanitize_single_line(&item.summary), line_w) {
                mail_lines.push(Line::from(vec![
                    Span::styled("  ", Style::default().bg(row_bg)),
                    Span::styled(wrapped, Style::default().fg(theme::TEXT_PRIMARY).bg(row_bg)),
                ]));
            }
        }
        if idx == sel_clamped {
            sel_line_range = Some((item_start, mail_lines.len()));
        }
    }

    if mail_lines.is_empty() {
        scroll.record_max_scroll(0);
        mail_lines.push(Line::from(vec![Span::styled(
            "  No mailbox or external IPC messages yet (press r to refresh).",
            Style::default().fg(theme::TEXT_DIM),
        )]));
    }

    let view_h = rows[2].height as usize;
    let max_scroll = mail_lines.len().saturating_sub(view_h);
    let top_row = if let Some((sel_start, sel_end)) = sel_line_range {
        // When an item is taller than `view_h`, anchor to its header (`sel_start`) rather than
        // pushing the header off the top of the viewport.
        let clamped_end = sel_end.min(sel_start.saturating_add(view_h.max(1)));
        scroll.clamped_top_row_for_selection(
            sel_start,
            clamped_end,
            view_h,
            max_scroll,
            follow_selection,
        )
    } else {
        scroll.clamped_top_row(max_scroll)
    };
    let visible: Vec<Line<'static>> = mail_lines.into_iter().skip(top_row).take(view_h).collect();
    frame.render_widget(Paragraph::new(visible).style(theme::main_bg()), rows[2]);
}

/// Compute a horizontal slice around the cursor for a single-line `TextInput`.
/// Consistently uses `UnicodeWidthChar::width(ch).unwrap_or(0)` and reserves 1 cell
/// for the terminal cursor when `reserve_cursor == true`.
pub fn horizontal_input_window(
    input: &TextInput,
    avail_cols: usize,
    reserve_cursor: bool,
) -> (String, usize) {
    if avail_cols == 0 {
        return (String::new(), 0);
    }
    let clean_before = sanitize_single_line(input.before_cursor());
    let clean_after = sanitize_single_line(input.after_cursor());
    let full = format!("{clean_before}{clean_after}");
    let fit_budget = if reserve_cursor {
        avail_cols.saturating_sub(1)
    } else {
        avail_cols
    };
    if full.width() <= fit_budget {
        return (full, clean_before.width());
    }

    let max_left = if reserve_cursor {
        avail_cols.saturating_sub(1)
    } else {
        avail_cols
    };
    let half = max_left / 2;
    let target_left = half.max(max_left.saturating_sub(clean_after.width()));
    let mut left_part = String::new();
    let mut left_w = 0usize;
    for ch in clean_before.chars().rev() {
        let cw = ch.width().unwrap_or(0);
        if left_w + cw > target_left {
            break;
        }
        left_part.insert(0, ch);
        left_w += cw;
    }

    let right_budget = fit_budget.saturating_sub(left_w);
    let mut right_part = String::new();
    let mut right_w = 0usize;
    for ch in clean_after.chars() {
        let cw = ch.width().unwrap_or(0);
        if right_w + cw > right_budget {
            break;
        }
        right_part.push(ch);
        right_w += cw;
    }
    (format!("{left_part}{right_part}"), left_w)
}

/// Maximum visible rows for the auto-expanding multiline composer.
pub const MAX_COMPOSER_ROWS: usize = 6;

fn composer_hint_for_mode(is_insert: bool, total_w: usize, prefix_w: usize) -> &'static str {
    let full_hint = if is_insert {
        " ^J/Opt+↵ newline · ↵ send "
    } else {
        " i insert · ? help "
    };
    let mid_hint = if is_insert {
        " ^J newline · ↵ send "
    } else {
        " i insert · ? help "
    };
    let short_hint = if is_insert {
        " Esc "
    } else {
        " ? "
    };
    if total_w >= prefix_w + full_hint.width() + 22 {
        full_hint
    } else if total_w >= prefix_w + mid_hint.width() + 16 {
        mid_hint
    } else if total_w >= prefix_w + short_hint.width() + 12 {
        short_hint
    } else {
        ""
    }
}

fn composer_metrics(
    total_w: usize,
    state: &AppState,
    registry: Option<&SessionRegistry>,
) -> (String, usize, &'static str, usize, usize) {
    let target = state.composer_target();
    let raw_target = match target {
        PaneTarget::Lead { session_idx } => {
            let name = registry
                .and_then(|r| r.sessions.get(session_idx))
                .map(|s| sanitize_single_line(&s.display_name))
                .unwrap_or_else(|| "session".to_string());
            format!("→ {name}/lead")
        }
        PaneTarget::Subagent {
            session_idx,
            agent_id,
        } => {
            let name = registry
                .and_then(|r| r.sessions.get(session_idx))
                .map(|s| sanitize_single_line(&s.display_name))
                .unwrap_or_else(|| "session".to_string());
            format!("→ {name}/{}", sanitize_single_line(&agent_id))
        }
        PaneTarget::ExternalPeer { session_id } => {
            let label = registry
                .map(|r| r.external_peer_label(&session_id))
                .unwrap_or(session_id.as_str());
            let offline = registry.is_some_and(|r| !r.is_external_peer_online(&session_id));
            if offline {
                format!("→ ipc/{} [offline]", sanitize_single_line(label))
            } else {
                format!("→ ipc/{}", sanitize_single_line(label))
            }
        }
    };
    let max_badge_inner = (total_w / 3).clamp(8, 28);
    let target_label = format!(" {} ", truncate_display_width(&raw_target, max_badge_inner));
    let prefix_w = target_label.width() + 2;
    let hint = composer_hint_for_mode(state.base_mode() == BaseMode::Insert, total_w, prefix_w);
    let hint_w = hint.width();
    let input_avail = total_w.saturating_sub(prefix_w + hint_w);
    (target_label, prefix_w, hint, hint_w, input_avail)
}

fn compute_composer_height(
    stage_width: u16,
    stage_height: u16,
    attach_h: u16,
    stacked_split: bool,
    state: &AppState,
    registry: Option<&SessionRegistry>,
) -> u16 {
    if state.composer.text.is_empty() {
        return 1;
    }
    let min_reserved = if stacked_split {
        12 + attach_h
    } else {
        6 + attach_h
    };
    let max_h = stage_height
        .saturating_sub(min_reserved)
        .clamp(1, MAX_COMPOSER_ROWS as u16) as usize;
    if max_h <= 1 {
        return 1;
    }
    let (_, _, _, _, input_avail) = composer_metrics(stage_width as usize, state, registry);
    if input_avail == 0 {
        return 1;
    }
    let (rows, _, _) = layout_multiline_input(
        &state.composer,
        input_avail,
        state.base_mode() == BaseMode::Insert,
    );
    rows.len().clamp(1, max_h) as u16
}

/// Lay out a multiline `TextInput` into visual rows wrapped to `avail_cols` display width,
/// returning `(visual_rows, cursor_row, cursor_col)`.
pub fn layout_multiline_input(
    input: &TextInput,
    avail_cols: usize,
    reserve_cursor: bool,
) -> (Vec<String>, usize, usize) {
    if avail_cols == 0 {
        return (vec![String::new()], 0, 0);
    }
    let mut rows: Vec<String> = Vec::new();
    let mut cur_line = String::new();
    let mut cur_w = 0usize;
    let mut cursor_row = 0usize;
    let mut cursor_col = 0usize;
    let mut cursor_placed = false;

    for (idx, ch) in input.text.chars().enumerate() {
        if ch == '\n' {
            if !cursor_placed && idx == input.cursor {
                if reserve_cursor && cur_w >= avail_cols {
                    rows.push(std::mem::take(&mut cur_line));
                    cur_w = 0;
                }
                cursor_row = rows.len();
                cursor_col = cur_w;
                cursor_placed = true;
            }
            rows.push(std::mem::take(&mut cur_line));
            cur_w = 0;
            continue;
        }
        if ch.is_control() {
            if !cursor_placed && idx == input.cursor {
                cursor_row = rows.len();
                cursor_col = cur_w;
                cursor_placed = true;
            }
            continue;
        }
        let cw = ch.width().unwrap_or(0);
        if cur_w + cw > avail_cols && !cur_line.is_empty() {
            rows.push(std::mem::take(&mut cur_line));
            cur_w = 0;
        }
        if !cursor_placed && idx == input.cursor {
            cursor_row = rows.len();
            cursor_col = cur_w;
            cursor_placed = true;
        }
        cur_line.push(ch);
        cur_w += cw;
    }

    if !cursor_placed {
        if reserve_cursor && cur_w >= avail_cols {
            rows.push(std::mem::take(&mut cur_line));
            cur_w = 0;
        }
        cursor_row = rows.len();
        cursor_col = cur_w;
    }
    rows.push(cur_line);
    (rows, cursor_row, cursor_col)
}

fn render_composer(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) -> u16 {
    let total_w = area.width as usize;
    let (target_label, prefix_w, hint, hint_w, input_avail) =
        composer_metrics(total_w, state, Some(registry));
    let visible_rows = (area.height as usize).max(1);

    let insert_base = state.base_mode() == BaseMode::Insert;
    let text_fg = if state.composer.text.is_empty() && !insert_base {
        theme::TEXT_DIM
    } else {
        theme::TEXT_BRIGHT
    };

    let (visual_rows, cursor_row, cursor_col) = if state.composer.text.is_empty() && !insert_base {
        (
            vec![truncate_display_width(
                "Press i to compose, or select a Subagent to message it directly...",
                input_avail,
            )],
            0usize,
            0usize,
        )
    } else if visible_rows == 1 && !state.composer.text.contains('\n') {
        let (vis, cx_off) = horizontal_input_window(&state.composer, input_avail, insert_base);
        (vec![vis], 0usize, cx_off)
    } else {
        layout_multiline_input(&state.composer, input_avail, insert_base)
    };

    let total_visual_rows = visual_rows.len();
    let max_scroll_top = total_visual_rows.saturating_sub(visible_rows);
    let mut scroll_top = state.composer_scroll_top.get().min(max_scroll_top);
    if cursor_row < scroll_top {
        scroll_top = cursor_row;
    } else if cursor_row >= scroll_top + visible_rows {
        scroll_top = cursor_row + 1 - visible_rows;
    }
    scroll_top = scroll_top.min(max_scroll_top);
    state.composer_scroll_top.set(scroll_top);
    let above_rows = scroll_top;
    let below_rows = total_visual_rows.saturating_sub(scroll_top + visible_rows);

    let mut rendered_lines: Vec<Line<'static>> = Vec::with_capacity(visible_rows);
    for r in 0..visible_rows {
        let content_raw = visual_rows
            .get(scroll_top + r)
            .map(String::as_str)
            .unwrap_or("");
        let content = truncate_display_width(content_raw, input_avail);
        let content_w = content.width();

        let (prefix_spans, right_span) = if r == 0 {
            (
                vec![
                    Span::styled(" ", Style::default().bg(theme::BG_INPUT)),
                    Span::styled(
                        target_label.clone(),
                        Style::default()
                            .fg(theme::BRAND)
                            .bg(theme::NOTICE_BG)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(" ", Style::default().bg(theme::BG_INPUT)),
                ],
                Span::styled(hint, Style::default().fg(theme::TEXT_DIM).bg(theme::BG_INPUT)),
            )
        } else {
            let gutter_text = if prefix_w >= 4 {
                let line_num = scroll_top + r + 1;
                let tag = format!("{line_num}│ ");
                let pad_l = prefix_w.saturating_sub(tag.width());
                format!("{}{}", " ".repeat(pad_l), tag)
            } else {
                " ".repeat(prefix_w)
            };
            let right_note = if r == visible_rows - 1 && (above_rows > 0 || below_rows > 0) {
                let ind = match (above_rows > 0, below_rows > 0) {
                    (true, true) => format!(" ↑{above_rows} ↓{below_rows} "),
                    (true, false) => format!(" ↑{above_rows} "),
                    (false, true) => format!(" ↓{below_rows} "),
                    (false, false) => String::new(),
                };
                truncate_display_width(&ind, hint_w)
            } else {
                String::new()
            };
            let right_pad_l = hint_w.saturating_sub(right_note.width());
            (
                vec![Span::styled(
                    gutter_text,
                    Style::default().fg(theme::TEXT_DIM).bg(theme::BG_INPUT),
                )],
                Span::styled(
                    format!("{}{}", " ".repeat(right_pad_l), right_note),
                    Style::default().fg(theme::CYAN).bg(theme::BG_INPUT),
                ),
            )
        };

        let right_w = right_span.content.width();
        let pad = total_w.saturating_sub(prefix_w + content_w + right_w);
        let mut spans = prefix_spans;
        spans.push(Span::styled(
            content,
            Style::default().fg(text_fg).bg(theme::BG_INPUT),
        ));
        spans.push(Span::styled(
            " ".repeat(pad),
            Style::default().bg(theme::BG_INPUT),
        ));
        spans.push(right_span);
        rendered_lines.push(Line::from(spans));
    }

    frame.render_widget(
        Paragraph::new(rendered_lines).style(Style::default().bg(theme::BG_INPUT)),
        area,
    );

    let mut anchor_x = area.x.saturating_add(prefix_w as u16);
    if state.is_insert_workspace() && input_avail > 0 {
        let max_cx = area
            .x
            .saturating_add((prefix_w + input_avail).saturating_sub(1) as u16);
        let cx = area
            .x
            .saturating_add((prefix_w + cursor_col) as u16)
            .min(max_cx)
            .min(area.right().saturating_sub(1));
        let cy = area
            .y
            .saturating_add(cursor_row.saturating_sub(scroll_top) as u16)
            .min(area.bottom().saturating_sub(1));
        frame.set_cursor_position((cx, cy));
        anchor_x = if let Some(ref trig) = state.completion.trigger {
            let mut end = trig.end_byte.min(state.composer.text.len());
            while end > 0 && !state.composer.text.is_char_boundary(end) {
                end -= 1;
            }
            let mut start = trig.start_byte.min(end);
            while start > 0 && !state.composer.text.is_char_boundary(start) {
                start -= 1;
            }
            let token_w = state.composer.text[start..end].width();
            cx.saturating_sub(token_w as u16)
                .max(area.x.saturating_add(prefix_w as u16))
        } else {
            cx
        };
    }
    anchor_x
}

fn render_completion_popup(
    frame: &mut Frame,
    stage_area: Rect,
    anchor_bottom_y: u16,
    trigger_anchor_x: u16,
    state: &AppState,
) {
    let Some(ref trig) = state.completion.trigger else {
        return;
    };
    let total = state.completion.items.len();
    // Need at least 5 rows strictly below the bufferline + hairline (`stage_area.y + 2`)
    // so the 4 chrome rows + >= 1 candidate row never overlap the top bufferline.
    let avail_above = anchor_bottom_y.saturating_sub(stage_area.y + 2) as usize;
    if total == 0 || avail_above < 5 || stage_area.width < 24 {
        return;
    }

    let max_rows_cap: usize = if stage_area.height < 16 { 4 } else { 8 };
    // 2 border rows + 1 header row + 1 footer row = 4 chrome rows.
    let max_visible = max_rows_cap.min(avail_above.saturating_sub(4)).max(1);
    let (start, end) = state.completion.visible_window(max_visible);
    let visible_slice = &state.completion.items[start..end];
    let popup_h = (visible_slice.len() + 4) as u16;

    let longest_label = visible_slice
        .iter()
        .map(|it| {
            sanitize_single_line(&it.label).width()
                + sanitize_single_line(&it.detail).width().min(32)
                + 8
        })
        .max()
        .unwrap_or(36);
    let max_w = stage_area.width.saturating_sub(2).min(76);
    let min_w = 34u16.min(max_w);
    let popup_w = (longest_label as u16).clamp(min_w, max_w);

    let max_x = stage_area.right().saturating_sub(popup_w + 1);
    let popup_x = trigger_anchor_x.clamp(stage_area.x + 1, max_x.max(stage_area.x + 1));
    let popup_y = anchor_bottom_y.saturating_sub(popup_h);
    let popup_rect = Rect::new(popup_x, popup_y, popup_w, popup_h);

    frame.render_widget(Clear, popup_rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BLUE).bg(theme::BG_FLOAT))
        .style(Style::default().bg(theme::BG_FLOAT));
    let inner = block.inner(popup_rect);
    frame.render_widget(block, popup_rect);

    if inner.height < 3 || inner.width < 12 {
        return;
    }

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(inner);

    {
        let mut cache = state.frame_cache.borrow_mut();
        cache.completion_rect = Some(popup_rect);
        cache.completion_list_rect = Some(rows[1]);
        cache.completion_scroll_top = start;
    }

    // Header row: completion kind + count + active query
    let kind_title = match trig.kind {
        CompletionTriggerKind::File => format!(" @ Files ({total})"),
        CompletionTriggerKind::Slash => {
            if trig.at_line_start {
                match state.composer_target() {
                    PaneTarget::ExternalPeer { .. } => format!(" / Commands ({total})"),
                    PaneTarget::Lead { .. } | PaneTarget::Subagent { .. } => {
                        format!(" / Skills & Commands ({total})")
                    }
                }
            } else {
                format!(" / Skills ({total})")
            }
        }
    };
    let query_tag = if trig.query.is_empty() {
        String::new()
    } else {
        format!("{} ", truncate_display_width(&trig.query, 20))
    };
    let hdr_pad = (rows[0].width as usize).saturating_sub(kind_title.width() + query_tag.width());
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                truncate_display_width(&kind_title, rows[0].width as usize),
                Style::default()
                    .fg(theme::BRAND)
                    .bg(theme::BG_ELEVATED)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" ".repeat(hdr_pad), Style::default().bg(theme::BG_ELEVATED)),
            Span::styled(
                query_tag,
                Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED),
            ),
        ]))
        .style(Style::default().bg(theme::BG_ELEVATED)),
        rows[0],
    );

    // Candidate list rows with matched-char highlights
    let inner_w = rows[1].width as usize;
    let mut item_lines: Vec<Line<'static>> = Vec::with_capacity(visible_slice.len());
    for (offset, item) in visible_slice.iter().enumerate() {
        let abs_idx = start + offset;
        let is_sel = abs_idx == state.completion.selected;
        let row_bg = if is_sel {
            theme::BG_ACTIVE_ROW
        } else {
            theme::BG_FLOAT
        };
        let accent = if is_sel {
            Span::styled("▎", Style::default().fg(theme::BRAND).bg(row_bg))
        } else {
            Span::styled(" ", Style::default().bg(row_bg))
        };
        let (icon, icon_fg) = match item.kind {
            CompletionItemKind::Directory => ("▸ ", theme::BLUE),
            CompletionItemKind::File => ("· ", theme::CYAN),
            CompletionItemKind::Skill => ("✦ ", theme::PURPLE),
            CompletionItemKind::Command => ("⌘ ", theme::BRAND),
        };
        let detail_budget = if inner_w > 40 {
            (inner_w / 3).min(28)
        } else {
            0
        };
        let label_budget = inner_w.saturating_sub(4 + if detail_budget > 0 { detail_budget + 2 } else { 0 });
        let base_fg = if is_sel {
            theme::TEXT_BRIGHT
        } else {
            theme::TEXT_PRIMARY
        };

        let mut spans = vec![
            accent,
            Span::styled(icon, Style::default().fg(icon_fg).bg(row_bg)),
        ];
        let safe_label = sanitize_single_line(&item.label);
        let needs_ellipsis = safe_label.width() > label_budget;
        let draw_budget = if needs_ellipsis {
            label_budget.saturating_sub(1)
        } else {
            label_budget
        };
        let mut label_w = 0usize;
        for (char_idx, ch) in safe_label.chars().enumerate() {
            let cw = ch.width().unwrap_or(0);
            if label_w + cw > draw_budget {
                break;
            }
            let highlighted = item.match_positions.contains(&char_idx);
            let style = if highlighted {
                Style::default()
                    .fg(theme::BRAND)
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(base_fg).bg(row_bg)
            };
            spans.push(Span::styled(ch.to_string(), style));
            label_w += cw;
        }
        if needs_ellipsis && label_budget > 0 {
            spans.push(Span::styled(
                "…",
                Style::default().fg(theme::TEXT_DIM).bg(row_bg),
            ));
            label_w += 1;
        }

        let detail_str = if detail_budget > 0 && !item.detail.is_empty() {
            truncate_display_width(&item.detail, detail_budget)
        } else {
            String::new()
        };
        let used = 3 + label_w + detail_str.width() + usize::from(!detail_str.is_empty());
        let pad = inner_w.saturating_sub(used);
        if pad > 0 {
            spans.push(Span::styled(" ".repeat(pad), Style::default().bg(row_bg)));
        }
        if !detail_str.is_empty() {
            spans.push(Span::styled(
                format!("{detail_str} "),
                Style::default().fg(theme::TEXT_DIM).bg(row_bg),
            ));
        }
        item_lines.push(Line::from(spans));
    }
    frame.render_widget(
        Paragraph::new(item_lines).style(Style::default().bg(theme::BG_FLOAT)),
        rows[1],
    );

    // Footer hint + scroll indicator
    let above = start;
    let below = total.saturating_sub(end);
    let scroll_ind = match (above > 0, below > 0) {
        (true, true) => format!(" ↑{above} ↓{below} "),
        (true, false) => format!(" ↑{above} "),
        (false, true) => format!(" ↓{below} "),
        (false, false) => String::new(),
    };
    let foot_left = " ↑↓ select · Tab/Enter accept · Esc close";
    let foot_budget = (rows[2].width as usize).saturating_sub(scroll_ind.width());
    let foot_trim = truncate_display_width(foot_left, foot_budget);
    let foot_pad = (rows[2].width as usize).saturating_sub(foot_trim.width() + scroll_ind.width());
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                foot_trim,
                Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED),
            ),
            Span::styled(" ".repeat(foot_pad), Style::default().bg(theme::BG_ELEVATED)),
            Span::styled(
                scroll_ind,
                Style::default().fg(theme::CYAN).bg(theme::BG_ELEVATED),
            ),
        ]))
        .style(Style::default().bg(theme::BG_ELEVATED)),
        rows[2],
    );
}

fn render_pending_images_bar(frame: &mut Frame, area: Rect, state: &AppState) {
    let mut spans = vec![Span::styled(
        " [IMG] ",
        Style::default().fg(theme::CYAN).bg(theme::BG_INPUT),
    )];
    let total_w = area.width as usize;
    let insert_base = state.base_mode() == BaseMode::Insert;
    let full_hint = if insert_base {
        " Alt+P HD preview · Alt+X clear "
    } else {
        " p HD preview · Alt+X clear "
    };
    let short_hint = if insert_base {
        " Alt+P preview "
    } else {
        " p preview "
    };
    let hint = if total_w >= full_hint.width() + 28 {
        full_hint
    } else if total_w >= short_hint.width() + 20 {
        short_hint
    } else {
        ""
    };
    let budget = total_w.saturating_sub(hint.width() + 4);
    let mut used = 0usize;
    let mut shown = 0usize;
    for (idx, img) in state.pending_images.iter().enumerate() {
        let label_cap = if total_w < 68 { 10 } else { 14 };
        let chip = format!(
            "[#{}: {} {}×{}]",
            idx + 1,
            truncate_display_width(&img.meta.label, label_cap),
            img.meta.width,
            img.meta.height
        );
        let chip_w = chip.width();
        if shown > 0 && used + chip_w + 1 > budget {
            break;
        }
        let chip_final = if used + chip_w > budget {
            truncate_display_width(&chip, budget.saturating_sub(used))
        } else {
            chip
        };
        if chip_final.is_empty() {
            break;
        }
        used += chip_final.width();
        shown += 1;
        spans.push(Span::styled(
            chip_final,
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::NOTICE_BG),
        ));
        if used < budget {
            spans.push(Span::styled(" ", Style::default().bg(theme::BG_INPUT)));
            used += 1;
        }
    }
    if shown < state.pending_images.len() {
        let more = format!("+{} ", state.pending_images.len() - shown);
        if used + more.width() <= budget {
            spans.push(Span::styled(
                more,
                Style::default().fg(theme::CYAN).bg(theme::BG_INPUT),
            ));
        }
    }
    let left_w: usize = spans.iter().map(|s| s.content.width()).sum();
    if !hint.is_empty() && left_w + hint.width() <= total_w {
        let pad = total_w.saturating_sub(left_w + hint.width());
        spans.push(Span::styled(" ".repeat(pad), Style::default().bg(theme::BG_INPUT)));
        spans.push(Span::styled(
            hint,
            Style::default().fg(theme::TEXT_DIM).bg(theme::BG_INPUT),
        ));
    }
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(theme::BG_INPUT)),
        area,
    );
}

fn render_image_preview_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
    preview: &mut ImagePreviewState,
) {
    let rect = centered_rect(84, 82, area);
    frame.render_widget(Clear, rect);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BLUE).bg(theme::BG_FLOAT))
        .style(Style::default().bg(theme::BG_FLOAT));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    if inner.height < 4 || inner.width < 16 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(2),
            Constraint::Length(1),
        ])
        .split(inner);

    let items = state.preview_items(registry);
    if items.is_empty() {
        frame.render_widget(
            Paragraph::new(" No images to preview in this session (Ctrl+V to paste or drop PNG/JPG files)")
                .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_FLOAT)),
            chunks[1],
        );
        frame.render_widget(
            Paragraph::new(" Esc / p close ")
                .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED)),
            chunks[2],
        );
        return;
    }

    let idx = state.preview_index.min(items.len() - 1);
    let (meta, decoded, pending_idx) = items[idx];
    let pending_tag = if pending_idx.is_some() {
        " [pending]"
    } else {
        " [sent]"
    };
    let proto_lbl = preview.protocol_label();
    let left_hdr = format!(
        " [IMG] [{}/{}] {} | {}x{} | {} | {}{pending_tag}",
        idx + 1,
        items.len(),
        truncate_display_width(&meta.label, 24),
        meta.width,
        meta.height,
        format_bytes_human(meta.raw_bytes_len),
        meta.media_type
    );
    let right_hdr = format!("{proto_lbl} ");
    let pad = (chunks[0].width as usize).saturating_sub(left_hdr.width() + right_hdr.width());
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                truncate_display_width(&left_hdr, chunks[0].width as usize),
                Style::default()
                    .fg(theme::TEXT_BRIGHT)
                    .bg(theme::BG_ELEVATED)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" ".repeat(pad), Style::default().bg(theme::BG_ELEVATED)),
            Span::styled(
                right_hdr,
                Style::default().fg(theme::BRAND).bg(theme::BG_ELEVATED),
            ),
        ]))
        .style(Style::default().bg(theme::BG_ELEVATED)),
        chunks[0],
    );

    preview.ensure_protocol((state.preview_generation, idx), decoded);
    if let Some(ref mut proto) = preview.active_protocol {
        frame.render_stateful_widget(StatefulImage::default(), chunks[1], proto);
    }

    let footer = if pending_idx.is_some() {
        " ←/→ or h/l switch image · d remove pending · Esc / p close "
    } else {
        " ←/→ or h/l switch image · Esc / p close "
    };
    frame.render_widget(
        Paragraph::new(truncate_display_width(footer, chunks[2].width as usize))
            .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED)),
        chunks[2],
    );
}

fn render_statusline(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let (mode_txt, mode_bg) = match state.active_overlay() {
        Some(OverlayKind::Help) => (" HELP ", theme::BRAND),
        Some(OverlayKind::NewSession) => (" NEW ", theme::BRAND),
        Some(OverlayKind::OpenSession) => (" OPEN ", theme::CYAN),
        Some(OverlayKind::RenameSession) => (" RENAME ", theme::BRAND),
        Some(OverlayKind::ConfirmQuit) => (" QUIT? ", theme::RED),
        Some(OverlayKind::ConfirmCloseSession) => (" CLOSE? ", theme::RED),
        Some(OverlayKind::AttentionList) => (" ALERTS ", theme::AMBER),
        Some(OverlayKind::ProviderPicker) => (" PROVIDER ", theme::PURPLE),
        Some(OverlayKind::AutonomyManager) => (" GOALS ", theme::PURPLE),
        Some(OverlayKind::FloatingPty) => (" TERMINAL ", theme::ORANGE),
        Some(OverlayKind::ImagePreview) => (" PREVIEW ", theme::PURPLE),
        None => match state.base_mode() {
            BaseMode::Normal => (" NORMAL ", theme::BRAND),
            BaseMode::Insert => (" INSERT ", theme::BLUE),
        },
    };

    let sess = registry.sessions.get(state.active_session_idx);
    let total_agents: usize = registry.sessions.iter().map(|s| s.subagents.len()).sum();
    let total_wt: usize = registry
        .sessions
        .iter()
        .map(|s| s.active_worktree_count())
        .sum();
    let (done, total) = sess.map(|s| s.task_counts()).unwrap_or((0, 0));

    let ctx_str = sess
        .and_then(|s| {
            let m = s.handle.metrics();
            if m.last_context_tokens > 0 || m.context_window.is_some() {
                Some((m.last_context_tokens, m.context_window))
            } else {
                s.lead_transcript
                    .meter
                    .as_ref()
                    .map(|mt| (mt.last_context_tokens, mt.context_window))
            }
        })
        .map(|(toks, win)| {
            let cur = format_k(toks);
            if let Some(w) = win {
                format!("ctx {cur}/{}", format_k(w))
            } else {
                format!("ctx {cur}")
            }
        })
        .unwrap_or_else(|| "ctx -".to_string());
    let cost_str = sess
        .map(|s| format!("${:.4}", s.total_cost_usd()))
        .unwrap_or_else(|| "$0.0000".to_string());
    let model_str = sess
        .map(|s| truncate_display_width(&s.model, 18))
        .unwrap_or_else(|| "-".to_string());

    let pty_active = state.active_overlay() == Some(OverlayKind::FloatingPty);
    let shell_cap = if pty_active {
        " Ctrl+\\ Hide "
    } else {
        " Ctrl+\\ Shell "
    };

    let mut right_spans = vec![
        Span::styled(
            format!("{ctx_str}  {cost_str}  "),
            Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_RAIL),
        ),
        Span::styled(
            format!(" {model_str} "),
            Style::default()
                .fg(theme::TEXT_PRIMARY)
                .bg(theme::BG_ELEVATED),
        ),
        Span::styled(
            shell_cap,
            Style::default()
                .fg(theme::MODE_DARK_FG)
                .bg(if pty_active {
                    theme::ORANGE
                } else {
                    theme::GREEN
                })
                .add_modifier(Modifier::BOLD),
        ),
    ];

    let active_toast = state.active_toast();
    let active_prefix = state
        .is_normal_workspace()
        .then(|| state.which_key.root_prefix().or(state.pending_prefix))
        .flatten();
    let prefix_lbl = active_prefix.map(|p| match p {
        PendingPrefix::LeaderSpace => " SPACE… ",
        PendingPrefix::CtrlW => " C-w… ",
    });
    // Guarantee enough room on narrow/80-col terminals for mode pill + active chord prefix +
    // active toast by shedding lower-priority right telemetry progressively down to 0 spans so
    // narrow terminals (32-46 cols) never clip `Shell` or drop `Info`/`Warn`/`Error` toasts.
    let urgent_left_needed = match active_toast {
        Some((ToastLevel::Error, msg)) => {
            mode_txt.width()
                + prefix_lbl.map_or(0, UnicodeWidthStr::width)
                + (msg.width() + 4).clamp(12, 36)
        }
        Some((ToastLevel::Warn, msg)) => {
            mode_txt.width()
                + prefix_lbl.map_or(0, UnicodeWidthStr::width)
                + (msg.width() + 3).clamp(12, 32)
        }
        Some((ToastLevel::Info, msg)) => {
            mode_txt.width()
                + prefix_lbl.map_or(0, UnicodeWidthStr::width)
                + (msg.width() + 3).clamp(10, 28)
        }
        None => mode_txt.width() + prefix_lbl.map_or(0, UnicodeWidthStr::width),
    };
    while !right_spans.is_empty() {
        let rw: usize = right_spans.iter().map(|s| s.content.width()).sum();
        if (area.width as usize).saturating_sub(rw + 1) >= urgent_left_needed {
            break;
        }
        right_spans.remove(0);
    }

    let right_w: usize = right_spans.iter().map(|s| s.content.width()).sum();
    let left_budget = (area.width as usize).saturating_sub(right_w + 1);

    let mut left_spans = vec![Span::styled(
        mode_txt,
        Style::default()
            .fg(theme::MODE_DARK_FG)
            .bg(mode_bg)
            .add_modifier(Modifier::BOLD),
    )];
    // Active chord prefix pill (`SPACE…` / `C-w…`) right next to the mode pill.
    if let Some(lbl) = prefix_lbl {
        let used_now: usize = left_spans.iter().map(|s| s.content.width()).sum();
        if used_now + lbl.width() <= left_budget {
            left_spans.push(Span::styled(
                lbl,
                Style::default()
                    .fg(theme::MODE_DARK_FG)
                    .bg(theme::CYAN)
                    .add_modifier(Modifier::BOLD),
            ));
        }
    }

    // Error toasts have highest visibility priority even on narrow terminals so critical failures
    // are never clipped out by branch/goal/loop pills.
    let mut rendered_error_toast = false;
    if let Some((ToastLevel::Error, msg)) = active_toast {
        let try_err = |rem: usize| -> Option<Span<'static>> {
            if rem < 6 {
                return None;
            }
            let trimmed = truncate_display_width(msg, rem.saturating_sub(4).min(56));
            Some(Span::styled(
                format!(" ! {trimmed} "),
                Style::default()
                    .fg(theme::RED)
                    .bg(theme::BG_RAIL)
                    .add_modifier(Modifier::BOLD),
            ))
        };
        let used_now: usize = left_spans.iter().map(|s| s.content.width()).sum();
        if let Some(span) = try_err(left_budget.saturating_sub(used_now)) {
            let w = span.content.width();
            if used_now + w <= left_budget {
                left_spans.push(span);
                rendered_error_toast = true;
            }
        }
    }
    let mut left_used: usize = left_spans.iter().map(|s| s.content.width()).sum();

    let push_left = |spans: &mut Vec<Span<'static>>, used: &mut usize, span: Span<'static>| {
        let w = span.content.width();
        if *used + w <= left_budget {
            *used += w;
            spans.push(span);
            true
        } else {
            false
        }
    };

    // High-priority attention pill (strictly ASCII glyphs for stable terminal cell width).
    // Omit `[N]` while in Insert mode so typing never displays a misleading Normal-mode shortcut.
    let alerts = registry.active_attention_notifications();
    if !alerts.is_empty() {
        let show_key = state.is_normal_workspace();
        let full_pill = match (alerts.len(), show_key) {
            (1, true) => format!(" ! {} ready [N] ", truncate_display_width(&alerts[0].1, 14)),
            (1, false) => format!(" ! {} ready ", truncate_display_width(&alerts[0].1, 14)),
            (n, true) => format!(" ! {n} ready [N] "),
            (n, false) => format!(" ! {n} ready "),
        };
        let pill_style = Style::default()
            .fg(theme::MODE_DARK_FG)
            .bg(theme::AMBER)
            .add_modifier(Modifier::BOLD);
        if !push_left(&mut left_spans, &mut left_used, Span::styled(full_pill, pill_style))
            && !push_left(
                &mut left_spans,
                &mut left_used,
                Span::styled(format!(" ! {} ready ", alerts.len()), pill_style),
            )
        {
            push_left(
                &mut left_spans,
                &mut left_used,
                Span::styled(format!(" !{} ", alerts.len()), pill_style),
            );
        }
    }

    // Render `Warn` toasts ahead of `/goal`, `/loop`, and git branch pills so warnings are never
    // crowded out on 68-80 col terminals with active autonomy pills.
    let mut rendered_toast = rendered_error_toast;
    if !rendered_toast
        && let Some((ToastLevel::Warn, toast)) = active_toast
    {
        let rem = left_budget.saturating_sub(left_used);
        if rem >= 6 {
            let trimmed = truncate_display_width(toast, rem.saturating_sub(3).min(48));
            let span = Span::styled(
                format!("  {trimmed} "),
                Style::default()
                    .fg(theme::AMBER)
                    .bg(theme::BG_RAIL)
                    .add_modifier(Modifier::BOLD),
            );
            if push_left(&mut left_spans, &mut left_used, span) {
                rendered_toast = true;
            }
        }
    }

    // High-priority autonomy pills (`goal` and `loop`) fit before branch / info toast / summary so
    // right-side telemetry (`ctx`, `cost`, `model`, `Ctrl+\ Shell`) is never pushed off-screen.
    if let Some(badge) = sess.and_then(|s| s.goal_store.format_badge()) {
        push_left(
            &mut left_spans,
            &mut left_used,
            Span::styled(
                format!(" {badge} "),
                Style::default()
                    .fg(theme::MODE_DARK_FG)
                    .bg(theme::PURPLE)
                    .add_modifier(Modifier::BOLD),
            ),
        );
    }
    let loop_cnt = sess.map(|s| s.cron_store.active_count()).unwrap_or(0);
    if loop_cnt > 0 {
        push_left(
            &mut left_spans,
            &mut left_used,
            Span::styled(
                format!(" {NF_LOOP} loop:{loop_cnt} "),
                Style::default()
                    .fg(theme::CYAN)
                    .bg(theme::BG_ELEVATED)
                    .add_modifier(Modifier::BOLD),
            ),
        );
    }

    // Render `Info` toasts ahead of the git branch pill so transient feedback is never starved by
    // long branch names at 80–105 col widths.
    if !rendered_toast
        && let Some((ToastLevel::Info, toast)) = active_toast
    {
        let rem = left_budget.saturating_sub(left_used);
        if rem >= 6 {
            let trimmed = truncate_display_width(toast, rem.saturating_sub(3).min(48));
            let span = Span::styled(
                format!("  {trimmed} "),
                Style::default().fg(theme::AMBER).bg(theme::BG_RAIL),
            );
            if push_left(&mut left_spans, &mut left_used, span) {
                rendered_toast = true;
            }
        }
    }

    if let Some(br) = sess.map_or(registry.git_branch.as_deref(), |s| s.git_branch.as_deref()) {
        let wt_part = if total_wt > 0 {
            format!(" +{total_wt}wt")
        } else {
            String::new()
        };
        let br_max = if area.width < 100 { 14 } else { 24 };
        push_left(
            &mut left_spans,
            &mut left_used,
            Span::styled(
                format!(" {NF_GIT} {}{wt_part} ", truncate_display_width(br, br_max)),
                Style::default()
                    .fg(theme::TEXT_PRIMARY)
                    .bg(theme::BG_ELEVATED),
            ),
        );
    }

    if !rendered_toast
        && let Some((level, toast)) = active_toast
    {
        let rem = left_budget.saturating_sub(left_used);
        if rem >= 6 {
            let trimmed = truncate_display_width(toast, rem.saturating_sub(3).min(48));
            let style = match level {
                ToastLevel::Error => Style::default()
                    .fg(theme::RED)
                    .bg(theme::BG_RAIL)
                    .add_modifier(Modifier::BOLD),
                ToastLevel::Warn => Style::default()
                    .fg(theme::AMBER)
                    .bg(theme::BG_RAIL)
                    .add_modifier(Modifier::BOLD),
                ToastLevel::Info => Style::default().fg(theme::AMBER).bg(theme::BG_RAIL),
            };
            let span = Span::styled(format!("  {trimmed} "), style);
            let w = span.content.width();
            if left_used + w <= left_budget {
                left_used += w;
                left_spans.push(span);
            }
        }
    } else if active_toast.is_none() && area.width >= 90 {
        let span = Span::styled(
            format!(
                "  {} sess | {} agents | {}/{} tasks ",
                registry.sessions.len(),
                total_agents,
                done,
                total
            ),
            Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_RAIL),
        );
        let w = span.content.width();
        if left_used + w <= left_budget {
            left_used += w;
            left_spans.push(span);
        }
    }

    let pad = (area.width as usize).saturating_sub(left_used + right_w);

    let mut all = left_spans;
    all.push(Span::styled(" ".repeat(pad), theme::rail_bg()));
    all.extend(right_spans);
    frame.render_widget(Paragraph::new(Line::from(all)).style(theme::rail_bg()), area);
}

fn render_floating_pty(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    pty: &FloatingPtyManager,
) {
    let rect = centered_rect(
        state.pty_width_pct.clamp(40, 96),
        state.pty_height_pct.clamp(35, 94),
        area,
    );
    frame.render_widget(Clear, rect);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BLUE).bg(theme::BG_FLOAT))
        .style(Style::default().bg(theme::BG_FLOAT));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    if inner.height < 3 || inner.width < 10 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(1),
            Constraint::Length(1),
        ])
        .split(inner);

    // Header: sanitized PTY tabs + scrollback indicator + dimensions
    let mut tab_spans = vec![Span::styled(
        " [$] ",
        Style::default().fg(theme::ORANGE).bg(theme::BG_ELEVATED),
    )];
    for (idx, tab) in pty.tabs.iter().enumerate() {
        let active = idx == pty.active;
        let dead = if tab.is_exited() { " [exited]" } else { "" };
        let style = if active {
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::BG_ACTIVE_ROW)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED)
        };
        let safe_title = truncate_display_width(&tab.title, 26);
        tab_spans.push(Span::styled(format!(" {safe_title}{dead} "), style));
        tab_spans.push(Span::styled(" ", Style::default().bg(theme::BG_ELEVATED)));
    }
    let dims = pty
        .active_tab()
        .map(|t| {
            let (r, c) = t.size();
            let sb = t.scrollback_offset();
            if sb > 0 {
                format!("[scroll +{sb}] PTY {c}x{r} · Ctrl+\\ hide ")
            } else {
                format!("PTY {c}x{r} · Ctrl+\\ hide (keeps running) ")
            }
        })
        .unwrap_or_default();
    let left_w: usize = tab_spans.iter().map(|s| s.content.width()).sum();
    let pad = (chunks[0].width as usize).saturating_sub(left_w + dims.width());
    tab_spans.push(Span::styled(
        " ".repeat(pad),
        Style::default().bg(theme::BG_ELEVATED),
    ));
    tab_spans.push(Span::styled(
        dims,
        Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED),
    ));
    frame.render_widget(
        Paragraph::new(Line::from(tab_spans)).style(Style::default().bg(theme::BG_ELEVATED)),
        chunks[0],
    );

    // PTY terminal cell grid (properly handles wide CJK cells and right-edge clipping)
    let pty_area = chunks[1];
    if let Some(tab) = pty.active_tab() {
        let cursor_pos = tab.with_screen(|screen| {
            let buf = frame.buffer_mut();
            let max_r = pty_area.height.min(screen.size().0);
            let max_c = pty_area.width.min(screen.size().1);
            for r in 0..max_r {
                let mut skip_next = false;
                for c in 0..max_c {
                    if skip_next {
                        skip_next = false;
                        continue;
                    }
                    if let Some(cell) = screen.cell(r, c) {
                        if cell.is_wide_continuation() {
                            continue;
                        }
                        let style = vt100_cell_style(cell, theme::TEXT_PRIMARY, theme::BG_FLOAT);
                        let sym = cell.contents();
                        let wide = cell.is_wide() || sym.width() >= 2;
                        if wide {
                            if c + 1 >= max_c {
                                if let Some(dst) = buf.cell_mut((pty_area.x + c, pty_area.y + r)) {
                                    dst.set_symbol(" ").set_style(style).set_skip(false);
                                }
                            } else {
                                let draw = if sym.is_empty() { " " } else { sym.as_str() };
                                if let Some(dst) = buf.cell_mut((pty_area.x + c, pty_area.y + r)) {
                                    dst.set_symbol(draw).set_style(style).set_skip(false);
                                }
                                if let Some(cont) =
                                    buf.cell_mut((pty_area.x + c + 1, pty_area.y + r))
                                {
                                    cont.set_symbol("").set_style(style).set_skip(true);
                                }
                                skip_next = true;
                            }
                        } else {
                            let draw = if sym.is_empty() { " " } else { sym.as_str() };
                            if let Some(dst) = buf.cell_mut((pty_area.x + c, pty_area.y + r)) {
                                dst.set_symbol(draw).set_style(style).set_skip(false);
                            }
                        }
                    }
                }
            }
            if !screen.hide_cursor() && !tab.is_exited() && screen.scrollback() == 0 {
                let (cr, cc) = screen.cursor_position();
                if cr < pty_area.height && cc < pty_area.width {
                    Some((pty_area.x + cc, pty_area.y + cr))
                } else {
                    None
                }
            } else {
                None
            }
        });
        if let Some(Some((cx, cy))) = cursor_pos {
            frame.set_cursor_position((cx, cy));
        }
    }

    let hint_text = if pty.active_tab().is_some_and(|t| t.is_exited()) {
        " Shell exited: Enter restart · Alt+W close tab · Ctrl+\\ hide "
    } else {
        " TERMINAL passthrough (vim/htop) · Shift+PgUp/Dn scrollback · Alt+T new tab · Alt+]/[ switch · Ctrl+\\ hide "
    };
    frame.render_widget(
        Paragraph::new(truncate_display_width(hint_text, chunks[2].width as usize))
            .style(Style::default().fg(theme::TEXT_DIM).bg(theme::BG_ELEVATED)),
        chunks[2],
    );
}

fn render_help_modal(frame: &mut Frame, area: Rect, state: &AppState) {
    let rect = centered_rect(72, 76, area);
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(" Better TUI · Keybindings (j/k scroll · Esc / ? close) ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BRAND).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    let help_lines = vec![
        Line::from(Span::styled(
            "Windows & Layout (LunarVim-compatible)",
            theme::bold_fg(theme::BRAND),
        )),
        Line::from("  Ctrl+h / Ctrl+l  Move focus across Sidebar, Primary, and Split pane (or h/l/Tab/Ctrl+w)"),
        Line::from("  Ctrl+j / Ctrl+k  Move between top/bottom stacked panes, or enter Insert / return to Normal"),
        Line::from("  Alt/Ctrl+← / →   Resize sidebar or left/right split width (Terminal mode: resize shell)"),
        Line::from("  Alt/Ctrl+↑ / ↓   Resize top/bottom split height or floating shell (otherwise scroll pane)"),
        Line::from("  = or Ctrl+w =    Reset all pane widths and split ratio to defaults"),
        Line::from("  Mouse drag       Drag any vertical or horizontal divider to resize (click to focus, wheel to scroll)"),
        Line::from("  H / L or 1 / 2   Switch top tabs (1 Workspace · 2 Tasks & Inbox)"),
        Line::from("  Space / Ctrl+w   LunarVim which-key menu (200ms popup · Backspace up · Esc close)"),
        Line::from("  Space e / Ctrl+B Toggle Workspace sidebar"),
        Line::from("  Space c / V / S  Close focused split pane / view without stopping running tasks (or Ctrl+w c)"),
        Line::from("  Space s          +Sessions (n New · o Open · r Rename · x Close · p Provider)"),
        Line::from("  Space w          +Window (v Vertical · s Stacked · c Close · = Reset · h/j/k/l Focus)"),
        Line::from("  Space v          +View (1/2 Tabs · e Explorer · p Preview · t Shell · r Refresh)"),
        Line::from("  Space a          +Alerts (n Jump to Ready Alert · d Dismiss Top Alert)"),
        Line::from(""),
        Line::from(Span::styled("Global Shortcuts", theme::bold_fg(theme::CYAN))),
        Line::from("  Ctrl+\\           Open / toggle floating interactive PTY Shell (keeps running while hidden)"),
        Line::from("  Ctrl+V           Paste image from OS clipboard (or drag & drop image files)"),
        Line::from("  Ctrl+O           Toggle expanded/folded reasoning blocks and tool outputs (Normal & Insert)"),
        Line::from("  Ctrl+Q / Space q Quit Better TUI (asks confirmation when work or shells are active)"),
        Line::from(""),
        Line::from(Span::styled("Normal Mode & Commands", theme::bold_fg(theme::BLUE))),
        Line::from("  j / k / ↑ / ↓    Navigate sidebar tree, scroll pane, or select task/inbox item"),
        Line::from("  Enter            Open tree entry; in Tasks jump to owner; in Inbox toggle full body"),
        Line::from("  m (Inbox)        Reply directly to selected mailbox/IPC sender in Workspace"),
        Line::from("  ← / → / z        Collapse / expand session subagent tree (or click ▾/▸ caret)"),
        Line::from("  v / s            Split side-by-side (v / Ctrl+w v) or top-bottom (s / Ctrl+w s)"),
        Line::from("  V / S            Close split pane without stopping running tasks"),
        Line::from("  i / a            Enter Insert mode (@ file path completion · / skills & commands)"),
        Line::from("  Ctrl+J / Opt+↵   Insert newline in composer (Shift+Enter & multiline paste, auto-expands to 6 rows)"),
        Line::from("  ↑ / ↓ (Insert)   Navigate input history on top/bottom line (or completion popup / multiline)"),
        Line::from("  Alt+P / Alt+X    HD image preview / clear pending images (works in Insert & Normal)"),
        Line::from("  p                Open HD floating image preview (iTerm2 / Kitty / Sixel / Halfblocks)"),
        Line::from("  n / o / W / R    New Session / Open Historical Session / Close Session / Rename Session"),
        Line::from("  M / Space g      Open /goal & /loop quick manager (pause, resume, clear, delete)"),
        Line::from("  x                Stop focused pane target"),
        Line::from("  N / Space a n    Jump to completed session alert (opens picker when 2+ alerts exist)"),
        Line::from("  D / Space a d    Dismiss top completion alert without switching panes (or click [×])"),
        Line::from("  g / G            Jump to top / bottom of focused pane (tail-follow)"),
        Line::from("  r                Refresh task board, inbox, external IPC peers, and redraw"),
        Line::from(""),
        Line::from(Span::styled(
            "Slash Commands (Insert Mode)",
            theme::bold_fg(theme::CYAN),
        )),
    ];
    let mut help_lines = help_lines;
    for (usage, desc) in
        better_ui::commands::format_help_entries(better_ui::commands::FrontendSurface::Tui)
    {
        help_lines.push(Line::from(format!("  {usage:<26} {desc}")));
    }
    help_lines.extend([
        Line::from(""),
        Line::from(Span::styled(
            "Terminal Mode (Floating Shell)",
            theme::bold_fg(theme::ORANGE),
        )),
        Line::from("  Ctrl+\\           Hide floating shell while keeping processes alive in background"),
        Line::from("  Shift+PgUp/Dn    Browse / exit 1000-line PTY scrollback buffer"),
        Line::from("  Alt+←/→/↑/↓      Resize floating shell width and height live"),
        Line::from("  Alt+T / Alt+W    New / close shell tab (Alt+[ / Alt+] switch tabs)"),
        Line::from("  All other keys   Forwarded verbatim to PTY (Esc / Tab / Ctrl+C / paste)"),
    ]);
    let view_h = inner.height as usize;
    let max_scroll = help_lines.len().saturating_sub(view_h);
    let top_row = state.help_scroll.clamped_top_row(max_scroll);
    let visible: Vec<Line<'static>> = help_lines.into_iter().skip(top_row).take(view_h).collect();
    frame.render_widget(
        Paragraph::new(visible).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_which_key_popup(frame: &mut Frame, area: Rect, status_rect: Rect, state: &AppState) {
    let km = crate::keymap::tui_keymap();
    let path = state.which_key.path();
    let entries = km.entries_at(path);
    if entries.is_empty() {
        return;
    }

    let avail_w = area.width;
    let avail_h = status_rect.y.saturating_sub(area.y);
    if avail_w < 24 || avail_h < 4 {
        return;
    }

    let margin_x: u16 = if avail_w >= 40 { 1 } else { 0 };
    let popup_w = avail_w.saturating_sub(margin_x * 2);
    let inner_w = popup_w.saturating_sub(2) as usize;
    let left_pad = if inner_w >= 32 { 2 } else { 1 };
    let usable_w = inner_w.saturating_sub(left_pad);

    let mut max_cols = if usable_w >= 104 {
        4
    } else if usable_w >= 76 {
        3
    } else if usable_w >= 48 {
        2
    } else {
        1
    };
    let max_body_rows = avail_h.saturating_sub(2) as usize;
    let initial_cols = max_cols.min(entries.len().max(1));
    if entries.len().div_ceil(initial_cols) > max_body_rows {
        let compact_cols = (usable_w / 14).max(1);
        max_cols = max_cols.max(compact_cols);
    }
    let num_cols = max_cols.min(entries.len().max(1));
    let grid_rows = entries.len().div_ceil(num_cols);
    let pad_v = usize::from(avail_h as usize >= grid_rows + 4);
    let content_rows = grid_rows + pad_v * 2;
    let popup_h = ((content_rows + 2) as u16).min(avail_h).max(3);
    let popup_y = status_rect.y.saturating_sub(popup_h);
    let popup_rect = Rect::new(area.x + margin_x, popup_y, popup_w, popup_h);
    state.frame_cache.borrow_mut().which_key_rect = Some(popup_rect);

    frame.render_widget(Clear, popup_rect);

    let breadcrumb = km.format_breadcrumb(path);
    let crumb_txt = format!(" {breadcrumb} ");
    let crumb_w = crumb_txt.width();
    let crumb_line = Line::from(vec![Span::styled(
        crumb_txt,
        Style::default()
            .fg(theme::ORANGE)
            .bg(theme::BG_ELEVATED)
            .add_modifier(Modifier::BOLD),
    )])
    .left_aligned();

    let mut block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Plain)
        .border_style(Style::default().fg(theme::BORDER_HAIR).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY))
        .title_bottom(crumb_line);

    let title_w = popup_w.saturating_sub(2) as usize;
    const FULL_HINT_W: usize = 35; // " <esc> close  <bs> go up one level "
    const SHORT_HINT_W: usize = 15; // " <esc> <bs> up "
    let make_full_hint = || {
        Line::from(vec![
            Span::styled(" <esc>", Style::default().fg(theme::RED).bg(theme::BG_ELEVATED)),
            Span::styled(
                " close  ",
                Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED),
            ),
            Span::styled("<bs>", Style::default().fg(theme::RED).bg(theme::BG_ELEVATED)),
            Span::styled(
                " go up one level ",
                Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED),
            ),
        ])
    };
    if title_w >= crumb_w.saturating_mul(2) + FULL_HINT_W + 2 {
        block = block.title_bottom(make_full_hint().centered());
    } else if title_w > crumb_w + FULL_HINT_W {
        block = block.title_bottom(make_full_hint().right_aligned());
    } else if title_w > crumb_w + SHORT_HINT_W {
        let hint = Line::from(vec![
            Span::styled(" <esc>", Style::default().fg(theme::RED).bg(theme::BG_ELEVATED)),
            Span::styled(" ", Style::default().bg(theme::BG_ELEVATED)),
            Span::styled("<bs>", Style::default().fg(theme::RED).bg(theme::BG_ELEVATED)),
            Span::styled(" up ", Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED)),
        ])
        .right_aligned();
        block = block.title_bottom(hint);
    }

    let inner = block.inner(popup_rect);
    frame.render_widget(block, popup_rect);

    let col_w = (usable_w / num_cols).max(12);
    let mut col_key_widths = vec![1usize; num_cols];
    for (col_idx, kw_slot) in col_key_widths.iter_mut().enumerate() {
        let start = col_idx * grid_rows;
        let end = (start + grid_rows).min(entries.len());
        if start < end {
            *kw_slot = entries[start..end]
                .iter()
                .map(|e| e.key_label.width())
                .max()
                .unwrap_or(1);
        }
    }

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(content_rows);
    if pad_v == 1 {
        lines.push(Line::from(""));
    }

    for r in 0..grid_rows {
        let mut spans: Vec<Span<'static>> = Vec::new();
        if left_pad > 0 {
            spans.push(Span::raw(" ".repeat(left_pad)));
        }
        for (c, &kw) in col_key_widths.iter().enumerate() {
            let idx = c * grid_rows + r;
            if let Some(entry) = entries.get(idx) {
                let key_pad = kw.saturating_sub(entry.key_label.width());
                let key_txt = format!("{}{}", " ".repeat(key_pad), entry.key_label);
                let label_budget = col_w.saturating_sub(kw + 4).max(4);
                let label_txt = truncate_display_width(&entry.label, label_budget);
                let label_style = if entry.is_group {
                    Style::default().fg(theme::ORANGE).bg(theme::BG_ELEVATED)
                } else {
                    Style::default().fg(theme::CYAN).bg(theme::BG_ELEVATED)
                };
                let used = kw + 3 + label_txt.width();
                spans.push(Span::styled(
                    key_txt,
                    Style::default()
                        .fg(theme::RED)
                        .bg(theme::BG_ELEVATED)
                        .add_modifier(Modifier::BOLD),
                ));
                spans.push(Span::styled(
                    " → ",
                    Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED),
                ));
                spans.push(Span::styled(label_txt, label_style));
                if c + 1 < num_cols && col_w > used {
                    spans.push(Span::raw(" ".repeat(col_w - used)));
                }
            } else if c + 1 < num_cols {
                spans.push(Span::raw(" ".repeat(col_w)));
            }
        }
        lines.push(Line::from(spans));
    }

    if pad_v == 1 {
        lines.push(Line::from(""));
    }

    let max_visible = inner.height as usize;
    if lines.len() > max_visible && max_visible > 0 {
        let visible_entry_rows = max_visible.saturating_sub(1);
        let shown = (visible_entry_rows * num_cols).min(entries.len());
        let hidden = entries.len().saturating_sub(shown);
        lines.truncate(visible_entry_rows);
        lines.push(Line::from(vec![
            Span::raw(" ".repeat(left_pad)),
            Span::styled(
                format!("… (+{hidden} more)"),
                Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_ELEVATED),
            ),
        ]));
    } else {
        lines.truncate(max_visible);
    }
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_attention_banner(
    frame: &mut Frame,
    panes_rect: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let alerts = registry.active_attention_notifications();
    let Some((sess_idx, sess_name, notif)) = alerts.first() else {
        return;
    };
    if panes_rect.width < 28 || panes_rect.height < 4 {
        return;
    }

    let card_h: u16 = 4;
    let max_w = panes_rect.width.saturating_sub(2).min(50);
    let min_w = 26u16.min(max_w);
    let card_w = max_w.max(min_w);
    let card_x = panes_rect.right().saturating_sub(card_w + 1);
    let card_y = if panes_rect.height >= card_h + 2 {
        panes_rect.y.saturating_add(2)
    } else {
        panes_rect.y
    };
    let card_rect = Rect::new(card_x, card_y, card_w, card_h);

    frame.render_widget(Clear, card_rect);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::AMBER).bg(theme::BG_FLOAT))
        .style(Style::default().bg(theme::BG_FLOAT));
    let inner = block.inner(card_rect);
    frame.render_widget(block, card_rect);
    if inner.height < 2 || inner.width < 12 {
        return;
    }

    let inner_w = inner.width as usize;
    let close_btn = "[×]";
    let close_w = close_btn.width();
    let dismiss_rect = if inner_w >= close_w + 8 {
        Some(Rect::new(
            inner.right().saturating_sub(close_w as u16 + 1),
            inner.y,
            close_w as u16 + 1,
            1,
        ))
    } else {
        None
    };

    {
        let mut cache = state.frame_cache.borrow_mut();
        cache.attention_banner_rect = Some(card_rect);
        cache.attention_banner_dismiss_rect = dismiss_rect;
        cache.attention_banner_session_idx = Some(*sess_idx);
        cache.attention_banner_alert_count = alerts.len();
    }

    let more_tag = if alerts.len() > 1 {
        format!(" (+{})", alerts.len() - 1)
    } else {
        String::new()
    };
    let done_tag = format!(" done{more_tag}");
    let close_reserve = if dismiss_rect.is_some() {
        close_w + 2
    } else {
        0
    };
    let title_budget = inner_w.saturating_sub(4 + done_tag.width() + close_reserve);
    let title_name = truncate_display_width(&sanitize_single_line(sess_name), title_budget);
    let line1_used = 4 + title_name.width() + done_tag.width();
    let mut line1_spans = vec![
        Span::styled(
            " ❕ ",
            Style::default()
                .fg(theme::AMBER)
                .bg(theme::BG_FLOAT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            title_name,
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::BG_FLOAT)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(done_tag, Style::default().fg(theme::AMBER).bg(theme::BG_FLOAT)),
    ];
    if dismiss_rect.is_some() {
        let pad1 = inner_w.saturating_sub(line1_used + close_w + 1);
        line1_spans.push(Span::styled(" ".repeat(pad1), Style::default().bg(theme::BG_FLOAT)));
        line1_spans.push(Span::styled(
            format!("{close_btn} "),
            Style::default().fg(theme::TEXT_DIM).bg(theme::BG_FLOAT),
        ));
    }
    let line1 = Line::from(line1_spans);

    let hint = if alerts.len() >= 2 {
        " [N] list "
    } else {
        " [N] view "
    };
    let summary_raw = if notif.summary.trim().is_empty() {
        "All work finished"
    } else {
        notif.summary.as_str()
    };
    let summary_budget = inner_w.saturating_sub(hint.width() + 2);
    let summary_str = truncate_display_width(&sanitize_single_line(summary_raw), summary_budget);
    let pad = inner_w.saturating_sub(1 + summary_str.width() + hint.width());
    let line2 = Line::from(vec![
        Span::styled(" ", Style::default().bg(theme::BG_FLOAT)),
        Span::styled(
            summary_str,
            Style::default().fg(theme::TEXT_MUTED).bg(theme::BG_FLOAT),
        ),
        Span::styled(" ".repeat(pad), Style::default().bg(theme::BG_FLOAT)),
        Span::styled(
            hint,
            Style::default()
                .fg(theme::CYAN)
                .bg(theme::BG_FLOAT)
                .add_modifier(Modifier::BOLD),
        ),
    ]);

    frame.render_widget(
        Paragraph::new(vec![line1, line2]).style(Style::default().bg(theme::BG_FLOAT)),
        inner,
    );
}

fn render_confirm_quit_modal(frame: &mut Frame, area: Rect, state: &AppState) {
    let max_w = area.width.min(64) as u32;
    let min_w = 50u32.min(max_w);
    let modal_w = ((area.width as u32 * 62) / 100).clamp(min_w, max_w) as u16;
    let reasons_h = state.quit_confirm_reasons.len().min(6) as u16;
    let modal_h = (6u16 + reasons_h).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(" Quit Better TUI? ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::RED).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 3 || inner.width < 16 {
        return;
    }

    let w = inner.width as usize;
    let mut lines: Vec<Line<'static>> = vec![Line::from(Span::styled(
        truncate_display_width(" Exiting will stop the active workspace:", w),
        Style::default()
            .fg(theme::TEXT_BRIGHT)
            .add_modifier(Modifier::BOLD),
    ))];
    for reason in state.quit_confirm_reasons.iter().take(6) {
        lines.push(Line::from(Span::styled(
            truncate_display_width(&format!("   • {reason}"), w),
            Style::default().fg(theme::AMBER),
        )));
    }
    lines.push(Line::from(""));
    let (quit_btn, gap, cancel_btn) = if w >= 47 {
        (" [Enter / y / Ctrl+Q] Quit ", "  ", " [Esc / n] Cancel ")
    } else if w >= 30 {
        (" [y/↵] Quit ", "  ", " [n/Esc] Cancel ")
    } else {
        (" [y] Quit ", " ", " [n] Cancel ")
    };
    lines.push(Line::from(vec![
        Span::styled(
            quit_btn,
            Style::default()
                .fg(theme::RED)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(gap, Style::default()),
        Span::styled(
            cancel_btn,
            Style::default()
                .fg(theme::CYAN)
                .add_modifier(Modifier::BOLD),
        ),
    ]));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_confirm_close_session_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let max_w = area.width.min(66) as u32;
    let min_w = 46u32.min(max_w);
    let modal_w = ((area.width as u32 * 62) / 100).clamp(min_w, max_w) as u16;
    let reasons_h = state.close_session_reasons.len().min(6) as u16;
    let modal_h = (6u16 + reasons_h).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let name = registry
        .sessions
        .get(state.close_session_idx)
        .map(|s| truncate_display_width(&s.display_name, 22))
        .unwrap_or_else(|| "session".to_string());
    let block = Block::default()
        .title(format!(" Close Session `{name}`? "))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::RED).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 3 || inner.width < 16 {
        return;
    }

    let w = inner.width as usize;
    let mut lines: Vec<Line<'static>> = vec![Line::from(Span::styled(
        truncate_display_width(" Closing will stop active work in this session:", w),
        Style::default()
            .fg(theme::TEXT_BRIGHT)
            .add_modifier(Modifier::BOLD),
    ))];
    for reason in state.close_session_reasons.iter().take(6) {
        lines.push(Line::from(Span::styled(
            truncate_display_width(&format!("   • {reason}"), w),
            Style::default().fg(theme::AMBER),
        )));
    }
    lines.push(Line::from(""));
    let (close_btn, gap, cancel_btn) = if w >= 47 {
        (" [Enter / y] Close Session ", "  ", " [Esc / n] Cancel ")
    } else if w >= 30 {
        (" [y/↵] Close ", "  ", " [n/Esc] Cancel ")
    } else {
        (" [y] Close ", " ", " [n] Cancel ")
    };
    lines.push(Line::from(vec![
        Span::styled(
            close_btn,
            Style::default()
                .fg(theme::RED)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(gap, Style::default()),
        Span::styled(
            cancel_btn,
            Style::default()
                .fg(theme::CYAN)
                .add_modifier(Modifier::BOLD),
        ),
    ]));
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_open_session_modal(frame: &mut Frame, area: Rect, state: &AppState) {
    let filtered = state.filtered_open_sessions();
    let max_w = area.width.min(84) as u32;
    let min_w = 42u32.min(max_w);
    let modal_w = ((area.width as u32 * 72) / 100).clamp(min_w, max_w) as u16;
    let list_rows = filtered.len().clamp(1, 10) as u16;
    let err_rows = u16::from(state.open_session_error.is_some());
    let modal_h = (6u16 + list_rows + err_rows).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(format!(
            " Open Historical Session ({}/{}) ",
            filtered.len(),
            state.open_session_entries.len()
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::CYAN).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 4 || inner.width < 18 {
        return;
    }

    let w = inner.width as usize;
    let filter_prefix = " Filter: ";
    let filter_avail = w.saturating_sub(filter_prefix.width() + 1);
    let (filter_vis, cursor_off) = horizontal_input_window(&state.open_session_filter, filter_avail, true);
    let mut lines: Vec<Line<'static>> = vec![Line::from(vec![
        Span::styled(filter_prefix, Style::default().fg(theme::CYAN)),
        Span::styled(
            filter_vis,
            Style::default()
                .fg(theme::TEXT_BRIGHT)
                .bg(theme::BG_INPUT),
        ),
    ])];

    let max_list_h = inner
        .height
        .saturating_sub(3 + err_rows) as usize;
    if state.is_open_session_loading() {
        lines.push(Line::from(Span::styled(
            "  Loading historical sessions...",
            Style::default().fg(theme::TEXT_DIM),
        )));
    } else if filtered.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No matching historical sessions found.",
            Style::default().fg(theme::TEXT_DIM),
        )));
    } else {
        let sel = state.open_session_selected.min(filtered.len() - 1);
        let start = if max_list_h > 0 && sel >= max_list_h {
            sel + 1 - max_list_h
        } else {
            0
        };
        let end = (start + max_list_h).min(filtered.len());
        for (rel_i, info) in filtered[start..end].iter().enumerate() {
            let abs_i = start + rel_i;
            let is_sel = abs_i == sel;
            let bg = if is_sel {
                theme::BG_ACTIVE_ROW
            } else {
                theme::BG_ELEVATED
            };
            let name = info
                .display_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&info.id);
            let name_part = truncate_display_width(&sanitize_single_line(name), (w / 3).clamp(10, 26));
            let wd_budget = w.saturating_sub(name_part.width() + 8);
            let wd_part = truncate_display_width(
                &sanitize_single_line(&info.workdir.display().to_string()),
                wd_budget,
            );
            let pad = w.saturating_sub(2 + name_part.width() + 3 + wd_part.width());
            lines.push(Line::from(vec![
                Span::styled(
                    if is_sel { "▎ " } else { "  " },
                    Style::default().fg(theme::CYAN).bg(bg),
                ),
                Span::styled(
                    name_part,
                    Style::default()
                        .fg(theme::TEXT_BRIGHT)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(" · ", Style::default().fg(theme::TEXT_DIM).bg(bg)),
                Span::styled(wd_part, Style::default().fg(theme::TEXT_MUTED).bg(bg)),
                Span::styled(" ".repeat(pad), Style::default().bg(bg)),
            ]));
        }
    }

    if let Some(ref err) = state.open_session_error {
        lines.push(Line::from(Span::styled(
            truncate_display_width(&format!(" {err}"), w),
            Style::default().fg(theme::RED),
        )));
    }
    lines.push(Line::from(Span::styled(
        truncate_display_width(
            " Type to filter · ↑/↓ select · Enter resume · Esc close",
            w,
        ),
        Style::default().fg(theme::TEXT_DIM),
    )));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
    let cx = inner
        .x
        .saturating_add((filter_prefix.width() + cursor_off) as u16)
        .min(inner.right().saturating_sub(1));
    frame.set_cursor_position((cx, inner.y));
}

fn render_provider_picker_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let presets = service_presets();
    let max_w = area.width.min(78) as u32;
    let min_w = 42u32.min(max_w);
    let modal_w = ((area.width as u32 * 66) / 100).clamp(min_w, max_w) as u16;
    let modal_h = (5u16 + presets.len().min(10) as u16).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(" Switch Provider (/provider) ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::PURPLE).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 3 || inner.width < 18 {
        return;
    }

    let w = inner.width as usize;
    let cur_env = registry
        .sessions
        .get(state.active_session_idx)
        .map(|s| s.api_key_env.as_str())
        .unwrap_or("");
    let sel = state.provider_picker_selected.min(presets.len().saturating_sub(1));
    let max_rows = inner.height.saturating_sub(2) as usize;
    let start = if max_rows > 0 && sel >= max_rows {
        sel + 1 - max_rows
    } else {
        0
    };
    let end = (start + max_rows).min(presets.len());

    let mut lines: Vec<Line<'static>> = Vec::new();
    for (rel_i, p) in presets[start..end].iter().enumerate() {
        let abs_i = start + rel_i;
        let is_sel = abs_i == sel;
        let bg = if is_sel {
            theme::BG_ACTIVE_ROW
        } else {
            theme::BG_ELEVATED
        };
        let loading = state.is_provider_picker_loading();
        let has_key = state
            .provider_picker_configured_envs
            .contains(p.api_key_env);
        let active_tag = if p.api_key_env == cur_env { " *" } else { "" };
        let (key_tag, key_fg) = if loading {
            ("[...]", theme::TEXT_DIM)
        } else if has_key {
            ("[key ok]", theme::GREEN)
        } else {
            ("[no key]", theme::AMBER)
        };
        let label = format!("{}{active_tag}", p.label);
        let model = format!(" · {}", p.default_model);
        let drawn_label = truncate_display_width(&label, (w / 2).max(12));
        let model_budget = w.saturating_sub(2 + drawn_label.width() + key_tag.width() + 2);
        let drawn_model = truncate_display_width(&model, model_budget);
        let used = 2 + drawn_label.width() + drawn_model.width() + key_tag.width() + 1;
        let pad = w.saturating_sub(used);
        lines.push(Line::from(vec![
            Span::styled(
                if is_sel { "▎ " } else { "  " },
                Style::default().fg(theme::PURPLE).bg(bg),
            ),
            Span::styled(
                drawn_label,
                Style::default()
                    .fg(theme::TEXT_BRIGHT)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(drawn_model, Style::default().fg(theme::CYAN).bg(bg)),
            Span::styled(" ".repeat(pad), Style::default().bg(bg)),
            Span::styled(format!("{key_tag} "), Style::default().fg(key_fg).bg(bg)),
        ]));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        truncate_display_width(" j/k select · Enter switch active session · Esc close", w),
        Style::default().fg(theme::TEXT_DIM),
    )));
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_autonomy_manager_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let Some(sess) = registry.sessions.get(state.active_session_idx) else {
        return;
    };
    let goal = sess.goal_store.get();
    let loops = sess.cron_store.list_tasks_cached();
    let max_w = area.width.min(82) as u32;
    let min_w = 44u32.min(max_w);
    let modal_w = ((area.width as u32 * 70) / 100).clamp(min_w, max_w) as u16;
    let loop_rows = loops.len().clamp(1, 8) as u16;
    let modal_h = (9u16 + loop_rows).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(format!(
            " Goals & Loops · {} ",
            truncate_display_width(&sess.display_name, 20)
        ))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::PURPLE).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 5 || inner.width < 20 {
        return;
    }

    let w = inner.width as usize;
    let mut lines: Vec<Line<'static>> = vec![Line::from(Span::styled(
        " GOAL",
        theme::bold_fg(theme::PURPLE),
    ))];
    if let Some(g) = goal {
        lines.push(Line::from(vec![
            Span::styled("  Status: ", Style::default().fg(theme::TEXT_DIM)),
            Span::styled(
                format!(
                    "{} ({}/{} turns)",
                    g.status.label(),
                    g.turns_executed,
                    better_session::MAX_GOAL_TURNS
                ),
                Style::default()
                    .fg(theme::CYAN)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
        lines.push(Line::from(Span::styled(
            truncate_display_width(
                &format!("  Obj: {}", sanitize_single_line(&g.objective)),
                w,
            ),
            Style::default().fg(theme::TEXT_BRIGHT),
        )));
    } else {
        lines.push(Line::from(Span::styled(
            "  No active goal (use `/goal <objective>` in Insert mode).",
            Style::default().fg(theme::TEXT_DIM),
        )));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!(" SCHEDULED LOOPS ({})", loops.len()),
        theme::bold_fg(theme::CYAN),
    )));
    if loops.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No active /loop jobs (use `/loop [interval] <prompt>` in Insert mode).",
            Style::default().fg(theme::TEXT_DIM),
        )));
    } else {
        let sel = state.autonomy_loop_selected.min(loops.len() - 1);
        let max_rows = inner.height.saturating_sub(7) as usize;
        let start = if max_rows > 0 && sel >= max_rows {
            sel + 1 - max_rows
        } else {
            0
        };
        let end = (start + max_rows).min(loops.len());
        for (rel_i, job) in loops[start..end].iter().enumerate() {
            let abs_i = start + rel_i;
            let is_sel = abs_i == sel;
            let bg = if is_sel {
                theme::BG_ACTIVE_ROW
            } else {
                theme::BG_ELEVATED
            };
            let row_txt = format!(
                "{} [{}] {}",
                job.id,
                job.cron,
                sanitize_single_line(&job.prompt)
            );
            let trimmed = truncate_display_width(&row_txt, w.saturating_sub(3));
            let pad = w.saturating_sub(2 + trimmed.width());
            lines.push(Line::from(vec![
                Span::styled(
                    if is_sel { "▎ " } else { "  " },
                    Style::default().fg(theme::CYAN).bg(bg),
                ),
                Span::styled(trimmed, Style::default().fg(theme::TEXT_BRIGHT).bg(bg)),
                Span::styled(" ".repeat(pad), Style::default().bg(bg)),
            ]));
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        truncate_display_width(
            " Goal: p pause · r resume · c clear | Loop: j/k select · d delete · C clear all · Esc close",
            w,
        ),
        Style::default().fg(theme::TEXT_DIM),
    )));
    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_attention_list_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let alerts = registry.active_attention_notifications();
    let max_w = area.width.min(76) as u32;
    let min_w = 38u32.min(max_w);
    let modal_w = ((area.width as u32 * 64) / 100).clamp(min_w, max_w) as u16;
    let rows_h = alerts.len().clamp(1, 10) as u16;
    let modal_h = (5u16 + rows_h).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(format!(" Completed Sessions ({}) ", alerts.len()))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::AMBER).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);
    if inner.height < 3 || inner.width < 18 {
        return;
    }

    let w = inner.width as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    let max_rows = inner.height.saturating_sub(2) as usize;
    let total = alerts.len();
    let sel = if total == 0 {
        0
    } else {
        state.attention_list_selected.min(total - 1)
    };
    let start = if max_rows > 0 && sel >= max_rows {
        sel + 1 - max_rows
    } else {
        0
    };
    let end = (start + max_rows).min(total);

    for (rel_i, (_, sess_name, notif)) in alerts[start..end].iter().enumerate() {
        let abs_i = start + rel_i;
        let is_sel = abs_i == sel;
        let bg = if is_sel {
            theme::BG_ACTIVE_ROW
        } else {
            theme::BG_ELEVATED
        };
        let num = if abs_i < 9 {
            format!("[{}] ", abs_i + 1)
        } else {
            "    ".to_string()
        };
        let clean_name = sanitize_single_line(sess_name);
        let summary_raw = if notif.summary.trim().is_empty() {
            "All work finished"
        } else {
            notif.summary.as_str()
        };
        let clean_summary = sanitize_single_line(summary_raw);
        let name_budget = (w / 3).clamp(10, 24);
        let name_part = truncate_display_width(&clean_name, name_budget);
        let prefix_w = 2 + num.width() + name_part.width() + 3;
        let sum_budget = w.saturating_sub(prefix_w + 1);
        let sum_part = truncate_display_width(&clean_summary, sum_budget);
        let pad = w.saturating_sub(prefix_w + sum_part.width());
        lines.push(Line::from(vec![
            Span::styled(
                if is_sel { "▎ " } else { "  " },
                Style::default().fg(theme::AMBER).bg(bg),
            ),
            Span::styled(
                num,
                Style::default()
                    .fg(theme::CYAN)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                name_part,
                Style::default()
                    .fg(theme::TEXT_BRIGHT)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(" · ", Style::default().fg(theme::TEXT_DIM).bg(bg)),
            Span::styled(sum_part, Style::default().fg(theme::TEXT_MUTED).bg(bg)),
            Span::styled(" ".repeat(pad), Style::default().bg(bg)),
        ]));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        truncate_display_width(
            " Enter / 1-9 jump · d dismiss · c clear all · Esc close",
            w,
        ),
        Style::default().fg(theme::TEXT_DIM),
    )));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );
}

fn render_rename_session_modal(
    frame: &mut Frame,
    area: Rect,
    state: &AppState,
    registry: &SessionRegistry,
) {
    let max_w = area.width.min(72) as u32;
    let min_w = 34u32.min(max_w);
    let modal_w = ((area.width as u32 * 56) / 100).clamp(min_w, max_w) as u16;
    let err_rows: u16 = u16::from(state.rename_session_error.is_some());
    let modal_h = (6u16 + err_rows).min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let target_tag = registry
        .sessions
        .get(state.rename_session_idx)
        .map(|s| format!(" `{}`", truncate_display_width(&s.display_name, 18)))
        .unwrap_or_default();
    let block = Block::default()
        .title(format!(" Rename Session{target_tag} (Enter save · Esc cancel) "))
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BRAND).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    if inner.height < 3 || inner.width < 14 {
        return;
    }

    let input_avail = inner.width.saturating_sub(4) as usize;
    let (vis_name, cursor_off) =
        horizontal_input_window(&state.rename_session_input, input_avail, true);

    let mut lines: Vec<Line<'static>> = vec![
        Line::from(Span::styled(
            "Session Display Name (persisted; locks against auto-title):",
            Style::default()
                .fg(theme::BRAND)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(vec![
            Span::styled(" > ", theme::bold_fg(theme::BRAND)),
            Span::styled(
                vis_name,
                Style::default()
                    .fg(theme::TEXT_BRIGHT)
                    .bg(theme::BG_INPUT),
            ),
        ]),
    ];
    if let Some(ref err) = state.rename_session_error {
        lines.push(Line::from(Span::styled(
            truncate_display_width(&format!(" ! {err}"), inner.width as usize),
            Style::default().fg(theme::RED).add_modifier(Modifier::BOLD),
        )));
    }
    lines.push(Line::from(Span::styled(
        truncate_display_width(
            " Enter save · Ctrl+U clear · Esc cancel",
            inner.width as usize,
        ),
        Style::default().fg(theme::TEXT_DIM),
    )));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );

    if input_avail > 0 {
        let cx = inner
            .x
            .saturating_add(3)
            .saturating_add(cursor_off as u16)
            .min(inner.right().saturating_sub(1));
        let cy = inner.y.saturating_add(1).min(inner.bottom().saturating_sub(1));
        frame.set_cursor_position((cx, cy));
    }
}

fn render_new_session_modal(frame: &mut Frame, area: Rect, state: &AppState) {
    let max_w = area.width.min(92) as u32;
    let min_w = 36u32.min(max_w);
    let modal_w = ((area.width as u32 * 66) / 100).clamp(min_w, max_w) as u16;
    let cand_count = if state.new_session_field == NewSessionField::Workdir {
        state.new_session_dir_candidates.len().min(6)
    } else {
        0
    };
    let err_rows: u16 = u16::from(state.new_session_error.is_some());
    // 2 borders + 2 (workdir label+input) + cand_count + 1 gap + 2 (name label+input) + err + 1 footer
    let desired_h = 8u16 + cand_count as u16 + err_rows;
    let modal_h = desired_h.min(area.height.max(1));
    let rect = Rect::new(
        area.x + area.width.saturating_sub(modal_w) / 2,
        area.y + area.height.saturating_sub(modal_h) / 2,
        modal_w,
        modal_h,
    );
    frame.render_widget(Clear, rect);
    let block = Block::default()
        .title(" New Session (Enter create · Esc cancel) ")
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(theme::BRAND).bg(theme::BG_ELEVATED))
        .style(Style::default().bg(theme::BG_ELEVATED).fg(theme::TEXT_PRIMARY));
    let inner = block.inner(rect);
    frame.render_widget(block, rect);

    if inner.height < 4 || inner.width < 14 {
        return;
    }

    let input_avail = inner.width.saturating_sub(4) as usize;
    let wd_active = state.new_session_field == NewSessionField::Workdir;
    let name_active = state.new_session_field == NewSessionField::Name;

    let (vis_wd, wd_cursor_off) =
        horizontal_input_window(&state.new_session_workdir, input_avail, wd_active);
    let (vis_name, name_cursor_off) = if state.new_session_input.text.is_empty() && !name_active {
        (
            truncate_display_width("auto-generated if blank", input_avail),
            0usize,
        )
    } else {
        horizontal_input_window(&state.new_session_input, input_avail, name_active)
    };

    let mut lines: Vec<Line<'static>> = Vec::new();
    // Row 0: Working Directory label
    lines.push(Line::from(Span::styled(
        "Working Directory (Tab completes folders):",
        Style::default()
            .fg(if wd_active {
                theme::BRAND
            } else {
                theme::TEXT_MUTED
            })
            .add_modifier(if wd_active {
                Modifier::BOLD
            } else {
                Modifier::empty()
            }),
    )));
    // Row 1: Working Directory input
    let wd_row_y = inner.y.saturating_add(lines.len() as u16);
    lines.push(Line::from(vec![
        Span::styled(
            if wd_active { " > " } else { "   " },
            theme::bold_fg(theme::BRAND),
        ),
        Span::styled(
            vis_wd,
            Style::default()
                .fg(if wd_active {
                    theme::TEXT_BRIGHT
                } else {
                    theme::TEXT_PRIMARY
                })
                .bg(if wd_active {
                    theme::BG_INPUT
                } else {
                    theme::BG_ELEVATED
                }),
        ),
    ]));

    // Directory completion candidates (when Workdir field is active)
    let avail_cand_rows = inner
        .height
        .saturating_sub(6 + err_rows)
        .min(6) as usize;
    if wd_active && !state.new_session_dir_candidates.is_empty() && avail_cand_rows > 0 {
        let total = state.new_session_dir_candidates.len();
        let sel = state.new_session_dir_selected.min(total - 1);
        let start = if sel >= avail_cand_rows {
            sel + 1 - avail_cand_rows
        } else {
            0
        };
        let end = (start + avail_cand_rows).min(total);
        let item_w = inner.width.saturating_sub(5) as usize;
        for (i, cand) in state.new_session_dir_candidates[start..end]
            .iter()
            .enumerate()
        {
            let abs_i = start + i;
            let is_sel = abs_i == sel;
            let bg = if is_sel {
                theme::BG_ACTIVE_ROW
            } else {
                theme::BG_FLOAT
            };
            let fg = if is_sel {
                theme::BRAND
            } else {
                theme::TEXT_PRIMARY
            };
            let label = truncate_display_width(cand, item_w);
            let pad = item_w.saturating_sub(label.width());
            lines.push(Line::from(vec![
                Span::styled("   ", Style::default().bg(theme::BG_ELEVATED)),
                Span::styled(if is_sel { "▸ " } else { "  " }, Style::default().fg(fg).bg(bg)),
                Span::styled(label, Style::default().fg(fg).bg(bg)),
                Span::styled(" ".repeat(pad), Style::default().bg(bg)),
            ]));
        }
    }

    lines.push(Line::from(""));
    // Session Name label
    lines.push(Line::from(Span::styled(
        "Session Name (optional):",
        Style::default()
            .fg(if name_active {
                theme::BRAND
            } else {
                theme::TEXT_MUTED
            })
            .add_modifier(if name_active {
                Modifier::BOLD
            } else {
                Modifier::empty()
            }),
    )));
    let name_row_y = inner.y.saturating_add(lines.len() as u16);
    lines.push(Line::from(vec![
        Span::styled(
            if name_active { " > " } else { "   " },
            theme::bold_fg(theme::BRAND),
        ),
        Span::styled(
            vis_name,
            Style::default()
                .fg(if state.new_session_input.text.is_empty() && !name_active {
                    theme::TEXT_DIM
                } else if name_active {
                    theme::TEXT_BRIGHT
                } else {
                    theme::TEXT_PRIMARY
                })
                .bg(if name_active {
                    theme::BG_INPUT
                } else {
                    theme::BG_ELEVATED
                }),
        ),
    ]));

    if let Some(ref err) = state.new_session_error {
        lines.push(Line::from(Span::styled(
            truncate_display_width(&format!(" ! {err}"), inner.width as usize),
            Style::default().fg(theme::RED).add_modifier(Modifier::BOLD),
        )));
    }

    lines.push(Line::from(Span::styled(
        truncate_display_width(
            " Tab complete dir · ↑↓ pick · Shift+Tab switch field · Enter create · Esc cancel",
            inner.width as usize,
        ),
        Style::default().fg(theme::TEXT_DIM),
    )));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(theme::BG_ELEVATED)),
        inner,
    );

    if input_avail > 0 {
        let (cy, off) = if wd_active {
            (wd_row_y, wd_cursor_off)
        } else {
            (name_row_y, name_cursor_off)
        };
        if cy < inner.bottom() {
            let cx = inner
                .x
                .saturating_add(3 + off as u16)
                .min(inner.right().saturating_sub(1));
            frame.set_cursor_position((cx, cy));
        }
    }
}

fn render_v_gutter(
    buf: &mut Buffer,
    area: Rect,
    div_x: u16,
    left_bg: ratatui::style::Color,
    right_bg: ratatui::style::Color,
    dragging: bool,
    adjacent_focused: bool,
) {
    let fg = if dragging {
        theme::BORDER_DRAG
    } else if adjacent_focused {
        theme::BORDER_ACTIVE
    } else {
        theme::BORDER_HAIR
    };
    let line_sym = if dragging { "┃" } else { "│" };
    for y in area.y..area.bottom() {
        for x in area.x..area.right() {
            if let Some(cell) = buf.cell_mut((x, y)) {
                if x == div_x {
                    cell.set_symbol(line_sym)
                        .set_style(Style::default().fg(fg).bg(left_bg));
                } else if x < div_x {
                    cell.set_symbol(" ").set_style(Style::default().bg(left_bg));
                } else {
                    cell.set_symbol(" ").set_style(Style::default().bg(right_bg));
                }
            }
        }
    }
}

fn render_h_hairline(buf: &mut Buffer, area: Rect, bg: ratatui::style::Color) {
    let style = Style::default().fg(theme::BORDER_HAIR).bg(bg);
    for x in area.x..area.right() {
        if let Some(cell) = buf.cell_mut((x, area.y)) {
            cell.set_symbol("─").set_style(style);
        }
    }
}

fn render_h_split_divider(buf: &mut Buffer, area: Rect, dragging: bool, adjacent_focused: bool) {
    let fg = if dragging {
        theme::BORDER_DRAG
    } else if adjacent_focused {
        theme::BORDER_ACTIVE
    } else {
        theme::BORDER_HAIR
    };
    let sym = if dragging { "━" } else { "─" };
    let style = Style::default().fg(fg).bg(theme::BG_MAIN);
    for x in area.x..area.right() {
        if let Some(cell) = buf.cell_mut((x, area.y)) {
            cell.set_symbol(sym).set_style(style);
        }
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let v = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(v[1])[1]
}

fn format_k(tokens: u64) -> String {
    if tokens >= 1_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else {
        tokens.to_string()
    }
}

fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    let max_width = max_width.max(8);
    let mut out = Vec::new();
    for raw_line in text.split('\n') {
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut cur_w = 0usize;
        for ch in raw_line.chars() {
            let cw = ch.width().unwrap_or(0);
            if cur_w + cw > max_width && !current.is_empty() {
                out.push(std::mem::take(&mut current));
                cur_w = 0;
            }
            current.push(ch);
            cur_w += cw;
        }
        out.push(current);
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_text_handles_cjk_widths() {
        let lines = wrap_text("中文宽度测试abcdefgh", 8);
        assert!(lines.len() >= 2);
        for l in &lines {
            assert!(l.width() <= 8, "line `{l}` exceeded width 8");
        }
    }

    #[test]
    fn horizontal_input_window_keeps_cursor_and_trailing_text_visible() {
        let mut input = TextInput::default();
        for ch in "0123456789abcdefghij".chars() {
            input.insert_char(ch);
        }
        // At EOL with avail=10 and reserve_cursor=true, cursor fits inside 0..9
        let (vis_end, cx_end) = horizontal_input_window(&input, 10, true);
        assert!(vis_end.width() <= 9);
        assert!(cx_end < 10);

        // At Home, trailing text is still visible (never empty)
        input.move_home();
        let (vis_home, cx_home) = horizontal_input_window(&input, 10, true);
        assert_eq!(cx_home, 0);
        assert!(!vis_home.is_empty());
        assert!(vis_home.starts_with("0123"));
    }

    #[test]
    fn layout_multiline_input_wraps_cjk_and_tracks_cursor() {
        let mut input = TextInput::default();
        input.insert_pasted_multiline("中文测试12\n第二行");
        let (rows, cr, cc) = layout_multiline_input(&input, 8, true);
        // Line 1 ("中文测试12", width 10) wraps into "中文测试" (8) + "12" (2); line 2 is "第二行" (6)
        assert_eq!(rows, vec!["中文测试", "12", "第二行"]);
        assert_eq!(cr, 2);
        assert_eq!(cc, 6);

        // Full-width row at cursor end wraps cursor cleanly to next visual row col 0 when reserve_cursor=true
        let mut exact = TextInput::default();
        for ch in "01234567".chars() {
            exact.insert_char(ch);
        }
        let (rows2, cr2, cc2) = layout_multiline_input(&exact, 8, true);
        assert_eq!(rows2, vec!["01234567", ""]);
        assert_eq!(cr2, 1);
        assert_eq!(cc2, 0);
    }

    #[test]
    fn is_stacked_split_matches_narrow_board_inbox_and_preserves_80x24_tree_invariant() {
        let mut state = AppState::new();
        state.tab = ActiveTab::BoardInbox;

        // Narrow terminal with tree hidden (<56 cols, >=18 rows) uses stacked vertical split.
        state.show_tree = false;
        let narrow = Rect::new(0, 0, 50, 24);
        assert!(is_stacked_split(narrow, &state));
        let geom = compute_layout_geometry(narrow, &state);
        assert!(geom.vis.right_pane);
        assert!(geom.split_divider_y.is_some());
        assert!(geom.split_divider_x.is_none());

        // 80x24 with tree open must keep `right_pane == false` so the `Ctrl+B` hint renders.
        state.show_tree = true;
        let mid = Rect::new(0, 0, 80, 24);
        let vis_mid = layout_visibility(mid, &state);
        assert!(vis_mid.tree);
        assert!(!vis_mid.right_pane);
        assert!(!is_stacked_split(mid, &state));
    }
}
