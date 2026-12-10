//! UI state model for `better-tui` (Direction A: Lunar Surface).

use crate::media::{AttachedImage, InlineImageMeta};
use crate::sessions::SessionRegistry;
use crate::transcript::sanitize_single_line;
use better_session::{
    CompletionItem, CompletionTrigger, CompletionTriggerKind, SessionInfo, SlashCommandEntry,
    detect_completion_trigger,
};
use better_ui::commands::{
    FrontendSurface, commands_for_surface, global_commands_for_surface,
};
use image::DynamicImage;
use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

fn tui_all_slash_commands() -> &'static [SlashCommandEntry] {
    static CACHE: OnceLock<Vec<SlashCommandEntry>> = OnceLock::new();
    CACHE.get_or_init(|| commands_for_surface(FrontendSurface::Tui))
}

fn tui_global_slash_commands() -> &'static [SlashCommandEntry] {
    static CACHE: OnceLock<Vec<SlashCommandEntry>> = OnceLock::new();
    CACHE.get_or_init(|| global_commands_for_surface(FrontendSurface::Tui))
}

/// Base workspace input mode active whenever no overlay sits on the overlay stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BaseMode {
    #[default]
    Normal,
    Insert,
}

/// Ordered modal / overlay layers stacked above the base workspace (`Normal` / `Insert`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayKind {
    FloatingPty,
    ImagePreview,
    Help,
    NewSession,
    OpenSession,
    RenameSession,
    ConfirmQuit,
    ConfirmCloseSession,
    AttentionList,
    ProviderPicker,
    AutonomyManager,
}

/// Unified interaction policy declared by the active top-most layer (single source of truth
/// shared across global keyboard shortcuts, mouse hit-testing, paste routing, and user-typing
/// detection).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPolicy {
    /// Whether global `Ctrl+\` may open or toggle the floating PTY from this layer.
    pub allow_global_pty_toggle: bool,
    /// Whether global `Ctrl+Q` may open or confirm quit from this layer.
    pub allow_global_quit: bool,
    /// Whether workspace shortcuts (`Ctrl+O`, `Ctrl+B`, `Ctrl+V`) are active in this layer.
    pub allow_workspace_shortcuts: bool,
    /// Whether this layer blocks mouse interaction with the underlying workspace.
    pub captures_mouse: bool,
    /// Whether bracketed paste events are routed to this layer (`false` drops paste).
    pub accepts_paste: bool,
    /// Whether this layer unconditionally counts as active session interaction for `/loop` pause.
    pub counts_as_modal_interaction: bool,
}

impl OverlayKind {
    pub const fn policy(self) -> LayerPolicy {
        match self {
            Self::FloatingPty => LayerPolicy {
                allow_global_pty_toggle: true,
                allow_global_quit: false,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: true,
                counts_as_modal_interaction: false,
            },
            Self::ImagePreview => LayerPolicy {
                allow_global_pty_toggle: true,
                allow_global_quit: true,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: false,
                counts_as_modal_interaction: false,
            },
            Self::NewSession => LayerPolicy {
                allow_global_pty_toggle: false,
                allow_global_quit: true,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: true,
                counts_as_modal_interaction: false,
            },
            Self::OpenSession | Self::RenameSession => LayerPolicy {
                allow_global_pty_toggle: false,
                allow_global_quit: true,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: true,
                counts_as_modal_interaction: true,
            },
            Self::ConfirmQuit
            | Self::ConfirmCloseSession
            | Self::ProviderPicker
            | Self::AutonomyManager => LayerPolicy {
                allow_global_pty_toggle: false,
                allow_global_quit: true,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: false,
                counts_as_modal_interaction: true,
            },
            Self::Help | Self::AttentionList => LayerPolicy {
                allow_global_pty_toggle: false,
                allow_global_quit: true,
                allow_workspace_shortcuts: false,
                captures_mouse: true,
                accepts_paste: false,
                counts_as_modal_interaction: false,
            },
        }
    }
}

impl BaseMode {
    pub const fn policy(self) -> LayerPolicy {
        LayerPolicy {
            allow_global_pty_toggle: true,
            allow_global_quit: true,
            allow_workspace_shortcuts: true,
            captures_mouse: false,
            accepts_paste: true,
            counts_as_modal_interaction: false,
        }
    }
}

/// Severity level for statusline toast notifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ToastLevel {
    Info,
    Warn,
    Error,
}

impl ToastLevel {
    pub fn default_ttl(self) -> Duration {
        match self {
            ToastLevel::Info => Duration::from_secs(4),
            ToastLevel::Warn => Duration::from_secs(6),
            ToastLevel::Error => Duration::from_secs(8),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToastEntry {
    pub level: ToastLevel,
    pub message: String,
    pub expires_at: Instant,
}

/// Time-expiring, severity-prioritized toast queue for the statusline.
#[derive(Debug, Clone, Default)]
pub struct ToastQueue {
    entries: VecDeque<ToastEntry>,
}

impl ToastQueue {
    pub fn push(&mut self, level: ToastLevel, message: impl Into<String>) {
        self.push_with_ttl(level, message, level.default_ttl());
    }

    pub fn push_with_ttl(&mut self, level: ToastLevel, message: impl Into<String>, ttl: Duration) {
        let msg = sanitize_single_line(&message.into());
        if msg.is_empty() {
            return;
        }
        let now = Instant::now();
        self.expire_at(now);
        self.entries.push_back(ToastEntry {
            level,
            message: msg,
            expires_at: now + ttl,
        });
        while self.entries.len() > 8 {
            self.entries.pop_front();
        }
    }

    pub fn expire_at(&mut self, now: Instant) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.expires_at > now);
        self.entries.len() != before
    }

    pub fn expire_now(&mut self) -> bool {
        self.expire_at(Instant::now())
    }

    /// Return the earliest expiration timestamp among currently queued toasts, if any.
    pub fn next_expiry(&self) -> Option<Instant> {
        self.entries.iter().map(|e| e.expires_at).min()
    }

    /// Return the active unexpired toast: any unexpired `Error` takes priority (newest `Error`
    /// wins); otherwise the most recent unexpired `Warn`/`Info` toast is shown so fresh user
    /// actions are never hidden behind a stale warning.
    pub fn active(&self) -> Option<&ToastEntry> {
        let now = Instant::now();
        if let Some(err) = self
            .entries
            .iter()
            .rev()
            .find(|e| e.expires_at > now && e.level == ToastLevel::Error)
        {
            return Some(err);
        }
        self.entries.iter().rev().find(|e| e.expires_at > now)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Shared prompt input history backed by `~/.better/history.txt` (compatible with inline REPL).
#[derive(Debug, Clone, Default)]
pub struct InputHistory {
    entries: Vec<String>,
    cursor: Option<usize>,
    draft_backup: String,
    path: Option<PathBuf>,
    writer_tx: Option<tokio::sync::mpsc::UnboundedSender<(PathBuf, String)>>,
}

impl InputHistory {
    pub fn load_from(path: PathBuf) -> Self {
        let entries = load_history_file(&path);
        Self {
            entries,
            cursor: None,
            draft_backup: String::new(),
            path: Some(path),
            writer_tx: None,
        }
    }

    pub fn from_loaded(path: PathBuf, entries: Vec<String>) -> Self {
        Self {
            entries,
            cursor: None,
            draft_backup: String::new(),
            path: Some(path),
            writer_tx: None,
        }
    }

    /// Attach a single serialized background writer task so rapid prompt submissions persist to
    /// `~/.better/history.txt` strictly in FIFO order under an advisory file lock.
    pub fn attach_writer(&mut self) -> tokio::task::JoinHandle<()> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(PathBuf, String)>();
        self.writer_tx = Some(tx);
        tokio::spawn(async move {
            while let Some((path, entry)) = rx.recv().await {
                let _ = tokio::task::spawn_blocking(move || {
                    append_history_file(&path, &entry);
                })
                .await;
            }
        })
    }

    /// Close the background writer channel so `run_tui` can await final flush before exit.
    pub fn close_writer(&mut self) {
        self.writer_tx = None;
    }

    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    pub fn reset_cursor(&mut self) {
        self.cursor = None;
        self.draft_backup.clear();
    }

    /// Record `entry` in memory and return `(path, trimmed)` when persistence is needed.
    pub fn push_in_memory(&mut self, entry: &str) -> Option<(PathBuf, String)> {
        let trimmed = entry.trim();
        self.reset_cursor();
        if trimmed.is_empty() {
            return None;
        }
        if self.entries.last().is_some_and(|last| last == trimmed) {
            return None;
        }
        self.entries.push(trimmed.to_string());
        if self.entries.len() > better_session::history::MAX_HISTORY_ENTRIES {
            let drain = self.entries.len() - better_session::history::MAX_HISTORY_ENTRIES;
            self.entries.drain(0..drain);
        }
        self.path.as_ref().map(|p| (p.clone(), trimmed.to_string()))
    }

    /// Record `entry` in memory and enqueue serialized asynchronous persistence when a writer is
    /// attached (falling back to a locked `spawn_blocking` write in headless unit tests).
    pub fn push_async(&mut self, entry: &str) {
        if let Some((path, trimmed)) = self.push_in_memory(entry) {
            if let Some(ref tx) = self.writer_tx {
                let _ = tx.send((path, trimmed));
            } else {
                tokio::task::spawn_blocking(move || {
                    append_history_file(&path, &trimmed);
                });
            }
        }
    }

    pub fn push(&mut self, entry: &str) {
        if let Some((path, trimmed)) = self.push_in_memory(entry) {
            append_history_file(&path, &trimmed);
        }
    }

    /// Move backward to an older history entry; returns replacement text if moved.
    pub fn navigate_prev(&mut self, current_text: &str) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let next_idx = match self.cursor {
            None => {
                self.draft_backup = current_text.to_string();
                self.entries.len() - 1
            }
            Some(0) => 0,
            Some(i) => i - 1,
        };
        self.cursor = Some(next_idx);
        Some(self.entries[next_idx].clone())
    }

    /// Move forward to a newer history entry or restore the backed-up draft.
    pub fn navigate_next(&mut self) -> Option<String> {
        let idx = self.cursor?;
        if idx + 1 < self.entries.len() {
            let next_idx = idx + 1;
            self.cursor = Some(next_idx);
            Some(self.entries[next_idx].clone())
        } else {
            self.cursor = None;
            Some(std::mem::take(&mut self.draft_backup))
        }
    }
}

pub(crate) fn load_history_file(path: &Path) -> Vec<String> {
    better_session::load_history_file(path)
}

pub(crate) fn append_history_file(path: &Path, entry: &str) {
    better_session::append_history_file(path, entry);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FocusArea {
    Tree,
    LeftPane,
    RightPane,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActiveTab {
    Workspace,
    BoardInbox,
}

/// Effective rendered visibility of collapsible panels at the current terminal size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutVisibility {
    pub tree: bool,
    pub right_pane: bool,
}

/// Logical target rendered inside a split pane or addressed by the composer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaneTarget {
    Lead {
        session_idx: usize,
    },
    Subagent {
        session_idx: usize,
        agent_id: String,
    },
    ExternalPeer {
        session_id: String,
    },
}

/// Flattened row displayed in the collapsible left sidebar tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeEntry {
    /// A live session (represents its Lead agent; subagents nest beneath when expanded).
    SessionHeader {
        session_idx: usize,
    },
    Subagent {
        session_idx: usize,
        agent_id: String,
    },
    /// Global workspace view: Task Board following `active_session_idx` (or shared `--team`).
    Tasks,
    /// Global workspace view: Mailbox & IPC Inbox following `active_session_idx` (or shared `--team`).
    Inbox,
    ExternalPeer {
        session_id: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScrollAnchor {
    /// Tail-following transcript pane (`offset == 0` stays glued to bottom).
    #[default]
    Bottom,
    /// Top-anchored list/modal pane (`offset == 0` starts at row 0).
    Top,
}

#[derive(Debug, Clone)]
pub struct PaneScroll {
    pub anchor: ScrollAnchor,
    /// Anchor-relative offset (`0` = bottom for `Bottom` anchor, `0` = top for `Top` anchor).
    pub offset: usize,
    /// Last rendered `max_scroll` so visual `scroll_up`/`scroll_down`/`jump_top`/`jump_bottom` clamp cleanly.
    pub last_max_scroll: Cell<usize>,
    /// For `Bottom`-anchored panes: when the user scrolls up (`offset > 0`), pins the top row so
    /// incoming streaming lines do not shift content out from under the reader.
    pinned_top: Cell<Option<usize>>,
}

impl Default for PaneScroll {
    fn default() -> Self {
        Self::bottom()
    }
}

impl PaneScroll {
    pub fn bottom() -> Self {
        Self {
            anchor: ScrollAnchor::Bottom,
            offset: 0,
            last_max_scroll: Cell::new(0),
            pinned_top: Cell::new(None),
        }
    }

    pub fn top() -> Self {
        Self {
            anchor: ScrollAnchor::Top,
            offset: 0,
            last_max_scroll: Cell::new(0),
            pinned_top: Cell::new(None),
        }
    }

    pub fn record_max_scroll(&self, max_scroll: usize) {
        self.last_max_scroll.set(max_scroll);
    }

    /// Record `max_scroll` and return the 0-based `top_row` index to pass to `.skip(top_row)`.
    pub fn clamped_top_row(&self, max_scroll: usize) -> usize {
        let prev_max = self.last_max_scroll.replace(max_scroll);
        match self.anchor {
            ScrollAnchor::Bottom => {
                if self.offset == 0 {
                    self.pinned_top.set(None);
                    return max_scroll;
                }
                if let Some(pinned) = self.pinned_top.get() {
                    let clamped = pinned.min(max_scroll);
                    self.pinned_top.set(Some(clamped));
                    clamped
                } else {
                    let base = if prev_max > 0 { prev_max } else { max_scroll };
                    let derived = base.saturating_sub(self.offset.min(base)).min(max_scroll);
                    self.pinned_top.set(Some(derived));
                    derived
                }
            }
            ScrollAnchor::Top => self
                .pinned_top
                .get()
                .unwrap_or(self.offset)
                .min(max_scroll),
        }
    }

    /// For `Top`-anchored selectable lists: clamp viewport so `[sel_start, sel_end)` stays visible
    /// when `follow == true`, persisting the effective top row in `pinned_top`.
    pub fn clamped_top_row_for_selection(
        &self,
        sel_start: usize,
        sel_end: usize,
        view_h: usize,
        max_scroll: usize,
        follow: bool,
    ) -> usize {
        self.last_max_scroll.set(max_scroll);
        let mut top = self
            .pinned_top
            .get()
            .unwrap_or(self.offset)
            .min(max_scroll);
        if follow && view_h > 0 {
            if sel_start < top {
                top = sel_start;
            } else if sel_end > top + view_h {
                top = sel_end.saturating_sub(view_h);
            }
            top = top.min(max_scroll);
        }
        self.pinned_top.set(Some(top));
        top
    }

    /// Scroll viewport visually UP (toward earlier/top lines).
    pub fn scroll_up(&mut self, delta: usize) {
        let limit = self.last_max_scroll.get();
        match self.anchor {
            ScrollAnchor::Bottom => {
                let cur_top = self
                    .pinned_top
                    .get()
                    .map(|p| p.min(limit))
                    .unwrap_or_else(|| limit.saturating_sub(self.offset.min(limit)));
                let new_top = cur_top.saturating_sub(delta);
                let new_offset = limit.saturating_sub(new_top);
                self.offset = new_offset;
                self.pinned_top
                    .set(if new_offset == 0 { None } else { Some(new_top) });
            }
            ScrollAnchor::Top => {
                let cur = self.pinned_top.get().unwrap_or(self.offset).min(limit);
                let next = cur.saturating_sub(delta);
                self.offset = next;
                self.pinned_top.set(Some(next));
            }
        }
    }

    /// Scroll viewport visually DOWN (toward later/bottom lines).
    pub fn scroll_down(&mut self, delta: usize) {
        let limit = self.last_max_scroll.get();
        match self.anchor {
            ScrollAnchor::Bottom => {
                let cur_top = self
                    .pinned_top
                    .get()
                    .map(|p| p.min(limit))
                    .unwrap_or_else(|| limit.saturating_sub(self.offset.min(limit)));
                let new_top = cur_top.saturating_add(delta).min(limit);
                let new_offset = limit.saturating_sub(new_top);
                self.offset = new_offset;
                self.pinned_top
                    .set(if new_offset == 0 { None } else { Some(new_top) });
            }
            ScrollAnchor::Top => {
                let cur = self.pinned_top.get().unwrap_or(self.offset).min(limit);
                let next = cur.saturating_add(delta).min(limit);
                self.offset = next;
                self.pinned_top.set(Some(next));
            }
        }
    }

    /// Return `true` when this bottom-anchored pane is showing its latest (bottom) content
    /// (either `offset == 0`, the entire transcript fits, or a fold/resize clamped `pinned_top`
    /// onto `last_max_scroll`).
    pub fn is_at_bottom(&self) -> bool {
        let max_s = self.last_max_scroll.get();
        self.offset == 0
            || max_s == 0
            || self.pinned_top.get().is_some_and(|p| p >= max_s)
    }

    /// Jump visually to the very bottom (tail-follow for `Bottom` panes).
    pub fn jump_bottom(&mut self) {
        match self.anchor {
            ScrollAnchor::Bottom => {
                self.offset = 0;
                self.pinned_top.set(None);
            }
            ScrollAnchor::Top => {
                let limit = self.last_max_scroll.get();
                self.offset = limit;
                self.pinned_top.set(Some(limit));
            }
        }
    }

    /// Jump visually to the very top (row 0).
    pub fn jump_top(&mut self) {
        match self.anchor {
            ScrollAnchor::Bottom => {
                let limit = self.last_max_scroll.get();
                self.offset = limit;
                self.pinned_top.set(if limit == 0 { None } else { Some(0) });
            }
            ScrollAnchor::Top => {
                self.offset = 0;
                self.pinned_top.set(Some(0));
            }
        }
    }
}

/// Exact rendered hitboxes recorded during `render_app` and read by mouse handlers so
/// click targets never rely on hardcoded cross-file layout spacing guesses.
#[derive(Debug, Clone, Default)]
pub struct FrameLayoutCache {
    /// Maps each visible row index inside `tree_list_rect` to its `TreeEntry` index (or `None` for headers/blanks).
    pub tree_row_map: Vec<Option<usize>>,
    /// Exact rendered `[start_x, end_x)` columns for `[Workspace, BoardInbox]` bufferline tabs.
    pub tab_x_ranges: [(u16, u16); 2],
    /// Outer rect of the open `@` / `/` completion popup, if rendered on this frame.
    pub completion_rect: Option<ratatui::layout::Rect>,
    /// Candidate list inner rect of the completion popup, if rendered on this frame.
    pub completion_list_rect: Option<ratatui::layout::Rect>,
    /// First visible candidate index (`start`) inside `completion_list_rect`.
    pub completion_scroll_top: usize,
    /// Outer rect of the floating completion attention notification banner, if rendered.
    pub attention_banner_rect: Option<ratatui::layout::Rect>,
    /// Hitbox of the `[×]` dismiss button inside the floating attention banner, if rendered.
    pub attention_banner_dismiss_rect: Option<ratatui::layout::Rect>,
    /// Session index targeted when clicking/dismissing the floating attention notification banner.
    pub attention_banner_session_idx: Option<usize>,
    /// Number of active completion alerts represented by the rendered banner.
    pub attention_banner_alert_count: usize,
    /// Outer rect of the visible LunarVim `which-key` popup, if rendered on this frame.
    pub which_key_rect: Option<ratatui::layout::Rect>,
}

impl FrameLayoutCache {
    pub fn clear_attention_banner(&mut self) {
        self.attention_banner_rect = None;
        self.attention_banner_dismiss_rect = None;
        self.attention_banner_session_idx = None;
        self.attention_banner_alert_count = 0;
    }

    /// Clear all ephemeral overlay hitboxes (completion popup, `which-key` popup, attention banner).
    pub fn invalidate_overlays(&mut self) {
        self.completion_rect = None;
        self.completion_list_rect = None;
        self.completion_scroll_top = 0;
        self.which_key_rect = None;
        self.clear_attention_banner();
    }

    /// Clear all cached layout geometry hitboxes (sidebar rows, tab ranges, and overlays).
    pub fn invalidate_layout(&mut self) {
        self.tree_row_map.clear();
        self.tab_x_ranges = [(0, 0); 2];
        self.invalidate_overlays();
    }
}

/// UTF-8 character-safe composer buffer that rejects raw control characters and supports
/// optional multiline editing (`insert_newline`, `insert_pasted_multiline`, `move_up`/`move_down`).
#[derive(Debug, Clone, Default)]
pub struct TextInput {
    pub text: String,
    /// Cursor position in scalar `char` indices (`0..=text.chars().count()`).
    pub cursor: usize,
}

fn sanitize_preserving_newlines(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    normalized
        .split('\n')
        .map(sanitize_single_line)
        .collect::<Vec<_>>()
        .join("\n")
}

impl TextInput {
    pub fn insert_char(&mut self, c: char) {
        if c.is_control() {
            return;
        }
        let byte_idx = self.byte_index(self.cursor);
        self.text.insert(byte_idx, c);
        self.cursor += 1;
    }

    /// Insert a literal newline (`\n`) at the current cursor position.
    pub fn insert_newline(&mut self) {
        let byte_idx = self.byte_index(self.cursor);
        self.text.insert(byte_idx, '\n');
        self.cursor += 1;
    }

    /// Insert clipboard paste safely (strips ANSI escapes & control chars, flattens newlines).
    pub fn insert_pasted(&mut self, raw: &str) {
        let clean = sanitize_single_line(raw);
        for c in clean.chars() {
            self.insert_char(c);
        }
    }

    /// Insert clipboard paste safely while preserving line breaks (strips ANSI escapes & controls).
    pub fn insert_pasted_multiline(&mut self, raw: &str) {
        let clean = sanitize_preserving_newlines(raw);
        if clean.is_empty() {
            return;
        }
        let byte_idx = self.byte_index(self.cursor);
        self.text.insert_str(byte_idx, &clean);
        self.cursor += clean.chars().count();
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let start = self.byte_index(self.cursor - 1);
        let end = self.byte_index(self.cursor);
        self.text.replace_range(start..end, "");
        self.cursor -= 1;
    }

    pub fn delete(&mut self) {
        let len = self.char_len();
        if self.cursor >= len {
            return;
        }
        let start = self.byte_index(self.cursor);
        let end = self.byte_index(self.cursor + 1);
        self.text.replace_range(start..end, "");
    }

    pub fn move_left(&mut self) {
        self.cursor = self.cursor.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        let len = self.char_len();
        if self.cursor < len {
            self.cursor += 1;
        }
    }

    /// Move cursor to the start of the current logical line.
    pub fn move_home(&mut self) {
        let cur_byte = self.byte_index(self.cursor);
        let line_start = self.text[..cur_byte]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        self.cursor = self.text[..line_start].chars().count();
    }

    /// Move cursor to the end of the current logical line.
    pub fn move_end(&mut self) {
        let cur_byte = self.byte_index(self.cursor);
        let line_end = self.text[cur_byte..]
            .find('\n')
            .map(|rel| cur_byte + rel)
            .unwrap_or(self.text.len());
        self.cursor = self.text[..line_end].chars().count();
    }

    /// Move cursor up one logical line, preserving display column across CJK/ASCII text.
    pub fn move_up(&mut self) -> bool {
        let cur_byte = self.byte_index(self.cursor);
        let before = &self.text[..cur_byte];
        let cur_line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
        if cur_line_start == 0 {
            return false;
        }
        let target_col = self.text[cur_line_start..cur_byte].width();
        let prev_line_end = cur_line_start - 1;
        let prev_line_start = self.text[..prev_line_end]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        let prev_line = &self.text[prev_line_start..prev_line_end];
        let mut w = 0usize;
        let mut col_chars = 0usize;
        for ch in prev_line.chars() {
            let cw = ch.width().unwrap_or(0);
            if w + cw > target_col {
                break;
            }
            w += cw;
            col_chars += 1;
        }
        self.cursor = self.text[..prev_line_start].chars().count() + col_chars;
        true
    }

    /// Move cursor down one logical line, preserving display column across CJK/ASCII text.
    pub fn move_down(&mut self) -> bool {
        let cur_byte = self.byte_index(self.cursor);
        let before = &self.text[..cur_byte];
        let cur_line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let Some(rel_nl) = self.text[cur_byte..].find('\n') else {
            return false;
        };
        let target_col = self.text[cur_line_start..cur_byte].width();
        let next_line_start = cur_byte + rel_nl + 1;
        let next_line_end = self.text[next_line_start..]
            .find('\n')
            .map(|rel| next_line_start + rel)
            .unwrap_or(self.text.len());
        let next_line = &self.text[next_line_start..next_line_end];
        let mut w = 0usize;
        let mut col_chars = 0usize;
        for ch in next_line.chars() {
            let cw = ch.width().unwrap_or(0);
            if w + cw > target_col {
                break;
            }
            w += cw;
            col_chars += 1;
        }
        self.cursor = self.text[..next_line_start].chars().count() + col_chars;
        true
    }

    pub fn line_count(&self) -> usize {
        self.text.split('\n').count()
    }

    pub fn is_on_first_line(&self) -> bool {
        let cur_byte = self.byte_index(self.cursor);
        !self.text[..cur_byte].contains('\n')
    }

    pub fn is_on_last_line(&self) -> bool {
        let cur_byte = self.byte_index(self.cursor);
        !self.text[cur_byte..].contains('\n')
    }

    pub fn set_text_end(&mut self, text: String) {
        let clean = sanitize_preserving_newlines(&text);
        self.cursor = clean.chars().count();
        self.text = clean;
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
    }

    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    pub fn before_cursor(&self) -> &str {
        let idx = self.byte_index(self.cursor);
        &self.text[..idx]
    }

    pub fn after_cursor(&self) -> &str {
        let idx = self.byte_index(self.cursor);
        &self.text[idx..]
    }

    pub fn cursor_byte_index(&self) -> usize {
        self.byte_index(self.cursor)
    }

    pub fn replace_with_byte_cursor(&mut self, new_text: String, new_cursor_byte: usize) {
        let mut clamped = new_cursor_byte.min(new_text.len());
        while clamped > 0 && !new_text.is_char_boundary(clamped) {
            clamped -= 1;
        }
        let clean_prefix = sanitize_preserving_newlines(&new_text[..clamped]);
        let clean_suffix = sanitize_preserving_newlines(&new_text[clamped..]);
        self.cursor = clean_prefix.chars().count();
        self.text = format!("{clean_prefix}{clean_suffix}");
    }

    fn byte_index(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(i, _)| i)
            .unwrap_or(self.text.len())
    }
}

/// Popup completion state anchored above the TUI composer (`@` files & `/` skills/commands).
#[derive(Debug, Clone, Default)]
pub struct CompletionPopupState {
    pub trigger: Option<CompletionTrigger>,
    pub items: Vec<CompletionItem>,
    pub selected: usize,
    pub scroll: Cell<usize>,
    pub dismissed_at: Option<(usize, CompletionTriggerKind)>,
}

impl CompletionPopupState {
    pub fn is_open(&self) -> bool {
        self.trigger.is_some() && !self.items.is_empty()
    }

    pub fn clear(&mut self) {
        self.trigger = None;
        self.items.clear();
        self.selected = 0;
        self.scroll.set(0);
        self.dismissed_at = None;
    }

    pub fn dismiss(&mut self) {
        if let Some(ref trig) = self.trigger {
            self.dismissed_at = Some((trig.start_byte, trig.kind));
        }
        self.trigger = None;
        self.items.clear();
        self.selected = 0;
        self.scroll.set(0);
    }

    pub fn reset_dismissal(&mut self) {
        self.dismissed_at = None;
    }

    pub fn select_next(&mut self) {
        if !self.items.is_empty() {
            self.selected = (self.selected + 1) % self.items.len();
        }
    }

    pub fn select_prev(&mut self) {
        if !self.items.is_empty() {
            let cur = self.selected.min(self.items.len() - 1);
            self.selected = if cur == 0 {
                self.items.len() - 1
            } else {
                cur - 1
            };
        }
    }

    pub fn selected_item(&self) -> Option<&CompletionItem> {
        self.items.get(self.selected)
    }

    /// Compute and persist the scrolled visible `[start, end)` window keeping `selected` in view.
    pub fn visible_window(&self, max_visible: usize) -> (usize, usize) {
        let total = self.items.len();
        if total == 0 || max_visible == 0 {
            self.scroll.set(0);
            return (0, 0);
        }
        let sel = self.selected.min(total - 1);
        let mut start = self.scroll.get();
        if sel < start {
            start = sel;
        } else if sel >= start + max_visible {
            start = sel + 1 - max_visible;
        }
        let max_start = total.saturating_sub(max_visible);
        start = start.min(max_start);
        self.scroll.set(start);
        let end = (start + max_visible).min(total);
        (start, end)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplitLayout {
    /// Side-by-side left / right split (`v` / `Ctrl+w v`).
    #[default]
    SideBySide,
    /// Stacked top / bottom split (`s` / `Ctrl+w s`).
    Stacked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DragTarget {
    TreeDivider,
    SplitDivider,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingPrefix {
    LeaderSpace,
    CtrlW,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NewSessionField {
    Workdir,
    Name,
}

/// Resolve a user-typed working directory path (supporting `~`, `~/...`, absolute, and relative paths).
pub fn resolve_workdir_path(raw: &str, base_dir: &Path) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return base_dir.to_path_buf();
    }
    let home_dir = std::env::var_os("HOME").filter(|h| !h.is_empty());
    if trimmed == "~" {
        if let Some(home) = home_dir {
            return PathBuf::from(home);
        }
        return base_dir.to_path_buf();
    }
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Some(home) = home_dir
    {
        let rel = rest.trim_start_matches('/');
        return if rel.is_empty() {
            PathBuf::from(home)
        } else {
            PathBuf::from(home).join(rel)
        };
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// Maximum directory entries inspected per completion pass to avoid UI stalls in giant folders.
const MAX_DIR_SCAN_ENTRIES: usize = 2_000;

/// List matching directory completion candidates for `raw` relative to `base_dir`.
/// Preserves `~/` prefixes when typed by the user and appends a trailing `/` to every directory.
pub fn complete_directory_paths(raw: &str, base_dir: &Path) -> Vec<String> {
    let trimmed = raw.trim();
    if trimmed == "~" {
        if std::env::var_os("HOME").is_some_and(|h| !h.is_empty()) {
            return vec!["~/".to_string()];
        }
        return Vec::new();
    }

    let (display_prefix, prefix_filter, parent_fs) = if trimmed.is_empty() {
        (String::new(), "", base_dir.to_path_buf())
    } else if trimmed.ends_with('/') {
        (
            trimmed.to_string(),
            "",
            resolve_workdir_path(trimmed, base_dir),
        )
    } else if let Some(slash_idx) = trimmed.rfind('/') {
        let dir_part = &trimmed[..=slash_idx];
        let name_part = &trimmed[slash_idx + 1..];
        (
            dir_part.to_string(),
            name_part,
            resolve_workdir_path(dir_part, base_dir),
        )
    } else {
        (String::new(), trimmed, base_dir.to_path_buf())
    };

    let Ok(rd) = std::fs::read_dir(&parent_fs) else {
        return Vec::new();
    };
    let show_hidden = prefix_filter.starts_with('.');
    let needle_low = prefix_filter.to_ascii_lowercase();
    let mut ranked: Vec<(u8, String, String)> = Vec::new();

    for entry in rd.take(MAX_DIR_SCAN_ENTRIES).flatten() {
        let is_dir = match entry.file_type() {
            Ok(ft) if ft.is_dir() => true,
            Ok(ft) if ft.is_symlink() => entry.path().is_dir(),
            _ => false,
        };
        if !is_dir {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.chars().any(char::is_control) {
            continue;
        }
        if name.starts_with('.') && !show_hidden {
            continue;
        }
        let low = name.to_ascii_lowercase();
        let rank = if needle_low.is_empty() || low.starts_with(&needle_low) {
            0u8
        } else if low.contains(&needle_low) {
            1u8
        } else {
            continue;
        };
        ranked.push((rank, low, name));
    }

    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
    ranked
        .into_iter()
        .take(40)
        .map(|(_, _, name)| format!("{display_prefix}{name}/"))
        .collect()
}

pub struct AppState {
    base_mode: BaseMode,
    overlay_stack: Vec<OverlayKind>,
    pub focus: FocusArea,
    /// Most recently focused stage pane (`LeftPane` or `RightPane`), preserved while browsing `Tree`
    /// so composer targeting and pane actions stay anchored to the stage instead of sidebar hover.
    pub last_stage_focus: FocusArea,
    pub tab: ActiveTab,
    pub show_tree: bool,
    pub tree_width: u16,
    pub split_layout: SplitLayout,
    /// Side-by-side left/right split percentage in Workspace tab (default 50).
    pub h_split_pct: u16,
    /// Stacked top/bottom split percentage in Workspace tab (default 50).
    pub v_split_pct: u16,
    /// Tasks / Inbox split percentage in BoardInbox tab (default 58).
    pub board_split_pct: u16,
    pub pty_width_pct: u16,
    pub pty_height_pct: u16,
    pub drag_target: Option<DragTarget>,
    pub pending_prefix: Option<PendingPrefix>,
    pub which_key: crate::keymap::WhichKeyState,
    pub force_full_redraw: bool,
    pub spinner_tick: usize,
    pub tree_entries: Vec<TreeEntry>,
    pub tree_selected: usize,
    pub frame_cache: RefCell<FrameLayoutCache>,
    pub active_session_idx: usize,
    pub left_pane: PaneTarget,
    pub right_pane: Option<PaneTarget>,
    pub left_scroll: PaneScroll,
    pub right_scroll: PaneScroll,
    pub board_scroll: PaneScroll,
    pub inbox_scroll: PaneScroll,
    pub help_scroll: PaneScroll,
    pub composer: TextInput,
    pub composer_scroll_top: Cell<usize>,
    pub input_history: InputHistory,
    pub completion: CompletionPopupState,
    pub pending_images: Vec<AttachedImage>,
    pub preview_index: usize,
    pub preview_generation: usize,
    pub new_session_field: NewSessionField,
    pub new_session_workdir: TextInput,
    pub new_session_input: TextInput,
    pub new_session_dir_candidates: Vec<String>,
    pub new_session_dir_selected: usize,
    pub new_session_dir_user_navigated: bool,
    pub new_session_dir_gen: u64,
    pub new_session_dir_applied_gen: u64,
    pub new_session_dir_pending_tab_gen: Option<u64>,
    pub new_session_submit_gen: u64,
    pub new_session_base_dir: PathBuf,
    pub new_session_error: Option<String>,
    pub open_session_filter: TextInput,
    pub open_session_entries: Vec<SessionInfo>,
    pub open_session_selected: usize,
    pub open_session_gen: u64,
    pub open_session_applied_gen: u64,
    pub open_session_error: Option<String>,
    pub rename_session_idx: usize,
    pub rename_session_input: TextInput,
    pub rename_session_error: Option<String>,
    pub close_session_idx: usize,
    pub close_session_reasons: Vec<String>,
    pub quit_confirm_reasons: Vec<String>,
    pub attention_list_selected: usize,
    pub provider_picker_selected: usize,
    pub provider_picker_configured_envs: HashSet<String>,
    pub provider_picker_gen: u64,
    pub provider_picker_applied_gen: u64,
    pub autonomy_loop_selected: usize,
    pub autonomy_gen: u64,
    /// When `true`, render full reasoning blocks and full retained tool outputs (`Ctrl+O` toggles).
    pub expand_details: bool,
    pub board_selected: usize,
    pub inbox_selected: usize,
    pub inbox_expanded: bool,
    pub board_follow_selection: Cell<bool>,
    pub inbox_follow_selection: Cell<bool>,
    pub toast_queue: ToastQueue,
    pub status_toast: Option<String>,
    pub seen_subagents: HashSet<(usize, String)>,
    pub should_quit: bool,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            base_mode: BaseMode::Normal,
            overlay_stack: Vec::new(),
            focus: FocusArea::Tree,
            last_stage_focus: FocusArea::LeftPane,
            tab: ActiveTab::Workspace,
            show_tree: true,
            tree_width: 28,
            split_layout: SplitLayout::SideBySide,
            h_split_pct: 50,
            v_split_pct: 50,
            board_split_pct: 58,
            pty_width_pct: 84,
            pty_height_pct: 80,
            drag_target: None,
            pending_prefix: None,
            which_key: crate::keymap::WhichKeyState::default(),
            force_full_redraw: false,
            spinner_tick: 0,
            tree_entries: Vec::new(),
            tree_selected: 0,
            frame_cache: RefCell::new(FrameLayoutCache::default()),
            active_session_idx: 0,
            left_pane: PaneTarget::Lead { session_idx: 0 },
            right_pane: None,
            left_scroll: PaneScroll::bottom(),
            right_scroll: PaneScroll::bottom(),
            board_scroll: PaneScroll::top(),
            inbox_scroll: PaneScroll::top(),
            help_scroll: PaneScroll::top(),
            composer: TextInput::default(),
            composer_scroll_top: Cell::new(0),
            input_history: InputHistory::default(),
            completion: CompletionPopupState::default(),
            pending_images: Vec::new(),
            preview_index: 0,
            preview_generation: 0,
            new_session_field: NewSessionField::Workdir,
            new_session_workdir: TextInput::default(),
            new_session_input: TextInput::default(),
            new_session_dir_candidates: Vec::new(),
            new_session_dir_selected: 0,
            new_session_dir_user_navigated: false,
            new_session_dir_gen: 0,
            new_session_dir_applied_gen: 0,
            new_session_dir_pending_tab_gen: None,
            new_session_submit_gen: 0,
            new_session_base_dir: PathBuf::new(),
            new_session_error: None,
            open_session_filter: TextInput::default(),
            open_session_entries: Vec::new(),
            open_session_selected: 0,
            open_session_gen: 0,
            open_session_applied_gen: 0,
            open_session_error: None,
            rename_session_idx: 0,
            rename_session_input: TextInput::default(),
            rename_session_error: None,
            close_session_idx: 0,
            close_session_reasons: Vec::new(),
            quit_confirm_reasons: Vec::new(),
            attention_list_selected: 0,
            provider_picker_selected: 0,
            provider_picker_configured_envs: HashSet::new(),
            provider_picker_gen: 0,
            provider_picker_applied_gen: 0,
            autonomy_loop_selected: 0,
            autonomy_gen: 0,
            expand_details: false,
            board_selected: 0,
            inbox_selected: 0,
            inbox_expanded: false,
            board_follow_selection: Cell::new(true),
            inbox_follow_selection: Cell::new(true),
            toast_queue: ToastQueue::default(),
            status_toast: None,
            seen_subagents: HashSet::new(),
            should_quit: false,
        }
    }

    pub fn base_mode(&self) -> BaseMode {
        self.base_mode
    }

    pub fn overlay_stack(&self) -> &[OverlayKind] {
        &self.overlay_stack
    }

    pub fn active_overlay(&self) -> Option<OverlayKind> {
        self.overlay_stack.last().copied()
    }

    pub fn has_overlay(&self) -> bool {
        !self.overlay_stack.is_empty()
    }

    pub fn has_overlay_kind(&self, kind: OverlayKind) -> bool {
        self.overlay_stack.contains(&kind)
    }

    /// True when the base workspace is directly active in `Normal` mode (no overlay on top).
    pub fn is_normal_workspace(&self) -> bool {
        self.overlay_stack.is_empty() && self.base_mode == BaseMode::Normal
    }

    /// True when the base workspace is directly active in `Insert` mode (no overlay on top).
    pub fn is_insert_workspace(&self) -> bool {
        self.overlay_stack.is_empty() && self.base_mode == BaseMode::Insert
    }

    /// Unified policy declared by the active top-most layer (overlay top or base workspace).
    pub fn active_layer_policy(&self) -> LayerPolicy {
        match self.active_overlay() {
            Some(overlay) => overlay.policy(),
            None => self.base_mode.policy(),
        }
    }

    /// Whether the user is actively composing or interacting with a session-scoped modal so
    /// background `/loop` schedules defer preemption.
    pub fn is_user_interacting_with_session(&self) -> bool {
        if self
            .overlay_stack
            .iter()
            .any(|o| o.policy().counts_as_modal_interaction)
        {
            return true;
        }
        self.base_mode == BaseMode::Insert
            && (!self.composer.text.is_empty() || !self.pending_images.is_empty())
    }

    /// Switch the base workspace mode (`Normal` / `Insert`), clearing transient workspace popups.
    pub fn set_base_mode(&mut self, mode: BaseMode) {
        self.base_mode = mode;
        self.clear_which_key();
        if mode != BaseMode::Insert {
            self.completion.clear();
        }
        self.frame_cache.borrow_mut().invalidate_overlays();
    }

    /// Pop all active overlays (running exit hooks for each) and switch the base workspace mode.
    pub fn reset_to_base_mode(&mut self, mode: BaseMode) {
        while self.pop_overlay().is_some() {}
        self.set_base_mode(mode);
    }

    /// Push `kind` onto the overlay stack (promoting to top if already present), clearing
    /// transient workspace popups (`which_key`, `completion`, and overlay hitboxes).
    pub fn push_overlay(&mut self, kind: OverlayKind) {
        self.clear_which_key();
        self.completion.clear();
        self.frame_cache.borrow_mut().invalidate_overlays();
        if let Some(pos) = self.overlay_stack.iter().position(|&k| k == kind) {
            self.overlay_stack.remove(pos);
        }
        self.overlay_stack.push(kind);
    }

    /// Pop the top overlay and run its centralized exit cleanup hook.
    pub fn pop_overlay(&mut self) -> Option<OverlayKind> {
        let popped = self.overlay_stack.pop()?;
        self.on_overlay_exit(popped);
        self.frame_cache.borrow_mut().invalidate_overlays();
        Some(popped)
    }

    /// Remove a specific overlay if present anywhere in the stack and run its exit cleanup hook.
    pub fn remove_overlay(&mut self, kind: OverlayKind) -> bool {
        if let Some(pos) = self.overlay_stack.iter().position(|&k| k == kind) {
            self.overlay_stack.remove(pos);
            self.on_overlay_exit(kind);
            self.frame_cache.borrow_mut().invalidate_overlays();
            true
        } else {
            false
        }
    }

    fn on_overlay_exit(&mut self, kind: OverlayKind) {
        match kind {
            OverlayKind::NewSession => {
                self.new_session_input.clear();
                self.new_session_workdir.clear();
                self.new_session_dir_candidates.clear();
                self.new_session_dir_selected = 0;
                self.new_session_dir_user_navigated = false;
                self.new_session_dir_pending_tab_gen = None;
                self.new_session_field = NewSessionField::Workdir;
                self.new_session_dir_gen = self.new_session_dir_gen.wrapping_add(1);
                self.new_session_submit_gen = self.new_session_submit_gen.wrapping_add(1);
                self.new_session_error = None;
            }
            OverlayKind::OpenSession => {
                self.open_session_filter.clear();
                self.open_session_entries.clear();
                self.open_session_selected = 0;
                self.open_session_gen = self.open_session_gen.wrapping_add(1);
                self.open_session_error = None;
            }
            OverlayKind::RenameSession => {
                self.rename_session_input.clear();
                self.rename_session_error = None;
            }
            OverlayKind::ConfirmQuit => {
                self.quit_confirm_reasons.clear();
            }
            OverlayKind::ConfirmCloseSession => {
                self.close_session_reasons.clear();
            }
            OverlayKind::ProviderPicker => {
                self.provider_picker_configured_envs.clear();
                self.provider_picker_gen = self.provider_picker_gen.wrapping_add(1);
            }
            OverlayKind::AutonomyManager => {
                self.autonomy_gen = self.autonomy_gen.wrapping_add(1);
            }
            OverlayKind::FloatingPty
            | OverlayKind::ImagePreview
            | OverlayKind::Help
            | OverlayKind::AttentionList => {}
        }
    }

    pub fn push_toast(&mut self, level: ToastLevel, message: impl Into<String>) {
        self.toast_queue.push(level, message);
        self.sync_status_toast_mirror();
    }

    pub fn toast_info(&mut self, message: impl Into<String>) {
        self.push_toast(ToastLevel::Info, message);
    }

    pub fn toast_warn(&mut self, message: impl Into<String>) {
        self.push_toast(ToastLevel::Warn, message);
    }

    pub fn toast_error(&mut self, message: impl Into<String>) {
        self.push_toast(ToastLevel::Error, message);
    }

    pub fn expire_toasts(&mut self) -> bool {
        self.expire_toasts_at(Instant::now())
    }

    pub fn expire_toasts_at(&mut self, now: Instant) -> bool {
        let changed = self.toast_queue.expire_at(now);
        if changed || (!self.toast_queue.is_empty() && self.toast_queue.active().is_none()) {
            self.sync_status_toast_mirror();
        }
        changed
    }

    pub fn clear_toasts(&mut self) {
        self.toast_queue.clear();
        self.status_toast = None;
    }

    pub fn begin_which_key(&mut self, root: better_ui::keymap::KeyChord) {
        self.which_key.begin(root);
        self.pending_prefix = self.which_key.root_prefix();
    }

    pub fn push_which_key(&mut self, chord: better_ui::keymap::KeyChord) {
        self.which_key.push(chord);
        self.pending_prefix = self.which_key.root_prefix();
    }

    pub fn pop_which_key_level(&mut self) {
        self.which_key.pop_level();
        self.pending_prefix = self.which_key.root_prefix();
    }

    pub fn clear_which_key(&mut self) {
        self.which_key.clear();
        self.pending_prefix = None;
        self.frame_cache.borrow_mut().which_key_rect = None;
    }

    fn sync_status_toast_mirror(&mut self) {
        self.status_toast = self.toast_queue.active().map(|e| e.message.clone());
    }

    /// Return the currently displayed `(ToastLevel, &str)`, respecting `ToastQueue` priority
    /// (`Error > Warn > Info`) and falling back to manually assigned `status_toast` if set directly.
    pub fn active_toast(&self) -> Option<(ToastLevel, &str)> {
        if let Some(entry) = self.toast_queue.active() {
            return Some((entry.level, entry.message.as_str()));
        }
        self.status_toast
            .as_deref()
            .map(|msg| (ToastLevel::Info, msg))
    }

    /// Initialize shared composer history from `<better_home>/history.txt`.
    pub fn load_history_from_home(&mut self, better_home: &Path) {
        self.input_history = InputHistory::load_from(better_home.join("history.txt"));
    }

    /// Filter cached historical sessions by `open_session_filter` (matches display_name, workdir, or id).
    pub fn filtered_open_sessions(&self) -> Vec<&SessionInfo> {
        let needle = self.open_session_filter.text.trim().to_ascii_lowercase();
        self.open_session_entries
            .iter()
            .filter(|info| {
                if needle.is_empty() {
                    return true;
                }
                let name = info.display_name.as_deref().unwrap_or("").to_ascii_lowercase();
                let wd = info.workdir.display().to_string().to_ascii_lowercase();
                let id = info.id.to_ascii_lowercase();
                name.contains(&needle) || wd.contains(&needle) || id.contains(&needle)
            })
            .collect()
    }

    /// Remap all session indices after `registry.sessions.remove(removed_idx)`.
    pub fn remap_after_session_removed(&mut self, removed_idx: usize, remaining_len: usize) {
        let remap_pane = |pane: PaneTarget| -> Option<PaneTarget> {
            match pane {
                PaneTarget::Lead { session_idx } => {
                    if session_idx == removed_idx {
                        None
                    } else if session_idx > removed_idx {
                        Some(PaneTarget::Lead {
                            session_idx: session_idx - 1,
                        })
                    } else {
                        Some(PaneTarget::Lead { session_idx })
                    }
                }
                PaneTarget::Subagent {
                    session_idx,
                    agent_id,
                } => {
                    if session_idx == removed_idx {
                        None
                    } else if session_idx > removed_idx {
                        Some(PaneTarget::Subagent {
                            session_idx: session_idx - 1,
                            agent_id,
                        })
                    } else {
                        Some(PaneTarget::Subagent {
                            session_idx,
                            agent_id,
                        })
                    }
                }
                PaneTarget::ExternalPeer { session_id } => {
                    Some(PaneTarget::ExternalPeer { session_id })
                }
            }
        };

        let next_right = self.right_pane.take().and_then(remap_pane);
        let next_left = remap_pane(self.left_pane.clone());
        let fallback_idx = if remaining_len == 0 {
            0
        } else {
            removed_idx.min(remaining_len - 1)
        };
        let mut promoted_session_idx = None;
        match (next_left, next_right) {
            (Some(l), r) => {
                self.left_pane = l;
                self.right_pane = r;
            }
            (None, Some(r)) => {
                promoted_session_idx = match &r {
                    PaneTarget::Lead { session_idx }
                    | PaneTarget::Subagent { session_idx, .. } => Some(*session_idx),
                    PaneTarget::ExternalPeer { .. } => None,
                };
                self.left_pane = r;
                self.left_scroll = std::mem::take(&mut self.right_scroll);
                self.right_pane = None;
                self.right_scroll = PaneScroll::bottom();
            }
            (None, None) => {
                self.left_pane = PaneTarget::Lead {
                    session_idx: fallback_idx,
                };
                self.left_scroll = PaneScroll::bottom();
                self.right_pane = None;
                self.right_scroll = PaneScroll::bottom();
            }
        }

        if let Some(promoted) = promoted_session_idx {
            self.active_session_idx = promoted;
        } else if self.active_session_idx == removed_idx {
            self.active_session_idx = fallback_idx;
        } else if self.active_session_idx > removed_idx {
            self.active_session_idx -= 1;
        }
        if remaining_len > 0 {
            self.active_session_idx = self.active_session_idx.min(remaining_len - 1);
        }

        // Remap `tree_entries` before the next `rebuild_tree` so preserved selection never maps
        // onto a shifted post-removal session index.
        let prev_sel_idx = self.tree_selected;
        let mut new_entries = Vec::with_capacity(self.tree_entries.len());
        let mut new_selected: Option<usize> = None;
        for (old_i, entry) in self.tree_entries.drain(..).enumerate() {
            let mapped = match entry {
                TreeEntry::SessionHeader { session_idx } => {
                    if session_idx == removed_idx {
                        None
                    } else {
                        Some(TreeEntry::SessionHeader {
                            session_idx: if session_idx > removed_idx {
                                session_idx - 1
                            } else {
                                session_idx
                            },
                        })
                    }
                }
                TreeEntry::Subagent {
                    session_idx,
                    agent_id,
                } => {
                    if session_idx == removed_idx {
                        None
                    } else {
                        Some(TreeEntry::Subagent {
                            session_idx: if session_idx > removed_idx {
                                session_idx - 1
                            } else {
                                session_idx
                            },
                            agent_id,
                        })
                    }
                }
                other => Some(other),
            };
            if let Some(m) = mapped {
                if old_i == prev_sel_idx {
                    new_selected = Some(new_entries.len());
                }
                new_entries.push(m);
            }
        }
        self.tree_entries = new_entries;
        self.tree_selected = new_selected
            .unwrap_or_else(|| prev_sel_idx.min(self.tree_entries.len().saturating_sub(1)));
        if self.rename_session_idx == removed_idx {
            self.rename_session_idx = self.active_session_idx;
        } else if self.rename_session_idx > removed_idx {
            self.rename_session_idx -= 1;
        }

        let mut next_seen = HashSet::new();
        for (sidx, aid) in self.seen_subagents.drain() {
            if sidx == removed_idx {
                continue;
            }
            let mapped = if sidx > removed_idx { sidx - 1 } else { sidx };
            next_seen.insert((mapped, aid));
        }
        self.seen_subagents = next_seen;
        self.board_scroll.jump_top();
        self.inbox_scroll.jump_top();
        self.board_selected = 0;
        self.inbox_selected = 0;
        self.inbox_expanded = false;
        self.board_follow_selection.set(true);
        self.inbox_follow_selection.set(true);
        self.frame_cache.borrow_mut().clear_attention_banner();
    }

    pub fn active_split_pct(&self) -> u16 {
        match self.tab {
            ActiveTab::BoardInbox => self.board_split_pct,
            ActiveTab::Workspace => match self.split_layout {
                SplitLayout::SideBySide => self.h_split_pct,
                SplitLayout::Stacked => self.v_split_pct,
            },
        }
    }

    pub fn active_split_pct_mut(&mut self) -> &mut u16 {
        match self.tab {
            ActiveTab::BoardInbox => &mut self.board_split_pct,
            ActiveTab::Workspace => match self.split_layout {
                SplitLayout::SideBySide => &mut self.h_split_pct,
                SplitLayout::Stacked => &mut self.v_split_pct,
            },
        }
    }

    /// Initialize and open the New Session modal pre-filled with `default_workdir` without scanning disk.
    pub fn open_new_session_modal_no_scan(&mut self, default_workdir: &Path) {
        self.new_session_input.clear();
        self.new_session_workdir.clear();
        let mut dir_str = default_workdir.display().to_string();
        if !dir_str.ends_with('/') {
            dir_str.push('/');
        }
        self.new_session_workdir.insert_pasted(&dir_str);
        self.new_session_field = NewSessionField::Workdir;
        self.new_session_base_dir = default_workdir.to_path_buf();
        self.new_session_dir_candidates.clear();
        self.new_session_dir_selected = 0;
        self.new_session_dir_user_navigated = false;
        self.new_session_dir_pending_tab_gen = None;
        self.new_session_dir_gen = self.new_session_dir_gen.wrapping_add(1);
        self.new_session_submit_gen = self.new_session_submit_gen.wrapping_add(1);
        self.new_session_error = None;
        self.push_overlay(OverlayKind::NewSession);
    }

    /// Invalidate any in-flight `ValidateNewSessionWorkdir` effect after the user edits fields.
    pub fn invalidate_new_session_submit(&mut self) {
        self.new_session_submit_gen = self.new_session_submit_gen.wrapping_add(1);
    }

    pub fn is_open_session_loading(&self) -> bool {
        self.open_session_applied_gen != self.open_session_gen
    }

    pub fn is_provider_picker_loading(&self) -> bool {
        self.provider_picker_applied_gen != self.provider_picker_gen
    }

    /// Initialize and open the New Session modal pre-filled with `default_workdir` (synchronous scan).
    pub fn open_new_session_modal(&mut self, default_workdir: &Path) {
        self.open_new_session_modal_no_scan(default_workdir);
        self.refresh_new_session_dir_completions(default_workdir);
    }

    /// Initialize and open the Rename Session modal pre-filled with the session's current name.
    pub fn open_rename_session_modal(&mut self, session_idx: usize, current_name: &str) {
        self.rename_session_idx = session_idx;
        self.rename_session_input.clear();
        self.rename_session_input.insert_pasted(current_name);
        self.rename_session_error = None;
        self.push_overlay(OverlayKind::RenameSession);
    }

    /// Return `true` when the user is actively viewing `session_idx`'s latest Lead messages
    /// (Workspace tab active, no blocking modal/PTY, Lead pane visible and scrolled to bottom).
    pub fn is_viewing_session_latest(
        &self,
        session_idx: usize,
        pty_visible: bool,
        right_pane_visible: bool,
    ) -> bool {
        if pty_visible || self.has_overlay() || self.tab != ActiveTab::Workspace {
            return false;
        }
        let on_left =
            self.left_pane == PaneTarget::Lead { session_idx } && self.left_scroll.is_at_bottom();
        let on_right = right_pane_visible
            && self.right_pane == Some(PaneTarget::Lead { session_idx })
            && self.right_scroll.is_at_bottom();
        on_left || on_right
    }

    pub fn is_new_session_dir_fresh(&self) -> bool {
        self.new_session_dir_applied_gen == self.new_session_dir_gen
    }

    pub fn refresh_new_session_dir_completions(&mut self, base_dir: &Path) {
        self.new_session_dir_gen = self.new_session_dir_gen.wrapping_add(1);
        self.new_session_dir_candidates =
            complete_directory_paths(&self.new_session_workdir.text, base_dir);
        self.new_session_dir_selected = 0;
        self.new_session_dir_user_navigated = false;
        self.new_session_dir_applied_gen = self.new_session_dir_gen;
    }

    pub fn apply_async_dir_completions(&mut self, generation: u64, candidates: Vec<String>) -> bool {
        if generation != self.new_session_dir_gen
            || !self.has_overlay_kind(OverlayKind::NewSession)
        {
            return false;
        }
        self.new_session_dir_candidates = candidates;
        self.new_session_dir_selected = 0;
        self.new_session_dir_user_navigated = false;
        self.new_session_dir_applied_gen = generation;
        true
    }

    /// Accept the selected directory completion candidate without triggering a disk scan.
    /// Refuses to accept stale candidates while an asynchronous scan is in flight.
    pub fn accept_new_session_dir_candidate_only(&mut self) -> bool {
        if !self.is_new_session_dir_fresh() {
            return false;
        }
        let Some(chosen) = self
            .new_session_dir_candidates
            .get(self.new_session_dir_selected)
            .cloned()
        else {
            return false;
        };
        if self.new_session_workdir.text == chosen {
            return false;
        }
        self.new_session_workdir.clear();
        self.new_session_workdir.insert_pasted(&chosen);
        self.new_session_dir_user_navigated = false;
        self.new_session_error = None;
        true
    }

    pub fn reset_layout_sizes(&mut self) {
        self.tree_width = 28;
        self.h_split_pct = 50;
        self.v_split_pct = 50;
        self.board_split_pct = 58;
        self.pty_width_pct = 84;
        self.pty_height_pct = 80;
    }

    /// Session index whose gallery should be shown in the image preview modal,
    /// derived from the currently focused pane/tree target rather than only `active_session_idx`.
    pub fn preview_session_idx(&self) -> usize {
        match self.composer_target() {
            PaneTarget::Lead { session_idx }
            | PaneTarget::Subagent { session_idx, .. } => session_idx,
            PaneTarget::ExternalPeer { .. } => self.active_session_idx,
        }
    }

    /// Collect all previewable images: pending composer attachments first, followed by
    /// the focused session's sent/replayed gallery (newest first).
    /// Each tuple is `(meta, decoded_preview, is_pending_index: Option<usize>)`.
    pub fn preview_items<'a>(
        &'a self,
        registry: &'a SessionRegistry,
    ) -> Vec<(&'a InlineImageMeta, &'a Arc<DynamicImage>, Option<usize>)> {
        let mut out = Vec::new();
        for (idx, img) in self.pending_images.iter().enumerate() {
            out.push((&img.meta, &img.decoded, Some(idx)));
        }
        let target_sess_idx = self.preview_session_idx();
        if let Some(sess) = registry.sessions.get(target_sess_idx) {
            for img in sess.lead_transcript.gallery.iter().rev() {
                out.push((&img.meta, &img.decoded, None));
            }
        }
        out
    }

    pub fn bump_preview_gen(&mut self) {
        self.preview_generation = self.preview_generation.wrapping_add(1);
    }

    /// Recompute the floating completion popup candidates from the current composer cursor.
    pub fn refresh_completion(&mut self, registry: &SessionRegistry) {
        if !self.is_insert_workspace() {
            self.completion.clear();
            return;
        }
        let cursor_byte = self.composer.cursor_byte_index();
        let Some(trigger) = detect_completion_trigger(&self.composer.text, cursor_byte) else {
            self.completion.clear();
            return;
        };
        if self.completion.dismissed_at == Some((trigger.start_byte, trigger.kind)) {
            self.completion.trigger = None;
            self.completion.items.clear();
            return;
        }

        let target = self.composer_target();
        if matches!(target, PaneTarget::ExternalPeer { .. })
            && !(trigger.kind == CompletionTriggerKind::Slash && trigger.at_line_start)
        {
            self.completion.trigger = None;
            self.completion.items.clear();
            return;
        }

        let prev_label = self
            .completion
            .selected_item()
            .map(|it| it.label.clone());
        let sess_idx = self.preview_session_idx();
        let items = if let Some(sess) = registry.sessions.get(sess_idx) {
            match trigger.kind {
                CompletionTriggerKind::File => sess.complete_files(&trigger.query, 40),
                CompletionTriggerKind::Slash => match target {
                    PaneTarget::Lead { .. } => sess.skill_catalog.complete_slash(
                        &trigger.query,
                        tui_all_slash_commands(),
                        trigger.at_line_start,
                        40,
                    ),
                    PaneTarget::Subagent { .. } => sess.skill_catalog.complete_slash(
                        &trigger.query,
                        tui_global_slash_commands(),
                        trigger.at_line_start,
                        40,
                    ),
                    PaneTarget::ExternalPeer { .. } => {
                        let empty_catalog = better_session::SkillCatalog::default();
                        empty_catalog.complete_slash(
                            &trigger.query,
                            tui_global_slash_commands(),
                            trigger.at_line_start,
                            40,
                        )
                    }
                },
            }
        } else {
            Vec::new()
        };

        if items.is_empty() {
            self.completion.trigger = Some(trigger);
            self.completion.items.clear();
            self.completion.selected = 0;
            self.completion.scroll.set(0);
            return;
        }

        let next_sel = prev_label
            .and_then(|lbl| items.iter().position(|it| it.label == lbl))
            .unwrap_or(0);
        self.completion.trigger = Some(trigger);
        self.completion.items = items;
        self.completion.selected = next_sel;
        if next_sel == 0 {
            self.completion.scroll.set(0);
        }
    }

    /// Rebuild the flattened left-tree rows from the current `SessionRegistry`:
    /// 1. `SESSIONS`: each Session (directly representing its Lead agent) + nested subagents.
    /// 2. `WORKSPACE VIEWS`: global `Tasks` & `Inbox` views following the active session.
    /// 3. `EXTERNAL PEERS`: discovered local IPC peer sessions.
    pub fn rebuild_tree(&mut self, registry: &SessionRegistry) {
        let prev_entry = self.tree_entries.get(self.tree_selected).cloned();
        let mut rows = Vec::new();
        for (idx, sess) in registry.sessions.iter().enumerate() {
            rows.push(TreeEntry::SessionHeader { session_idx: idx });
            if sess.expanded {
                for aid in &sess.subagent_order {
                    rows.push(TreeEntry::Subagent {
                        session_idx: idx,
                        agent_id: aid.clone(),
                    });
                }
            }
        }
        rows.push(TreeEntry::Tasks);
        rows.push(TreeEntry::Inbox);
        for peer in &registry.external_peers {
            rows.push(TreeEntry::ExternalPeer {
                session_id: peer.session_id.clone(),
            });
        }
        self.tree_entries = rows;
        // Invalidate rendered row map immediately so batched clicks after tree mutation never
        // dereference stale row indices before the next frame draw.
        self.frame_cache.borrow_mut().tree_row_map.clear();

        if let Some(prev) = prev_entry
            && let Some(pos) = self.tree_entries.iter().position(|e| e == &prev)
        {
            self.tree_selected = pos;
        } else if !self.tree_entries.is_empty() {
            self.tree_selected = self.tree_selected.min(self.tree_entries.len() - 1);
        } else {
            self.tree_selected = 0;
        }

        // Auto-pin only a genuinely newly discovered subagent into the right split pane
        // so closing the split with `V` is respected permanently.
        for (idx, sess) in registry.sessions.iter().enumerate() {
            for aid in &sess.subagent_order {
                let key = (idx, aid.clone());
                if self.seen_subagents.insert(key)
                    && idx == self.active_session_idx
                    && self.right_pane.is_none()
                {
                    self.right_pane = Some(PaneTarget::Subagent {
                        session_idx: idx,
                        agent_id: aid.clone(),
                    });
                    self.right_scroll = PaneScroll::bottom();
                }
            }
        }
    }

    /// Ensure `self.focus` always points at a currently rendered region and keep
    /// `last_stage_focus` / `active_session_idx` aligned with the focused stage pane.
    pub fn coerce_focus(&mut self, vis: LayoutVisibility) {
        if self.focus == FocusArea::Tree && !vis.tree {
            self.focus = if self.last_stage_focus == FocusArea::RightPane && vis.right_pane {
                FocusArea::RightPane
            } else {
                FocusArea::LeftPane
            };
        }
        if self.focus == FocusArea::RightPane && !vis.right_pane {
            self.focus = FocusArea::LeftPane;
        }
        let has_right_stage = self.tab == ActiveTab::BoardInbox || self.right_pane.is_some();
        if !has_right_stage || !vis.right_pane {
            self.last_stage_focus = FocusArea::LeftPane;
        }
        self.sync_active_session_from_stage();
    }

    /// Return the authoritative focused stage pane (`LeftPane` or `RightPane`), ignoring temporary
    /// sidebar `Tree` focus so browsing the tree never hijacks the active target.
    pub fn effective_stage_focus(&self) -> FocusArea {
        let has_right_stage = self.tab == ActiveTab::BoardInbox || self.right_pane.is_some();
        match self.focus {
            FocusArea::LeftPane => FocusArea::LeftPane,
            FocusArea::RightPane if has_right_stage => FocusArea::RightPane,
            FocusArea::RightPane => FocusArea::LeftPane,
            FocusArea::Tree => {
                if self.last_stage_focus == FocusArea::RightPane && has_right_stage {
                    FocusArea::RightPane
                } else {
                    FocusArea::LeftPane
                }
            }
        }
    }

    /// Synchronize `last_stage_focus` and `active_session_idx` from the currently focused stage
    /// pane (`LeftPane` or `RightPane`) so statusline telemetry, `BoardInbox`, slash commands,
    /// and composer targeting always agree on a single active session.
    pub fn sync_active_session_from_stage(&mut self) {
        let stage_focus = self.effective_stage_focus();
        self.last_stage_focus = stage_focus;
        if self.tab != ActiveTab::Workspace {
            return;
        }
        let target = match stage_focus {
            FocusArea::RightPane => self.right_pane.as_ref().unwrap_or(&self.left_pane),
            FocusArea::LeftPane | FocusArea::Tree => &self.left_pane,
        };
        if let PaneTarget::Lead { session_idx } | PaneTarget::Subagent { session_idx, .. } = target
            && self.active_session_idx != *session_idx
        {
            self.active_session_idx = *session_idx;
            self.board_scroll.jump_top();
            self.inbox_scroll.jump_top();
            self.board_selected = 0;
            self.inbox_selected = 0;
            self.inbox_expanded = false;
            self.board_follow_selection.set(true);
            self.inbox_follow_selection.set(true);
        }
    }

    pub fn selected_tree_entry(&self) -> Option<&TreeEntry> {
        self.tree_entries.get(self.tree_selected)
    }

    pub fn tree_move_down(&mut self) {
        if !self.tree_entries.is_empty() {
            self.tree_selected = (self.tree_selected + 1) % self.tree_entries.len();
        }
    }

    pub fn tree_move_up(&mut self) {
        if !self.tree_entries.is_empty() {
            self.tree_selected = if self.tree_selected == 0 {
                self.tree_entries.len() - 1
            } else {
                self.tree_selected - 1
            };
        }
    }

    /// The logical composer and action target derived solely from the focused stage pane
    /// (`LeftPane` / `RightPane`, or `active_session_idx` Lead in `BoardInbox`). Sidebar `Tree`
    /// hover never overrides this target.
    pub fn composer_target(&self) -> PaneTarget {
        if self.tab == ActiveTab::BoardInbox {
            return PaneTarget::Lead {
                session_idx: self.active_session_idx,
            };
        }

        match self.effective_stage_focus() {
            FocusArea::RightPane => self
                .right_pane
                .clone()
                .unwrap_or_else(|| self.left_pane.clone()),
            FocusArea::LeftPane | FocusArea::Tree => self.left_pane.clone(),
        }
    }

    pub fn cycle_focus_right(&mut self, vis: LayoutVisibility) {
        self.coerce_focus(vis);
        self.focus = match self.focus {
            FocusArea::Tree => FocusArea::LeftPane,
            FocusArea::LeftPane => {
                if vis.right_pane {
                    FocusArea::RightPane
                } else if vis.tree {
                    FocusArea::Tree
                } else {
                    FocusArea::LeftPane
                }
            }
            FocusArea::RightPane => {
                if vis.tree {
                    FocusArea::Tree
                } else {
                    FocusArea::LeftPane
                }
            }
        };
        self.sync_active_session_from_stage();
    }

    pub fn cycle_focus_left(&mut self, vis: LayoutVisibility) {
        self.coerce_focus(vis);
        self.focus = match self.focus {
            FocusArea::RightPane => FocusArea::LeftPane,
            FocusArea::LeftPane => {
                if vis.tree {
                    FocusArea::Tree
                } else if vis.right_pane {
                    FocusArea::RightPane
                } else {
                    FocusArea::LeftPane
                }
            }
            FocusArea::Tree => {
                if vis.right_pane {
                    FocusArea::RightPane
                } else {
                    FocusArea::LeftPane
                }
            }
        };
        self.sync_active_session_from_stage();
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_input_handles_utf8_cjk_and_rejects_controls() {
        let mut input = TextInput::default();
        for ch in "测试ab".chars() {
            input.insert_char(ch);
        }
        input.insert_char('\x1b');
        input.insert_char('\r');
        input.insert_char('\u{009b}');
        assert_eq!(input.text, "测试ab");
        input.insert_pasted("\x1b[31mhi\x1b[0m\nline2");
        assert_eq!(input.text, "测试abhi line2");
        input.move_home();
        input.delete();
        assert_eq!(input.text, "试abhi line2");
    }

    #[test]
    fn text_input_multiline_paste_navigation_and_completion_preserve_newlines() {
        let mut input = TextInput::default();
        input.insert_pasted_multiline("\x1b[31m第一行ab\x1b[0m\r\n第二行c\n第三行");
        assert_eq!(input.text, "第一行ab\n第二行c\n第三行");
        assert_eq!(input.line_count(), 3);
        assert_eq!(input.after_cursor(), "");

        // Move up from end of line 3 (display col 6) -> lands at end of line 2 (width 7 -> col 6 = "第二行")
        assert!(input.move_up());
        assert_eq!(input.before_cursor(), "第一行ab\n第二行");
        assert_eq!(input.after_cursor(), "c\n第三行");

        // Move home/end on logical line 2
        input.move_home();
        assert_eq!(input.before_cursor(), "第一行ab\n");
        input.move_end();
        assert_eq!(input.before_cursor(), "第一行ab\n第二行c");

        // Move up to line 1, then down back to line 2
        assert!(input.move_up());
        assert_eq!(input.before_cursor(), "第一行a");
        assert!(!input.move_up());
        assert!(input.move_down());
        assert_eq!(input.before_cursor(), "第一行ab\n第二行c");

        // Completion replacement preserves newlines across lines
        let replaced = "第一行ab\n@Cargo.toml \n第三行".to_string();
        let cursor_byte = "第一行ab\n@Cargo.toml ".len();
        input.replace_with_byte_cursor(replaced, cursor_byte);
        assert_eq!(input.text, "第一行ab\n@Cargo.toml \n第三行");
        assert_eq!(input.before_cursor(), "第一行ab\n@Cargo.toml ");
    }

    #[test]
    fn directory_completion_filters_dirs_and_skips_files() {
        let tmp = tempfile::TempDir::new().unwrap();
        std::fs::create_dir_all(tmp.path().join("alpha-app")).unwrap();
        std::fs::create_dir_all(tmp.path().join("beta-api")).unwrap();
        std::fs::create_dir_all(tmp.path().join(".hidden")).unwrap();
        std::fs::write(tmp.path().join("alpha-file.txt"), "hi").unwrap();

        let prefix = format!("{}/al", tmp.path().display());
        let matches = complete_directory_paths(&prefix, tmp.path());
        assert_eq!(matches, vec![format!("{}/alpha-app/", tmp.path().display())]);

        let hidden = format!("{}/.", tmp.path().display());
        let h_matches = complete_directory_paths(&hidden, tmp.path());
        assert_eq!(h_matches, vec![format!("{}/.hidden/", tmp.path().display())]);

        // Trailing whitespace from pasted path still completes cleanly.
        let with_trailing_ws = format!("{}/al  ", tmp.path().display());
        assert_eq!(
            complete_directory_paths(&with_trailing_ws, tmp.path()),
            vec![format!("{}/alpha-app/", tmp.path().display())]
        );

        // `~//sub` must never replace `$HOME` with root `/sub`.
        if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
            assert_eq!(
                resolve_workdir_path("~//sub", tmp.path()),
                PathBuf::from(home).join("sub")
            );
        }
    }

    #[test]
    fn coerce_focus_prevents_traps_when_panels_hidden() {
        let mut state = AppState::new();
        assert_eq!(state.focus, FocusArea::Tree);
        let narrow = LayoutVisibility {
            tree: false,
            right_pane: false,
        };
        state.coerce_focus(narrow);
        assert_eq!(state.focus, FocusArea::LeftPane);
        state.cycle_focus_right(narrow);
        assert_eq!(state.focus, FocusArea::LeftPane);
    }

    #[test]
    fn bottom_pane_scroll_pins_viewport_during_streaming_and_resumes_tail_follow() {
        let mut scroll = PaneScroll::bottom();
        // Initially follows bottom as content grows.
        assert_eq!(scroll.clamped_top_row(100), 100);
        assert_eq!(scroll.clamped_top_row(105), 105);

        // User scrolls up 10 rows -> pinned at row 95 even as max_scroll grows to 130.
        scroll.scroll_up(10);
        assert_eq!(scroll.clamped_top_row(105), 95);
        assert_eq!(scroll.clamped_top_row(130), 95);

        // Scrolling down moves from pinned row 95 -> 100.
        scroll.scroll_down(5);
        assert_eq!(scroll.clamped_top_row(130), 100);

        // Jumping to bottom clears pin and resumes tail-follow.
        scroll.jump_bottom();
        assert_eq!(scroll.clamped_top_row(130), 130);
        assert_eq!(scroll.clamped_top_row(145), 145);

        // Terminal resize shrinks max_scroll below pinned_top -> clamp must persist so subsequent
        // streaming does not drift forward back toward the old pre-resize row.
        assert_eq!(scroll.clamped_top_row(200), 200);
        scroll.scroll_up(50);
        assert_eq!(scroll.clamped_top_row(200), 150);
        assert_eq!(scroll.clamped_top_row(100), 100);
        assert_eq!(scroll.clamped_top_row(130), 100);
    }

    #[test]
    fn focus_syncs_active_session_and_tree_hover_never_hijacks_target() {
        let mut state = AppState::new();
        state.tree_entries = vec![
            TreeEntry::SessionHeader { session_idx: 0 },
            TreeEntry::SessionHeader { session_idx: 1 },
            TreeEntry::Subagent {
                session_idx: 1,
                agent_id: "worker-1".into(),
            },
        ];
        state.left_pane = PaneTarget::Lead { session_idx: 0 };
        state.right_pane = Some(PaneTarget::Lead { session_idx: 1 });
        let vis = LayoutVisibility {
            tree: true,
            right_pane: true,
        };

        // Focus LeftPane -> active_session_idx = 0
        state.focus = FocusArea::LeftPane;
        state.sync_active_session_from_stage();
        assert_eq!(state.active_session_idx, 0);
        assert_eq!(state.composer_target(), PaneTarget::Lead { session_idx: 0 });

        // Move focus to RightPane -> active_session_idx syncs to 1
        state.cycle_focus_right(vis);
        assert_eq!(state.focus, FocusArea::RightPane);
        assert_eq!(state.active_session_idx, 1);
        assert_eq!(state.composer_target(), PaneTarget::Lead { session_idx: 1 });

        // Move focus to Tree and hover Session 0 -> stage target and active_session_idx stay 1
        state.cycle_focus_right(vis);
        assert_eq!(state.focus, FocusArea::Tree);
        state.tree_selected = 0;
        assert_eq!(state.active_session_idx, 1);
        assert_eq!(state.composer_target(), PaneTarget::Lead { session_idx: 1 });

        // Move focus back to LeftPane -> active_session_idx syncs back to 0
        state.cycle_focus_right(vis);
        assert_eq!(state.focus, FocusArea::LeftPane);
        assert_eq!(state.active_session_idx, 0);
        assert_eq!(state.composer_target(), PaneTarget::Lead { session_idx: 0 });

        // Move focus left to Tree and hover Subagent under Session 1 -> target stays Lead(0)
        state.cycle_focus_left(vis);
        assert_eq!(state.focus, FocusArea::Tree);
        state.tree_selected = 2;
        assert_eq!(state.active_session_idx, 0);
        assert_eq!(state.composer_target(), PaneTarget::Lead { session_idx: 0 });
    }

    #[test]
    fn toast_queue_prioritizes_severity_and_expires_by_ttl() {
        let mut q = ToastQueue::default();
        q.push_with_ttl(ToastLevel::Info, "info notice", Duration::from_secs(10));
        q.push_with_ttl(ToastLevel::Error, "critical failure", Duration::from_secs(10));
        q.push_with_ttl(ToastLevel::Warn, "warn notice", Duration::from_secs(10));
        // Highest severity (`Error`) wins over newer `Warn`.
        let active = q.active().expect("active toast");
        assert_eq!(active.level, ToastLevel::Error);
        assert_eq!(active.message, "critical failure");

        // Expiring past TTL clears all entries cleanly.
        assert!(q.expire_at(Instant::now() + Duration::from_secs(20)));
        assert!(q.active().is_none());
        assert!(q.is_empty());
    }

    #[test]
    fn input_history_persists_navigates_and_restores_draft() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("history.txt");
        let mut hist = InputHistory::load_from(path.clone());
        hist.push("first prompt");
        hist.push("line1\nline2");
        hist.push("line1\nline2"); // dedup consecutive
        assert_eq!(hist.entries().len(), 2);

        // Reload from disk verifies JSON-escaped multiline roundtrip compatible with REPL.
        let mut reloaded = InputHistory::load_from(path);
        assert_eq!(reloaded.entries(), &["first prompt", "line1\nline2"]);
        assert_eq!(
            reloaded.navigate_prev("wip draft").as_deref(),
            Some("line1\nline2")
        );
        assert_eq!(
            reloaded.navigate_prev("ignored").as_deref(),
            Some("first prompt")
        );
        assert_eq!(reloaded.navigate_next().as_deref(), Some("line1\nline2"));
        assert_eq!(reloaded.navigate_next().as_deref(), Some("wip draft"));
        assert_eq!(reloaded.navigate_next(), None);
    }

    #[test]
    fn remap_after_session_removed_updates_panes_and_indices() {
        let mut state = AppState::new();
        state.left_pane = PaneTarget::Lead { session_idx: 0 };
        state.right_pane = Some(PaneTarget::Subagent {
            session_idx: 2,
            agent_id: "w2".into(),
        });
        state.active_session_idx = 2;
        state.seen_subagents.insert((0, "w0".into()));
        state.seen_subagents.insert((2, "w2".into()));

        // Remove session 0: right_pane (session 2 -> 1) promotes into left_pane!
        state.tree_entries = vec![
            TreeEntry::SessionHeader { session_idx: 0 },
            TreeEntry::SessionHeader { session_idx: 1 },
            TreeEntry::SessionHeader { session_idx: 2 },
        ];
        state.tree_selected = 2;
        state.remap_after_session_removed(0, 2);
        assert_eq!(
            state.left_pane,
            PaneTarget::Subagent {
                session_idx: 1,
                agent_id: "w2".into()
            }
        );
        assert!(state.right_pane.is_none());
        assert_eq!(state.active_session_idx, 1);
        assert_eq!(
            state.tree_entries.get(state.tree_selected),
            Some(&TreeEntry::SessionHeader { session_idx: 1 })
        );
        assert!(!state.seen_subagents.contains(&(0, "w0".into())));
        assert!(state.seen_subagents.contains(&(1, "w2".into())));

        // PaneScroll::is_at_bottom reports true when fold/resize clamps pinned_top to max_scroll,
        // while keeping the clamped pin position if content grows again.
        let mut sc = PaneScroll::bottom();
        sc.record_max_scroll(100);
        sc.scroll_up(30); // pinned_top = 70
        assert!(!sc.is_at_bottom());
        assert_eq!(sc.clamped_top_row(60), 60);
        assert!(sc.is_at_bottom());
        assert_eq!(sc.clamped_top_row(85), 60);
        assert!(!sc.is_at_bottom());
    }

    #[test]
    fn overlay_stack_policy_dedup_exit_hooks_and_cache_invalidation() {
        let mut state = AppState::new();
        assert!(state.is_normal_workspace());
        assert!(!state.active_layer_policy().captures_mouse);
        assert!(state.active_layer_policy().allow_workspace_shortcuts);

        // Seed transient workspace state & hitboxes.
        state.set_base_mode(BaseMode::Insert);
        state.composer.insert_pasted("draft");
        state.begin_which_key(crate::keymap::tui_keymap().leader());
        {
            let mut cache = state.frame_cache.borrow_mut();
            cache.tree_row_map.push(Some(0));
            cache.tab_x_ranges = [(0, 10), (10, 20)];
            cache.completion_rect = Some(ratatui::layout::Rect::new(0, 0, 10, 4));
            cache.which_key_rect = Some(ratatui::layout::Rect::new(0, 10, 20, 4));
            cache.attention_banner_rect = Some(ratatui::layout::Rect::new(2, 2, 10, 2));
        }

        // Pushing ImagePreview over Insert clears transient popups & overlay hitboxes while
        // preserving BaseMode::Insert underneath and reporting user interaction.
        state.push_overlay(OverlayKind::ImagePreview);
        assert_eq!(state.overlay_stack(), &[OverlayKind::ImagePreview]);
        assert!(!state.which_key.is_active());
        assert!(state.frame_cache.borrow().completion_rect.is_none());
        assert!(state.frame_cache.borrow().which_key_rect.is_none());
        assert!(state.frame_cache.borrow().attention_banner_rect.is_none());
        assert_eq!(state.frame_cache.borrow().tree_row_map.len(), 1);
        assert!(state.active_layer_policy().captures_mouse);
        assert!(state.active_layer_policy().allow_global_pty_toggle);
        assert!(!state.active_layer_policy().allow_workspace_shortcuts);
        assert!(state.is_user_interacting_with_session());

        // Stacking FloatingPty over ImagePreview disables Ctrl+Q while keeping Ctrl+\ enabled
        // and still preserves user-interaction pause for the active Insert draft underneath.
        state.push_overlay(OverlayKind::FloatingPty);
        assert_eq!(
            state.overlay_stack(),
            &[OverlayKind::ImagePreview, OverlayKind::FloatingPty]
        );
        assert!(!state.active_layer_policy().allow_global_quit);
        assert!(state.active_layer_policy().allow_global_pty_toggle);
        assert!(state.active_layer_policy().accepts_paste);
        assert!(state.is_user_interacting_with_session());

        // Re-pushing ImagePreview promotes it without duplicating.
        state.push_overlay(OverlayKind::ImagePreview);
        assert_eq!(
            state.overlay_stack(),
            &[OverlayKind::FloatingPty, OverlayKind::ImagePreview]
        );
        assert_eq!(state.pop_overlay(), Some(OverlayKind::ImagePreview));
        assert_eq!(state.pop_overlay(), Some(OverlayKind::FloatingPty));
        assert!(state.is_insert_workspace());

        // Stacking ConfirmQuit over NewSession must still accept in-flight dir completions;
        // popping NewSession runs centralized exit cleanup & bumps dir generation.
        state.open_new_session_modal_no_scan(Path::new("/tmp"));
        let open_gen = state.new_session_dir_gen;
        state.push_overlay(OverlayKind::ConfirmQuit);
        assert!(state.apply_async_dir_completions(open_gen, vec!["/tmp/sub/".into()]));
        assert_eq!(state.new_session_dir_candidates, vec!["/tmp/sub/"]);
        assert_eq!(state.pop_overlay(), Some(OverlayKind::ConfirmQuit));
        state.new_session_field = NewSessionField::Name;
        state.new_session_dir_selected = 1;
        state.new_session_dir_user_navigated = true;
        state.new_session_input.insert_pasted("demo");
        state.new_session_error = Some("err".into());
        assert_eq!(state.pop_overlay(), Some(OverlayKind::NewSession));
        assert!(state.new_session_input.text.is_empty());
        assert!(state.new_session_workdir.text.is_empty());
        assert_eq!(state.new_session_dir_selected, 0);
        assert!(!state.new_session_dir_user_navigated);
        assert_eq!(state.new_session_field, NewSessionField::Workdir);
        assert!(state.new_session_error.is_none());
        assert_ne!(state.new_session_dir_gen, open_gen);
        assert!(!state.apply_async_dir_completions(open_gen, vec!["/tmp/a/".into()]));

        // Full layout invalidation clears tree_row_map and tab_x_ranges too.
        state.frame_cache.borrow_mut().invalidate_layout();
        assert!(state.frame_cache.borrow().tree_row_map.is_empty());
        assert_eq!(state.frame_cache.borrow().tab_x_ranges, [(0, 0); 2]);
    }
}
