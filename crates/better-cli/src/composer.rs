use better_session::{
    CompletionItem, CompletionItemKind, CompletionTrigger, CompletionTriggerKind,
    ExternalCacheLookup, ExternalDirCache, ExternalDirEntry, ExternalQueryPlan, SkillCatalog,
    SlashCommandEntry, WorkspaceFileIndex, apply_completion, complete_external_entries,
    detect_completion_trigger, plan_external_path_query, sanitize_terminal_text, scan_external_dir,
};
use crossterm::cursor::{Hide, MoveToColumn, MoveUp, Show};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::queue;
use crossterm::terminal::{self, Clear, ClearType};
use std::collections::BTreeMap;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use better_ui::commands::{FrontendSurface, commands_for_surface};
use std::sync::{Arc, OnceLock, RwLock as StdRwLock};
use std::time::Duration;
use unicode_width::UnicodeWidthChar;

use crate::ui_parser::{UiRenderer, display_width};

fn repl_slash_commands() -> &'static [SlashCommandEntry] {
    static CACHE: OnceLock<Vec<SlashCommandEntry>> = OnceLock::new();
    CACHE.get_or_init(|| commands_for_surface(FrontendSurface::Repl))
}

struct FlagReset(Arc<AtomicBool>);
impl Drop for FlagReset {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct ExternalScanGuard(Option<(Arc<StdRwLock<ExternalDirCache>>, PathBuf)>);
impl ExternalScanGuard {
    fn finish(mut self, entries: Vec<ExternalDirEntry>) {
        if let Some((cache, dir)) = self.0.take()
            && let Ok(mut guard) = cache.write()
        {
            guard.finish_scan(&dir, entries);
        }
    }
}
impl Drop for ExternalScanGuard {
    fn drop(&mut self) {
        if let Some((cache, dir)) = self.0.take()
            && let Ok(mut guard) = cache.write()
        {
            guard.cancel_scan(&dir);
        }
    }
}

/// Shared non-blocking workspace file index and Harness skill catalog for `InlineComposer`.
#[derive(Clone)]
pub struct ComposerCompletionContext {
    pub workdir: Option<PathBuf>,
    pub skills: SkillCatalog,
    file_index: Arc<StdRwLock<WorkspaceFileIndex>>,
    external_dir_cache: Arc<StdRwLock<ExternalDirCache>>,
    refreshing: Arc<AtomicBool>,
    version: Arc<AtomicU64>,
}

impl Default for ComposerCompletionContext {
    fn default() -> Self {
        Self {
            workdir: None,
            skills: SkillCatalog::default(),
            file_index: Arc::new(StdRwLock::new(WorkspaceFileIndex::default())),
            external_dir_cache: Arc::new(StdRwLock::new(ExternalDirCache::default())),
            refreshing: Arc::new(AtomicBool::new(false)),
            version: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl ComposerCompletionContext {
    pub fn new(workdir: PathBuf, skills: SkillCatalog) -> Self {
        let ctx = Self {
            workdir: Some(workdir),
            skills,
            file_index: Arc::new(StdRwLock::new(WorkspaceFileIndex::default())),
            external_dir_cache: Arc::new(StdRwLock::new(ExternalDirCache::default())),
            refreshing: Arc::new(AtomicBool::new(false)),
            version: Arc::new(AtomicU64::new(0)),
        };
        ctx.trigger_refresh_if_stale();
        ctx
    }

    #[cfg(test)]
    fn from_parts(skills: SkillCatalog, file_index: WorkspaceFileIndex) -> Self {
        Self {
            workdir: None,
            skills,
            file_index: Arc::new(StdRwLock::new(file_index)),
            external_dir_cache: Arc::new(StdRwLock::new(ExternalDirCache::default())),
            refreshing: Arc::new(AtomicBool::new(false)),
            version: Arc::new(AtomicU64::new(1)),
        }
    }

    fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    fn trigger_refresh_if_stale(&self) {
        let Some(ref wd) = self.workdir else {
            return;
        };
        let stale = self
            .file_index
            .read()
            .map(|idx| idx.is_stale())
            .unwrap_or(true);
        if !stale {
            return;
        }
        if self
            .refreshing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let workdir = wd.clone();
        let store = Arc::clone(&self.file_index);
        let reset = FlagReset(Arc::clone(&self.refreshing));
        let ver = Arc::clone(&self.version);
        let _ = std::thread::Builder::new()
            .name("better-repl-file-index".to_string())
            .spawn(move || {
                let _reset = reset;
                let scanned = WorkspaceFileIndex::scan_workdir(&workdir);
                if let Ok(mut guard) = store.write() {
                    *guard = scanned;
                }
                ver.fetch_add(1, Ordering::Release);
            });
    }

    fn trigger_external_dir_scan(&self, dir: PathBuf) {
        let started = self
            .external_dir_cache
            .write()
            .map(|mut cache| cache.try_begin_scan(&dir))
            .unwrap_or(false);
        if !started {
            return;
        }
        let cache = Arc::clone(&self.external_dir_cache);
        let ver = Arc::clone(&self.version);
        let guard = ExternalScanGuard(Some((cache, dir.clone())));
        let _ = std::thread::Builder::new()
            .name("better-repl-ext-dir".to_string())
            .spawn(move || {
                let entries = scan_external_dir(&dir);
                guard.finish(entries);
                ver.fetch_add(1, Ordering::Release);
            });
    }

    fn complete_files(&self, query: &str, limit: usize) -> Vec<CompletionItem> {
        let base_dir = self.workdir.as_deref().unwrap_or_else(|| Path::new("."));
        if let Some(plan) = plan_external_path_query(query, base_dir) {
            return match plan {
                ExternalQueryPlan::Instant(mut items) => {
                    items.truncate(limit);
                    items
                }
                ExternalQueryPlan::ScanDir(target) => {
                    let lookup = self
                        .external_dir_cache
                        .read()
                        .map(|cache| cache.lookup(&target.parent_fs))
                        .unwrap_or(ExternalCacheLookup::Miss);
                    match lookup {
                        ExternalCacheLookup::Fresh(entries) => {
                            complete_external_entries(&target, &entries, limit)
                        }
                        ExternalCacheLookup::Stale(entries) => {
                            self.trigger_external_dir_scan(target.parent_fs.clone());
                            complete_external_entries(&target, &entries, limit)
                        }
                        ExternalCacheLookup::Miss => {
                            self.trigger_external_dir_scan(target.parent_fs.clone());
                            Vec::new()
                        }
                    }
                }
            };
        }
        self.trigger_refresh_if_stale();
        self.file_index
            .read()
            .map(|idx| idx.complete_files(query, limit))
            .unwrap_or_default()
    }
}

/// Outcome of one interactive input turn from `InlineComposer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ComposerOutcome {
    Submit(String),
    /// The runtime supervisor or idle inbox auto-wake started a turn while the prompt was empty.
    RuntimeTurnStarted,
    ShowHelp,
    ExpandCollapsed,
    ToggleThinking,
    ToggleTools,
    Interrupted,
    Eof,
}

/// Inline bordered input composer rendered in the terminal primary screen (no alternate screen).
///
/// Layout (idle / normal):
/// ```text
/// ──────────────────────────────────────────────────────
/// ❯ <editable user input>
/// ──────────────────────────────────────────────────────
/// ? for shortcuts            auto · deepseek-chat · 0/128k
/// ```
///
/// Layout (slash completion active):
/// ```text
/// ──────────────────────────────────────────────────────
/// ❯ /
/// ──────────────────────────────────────────────────────
/// ❯ /compact            Compact earlier context
///   /context            Show current transcript.json path
///   ...
///   ↓ 4 more
/// ```
/// Every visual element is rendered declaratively via `UiRenderer`.
pub struct InlineComposer {
    history: Vec<String>,
    history_path: PathBuf,
    completion: ComposerCompletionContext,
}

impl InlineComposer {
    pub fn new_with_completion(
        history_path: PathBuf,
        completion: ComposerCompletionContext,
    ) -> Self {
        let history = load_history(&history_path);
        Self {
            history,
            history_path,
            completion,
        }
    }

    pub fn push_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().is_some_and(|last| last == trimmed) {
            return;
        }
        self.history.push(trimmed.to_string());
        if self.history.len() > 500 {
            let drain = self.history.len() - 500;
            self.history.drain(0..drain);
        }
        append_history(&self.history_path, trimmed);
    }

    /// Offload [`Self::read_input`] onto Tokio's blocking thread pool via `spawn_blocking`,
    /// avoiding `block_in_place` so async worker threads remain free while waiting for user input.
    /// Ownership of both `self` and `renderer` is returned alongside `io::Result<ComposerOutcome>`
    /// so the caller can continue formatting errors and subsequent turns without cloning.
    ///
    /// # Cancellation safety
    /// This method is **not** cancellation-safe: dropping the returned future while it is pending
    /// does not interrupt the underlying blocking terminal read (which continues holding raw mode
    /// and stdin). Callers must `.await` it directly rather than racing it inside `tokio::select!`
    /// or `tokio::time::timeout`.
    pub async fn read_input_async<B, T>(
        mut self,
        renderer: UiRenderer,
        prompt_str: String,
        status_vars: BTreeMap<String, String>,
        runtime_busy: Option<B>,
        on_typing_changed: Option<T>,
    ) -> Result<(Self, UiRenderer, io::Result<ComposerOutcome>), tokio::task::JoinError>
    where
        B: Fn() -> bool + Send + Sync + 'static,
        T: Fn(bool) + Send + Sync + 'static,
    {
        tokio::task::spawn_blocking(move || {
            let busy_ref = runtime_busy
                .as_ref()
                .map(|f| f as &(dyn Fn() -> bool + Sync));
            let typing_ref = on_typing_changed
                .as_ref()
                .map(|f| f as &(dyn Fn(bool) + Sync));
            let res = self.read_input(&renderer, &prompt_str, &status_vars, busy_ref, typing_ref);
            (self, renderer, res)
        })
        .await
    }

    /// Read one input message with bordered rules, interactive slash completion menu,
    /// and bottom status bar. Falls back to plain line reading when not attached to a TTY.
    pub fn read_input(
        &mut self,
        renderer: &UiRenderer,
        prompt_str: &str,
        status_vars: &BTreeMap<String, String>,
        runtime_busy: Option<&(dyn Fn() -> bool + Sync)>,
        on_typing_changed: Option<&(dyn Fn(bool) + Sync)>,
    ) -> io::Result<ComposerOutcome> {
        if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
            return read_non_tty(prompt_str);
        }

        struct TypingResetGuard<'a>(Option<&'a (dyn Fn(bool) + Sync)>);
        impl Drop for TypingResetGuard<'_> {
            fn drop(&mut self) {
                if let Some(cb) = self.0 {
                    cb(false);
                }
            }
        }

        let _guard = RawModeGuard::enter()?;
        let _typing_guard = TypingResetGuard(on_typing_changed);
        let mut stdout = io::stdout();
        let mut state = EditorState::new();
        let mut draw = DrawState::default();
        let mut last_index_ver = self.completion.version();
        let mut last_typing = false;

        draw.render(
            &mut stdout,
            renderer,
            prompt_str,
            status_vars,
            &self.completion,
            &mut state,
        )?;

        loop {
            let now_typing = !state.buf.is_empty();
            if now_typing != last_typing {
                last_typing = now_typing;
                if let Some(cb) = on_typing_changed {
                    cb(now_typing);
                }
            }

            if !event::poll(Duration::from_millis(50))? {
                if state.buf.is_empty() && runtime_busy.is_some_and(|check| check()) {
                    draw.clear(&mut stdout)?;
                    return Ok(ComposerOutcome::RuntimeTurnStarted);
                }
                let cur_ver = self.completion.version();
                if cur_ver != last_index_ver {
                    last_index_ver = cur_ver;
                    let had_menu = state.comp_cache.as_ref().is_some_and(|c| c.4.is_some());
                    if had_menu || state.active_completion(&self.completion).is_some() {
                        draw.render(
                            &mut stdout,
                            renderer,
                            prompt_str,
                            status_vars,
                            &self.completion,
                            &mut state,
                        )?;
                    }
                }
                continue;
            }
            match event::read()? {
                Event::Resize(_, _) => {
                    draw.render(
                        &mut stdout,
                        renderer,
                        prompt_str,
                        status_vars,
                        &self.completion,
                        &mut state,
                    )?;
                }
                Event::Paste(text) => {
                    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
                    state.insert_str(&normalized);
                    draw.render(
                        &mut stdout,
                        renderer,
                        prompt_str,
                        status_vars,
                        &self.completion,
                        &mut state,
                    )?;
                }
                Event::Key(key) if key.kind != KeyEventKind::Release => {
                    match self.handle_key(key, &mut state) {
                        KeyAction::Redraw => {
                            last_index_ver = self.completion.version();
                            draw.render(
                                &mut stdout,
                                renderer,
                                prompt_str,
                                status_vars,
                                &self.completion,
                                &mut state,
                            )?;
                        }
                        KeyAction::Noop => {}
                        KeyAction::Finish(outcome) => {
                            draw.clear(&mut stdout)?;
                            return Ok(outcome);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn handle_key(&self, key: KeyEvent, state: &mut EditorState) -> KeyAction {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        let active_comp = state.active_completion(&self.completion);
        let menu_open = active_comp.is_some();

        match key.code {
            KeyCode::Char('c') if ctrl => {
                if state.buf.is_empty() {
                    KeyAction::Finish(ComposerOutcome::Interrupted)
                } else {
                    state.clear();
                    KeyAction::Redraw
                }
            }
            KeyCode::Char('d') if ctrl => {
                if state.buf.is_empty() {
                    KeyAction::Finish(ComposerOutcome::Eof)
                } else if state.delete_forward() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('o') if ctrl => KeyAction::Finish(ComposerOutcome::ExpandCollapsed),
            KeyCode::Char('t') if ctrl => KeyAction::Finish(ComposerOutcome::ToggleThinking),
            KeyCode::Char('e') if ctrl && state.buf.is_empty() => {
                KeyAction::Finish(ComposerOutcome::ToggleTools)
            }
            KeyCode::Char('j') if ctrl => {
                state.insert_char('\n');
                KeyAction::Redraw
            }
            KeyCode::Enter if alt || shift => {
                state.insert_char('\n');
                KeyAction::Redraw
            }
            KeyCode::Enter => {
                if let Some((trig, matches)) = active_comp {
                    let idx = state.menu_selected.min(matches.len() - 1);
                    let chosen = &matches[idx];
                    // Pure line-start built-in zero-arg command submits immediately (classic REPL UX).
                    if chosen.kind == CompletionItemKind::Command
                        && !chosen.append_space
                        && trig.at_line_start
                        && state.buf.trim().len() == trig.end_byte.saturating_sub(trig.start_byte)
                    {
                        return KeyAction::Finish(ComposerOutcome::Submit(
                            chosen.insert_text.clone(),
                        ));
                    }
                    if state.accept_selected_completion(&trig, &matches) {
                        return KeyAction::Redraw;
                    }
                }
                if state.buf.trim().is_empty() {
                    KeyAction::Noop
                } else {
                    KeyAction::Finish(ComposerOutcome::Submit(state.buf.clone()))
                }
            }
            KeyCode::Esc => {
                if let Some((trig, _)) = active_comp {
                    state.menu_dismissed_at = Some((trig.start_byte, trig.kind));
                    KeyAction::Redraw
                } else if !state.buf.is_empty() {
                    state.clear();
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('?') if !ctrl && !alt && state.buf.is_empty() => {
                KeyAction::Finish(ComposerOutcome::ShowHelp)
            }
            KeyCode::Tab => {
                if let Some((trig, matches)) = active_comp
                    && state.accept_selected_completion(&trig, &matches)
                {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Down if menu_open => {
                if let Some((_, matches)) = active_comp {
                    state.menu_select_next(matches.len());
                }
                KeyAction::Redraw
            }
            KeyCode::Up if menu_open => {
                if let Some((_, matches)) = active_comp {
                    state.menu_select_prev(matches.len());
                }
                KeyAction::Redraw
            }
            KeyCode::Char('n') if ctrl && menu_open => {
                if let Some((_, matches)) = active_comp {
                    state.menu_select_next(matches.len());
                }
                KeyAction::Redraw
            }
            KeyCode::Char('p') if ctrl && menu_open => {
                if let Some((_, matches)) = active_comp {
                    state.menu_select_prev(matches.len());
                }
                KeyAction::Redraw
            }
            KeyCode::Backspace => {
                if state.backspace() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('h') if ctrl => {
                if state.backspace() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Delete => {
                if state.delete_forward() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Left if ctrl || alt => {
                if state.move_word_left() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Right if ctrl || alt => {
                if state.move_word_right() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('b') if alt => {
                if state.move_word_left() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('f') if alt => {
                if state.move_word_right() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Left => {
                if state.move_left() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Right => {
                if state.move_right() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Home => {
                if state.move_home() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::End => {
                if state.move_end() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('a') if ctrl => {
                if state.move_home() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('e') if ctrl => {
                if state.move_end() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('u') if ctrl => {
                if state.kill_to_start() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('k') if ctrl => {
                if state.kill_to_end() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char('w') if ctrl => {
                if state.kill_word_backward() {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Up => {
                if state.history_prev(&self.history) {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Down => {
                if state.history_next(&self.history) {
                    KeyAction::Redraw
                } else {
                    KeyAction::Noop
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                state.insert_char(c);
                KeyAction::Redraw
            }
            _ => KeyAction::Noop,
        }
    }
}

enum KeyAction {
    Redraw,
    Noop,
    Finish(ComposerOutcome),
}

struct RawModeGuard;

impl RawModeGuard {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut out = io::stdout();
        let _ = queue!(out, EnableBracketedPaste);
        let _ = out.flush();
        Ok(Self)
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let mut out = io::stdout();
        let _ = queue!(out, DisableBracketedPaste, Show);
        let _ = out.flush();
        let _ = terminal::disable_raw_mode();
    }
}

#[derive(Default)]
struct DrawState {
    has_drawn: bool,
    cursor_row_offset: u16,
}

impl DrawState {
    fn render(
        &mut self,
        stdout: &mut io::Stdout,
        renderer: &UiRenderer,
        prompt_str: &str,
        base_status_vars: &BTreeMap<String, String>,
        completion: &ComposerCompletionContext,
        state: &mut EditorState,
    ) -> io::Result<()> {
        let (term_cols, term_rows) = terminal::size().unwrap_or((80, 24));
        let cols = (term_cols as usize).max(20);
        let rows = (term_rows as usize).max(8);

        let prompt_w = display_width(prompt_str);
        let layout = layout_input(&state.buf, state.cursor, prompt_w, cols);

        let top_rule = renderer.render_rule(cols);
        let bottom_rule = renderer.render_rule(cols);

        // Decide footer lines: interactive completion dropdown (`@` files / `/` skills & cmds)
        // OR normal status bar.
        let active_comp = state.active_completion(completion);
        let mut footer_lines: Vec<String> = Vec::new();
        if let Some((_, matches)) = active_comp {
            let max_by_term = rows.saturating_sub(layout.lines.len() + 4).max(1);
            let max_visible = renderer
                .spec
                .options
                .completion_max_items
                .max(1)
                .min(max_by_term);
            state.sync_menu_window(matches.len(), max_visible);

            let start = state.menu_scroll;
            let end = (start + max_visible).min(matches.len());
            let render_cols = cols.saturating_sub(1).max(16);
            let label_cap = if render_cols >= 64 {
                36
            } else {
                (render_cols / 2).max(12)
            };
            for (idx, item) in matches[start..end].iter().enumerate() {
                let is_sel = start + idx == state.menu_selected;
                let safe_label = truncate_with_ellipsis(&item.label, label_cap);
                let safe_detail = sanitize_terminal_text(&item.detail);
                let desc = match item.kind {
                    CompletionItemKind::Skill => format!("[skill] {safe_detail}"),
                    CompletionItemKind::Directory => "[dir]".to_string(),
                    CompletionItemKind::File => format!("[file] {safe_detail}"),
                    CompletionItemKind::Command => safe_detail,
                };
                footer_lines.push(renderer.render_completion_item(
                    &safe_label,
                    &desc,
                    is_sel,
                    render_cols,
                ));
            }
            let above = start;
            let below = matches.len().saturating_sub(end);
            if above > 0 || below > 0 {
                let more = renderer.render_completion_more(above, below, render_cols);
                if !more.is_empty() {
                    footer_lines.push(more);
                }
            }
        } else {
            let status_bar = renderer.render_status_bar(cols, base_status_vars);
            if !status_bar.is_empty() {
                footer_lines.push(status_bar);
            }
        }

        let mut frame: Vec<u8> = Vec::with_capacity(1024);
        queue!(frame, Hide)?;
        if self.has_drawn && self.cursor_row_offset > 0 {
            queue!(frame, MoveUp(self.cursor_row_offset))?;
        }
        queue!(frame, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;

        // Row 0: top rule
        frame.extend_from_slice(top_rule.as_bytes());
        frame.extend_from_slice(b"\r\n");

        // Rows 1..=input_rows: prompt + wrapped input lines
        let indent = " ".repeat(prompt_w);
        for (idx, line) in layout.lines.iter().enumerate() {
            if idx == 0 {
                frame.extend_from_slice(prompt_str.as_bytes());
            } else {
                frame.extend_from_slice(indent.as_bytes());
            }
            frame.extend_from_slice(line.as_bytes());
            frame.extend_from_slice(b"\r\n");
        }

        // Row input_rows + 1: bottom rule
        frame.extend_from_slice(bottom_rule.as_bytes());

        // Footer rows (either completion dropdown lines or bottom status bar)
        for line in &footer_lines {
            frame.extend_from_slice(b"\r\n");
            frame.extend_from_slice(line.as_bytes());
        }

        // Move cursor from the last printed row back up to the active input cell.
        let last_row = (layout.lines.len() + 1 + footer_lines.len()) as u16;
        let target_row = (layout.cursor_row + 1) as u16;
        let move_up = last_row.saturating_sub(target_row);
        if move_up > 0 {
            queue!(frame, MoveUp(move_up))?;
        }
        queue!(frame, MoveToColumn(layout.cursor_col as u16), Show)?;

        stdout.write_all(&frame)?;
        stdout.flush()?;

        self.has_drawn = true;
        self.cursor_row_offset = target_row;
        Ok(())
    }

    fn clear(&mut self, stdout: &mut io::Stdout) -> io::Result<()> {
        if !self.has_drawn {
            return Ok(());
        }
        let mut frame: Vec<u8> = Vec::with_capacity(64);
        if self.cursor_row_offset > 0 {
            queue!(frame, MoveUp(self.cursor_row_offset))?;
        }
        queue!(
            frame,
            MoveToColumn(0),
            Clear(ClearType::FromCursorDown),
            Show
        )?;
        stdout.write_all(&frame)?;
        stdout.flush()?;
        self.has_drawn = false;
        self.cursor_row_offset = 0;
        Ok(())
    }
}

struct InputLayout {
    lines: Vec<String>,
    /// 0-indexed row inside `lines`
    cursor_row: usize,
    /// 0-indexed terminal column (including prompt width)
    cursor_col: usize,
}

/// Soft-wrap `buf` into display lines fitting strictly inside `cols - 1` columns
/// (leaving 1 column spare prevents VT100 deferred-wrap cursor ambiguity) and
/// compute the exact `(cursor_row, cursor_col)` for byte offset `cursor`.
fn layout_input(buf: &str, cursor: usize, prompt_w: usize, cols: usize) -> InputLayout {
    let max_col = cols.saturating_sub(1).max(prompt_w + 1);
    let mut lines: Vec<String> = vec![String::new()];
    let mut row = 0usize;
    let mut col = prompt_w;
    let mut cursor_row = 0usize;
    let mut cursor_col = prompt_w;
    let mut found_cursor = false;

    for (idx, ch) in buf.char_indices() {
        if idx == cursor {
            cursor_row = row;
            cursor_col = col;
            found_cursor = true;
        }
        if ch == '\n' {
            lines.push(String::new());
            row += 1;
            col = prompt_w;
            continue;
        }
        let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
        if col + cw > max_col && col > prompt_w {
            lines.push(String::new());
            row += 1;
            col = prompt_w;
        }
        lines[row].push(ch);
        col += cw;
    }

    if !found_cursor {
        cursor_row = row;
        cursor_col = col.min(cols.saturating_sub(1));
    }

    InputLayout {
        lines,
        cursor_row,
        cursor_col,
    }
}

type CachedCompletion = (
    u64,
    usize,
    u64,
    Option<(usize, CompletionTriggerKind)>,
    Option<(CompletionTrigger, Vec<CompletionItem>)>,
);

struct EditorState {
    buf: String,
    buf_rev: u64,
    cursor: usize,
    history_idx: Option<usize>,
    draft: String,
    menu_selected: usize,
    menu_scroll: usize,
    menu_dismissed_at: Option<(usize, CompletionTriggerKind)>,
    comp_cache: Option<CachedCompletion>,
}

impl EditorState {
    fn new() -> Self {
        Self {
            buf: String::new(),
            buf_rev: 0,
            cursor: 0,
            history_idx: None,
            draft: String::new(),
            menu_selected: 0,
            menu_scroll: 0,
            menu_dismissed_at: None,
            comp_cache: None,
        }
    }

    fn bump_buf_rev(&mut self) {
        self.buf_rev = self.buf_rev.wrapping_add(1);
        self.comp_cache = None;
    }

    fn reset_menu(&mut self) {
        self.menu_selected = 0;
        self.menu_scroll = 0;
        self.menu_dismissed_at = None;
    }

    fn reset_menu_selection(&mut self) {
        self.menu_selected = 0;
        self.menu_scroll = 0;
    }

    fn active_completion(
        &mut self,
        ctx: &ComposerCompletionContext,
    ) -> Option<(CompletionTrigger, Vec<CompletionItem>)> {
        let idx_ver = ctx.version();
        if let Some((rev, cur, ver, dism, ref res)) = self.comp_cache
            && rev == self.buf_rev
            && cur == self.cursor
            && ver == idx_ver
            && dism == self.menu_dismissed_at
        {
            return res.clone();
        }
        let computed = (|| {
            let trig = detect_completion_trigger(&self.buf, self.cursor)?;
            if self.menu_dismissed_at == Some((trig.start_byte, trig.kind)) {
                return None;
            }
            let items = match trig.kind {
                CompletionTriggerKind::File => ctx.complete_files(&trig.query, 40),
                CompletionTriggerKind::Slash => ctx.skills.complete_slash(
                    &trig.query,
                    repl_slash_commands(),
                    trig.at_line_start,
                    40,
                ),
            };
            if items.is_empty() {
                None
            } else {
                Some((trig, items))
            }
        })();
        self.comp_cache = Some((
            self.buf_rev,
            self.cursor,
            idx_ver,
            self.menu_dismissed_at,
            computed.clone(),
        ));
        computed
    }

    fn menu_select_next(&mut self, len: usize) {
        if len == 0 {
            return;
        }
        let cur = self.menu_selected.min(len - 1);
        self.menu_selected = (cur + 1) % len;
    }

    fn menu_select_prev(&mut self, len: usize) {
        if len == 0 {
            return;
        }
        let cur = self.menu_selected.min(len - 1);
        self.menu_selected = if cur == 0 { len - 1 } else { cur - 1 };
    }

    fn sync_menu_window(&mut self, total: usize, max_visible: usize) {
        if total == 0 {
            self.menu_selected = 0;
            self.menu_scroll = 0;
            return;
        }
        if self.menu_selected >= total {
            self.menu_selected = total - 1;
        }
        if self.menu_selected < self.menu_scroll {
            self.menu_scroll = self.menu_selected;
        } else if self.menu_selected >= self.menu_scroll + max_visible {
            self.menu_scroll = self.menu_selected + 1 - max_visible;
        }
        let max_scroll = total.saturating_sub(max_visible);
        if self.menu_scroll > max_scroll {
            self.menu_scroll = max_scroll;
        }
    }

    fn accept_selected_completion(
        &mut self,
        trigger: &CompletionTrigger,
        matches: &[CompletionItem],
    ) -> bool {
        if matches.is_empty() {
            return false;
        }
        let idx = self.menu_selected.min(matches.len() - 1);
        let chosen = &matches[idx];
        let (next, new_cursor) = apply_completion(&self.buf, trigger, chosen);
        let unchanged = next == self.buf && new_cursor == self.cursor;
        if unchanged {
            if chosen.continue_completion {
                return false;
            }
            self.menu_selected = 0;
            self.menu_scroll = 0;
            self.menu_dismissed_at = Some((trigger.start_byte, trigger.kind));
            self.comp_cache = None;
            return true;
        }
        self.buf = next;
        self.cursor = new_cursor;
        self.history_idx = None;
        self.menu_selected = 0;
        self.menu_scroll = 0;
        if chosen.continue_completion {
            self.menu_dismissed_at = None;
        } else {
            self.menu_dismissed_at = detect_completion_trigger(&self.buf, self.cursor)
                .map(|t| (t.start_byte, t.kind));
        }
        self.bump_buf_rev();
        true
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.cursor = 0;
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
    }

    fn insert_char(&mut self, c: char) {
        if c == '\t' {
            self.insert_str("    ");
            return;
        }
        self.buf.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
    }

    fn insert_str(&mut self, s: &str) {
        if s.contains('\t') {
            let expanded = s.replace('\t', "    ");
            self.buf.insert_str(self.cursor, &expanded);
            self.cursor += expanded.len();
        } else {
            self.buf.insert_str(self.cursor, s);
            self.cursor += s.len();
        }
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
    }

    fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let prev = prev_char_boundary(&self.buf, self.cursor);
        self.buf.drain(prev..self.cursor);
        self.cursor = prev;
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
        true
    }

    fn delete_forward(&mut self) -> bool {
        if self.cursor >= self.buf.len() {
            return false;
        }
        let next = next_char_boundary(&self.buf, self.cursor);
        self.buf.drain(self.cursor..next);
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
        true
    }

    fn move_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor = prev_char_boundary(&self.buf, self.cursor);
        self.reset_menu_selection();
        true
    }

    fn move_right(&mut self) -> bool {
        if self.cursor >= self.buf.len() {
            return false;
        }
        self.cursor = next_char_boundary(&self.buf, self.cursor);
        self.reset_menu_selection();
        true
    }

    fn move_word_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let mut pos = self.cursor;
        while pos > 0 {
            let prev = prev_char_boundary(&self.buf, pos);
            let ch = self.buf[prev..pos].chars().next().unwrap();
            if !ch.is_whitespace() {
                break;
            }
            pos = prev;
        }
        while pos > 0 {
            let prev = prev_char_boundary(&self.buf, pos);
            let ch = self.buf[prev..pos].chars().next().unwrap();
            if ch.is_whitespace() {
                break;
            }
            pos = prev;
        }
        if pos == self.cursor {
            return false;
        }
        self.cursor = pos;
        self.reset_menu_selection();
        true
    }

    fn move_word_right(&mut self) -> bool {
        if self.cursor >= self.buf.len() {
            return false;
        }
        let mut pos = self.cursor;
        while pos < self.buf.len() {
            let next = next_char_boundary(&self.buf, pos);
            let ch = self.buf[pos..next].chars().next().unwrap();
            if ch.is_whitespace() {
                break;
            }
            pos = next;
        }
        while pos < self.buf.len() {
            let next = next_char_boundary(&self.buf, pos);
            let ch = self.buf[pos..next].chars().next().unwrap();
            if !ch.is_whitespace() {
                break;
            }
            pos = next;
        }
        if pos == self.cursor {
            return false;
        }
        self.cursor = pos;
        self.reset_menu_selection();
        true
    }

    fn move_home(&mut self) -> bool {
        let line_start = self.buf[..self.cursor]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        if self.cursor == line_start {
            return false;
        }
        self.cursor = line_start;
        self.reset_menu_selection();
        true
    }

    fn move_end(&mut self) -> bool {
        let line_end = self.buf[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.buf.len());
        if self.cursor == line_end {
            return false;
        }
        self.cursor = line_end;
        self.reset_menu_selection();
        true
    }

    fn kill_to_start(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let start = self.buf[..self.cursor]
            .rfind('\n')
            .map(|i| i + 1)
            .unwrap_or(0);
        let from = if start == self.cursor { 0 } else { start };
        self.buf.drain(from..self.cursor);
        self.cursor = from;
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
        true
    }

    fn kill_to_end(&mut self) -> bool {
        if self.cursor >= self.buf.len() {
            return false;
        }
        let line_end = self.buf[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.buf.len());
        let to = if line_end == self.cursor {
            (self.cursor + 1).min(self.buf.len())
        } else {
            line_end
        };
        self.buf.drain(self.cursor..to);
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
        true
    }

    fn kill_word_backward(&mut self) -> bool {
        let orig = self.cursor;
        if !self.move_word_left() {
            return false;
        }
        self.buf.drain(self.cursor..orig);
        self.history_idx = None;
        self.reset_menu();
        self.bump_buf_rev();
        true
    }

    fn history_prev(&mut self, history: &[String]) -> bool {
        if history.is_empty() {
            return false;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = self.buf.clone();
                history.len() - 1
            }
            Some(0) => return false,
            Some(i) => i - 1,
        };
        self.history_idx = Some(next_idx);
        self.buf = history[next_idx].clone();
        self.cursor = self.buf.len();
        self.menu_dismissed_at = detect_completion_trigger(&self.buf, self.cursor)
            .map(|t| (t.start_byte, t.kind));
        self.bump_buf_rev();
        true
    }

    fn history_next(&mut self, history: &[String]) -> bool {
        let Some(idx) = self.history_idx else {
            return false;
        };
        if idx + 1 < history.len() {
            self.history_idx = Some(idx + 1);
            self.buf = history[idx + 1].clone();
        } else {
            self.history_idx = None;
            self.buf = std::mem::take(&mut self.draft);
        }
        self.cursor = self.buf.len();
        self.menu_dismissed_at = detect_completion_trigger(&self.buf, self.cursor)
            .map(|t| (t.start_byte, t.kind));
        self.bump_buf_rev();
        true
    }
}

fn truncate_with_ellipsis(text: &str, max_cols: usize) -> String {
    better_session::truncate_display_width(text, max_cols)
}

fn prev_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.saturating_sub(1);
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn next_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = (idx + 1).min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn read_non_tty(prompt_str: &str) -> io::Result<ComposerOutcome> {
    let mut stdout = io::stdout();
    let _ = stdout.write_all(prompt_str.as_bytes());
    let _ = stdout.flush();
    let mut line = String::new();
    let n = io::stdin().lock().read_line(&mut line)?;
    if n == 0 {
        return Ok(ComposerOutcome::Eof);
    }
    Ok(ComposerOutcome::Submit(
        line.trim_end_matches(['\r', '\n']).to_string(),
    ))
}

fn load_history(path: &Path) -> Vec<String> {
    better_session::load_history_file(path)
}

fn append_history(path: &Path, entry: &str) {
    better_session::append_history_file(path, entry);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_wraps_cjk_and_tracks_cursor() {
        // prompt_w = 2, cols = 10 -> max_col = 9, so 7 cols available per line.
        // "你好世界" = 8 columns -> "你好世" (6 cols, col=8) then "界" wraps to row 1 (col=4).
        let text = "你好世界";
        let layout = layout_input(text, text.len(), 2, 10);
        assert_eq!(layout.lines, vec!["你好世", "界"]);
        assert_eq!(layout.cursor_row, 1);
        assert_eq!(layout.cursor_col, 4);
    }

    #[test]
    fn slash_menu_filters_navigates_scrolls_and_accepts() {
        let mut tree = better_harness::HarnessTree::default_builtin();
        tree.insert(
            "skills/code-check/SKILL.md",
            "---\nname: code-check\ndescription: Check workspace code\ntriggers: [check]\n---\nRun checks.\n",
        )
        .unwrap();
        let ctx = ComposerCompletionContext::from_parts(
            SkillCatalog::from_harness_tree(Some(&tree)),
            WorkspaceFileIndex::from_paths(vec![
                "Cargo.toml".into(),
                "crates/better-tui/src/app.rs".into(),
            ]),
        );

        let mut st = EditorState::new();
        st.insert_str("/");
        let (_, all) = st.active_completion(&ctx).unwrap();
        assert_eq!(all.len(), repl_slash_commands().len() + 1);
        assert_eq!(all[0].label, "/agents");
        assert!(all.iter().any(|c| c.label == "/goal"));
        assert!(all.iter().any(|c| c.label == "/loop"));
        assert!(all.iter().any(|c| c.label == "/tasks"));
        assert!(all.iter().any(|c| c.label == "/code-check"));

        // Navigate down across the 6-item window boundary
        for _ in 0..7 {
            st.menu_select_next(all.len());
            st.sync_menu_window(all.len(), 6);
        }
        assert_eq!(st.menu_selected, 7);
        assert_eq!(st.menu_scroll, 2);

        // Filter to `/mo` -> `/model`
        st.clear();
        st.insert_str("/mo");
        let (trig, m) = st.active_completion(&ctx).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].label, "/model");
        assert!(st.accept_selected_completion(&trig, &m));
        assert_eq!(st.buf, "/model ");
        assert!(st.active_completion(&ctx).is_none());

        // Mid-sentence `@` file path completion + `/skill` completion
        st.clear();
        st.insert_str("review @app");
        let (f_trig, f_items) = st.active_completion(&ctx).unwrap();
        assert_eq!(f_items[0].label, "crates/better-tui/src/app.rs");
        assert!(st.accept_selected_completion(&f_trig, &f_items));
        assert_eq!(st.buf, "review @crates/better-tui/src/app.rs ");

        st.insert_str("with /code");
        let (s_trig, s_items) = st.active_completion(&ctx).unwrap();
        assert_eq!(s_items.len(), 1);
        assert_eq!(s_items[0].label, "/code-check");
        assert!(st.accept_selected_completion(&s_trig, &s_items));
        assert_eq!(st.buf, "review @crates/better-tui/src/app.rs with /code-check ");

        // Already-complete token followed by space: accept dismisses popup instead of returning false (P1-3)
        st.move_left(); // cursor right after `/code-check` before trailing space
        let (done_trig, done_items) = st.active_completion(&ctx).unwrap();
        assert!(st.accept_selected_completion(&done_trig, &done_items));
        assert!(st.active_completion(&ctx).is_none());

        // Mid-line completion before existing whitespace dismisses the menu cleanly (no stuck menu)
        st.clear();
        st.insert_str("review @app and test");
        st.cursor = "review @app".len();
        let (mid_trig, mid_items) = st.active_completion(&ctx).unwrap();
        assert!(st.accept_selected_completion(&mid_trig, &mid_items));
        assert_eq!(st.buf, "review @crates/better-tui/src/app.rs and test");
        assert!(st.active_completion(&ctx).is_none());

        // Out-of-bounds menu_select_prev clamps safely and cursor move resets selection (P1-4)
        st.menu_selected = 99;
        st.menu_select_prev(3);
        assert_eq!(st.menu_selected, 1);
        st.move_left();
        assert_eq!(st.menu_selected, 0);
        assert_eq!(st.menu_scroll, 0);
    }

    #[test]
    fn inline_composer_and_read_input_async_are_send() {
        fn assert_send_static<T: Send + 'static>() {}
        fn assert_send<T: Send>(_: &T) {}

        assert_send_static::<InlineComposer>();
        assert_send_static::<UiRenderer>();

        let dir = tempfile::tempdir().unwrap();
        let composer = InlineComposer::new_with_completion(
            dir.path().join("history.txt"),
            ComposerCompletionContext::default(),
        );
        let renderer = UiRenderer::new(crate::ui_spec::UiSpec::default(), false);
        let fut = composer.read_input_async(
            renderer,
            "> ".to_string(),
            BTreeMap::new(),
            Some(|| false),
            Some(|_typing: bool| {}),
        );
        assert_send(&fut);
    }

    #[tokio::test]
    async fn spawn_blocking_roundtrip_and_nested_block_on_work_on_current_thread() {
        let dir = tempfile::tempdir().unwrap();
        let mut composer = InlineComposer::new_with_completion(
            dir.path().join("history.txt"),
            ComposerCompletionContext::default(),
        );
        composer.push_history("hello");
        let renderer = UiRenderer::new(crate::ui_spec::UiSpec::default(), false);

        // On `#[tokio::test]` (current_thread runtime), `block_in_place` would panic,
        // whereas `spawn_blocking` safely supports ownership roundtrip, concurrent async
        // progress, and nested `Handle::current().block_on(...)` (used by `/provider`).
        let (tx, rx) = tokio::sync::oneshot::channel::<&'static str>();
        let bg = tokio::spawn(async move {
            tokio::task::yield_now().await;
            let _ = tx.send("ready");
        });

        let (composer, renderer, msg) = tokio::task::spawn_blocking(move || {
            let val = tokio::runtime::Handle::current()
                .block_on(rx)
                .expect("async sender should complete on current_thread runtime");
            let prompt = renderer.render_prompt("test-model", "test-provider", ".");
            assert!(!prompt.is_empty());
            (composer, renderer, val)
        })
        .await
        .expect("blocking task should join cleanly");

        bg.await.unwrap();
        assert_eq!(msg, "ready");
        assert_eq!(composer.history, vec!["hello".to_string()]);
        assert!(!renderer.is_mid_stream());
    }

    #[test]
    fn repl_composer_completes_external_parent_and_absolute_paths() {
        let root = tempfile::tempdir().unwrap();
        let workdir = root.path().join("repo");
        let sibling = root.path().join("outside");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();
        std::fs::write(sibling.join("notes.md"), "# notes").unwrap();

        let ctx = ComposerCompletionContext::new(workdir, SkillCatalog::default());
        let mut st = EditorState::new();
        st.insert_str("read @..");
        let (trig, items) = st.active_completion(&ctx).unwrap();
        assert_eq!(items[0].label, "../");
        assert!(st.accept_selected_completion(&trig, &items));
        assert_eq!(st.buf, "read @../");

        // Trigger async external scan of parent dir and wait for version bump.
        let mut found_sibling = false;
        for _ in 0..40 {
            if let Some((_, list)) = st.active_completion(&ctx)
                && list.iter().any(|it| it.label == "../outside/")
            {
                found_sibling = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(found_sibling, "expected ../outside/ from external REPL completion");

        // Absolute path completion also resolves files outside workdir.
        st.clear();
        st.insert_str(&format!("read @{}/not", sibling.display()));
        let mut found_abs = false;
        for _ in 0..40 {
            if let Some((_, list)) = st.active_completion(&ctx)
                && list
                    .iter()
                    .any(|it| it.label == format!("{}/notes.md", sibling.display()))
            {
                found_abs = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(found_abs, "expected absolute external path from REPL completion");
    }
}
