//! Interactive floating PTY terminal manager (`portable-pty` + `vt100`).
//! Supports multiple shell tabs, non-blocking writer queue, live ANSI/UTF-8 rendering,
//! race-free resize, scrollback navigation, bracketed paste, process-group cleanup,
//! and full interactive programs (`vim`, `htop`, `git add -p`, `zsh`) with zero `unsafe`.

use anyhow::{Context, Result, anyhow};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use portable_pty::{Child, CommandBuilder, MasterPty, PtySize, native_pty_system};
use ratatui::style::{Color, Modifier, Style};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

use crate::transcript::sanitize_single_line;

const PTY_SCROLLBACK_LEN: usize = 1000;
const PTY_WRITE_QUEUE_CAP: usize = 256;
const PTY_REAP_LIMIT: Duration = Duration::from_secs(2);

/// Guards a spawned `Child` during `PtyTab::spawn` so partial-init failures never leak a shell.
struct ChildInitGuard(Option<Box<dyn Child + Send + Sync>>);

impl ChildInitGuard {
    fn new(child: Box<dyn Child + Send + Sync>) -> Self {
        Self(Some(child))
    }

    fn take(&mut self) -> Option<Box<dyn Child + Send + Sync>> {
        self.0.take()
    }
}

impl Drop for ChildInitGuard {
    fn drop(&mut self) {
        if let Some(child) = self.0.take() {
            let _ = terminate_and_reap_async(child, None);
        }
    }
}

/// Signal the shell's process group (Unix) and reap the child on a background thread so
/// teardown never stalls the Tokio executor or leaves orphan foreground processes holding
/// the slave PTY FD open. Stdio on `kill` is redirected to null so `ESRCH` never corrupts
/// the live alternate screen.
fn terminate_and_reap_async(
    mut child: Box<dyn Child + Send + Sync>,
    pgid: Option<u32>,
) -> Option<JoinHandle<()>> {
    let target_pgid = pgid.or_else(|| child.process_id());
    std::thread::Builder::new()
        .name("better-pty-reap".to_string())
        .spawn(move || {
            #[cfg(unix)]
            if let Some(pid) = target_pgid
                && pid > 1
            {
                let neg = format!("-{pid}");
                let _ = std::process::Command::new("kill")
                    .args(["-HUP", &neg])
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                // Give the shell up to 250ms to flush history and exit cleanly on SIGHUP
                // before escalating to SIGKILL.
                let grace_deadline = Instant::now() + Duration::from_millis(250);
                let mut exited = false;
                while Instant::now() < grace_deadline {
                    match child.try_wait() {
                        Ok(Some(_)) | Err(_) => {
                            exited = true;
                            break;
                        }
                        Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                    }
                }
                if !exited {
                    let _ = std::process::Command::new("kill")
                        .args(["-KILL", &neg])
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status();
                }
            }
            let _ = child.kill();
            let deadline = Instant::now() + PTY_REAP_LIMIT;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) | Err(_) => break,
                    Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                }
            }
        })
        .ok()
}

/// Single live interactive PTY tab backed by a real OS pseudoterminal and `vt100::Parser`.
pub struct PtyTab {
    pub id: usize,
    pub dir_label: String,
    pub title: String,
    pub cwd: PathBuf,
    master: Option<Box<dyn MasterPty + Send>>,
    write_tx: Option<SyncSender<Vec<u8>>>,
    child: Option<Box<dyn Child + Send + Sync>>,
    pgid: Option<u32>,
    parser: Arc<Mutex<vt100::Parser>>,
    exited: Arc<AtomicBool>,
    shutdown_done: AtomicBool,
    rows: u16,
    cols: u16,
}

impl PtyTab {
    pub fn spawn(
        id: usize,
        dir_label: String,
        cwd: PathBuf,
        rows: u16,
        cols: u16,
        wakeup: Arc<Notify>,
    ) -> Result<Self> {
        let rows = rows.max(4);
        let cols = cols.max(20);
        let pty_system = native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .context("failed to open pseudoterminal")?;

        let shell = default_shell();
        let shell_name = sanitize_single_line(
            Path::new(&shell)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("sh"),
        );
        let clean_label = sanitize_single_line(&dir_label);
        let title = format!("{id}: {shell_name} · {clean_label}");

        let mut cmd = CommandBuilder::new(&shell);
        if cwd.is_dir() {
            cmd.cwd(&cwd);
        }
        cmd.env("TERM", "xterm-256color");
        cmd.env("COLORTERM", "truecolor");

        let child = pair
            .slave
            .spawn_command(cmd)
            .with_context(|| format!("failed to spawn interactive shell `{shell}`"))?;
        drop(pair.slave);

        let pgid = child.process_id();
        let mut child_guard = ChildInitGuard::new(child);

        let mut reader = pair
            .master
            .try_clone_reader()
            .context("failed to clone PTY reader")?;
        let mut writer = pair
            .master
            .take_writer()
            .context("failed to acquire PTY writer")?;

        let parser = Arc::new(Mutex::new(vt100::Parser::new(rows, cols, PTY_SCROLLBACK_LEN)));
        let exited = Arc::new(AtomicBool::new(false));

        // Dedicated non-blocking writer thread so a stalled PTY child (e.g., Ctrl+S XOFF)
        // can never freeze the TUI event loop.
        let (write_tx, write_rx) = mpsc::sync_channel::<Vec<u8>>(PTY_WRITE_QUEUE_CAP);
        std::thread::Builder::new()
            .name(format!("better-pty-wr-{id}"))
            .spawn(move || {
                while let Ok(chunk) = write_rx.recv() {
                    if writer.write_all(&chunk).is_err() {
                        break;
                    }
                    let _ = writer.flush();
                }
            })
            .context("failed to spawn PTY writer thread")?;

        let parser_bg = Arc::clone(&parser);
        let exited_bg = Arc::clone(&exited);
        std::thread::Builder::new()
            .name(format!("better-pty-rd-{id}"))
            .spawn(move || {
                let mut buf = [0u8; 8192];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => {
                            exited_bg.store(true, Ordering::Release);
                            wakeup.notify_one();
                            break;
                        }
                        Ok(n) => {
                            if let Ok(mut guard) = parser_bg.lock() {
                                guard.process(&buf[..n]);
                            }
                            wakeup.notify_one();
                        }
                        Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                        Err(_) => {
                            exited_bg.store(true, Ordering::Release);
                            wakeup.notify_one();
                            break;
                        }
                    }
                }
            })
            .context("failed to spawn PTY reader thread")?;

        Ok(Self {
            id,
            dir_label: clean_label,
            title,
            cwd,
            master: Some(pair.master),
            write_tx: Some(write_tx),
            child: child_guard.take(),
            pgid,
            parser,
            exited,
            shutdown_done: AtomicBool::new(false),
            rows,
            cols,
        })
    }

    pub fn is_exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    pub fn size(&self) -> (u16, u16) {
        (self.rows, self.cols)
    }

    pub fn scrollback_offset(&self) -> usize {
        self.parser
            .lock()
            .map(|p| p.screen().scrollback())
            .unwrap_or(0)
    }

    pub fn scroll_back(&mut self, delta: usize) {
        if let Ok(mut guard) = self.parser.lock() {
            let cur = guard.screen().scrollback();
            guard.set_scrollback(cur.saturating_add(delta).min(PTY_SCROLLBACK_LEN));
        }
    }

    pub fn scroll_forward(&mut self, delta: usize) {
        if let Ok(mut guard) = self.parser.lock() {
            let cur = guard.screen().scrollback();
            guard.set_scrollback(cur.saturating_sub(delta));
        }
    }

    pub fn reset_scrollback(&mut self) {
        if let Ok(mut guard) = self.parser.lock()
            && guard.screen().scrollback() != 0
        {
            guard.set_scrollback(0);
        }
    }

    pub fn resize(&mut self, rows: u16, cols: u16) {
        let rows = rows.max(4);
        let cols = cols.max(20);
        if rows == self.rows && cols == self.cols {
            return;
        }
        self.rows = rows;
        self.cols = cols;
        // Resize parser BEFORE sending SIGWINCH via master.resize so child redraws
        // are never parsed against stale dimensions.
        if let Ok(mut guard) = self.parser.lock() {
            guard.set_size(rows, cols);
        }
        if let Some(ref master) = self.master {
            let _ = master.resize(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            });
        }
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() || self.is_exited() {
            return Ok(());
        }
        self.reset_scrollback();
        if let Some(ref tx) = self.write_tx {
            match tx.try_send(bytes.to_vec()) {
                Ok(()) | Err(TrySendError::Full(_)) => Ok(()),
                Err(TrySendError::Disconnected(_)) => {
                    self.exited.store(true, Ordering::Release);
                    Ok(())
                }
            }
        } else {
            Ok(())
        }
    }

    /// Forward pasted text, honoring `bracketed_paste` mode when enabled by the inner program.
    pub fn write_paste(&mut self, text: &str) -> Result<()> {
        if text.is_empty() || self.is_exited() {
            return Ok(());
        }
        let bracketed = self
            .parser
            .lock()
            .map(|p| p.screen().bracketed_paste())
            .unwrap_or(false);
        if bracketed {
            let safe = sanitize_bracketed_paste(text);
            let mut payload = Vec::with_capacity(safe.len() + 12);
            payload.extend_from_slice(b"\x1b[200~");
            payload.extend_from_slice(safe.as_bytes());
            payload.extend_from_slice(b"\x1b[201~");
            self.write_bytes(&payload)
        } else {
            self.write_bytes(text.as_bytes())
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Result<()> {
        let app_cursor = self
            .parser
            .lock()
            .map(|p| p.screen().application_cursor())
            .unwrap_or(false);
        let bytes = encode_key_event(key, app_cursor);
        self.write_bytes(&bytes)
    }

    pub fn with_screen<R>(&self, f: impl FnOnce(&vt100::Screen) -> R) -> Option<R> {
        self.parser.lock().ok().map(|p| f(p.screen()))
    }

    /// Idempotent teardown returning the background reaper handle so full TUI exit can
    /// await process-group cleanup before `std::process::exit`.
    pub fn shutdown_with_handle(&mut self) -> Option<JoinHandle<()>> {
        if self.shutdown_done.swap(true, Ordering::AcqRel) {
            return None;
        }
        self.exited.store(true, Ordering::Release);
        self.write_tx.take();
        self.master.take();
        self.child
            .take()
            .and_then(|child| terminate_and_reap_async(child, self.pgid))
    }

    /// Idempotent, non-blocking teardown for tab close and `Drop`.
    pub fn shutdown(&mut self) {
        let _ = self.shutdown_with_handle();
    }
}

impl Drop for PtyTab {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Manages the floating PTY terminal's visibility and tabs.
pub struct FloatingPtyManager {
    pub visible: bool,
    pub tabs: Vec<PtyTab>,
    pub active: usize,
    next_id: usize,
    last_rows: u16,
    last_cols: u16,
    wakeup: Arc<Notify>,
}

impl FloatingPtyManager {
    pub fn new(wakeup: Arc<Notify>) -> Self {
        Self {
            visible: false,
            tabs: Vec::new(),
            active: 0,
            next_id: 1,
            last_rows: 24,
            last_cols: 96,
            wakeup,
        }
    }

    pub fn has_live_tab(&self) -> bool {
        self.tabs.iter().any(|t| !t.is_exited())
    }

    pub fn active_tab(&self) -> Option<&PtyTab> {
        self.tabs.get(self.active)
    }

    pub fn active_tab_mut(&mut self) -> Option<&mut PtyTab> {
        self.tabs.get_mut(self.active)
    }

    /// Toggle visibility. Spawns an initial shell tab lazily on first open.
    pub fn toggle(&mut self, default_cwd: &Path, rows: u16, cols: u16) -> Result<bool> {
        self.last_rows = rows.max(4);
        self.last_cols = cols.max(20);
        if self.visible {
            self.visible = false;
            return Ok(false);
        }
        if self.tabs.is_empty() {
            self.open_tab(None, default_cwd.to_path_buf(), self.last_rows, self.last_cols)?;
        } else {
            self.resize_all(self.last_rows, self.last_cols);
        }
        self.visible = true;
        Ok(true)
    }

    /// Open a new shell tab rooted at `cwd` and bring the floating PTY to front.
    pub fn open_tab(
        &mut self,
        label: Option<String>,
        cwd: PathBuf,
        rows: u16,
        cols: u16,
    ) -> Result<()> {
        let rows = rows.max(4);
        let cols = cols.max(20);
        self.last_rows = rows;
        self.last_cols = cols;
        let id = self.next_id;
        self.next_id += 1;
        let dir_label = label.unwrap_or_else(|| {
            cwd.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(".")
                .to_string()
        });
        let tab = PtyTab::spawn(id, dir_label, cwd, rows, cols, Arc::clone(&self.wakeup))?;
        self.tabs.push(tab);
        self.active = self.tabs.len() - 1;
        self.visible = true;
        Ok(())
    }

    /// Restart the active tab if its shell has exited, preserving its clean tab ID & label.
    pub fn restart_active_tab(&mut self) -> Result<()> {
        let (id, cwd, dir_label) = match self.tabs.get(self.active) {
            Some(tab) => (tab.id, tab.cwd.clone(), tab.dir_label.clone()),
            None => return Err(anyhow!("no active PTY tab")),
        };
        let replacement = PtyTab::spawn(
            id,
            dir_label,
            cwd,
            self.last_rows,
            self.last_cols,
            Arc::clone(&self.wakeup),
        )?;
        self.tabs[self.active] = replacement;
        Ok(())
    }

    pub fn next_tab(&mut self) {
        if !self.tabs.is_empty() {
            self.active = (self.active + 1) % self.tabs.len();
        }
    }

    pub fn prev_tab(&mut self) {
        if !self.tabs.is_empty() {
            self.active = if self.active == 0 {
                self.tabs.len() - 1
            } else {
                self.active - 1
            };
        }
    }

    pub fn close_active_tab(&mut self) {
        if self.tabs.is_empty() {
            self.visible = false;
            return;
        }
        let mut removed = self.tabs.remove(self.active);
        removed.shutdown();
        if self.tabs.is_empty() {
            self.active = 0;
            self.visible = false;
        } else if self.active >= self.tabs.len() {
            self.active = self.tabs.len() - 1;
        }
    }

    pub fn resize_all(&mut self, rows: u16, cols: u16) {
        self.last_rows = rows.max(4);
        self.last_cols = cols.max(20);
        for tab in &mut self.tabs {
            tab.resize(self.last_rows, self.last_cols);
        }
    }

    pub fn shutdown_all(&mut self) {
        let handles: Vec<JoinHandle<()>> = self
            .tabs
            .iter_mut()
            .filter_map(PtyTab::shutdown_with_handle)
            .collect();
        self.tabs.clear();
        self.visible = false;
        for h in handles {
            let _ = h.join();
        }
    }
}

/// Fixed-point sanitizer stripping both 7-bit (`ESC [`) and 8-bit C1 (`0x9b`) bracketed-paste
/// start/end markers so nested splice payloads (e.g. `"\x1b[\x1b[201~201~"`) cannot escape paste mode.
pub fn sanitize_bracketed_paste(text: &str) -> String {
    const MARKERS: [&str; 4] = ["\x1b[201~", "\x1b[200~", "\u{009b}201~", "\u{009b}200~"];
    let mut safe = text.to_string();
    loop {
        let mut changed = false;
        for marker in MARKERS {
            if safe.contains(marker) {
                safe = safe.replace(marker, "");
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    safe
}

fn default_shell() -> String {
    #[cfg(windows)]
    {
        std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".to_string())
    }
    #[cfg(not(windows))]
    {
        std::env::var("SHELL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "/bin/sh".to_string())
    }
}

fn xterm_modifier_code(mods: KeyModifiers) -> Option<u8> {
    let mut code = 1u8;
    if mods.contains(KeyModifiers::SHIFT) {
        code += 1;
    }
    if mods.contains(KeyModifiers::ALT) {
        code += 2;
    }
    if mods.contains(KeyModifiers::CONTROL) {
        code += 4;
    }
    (code > 1).then_some(code)
}

fn push_csi_letter(out: &mut Vec<u8>, letter: u8, mods: KeyModifiers, app_cursor: bool) {
    if let Some(m) = xterm_modifier_code(mods) {
        out.extend_from_slice(format!("\x1b[1;{m}{}", letter as char).as_bytes());
    } else if app_cursor {
        out.extend_from_slice(&[0x1b, b'O', letter]);
    } else {
        out.extend_from_slice(&[0x1b, b'[', letter]);
    }
}

fn push_csi_tilde(out: &mut Vec<u8>, num: u8, mods: KeyModifiers) {
    if let Some(m) = xterm_modifier_code(mods) {
        out.extend_from_slice(format!("\x1b[{num};{m}~").as_bytes());
    } else {
        out.extend_from_slice(format!("\x1b[{num}~").as_bytes());
    }
}

fn push_fn_key(out: &mut Vec<u8>, n: u8, mods: KeyModifiers) {
    match n {
        1..=4 => {
            let letter = b'P' + (n - 1);
            if let Some(m) = xterm_modifier_code(mods) {
                out.extend_from_slice(format!("\x1b[1;{m}{}", letter as char).as_bytes());
            } else {
                out.extend_from_slice(&[0x1b, b'O', letter]);
            }
        }
        5 => push_csi_tilde(out, 15, mods),
        6 => push_csi_tilde(out, 17, mods),
        7 => push_csi_tilde(out, 18, mods),
        8 => push_csi_tilde(out, 19, mods),
        9 => push_csi_tilde(out, 20, mods),
        10 => push_csi_tilde(out, 21, mods),
        11 => push_csi_tilde(out, 23, mods),
        12 => push_csi_tilde(out, 24, mods),
        _ => {}
    }
}

/// Convert a `crossterm::event::KeyEvent` into VT100/xterm bytes for the PTY child.
pub fn encode_key_event(key: KeyEvent, app_cursor: bool) -> Vec<u8> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);

    let mut out = Vec::new();
    match key.code {
        KeyCode::Char(c) => {
            if ctrl {
                let ctrl_byte = match c.to_ascii_lowercase() {
                    ch @ 'a'..='z' => Some((ch as u8) - b'a' + 1),
                    ' ' | '@' | '2' => Some(0x00),
                    '[' | '3' => Some(0x1b),
                    ']' | '5' => Some(0x1d),
                    '^' | '6' => Some(0x1e),
                    '_' | '7' | '/' => Some(0x1f),
                    '8' | '?' => Some(0x7f),
                    _ => None,
                };
                if let Some(b) = ctrl_byte {
                    if alt {
                        out.push(0x1b);
                    }
                    out.push(b);
                }
                return out;
            }
            if alt {
                out.push(0x1b);
            }
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
        KeyCode::Enter => {
            if alt {
                out.push(0x1b);
            }
            out.push(b'\r');
        }
        KeyCode::Backspace => {
            if alt {
                out.push(0x1b);
            }
            out.push(if ctrl { 0x08 } else { 0x7f });
        }
        KeyCode::Tab => {
            if shift {
                out.extend_from_slice(b"\x1b[Z");
            } else {
                out.push(b'\t');
            }
        }
        KeyCode::BackTab => out.extend_from_slice(b"\x1b[Z"),
        KeyCode::Esc => out.push(0x1b),
        KeyCode::Up => push_csi_letter(&mut out, b'A', key.modifiers, app_cursor),
        KeyCode::Down => push_csi_letter(&mut out, b'B', key.modifiers, app_cursor),
        KeyCode::Right => push_csi_letter(&mut out, b'C', key.modifiers, app_cursor),
        KeyCode::Left => push_csi_letter(&mut out, b'D', key.modifiers, app_cursor),
        KeyCode::Home => push_csi_letter(&mut out, b'H', key.modifiers, app_cursor),
        KeyCode::End => push_csi_letter(&mut out, b'F', key.modifiers, app_cursor),
        KeyCode::Insert => push_csi_tilde(&mut out, 2, key.modifiers),
        KeyCode::Delete => push_csi_tilde(&mut out, 3, key.modifiers),
        KeyCode::PageUp => push_csi_tilde(&mut out, 5, key.modifiers),
        KeyCode::PageDown => push_csi_tilde(&mut out, 6, key.modifiers),
        KeyCode::F(n) => push_fn_key(&mut out, n, key.modifiers),
        _ => {}
    }
    out
}

/// Convert a `vt100::Cell` into a `ratatui::style::Style`.
pub fn vt100_cell_style(cell: &vt100::Cell, default_fg: Color, default_bg: Color) -> Style {
    let mut fg = map_vt_color(cell.fgcolor(), default_fg);
    let mut bg = map_vt_color(cell.bgcolor(), default_bg);
    if cell.inverse() {
        std::mem::swap(&mut fg, &mut bg);
    }
    let mut style = Style::default().fg(fg).bg(bg);
    if cell.bold() {
        style = style.add_modifier(Modifier::BOLD);
    }
    if cell.italic() {
        style = style.add_modifier(Modifier::ITALIC);
    }
    if cell.underline() {
        style = style.add_modifier(Modifier::UNDERLINED);
    }
    style
}

fn map_vt_color(c: vt100::Color, fallback: Color) -> Color {
    match c {
        vt100::Color::Default => fallback,
        vt100::Color::Idx(i) => Color::Indexed(i),
        vt100::Color::Rgb(r, g, b) => Color::Rgb(r, g, b),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_ctrl_arrows_backspace_and_fkeys() {
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL), false),
            vec![0x03]
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Backspace, KeyModifiers::CONTROL), false),
            vec![0x08]
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Char('?'), KeyModifiers::CONTROL), false),
            vec![0x7f]
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Right, KeyModifiers::CONTROL), false),
            b"\x1b[1;5C".to_vec()
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::F(1), KeyModifiers::SHIFT), false),
            b"\x1b[1;2P".to_vec()
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::F(5), KeyModifiers::CONTROL), false),
            b"\x1b[15;5~".to_vec()
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Char('9'), KeyModifiers::CONTROL), false),
            Vec::<u8>::new()
        );
        assert_eq!(
            encode_key_event(KeyEvent::new(KeyCode::Char('中'), KeyModifiers::NONE), false),
            "中".as_bytes().to_vec()
        );
    }

    #[test]
    fn sanitize_bracketed_paste_blocks_nested_splice_and_c1_breakout() {
        let nested = "\x1b[\x1b[201~201~rm -rf /tmp/x\r";
        let clean = sanitize_bracketed_paste(nested);
        assert!(!clean.contains("\x1b[201~"));
        assert!(!clean.contains("\x1b[200~"));

        let c1_nested = "\u{009b}\u{009b}201~201~evil\r";
        let clean_c1 = sanitize_bracketed_paste(c1_nested);
        assert!(!clean_c1.contains("\u{009b}201~"));
    }

    #[test]
    fn pty_sanitizes_title_and_executes_command() {
        let notify = Arc::new(Notify::new());
        let cwd = std::env::temp_dir();
        let mut tab =
            PtyTab::spawn(1, "evil\x1b]52;c;abc\x07dir".into(), cwd, 12, 60, notify).unwrap();
        assert!(!tab.title.contains('\x1b'));
        tab.write_bytes(b"echo BETTER_PTY_OK\r").unwrap();
        let mut found = false;
        for _ in 0..40 {
            if let Some(contents) = tab.with_screen(|s| s.contents())
                && contents.contains("BETTER_PTY_OK")
            {
                found = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        tab.shutdown();
        assert!(found, "PTY output did not contain BETTER_PTY_OK");
    }
}
