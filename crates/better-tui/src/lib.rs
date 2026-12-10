//! Better TUI (`better tui`) — Direction A ("Lunar Surface") full-screen workspace.
//!
//! Features:
//! - Collapsible left tree sidebar (`Sessions / Subagents / Tasks / Inbox / External IPC Peers`)
//! - Borderless dark layered surfaces inspired by LunarVim + Better teal accents
//! - Vertical split panes to watch `lead` and live streaming subagents side by side
//! - Live Task Board (`board.json`) & Mailbox (`inboxes/*.json`) + IPC inbox tab
//! - Genuine interactive floating PTY terminal (`Ctrl+\`, powered by `portable-pty` + `vt100`)

pub mod app;
pub mod keymap;
pub mod markdown;
pub mod media;
pub mod pty;
pub mod render;
pub mod sessions;
pub mod state;
pub mod theme;
pub mod transcript;

pub use app::run_tui;
pub use sessions::{TuiLaunchConfig, TuiResumeOverrides};
