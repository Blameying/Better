//! Shared frontend foundation for Better.
//!
//! # Dual-Frontend Positioning
//! Better ships two first-class terminal frontends over the unified runtime (`better-team::SessionHandle`
//! + `SessionSupervisor` + `better-protocol`):
//!
//! - **`better tui`** (`better-tui`): Primary full-screen multi-session workbench featuring a
//!   retained per-pane `TranscriptBuffer` with block render caching, split panes, collapsible
//!   sidebar tree, floating interactive PTY shell, HD image preview, and Task Board / Inbox views.
//! - **`better`** (`better-cli` inline REPL): Lightweight single-session scrolling terminal using
//!   append-only stdout streaming (`UiRenderer` + `MarkdownStreamRenderer`), native terminal
//!   scrollback and selection, and declarative `ui.toml` theming.
//!
//! Because TUI is a retained block-list layout while REPL is an append-only stdout stream, each
//! frontend owns its own presentation buffer. `better-ui` extracts the shared frontend layers that
//! must never drift across frontends:
//!
//! - [`markdown`]: Renderer-agnostic CommonMark/GFM IR (`parse_markdown`), ANSI/OSC52 sanitization,
//!   and shared `syntect` syntax highlighting (`CodeHighlighter`).
//! - [`commands`]: Single source of truth for Slash command definitions, completion metadata,
//!   arity/scope validation, and `/help` documentation across both REPL and TUI.
//! - [`keymap`]: Zero-dependency Vim-style key-sequence parser and prefix Trie for multi-level
//!   `<leader>` / `<C-w>` chords and LunarVim-style `which-key` popups.

pub mod commands;
pub mod keymap;
pub mod markdown;
