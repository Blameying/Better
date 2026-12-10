//! LunarVim-style Normal-mode multi-level keymap tree and `which-key` popup state for `better-tui`.

use better_ui::keymap::{KeyChord, KeyMods, KeySpec, KeymapTrie};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::state::PendingPrefix;

/// Delay before opening the `which-key` popup after pressing `<leader>` or `<C-w>`.
/// Fast sequences typed within this window execute without flashing the popup.
pub const WHICH_KEY_DELAY: Duration = Duration::from_millis(200);

/// Unified semantic UI actions dispatched from global shortcuts, Normal-mode single keys /
/// `Ctrl`/`Alt` chords, and the multi-level `KeymapTrie` (`<leader>` / `<C-w>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction {
    ToggleTree,
    ToggleTreeFold,
    ToggleDetails,
    ClosePane,
    OpenAutonomyManager,
    RequestQuit,
    OpenHelp,
    NewSession,
    OpenHistoricalSession,
    RenameSession,
    CloseSession,
    OpenProviderPicker,
    SplitSideBySide,
    SplitStacked,
    ResetLayoutSizes,
    FocusLeft,
    FocusDownOrInput,
    FocusUp,
    FocusRight,
    ResizeHorizontal(i16),
    VerticalNavOrResize(bool),
    SwitchTabWorkspace,
    SwitchTabBoardInbox,
    ToggleTab,
    EnterInsertMode,
    StopCurrentTarget,
    OpenImagePreview,
    AttachClipboardImage,
    ClearPendingImages,
    ToggleFloatingShell,
    RefreshAndRedraw,
    JumpToAlert,
    DismissTopAlert,
}

/// Active multi-level prefix state and `which-key` visibility lifecycle.
#[derive(Debug, Clone, Default)]
pub struct WhichKeyState {
    path: Vec<KeyChord>,
    started_at: Option<Instant>,
    visible: bool,
}

impl WhichKeyState {
    pub fn is_active(&self) -> bool {
        !self.path.is_empty()
    }

    pub fn path(&self) -> &[KeyChord] {
        &self.path
    }

    /// Returns `true` when the LunarVim-style bottom `which-key` popup should be rendered.
    pub fn is_popup_visible(&self) -> bool {
        self.is_active()
            && (self.visible || self.started_at.is_some_and(|t| t.elapsed() >= WHICH_KEY_DELAY))
    }

    /// Promote an active pending prefix to visible once [`WHICH_KEY_DELAY`] has elapsed.
    /// Returns `true` when visibility transitioned from hidden -> visible (requiring a redraw).
    pub fn promote_if_due(&mut self) -> bool {
        self.promote_if_due_at(Instant::now())
    }

    /// Deterministic timestamped variant of [`Self::promote_if_due`] for on-demand timer scheduling.
    pub fn promote_if_due_at(&mut self, now: Instant) -> bool {
        if self.is_active()
            && !self.visible
            && self
                .started_at
                .is_some_and(|t| now.saturating_duration_since(t) >= WHICH_KEY_DELAY)
        {
            self.visible = true;
            true
        } else {
            false
        }
    }

    /// Return the instant when a hidden pending prefix should promote to a visible `which-key`
    /// popup, or `None` when inactive or already visible.
    pub fn popup_deadline(&self) -> Option<Instant> {
        if self.is_active() && !self.visible {
            self.started_at.map(|t| t + WHICH_KEY_DELAY)
        } else {
            None
        }
    }

    /// Start a new root prefix (e.g. `<leader>` or `<C-w>`), arming the 200ms popup delay.
    pub fn begin(&mut self, root: KeyChord) {
        self.path.clear();
        self.path.push(root);
        self.started_at = Some(Instant::now());
        self.visible = false;
    }

    /// Drill down one level into a sub-group (keeping the popup immediately visible once opened).
    pub fn push(&mut self, chord: KeyChord) {
        if self.is_popup_visible() {
            self.visible = true;
        }
        self.path.push(chord);
    }

    /// Pop one level (`<BS>`). Returns `true` if still active at a parent prefix, `false` if closed.
    pub fn pop_level(&mut self) -> bool {
        self.path.pop();
        if self.path.is_empty() {
            self.started_at = None;
            self.visible = false;
            false
        } else {
            true
        }
    }

    /// Cancel and close the active prefix / `which-key` state.
    pub fn clear(&mut self) {
        self.path.clear();
        self.started_at = None;
        self.visible = false;
    }

    /// Explicitly force popup visibility (e.g. deterministic render tests without sleeping 200ms).
    pub fn show_now(&mut self) {
        if self.is_active() {
            self.visible = true;
        }
    }

    /// Map the root chord to the compact statusline pill (`SPACE…` / `C-w…`).
    pub fn root_prefix(&self) -> Option<PendingPrefix> {
        let first = *self.path.first()?;
        if first == tui_keymap().leader() {
            Some(PendingPrefix::LeaderSpace)
        } else if first == KeyChord::ctrl('w') {
            Some(PendingPrefix::CtrlW)
        } else {
            None
        }
    }
}

/// Convert a `crossterm` [`KeyEvent`] into a backend-agnostic [`KeyChord`] for Trie lookup.
pub fn key_event_to_chord(key: KeyEvent) -> Option<KeyChord> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    let key_spec = match key.code {
        KeyCode::Char(c) => {
            let normalized = if ctrl { c.to_ascii_lowercase() } else { c };
            KeySpec::Char(normalized)
        }
        KeyCode::Enter => KeySpec::Enter,
        KeyCode::Esc => KeySpec::Esc,
        KeyCode::Backspace => KeySpec::Backspace,
        KeyCode::Tab => KeySpec::Tab,
        KeyCode::BackTab => KeySpec::BackTab,
        KeyCode::Up => KeySpec::Up,
        KeyCode::Down => KeySpec::Down,
        KeyCode::Left => KeySpec::Left,
        KeyCode::Right => KeySpec::Right,
        KeyCode::Home => KeySpec::Home,
        KeyCode::End => KeySpec::End,
        KeyCode::Delete => KeySpec::Delete,
        KeyCode::F(n) => KeySpec::F(n),
        _ => return None,
    };
    Some(KeyChord {
        key: key_spec,
        mods: KeyMods { ctrl, alt },
    })
}

/// Single canonical Normal-mode prefix Trie (`<leader>` = `Space`, plus `<C-w>`).
pub fn tui_keymap() -> &'static KeymapTrie<UiAction> {
    static MAP: OnceLock<KeymapTrie<UiAction>> = OnceLock::new();
    MAP.get_or_init(build_default_tui_keymap)
}

fn build_default_tui_keymap() -> KeymapTrie<UiAction> {
    let mut trie = KeymapTrie::new(KeyChord::space());

    // Top-level high-frequency `<leader>` direct actions.
    trie.bind("<leader> e", "Explorer", UiAction::ToggleTree, 1)
        .expect("valid binding");
    trie.bind("<leader> c", "Close Pane", UiAction::ClosePane, 2)
        .expect("valid binding");
    trie.bind(
        "<leader> g",
        "Goals & Loops",
        UiAction::OpenAutonomyManager,
        3,
    )
    .expect("valid binding");
    trie.bind("<leader> q", "Quit", UiAction::RequestQuit, 4)
        .expect("valid binding");
    trie.bind("<leader> ?", "Help", UiAction::OpenHelp, 5)
        .expect("valid binding");
    trie.bind(
        "<leader> <Space>",
        "Toggle Fold",
        UiAction::ToggleTreeFold,
        6,
    )
    .expect("valid binding");

    // `+Sessions` (`<leader> s ...`)
    trie.bind_group("<leader> s", "+Sessions", 10)
        .expect("valid group");
    trie.bind("<leader> s n", "New Session", UiAction::NewSession, 1)
        .expect("valid binding");
    trie.bind(
        "<leader> s o",
        "Open / Resume",
        UiAction::OpenHistoricalSession,
        2,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> s r",
        "Rename Session",
        UiAction::RenameSession,
        3,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> s x",
        "Close Session",
        UiAction::CloseSession,
        4,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> s p",
        "Switch Provider",
        UiAction::OpenProviderPicker,
        5,
    )
    .expect("valid binding");

    // `+Window` (`<leader> w ...`)
    trie.bind_group("<leader> w", "+Window", 20)
        .expect("valid group");
    trie.bind(
        "<leader> w v",
        "Split Vertical",
        UiAction::SplitSideBySide,
        1,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> w s",
        "Split Stacked",
        UiAction::SplitStacked,
        2,
    )
    .expect("valid binding");
    trie.bind("<leader> w c", "Close Pane", UiAction::ClosePane, 3)
        .expect("valid binding");
    trie.bind(
        "<leader> w =",
        "Reset Sizes",
        UiAction::ResetLayoutSizes,
        4,
    )
    .expect("valid binding");
    trie.bind("<leader> w h", "Focus Left", UiAction::FocusLeft, 5)
        .expect("valid binding");
    trie.bind(
        "<leader> w j",
        "Focus Down / Input",
        UiAction::FocusDownOrInput,
        6,
    )
    .expect("valid binding");
    trie.bind("<leader> w k", "Focus Up", UiAction::FocusUp, 7)
        .expect("valid binding");
    trie.bind("<leader> w l", "Focus Right", UiAction::FocusRight, 8)
        .expect("valid binding");

    // `+View` (`<leader> v ...`)
    trie.bind_group("<leader> v", "+View", 30)
        .expect("valid group");
    trie.bind(
        "<leader> v 1",
        "Workspace Tab",
        UiAction::SwitchTabWorkspace,
        1,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> v 2",
        "Board & Inbox",
        UiAction::SwitchTabBoardInbox,
        2,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> v e",
        "Toggle Explorer",
        UiAction::ToggleTree,
        3,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> v p",
        "Image Preview",
        UiAction::OpenImagePreview,
        4,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> v t",
        "Floating Shell",
        UiAction::ToggleFloatingShell,
        5,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> v r",
        "Refresh & Redraw",
        UiAction::RefreshAndRedraw,
        6,
    )
    .expect("valid binding");

    // `+Alerts` (`<leader> a ...`)
    trie.bind_group("<leader> a", "+Alerts", 40)
        .expect("valid group");
    trie.bind(
        "<leader> a n",
        "Jump to Alert",
        UiAction::JumpToAlert,
        1,
    )
    .expect("valid binding");
    trie.bind(
        "<leader> a d",
        "Dismiss Alert",
        UiAction::DismissTopAlert,
        2,
    )
    .expect("valid binding");

    // `<C-w>` Vim window prefix (visible canonical keys + hidden arrow/Ctrl-key aliases).
    trie.bind("<C-w> h", "Focus Left", UiAction::FocusLeft, 1)
        .expect("valid binding");
    trie.bind(
        "<C-w> j",
        "Focus Down / Input",
        UiAction::FocusDownOrInput,
        2,
    )
    .expect("valid binding");
    trie.bind("<C-w> k", "Focus Up", UiAction::FocusUp, 3)
        .expect("valid binding");
    trie.bind("<C-w> l", "Focus Right", UiAction::FocusRight, 4)
        .expect("valid binding");
    trie.bind(
        "<C-w> v",
        "Split Vertical",
        UiAction::SplitSideBySide,
        5,
    )
    .expect("valid binding");
    trie.bind("<C-w> s", "Split Stacked", UiAction::SplitStacked, 6)
        .expect("valid binding");
    trie.bind("<C-w> c", "Close Pane", UiAction::ClosePane, 7)
        .expect("valid binding");
    trie.bind("<C-w> =", "Reset Sizes", UiAction::ResetLayoutSizes, 8)
        .expect("valid binding");

    trie.bind_hidden("<C-w> <Left>", UiAction::FocusLeft)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <C-h>", UiAction::FocusLeft)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <Down>", UiAction::FocusDownOrInput)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <C-j>", UiAction::FocusDownOrInput)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <Up>", UiAction::FocusUp)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <C-k>", UiAction::FocusUp)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <Right>", UiAction::FocusRight)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <C-l>", UiAction::FocusRight)
        .expect("valid alias");
    trie.bind_hidden("<C-w> w", UiAction::FocusRight)
        .expect("valid alias");
    trie.bind_hidden("<C-w> <C-w>", UiAction::FocusRight)
        .expect("valid alias");
    trie.bind_hidden("<C-w> q", UiAction::ClosePane)
        .expect("valid alias");

    trie
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_ui::keymap::TrieStep;

    #[test]
    fn default_tui_keymap_resolves_all_groups_and_hidden_aliases() {
        let km = tui_keymap();
        let top = km.entries_at(&[KeyChord::space()]);
        assert_eq!(top.len(), 10);
        // Direct actions appear first, followed by `+Group` entries.
        assert!(top.iter().take(6).all(|e| !e.is_group));
        assert!(top.iter().skip(6).all(|e| e.is_group));
        let group_labels: Vec<&str> = top
            .iter()
            .filter(|e| e.is_group)
            .map(|e| e.label.as_str())
            .collect();
        assert_eq!(group_labels, vec!["+Sessions", "+Window", "+View", "+Alerts"]);

        assert_eq!(
            km.resolve(&[KeyChord::space(), KeyChord::char('s'), KeyChord::char('n')]),
            TrieStep::Exact(UiAction::NewSession)
        );
        assert_eq!(
            km.resolve(&[KeyChord::space(), KeyChord::char('v'), KeyChord::char('t')]),
            TrieStep::Exact(UiAction::ToggleFloatingShell)
        );
        assert_eq!(
            km.resolve(&[KeyChord::ctrl('w'), KeyChord::ctrl('w')]),
            TrieStep::Exact(UiAction::FocusRight)
        );
        assert_eq!(km.entries_at(&[KeyChord::ctrl('w')]).len(), 8);
    }

    #[test]
    fn which_key_state_handles_delay_drill_down_and_backspace_pop() {
        let mut wk = WhichKeyState::default();
        assert!(!wk.is_active());
        assert!(!wk.is_popup_visible());

        wk.begin(KeyChord::space());
        assert!(wk.is_active());
        assert!(!wk.is_popup_visible());
        assert_eq!(wk.root_prefix(), Some(PendingPrefix::LeaderSpace));

        wk.show_now();
        assert!(wk.is_popup_visible());

        wk.push(KeyChord::char('s'));
        assert!(wk.is_popup_visible());
        assert_eq!(wk.path().len(), 2);

        // First `<BS>` returns from `<leader> s` to `<leader>` while keeping popup visible.
        assert!(wk.pop_level());
        assert_eq!(wk.path().len(), 1);
        assert!(wk.is_popup_visible());

        // Second `<BS>` at root closes the popup cleanly.
        assert!(!wk.pop_level());
        assert!(!wk.is_active());
        assert!(!wk.is_popup_visible());
    }
}
