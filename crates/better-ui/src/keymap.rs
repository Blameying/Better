//! Zero-dependency Vim-style key-sequence parser and prefix Trie for `which-key` menus.
//!
//! Parses Vim key notation such as `<leader> s n`, `<leader>fn`, `<C-w> v`, `<Space>`, `<BS>`,
//! and `<Esc>` into normalized [`KeyChord`] sequences and stores them in a prefix [`KeymapTrie`]
//! that drives both command dispatch and multi-column `which-key` popup hints.

use std::collections::BTreeMap;

/// Backend-agnostic key identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum KeySpec {
    Char(char),
    Enter,
    Esc,
    Backspace,
    Tab,
    BackTab,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Delete,
    F(u8),
}

/// Modifier flags normalized for terminal shortcuts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct KeyMods {
    pub ctrl: bool,
    pub alt: bool,
}

/// Single normalized key press (key + modifiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KeyChord {
    pub key: KeySpec,
    pub mods: KeyMods,
}

impl KeyChord {
    pub const fn plain(key: KeySpec) -> Self {
        Self {
            key,
            mods: KeyMods {
                ctrl: false,
                alt: false,
            },
        }
    }

    pub const fn char(c: char) -> Self {
        Self::plain(KeySpec::Char(c))
    }

    pub const fn ctrl(c: char) -> Self {
        Self {
            key: KeySpec::Char(c.to_ascii_lowercase()),
            mods: KeyMods {
                ctrl: true,
                alt: false,
            },
        }
    }

    pub const fn space() -> Self {
        Self::char(' ')
    }

    /// Format this chord as a concise keycap label inside a `which-key` grid.
    pub fn key_label(&self) -> String {
        let base = match self.key {
            KeySpec::Char(' ') => "Space".to_string(),
            KeySpec::Char(c) => c.to_string(),
            KeySpec::Enter => "CR".to_string(),
            KeySpec::Esc => "Esc".to_string(),
            KeySpec::Backspace => "BS".to_string(),
            KeySpec::Tab => "Tab".to_string(),
            KeySpec::BackTab => "S-Tab".to_string(),
            KeySpec::Up => "Up".to_string(),
            KeySpec::Down => "Down".to_string(),
            KeySpec::Left => "Left".to_string(),
            KeySpec::Right => "Right".to_string(),
            KeySpec::Home => "Home".to_string(),
            KeySpec::End => "End".to_string(),
            KeySpec::Delete => "Del".to_string(),
            KeySpec::F(n) => format!("F{n}"),
        };
        match (self.mods.ctrl, self.mods.alt) {
            (false, false) => base,
            (true, false) => format!("<C-{base}>"),
            (false, true) => format!("<A-{base}>"),
            (true, true) => format!("<C-A-{base}>"),
        }
    }

    /// Format this chord inside a bottom breadcrumb trail (`<leader>`, `<C-w>`, `s`, ...).
    pub fn breadcrumb_token(&self, leader: KeyChord, is_root: bool) -> String {
        if is_root && *self == leader {
            return "<leader>".to_string();
        }
        match (self.key, self.mods.ctrl, self.mods.alt) {
            (KeySpec::Char(' '), false, false) => "<Space>".to_string(),
            (KeySpec::Char(c), false, false) => c.to_string(),
            _ => {
                let lbl = self.key_label();
                if lbl.starts_with('<') && lbl.ends_with('>') {
                    lbl
                } else {
                    format!("<{lbl}>")
                }
            }
        }
    }
}

/// Parse a Vim-style key sequence such as `"<leader> s n"`, `"<leader>fn"`, `"<C-w> v"`, or `"g g"`.
///
/// Whitespace outside `<...>` acts as an optional token separator (use `<Space>` or `<leader>` to
/// bind a literal space key).
pub fn parse_vim_sequence(spec: &str, leader: KeyChord) -> Result<Vec<KeyChord>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = spec.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if ch == '<' {
            let start = i + 1;
            let mut end = None;
            for (j, &c) in chars.iter().enumerate().skip(start) {
                if c == '>' {
                    end = Some(j);
                    break;
                }
            }
            let Some(close_idx) = end else {
                return Err(format!("unclosed angle-bracket key token in `{spec}`"));
            };
            let inner: String = chars[start..close_idx].iter().collect();
            let chord = parse_angle_token(&inner, leader)?;
            out.push(chord);
            i = close_idx + 1;
        } else {
            out.push(KeyChord::char(ch));
            i += 1;
        }
    }

    if out.is_empty() {
        return Err("key sequence cannot be empty".to_string());
    }
    Ok(out)
}

fn parse_angle_token(raw: &str, leader: KeyChord) -> Result<KeyChord, String> {
    let token = raw.trim();
    if token.is_empty() {
        return Err("empty `<>` key token".to_string());
    }
    if token.eq_ignore_ascii_case("leader") {
        return Ok(leader);
    }

    let mut mods = KeyMods::default();
    let mut shift = false;
    let mut rest = token;
    loop {
        if let Some(after) = strip_prefix_ci(rest, "C-")
            .or_else(|| strip_prefix_ci(rest, "Ctrl-"))
            .or_else(|| strip_prefix_ci(rest, "Control-"))
        {
            mods.ctrl = true;
            rest = after;
            continue;
        }
        if let Some(after) = strip_prefix_ci(rest, "A-")
            .or_else(|| strip_prefix_ci(rest, "Alt-"))
            .or_else(|| strip_prefix_ci(rest, "M-"))
        {
            mods.alt = true;
            rest = after;
            continue;
        }
        if let Some(after) = strip_prefix_ci(rest, "S-").or_else(|| strip_prefix_ci(rest, "Shift-"))
        {
            shift = true;
            rest = after;
            continue;
        }
        break;
    }

    let mut key = if rest.eq_ignore_ascii_case("space") || rest.eq_ignore_ascii_case("spc") {
        KeySpec::Char(' ')
    } else if rest.eq_ignore_ascii_case("lt") {
        KeySpec::Char('<')
    } else if rest.eq_ignore_ascii_case("gt") {
        KeySpec::Char('>')
    } else if rest.eq_ignore_ascii_case("bar") {
        KeySpec::Char('|')
    } else if rest.eq_ignore_ascii_case("cr")
        || rest.eq_ignore_ascii_case("enter")
        || rest.eq_ignore_ascii_case("return")
    {
        KeySpec::Enter
    } else if rest.eq_ignore_ascii_case("esc") || rest.eq_ignore_ascii_case("escape") {
        KeySpec::Esc
    } else if rest.eq_ignore_ascii_case("bs") || rest.eq_ignore_ascii_case("backspace") {
        KeySpec::Backspace
    } else if rest.eq_ignore_ascii_case("tab") {
        KeySpec::Tab
    } else if rest.eq_ignore_ascii_case("backtab") {
        KeySpec::BackTab
    } else if rest.eq_ignore_ascii_case("up") {
        KeySpec::Up
    } else if rest.eq_ignore_ascii_case("down") {
        KeySpec::Down
    } else if rest.eq_ignore_ascii_case("left") {
        KeySpec::Left
    } else if rest.eq_ignore_ascii_case("right") {
        KeySpec::Right
    } else if rest.eq_ignore_ascii_case("home") {
        KeySpec::Home
    } else if rest.eq_ignore_ascii_case("end") {
        KeySpec::End
    } else if rest.eq_ignore_ascii_case("del") || rest.eq_ignore_ascii_case("delete") {
        KeySpec::Delete
    } else if let Some(num) = strip_prefix_ci(rest, "F").and_then(|n| n.parse::<u8>().ok())
        && (1..=12).contains(&num)
    {
        KeySpec::F(num)
    } else {
        let mut cs = rest.chars();
        match (cs.next(), cs.next()) {
            (Some(c), None) => {
                let normalized = if mods.ctrl { c.to_ascii_lowercase() } else { c };
                KeySpec::Char(normalized)
            }
            _ => return Err(format!("unknown key token `<{raw}>`")),
        }
    };

    if shift {
        key = match key {
            KeySpec::Tab => KeySpec::BackTab,
            KeySpec::Char(c) => {
                let normalized = if mods.ctrl {
                    c.to_ascii_lowercase()
                } else {
                    c.to_ascii_uppercase()
                };
                KeySpec::Char(normalized)
            }
            _ => return Err(format!("unsupported shifted key token `<{raw}>`")),
        };
    }

    Ok(KeyChord { key, mods })
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    if s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// One visible entry inside a `which-key` popup grid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhichKeyEntry {
    pub chord: KeyChord,
    pub key_label: String,
    pub label: String,
    pub is_group: bool,
    pub order: u16,
}

/// Resolution outcome for a typed key sequence in [`KeymapTrie`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrieStep<A> {
    /// Sequence resolved cleanly to a bound leaf action.
    Exact(A),
    /// Sequence is a valid prefix with child bindings (keep waiting / show `which-key`).
    Pending,
    /// Sequence does not match any bound prefix or action.
    NoMatch,
}

#[derive(Debug, Clone)]
struct TrieNode<A> {
    action: Option<A>,
    label: Option<String>,
    order: u16,
    hidden: bool,
    children: BTreeMap<KeyChord, TrieNode<A>>,
}

impl<A> Default for TrieNode<A> {
    fn default() -> Self {
        Self {
            action: None,
            label: None,
            order: u16::MAX,
            hidden: false,
            children: BTreeMap::new(),
        }
    }
}

impl<A> TrieNode<A> {
    fn has_visible_descendant(&self) -> bool {
        self.children.values().any(|child| {
            (!child.hidden && child.action.is_some()) || child.has_visible_descendant()
        })
    }
}

/// Prefix Trie storing multi-key Vim bindings and `which-key` group metadata.
#[derive(Debug, Clone)]
pub struct KeymapTrie<A> {
    leader: KeyChord,
    root: TrieNode<A>,
}

impl<A: Clone> KeymapTrie<A> {
    pub fn new(leader: KeyChord) -> Self {
        Self {
            leader,
            root: TrieNode::default(),
        }
    }

    pub fn leader(&self) -> KeyChord {
        self.leader
    }

    fn check_conflict(&self, seq: &str, chords: &[KeyChord], as_group: bool) -> Result<(), String> {
        let mut cur = &self.root;
        for &chord in &chords[..chords.len().saturating_sub(1)] {
            if let Some(next) = cur.children.get(&chord) {
                if next.action.is_some() {
                    return Err(format!(
                        "binding `{seq}` conflicts with an existing leaf action at a shorter prefix"
                    ));
                }
                cur = next;
            } else {
                return Ok(());
            }
        }
        if let Some(&last) = chords.last()
            && let Some(target) = cur.children.get(&last)
        {
            if as_group && target.action.is_some() {
                return Err(format!(
                    "group `{seq}` conflicts with an existing leaf action"
                ));
            }
            if !as_group && !target.children.is_empty() {
                return Err(format!(
                    "binding `{seq}` conflicts with an existing prefix group"
                ));
            }
        }
        Ok(())
    }

    /// Register a visible group label (automatically prefixed with `+` if omitted) for a prefix
    /// such as `"<leader> s"` (`"+Sessions"`).
    pub fn bind_group(&mut self, seq: &str, group_name: &str, order: u16) -> Result<(), String> {
        let chords = parse_vim_sequence(seq, self.leader)?;
        self.check_conflict(seq, &chords, true)?;
        let node = self.node_mut(&chords);
        let formatted = if group_name.starts_with('+') {
            group_name.to_string()
        } else {
            format!("+{group_name}")
        };
        node.label = Some(formatted);
        node.order = order;
        node.hidden = false;
        Ok(())
    }

    /// Register a visible leaf action at `seq` (e.g. `"<leader> s n"` -> `"New Session"`).
    pub fn bind(
        &mut self,
        seq: &str,
        label: &str,
        action: A,
        order: u16,
    ) -> Result<(), String> {
        let chords = parse_vim_sequence(seq, self.leader)?;
        self.check_conflict(seq, &chords, false)?;
        let node = self.node_mut(&chords);
        node.action = Some(action);
        node.label = Some(label.to_string());
        node.order = order;
        node.hidden = false;
        Ok(())
    }

    /// Register an alias leaf action that dispatches normally without appearing in `which-key`.
    pub fn bind_hidden(&mut self, seq: &str, action: A) -> Result<(), String> {
        let chords = parse_vim_sequence(seq, self.leader)?;
        self.check_conflict(seq, &chords, false)?;
        let node = self.node_mut(&chords);
        node.action = Some(action);
        if node.label.is_none() {
            node.hidden = true;
        }
        Ok(())
    }

    /// Resolve `path` to an exact action, an intermediate prefix, or no match.
    pub fn resolve(&self, path: &[KeyChord]) -> TrieStep<A> {
        if path.is_empty() {
            return TrieStep::NoMatch;
        }
        let Some(node) = self.node_at(path) else {
            return TrieStep::NoMatch;
        };
        if !node.children.is_empty() {
            TrieStep::Pending
        } else if let Some(ref action) = node.action {
            TrieStep::Exact(action.clone())
        } else {
            TrieStep::NoMatch
        }
    }

    /// Return `true` when `path` is a registered non-empty prefix node.
    pub fn has_prefix(&self, path: &[KeyChord]) -> bool {
        !path.is_empty()
            && self
                .node_at(path)
                .is_some_and(|node| !node.children.is_empty())
    }

    /// List visible `which-key` child entries at `path`, ordered with direct actions first and
    /// `+Group` submenus grouped cleanly afterward (matching LunarVim's `which-key` layout).
    pub fn entries_at(&self, path: &[KeyChord]) -> Vec<WhichKeyEntry> {
        let Some(node) = self.node_at(path) else {
            return Vec::new();
        };
        let mut out: Vec<WhichKeyEntry> = node
            .children
            .iter()
            .filter_map(|(&chord, child)| {
                if child.hidden {
                    return None;
                }
                let is_group = child.has_visible_descendant();
                let label = if is_group {
                    child
                        .label
                        .clone()
                        .unwrap_or_else(|| "+More".to_string())
                } else if child.action.is_some() {
                    child.label.clone()?
                } else {
                    return None;
                };
                Some(WhichKeyEntry {
                    chord,
                    key_label: chord.key_label(),
                    label,
                    is_group,
                    order: child.order,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            a.is_group
                .cmp(&b.is_group)
                .then_with(|| a.order.cmp(&b.order))
                .then_with(|| a.key_label.cmp(&b.key_label))
        });
        out
    }

    /// Format the active prefix trail for the bottom breadcrumb bar (e.g. `"<leader> s"`).
    pub fn format_breadcrumb(&self, path: &[KeyChord]) -> String {
        path.iter()
            .enumerate()
            .map(|(idx, chord)| chord.breadcrumb_token(self.leader, idx == 0))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn node_at(&self, path: &[KeyChord]) -> Option<&TrieNode<A>> {
        let mut cur = &self.root;
        for chord in path {
            cur = cur.children.get(chord)?;
        }
        Some(cur)
    }

    fn node_mut(&mut self, path: &[KeyChord]) -> &mut TrieNode<A> {
        let mut cur = &mut self.root;
        for &chord in path {
            cur = cur.children.entry(chord).or_default();
        }
        cur
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vim_sequences_with_leader_modifiers_and_compact_forms() {
        let leader = KeyChord::space();
        assert_eq!(
            parse_vim_sequence("<leader> f n", leader).unwrap(),
            vec![KeyChord::space(), KeyChord::char('f'), KeyChord::char('n')]
        );
        assert_eq!(
            parse_vim_sequence("<leader>fn", leader).unwrap(),
            vec![KeyChord::space(), KeyChord::char('f'), KeyChord::char('n')]
        );
        assert_eq!(
            parse_vim_sequence("<C-w> <Left>", leader).unwrap(),
            vec![KeyChord::ctrl('w'), KeyChord::plain(KeySpec::Left)]
        );
        assert_eq!(
            parse_vim_sequence("<leader> <Space>", leader).unwrap(),
            vec![KeyChord::space(), KeyChord::space()]
        );
        assert_eq!(
            parse_vim_sequence("<leader> <lt> <gt> <bar>", leader).unwrap(),
            vec![
                KeyChord::space(),
                KeyChord::char('<'),
                KeyChord::char('>'),
                KeyChord::char('|'),
            ]
        );
        assert_eq!(
            parse_vim_sequence("<S-C-x> <S-A-x> <S-C-Tab>", leader).unwrap(),
            vec![
                KeyChord::ctrl('x'),
                KeyChord {
                    key: KeySpec::Char('X'),
                    mods: KeyMods {
                        ctrl: false,
                        alt: true,
                    },
                },
                KeyChord {
                    key: KeySpec::BackTab,
                    mods: KeyMods {
                        ctrl: true,
                        alt: false,
                    },
                },
            ]
        );
        assert!(parse_vim_sequence("<unclosed", leader).is_err());
        assert!(parse_vim_sequence("   ", leader).is_err());
    }

    #[test]
    fn trie_rejects_prefix_collisions_and_omits_empty_or_hidden_only_groups() {
        let mut trie: KeymapTrie<&'static str> = KeymapTrie::new(KeyChord::space());
        trie.bind("<leader> e", "Explorer", "toggle_tree", 1)
            .unwrap();
        // Cannot bind a child under an existing leaf or turn an existing leaf into a group.
        assert!(trie.bind("<leader> e x", "Conflict", "x", 1).is_err());
        assert!(trie.bind_group("<leader> e", "+Explorer", 1).is_err());

        trie.bind_group("<leader> s", "+Sessions", 2).unwrap();
        trie.bind("<leader> s n", "New", "new", 1).unwrap();
        // Cannot overwrite an existing prefix group with a leaf action.
        assert!(trie.bind("<leader> s", "Conflict", "s", 1).is_err());

        // Empty group and hidden-only group must not appear in `entries_at`.
        trie.bind_group("<leader> x", "+Empty", 3).unwrap();
        trie.bind_hidden("<leader> h a", "hidden_act").unwrap();
        let entries = trie.entries_at(&[KeyChord::space()]);
        let keys: Vec<&str> = entries.iter().map(|e| e.key_label.as_str()).collect();
        assert_eq!(keys, vec!["e", "s"]);
    }

    #[test]
    fn trie_resolves_multi_level_groups_hides_aliases_and_formats_breadcrumbs() {
        let mut trie: KeymapTrie<&'static str> = KeymapTrie::new(KeyChord::space());
        trie.bind("<leader> e", "Explorer", "toggle_tree", 1)
            .unwrap();
        trie.bind_group("<leader> s", "Sessions", 10).unwrap();
        trie.bind("<leader> s n", "New Session", "new_session", 1)
            .unwrap();
        trie.bind("<leader> s o", "Open / Resume", "open_session", 2)
            .unwrap();
        trie.bind_hidden("<C-w> <C-h>", "focus_left").unwrap();
        trie.bind("<C-w> h", "Focus Left", "focus_left", 1).unwrap();

        let p1 = vec![KeyChord::space()];
        assert_eq!(trie.resolve(&p1), TrieStep::Pending);
        assert_eq!(trie.format_breadcrumb(&p1), "<leader>");
        let top = trie.entries_at(&p1);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].key_label, "e");
        assert!(!top[0].is_group);
        assert_eq!(top[1].key_label, "s");
        assert!(top[1].is_group);
        assert_eq!(top[1].label, "+Sessions");

        let p2 = vec![KeyChord::space(), KeyChord::char('s')];
        assert_eq!(trie.resolve(&p2), TrieStep::Pending);
        assert_eq!(trie.format_breadcrumb(&p2), "<leader> s");
        assert_eq!(trie.entries_at(&p2).len(), 2);

        let p3 = vec![KeyChord::space(), KeyChord::char('s'), KeyChord::char('n')];
        assert_eq!(trie.resolve(&p3), TrieStep::Exact("new_session"));

        let cw = vec![KeyChord::ctrl('w')];
        assert_eq!(trie.format_breadcrumb(&cw), "<C-w>");
        // Hidden alias `<C-w> <C-h>` dispatches cleanly without cluttering `which-key`.
        assert_eq!(trie.entries_at(&cw).len(), 1);
        assert_eq!(
            trie.resolve(&[KeyChord::ctrl('w'), KeyChord::ctrl('h')]),
            TrieStep::Exact("focus_left")
        );
    }
}
