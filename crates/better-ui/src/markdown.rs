//! Renderer-agnostic CommonMark + GFM Markdown IR and shared `syntect` syntax highlighting.
//!
//! All decoded text is sanitized against raw ANSI escapes, OSC52 sequences, and C0/C1 control
//! characters at parse time so neither `better-tui` (Ratatui) nor `better-cli` (ANSI streaming
//! REPL) can suffer terminal-escape injection from untrusted Markdown or HTML character references.

use better_session::{sanitize_terminal_multiline, sanitize_terminal_text};
use pulldown_cmark::{Alignment, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use std::sync::OnceLock;
use syntect::easy::HighlightLines;
use syntect::highlighting::{FontStyle, Theme, ThemeSet};
use syntect::parsing::{SyntaxReference, SyntaxSet};

static SYNTAX_SET: OnceLock<SyntaxSet> = OnceLock::new();
static THEME_SET: OnceLock<ThemeSet> = OnceLock::new();

/// Shared default `syntect` syntax set (initialized once across all frontends).
pub fn syntax_set() -> &'static SyntaxSet {
    SYNTAX_SET.get_or_init(SyntaxSet::load_defaults_newlines)
}

/// Shared default `syntect` theme resolver (initialized once across all frontends).
pub fn resolve_syntect_theme(name: &str) -> &'static Theme {
    let ts = THEME_SET.get_or_init(ThemeSet::load_defaults);
    ts.themes
        .get(name)
        .or_else(|| ts.themes.get("base16-ocean.dark"))
        .or_else(|| ts.themes.values().next())
        .expect("syntect default theme set is non-empty")
}

/// Pre-warm `syntect` syntax & theme tables off the UI thread during startup.
pub fn prewarm_syntect() {
    let _ = syntax_set();
    let _ = resolve_syntect_theme("base16-ocean.dark");
}

/// Resolve a fenced code block language token (including common aliases and CommonMark info
/// strings such as `rust,no_run` or `rust title="main.rs"`) to a `SyntaxReference`.
pub fn resolve_syntax(ss: &'static SyntaxSet, lang: &str) -> &'static SyntaxReference {
    let token = lang
        .trim()
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    if token.is_empty() {
        return ss.find_syntax_plain_text();
    }
    if let Some(s) = ss.find_syntax_by_token(&token) {
        return s;
    }
    let alias = match token.as_str() {
        "ts" | "typescript" | "tsx" | "jsx" | "mjs" | "cjs" => Some("js"),
        "toml" | "conf" | "cfg" => Some("ini"),
        "zsh" | "shell" | "fish" | "dockerfile" => Some("sh"),
        "jsonc" | "jsonl" => Some("json"),
        "py3" => Some("py"),
        "rs" => Some("rust"),
        _ => None,
    };
    if let Some(a) = alias
        && let Some(s) = ss.find_syntax_by_token(a)
    {
        return s;
    }
    ss.find_syntax_plain_text()
}

/// Renderer-agnostic syntax-highlighted span produced by [`CodeHighlighter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HighlightSpan {
    pub text: String,
    pub fg: (u8, u8, u8),
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
}

/// Stateful per-code-block `syntect` line highlighter shared by TUI and inline REPL.
pub struct CodeHighlighter {
    hl: HighlightLines<'static>,
    theme_fg: (u8, u8, u8),
}

impl CodeHighlighter {
    pub fn new(lang: &str, theme_name: &str) -> Self {
        let ss = syntax_set();
        let syntax = resolve_syntax(ss, lang);
        let theme = resolve_syntect_theme(theme_name);
        let theme_fg = theme
            .settings
            .foreground
            .map(|c| (c.r, c.g, c.b))
            .unwrap_or((205, 214, 244));
        Self {
            hl: HighlightLines::new(syntax, theme),
            theme_fg,
        }
    }

    /// Highlight a single code line (stripping ANSI/control escapes first) into styled spans.
    /// Very long single lines (e.g. minified JS/JSON/base64) return a single fallback span in
    /// the active theme foreground while feeding a bounded head+tail probe through `syntect` so
    /// multi-line string/comment parse state remains synchronized for subsequent lines.
    pub fn highlight_line(&mut self, raw_line: &str) -> Vec<HighlightSpan> {
        const MAX_HIGHLIGHT_LINE_BYTES: usize = 4096;
        const PROBE_EDGE_BYTES: usize = 512;
        let clean_line = sanitize_terminal_multiline(raw_line, "    ").replace('\n', " ");
        if clean_line.is_empty() {
            return Vec::new();
        }
        if clean_line.len() > MAX_HIGHLIGHT_LINE_BYTES {
            let head_end = floor_char_boundary(&clean_line, PROBE_EDGE_BYTES);
            let tail_start = ceil_char_boundary(
                &clean_line,
                clean_line.len().saturating_sub(PROBE_EDGE_BYTES),
            );
            let probe = format!("{} {}\n", &clean_line[..head_end], &clean_line[tail_start..]);
            let _ = self.hl.highlight_line(&probe, syntax_set());
            return vec![HighlightSpan {
                text: clean_line,
                fg: self.theme_fg,
                bold: false,
                italic: false,
                underline: false,
            }];
        }
        let with_nl = format!("{clean_line}\n");
        let Ok(ranges) = self.hl.highlight_line(&with_nl, syntax_set()) else {
            return vec![HighlightSpan {
                text: clean_line,
                fg: self.theme_fg,
                bold: false,
                italic: false,
                underline: false,
            }];
        };
        ranges
            .into_iter()
            .filter_map(|(st, piece)| {
                let text = piece.strip_suffix('\n').unwrap_or(piece);
                if text.is_empty() {
                    return None;
                }
                Some(HighlightSpan {
                    text: text.to_string(),
                    fg: (st.foreground.r, st.foreground.g, st.foreground.b),
                    bold: st.font_style.contains(FontStyle::BOLD),
                    italic: st.font_style.contains(FontStyle::ITALIC),
                    underline: st.font_style.contains(FontStyle::UNDERLINE),
                })
            })
            .collect()
    }
}

/// Parse an opening or closing CommonMark code fence (` ``` ` or ` ~~~ `).
pub fn parse_code_fence(trimmed_start: &str) -> Option<(char, usize, &str)> {
    let first = trimmed_start.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed_start.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }
    let rest = &trimmed_start[count..];
    if first == '`' && rest.contains('`') {
        return None;
    }
    Some((first, count, rest))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MdAlign {
    #[default]
    None,
    Left,
    Center,
    Right,
}

impl From<Alignment> for MdAlign {
    fn from(a: Alignment) -> Self {
        match a {
            Alignment::None => Self::None,
            Alignment::Left => Self::Left,
            Alignment::Center => Self::Center,
            Alignment::Right => Self::Right,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MdInlineStyle {
    pub bold: bool,
    pub italic: bool,
    pub strikethrough: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdInline {
    Text {
        text: String,
        style: MdInlineStyle,
    },
    Code(String),
    Link {
        label: Vec<MdInline>,
        url: String,
    },
    FootnoteRef(String),
    SoftBreak,
    HardBreak,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdListItem {
    pub task: Option<bool>,
    pub blocks: Vec<MdBlock>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdTable {
    pub alignments: Vec<MdAlign>,
    pub header: Vec<Vec<MdInline>>,
    pub rows: Vec<Vec<Vec<MdInline>>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        inlines: Vec<MdInline>,
    },
    Paragraph(Vec<MdInline>),
    CodeBlock {
        lang: String,
        code: String,
    },
    BlockQuote(Vec<MdBlock>),
    List {
        ordered_start: Option<u64>,
        items: Vec<MdListItem>,
    },
    Table(MdTable),
    Rule,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MdDocument {
    pub blocks: Vec<MdBlock>,
}

/// Extract the plain unstyled text of an inline span slice (useful for autolink deduplication).
pub fn plain_text_of_inlines(inlines: &[MdInline]) -> String {
    let mut out = String::new();
    for item in inlines {
        match item {
            MdInline::Text { text, .. } | MdInline::Code(text) => out.push_str(text),
            MdInline::Link { label, .. } => out.push_str(&plain_text_of_inlines(label)),
            MdInline::FootnoteRef(name) => {
                out.push_str("[^");
                out.push_str(name);
                out.push(']');
            }
            MdInline::SoftBreak | MdInline::HardBreak => out.push(' '),
        }
    }
    out
}

/// Return `true` when `url` is redundant with `label` (e.g., autolinks like `<https://example.com>`).
pub fn is_redundant_link_url(label: &[MdInline], url: &str) -> bool {
    let trimmed_url = url.trim();
    if trimmed_url.is_empty() {
        return true;
    }
    let label_plain = plain_text_of_inlines(label);
    let trimmed_lbl = label_plain.trim();
    trimmed_lbl == trimmed_url
        || trimmed_url
            .strip_prefix("mailto:")
            .is_some_and(|stripped| stripped == trimmed_lbl)
}

fn sanitize_inline(raw: &str) -> String {
    sanitize_terminal_text(raw)
}

fn sanitize_multiline(raw: &str) -> String {
    sanitize_terminal_multiline(raw, "    ")
}

fn heading_level_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

enum Container {
    Root(Vec<MdBlock>),
    BlockQuote(Vec<MdBlock>),
    List {
        ordered_start: Option<u64>,
        items: Vec<MdListItem>,
    },
    ListItem {
        task: Option<bool>,
        blocks: Vec<MdBlock>,
    },
}

struct TableBuild {
    alignments: Vec<MdAlign>,
    header: Vec<Vec<MdInline>>,
    rows: Vec<Vec<Vec<MdInline>>>,
    current_row: Vec<Vec<MdInline>>,
    in_head: bool,
}

enum InlineTarget {
    Paragraph(Vec<MdInline>),
    Heading(u8, Vec<MdInline>),
    Link {
        url: String,
        label: Vec<MdInline>,
    },
    Image {
        alt: Vec<MdInline>,
    },
    TableCell(Vec<MdInline>),
}

/// Parse CommonMark + GFM Markdown source into a sanitized, renderer-agnostic [`MdDocument`].
pub fn parse_markdown(src: &str) -> MdDocument {
    let opts = Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(src, opts);

    let mut containers: Vec<Container> = vec![Container::Root(Vec::new())];
    let mut inline_stack: Vec<InlineTarget> = Vec::new();
    let mut style_stack: Vec<MdInlineStyle> = vec![MdInlineStyle::default()];
    let mut pending_text = String::new();
    let mut table: Option<TableBuild> = None;
    let mut code_block: Option<(String, String)> = None;
    let mut html_block: Option<String> = None;

    let push_block = |containers: &mut Vec<Container>, block: MdBlock| {
        if let Some(top) = containers.last_mut() {
            match top {
                Container::Root(v) | Container::BlockQuote(v) | Container::ListItem { blocks: v, .. } => {
                    v.push(block);
                }
                Container::List { items, .. } => {
                    items.push(MdListItem {
                        task: None,
                        blocks: vec![block],
                    });
                }
            }
        }
    };

    let flush_loose_paragraph =
        |containers: &mut Vec<Container>, inline_stack: &mut Vec<InlineTarget>| {
            if matches!(inline_stack.last(), Some(InlineTarget::Paragraph(_)))
                && let Some(InlineTarget::Paragraph(inlines)) = inline_stack.pop()
                && !inlines.is_empty()
            {
                push_block(containers, MdBlock::Paragraph(inlines));
            }
        };

    let push_inline = |inline_stack: &mut Vec<InlineTarget>, item: MdInline| {
        if inline_stack.is_empty() {
            inline_stack.push(InlineTarget::Paragraph(Vec::new()));
        }
        if let Some(top) = inline_stack.last_mut() {
            let target = match top {
                InlineTarget::Paragraph(v)
                | InlineTarget::Heading(_, v)
                | InlineTarget::Link { label: v, .. }
                | InlineTarget::Image { alt: v }
                | InlineTarget::TableCell(v) => v,
            };
            // Coalesce adjacent plain text spans with identical styles.
            if let MdInline::Text { text, style } = &item
                && let Some(MdInline::Text {
                    text: prev,
                    style: prev_style,
                }) = target.last_mut()
                && *prev_style == *style
            {
                prev.push_str(text);
                return;
            }
            target.push(item);
        }
    };

    let flush_pending_text =
        |pending_text: &mut String,
         inline_stack: &mut Vec<InlineTarget>,
         style_stack: &[MdInlineStyle]| {
            if pending_text.is_empty() {
                return;
            }
            let raw = std::mem::take(pending_text);
            let clean = sanitize_inline(&raw);
            if !clean.is_empty() {
                let style = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                push_inline(inline_stack, MdInline::Text { text: clean, style });
            }
        };

    for event in parser {
        if !matches!(event, Event::Text(_)) {
            flush_pending_text(&mut pending_text, &mut inline_stack, &style_stack);
        }
        match event {
            Event::Start(tag) => match tag {
                Tag::Paragraph => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    inline_stack.push(InlineTarget::Paragraph(Vec::new()));
                }
                Tag::Heading { level, .. } => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    inline_stack.push(InlineTarget::Heading(heading_level_u8(level), Vec::new()));
                }
                Tag::BlockQuote(_) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    containers.push(Container::BlockQuote(Vec::new()));
                }
                Tag::CodeBlock(kind) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    let lang = match kind {
                        CodeBlockKind::Fenced(info) => sanitize_inline(info.as_ref()),
                        CodeBlockKind::Indented => String::new(),
                    };
                    code_block = Some((lang, String::new()));
                }
                Tag::List(start) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    containers.push(Container::List {
                        ordered_start: start,
                        items: Vec::new(),
                    });
                }
                Tag::Item => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    containers.push(Container::ListItem {
                        task: None,
                        blocks: Vec::new(),
                    });
                }
                Tag::Table(aligns) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    table = Some(TableBuild {
                        alignments: aligns.into_iter().map(MdAlign::from).collect(),
                        header: Vec::new(),
                        rows: Vec::new(),
                        current_row: Vec::new(),
                        in_head: false,
                    });
                }
                Tag::TableHead => {
                    if let Some(ref mut t) = table {
                        t.in_head = true;
                        t.current_row.clear();
                    }
                }
                Tag::TableRow => {
                    if let Some(ref mut t) = table {
                        t.current_row.clear();
                    }
                }
                Tag::TableCell => {
                    inline_stack.push(InlineTarget::TableCell(Vec::new()));
                }
                Tag::Emphasis => {
                    let mut st = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                    st.italic = true;
                    style_stack.push(st);
                }
                Tag::Strong => {
                    let mut st = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                    st.bold = true;
                    style_stack.push(st);
                }
                Tag::Strikethrough => {
                    let mut st = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                    st.strikethrough = true;
                    style_stack.push(st);
                }
                Tag::Link { dest_url, .. } => {
                    inline_stack.push(InlineTarget::Link {
                        url: sanitize_inline(dest_url.as_ref()),
                        label: Vec::new(),
                    });
                }
                Tag::Image { .. } => {
                    inline_stack.push(InlineTarget::Image { alt: Vec::new() });
                }
                Tag::HtmlBlock => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    html_block = Some(String::new());
                }
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::Paragraph => {
                    if let Some(InlineTarget::Paragraph(inlines)) = inline_stack.pop()
                        && !inlines.is_empty()
                    {
                        push_block(&mut containers, MdBlock::Paragraph(inlines));
                    }
                }
                TagEnd::Heading(_) => {
                    if let Some(InlineTarget::Heading(level, inlines)) = inline_stack.pop() {
                        push_block(&mut containers, MdBlock::Heading { level, inlines });
                    }
                }
                TagEnd::BlockQuote(_) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    if let Some(Container::BlockQuote(blocks)) = containers.pop() {
                        push_block(&mut containers, MdBlock::BlockQuote(blocks));
                    }
                }
                TagEnd::CodeBlock => {
                    if let Some((lang, raw_code)) = code_block.take() {
                        let code = sanitize_multiline(&raw_code);
                        push_block(&mut containers, MdBlock::CodeBlock { lang, code });
                    }
                }
                TagEnd::Item => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    if let Some(Container::ListItem { task, blocks }) = containers.pop() {
                        if let Some(Container::List { items, .. }) = containers.last_mut() {
                            items.push(MdListItem { task, blocks });
                        } else {
                            for b in blocks {
                                push_block(&mut containers, b);
                            }
                        }
                    }
                }
                TagEnd::List(_) => {
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                    if let Some(Container::List {
                        ordered_start,
                        items,
                    }) = containers.pop()
                    {
                        push_block(
                            &mut containers,
                            MdBlock::List {
                                ordered_start,
                                items,
                            },
                        );
                    }
                }
                TagEnd::TableCell => {
                    if let Some(InlineTarget::TableCell(inlines)) = inline_stack.pop()
                        && let Some(ref mut t) = table
                    {
                        t.current_row.push(inlines);
                    }
                }
                TagEnd::TableHead => {
                    if let Some(ref mut t) = table {
                        t.header = std::mem::take(&mut t.current_row);
                        t.in_head = false;
                    }
                }
                TagEnd::TableRow => {
                    if let Some(ref mut t) = table {
                        let row = std::mem::take(&mut t.current_row);
                        if t.in_head {
                            t.header = row;
                        } else {
                            t.rows.push(row);
                        }
                    }
                }
                TagEnd::Table => {
                    if let Some(t) = table.take() {
                        push_block(
                            &mut containers,
                            MdBlock::Table(MdTable {
                                alignments: t.alignments,
                                header: t.header,
                                rows: t.rows,
                            }),
                        );
                    }
                }
                TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                    if style_stack.len() > 1 {
                        style_stack.pop();
                    }
                }
                TagEnd::Link => {
                    if let Some(InlineTarget::Link { url, label }) = inline_stack.pop() {
                        push_inline(&mut inline_stack, MdInline::Link { label, url });
                    }
                }
                TagEnd::Image => {
                    if let Some(InlineTarget::Image { alt }) = inline_stack.pop() {
                        let style = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                        let alt_txt = plain_text_of_inlines(&alt);
                        if !alt_txt.trim().is_empty() {
                            push_inline(
                                &mut inline_stack,
                                MdInline::Text {
                                    text: format!("[{alt_txt}]"),
                                    style,
                                },
                            );
                        }
                    }
                }
                TagEnd::HtmlBlock => {
                    if let Some(raw_html) = html_block.take() {
                        emit_html_lines(
                            &raw_html,
                            *style_stack.last().unwrap_or(&MdInlineStyle::default()),
                            &mut inline_stack,
                            &push_inline,
                        );
                    }
                    flush_loose_paragraph(&mut containers, &mut inline_stack);
                }
                _ => {}
            },
            Event::Text(text) => {
                if let Some((_, ref mut buf)) = code_block {
                    buf.push_str(&text);
                } else {
                    pending_text.push_str(&text);
                }
            }
            Event::Code(code) => {
                let clean = sanitize_inline(&code);
                if !clean.is_empty() {
                    push_inline(&mut inline_stack, MdInline::Code(clean));
                }
            }
            Event::SoftBreak => {
                push_inline(&mut inline_stack, MdInline::SoftBreak);
            }
            Event::HardBreak => {
                push_inline(&mut inline_stack, MdInline::HardBreak);
            }
            Event::Rule => {
                flush_loose_paragraph(&mut containers, &mut inline_stack);
                push_block(&mut containers, MdBlock::Rule);
            }
            Event::TaskListMarker(checked) => {
                if let Some(Container::ListItem { task, .. }) = containers.last_mut() {
                    *task = Some(checked);
                }
            }
            Event::Html(html) => {
                if let Some(ref mut buf) = html_block {
                    buf.push_str(&html);
                } else {
                    emit_html_lines(
                        &html,
                        *style_stack.last().unwrap_or(&MdInlineStyle::default()),
                        &mut inline_stack,
                        &push_inline,
                    );
                }
            }
            Event::InlineHtml(html) => {
                let clean = sanitize_inline(&html);
                if !clean.is_empty() {
                    let style = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                    push_inline(&mut inline_stack, MdInline::Text { text: clean, style });
                }
            }
            Event::FootnoteReference(name) => {
                let clean = sanitize_inline(&name);
                if !clean.is_empty() {
                    push_inline(&mut inline_stack, MdInline::FootnoteRef(clean));
                }
            }
            Event::InlineMath(m) | Event::DisplayMath(m) => {
                let clean = sanitize_inline(&m);
                if !clean.is_empty() {
                    let style = *style_stack.last().unwrap_or(&MdInlineStyle::default());
                    push_inline(&mut inline_stack, MdInline::Text { text: clean, style });
                }
            }
        }
    }

    if let Some(raw_html) = html_block.take() {
        emit_html_lines(
            &raw_html,
            *style_stack.last().unwrap_or(&MdInlineStyle::default()),
            &mut inline_stack,
            &push_inline,
        );
    }
    flush_pending_text(&mut pending_text, &mut inline_stack, &style_stack);
    flush_loose_paragraph(&mut containers, &mut inline_stack);
    let blocks = match containers.into_iter().next() {
        Some(Container::Root(b)) => b,
        _ => Vec::new(),
    };
    MdDocument { blocks }
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn emit_html_lines<F>(
    raw_html: &str,
    style: MdInlineStyle,
    inline_stack: &mut Vec<InlineTarget>,
    push_inline: &F,
) where
    F: Fn(&mut Vec<InlineTarget>, MdInline),
{
    let clean = sanitize_multiline(raw_html);
    let trimmed = clean.trim_end_matches('\n');
    if trimmed.is_empty() {
        return;
    }
    let mut first = true;
    for line in trimmed.split('\n') {
        if !first {
            push_inline(inline_stack, MdInline::HardBreak);
        }
        first = false;
        if !line.is_empty() {
            push_inline(
                inline_stack,
                MdInline::Text {
                    text: line.to_string(),
                    style,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_gfm_blocks_sanitizes_osc52_and_detects_autolinks() {
        let md = "# Title\n\n- [x] done &#x1b;]52;c;ZGF0YQ==&#x07;\n- [ ] todo\n\n> quoted **bold**\n\n| A | B |\n| :--- | ---: |\n| <https://example.com> | `x` |\n\n```rust\nfn main() {}\n```\n";
        let doc = parse_markdown(md);
        assert!(matches!(doc.blocks[0], MdBlock::Heading { level: 1, .. }));
        assert!(matches!(doc.blocks[1], MdBlock::List { .. }));
        assert!(matches!(doc.blocks[2], MdBlock::BlockQuote(_)));
        assert!(matches!(doc.blocks[3], MdBlock::Table(_)));
        assert!(matches!(doc.blocks[4], MdBlock::CodeBlock { .. }));

        // Verify OSC52 escape decoded from HTML numeric entity was stripped.
        if let MdBlock::List { items, .. } = &doc.blocks[1] {
            assert_eq!(items[0].task, Some(true));
            assert_eq!(items[1].task, Some(false));
            if let MdBlock::Paragraph(inlines) = &items[0].blocks[0] {
                let plain = plain_text_of_inlines(inlines);
                assert!(!plain.contains('\x1b'));
                assert!(!plain.contains('\x07'));
                assert!(!plain.contains("]52;"));
            } else {
                panic!("expected paragraph in task item");
            }
        }

        // Verify autolink redundancy detection.
        if let MdBlock::Table(tbl) = &doc.blocks[3] {
            assert_eq!(tbl.alignments, vec![MdAlign::Left, MdAlign::Right]);
            if let MdInline::Link { label, url } = &tbl.rows[0][0][0] {
                assert!(is_redundant_link_url(label, url));
            } else {
                panic!("expected link in table cell");
            }
        }

        // Verify CodeHighlighter produces spans cleanly, handles info-string modifiers, and caps long lines.
        let mut hl = CodeHighlighter::new("rust,no_run", "base16-ocean.dark");
        let spans = hl.highlight_line("fn main() {}");
        assert!(!spans.is_empty());
        assert_eq!(
            spans.iter().map(|s| s.text.as_str()).collect::<String>(),
            "fn main() {}"
        );
        let long_line = "x".repeat(16_384);
        let fallback_spans = hl.highlight_line(&long_line);
        assert_eq!(fallback_spans.len(), 1);
        assert_eq!(fallback_spans[0].text.len(), 16_384);
    }

    #[test]
    fn multiline_html_block_preserves_breaks_and_long_code_line_keeps_parse_state() {
        let doc = parse_markdown("<div>\nhello\n</div>\n");
        assert_eq!(doc.blocks.len(), 1);
        if let MdBlock::Paragraph(inlines) = &doc.blocks[0] {
            let hard_breaks = inlines
                .iter()
                .filter(|i| matches!(i, MdInline::HardBreak))
                .count();
            assert_eq!(hard_breaks, 2, "expected HardBreak between HTML block lines: {inlines:?}");
            let plain = plain_text_of_inlines(inlines);
            assert!(plain.contains("<div>") && plain.contains("hello") && plain.contains("</div>"));
        } else {
            panic!("expected paragraph for HTML block, got {:?}", doc.blocks[0]);
        }

        // Open and close a Rust block comment across a >4096B line; the next line must still
        // highlight as normal Rust code rather than staying stuck inside a block comment.
        let mut hl_long = CodeHighlighter::new("rust", "base16-ocean.dark");
        let open_and_close = format!("/* {} */", "a".repeat(5000));
        let _ = hl_long.highlight_line(&open_and_close);
        let after_long = hl_long.highlight_line("fn main() {}");

        let mut hl_short = CodeHighlighter::new("rust", "base16-ocean.dark");
        let _ = hl_short.highlight_line("/* a */");
        let after_short = hl_short.highlight_line("fn main() {}");
        assert_eq!(after_long, after_short);
    }
}
