//! Inline ANSI streaming Markdown renderer for `better-cli` built on the renderer-agnostic
//! [`better_ui::markdown`] IR and [`CodeHighlighter`].

use better_ui::markdown::{
    CodeHighlighter, MdAlign, MdBlock, MdInline, MdListItem, MdTable, is_redundant_link_url,
    parse_code_fence, parse_markdown,
};
use crossterm::style::{Attribute, ContentStyle, StyledContent};
use std::collections::HashMap;
use std::fmt::Write as _;

use crate::ui_parser::display_width;

/// Render a single code line via shared `better_ui::markdown::CodeHighlighter`, emitting
/// 24-bit TrueColor foreground escapes without opaque background fills.
fn highlight_code_line(hl: &mut CodeHighlighter, line: &str, use_color: bool) -> String {
    if !use_color {
        return better_session::sanitize_terminal_text(line);
    }
    let spans = hl.highlight_line(line);
    let mut out = String::with_capacity(line.len() * 2);
    for sp in spans {
        let (r, g, b) = sp.fg;
        let _ = write!(out, "\x1b[38;2;{r};{g};{b}");
        if sp.bold {
            out.push_str(";1");
        }
        if sp.italic {
            out.push_str(";3");
        }
        if sp.underline {
            out.push_str(";4");
        }
        out.push('m');
        out.push_str(&sp.text);
        out.push_str("\x1b[0m");
    }
    out
}

/// Stateful block-streaming Markdown renderer powered by `better_ui::markdown` (CommonMark + GFM
/// IR + stateful `syntect` syntax highlighting).
pub struct MarkdownStreamRenderer {
    theme: HashMap<String, ContentStyle>,
    use_color: bool,
    code_theme: String,
    line_buf: String,
    block_buf: String,
    in_table_block: bool,
    in_code_block: bool,
    code_fence_char: char,
    code_fence_len: usize,
    code_lang: String,
    code_hl: Option<CodeHighlighter>,
}

impl MarkdownStreamRenderer {
    pub fn new(
        theme: HashMap<String, ContentStyle>,
        use_color: bool,
        code_theme: String,
    ) -> Self {
        Self {
            theme,
            use_color,
            code_theme,
            line_buf: String::new(),
            block_buf: String::new(),
            in_table_block: false,
            in_code_block: false,
            code_fence_char: '`',
            code_fence_len: 3,
            code_lang: String::new(),
            code_hl: None,
        }
    }

    /// Feed a streaming text delta and return any ready rendered terminal output.
    pub fn push_delta(&mut self, delta: &str) -> String {
        self.line_buf.push_str(delta);
        let mut out = String::new();
        while let Some(nl) = self.line_buf.find('\n') {
            let mut line: String = self.line_buf.drain(..=nl).collect();
            if line.ends_with('\n') {
                line.pop();
            }
            if line.ends_with('\r') {
                line.pop();
            }
            self.ingest_line(&line, &mut out);
        }
        out
    }

    /// Flush any remaining buffered partial line/block and close any open code fence.
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        if !self.line_buf.is_empty() {
            let tail = std::mem::take(&mut self.line_buf);
            let trimmed = tail.trim_end_matches('\r');
            self.ingest_line(trimmed, &mut out);
        }
        self.flush_block(&mut out);
        if self.in_code_block {
            self.in_code_block = false;
            self.code_lang.clear();
            self.code_hl = None;
            out.push_str(&self.paint(
                "md_code_fence",
                "╰────────────────────────────────────────",
            ));
            out.push('\n');
        }
        out
    }

    pub fn reset(&mut self) {
        self.line_buf.clear();
        self.block_buf.clear();
        self.in_table_block = false;
        self.in_code_block = false;
        self.code_lang.clear();
        self.code_hl = None;
    }

    fn ingest_line(&mut self, line: &str, out: &mut String) {
        // CommonMark §4.5 / §4.2 / §4.1 restrict code fences, ATX headings, and thematic breaks
        // to at most 3 leading ASCII spaces (a leading tab or >=4 spaces is indented content).
        let indent = line.bytes().take_while(|&b| b == b' ').count();
        let cm_trimmed = (indent <= 3 && !line.starts_with('\t')).then(|| &line[indent..]);

        // 1. Streaming fenced code blocks (line-by-line immediately with stateful highlighter)
        if let Some(fence_src) = cm_trimmed
            && let Some((fch, flen, rest)) = parse_code_fence(fence_src)
        {
            let rest = rest.trim();
            if !self.in_code_block {
                self.flush_block(out);
                self.in_code_block = true;
                self.code_fence_char = fch;
                self.code_fence_len = flen;
                let clean_rest = better_session::sanitize_terminal_text(rest);
                self.code_lang = clean_rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                self.code_hl = self
                    .use_color
                    .then(|| CodeHighlighter::new(&self.code_lang, &self.code_theme));
                let header = format_code_header(&self.code_lang);
                out.push_str(&self.paint("md_code_fence", &header));
                out.push('\n');
                return;
            } else if fch == self.code_fence_char && flen >= self.code_fence_len && rest.is_empty()
            {
                self.in_code_block = false;
                self.code_lang.clear();
                self.code_hl = None;
                out.push_str(&self.paint(
                    "md_code_fence",
                    "╰────────────────────────────────────────",
                ));
                out.push('\n');
                return;
            }
        }

        if self.in_code_block {
            let bar = self.paint("md_code_fence", "│ ");
            let body = if let Some(hl) = self.code_hl.as_mut() {
                highlight_code_line(hl, line, self.use_color)
            } else {
                better_session::sanitize_terminal_text(line)
            };
            out.push_str(&bar);
            out.push_str(&body);
            out.push('\n');
            return;
        }

        let trimmed = line.trim();

        // 2. Blank line flushes the current Markdown block cleanly
        if trimmed.is_empty() {
            if !self.block_buf.is_empty() {
                self.flush_block(out);
                out.push('\n');
            }
            return;
        }

        // 3. If leaving a contiguous table block, flush the aligned table first
        let looks_table = looks_like_table_line(trimmed);
        if self.in_table_block && !looks_table {
            self.flush_block(out);
        }

        // 4. Standalone ATX heading or thematic break (only when not a Setext underline) flushes immediately
        if let Some(cm_line) = cm_trimmed
            && (is_atx_heading(cm_line)
                || (self.block_buf.is_empty() && is_horizontal_rule(trimmed)))
        {
            self.flush_block(out);
            out.push_str(&self.render_markdown_block(line));
            return;
        }

        // 5. Accumulate block lines for shared IR parsing
        if !self.block_buf.is_empty() {
            self.block_buf.push('\n');
        }
        self.block_buf.push_str(line);
        self.in_table_block = looks_table;
    }

    fn flush_block(&mut self, out: &mut String) {
        self.in_table_block = false;
        if self.block_buf.is_empty() {
            return;
        }
        let block = std::mem::take(&mut self.block_buf);
        out.push_str(&self.render_markdown_block(&block));
    }

    /// Parse a complete Markdown block into `better_ui::markdown::MdDocument` and render ANSI text.
    fn render_markdown_block(&self, src: &str) -> String {
        let doc = parse_markdown(src);
        let mut renderer = AnsiDocRenderer {
            theme: &self.theme,
            use_color: self.use_color,
            code_theme: &self.code_theme,
            out: String::new(),
        };
        renderer.render_blocks(&doc.blocks, 0, None, None);
        if !renderer.out.is_empty() && !renderer.out.ends_with('\n') {
            renderer.out.push('\n');
        }
        renderer.out
    }

    fn paint(&self, token: &str, text: &str) -> String {
        paint_token(&self.theme, self.use_color, token, text)
    }
}

struct AnsiDocRenderer<'a> {
    theme: &'a HashMap<String, ContentStyle>,
    use_color: bool,
    code_theme: &'a str,
    out: String,
}

impl<'a> AnsiDocRenderer<'a> {
    fn quote_prefix(&self, quote_depth: usize) -> String {
        if quote_depth == 0 {
            return String::new();
        }
        let bar = paint_token(self.theme, self.use_color, "md_bullet", "┃ ");
        bar.repeat(quote_depth)
    }

    fn render_blocks(
        &mut self,
        blocks: &[MdBlock],
        quote_depth: usize,
        mut first_item_prefix: Option<String>,
        base_style: Option<ContentStyle>,
    ) {
        for block in blocks {
            match block {
                MdBlock::Heading { level, inlines } => {
                    let token = match level {
                        1 => "md_h1",
                        2 => "md_h2",
                        _ => "md_h3",
                    };
                    let mut st = base_style.unwrap_or_default();
                    if let Some(h) = self.theme.get(token).copied() {
                        st = merge_styles(&[st, h]);
                    }
                    self.render_inline_lines(
                        inlines,
                        quote_depth,
                        first_item_prefix.take(),
                        Some(st),
                    );
                }
                MdBlock::Paragraph(inlines) => {
                    self.render_inline_lines(
                        inlines,
                        quote_depth,
                        first_item_prefix.take(),
                        base_style,
                    );
                }
                MdBlock::BlockQuote(children) => {
                    let mut q_style = base_style.unwrap_or_default();
                    if let Some(qs) = self.theme.get("md_quote").copied() {
                        q_style = merge_styles(&[q_style, qs]);
                    }
                    self.render_blocks(
                        children,
                        quote_depth + 1,
                        first_item_prefix.take(),
                        Some(q_style),
                    );
                }
                MdBlock::CodeBlock { lang, code } => {
                    let qp = self.quote_prefix(quote_depth);
                    let lang_tok = lang.split_whitespace().next().unwrap_or("");
                    let hdr = format_code_header(lang_tok);
                    self.out.push_str(&qp);
                    self.out
                        .push_str(&paint_token(self.theme, self.use_color, "md_code_fence", &hdr));
                    self.out.push('\n');
                    let mut hl = self
                        .use_color
                        .then(|| CodeHighlighter::new(lang_tok, self.code_theme));
                    let bar = paint_token(self.theme, self.use_color, "md_code_fence", "│ ");
                    for raw_line in code.trim_end_matches('\n').split('\n') {
                        self.out.push_str(&qp);
                        self.out.push_str(&bar);
                        let body = if let Some(h) = hl.as_mut() {
                            highlight_code_line(h, raw_line, self.use_color)
                        } else {
                            raw_line.to_string()
                        };
                        self.out.push_str(&body);
                        self.out.push('\n');
                    }
                    self.out.push_str(&qp);
                    self.out.push_str(&paint_token(
                        self.theme,
                        self.use_color,
                        "md_code_fence",
                        "╰────────────────────────────────────────",
                    ));
                    self.out.push('\n');
                }
                MdBlock::List {
                    ordered_start,
                    items,
                } => {
                    self.render_list(*ordered_start, items, quote_depth, 0, base_style);
                }
                MdBlock::Table(tbl) => {
                    let rendered = self.render_aligned_table(tbl);
                    let qp = self.quote_prefix(quote_depth);
                    for line in rendered.lines() {
                        self.out.push_str(&qp);
                        self.out.push_str(line);
                        self.out.push('\n');
                    }
                }
                MdBlock::Rule => {
                    let qp = self.quote_prefix(quote_depth);
                    self.out.push_str(&qp);
                    self.out.push_str(&paint_token(
                        self.theme,
                        self.use_color,
                        "rule",
                        "────────────────────────────────────────────",
                    ));
                    self.out.push('\n');
                }
            }
        }
    }

    fn render_list(
        &mut self,
        ordered_start: Option<u64>,
        items: &[MdListItem],
        quote_depth: usize,
        list_depth: usize,
        base_style: Option<ContentStyle>,
    ) {
        let indent = "  ".repeat(list_depth);
        for (idx, item) in items.iter().enumerate() {
            let marker = match (item.task, ordered_start) {
                (Some(true), _) => paint_token(self.theme, self.use_color, "ok", "☑ "),
                (Some(false), _) => paint_token(self.theme, self.use_color, "muted", "☐ "),
                (None, Some(start)) => {
                    let n = start + idx as u64;
                    paint_token(self.theme, self.use_color, "md_bullet", &format!("{n}. "))
                }
                (None, None) => paint_token(self.theme, self.use_color, "md_bullet", "• "),
            };
            let mut prefix = Some(format!("{indent}{marker}"));
            for child in &item.blocks {
                match child {
                    MdBlock::List {
                        ordered_start: nested_start,
                        items: nested_items,
                    } => {
                        self.render_list(
                            *nested_start,
                            nested_items,
                            quote_depth,
                            list_depth + 1,
                            base_style,
                        );
                    }
                    other => {
                        self.render_blocks(
                            std::slice::from_ref(other),
                            quote_depth,
                            prefix.take(),
                            base_style,
                        );
                    }
                }
            }
        }
    }

    fn render_inline_lines(
        &mut self,
        inlines: &[MdInline],
        quote_depth: usize,
        mut first_prefix: Option<String>,
        base_style: Option<ContentStyle>,
    ) {
        let qp = self.quote_prefix(quote_depth);
        let rendered = self.render_inlines_to_string(inlines, base_style, false);
        for line in rendered.split('\n') {
            self.out.push_str(&qp);
            if let Some(p) = first_prefix.take() {
                self.out.push_str(&p);
            }
            self.out.push_str(line);
            self.out.push('\n');
        }
    }

    fn render_inlines_to_string(
        &self,
        inlines: &[MdInline],
        base_style: Option<ContentStyle>,
        single_line: bool,
    ) -> String {
        let mut buf = String::new();
        for inline in inlines {
            match inline {
                MdInline::Text { text, style } => {
                    let mut stack = Vec::new();
                    if let Some(b) = base_style {
                        stack.push(b);
                    }
                    if style.bold {
                        let st = self.theme.get("md_bold").copied().unwrap_or_else(|| {
                            let mut s = ContentStyle::new();
                            s.attributes.set(Attribute::Bold);
                            s
                        });
                        stack.push(st);
                    }
                    if style.italic {
                        let st = self.theme.get("md_italic").copied().unwrap_or_else(|| {
                            let mut s = ContentStyle::new();
                            s.attributes.set(Attribute::Italic);
                            s
                        });
                        stack.push(st);
                    }
                    if style.strikethrough {
                        let mut st = self.theme.get("muted").copied().unwrap_or_default();
                        st.attributes.set(Attribute::CrossedOut);
                        stack.push(st);
                    }
                    if !self.use_color || stack.is_empty() {
                        buf.push_str(text);
                    } else {
                        let merged = merge_styles(&stack);
                        buf.push_str(&StyledContent::new(merged, text).to_string());
                    }
                }
                MdInline::Code(code) => {
                    buf.push_str(&paint_token(
                        self.theme,
                        self.use_color,
                        "md_inline_code",
                        &format!(" {code} "),
                    ));
                }
                MdInline::Link { label, url } => {
                    let link_st = self.theme.get("md_link").copied().unwrap_or_else(|| {
                        let mut s = ContentStyle::new();
                        s.attributes.set(Attribute::Underlined);
                        s
                    });
                    let merged = match base_style {
                        Some(b) => merge_styles(&[b, link_st]),
                        None => link_st,
                    };
                    buf.push_str(&self.render_inlines_to_string(label, Some(merged), single_line));
                    if !is_redundant_link_url(label, url) {
                        buf.push_str(&paint_token(
                            self.theme,
                            self.use_color,
                            "muted",
                            &format!(" ({url})"),
                        ));
                    }
                }
                MdInline::FootnoteRef(name) => {
                    buf.push_str(&paint_token(
                        self.theme,
                        self.use_color,
                        "muted",
                        &format!("[^{name}]"),
                    ));
                }
                MdInline::SoftBreak | MdInline::HardBreak => {
                    if single_line {
                        buf.push(' ');
                    } else {
                        buf.push('\n');
                    }
                }
            }
        }
        buf
    }

    fn render_aligned_table(&self, table: &MdTable) -> String {
        let header_style = self.theme.get("md_bold").copied();
        let header: Vec<String> = table
            .header
            .iter()
            .map(|cell| {
                self.render_inlines_to_string(cell, header_style, true)
                    .trim()
                    .to_string()
            })
            .collect();
        let rows: Vec<Vec<String>> = table
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|cell| {
                        self.render_inlines_to_string(cell, None, true)
                            .trim()
                            .to_string()
                    })
                    .collect()
            })
            .collect();

        let col_count = header
            .len()
            .max(rows.iter().map(Vec::len).max().unwrap_or(0))
            .max(table.alignments.len());
        if col_count == 0 {
            return String::new();
        }

        let mut widths = vec![3usize; col_count];
        for (i, cell) in header.iter().enumerate() {
            widths[i] = widths[i].max(display_width(cell));
        }
        for row in &rows {
            for (i, cell) in row.iter().enumerate() {
                widths[i] = widths[i].max(display_width(cell));
            }
        }

        let border = |s: &str| paint_token(self.theme, self.use_color, "md_table_border", s);
        let make_rule = |left: &str, mid: &str, right: &str| -> String {
            let segs: Vec<String> = widths.iter().map(|&w| "─".repeat(w + 2)).collect();
            border(&format!("{left}{}{right}", segs.join(mid)))
        };

        let format_row = |cells: &[String]| -> String {
            let pipe = border("│");
            let mut line = String::new();
            line.push_str(&pipe);
            for (i, &w) in widths.iter().enumerate() {
                let cell = cells.get(i).map(String::as_str).unwrap_or("");
                let cw = display_width(cell);
                let pad = w.saturating_sub(cw);
                let align = table.alignments.get(i).copied().unwrap_or(MdAlign::None);
                let (lpad, rpad) = match align {
                    MdAlign::Right => (pad, 0),
                    MdAlign::Center => (pad / 2, pad - pad / 2),
                    MdAlign::Left | MdAlign::None => (0, pad),
                };
                line.push(' ');
                if lpad > 0 {
                    line.push_str(&" ".repeat(lpad));
                }
                line.push_str(cell);
                if rpad > 0 {
                    line.push_str(&" ".repeat(rpad));
                }
                line.push(' ');
                line.push_str(&pipe);
            }
            line
        };

        let mut out = Vec::new();
        out.push(make_rule("┌", "┬", "┐"));
        if !header.is_empty() {
            out.push(format_row(&header));
            out.push(make_rule("├", "┼", "┤"));
        }
        for row in &rows {
            out.push(format_row(row));
        }
        out.push(make_rule("└", "┴", "┘"));
        out.join("\n")
    }
}

fn format_code_header(lang: &str) -> String {
    if lang.is_empty() {
        "╭────────────────────────────────────────".to_string()
    } else {
        let dash_n = 36usize.saturating_sub(lang.chars().count());
        format!("╭─ {lang} {}", "─".repeat(dash_n.max(4)))
    }
}

fn merge_styles(stack: &[ContentStyle]) -> ContentStyle {
    let mut acc = ContentStyle::new();
    for s in stack {
        if s.foreground_color.is_some() {
            acc.foreground_color = s.foreground_color;
        }
        if s.background_color.is_some() {
            acc.background_color = s.background_color;
        }
        acc.attributes.extend(s.attributes);
    }
    acc
}

fn paint_token(
    theme: &HashMap<String, ContentStyle>,
    use_color: bool,
    token: &str,
    text: &str,
) -> String {
    if !use_color || text.is_empty() {
        return text.to_string();
    }
    match theme.get(token).copied() {
        Some(style) => StyledContent::new(style, text).to_string(),
        None => text.to_string(),
    }
}

fn is_atx_heading(s: &str) -> bool {
    let hashes = s.chars().take_while(|&c| c == '#').count();
    (1..=6).contains(&hashes) && s[hashes..].starts_with(' ')
}

fn is_horizontal_rule(s: &str) -> bool {
    let stripped: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if stripped.len() < 3 {
        return false;
    }
    let first = stripped.chars().next().unwrap();
    matches!(first, '-' | '*' | '_') && stripped.chars().all(|c| c == first)
}

fn looks_like_table_line(trimmed: &str) -> bool {
    trimmed.contains('|') && (trimmed.starts_with('|') || trimmed.ends_with('|'))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::style::Color;

    fn sample_theme() -> HashMap<String, ContentStyle> {
        let mut t = HashMap::new();
        let mut h1 = ContentStyle::new();
        h1.foreground_color = Some(Color::Cyan);
        h1.attributes.set(Attribute::Bold);
        t.insert("md_h1".into(), h1);

        let mut bold = ContentStyle::new();
        bold.attributes.set(Attribute::Bold);
        t.insert("md_bold".into(), bold);

        let mut code = ContentStyle::new();
        code.foreground_color = Some(Color::Yellow);
        t.insert("md_inline_code".into(), code);

        let mut fence = ContentStyle::new();
        fence.foreground_color = Some(Color::DarkGrey);
        t.insert("md_code_fence".into(), fence);

        let mut bullet = ContentStyle::new();
        bullet.foreground_color = Some(Color::Blue);
        t.insert("md_bullet".into(), bullet);

        let mut border = ContentStyle::new();
        border.foreground_color = Some(Color::DarkGrey);
        t.insert("md_table_border".into(), border);
        t
    }

    #[test]
    fn renders_headings_lists_bold_code_and_preserves_snake_case() {
        let mut md =
            MarkdownStreamRenderer::new(sample_theme(), true, "base16-ocean.dark".into());
        let mut out = String::new();
        out.push_str(&md.push_delta("# Title\n- **Bold** item with `my_var_name` and foo_bar_baz\n"));
        out.push_str(&md.finish());

        assert!(out.contains("Title"));
        assert!(!out.contains("# Title"));
        assert!(out.contains("• "));
        assert!(out.contains("Bold"));
        assert!(!out.contains("**Bold**"));
        assert!(out.contains(" my_var_name "));
        assert!(out.contains("foo_bar_baz"));
        assert!(out.contains("\x1b["));
    }

    #[test]
    fn highlights_fenced_code_blocks_with_stateful_syntect() {
        let mut md =
            MarkdownStreamRenderer::new(sample_theme(), true, "base16-ocean.dark".into());
        let src = "```rust\n/* multi-line\ncomment */\nfn main() { let x = \"hi\"; }\n```\n";
        let mut out = String::new();
        out.push_str(&md.push_delta(src));
        out.push_str(&md.finish());

        assert!(out.contains("╭─ rust"));
        assert!(out.contains("│ "));
        assert!(out.contains("main"));
        assert!(out.contains("╰───"));
        // Syntect emits 24-bit TrueColor foreground escapes without opaque background fills.
        assert!(out.contains("\x1b[38;2;"));
        assert!(!out.contains("\x1b[48;2;"));
    }

    #[test]
    fn renders_aligned_gfm_table_with_cjk_and_task_list() {
        let mut md =
            MarkdownStreamRenderer::new(sample_theme(), false, "base16-ocean.dark".into());
        let src = "| 维度 | 得分 |\n| --- | ---: |\n| 兼容度 | 99 |\n| 体积 | 100 |\n\n- [x] 完成\n- [ ] 待办\n";
        let mut out = String::new();
        out.push_str(&md.push_delta(src));
        out.push_str(&md.finish());

        assert!(out.contains("┌────────┬──────┐"), "table was:\n{out}");
        assert!(out.contains("│ 维度   │ 得分 │"), "table was:\n{out}");
        assert!(out.contains("│ 兼容度 │   99 │"), "table was:\n{out}");
        assert!(out.contains("└────────┴──────┘"), "table was:\n{out}");
        assert!(out.contains("☑ 完成"), "task list was:\n{out}");
        assert!(out.contains("☐ 待办"), "task list was:\n{out}");
    }

    #[test]
    fn renders_nested_lists_and_blockquotes() {
        let mut md =
            MarkdownStreamRenderer::new(sample_theme(), false, "base16-ocean.dark".into());
        let src = "> Outer quote\n> > Inner quote\n\n1. First\n   - Nested bullet\n2. Second\n";
        let mut out = String::new();
        out.push_str(&md.push_delta(src));
        out.push_str(&md.finish());

        assert!(out.contains("┃ Outer quote"), "out:\n{out}");
        assert!(out.contains("┃ ┃ Inner quote"), "out:\n{out}");
        assert!(out.contains("1. First"), "out:\n{out}");
        assert!(out.contains("  • Nested bullet"), "out:\n{out}");
        assert!(out.contains("2. Second"), "out:\n{out}");
    }

    #[test]
    fn sanitizes_code_fence_header_and_respects_commonmark_indent_and_setext_h2() {
        let mut md =
            MarkdownStreamRenderer::new(sample_theme(), false, "base16-ocean.dark".into());
        // 1. Raw OSC52 in opening fence info string must be stripped cleanly.
        let src = "```\x1b]52;c;SGVsbG8=\x07rust\n    ```\nfn ok() {}\n```\n\nSetext Heading\n---\n";
        let mut out = String::new();
        out.push_str(&md.push_delta(src));
        out.push_str(&md.finish());

        assert!(!out.contains("\x1b]52"), "OSC52 leaked into fence header:\n{out}");
        assert!(out.contains("╭─ rust"), "sanitized lang lost:\n{out}");
        // 4-space indented ``` inside code block must stay inside code body (only one closing border).
        assert_eq!(
            out.matches("╰───").count(),
            1,
            "indented fence prematurely closed code block:\n{out}"
        );
        assert!(out.contains("│     ```"), "indented code line missing:\n{out}");
        // Setext H2 (`Setext Heading\n---`) must NOT render a horizontal rule separator.
        let after_code = out.split("╰────────────────────────────────────────").nth(1).unwrap_or("");
        assert!(after_code.contains("Setext Heading"), "missing Setext H2:\n{out}");
        assert!(
            !after_code.contains("─────────"),
            "Setext H2 underline was mis-parsed as horizontal rule:\n{out}"
        );
    }
}
