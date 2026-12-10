//! Native Ratatui GFM Markdown renderer for `better-tui`, built on the shared renderer-agnostic
//! [`better_ui::markdown`] IR and [`CodeHighlighter`].
//!
//! Renders headings, inline emphasis/bold/strikethrough/code/links, nested & task lists,
//! blockquotes, horizontal rules, width-aware wrapped GFM tables (preserving inline styles
//! inside cells), and `syntect`-highlighted fenced code blocks into `Arc<Vec<Line<'static>>>`.

use better_ui::markdown::{
    CodeHighlighter, MdAlign, MdBlock, MdInline, MdListItem, MdTable, is_redundant_link_url,
    parse_markdown,
};
pub use better_ui::markdown::prewarm_syntect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, OnceLock};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::theme;
use crate::transcript::truncate_display_width;

type RenderedLines = Arc<Vec<Line<'static>>>;

const MAX_CACHE_ENTRIES: usize = 2048;

#[derive(Default)]
struct BlockMarkdownCache {
    map: HashMap<(u64, u64, usize), RenderedLines>,
    /// Tracks `(active_rev, last_used_tick)` per `(block_id, width)` so streaming updates replace
    /// their single slot in O(log N) and active viewport entries stay hot under LRU eviction.
    slots: HashMap<(u64, usize), (u64, u64)>,
    /// LRU eviction index ordered by `(last_used_tick, block_id, width)` (1-to-1 with `slots` and `map`).
    lru: BTreeSet<(u64, u64, usize)>,
    tick: u64,
}

impl BlockMarkdownCache {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get(&mut self, block_id: u64, rev: u64, width: usize) -> Option<RenderedLines> {
        let hit = self.map.get(&(block_id, rev, width)).cloned()?;
        let slot = (block_id, width);
        if let Some(entry) = self.slots.get_mut(&slot) {
            let old_tick = entry.1;
            self.lru.remove(&(old_tick, block_id, width));
            let new_tick = self.tick.wrapping_add(1);
            self.tick = new_tick;
            entry.1 = new_tick;
            self.lru.insert((new_tick, block_id, width));
        }
        Some(hit)
    }

    fn insert(&mut self, block_id: u64, rev: u64, width: usize, value: RenderedLines) {
        let slot = (block_id, width);
        if let Some((prev_rev, prev_tick)) = self.slots.get(&slot).copied() {
            if prev_rev != rev {
                self.map.remove(&(block_id, prev_rev, width));
            }
            self.lru.remove(&(prev_tick, block_id, width));
            let new_tick = self.next_tick();
            self.slots.insert(slot, (rev, new_tick));
            self.lru.insert((new_tick, block_id, width));
            self.map.insert((block_id, rev, width), value);
            return;
        }
        while self.map.len() >= MAX_CACHE_ENTRIES {
            let Some((_, old_bid, old_w)) = self.lru.pop_first() else {
                break;
            };
            if let Some((old_rev, _)) = self.slots.remove(&(old_bid, old_w)) {
                self.map.remove(&(old_bid, old_rev, old_w));
            }
        }
        let new_tick = self.next_tick();
        self.slots.insert(slot, (rev, new_tick));
        self.lru.insert((new_tick, block_id, width));
        self.map.insert((block_id, rev, width), value);
    }
}

static BLOCK_CACHE: OnceLock<Mutex<BlockMarkdownCache>> = OnceLock::new();

fn block_cache() -> &'static Mutex<BlockMarkdownCache> {
    BLOCK_CACHE.get_or_init(|| Mutex::new(BlockMarkdownCache::default()))
}

/// Render Markdown text for a versioned transcript block using a process-wide
/// `(block_id, rev, width)` LRU cache shared across Tokio worker threads.
pub fn render_markdown_for_block(
    block_id: u64,
    rev: u64,
    text: &str,
    max_width: usize,
) -> RenderedLines {
    let width = max_width.max(8);
    if let Some(cached) = block_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(block_id, rev, width)
    {
        return cached;
    }
    let rendered = Arc::new(render_markdown_uncached(text, width));
    block_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(block_id, rev, width, Arc::clone(&rendered));
    rendered
}

/// Render standalone Markdown text into width-wrapped styled Ratatui lines.
pub fn render_markdown_lines(text: &str, max_width: usize) -> RenderedLines {
    let width = max_width.max(8);
    Arc::new(render_markdown_uncached(text, width))
}

struct RenderedTable {
    alignments: Vec<MdAlign>,
    header: Vec<Vec<Span<'static>>>,
    rows: Vec<Vec<Vec<Span<'static>>>>,
}

struct RatatuiMdRenderer {
    max_width: usize,
    out: Vec<Line<'static>>,
}

impl RatatuiMdRenderer {
    fn new(max_width: usize) -> Self {
        Self {
            max_width,
            out: Vec::new(),
        }
    }

    fn push_blank_separator(&mut self) {
        if !self.out.is_empty() && !self.out.last().is_some_and(line_is_blank) {
            self.out.push(Line::from(""));
        }
    }

    fn blockquote_prefix(&self, quote_depth: usize) -> Vec<Span<'static>> {
        let max_depth = (self.max_width / 4).max(1);
        let depth = quote_depth.min(max_depth);
        let mut p = Vec::with_capacity(depth);
        for _ in 0..depth {
            p.push(Span::styled("▎ ", Style::default().fg(theme::PURPLE)));
        }
        p
    }

    fn render_blocks(
        &mut self,
        blocks: &[MdBlock],
        quote_depth: usize,
        list_indent_w: usize,
        mut pending_marker: Option<(Vec<Span<'static>>, Vec<Span<'static>>)>,
        base_style: Style,
    ) {
        for block in blocks {
            match block {
                MdBlock::Heading { level, inlines } => {
                    self.push_blank_separator();
                    let h_style = match level {
                        1 => Style::default()
                            .fg(theme::BRAND)
                            .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                        2 => Style::default()
                            .fg(theme::CYAN)
                            .add_modifier(Modifier::BOLD),
                        3 => Style::default()
                            .fg(theme::BLUE)
                            .add_modifier(Modifier::BOLD),
                        _ => Style::default()
                            .fg(theme::PURPLE)
                            .add_modifier(Modifier::BOLD),
                    };
                    let styled = base_style.patch(h_style);
                    self.render_inline_block(
                        inlines,
                        quote_depth,
                        list_indent_w,
                        pending_marker.take(),
                        styled,
                    );
                    self.push_blank_separator();
                }
                MdBlock::Paragraph(inlines) => {
                    self.render_inline_block(
                        inlines,
                        quote_depth,
                        list_indent_w,
                        pending_marker.take(),
                        base_style,
                    );
                    if list_indent_w == 0 && quote_depth == 0 {
                        self.push_blank_separator();
                    }
                }
                MdBlock::BlockQuote(children) => {
                    let q_style = base_style.patch(
                        Style::default()
                            .fg(theme::TEXT_MUTED)
                            .add_modifier(Modifier::ITALIC),
                    );
                    self.render_blocks(
                        children,
                        quote_depth + 1,
                        list_indent_w,
                        pending_marker.take(),
                        q_style,
                    );
                    if quote_depth == 0 {
                        self.push_blank_separator();
                    }
                }
                MdBlock::CodeBlock { lang, code } => {
                    if let Some((m_first, _)) = pending_marker.take() {
                        let mut marker_line = self.blockquote_prefix(quote_depth);
                        marker_line.extend(m_first);
                        self.out.push(Line::from(marker_line));
                    }
                    self.render_code_block(lang, code, quote_depth);
                    self.push_blank_separator();
                }
                MdBlock::List {
                    ordered_start,
                    items,
                } => {
                    if let Some((m_first, _)) = pending_marker.take() {
                        let mut marker_line = self.blockquote_prefix(quote_depth);
                        marker_line.extend(m_first);
                        self.out.push(Line::from(marker_line));
                    }
                    self.render_list(*ordered_start, items, quote_depth, 0, list_indent_w, base_style);
                    if list_indent_w == 0 {
                        self.push_blank_separator();
                    }
                }
                MdBlock::Table(tbl) => {
                    if let Some((m_first, _)) = pending_marker.take() {
                        let mut marker_line = self.blockquote_prefix(quote_depth);
                        marker_line.extend(m_first);
                        self.out.push(Line::from(marker_line));
                    } else {
                        self.push_blank_separator();
                    }
                    let rendered_tbl = self.convert_table(tbl, base_style);
                    self.render_table(rendered_tbl, quote_depth);
                    self.push_blank_separator();
                }
                MdBlock::Rule => {
                    let mut rule = self.blockquote_prefix(quote_depth);
                    if let Some((m_first, _)) = pending_marker.take() {
                        rule.extend(m_first);
                    } else if list_indent_w > 0 {
                        let max_indent = self.max_width.saturating_sub(spans_width(&rule) + 1);
                        let indent = list_indent_w.min(16).min(max_indent);
                        if indent > 0 {
                            rule.push(Span::raw(" ".repeat(indent)));
                        }
                    }
                    let rw = self.max_width.saturating_sub(spans_width(&rule));
                    if rw > 0 {
                        rule.push(Span::styled(
                            "─".repeat(rw),
                            Style::default().fg(theme::BORDER_HAIR),
                        ));
                    }
                    self.out.push(Line::from(rule));
                    self.push_blank_separator();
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
        base_indent_w: usize,
        base_style: Style,
    ) {
        let clamped_base = base_indent_w.min(14);
        let base_indent = " ".repeat(clamped_base);
        for (idx, item) in items.iter().enumerate() {
            let (marker_str, marker_style) = match (item.task, ordered_start) {
                (Some(true), _) => ("☑ ".to_string(), Style::default().fg(theme::GREEN)),
                (Some(false), _) => ("☐ ".to_string(), Style::default().fg(theme::TEXT_MUTED)),
                (None, Some(start)) => (
                    format!("{}. ", start + idx as u64),
                    Style::default()
                        .fg(theme::BLUE)
                        .add_modifier(Modifier::BOLD),
                ),
                (None, None) => {
                    let (glyph, color) = match list_depth {
                        0 => ("• ", theme::BRAND),
                        1 => ("◦ ", theme::CYAN),
                        _ => ("▪ ", theme::TEXT_MUTED),
                    };
                    (glyph.to_string(), Style::default().fg(color))
                }
            };
            let marker_w = marker_str.width();
            let first = vec![
                Span::raw(base_indent.clone()),
                Span::styled(marker_str, marker_style),
            ];
            let cont = vec![Span::raw(format!("{base_indent}{}", " ".repeat(marker_w)))];
            let next_indent_w = (clamped_base + marker_w).min(16);
            let mut marker_opt = Some((first, cont));

            for child in &item.blocks {
                match child {
                    MdBlock::List {
                        ordered_start: sub_start,
                        items: sub_items,
                    } => {
                        if let Some((m_first, _)) = marker_opt.take() {
                            let mut marker_line = self.blockquote_prefix(quote_depth);
                            marker_line.extend(m_first);
                            self.out.push(Line::from(marker_line));
                        }
                        self.render_list(
                            *sub_start,
                            sub_items,
                            quote_depth,
                            list_depth + 1,
                            next_indent_w,
                            base_style,
                        );
                    }
                    other => {
                        self.render_blocks(
                            std::slice::from_ref(other),
                            quote_depth,
                            next_indent_w,
                            marker_opt.take(),
                            base_style,
                        );
                    }
                }
            }
            if let Some((m_first, _)) = marker_opt.take() {
                let mut marker_line = self.blockquote_prefix(quote_depth);
                marker_line.extend(m_first);
                self.out.push(Line::from(marker_line));
            }
        }
    }

    fn render_inline_block(
        &mut self,
        inlines: &[MdInline],
        quote_depth: usize,
        list_indent_w: usize,
        pending_marker: Option<(Vec<Span<'static>>, Vec<Span<'static>>)>,
        base_style: Style,
    ) {
        let mut first = self.blockquote_prefix(quote_depth);
        let mut cont = self.blockquote_prefix(quote_depth);
        if let Some((m_first, m_cont)) = pending_marker {
            first.extend(m_first);
            cont.extend(m_cont);
        } else if list_indent_w > 0 {
            let ind = Span::raw(" ".repeat(list_indent_w.min(16)));
            first.push(ind.clone());
            cont.push(ind);
        }

        // Split on explicit HardBreak into separate wrapped paragraphs while reflowing SoftBreak as spaces.
        let mut cur_spans: Vec<Span<'static>> = Vec::new();
        let mut is_first_seg = true;
        for inline in inlines {
            if matches!(inline, MdInline::HardBreak) {
                let fp = if is_first_seg { &first } else { &cont };
                let wrapped = wrap_styled_spans(&cur_spans, fp, &cont, self.max_width, true);
                self.out.extend(wrapped);
                cur_spans.clear();
                is_first_seg = false;
            } else {
                collect_ratatui_inlines(std::slice::from_ref(inline), base_style, &mut cur_spans);
            }
        }
        if !cur_spans.is_empty() || is_first_seg {
            let fp = if is_first_seg { &first } else { &cont };
            let wrapped = wrap_styled_spans(&cur_spans, fp, &cont, self.max_width, true);
            self.out.extend(wrapped);
        }
    }

    fn convert_table(&self, tbl: &MdTable, base_style: Style) -> RenderedTable {
        let convert_row = |row: &[Vec<MdInline>]| -> Vec<Vec<Span<'static>>> {
            row.iter()
                .map(|cell| {
                    let mut spans = Vec::new();
                    collect_ratatui_inlines(cell, base_style, &mut spans);
                    spans
                })
                .collect()
        };
        RenderedTable {
            alignments: tbl.alignments.clone(),
            header: convert_row(&tbl.header),
            rows: tbl.rows.iter().map(|r| convert_row(r)).collect(),
        }
    }

    fn render_code_block(&mut self, lang: &str, code: &str, quote_depth: usize) {
        let bq = self.blockquote_prefix(quote_depth);
        let bq_w = spans_width(&bq);
        let box_w = self.max_width.saturating_sub(bq_w).max(4);

        let lang_token = lang.split_whitespace().next().unwrap_or("");
        let lang_display = truncate_display_width(lang.trim(), box_w.saturating_sub(5));

        // Top border: `╭─ lang ────────`
        let mut top = bq.clone();
        if lang_display.is_empty() {
            let fill_len = box_w.saturating_sub(2);
            top.push(Span::styled(
                format!("╭─{}", "─".repeat(fill_len)),
                Style::default().fg(theme::BORDER_HAIR),
            ));
        } else {
            let header_w = 3 + lang_display.width() + 1;
            let fill_len = box_w.saturating_sub(header_w);
            top.push(Span::styled("╭─ ", Style::default().fg(theme::BORDER_HAIR)));
            top.push(Span::styled(
                lang_display,
                Style::default()
                    .fg(theme::CYAN)
                    .add_modifier(Modifier::BOLD),
            ));
            top.push(Span::styled(
                format!(" {}", "─".repeat(fill_len)),
                Style::default().fg(theme::BORDER_HAIR),
            ));
        }
        self.out.push(Line::from(top));

        // Highlighted code lines via shared `better_ui::markdown::CodeHighlighter`
        let mut hl = CodeHighlighter::new(lang_token, "base16-ocean.dark");
        let mut rail = bq.clone();
        rail.push(Span::styled(
            "│ ",
            Style::default().fg(theme::BORDER_HAIR).bg(theme::BG_CODE),
        ));

        for raw_line in code.trim_end_matches('\n').split('\n') {
            let hl_spans = hl.highlight_line(raw_line);
            let styled_spans: Vec<Span<'static>> = hl_spans
                .into_iter()
                .map(|sp| {
                    let (r, g, b) = sp.fg;
                    let mut rs = Style::default().fg(Color::Rgb(r, g, b)).bg(theme::BG_CODE);
                    if sp.bold {
                        rs = rs.add_modifier(Modifier::BOLD);
                    }
                    if sp.italic {
                        rs = rs.add_modifier(Modifier::ITALIC);
                    }
                    if sp.underline {
                        rs = rs.add_modifier(Modifier::UNDERLINED);
                    }
                    Span::styled(sp.text, rs)
                })
                .collect();
            let wrapped = wrap_styled_spans(&styled_spans, &rail, &rail, self.max_width, false);
            for mut wl in wrapped {
                let used = spans_width(&wl.spans);
                let target_w = bq_w + box_w;
                if used < target_w {
                    wl.spans.push(Span::styled(
                        " ".repeat(target_w - used),
                        Style::default().bg(theme::BG_CODE),
                    ));
                }
                self.out.push(wl);
            }
        }

        // Bottom border: `╰───────────────`
        let mut bot = bq;
        bot.push(Span::styled(
            format!("╰{}", "─".repeat(box_w.saturating_sub(1))),
            Style::default().fg(theme::BORDER_HAIR),
        ));
        self.out.push(Line::from(bot));
    }

    fn render_table(&mut self, tbl: RenderedTable, quote_depth: usize) {
        let bq = self.blockquote_prefix(quote_depth);
        let bq_w = spans_width(&bq);
        let avail_total = self.max_width.saturating_sub(bq_w);

        let ncols = tbl
            .header
            .len()
            .max(tbl.rows.iter().map(Vec::len).max().unwrap_or(0));
        if ncols == 0 {
            return;
        }

        // Compute natural column widths across header + body cells.
        let mut nat_widths = vec![1usize; ncols];
        for (c, cell) in tbl.header.iter().enumerate() {
            nat_widths[c] = nat_widths[c].max(spans_width(cell));
        }
        for row in &tbl.rows {
            for (c, cell) in row.iter().enumerate() {
                nat_widths[c] = nat_widths[c].max(spans_width(cell));
            }
        }

        // Box chrome: `│ ` + cells + ` │ ` * (ncols - 1) + ` │` = 3 * ncols + 1
        let chrome = 3 * ncols + 1;
        if avail_total < chrome + ncols * 2 {
            // Ultra-narrow fallback: compact stacked card rows so narrow panes never break.
            self.render_table_compact(&tbl, &bq, avail_total.max(4));
            return;
        }

        let cell_budget = avail_total - chrome;
        let col_widths = allocate_column_widths(&nat_widths, cell_budget);
        let border_style = Style::default().fg(theme::BORDER_HAIR);

        let build_rule = |left: &str, mid: &str, right: &str| -> Line<'static> {
            let mut spans = bq.clone();
            let mut s = String::new();
            s.push_str(left);
            for (i, &w) in col_widths.iter().enumerate() {
                if i > 0 {
                    s.push_str(mid);
                }
                s.push_str(&"─".repeat(w + 2));
            }
            s.push_str(right);
            spans.push(Span::styled(s, border_style));
            Line::from(spans)
        };

        let render_row = |cells: &[Vec<Span<'static>>], is_header: bool| -> Vec<Line<'static>> {
            let mut wrapped_cols: Vec<Vec<Vec<Span<'static>>>> = Vec::with_capacity(ncols);
            let mut max_h = 1usize;
            for (c, &col_w) in col_widths.iter().enumerate() {
                let raw_cell = cells.get(c).map(Vec::as_slice).unwrap_or(&[]);
                let styled_cell: Vec<Span<'static>> = if is_header {
                    raw_cell
                        .iter()
                        .map(|sp| {
                            Span::styled(
                                sp.content.clone(),
                                sp.style
                                    .fg(theme::CYAN)
                                    .add_modifier(Modifier::BOLD),
                            )
                        })
                        .collect()
                } else {
                    raw_cell.to_vec()
                };
                let wrapped = wrap_styled_spans(&styled_cell, &[], &[], col_w, true);
                let col_lines: Vec<Vec<Span<'static>>> =
                    wrapped.into_iter().map(|l| l.spans).collect();
                max_h = max_h.max(col_lines.len());
                wrapped_cols.push(col_lines);
            }

            let mut row_lines = Vec::with_capacity(max_h);
            for sub_r in 0..max_h {
                let mut line_spans = bq.clone();
                line_spans.push(Span::styled("│ ", border_style));
                for (c, &col_w) in col_widths.iter().enumerate() {
                    if c > 0 {
                        line_spans.push(Span::styled(" │ ", border_style));
                    }
                    let cell_spans = wrapped_cols[c]
                        .get(sub_r)
                        .cloned()
                        .unwrap_or_default();
                    let cw = spans_width(&cell_spans);
                    let pad = col_w.saturating_sub(cw);
                    let align = tbl.alignments.get(c).copied().unwrap_or(MdAlign::None);
                    match align {
                        MdAlign::Right => {
                            if pad > 0 {
                                line_spans.push(Span::raw(" ".repeat(pad)));
                            }
                            line_spans.extend(cell_spans);
                        }
                        MdAlign::Center => {
                            let left_p = pad / 2;
                            let right_p = pad - left_p;
                            if left_p > 0 {
                                line_spans.push(Span::raw(" ".repeat(left_p)));
                            }
                            line_spans.extend(cell_spans);
                            if right_p > 0 {
                                line_spans.push(Span::raw(" ".repeat(right_p)));
                            }
                        }
                        MdAlign::Left | MdAlign::None => {
                            line_spans.extend(cell_spans);
                            if pad > 0 {
                                line_spans.push(Span::raw(" ".repeat(pad)));
                            }
                        }
                    }
                }
                line_spans.push(Span::styled(" │", border_style));
                row_lines.push(Line::from(line_spans));
            }
            row_lines
        };

        self.out.push(build_rule("┌", "┬", "┐"));
        if !tbl.header.is_empty() {
            self.out.extend(render_row(&tbl.header, true));
            if !tbl.rows.is_empty() {
                self.out.push(build_rule("├", "┼", "┤"));
            }
        }
        let has_multiline_body = tbl.rows.iter().any(|row| {
            row.iter()
                .enumerate()
                .any(|(c, cell)| spans_width(cell) > col_widths.get(c).copied().unwrap_or(8))
        });
        for (idx, row) in tbl.rows.iter().enumerate() {
            if idx > 0 && has_multiline_body {
                self.out.push(build_rule("├", "┼", "┤"));
            }
            self.out.extend(render_row(row, false));
        }
        self.out.push(build_rule("└", "┴", "┘"));
    }

    fn render_table_compact(&mut self, tbl: &RenderedTable, bq: &[Span<'static>], width: usize) {
        let mut prefix = bq.to_vec();
        prefix.push(Span::styled("│ ", Style::default().fg(theme::BORDER_HAIR)));
        if tbl.rows.is_empty() && !tbl.header.is_empty() {
            let mut combined = Vec::new();
            for (c, hdr) in tbl.header.iter().enumerate() {
                if c > 0 {
                    combined.push(Span::styled(" · ", Style::default().fg(theme::TEXT_DIM)));
                }
                for sp in hdr {
                    combined.push(Span::styled(
                        sp.content.clone(),
                        Style::default()
                            .fg(theme::CYAN)
                            .add_modifier(Modifier::BOLD),
                    ));
                }
            }
            self.out.extend(wrap_styled_spans(
                &combined,
                &prefix,
                &prefix,
                self.max_width,
                true,
            ));
            return;
        }
        for (r_idx, row) in tbl.rows.iter().enumerate() {
            if r_idx > 0 {
                let mut sep = bq.to_vec();
                sep.push(Span::styled(
                    "─".repeat(width.min(32)),
                    Style::default().fg(theme::BORDER_HAIR),
                ));
                self.out.push(Line::from(sep));
            }
            for (c, cell) in row.iter().enumerate() {
                let mut combined = Vec::new();
                if let Some(hdr) = tbl.header.get(c)
                    && !hdr.is_empty()
                {
                    for sp in hdr {
                        combined.push(Span::styled(
                            sp.content.clone(),
                            Style::default()
                                .fg(theme::CYAN)
                                .add_modifier(Modifier::BOLD),
                        ));
                    }
                    combined.push(Span::styled(": ", Style::default().fg(theme::TEXT_DIM)));
                }
                combined.extend(cell.iter().cloned());
                self.out.extend(wrap_styled_spans(
                    &combined,
                    &prefix,
                    &prefix,
                    self.max_width,
                    true,
                ));
            }
        }
    }
}

fn allocate_column_widths(natural: &[usize], budget: usize) -> Vec<usize> {
    let sum: usize = natural.iter().sum();
    if sum <= budget {
        return natural.to_vec();
    }
    let ncols = natural.len();
    let min_col = 2usize.min(budget / ncols.max(1)).max(1);
    let mut widths = natural.to_vec();
    let mut excess = sum - budget;

    // Iteratively trim the widest columns first so narrow columns (`#`, slugs, short tags)
    // keep their natural width while verbose prose columns wrap gracefully.
    while excess > 0 {
        let max_w = widths.iter().copied().max().unwrap_or(0);
        if max_w <= min_col {
            break;
        }
        let second_max = widths
            .iter()
            .copied()
            .filter(|&w| w < max_w)
            .max()
            .unwrap_or(min_col)
            .max(min_col);
        let widest_indices: Vec<usize> = widths
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| (w == max_w).then_some(i))
            .collect();
        let count = widest_indices.len();
        let step_per_col = (max_w - second_max).min(excess.div_ceil(count));
        for idx in widest_indices {
            if excess == 0 {
                break;
            }
            let trim = step_per_col.min(widths[idx] - min_col).min(excess);
            widths[idx] -= trim;
            excess -= trim;
        }
    }
    widths
}

fn collect_ratatui_inlines(inlines: &[MdInline], base: Style, out: &mut Vec<Span<'static>>) {
    for inline in inlines {
        match inline {
            MdInline::Text { text, style } => {
                let mut st = base;
                if style.bold {
                    st = st.patch(
                        Style::default()
                            .fg(theme::TEXT_BRIGHT)
                            .add_modifier(Modifier::BOLD),
                    );
                }
                if style.italic {
                    st = st.patch(Style::default().add_modifier(Modifier::ITALIC));
                }
                if style.strikethrough {
                    st = st.patch(
                        Style::default()
                            .fg(theme::TEXT_DIM)
                            .add_modifier(Modifier::CROSSED_OUT),
                    );
                }
                if !text.is_empty() {
                    out.push(Span::styled(text.clone(), st));
                }
            }
            MdInline::Code(code) => {
                if !code.is_empty() {
                    out.push(Span::styled(
                        code.clone(),
                        Style::default().fg(theme::CYAN).bg(theme::BG_CODE),
                    ));
                }
            }
            MdInline::Link { label, url } => {
                let link_style = base.patch(
                    Style::default()
                        .fg(theme::BLUE)
                        .add_modifier(Modifier::UNDERLINED),
                );
                collect_ratatui_inlines(label, link_style, out);
                if !is_redundant_link_url(label, url) {
                    out.push(Span::styled(
                        format!(" ({url})"),
                        Style::default().fg(theme::TEXT_DIM),
                    ));
                }
            }
            MdInline::FootnoteRef(name) => {
                out.push(Span::styled(
                    format!("[^{name}]"),
                    Style::default().fg(theme::TEXT_DIM),
                ));
            }
            MdInline::SoftBreak | MdInline::HardBreak => {
                out.push(Span::styled(" ".to_string(), base));
            }
        }
    }
}

fn render_markdown_uncached(text: &str, max_width: usize) -> Vec<Line<'static>> {
    let doc = parse_markdown(text);
    let mut r = RatatuiMdRenderer::new(max_width);
    r.render_blocks(
        &doc.blocks,
        0,
        0,
        None,
        Style::default().fg(theme::TEXT_PRIMARY),
    );

    while r.out.last().is_some_and(line_is_blank) {
        r.out.pop();
    }
    if r.out.is_empty() {
        r.out.push(Line::from(""));
    }
    r.out
}

fn line_is_blank(line: &Line<'_>) -> bool {
    line.spans.iter().all(|s| s.content.trim().is_empty())
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans.iter().map(|s| s.content.width()).sum()
}

/// Wrap a sequence of styled spans to `max_width` display columns, preserving styles across
/// line breaks and applying `first_prefix` on line 0 and `cont_prefix` on subsequent lines.
/// When `word_wrap` is `true`, breaks at ASCII spaces between words before falling back to
/// character wrapping for CJK text or single tokens wider than the available column budget.
fn wrap_styled_spans(
    spans: &[Span<'static>],
    first_prefix: &[Span<'static>],
    cont_prefix: &[Span<'static>],
    max_width: usize,
    word_wrap: bool,
) -> Vec<Line<'static>> {
    let max_width = max_width.max(2);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = first_prefix.to_vec();
    let mut cur_w = spans_width(&cur_spans);
    let first_prefix_w = cur_w;
    let cont_prefix_w = spans_width(cont_prefix);

    let push_styled_char = |buf: &mut Vec<Span<'static>>, ch: char, style: Style| {
        if let Some(last) = buf.last_mut()
            && last.style == style
        {
            last.content.to_mut().push(ch);
        } else {
            buf.push(Span::styled(ch.to_string(), style));
        }
    };

    if !word_wrap {
        for span in spans {
            let style = span.style;
            for ch in span.content.chars() {
                if ch == '\n' {
                    lines.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_spans = cont_prefix.to_vec();
                    cur_w = cont_prefix_w;
                    continue;
                }
                if ch.is_control() {
                    continue;
                }
                let cw = ch.width().unwrap_or(0);
                let min_prefix = if lines.is_empty() {
                    first_prefix_w
                } else {
                    cont_prefix_w
                };
                if cur_w + cw > max_width && cur_w > min_prefix {
                    lines.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_spans = cont_prefix.to_vec();
                    cur_w = cont_prefix_w;
                }
                push_styled_char(&mut cur_spans, ch, style);
                cur_w += cw;
            }
        }
        lines.push(Line::from(cur_spans));
        return lines;
    }

    let mut word_buf: Vec<(char, Style, usize)> = Vec::new();
    let mut word_w = 0usize;
    let mut pending_spaces: Vec<Style> = Vec::new();

    let flush_word = |word_buf: &mut Vec<(char, Style, usize)>,
                      word_w: &mut usize,
                      pending_spaces: &mut Vec<Style>,
                      lines: &mut Vec<Line<'static>>,
                      cur_spans: &mut Vec<Span<'static>>,
                      cur_w: &mut usize| {
        if word_buf.is_empty() {
            return;
        }
        let min_prefix = if lines.is_empty() {
            first_prefix_w
        } else {
            cont_prefix_w
        };
        let sp_w = pending_spaces.len();
        if *cur_w > min_prefix && *cur_w + sp_w + *word_w > max_width {
            lines.push(Line::from(std::mem::take(cur_spans)));
            *cur_spans = cont_prefix.to_vec();
            *cur_w = cont_prefix_w;
            pending_spaces.clear();
        } else {
            for sp_style in pending_spaces.drain(..) {
                push_styled_char(cur_spans, ' ', sp_style);
                *cur_w += 1;
            }
        }
        for (wch, wst, wcw) in word_buf.drain(..) {
            let line_min = if lines.is_empty() {
                first_prefix_w
            } else {
                cont_prefix_w
            };
            if *cur_w + wcw > max_width && *cur_w > line_min {
                lines.push(Line::from(std::mem::take(cur_spans)));
                *cur_spans = cont_prefix.to_vec();
                *cur_w = cont_prefix_w;
            }
            push_styled_char(cur_spans, wch, wst);
            *cur_w += wcw;
        }
        *word_w = 0;
    };

    for span in spans {
        let style = span.style;
        for ch in span.content.chars() {
            if ch == '\n' {
                flush_word(
                    &mut word_buf,
                    &mut word_w,
                    &mut pending_spaces,
                    &mut lines,
                    &mut cur_spans,
                    &mut cur_w,
                );
                pending_spaces.clear();
                lines.push(Line::from(std::mem::take(&mut cur_spans)));
                cur_spans = cont_prefix.to_vec();
                cur_w = cont_prefix_w;
                continue;
            }
            if ch.is_control() {
                continue;
            }
            let cw = ch.width().unwrap_or(0);
            if ch == ' ' {
                flush_word(
                    &mut word_buf,
                    &mut word_w,
                    &mut pending_spaces,
                    &mut lines,
                    &mut cur_spans,
                    &mut cur_w,
                );
                let min_prefix = if lines.is_empty() {
                    first_prefix_w
                } else {
                    cont_prefix_w
                };
                if cur_w == min_prefix && pending_spaces.is_empty() {
                    // Preserve explicit leading space only if it fits.
                    if cur_w < max_width {
                        push_styled_char(&mut cur_spans, ' ', style);
                        cur_w += 1;
                    }
                } else {
                    pending_spaces.push(style);
                }
                continue;
            }
            if cw > 1 {
                // Wide CJK/emoji characters can wrap at any character boundary.
                flush_word(
                    &mut word_buf,
                    &mut word_w,
                    &mut pending_spaces,
                    &mut lines,
                    &mut cur_spans,
                    &mut cur_w,
                );
                let min_prefix = if lines.is_empty() {
                    first_prefix_w
                } else {
                    cont_prefix_w
                };
                let sp_w = pending_spaces.len();
                if cur_w + sp_w + cw > max_width && cur_w > min_prefix {
                    lines.push(Line::from(std::mem::take(&mut cur_spans)));
                    cur_spans = cont_prefix.to_vec();
                    cur_w = cont_prefix_w;
                    pending_spaces.clear();
                } else {
                    for sp_style in pending_spaces.drain(..) {
                        push_styled_char(&mut cur_spans, ' ', sp_style);
                        cur_w += 1;
                    }
                }
                push_styled_char(&mut cur_spans, ch, style);
                cur_w += cw;
                continue;
            }
            word_buf.push((ch, style, cw));
            word_w += cw;
        }
    }

    flush_word(
        &mut word_buf,
        &mut word_w,
        &mut pending_spaces,
        &mut lines,
        &mut cur_spans,
        &mut cur_w,
    );

    lines.push(Line::from(cur_spans));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain_text(lines: &[Line<'_>]) -> String {
        lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn renders_headings_bold_inline_code_and_lists_without_raw_markers() {
        let md = "## Summary\n\nThis has **bold text** and `code_val`.\n\n- First item\n- [x] Done task\n- [ ] Todo task\n";
        let lines = render_markdown_lines(md, 60);
        let text = plain_text(&lines);
        assert!(text.contains("Summary"));
        assert!(!text.contains("## "), "raw heading marker leaked:\n{text}");
        assert!(text.contains("bold text"));
        assert!(!text.contains("**"), "raw bold marker leaked:\n{text}");
        assert!(text.contains("code_val"));
        assert!(!text.contains('`'), "raw code backtick leaked:\n{text}");
        assert!(text.contains("• First item"));
        assert!(text.contains("☑ Done task"));
        assert!(text.contains("☐ Todo task"));

        // Verify bold span actually has BOLD modifier and inline code has BG_CODE
        let has_bold = lines.iter().any(|l| {
            l.spans.iter().any(|s| {
                s.content.contains("bold text") && s.style.add_modifier.contains(Modifier::BOLD)
            })
        });
        assert!(has_bold, "expected BOLD style on bold text");
        let has_code_bg = lines.iter().any(|l| {
            l.spans
                .iter()
                .any(|s| s.content.contains("code_val") && s.style.bg == Some(theme::BG_CODE))
        });
        assert!(has_code_bg, "expected BG_CODE on inline code");
    }

    #[test]
    fn renders_gfm_table_with_wrapped_cjk_cells_within_pane_width() {
        let md = "| # | 代号 | 任务方向 |\n|---|---|---|\n| 1 | `platform-tech` | **平台与本体技术**（硬件层与总体架构） |\n";
        let lines = render_markdown_lines(md, 44);
        let text = plain_text(&lines);
        assert!(
            text.contains('┌') && text.contains('└'),
            "missing box borders:\n{text}"
        );
        assert!(
            !text.contains("**"),
            "bold markers inside table leaked:\n{text}"
        );
        assert!(
            !text.contains('`'),
            "code backticks inside table leaked:\n{text}"
        );
        for l in lines.iter() {
            let w = spans_width(&l.spans);
            assert!(w <= 44, "table row exceeded max width 44 (got {w}):\n{text}");
        }
    }

    #[test]
    fn renders_fenced_code_block_with_syntect_highlighting() {
        let md = "```rust\nfn main() { println!(\"hi\"); }\n```";
        let lines = render_markdown_lines(md, 60);
        let text = plain_text(&lines);
        assert!(text.contains("╭─ rust"));
        assert!(text.contains("fn main()"));
        assert!(text.contains('╰'));
        let has_rgb = lines.iter().any(|l| {
            l.spans.iter().any(|s| {
                matches!(s.style.fg, Some(Color::Rgb(_, _, _)))
                    && s.style.bg == Some(theme::BG_CODE)
            })
        });
        assert!(has_rgb, "expected syntect RGB foreground on BG_CODE");
    }

    #[test]
    fn blocks_html_entity_osc52_and_ansi_injection_in_text_links_and_fences() {
        let evil = "hi &#x1b;]52;c;SGVsbG8=&#x07; [click](&#x1b;]52;c;ZXY=&#x07;)\n\n```&#x1b;[2Jrust,very_long_info_string_that_must_truncate_cleanly\nlet a = \"\x1b[31mred\x1b[0m\";\n```";
        let lines = render_markdown_lines(evil, 40);
        let text = plain_text(&lines);
        assert!(
            !text.chars().any(|c| c.is_control() && c != '\n'),
            "control char leaked into rendered markdown:\n{text:?}"
        );
        assert!(!text.contains("52;c;SGVsbG8="));
        for l in lines.iter() {
            assert!(
                spans_width(&l.spans) <= 40,
                "fence/line exceeded max width 40:\n{text}"
            );
        }
    }

    #[test]
    fn table_autolink_not_duplicated_and_compact_header_only_table_renders() {
        let md = "| Link |\n|---|\n| <https://example.com> |\n";
        let lines = render_markdown_lines(md, 60);
        let text = plain_text(&lines);
        assert!(text.contains("https://example.com"));
        assert!(
            !text.contains("(https://example.com)"),
            "autolink duplicated inside table:\n{text}"
        );

        let header_only = "| A | B | C | D |\n|---|---|---|---|\n";
        let narrow = render_markdown_lines(header_only, 16);
        let narrow_text = plain_text(&narrow);
        assert!(
            narrow_text.contains("A") && narrow_text.contains("D"),
            "compact header-only table dropped:\n{narrow_text}"
        );
    }

    #[test]
    fn block_cache_order_stays_bounded_under_streaming_updates() {
        let mut cache = BlockMarkdownCache::default();
        let dummy = Arc::new(Vec::new());
        // 1,000 streaming revisions on the same (block_id, width) must never grow `lru`.
        for rev in 0..1_000u64 {
            cache.insert(42, rev, 80, Arc::clone(&dummy));
        }
        assert_eq!(cache.map.len(), 1);
        assert_eq!(cache.slots.len(), 1);
        assert_eq!(cache.lru.len(), 1);
        assert!(cache.get(42, 999, 80).is_some());
        assert!(cache.get(42, 998, 80).is_none());

        // Inserting more than MAX_CACHE_ENTRIES distinct blocks keeps all 3 tables 1-to-1 and bounded,
        // and touching block 42 via `get()` keeps it hot under LRU eviction.
        for bid in 100..(100 + MAX_CACHE_ENTRIES as u64 - 1) {
            cache.insert(bid, 0, 80, Arc::clone(&dummy));
        }
        assert!(cache.get(42, 999, 80).is_some());
        for bid in (100 + MAX_CACHE_ENTRIES as u64)..(100 + MAX_CACHE_ENTRIES as u64 + 64) {
            cache.insert(bid, 0, 80, Arc::clone(&dummy));
        }
        assert_eq!(cache.map.len(), MAX_CACHE_ENTRIES);
        assert_eq!(cache.slots.len(), MAX_CACHE_ENTRIES);
        assert_eq!(cache.lru.len(), MAX_CACHE_ENTRIES);
        assert!(
            cache.get(42, 999, 80).is_some(),
            "recently accessed hot block must survive LRU eviction"
        );
    }

    #[test]
    fn inline_code_preserves_consecutive_spaces_under_word_wrap() {
        let md = "Use `a  b` and `x   y` here.";
        let lines = render_markdown_lines(md, 60);
        let text = plain_text(&lines);
        assert!(text.contains("a  b"), "double space collapsed:\n{text}");
        assert!(text.contains("x   y"), "triple space collapsed:\n{text}");
    }

    #[test]
    fn empty_list_items_render_markers_and_narrow_rules_stay_in_bounds() {
        let lines = render_markdown_lines("- \n- [x] \n", 40);
        let text = plain_text(&lines);
        assert!(text.contains("• "), "empty bullet item dropped:\n{text}");
        assert!(text.contains("☑ "), "empty task item dropped:\n{text}");

        let rule_lines = render_markdown_lines("> > > ---\n", 8);
        for line in rule_lines.iter() {
            let w: usize = line.spans.iter().map(|s| s.content.width()).sum();
            assert!(
                w <= 8,
                "narrow blockquote rule overflowed max_width=8 (got width={w}): {:?}",
                line
            );
        }

        // Deeply indented list rules and wide ordered markers must keep rule lines within max_width.
        let nested_rule = render_markdown_lines("- a\n  - b\n    - c\n      - d\n\n        ---\n", 8);
        let rule_line = nested_rule
            .iter()
            .find(|l| l.spans.iter().any(|s| s.content.contains('─')))
            .expect("expected nested horizontal rule");
        let nested_w: usize = rule_line.spans.iter().map(|s| s.content.width()).sum();
        assert!(
            nested_w <= 8,
            "narrow nested-list rule overflowed max_width=8 (got width={nested_w}): {:?}",
            rule_line
        );

        let wide_marker_rule = render_markdown_lines("100000. ---\n", 8);
        for line in wide_marker_rule.iter() {
            let w: usize = line.spans.iter().map(|s| s.content.width()).sum();
            assert!(
                w <= 8,
                "wide ordered marker rule overflowed max_width=8 (got width={w}): {:?}",
                line
            );
        }
    }
}
