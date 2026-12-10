use better_core::meter::fmt_commas;
use better_protocol::{AgentEvent, EventEnvelope, MeterSnapshot};
use crossterm::style::{Attribute, Color, ContentStyle, StyledContent};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::markdown::MarkdownStreamRenderer;
use crate::ui_spec::{ReasoningDisplay, SpriteSpec, ToolDisplay, UiSpec};

/// Parsed AST nodes for a declarative UI template string.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Node {
    Literal(String),
    Var(String),
    Sprite(String),
    Conditional { key: String, body: Vec<Node> },
    Styled { style_expr: String, body: Vec<Node> },
}

struct CompiledElement {
    enabled: bool,
    base_style: Option<ContentStyle>,
    nodes: Vec<Node>,
}

struct ActiveTool {
    tool: String,
    command: String,
    description: Option<String>,
    timeout_s: Option<u64>,
}

struct ToolCallRecord {
    tool: String,
    command: String,
    description: Option<String>,
    timeout_s: Option<u64>,
    exit_code: Option<i32>,
    duration_s: f64,
    total_chars: usize,
    killed: bool,
    output_text: String,
    full_output_path: Option<String>,
}

/// Pure parser & precompiled evaluator turning `(UiSpec, AgentEvent)` into styled terminal strings.
/// Templates and half-block sprites are compiled once when `UiRenderer` is constructed (or reloaded).
pub struct UiRenderer {
    pub spec: UiSpec,
    compiled: HashMap<String, CompiledElement>,
    compiled_sprites: HashMap<String, String>,
    resolved_theme: HashMap<String, ContentStyle>,
    markdown: MarkdownStreamRenderer,
    is_tty: bool,
    use_color: bool,
    in_reasoning: bool,
    in_assistant: bool,
    reasoning_started: Option<Instant>,
    reasoning_last_draw: Option<Instant>,
    reasoning_buf: String,
    last_reasoning: Option<(String, f64)>,
    turn_seen_tool: bool,
    active_tools: HashMap<String, ActiveTool>,
    last_tools: Vec<ToolCallRecord>,
    pub emitted_text_delta: bool,
}

impl UiRenderer {
    pub fn new(spec: UiSpec, is_tty: bool) -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some();
        let use_color = spec.options.color && is_tty && !no_color;

        let resolved_theme: HashMap<String, ContentStyle> = spec
            .theme
            .iter()
            .map(|(k, v)| (k.trim().to_string(), parse_style_expr(v)))
            .collect();

        let compiled: HashMap<String, CompiledElement> = spec
            .elements
            .iter()
            .map(|(name, elem)| {
                let base_style = elem
                    .style
                    .as_deref()
                    .map(|expr| resolve_style(&resolved_theme, expr));
                (
                    name.clone(),
                    CompiledElement {
                        enabled: elem.enabled,
                        base_style,
                        nodes: parse_template(&elem.template),
                    },
                )
            })
            .collect();

        let compiled_sprites: HashMap<String, String> = spec
            .sprites
            .iter()
            .map(|(name, sprite)| (name.clone(), compile_halfblock_sprite(sprite, use_color)))
            .collect();

        let markdown = MarkdownStreamRenderer::new(
            resolved_theme.clone(),
            use_color,
            spec.options.code_theme.clone(),
        );

        Self {
            spec,
            compiled,
            compiled_sprites,
            resolved_theme,
            markdown,
            is_tty,
            use_color,
            in_reasoning: false,
            in_assistant: false,
            reasoning_started: None,
            reasoning_last_draw: None,
            reasoning_buf: String::new(),
            last_reasoning: None,
            turn_seen_tool: false,
            active_tools: HashMap::new(),
            last_tools: Vec::new(),
            emitted_text_delta: false,
        }
    }

    pub fn reasoning_display(&self) -> ReasoningDisplay {
        if !self.spec.options.show_reasoning {
            ReasoningDisplay::Hidden
        } else {
            self.spec.options.reasoning_display
        }
    }

    pub fn set_reasoning_display(&mut self, mode: ReasoningDisplay) {
        self.spec.options.reasoning_display = mode;
        self.spec.options.show_reasoning = mode != ReasoningDisplay::Hidden;
    }

    pub fn tool_display(&self) -> ToolDisplay {
        self.spec.options.tool_display
    }

    pub fn is_mid_stream(&self) -> bool {
        self.in_assistant || self.in_reasoning
    }

    pub fn set_tool_display(&mut self, mode: ToolDisplay) {
        self.spec.options.tool_display = mode;
    }

    /// Render the most recently captured thinking block in full (used by `Ctrl+O` / `/thinking show`).
    pub fn render_last_reasoning(&self) -> Option<String> {
        let (content, elapsed_s) = self.last_reasoning.as_ref()?;
        let mut vars = BTreeMap::new();
        vars.insert("elapsed_s".into(), format!("{elapsed_s:.1}"));
        vars.insert("chars".into(), fmt_commas(content.chars().count() as u64));
        vars.insert("content".into(), content.trim_end().to_string());
        Some(self.render_element("reasoning_expanded_block", &vars))
    }

    /// Render all tool calls captured during the latest turn in expanded format (`/tools show`).
    pub fn render_last_tools(&self) -> Option<String> {
        if self.last_tools.is_empty() {
            return None;
        }
        let mut out = String::new();
        for rec in &self.last_tools {
            out.push_str(&self.render_expanded_tool_record(rec));
        }
        Some(out)
    }

    /// Combined expansion for `Ctrl+O`: displays both the latest thinking block and latest tool calls.
    pub fn render_last_collapsed(&self) -> Option<String> {
        let r = self.render_last_reasoning();
        let t = self.render_last_tools();
        match (r, t) {
            (None, None) => None,
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (Some(a), Some(b)) => Some(format!("{a}{b}")),
        }
    }

    pub fn render_element(&self, name: &str, vars: &BTreeMap<String, String>) -> String {
        let Some(elem) = self.compiled.get(name) else {
            return String::new();
        };
        if !elem.enabled {
            return String::new();
        }
        let mut stack = Vec::new();
        if let Some(base) = elem.base_style {
            stack.push(base);
        }
        self.eval_nodes(&elem.nodes, vars, &mut stack)
    }

    pub fn render_message(&self, element: &str, message: impl Into<String>) -> String {
        let mut vars = BTreeMap::new();
        vars.insert("message".into(), message.into());
        self.render_element(element, &vars)
    }

    pub fn render_prompt(&self, model: &str, provider: &str, workdir: &str) -> String {
        let mut vars = BTreeMap::new();
        vars.insert("model".into(), model.to_string());
        vars.insert("provider".into(), provider.to_string());
        vars.insert("workdir".into(), workdir.to_string());
        let cwd_name = std::path::Path::new(workdir)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(workdir);
        vars.insert("cwd_name".into(), cwd_name.to_string());
        self.render_element("prompt", &vars)
    }

    /// Render the startup banner: pairs `banner_icon` and `banner_info` side-by-side
    /// (or honors a user-defined legacy `[elements.banner]` override if present).
    pub fn render_banner(&self, vars: &BTreeMap<String, String>) -> String {
        if let Some(legacy) = self.compiled.get("banner")
            && legacy.enabled
            && !legacy.nodes.is_empty()
        {
            return self.render_element("banner", vars);
        }

        let icon = self.render_element("banner_icon", vars);
        let info = self.render_element("banner_info", vars);
        let icon_lines: Vec<&str> = if icon.trim().is_empty() {
            Vec::new()
        } else {
            icon.lines().collect()
        };
        let info_lines: Vec<&str> = if info.trim().is_empty() {
            Vec::new()
        } else {
            info.lines().collect()
        };

        if icon_lines.is_empty() && info_lines.is_empty() {
            return String::new();
        }
        if icon_lines.is_empty() {
            return format!("\n{}\n\n", info_lines.join("\n"));
        }
        if info_lines.is_empty() {
            return format!("\n{}\n\n", icon_lines.join("\n"));
        }

        let icon_width = icon_lines
            .iter()
            .map(|l| display_width(l))
            .max()
            .unwrap_or(0);
        let rows = icon_lines.len().max(info_lines.len());
        let icon_top = (rows - icon_lines.len()) / 2;
        let info_top = (rows - info_lines.len()) / 2;
        let gap = " ".repeat(self.spec.options.banner_gap);

        let mut out = String::from("\n");
        for r in 0..rows {
            let icon_part = if r >= icon_top && r - icon_top < icon_lines.len() {
                icon_lines[r - icon_top]
            } else {
                ""
            };
            let info_part = if r >= info_top && r - info_top < info_lines.len() {
                info_lines[r - info_top]
            } else {
                ""
            };

            out.push_str(icon_part);
            if !info_part.is_empty() {
                let pad = icon_width.saturating_sub(display_width(icon_part));
                if pad > 0 {
                    out.push_str(&" ".repeat(pad));
                }
                out.push_str(&gap);
                out.push_str(info_part);
            }
            out.push('\n');
        }
        out.push('\n');
        out
    }

    /// Render a full-width horizontal rule using `[options].rule_char` and `[elements.composer_rule]`.
    pub fn render_rule(&self, width: usize) -> String {
        if width == 0 {
            return String::new();
        }
        let ch = if self.spec.options.rule_char.is_empty() {
            "─"
        } else {
            self.spec.options.rule_char.as_str()
        };
        let unit_w = display_width(ch).max(1);
        let count = width / unit_w;
        let mut vars = BTreeMap::new();
        vars.insert("rule".into(), ch.repeat(count));
        self.render_element("composer_rule", &vars)
    }

    /// Render a single-line left/right split status bar fitting strictly within `width` columns.
    pub fn render_status_bar(&self, width: usize, vars: &BTreeMap<String, String>) -> String {
        if width == 0 {
            return String::new();
        }
        let left = self
            .render_element("status_left", vars)
            .replace(['\r', '\n'], " ");
        let right = self
            .render_element("status_right", vars)
            .replace(['\r', '\n'], " ");

        let lw = display_width(&left);
        let rw = display_width(&right);

        if lw == 0 && rw == 0 {
            return String::new();
        }
        if rw == 0 {
            return truncate_ansi_to_width(&left, width);
        }
        if lw == 0 {
            if rw >= width {
                return truncate_ansi_to_width(&right, width);
            }
            return format!("{}{}", " ".repeat(width - rw), right);
        }

        if lw + rw < width {
            format!("{left}{}{right}", " ".repeat(width - lw - rw))
        } else if rw + 2 <= width {
            let max_left = width - rw - 1;
            let trimmed_left = truncate_ansi_to_width(&left, max_left);
            let tlw = display_width(&trimmed_left);
            let gap = width.saturating_sub(tlw + rw);
            format!("{trimmed_left}{}{right}", " ".repeat(gap))
        } else {
            truncate_ansi_to_width(&right, width)
        }
    }

    /// Render one row of the slash-command completion dropdown, padded to `completion_col_width`
    /// and strictly truncated to fit within `max_width` columns.
    pub fn render_completion_item(
        &self,
        cmd: &str,
        desc: &str,
        selected: bool,
        max_width: usize,
    ) -> String {
        if max_width == 0 {
            return String::new();
        }
        let col_w = self.spec.options.completion_col_width.max(display_width(cmd));
        let pad = col_w.saturating_sub(display_width(cmd));
        let cmd_padded = format!("{cmd}{}", " ".repeat(pad));

        let mut vars = BTreeMap::new();
        vars.insert("cmd".into(), cmd.to_string());
        vars.insert("cmd_padded".into(), cmd_padded);
        vars.insert("desc".into(), desc.to_string());

        let element = if selected {
            "completion_item_selected"
        } else {
            "completion_item"
        };
        let rendered = self
            .render_element(element, &vars)
            .replace(['\r', '\n'], " ");
        truncate_ansi_to_width(&rendered, max_width)
    }

    /// Render the scroll indicator line (e.g. `↓ 4 more` or `↑ 2 · ↓ 2 more`) for the completion menu.
    pub fn render_completion_more(&self, above: usize, below: usize, max_width: usize) -> String {
        if max_width == 0 || (above == 0 && below == 0) {
            return String::new();
        }
        let hint = match (above, below) {
            (0, b) => format!("↓ {b} more"),
            (a, 0) => format!("↑ {a} more"),
            (a, b) => format!("↑ {a} · ↓ {b} more"),
        };
        let mut vars = BTreeMap::new();
        vars.insert("hint".into(), hint);
        vars.insert("above".into(), above.to_string());
        vars.insert("below".into(), below.to_string());
        let rendered = self
            .render_element("completion_more", &vars)
            .replace(['\r', '\n'], " ");
        truncate_ansi_to_width(&rendered, max_width)
    }

    /// Render one row of the interactive provider setup selector (no model names shown
    /// before connecting), aligned across columns and truncated to `max_width`.
    pub fn render_provider_item(
        &self,
        label: &str,
        meta: &str,
        badge_element: &str,
        selected: bool,
        max_width: usize,
    ) -> String {
        if max_width == 0 {
            return String::new();
        }
        let label_col = 30usize.max(display_width(label));
        let meta_col = 18usize.max(display_width(meta));
        let label_padded = format!(
            "{label}{}",
            " ".repeat(label_col.saturating_sub(display_width(label)))
        );
        let meta_padded = format!(
            "{meta}{}",
            " ".repeat(meta_col.saturating_sub(display_width(meta)))
        );
        let badge = self.render_element(badge_element, &BTreeMap::new());

        let mut vars = BTreeMap::new();
        vars.insert("label".into(), label.to_string());
        vars.insert("label_padded".into(), label_padded);
        vars.insert("meta".into(), meta.to_string());
        vars.insert("meta_padded".into(), meta_padded);
        vars.insert("badge".into(), badge);

        let element = if selected {
            "provider_item_selected"
        } else {
            "provider_item"
        };
        let rendered = self
            .render_element(element, &vars)
            .replace(['\r', '\n'], " ");
        truncate_ansi_to_width(&rendered, max_width)
    }

    /// Render one row of the post-connect live model selector fetched from `/models`.
    pub fn render_model_item(
        &self,
        id: &str,
        meta: &str,
        selected: bool,
        max_width: usize,
    ) -> String {
        if max_width == 0 {
            return String::new();
        }
        let id_col = 28usize.max(display_width(id));
        let id_padded = format!("{id}{}", " ".repeat(id_col.saturating_sub(display_width(id))));

        let mut vars = BTreeMap::new();
        vars.insert("id".into(), id.to_string());
        vars.insert("id_padded".into(), id_padded);
        vars.insert("meta".into(), meta.to_string());

        let element = if selected {
            "model_item_selected"
        } else {
            "model_item"
        };
        let rendered = self
            .render_element(element, &vars)
            .replace(['\r', '\n'], " ");
        truncate_ansi_to_width(&rendered, max_width)
    }

    /// Render a standardized `EventEnvelope` using precompiled declarative templates.
    pub fn render_event(&mut self, env: &EventEnvelope) -> String {
        let mut out = String::new();
        match &env.event {
            AgentEvent::SessionReady {
                session_id,
                session_dir,
                workdir,
                model,
                provider,
                resumed,
                transcript_path,
            } => {
                let mut vars = BTreeMap::new();
                vars.insert("version".into(), env!("CARGO_PKG_VERSION").to_string());
                vars.insert("session_id".into(), session_id.clone());
                vars.insert("session_dir".into(), session_dir.clone());
                vars.insert("workdir".into(), workdir.clone());
                vars.insert("cwd_short".into(), shorten_home(workdir));
                vars.insert("model".into(), model.clone());
                vars.insert("provider".into(), provider.clone());
                vars.insert("transcript_path".into(), transcript_path.clone());
                if *resumed {
                    vars.insert("resumed".into(), "true".into());
                }
                out.push_str(&self.render_banner(&vars));
            }
            AgentEvent::ReasoningDelta { delta, .. } => {
                if !self.in_reasoning {
                    self.in_reasoning = true;
                    self.reasoning_started = Some(Instant::now());
                    self.reasoning_last_draw = None;
                    self.reasoning_buf.clear();
                    if self.reasoning_display() == ReasoningDisplay::Expanded {
                        out.push_str(&self.render_element("reasoning_prefix", &BTreeMap::new()));
                    }
                }
                if self.reasoning_buf.len() < 200_000 {
                    self.reasoning_buf.push_str(delta);
                }
                match self.reasoning_display() {
                    ReasoningDisplay::Hidden => {}
                    ReasoningDisplay::Expanded => {
                        let mut vars = BTreeMap::new();
                        vars.insert("delta".into(), delta.clone());
                        out.push_str(&self.render_element("reasoning_delta", &vars));
                    }
                    ReasoningDisplay::Collapsed => {
                        if self.is_tty {
                            let now = Instant::now();
                            let should_draw = self
                                .reasoning_last_draw
                                .is_none_or(|prev| now.duration_since(prev).as_millis() >= 80);
                            if should_draw {
                                self.reasoning_last_draw = Some(now);
                                let elapsed_s = self
                                    .reasoning_started
                                    .map(|t| t.elapsed().as_secs_f64())
                                    .unwrap_or(0.0);
                                let mut vars = BTreeMap::new();
                                vars.insert("elapsed_s".into(), format!("{elapsed_s:.1}"));
                                vars.insert(
                                    "chars".into(),
                                    fmt_commas(self.reasoning_buf.chars().count() as u64),
                                );
                                out.push_str("\r\x1b[2K");
                                out.push_str(&self.render_element("reasoning_streaming", &vars));
                            }
                        }
                    }
                }
            }
            AgentEvent::TextDelta { delta, .. } => {
                self.finish_reasoning(&mut out);
                if !self.in_assistant {
                    self.in_assistant = true;
                    self.markdown.reset();
                    out.push_str(&self.render_element("assistant_prefix", &BTreeMap::new()));
                }
                if !delta.is_empty() {
                    self.emitted_text_delta = true;
                }
                if self.spec.options.render_markdown {
                    out.push_str(&self.markdown.push_delta(delta));
                } else {
                    let mut vars = BTreeMap::new();
                    vars.insert("delta".into(), delta.clone());
                    out.push_str(&self.render_element("assistant_delta", &vars));
                }
            }
            AgentEvent::ToolCallStarted {
                turn,
                call_id,
                tool,
                command,
                description,
                timeout_s,
                output_path,
            } => {
                self.finish_inline_streams(&mut out);
                if !self.turn_seen_tool {
                    self.turn_seen_tool = true;
                    self.last_tools.clear();
                }
                self.active_tools.insert(
                    call_id.clone(),
                    ActiveTool {
                        tool: tool.clone(),
                        command: command.clone(),
                        description: description.clone(),
                        timeout_s: *timeout_s,
                    },
                );

                match self.tool_display() {
                    ToolDisplay::Expanded => {
                        let mut vars = BTreeMap::new();
                        vars.insert("turn".into(), turn.to_string());
                        vars.insert("call_id".into(), call_id.clone());
                        vars.insert("tool".into(), tool.clone());
                        vars.insert("command".into(), command.clone());
                        if let Some(d) = description {
                            vars.insert("description".into(), d.clone());
                        }
                        if let Some(t) = timeout_s {
                            vars.insert("timeout_s".into(), t.to_string());
                        }
                        if let Some(p) = output_path {
                            vars.insert("output_path".into(), p.clone());
                        }
                        out.push_str(&self.render_element("tool_start", &vars));
                        if self.spec.options.show_bash_command {
                            out.push_str(&self.render_element("tool_command", &vars));
                        }
                    }
                    ToolDisplay::Collapsed => {
                        if self.is_tty {
                            let mut vars = BTreeMap::new();
                            vars.insert("tool".into(), tool.clone());
                            let label = tool_label(description.as_deref(), command);
                            if !label.is_empty() {
                                vars.insert("label".into(), label);
                            }
                            out.push_str("\r\x1b[2K");
                            out.push_str(&self.render_element("tool_running", &vars));
                        }
                    }
                    ToolDisplay::Hidden => {}
                }
            }
            AgentEvent::ToolCallFinished {
                turn,
                call_id,
                tool,
                output,
            } => {
                let active = self.active_tools.remove(call_id);
                let command = active
                    .as_ref()
                    .map(|a| a.command.clone())
                    .unwrap_or_default();
                let description = active.as_ref().and_then(|a| a.description.clone());
                let timeout_s = active.as_ref().and_then(|a| a.timeout_s);
                let tool_name = active.map(|a| a.tool).unwrap_or_else(|| tool.clone());

                let record = ToolCallRecord {
                    tool: tool_name.clone(),
                    command: command.clone(),
                    description: description.clone(),
                    timeout_s,
                    exit_code: output.exit_code,
                    duration_s: output.duration_s,
                    total_chars: output.total_chars,
                    killed: output.killed,
                    output_text: output.text.clone(),
                    full_output_path: output.full_output_path.clone(),
                };
                self.last_tools.push(record);

                match self.tool_display() {
                    ToolDisplay::Expanded => {
                        let mut vars = BTreeMap::new();
                        vars.insert("turn".into(), turn.to_string());
                        vars.insert("call_id".into(), call_id.clone());
                        vars.insert("tool".into(), tool_name);
                        vars.insert(
                            "exit_code".into(),
                            output
                                .exit_code
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "-".into()),
                        );
                        vars.insert("duration_s".into(), format!("{:.1}", output.duration_s));
                        vars.insert("total_chars".into(), fmt_commas(output.total_chars as u64));
                        if output.killed {
                            vars.insert("killed".into(), "true".into());
                        }
                        if let Some(p) = &output.full_output_path {
                            vars.insert("full_output_path".into(), p.clone());
                        }
                        out.push_str(&self.render_element("tool_end", &vars));
                        out.push_str(&self.render_tool_output_preview(&output.text, &vars));
                    }
                    ToolDisplay::Collapsed => {
                        if self.is_tty {
                            out.push_str("\r\x1b[2K");
                        }
                        let mut vars = BTreeMap::new();
                        vars.insert("tool".into(), tool_name);
                        let label = tool_label(description.as_deref(), &command);
                        if !label.is_empty() {
                            vars.insert("label".into(), label);
                        }
                        vars.insert(
                            "exit_code".into(),
                            output
                                .exit_code
                                .map(|c| c.to_string())
                                .unwrap_or_else(|| "-".into()),
                        );
                        vars.insert("duration_s".into(), format!("{:.1}", output.duration_s));
                        let lines = if output.text.trim().is_empty() {
                            0
                        } else {
                            output.text.lines().count()
                        };
                        vars.insert("lines".into(), fmt_commas(lines as u64));
                        if output.killed {
                            vars.insert("killed".into(), "true".into());
                        }
                        let ok = !output.killed && output.exit_code == Some(0);
                        let elem = if ok {
                            "tool_collapsed_ok"
                        } else {
                            "tool_collapsed_err"
                        };
                        out.push_str(&self.render_element(elem, &vars));
                    }
                    ToolDisplay::Hidden => {}
                }
            }
            AgentEvent::TranscriptEdited { turn, summary } => {
                self.finish_inline_streams(&mut out);
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("when".into(), summary.when.clone());
                vars.insert("items_before".into(), summary.items_before.to_string());
                vars.insert("items_after".into(), summary.items_after.to_string());
                if let Some(t) = summary.tokens_after_est {
                    vars.insert("tokens_after_est".into(), fmt_commas(t));
                }
                out.push_str(&self.render_element("transcript_edited", &vars));
            }
            AgentEvent::TranscriptReverted { turn, reason } => {
                self.finish_inline_streams(&mut out);
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("reason".into(), reason.chars().take(200).collect());
                out.push_str(&self.render_element("transcript_reverted", &vars));
            }
            AgentEvent::ModelSwitched {
                from_model,
                to_model,
                from_provider,
                to_provider,
                ..
            } => {
                let mut vars = BTreeMap::new();
                vars.insert("from_model".into(), from_model.clone());
                vars.insert("to_model".into(), to_model.clone());
                vars.insert("from_provider".into(), from_provider.clone());
                vars.insert("to_provider".into(), to_provider.clone());
                out.push_str(&self.render_element("model_switched", &vars));
            }
            AgentEvent::RetryScheduled {
                turn,
                layer,
                reason,
                attempt,
                max_retries,
                wait_s,
            } => {
                self.finish_inline_streams(&mut out);
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("layer".into(), layer.clone());
                vars.insert("reason".into(), reason.chars().take(180).collect());
                vars.insert("attempt".into(), attempt.to_string());
                if let Some(m) = max_retries {
                    vars.insert("max_retries".into(), m.to_string());
                }
                vars.insert("wait_s".into(), format!("{wait_s:.1}"));
                out.push_str(&self.render_element("retry", &vars));
            }
            AgentEvent::CompactionStarted {
                turn,
                tokens_before,
                reason,
            } => {
                self.finish_inline_streams(&mut out);
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("tokens_before".into(), fmt_commas(*tokens_before));
                vars.insert("reason".into(), format!("{reason:?}").to_ascii_lowercase());
                out.push_str(&self.render_element("compaction_start", &vars));
            }
            AgentEvent::CompactionCompleted {
                turn,
                tokens_before,
                estimated_tokens_after,
                old_items,
                new_items,
            } => {
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("tokens_before".into(), fmt_commas(*tokens_before));
                vars.insert(
                    "estimated_tokens_after".into(),
                    fmt_commas(*estimated_tokens_after),
                );
                vars.insert("old_items".into(), old_items.to_string());
                vars.insert("new_items".into(), new_items.to_string());
                out.push_str(&self.render_element("compaction_done", &vars));
            }
            AgentEvent::CompactionFailed { turn, error } => {
                let mut vars = BTreeMap::new();
                vars.insert("turn".into(), turn.to_string());
                vars.insert("error".into(), error.clone());
                out.push_str(&self.render_element("compaction_failed", &vars));
            }
            AgentEvent::MeterUpdated { meter } => {
                self.finish_inline_streams(&mut out);
                let vars = meter_vars(meter);
                out.push_str(&self.render_element("meter", &vars));
            }
            AgentEvent::Notice { level, message } => {
                self.finish_inline_streams(&mut out);
                if self.is_tty
                    && self.spec.options.tool_display == ToolDisplay::Collapsed
                    && !self.active_tools.is_empty()
                {
                    out.push_str("\r\x1b[2K");
                }
                let mut vars = BTreeMap::new();
                vars.insert("level".into(), sanitize_terminal_preview(level, 32));
                vars.insert("message".into(), sanitize_terminal_multiline(message));
                out.push_str(&self.render_element("notice", &vars));
            }
            AgentEvent::TurnFinished {
                status, summary, ..
            } => {
                self.finish_inline_streams(&mut out);
                if matches!(
                    status,
                    better_protocol::RunStatus::Error
                        | better_protocol::RunStatus::ContextFull
                        | better_protocol::RunStatus::StoppedMaxTurns
                        | better_protocol::RunStatus::StoppedMaxCost
                        | better_protocol::RunStatus::StoppedRefusal
                ) {
                    let mut vars = BTreeMap::new();
                    vars.insert("status".into(), format!("{status:?}").to_ascii_lowercase());
                    vars.insert("summary".into(), summary.clone());
                    out.push_str(&self.render_element("turn_error", &vars));
                }
            }
            AgentEvent::StatusSnapshot { meter, .. } => {
                let vars = meter_vars(meter);
                let rendered = self.render_element("status_detail", &vars);
                if rendered.is_empty() {
                    out.push_str(&self.render_element("meter", &vars));
                } else {
                    out.push_str(&rendered);
                }
            }
            AgentEvent::HookTriggered {
                phase,
                hook_name,
                decision,
                detail,
                ..
            } => {
                if decision != "allow" {
                    self.finish_inline_streams(&mut out);
                    if self.is_tty
                        && self.tool_display() == ToolDisplay::Collapsed
                        && !self.active_tools.is_empty()
                    {
                        out.push_str("\r\x1b[2K");
                    }
                    let summary = match detail
                        .as_deref()
                        .and_then(|d| d.lines().map(str::trim).find(|l| !l.is_empty()))
                    {
                        Some(first) => {
                            let clean = first.replace('\r', "");
                            let clipped = if clean.chars().count() > 160 {
                                let p: String = clean.chars().take(160).collect();
                                format!("{p}…")
                            } else {
                                clean
                            };
                            format!("hook [{phase}/{hook_name}] {decision}: {clipped}")
                        }
                        None => format!("hook [{phase}/{hook_name}] {decision}"),
                    };
                    let level = match decision.as_str() {
                        "block" | "error" => "warn",
                        _ => "info",
                    };
                    let mut vars = BTreeMap::new();
                    vars.insert("level".into(), level.into());
                    vars.insert("message".into(), summary);
                    out.push_str(&self.render_element("notice", &vars));
                }
            }
            AgentEvent::HarnessComponentUsed { .. } => {}
            AgentEvent::SubagentSpawned {
                agent_id,
                name,
                role,
                mode,
                ..
            } => {
                self.finish_inline_streams(&mut out);
                if self.is_tty
                    && self.tool_display() == ToolDisplay::Collapsed
                    && !self.active_tools.is_empty()
                {
                    out.push_str("\r\x1b[2K");
                }
                let mut vars = BTreeMap::new();
                vars.insert("level".into(), "info".into());
                vars.insert(
                    "message".into(),
                    format!("subagent spawned `{name}` ({agent_id}, role={role}, mode={mode})"),
                );
                out.push_str(&self.render_element("notice", &vars));
            }
            AgentEvent::SubagentFinished {
                agent_id,
                status,
                cost_usd,
                worktree_branch,
                ..
            } => {
                self.finish_inline_streams(&mut out);
                if self.is_tty
                    && self.tool_display() == ToolDisplay::Collapsed
                    && !self.active_tools.is_empty()
                {
                    out.push_str("\r\x1b[2K");
                }
                let branch_note = worktree_branch
                    .as_deref()
                    .map(|b| format!(", branch={b}"))
                    .unwrap_or_default();
                let mut vars = BTreeMap::new();
                vars.insert("level".into(), "info".into());
                vars.insert(
                    "message".into(),
                    format!(
                        "subagent `{agent_id}` finished ({status:?}, ${cost_usd:.4}{branch_note})"
                    ),
                );
                out.push_str(&self.render_element("notice", &vars));
            }
            AgentEvent::IpcMessageReceived {
                from_session,
                preview,
                ..
            } => {
                self.finish_inline_streams(&mut out);
                if self.is_tty
                    && self.tool_display() == ToolDisplay::Collapsed
                    && !self.active_tools.is_empty()
                {
                    out.push_str("\r\x1b[2K");
                }
                let clean = sanitize_terminal_preview(preview, 140);
                let mut vars = BTreeMap::new();
                vars.insert("level".into(), "info".into());
                vars.insert(
                    "message".into(),
                    format!("ipc from `{from_session}`: {clean}"),
                );
                out.push_str(&self.render_element("notice", &vars));
            }
            AgentEvent::SubagentProgress { .. }
            | AgentEvent::TeamMessage { .. }
            | AgentEvent::TaskBoardChanged { .. } => {}
            AgentEvent::TurnStarted { .. } => {
                self.turn_seen_tool = false;
                self.active_tools.clear();
            }
            AgentEvent::ModelCallStarted { .. }
            | AgentEvent::AssistantMessage { .. }
            | AgentEvent::SessionRenamed { .. }
            | AgentEvent::SessionAttentionRaised { .. }
            | AgentEvent::SessionAttentionCleared { .. }
            | AgentEvent::GoalUpdated { .. }
            | AgentEvent::LoopsUpdated { .. }
            | AgentEvent::SessionStateSnapshot { .. } => {}
        }
        out
    }

    fn finish_reasoning(&mut self, out: &mut String) {
        if !self.in_reasoning {
            return;
        }
        self.in_reasoning = false;
        let elapsed_s = self
            .reasoning_started
            .take()
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);
        self.reasoning_last_draw = None;
        let content = std::mem::take(&mut self.reasoning_buf);
        let char_count = content.chars().count();
        if !content.trim().is_empty() {
            self.last_reasoning = Some((content, elapsed_s));
        }

        match self.reasoning_display() {
            ReasoningDisplay::Collapsed => {
                if self.is_tty {
                    out.push_str("\r\x1b[2K");
                }
                if char_count > 0 {
                    let mut vars = BTreeMap::new();
                    vars.insert("elapsed_s".into(), format!("{elapsed_s:.1}"));
                    vars.insert("chars".into(), fmt_commas(char_count as u64));
                    out.push_str(&self.render_element("reasoning_collapsed", &vars));
                }
            }
            ReasoningDisplay::Expanded => {
                out.push('\n');
            }
            ReasoningDisplay::Hidden => {}
        }
    }

    fn render_tool_output_preview(&self, text: &str, base_vars: &BTreeMap<String, String>) -> String {
        let mut out = String::new();
        let max_lines = self.spec.options.tool_output_preview_lines;
        if max_lines > 0 && !text.trim().is_empty() {
            let lines: Vec<&str> = text.lines().collect();
            let shown = lines.len().min(max_lines);
            for line in &lines[..shown] {
                let mut lv = BTreeMap::new();
                lv.insert("line".into(), (*line).to_string());
                out.push_str(&self.render_element("tool_output_line", &lv));
            }
            if lines.len() > max_lines {
                let mut ov = base_vars.clone();
                ov.insert("omitted_lines".into(), (lines.len() - max_lines).to_string());
                out.push_str(&self.render_element("tool_output_omitted", &ov));
            }
        }
        out
    }

    fn render_expanded_tool_record(&self, rec: &ToolCallRecord) -> String {
        let mut out = String::new();
        let mut vars = BTreeMap::new();
        vars.insert("tool".into(), rec.tool.clone());
        vars.insert("command".into(), rec.command.clone());
        if let Some(d) = &rec.description {
            vars.insert("description".into(), d.clone());
        }
        if let Some(t) = rec.timeout_s {
            vars.insert("timeout_s".into(), t.to_string());
        }
        vars.insert(
            "exit_code".into(),
            rec.exit_code
                .map(|c| c.to_string())
                .unwrap_or_else(|| "-".into()),
        );
        vars.insert("duration_s".into(), format!("{:.1}", rec.duration_s));
        vars.insert("total_chars".into(), fmt_commas(rec.total_chars as u64));
        if rec.killed {
            vars.insert("killed".into(), "true".into());
        }
        if let Some(p) = &rec.full_output_path {
            vars.insert("full_output_path".into(), p.clone());
        }
        out.push_str(&self.render_element("tool_start", &vars));
        if self.spec.options.show_bash_command && !rec.command.is_empty() {
            out.push_str(&self.render_element("tool_command", &vars));
        }
        out.push_str(&self.render_element("tool_end", &vars));
        out.push_str(&self.render_tool_output_preview(&rec.output_text, &vars));
        out
    }

    fn finish_inline_streams(&mut self, out: &mut String) {
        self.finish_reasoning(out);
        if self.in_assistant {
            self.in_assistant = false;
            if self.spec.options.render_markdown {
                out.push_str(&self.markdown.finish());
            } else {
                out.push('\n');
            }
        }
    }

    fn eval_nodes(
        &self,
        nodes: &[Node],
        vars: &BTreeMap<String, String>,
        style_stack: &mut Vec<ContentStyle>,
    ) -> String {
        let mut out = String::new();
        for node in nodes {
            match node {
                Node::Literal(s) => out.push_str(&self.format_with_stack(s, style_stack)),
                Node::Var(k) => {
                    if let Some(val) = vars.get(k) {
                        out.push_str(&self.format_with_stack(val, style_stack));
                    }
                }
                Node::Sprite(name) => {
                    if let Some(rendered) = self.compiled_sprites.get(name) {
                        out.push_str(rendered);
                    }
                }
                Node::Conditional { key, body } => {
                    if vars.get(key).is_some_and(|v| !v.is_empty()) {
                        out.push_str(&self.eval_nodes(body, vars, style_stack));
                    }
                }
                Node::Styled { style_expr, body } => {
                    let layer = resolve_style(&self.resolved_theme, style_expr);
                    style_stack.push(layer);
                    out.push_str(&self.eval_nodes(body, vars, style_stack));
                    style_stack.pop();
                }
            }
        }
        out
    }

    fn format_with_stack(&self, text: &str, stack: &[ContentStyle]) -> String {
        if !self.use_color || text.is_empty() || stack.is_empty() {
            return text.to_string();
        }
        let merged = merge_styles(stack);
        StyledContent::new(merged, text).to_string()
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

fn resolve_style(theme: &HashMap<String, ContentStyle>, expr: &str) -> ContentStyle {
    let key = expr.trim();
    if let Some(st) = theme.get(key) {
        return *st;
    }
    parse_style_expr(expr)
}

fn meter_vars(m: &MeterSnapshot) -> BTreeMap<String, String> {
    let mut vars = BTreeMap::new();
    vars.insert("turn".into(), m.turn.to_string());
    vars.insert("model".into(), m.model.clone());
    vars.insert("provider".into(), m.provider.clone());
    vars.insert(
        "last_context_tokens".into(),
        fmt_commas(m.last_context_tokens),
    );
    if let Some(w) = m.context_window {
        vars.insert("context_window".into(), fmt_commas(w));
    }
    vars.insert(
        "total_input_tokens".into(),
        fmt_commas(m.total_input_tokens),
    );
    vars.insert(
        "total_cached_tokens".into(),
        fmt_commas(m.total_cached_tokens),
    );
    if m.total_input_tokens > 0 && m.total_cached_tokens > 0 {
        let pct = (m.total_cached_tokens as f64 * 100.0 / m.total_input_tokens as f64).round();
        vars.insert("cache_pct".into(), format!("{pct:.0}"));
    }
    vars.insert(
        "total_output_tokens".into(),
        fmt_commas(m.total_output_tokens),
    );
    if let Some(cost) = m.cost_usd {
        vars.insert("cost_usd".into(), format!("{cost:.4}"));
    }
    vars.insert("elapsed_s".into(), format!("{:.1}", m.elapsed_s));
    vars.insert("transcript_items".into(), m.transcript_items.to_string());
    vars.insert("transcript_edits".into(), m.transcript_edits.to_string());
    vars
}

/// Parse a style expression such as `"cyan bold"`, `"#ff8a2a dim"`, `"red underline"`.
fn parse_style_expr(expr: &str) -> ContentStyle {
    let mut style = ContentStyle::new();
    for token in expr.split_whitespace() {
        let low = token.to_ascii_lowercase();
        match low.as_str() {
            "bold" => style.attributes.set(Attribute::Bold),
            "dim" => style.attributes.set(Attribute::Dim),
            "italic" => style.attributes.set(Attribute::Italic),
            "underline" => style.attributes.set(Attribute::Underlined),
            "default" | "reset" => {}
            other => {
                if let Some(bg) = other.strip_prefix("bg:") {
                    if let Some(color) = parse_color(bg) {
                        style.background_color = Some(color);
                    }
                } else {
                    let raw = other.strip_prefix("fg:").unwrap_or(other);
                    if let Some(color) = parse_color(raw) {
                        style.foreground_color = Some(color);
                    }
                }
            }
        }
    }
    style
}

fn parse_color(s: &str) -> Option<Color> {
    if let Some(hex) = s.strip_prefix('#')
        && hex.len() == 6
    {
        let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
        let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
        let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
        return Some(Color::Rgb { r, g, b });
    }
    match s {
        "black" => Some(Color::Black),
        "red" => Some(Color::Red),
        "green" => Some(Color::Green),
        "yellow" => Some(Color::Yellow),
        "blue" => Some(Color::Blue),
        "magenta" => Some(Color::Magenta),
        "cyan" => Some(Color::Cyan),
        "white" => Some(Color::White),
        "gray" | "grey" => Some(Color::DarkGrey),
        _ => None,
    }
}

/// Compile a declarative `SpriteSpec` pixel grid into half-block (`▀` / `▄` / `█`) terminal lines.
/// Every pair of pixel rows packs into one terminal line so icons have square pixel proportions
/// and smooth 24-bit TrueColor shading.
fn compile_halfblock_sprite(sprite: &SpriteSpec, use_color: bool) -> String {
    if sprite.rows.is_empty() {
        return String::new();
    }
    let mut palette: HashMap<char, Option<Color>> = HashMap::new();
    for (k, v) in &sprite.palette {
        let mut chars = k.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            let trimmed = v.trim().to_ascii_lowercase();
            let color = if trimmed.is_empty() || trimmed == "transparent" || trimmed == "none" {
                None
            } else {
                parse_color(&trimmed)
            };
            palette.insert(ch, color);
        }
    }

    let grid: Vec<Vec<Option<Color>>> = sprite
        .rows
        .iter()
        .map(|row| {
            row.chars()
                .map(|ch| palette.get(&ch).copied().flatten())
                .collect()
        })
        .collect();
    let max_w = grid.iter().map(|r| r.len()).max().unwrap_or(0);
    if max_w == 0 {
        return String::new();
    }

    let mut lines: Vec<String> = Vec::with_capacity(grid.len().div_ceil(2));
    for pair in grid.chunks(2) {
        let top = &pair[0];
        let bot: &[Option<Color>] = pair.get(1).map(Vec::as_slice).unwrap_or(&[]);
        let mut line = String::new();
        let mut cur_fg: Option<Color> = None;
        let mut cur_bg: Option<Color> = None;

        for x in 0..max_w {
            let t = top.get(x).copied().flatten();
            let b = bot.get(x).copied().flatten();

            if !use_color {
                let ch = match (t.is_some(), b.is_some()) {
                    (false, false) => ' ',
                    (true, true) => '█',
                    (true, false) => '▀',
                    (false, true) => '▄',
                };
                line.push(ch);
                continue;
            }

            let (ch, want_fg, want_bg) = match (t, b) {
                (None, None) => (' ', None, None),
                (Some(tc), Some(bc)) if tc == bc => ('█', Some(tc), None),
                (Some(tc), Some(bc)) => ('▀', Some(tc), Some(bc)),
                (Some(tc), None) => ('▀', Some(tc), None),
                (None, Some(bc)) => ('▄', Some(bc), None),
            };

            if want_fg != cur_fg || want_bg != cur_bg {
                if want_fg.is_none() && want_bg.is_none() {
                    line.push_str("\x1b[0m");
                } else {
                    if want_bg.is_none() && cur_bg.is_some() {
                        line.push_str("\x1b[49m");
                    }
                    if want_fg.is_none() && cur_fg.is_some() {
                        line.push_str("\x1b[39m");
                    }
                    if let Some(fg) = want_fg
                        && Some(fg) != cur_fg
                    {
                        push_ansi_color(&mut line, fg, false);
                    }
                    if let Some(bg) = want_bg
                        && Some(bg) != cur_bg
                    {
                        push_ansi_color(&mut line, bg, true);
                    }
                }
                cur_fg = want_fg;
                cur_bg = want_bg;
            }
            line.push(ch);
        }

        if use_color && (cur_fg.is_some() || cur_bg.is_some()) {
            line.push_str("\x1b[0m");
        }
        lines.push(line);
    }

    lines.join("\n")
}

fn push_ansi_color(out: &mut String, color: Color, is_bg: bool) {
    let base = if is_bg { 48 } else { 38 };
    match color {
        Color::Rgb { r, g, b } => {
            use std::fmt::Write;
            let _ = write!(out, "\x1b[{base};2;{r};{g};{b}m");
        }
        other => {
            let mut st = ContentStyle::new();
            if is_bg {
                st.background_color = Some(other);
            } else {
                st.foreground_color = Some(other);
            }
            let rendered = StyledContent::new(st, "").to_string();
            if let Some(prefix) = rendered.strip_suffix("\x1b[0m") {
                out.push_str(prefix);
            }
        }
    }
}

/// Recursive-descent parser for declarative UI templates supporting `{var}`,
/// `{?var}...{/var}` conditionals, `[style]...[/]` nested spans, and `\{` / `\[` escapes.
fn parse_template(input: &str) -> Vec<Node> {
    fn parse_until(s: &str, stop_token: Option<&str>) -> (Vec<Node>, usize) {
        let mut nodes = Vec::new();
        let mut lit = String::new();
        let mut i = 0;

        while i < s.len() {
            if let Some(stop) = stop_token
                && s[i..].starts_with(stop)
            {
                if !lit.is_empty() {
                    nodes.push(Node::Literal(std::mem::take(&mut lit)));
                }
                return (nodes, i + stop.len());
            }

            let rest = &s[i..];

            // Backslash escapes for literal `{`, `[`, or `\`.
            if let Some(after_bs) = rest.strip_prefix('\\')
                && let Some(next_ch) = after_bs.chars().next()
                && matches!(next_ch, '{' | '}' | '[' | ']' | '\\')
            {
                lit.push(next_ch);
                i += 1 + next_ch.len_utf8();
                continue;
            }

            // Conditional block: {?key}...{/key}
            if let Some(after_q) = rest.strip_prefix("{?")
                && let Some(close) = after_q.find('}')
            {
                let key = &after_q[..close];
                if is_ident(key) {
                    if !lit.is_empty() {
                        nodes.push(Node::Literal(std::mem::take(&mut lit)));
                    }
                    let end_tag = format!("{{/{key}}}");
                    let inner_start = i + 2 + close + 1;
                    let (body, consumed) = parse_until(&s[inner_start..], Some(&end_tag));
                    nodes.push(Node::Conditional {
                        key: key.to_string(),
                        body,
                    });
                    i = inner_start + consumed;
                    continue;
                }
            }

            // Sprite interpolation: {@sprite_name}
            if let Some(after_at) = rest.strip_prefix("{@")
                && let Some(close) = after_at.find('}')
            {
                let key = &after_at[..close];
                if is_ident(key) {
                    if !lit.is_empty() {
                        nodes.push(Node::Literal(std::mem::take(&mut lit)));
                    }
                    nodes.push(Node::Sprite(key.to_string()));
                    i += close + 3;
                    continue;
                }
            }

            // Variable interpolation: {key}
            if let Some(after_open) = rest.strip_prefix('{')
                && let Some(close) = after_open.find('}')
            {
                let key = &after_open[..close];
                if is_ident(key) {
                    if !lit.is_empty() {
                        nodes.push(Node::Literal(std::mem::take(&mut lit)));
                    }
                    nodes.push(Node::Var(key.to_string()));
                    i += close + 2;
                    continue;
                }
            }

            // Inline style span: [style]...[/]
            if let Some(after_br) = rest.strip_prefix('[')
                && !after_br.starts_with('/')
                && let Some(close) = after_br.find(']')
            {
                let style_expr = &after_br[..close];
                if !style_expr.is_empty()
                    && style_expr
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '#' | ':' | ' '))
                    && s[i + close + 2..].contains("[/]")
                {
                    if !lit.is_empty() {
                        nodes.push(Node::Literal(std::mem::take(&mut lit)));
                    }
                    let inner_start = i + close + 2;
                    let (body, consumed) = parse_until(&s[inner_start..], Some("[/]"));
                    nodes.push(Node::Styled {
                        style_expr: style_expr.to_string(),
                        body,
                    });
                    i = inner_start + consumed;
                    continue;
                }
            }

            let ch = rest.chars().next().expect("non-empty slice");
            lit.push(ch);
            i += ch.len_utf8();
        }

        if !lit.is_empty() {
            nodes.push(Node::Literal(lit));
        }
        (nodes, i)
    }

    parse_until(input, None).0
}

fn is_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Compute terminal display column width of a string containing ANSI escape sequences.
pub fn display_width(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut width = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i = skip_ansi_escape(bytes, i);
            continue;
        }
        let rest = &s[i..];
        let next_esc = rest.find('\x1b').unwrap_or(rest.len());
        width += UnicodeWidthStr::width(&rest[..next_esc]);
        i += next_esc;
    }
    width
}

/// Truncate a string (which may contain ANSI escape sequences) so its rendered column
/// width does not exceed `max_width`. Preserves escape sequences and resets SGR on cut.
pub fn truncate_ansi_to_width(s: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut out = String::new();
    let mut col = 0usize;
    let mut saw_ansi = false;
    let mut truncated = false;

    while i < bytes.len() {
        if bytes[i] == 0x1b {
            let end = skip_ansi_escape(bytes, i);
            out.push_str(&s[i..end]);
            saw_ansi = true;
            i = end;
            continue;
        }
        let ch = s[i..].chars().next().expect("valid utf-8 boundary");
        let w = UnicodeWidthChar::width(ch).unwrap_or(0);
        if col + w > max_width {
            truncated = true;
            break;
        }
        out.push(ch);
        col += w;
        i += ch.len_utf8();
    }

    if truncated && saw_ansi {
        out.push_str("\x1b[0m");
    }
    out
}

fn skip_ansi_escape(bytes: &[u8], start: usize) -> usize {
    let n = bytes.len();
    if start + 1 >= n {
        return n;
    }
    match bytes[start + 1] {
        // CSI: ESC [ ... final byte 0x40..=0x7E
        b'[' => {
            let mut j = start + 2;
            while j < n {
                if (0x40..=0x7e).contains(&bytes[j]) {
                    return j + 1;
                }
                j += 1;
            }
            n
        }
        // OSC: ESC ] ... BEL or ESC \
        b']' => {
            let mut j = start + 2;
            while j < n {
                if bytes[j] == 0x07 {
                    return j + 1;
                }
                if bytes[j] == 0x1b && j + 1 < n && bytes[j + 1] == b'\\' {
                    return j + 2;
                }
                j += 1;
            }
            n
        }
        _ => (start + 2).min(n),
    }
}

/// Replace leading `$HOME` prefix with `~` for compact display.
pub fn shorten_home(path: &str) -> String {
    if let Some(home) = std::env::var_os("HOME").and_then(|h| h.into_string().ok())
        && !home.is_empty()
    {
        let home_trimmed = home.trim_end_matches('/');
        if path == home_trimmed {
            return "~".to_string();
        }
        if let Some(rest) = path.strip_prefix(home_trimmed)
            && rest.starts_with('/')
        {
            return format!("~{rest}");
        }
    }
    path.to_string()
}

/// Compact context usage formatter for the bottom status bar (e.g., `1.2k/128k`).
pub fn format_ctx_short(used: u64, window: Option<u64>) -> String {
    match window {
        Some(win) if win > 0 => format!("{}/{}", compact_tokens(used), compact_tokens(win)),
        _ if used > 0 => format!("{} ctx", compact_tokens(used)),
        _ => String::new(),
    }
}

fn compact_tokens(n: u64) -> String {
    if n < 1_000 {
        n.to_string()
    } else if n < 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else if n < 1_000_000 {
        format!("{}k", n / 1_000)
    } else {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    }
}

/// Compact single-line label for collapsed tool call rows (prefers description, else truncated command).
fn tool_label(description: Option<&str>, command: &str) -> String {
    let raw = description
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| command.lines().next().unwrap_or("").trim());
    let mut out = String::new();
    let mut chars = raw.chars();
    for ch in chars.by_ref().take(56) {
        out.push(ch);
    }
    if chars.next().is_some() {
        out.push('…');
    }
    out
}

/// Strip ANSI CSI/OSC/DCS escape sequences and collapse control characters (including newlines)
/// into single spaces before truncating to `max_chars`.
pub(crate) fn sanitize_terminal_preview(raw: &str, max_chars: usize) -> String {
    let cleaned = better_session::sanitize_terminal_compact(raw);
    let trimmed = cleaned.trim();
    if trimmed.chars().count() > max_chars {
        let p: String = trimmed.chars().take(max_chars).collect();
        format!("{p}…")
    } else {
        trimmed.to_string()
    }
}

/// Strip ANSI CSI/OSC/DCS escape sequences and C0/C1 control characters while preserving `\n`.
pub(crate) fn sanitize_terminal_multiline(raw: &str) -> String {
    better_session::sanitize_terminal_multiline(raw, "  ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_variables_conditionals_and_escapes() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        spec.elements.insert(
            "custom".into(),
            crate::ui_spec::ElementSpec {
                enabled: true,
                style: None,
                template: r"[brand]T{turn}[/]{?cost} (${cost}){/cost}{?missing} NOPE{/missing} \[ok\] \{raw\}"
                    .into(),
            },
        );
        let renderer = UiRenderer::new(spec, false);
        let mut vars = BTreeMap::new();
        vars.insert("turn".into(), "3".into());
        vars.insert("cost".into(), "0.0012".into());
        assert_eq!(
            renderer.render_element("custom", &vars),
            "T3 ($0.0012) [ok] {raw}"
        );
    }

    #[test]
    fn preserves_outer_style_after_nested_span() {
        let mut spec = UiSpec::default();
        spec.options.color = true;
        spec.elements.insert(
            "nested".into(),
            crate::ui_spec::ElementSpec {
                enabled: true,
                style: None,
                template: "[cyan]outer [bold]inner[/] tail[/]".into(),
            },
        );
        let renderer = UiRenderer::new(spec, true);
        let rendered = renderer.render_element("nested", &BTreeMap::new());
        // `tail` must still be wrapped with ANSI cyan escape codes after inner span ends.
        assert!(rendered.contains("outer "));
        assert!(rendered.contains("inner"));
        assert!(rendered.contains(" tail"));
        assert!(rendered.matches("\x1b[").count() >= 4);
    }

    #[test]
    fn user_toml_partially_overrides_default_spec() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ui.toml");
        std::fs::write(
            &path,
            "[elements.prompt]\ntemplate = \"my-agent:{model}> \"\n",
        )
        .unwrap();
        let spec = UiSpec::load_with_override(Some(&path)).unwrap();
        let renderer = UiRenderer::new(spec, false);
        assert_eq!(
            renderer.render_prompt("deepseek-chat", "openai-chat", "/tmp/work"),
            "my-agent:deepseek-chat> "
        );
        assert!(renderer.spec.elements.get("banner_icon").unwrap().enabled);
        assert!(renderer.spec.elements.get("status_right").unwrap().enabled);
        assert!(renderer.spec.elements.get("status_detail").unwrap().enabled);
    }

    #[test]
    fn display_width_ignores_ansi_and_counts_cjk() {
        let s = "\x1b[38;2;0;215;175m衔尾蛇\x1b[0m ok";
        assert_eq!(display_width(s), 6 + 3);
    }

    #[test]
    fn renders_side_by_side_ouroboros_banner() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        let renderer = UiRenderer::new(spec, false);
        let mut vars = BTreeMap::new();
        vars.insert("version".into(), "0.1.0".into());
        vars.insert("model".into(), "deepseek-chat".into());
        vars.insert("provider".into(), "openai-chat".into());
        vars.insert("cwd_short".into(), "~/workspace/Better".into());

        let banner = renderer.render_banner(&vars);
        assert!(banner.contains('█') || banner.contains('▀') || banner.contains('▄'));
        assert!(banner.contains("Better v0.1.0"));
        assert!(banner.contains("deepseek-chat · openai-chat"));
        assert!(banner.contains("~/workspace/Better"));
    }

    #[test]
    fn compiles_halfblock_sprite_with_truecolor_and_fallback() {
        let mut sprite = SpriteSpec::default();
        sprite.palette.insert(".".into(), "transparent".into());
        sprite.palette.insert("a".into(), "#10e8a8".into());
        sprite.palette.insert("b".into(), "#ff8a2a".into());
        sprite.rows = vec![".a.".into(), "abb".into()];

        let mono = compile_halfblock_sprite(&sprite, false);
        assert_eq!(mono, "▄█▄");
        assert_eq!(display_width(&mono), 3);

        let colored = compile_halfblock_sprite(&sprite, true);
        assert_eq!(display_width(&colored), 3);
        assert!(colored.contains("\x1b[38;2;16;232;168m"));
        assert!(colored.contains("\x1b[48;2;255;138;42m"));
        assert!(colored.ends_with("\x1b[0m"));
    }

    #[test]
    fn status_bar_aligns_left_and_right_within_width() {
        let mut spec = UiSpec::default();
        spec.options.color = true;
        let renderer = UiRenderer::new(spec, true);
        let mut vars = BTreeMap::new();
        vars.insert("mode".into(), "auto".into());
        vars.insert("model".into(), "deepseek-chat".into());
        vars.insert("ctx_short".into(), "1.2k/128k".into());

        let wide = renderer.render_status_bar(80, &vars);
        assert_eq!(display_width(&wide), 80);

        let narrow = renderer.render_status_bar(24, &vars);
        assert!(display_width(&narrow) <= 24);
    }

    #[test]
    fn renders_completion_items_and_more_indicator() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        let renderer = UiRenderer::new(spec, false);

        let sel = renderer.render_completion_item("/compact", "Compact earlier context", true, 80);
        let reg = renderer.render_completion_item("/context", "Show transcript.json path", false, 80);
        let more = renderer.render_completion_more(0, 4, 80);

        assert!(sel.starts_with("❯ /compact"));
        assert!(sel.contains("Compact earlier context"));
        assert!(reg.starts_with("  /context"));
        assert_eq!(
            display_width(&sel[..sel.find("Compact").unwrap()]),
            display_width(&reg[..reg.find("Show").unwrap()])
        );
        assert_eq!(more, "  ↓ 4 more");
    }

    #[test]
    fn collapses_reasoning_and_expands_on_demand() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        spec.options.reasoning_display = ReasoningDisplay::Collapsed;
        let mut renderer = UiRenderer::new(spec, false);

        let r1 = EventEnvelope::new(
            1,
            0,
            "s",
            AgentEvent::ReasoningDelta {
                turn: 1,
                delta: "step 1: check files\nstep 2: compute".into(),
            },
        );
        // Non-TTY collapsed mode buffers silently until thinking finishes
        assert!(renderer.render_event(&r1).is_empty());

        let t1 = EventEnvelope::new(
            2,
            0,
            "s",
            AgentEvent::TextDelta {
                turn: 1,
                delta: "Done.\n".into(),
            },
        );
        let done = EventEnvelope::new(
            3,
            0,
            "s",
            AgentEvent::TurnFinished {
                turn: 1,
                status: better_protocol::RunStatus::Replied,
                summary: "Done.".into(),
            },
        );
        let mut out = renderer.render_event(&t1);
        out.push_str(&renderer.render_event(&done));
        assert!(out.contains("▸ Thought for "));
        assert!(out.contains("35 chars"));
        assert!(out.contains("Done."));

        // Expanding last reasoning returns full buffered thinking
        let expanded = renderer.render_last_reasoning().unwrap();
        assert!(expanded.contains("▾ Thinking"));
        assert!(expanded.contains("step 1: check files"));
        assert!(expanded.contains("step 2: compute"));
    }

    #[test]
    fn collapses_tool_calls_and_expands_on_demand() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        spec.options.tool_display = ToolDisplay::Collapsed;
        let mut renderer = UiRenderer::new(spec, false);

        let start = EventEnvelope::new(
            1,
            0,
            "s",
            AgentEvent::ToolCallStarted {
                turn: 1,
                call_id: "call_1".into(),
                tool: "bash".into(),
                command: "ls -la".into(),
                description: Some("List workspace".into()),
                timeout_s: Some(120),
                output_path: None,
            },
        );
        assert!(renderer.render_event(&start).is_empty());

        let done = EventEnvelope::new(
            2,
            0,
            "s",
            AgentEvent::ToolCallFinished {
                turn: 1,
                call_id: "call_1".into(),
                tool: "bash".into(),
                output: better_protocol::ToolOutputPreview {
                    text: "Cargo.toml\ncrates\n".into(),
                    exit_code: Some(0),
                    duration_s: 0.1,
                    total_chars: 18,
                    killed: false,
                    full_output_path: None,
                },
            },
        );
        let collapsed = renderer.render_event(&done);
        assert!(collapsed.contains("▸ bash List workspace ✓"));
        assert!(collapsed.contains("2 lines"));
        assert!(!collapsed.contains("Cargo.toml"));

        let expanded = renderer.render_last_tools().unwrap();
        assert!(expanded.contains("$ ls -la"));
        assert!(expanded.contains("Cargo.toml"));
    }

    #[test]
    fn renders_hook_triggered_clears_tty_spinner_truncates_and_suppresses_allow() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        spec.options.tool_display = ToolDisplay::Collapsed;
        let mut renderer = UiRenderer::new(spec, true);

        let start = EventEnvelope::new(
            1,
            0,
            "s",
            AgentEvent::ToolCallStarted {
                turn: 1,
                call_id: "c1".into(),
                tool: "bash".into(),
                command: "echo hi".into(),
                description: Some("Run check".into()),
                timeout_s: Some(10),
                output_path: None,
            },
        );
        let _ = renderer.render_event(&start);

        let allow = EventEnvelope::new(
            2,
            0,
            "s",
            AgentEvent::HookTriggered {
                turn: 1,
                phase: "pre_bash".into(),
                hook_name: "ok".into(),
                decision: "allow".into(),
                detail: None,
                duration_ms: 1,
            },
        );
        assert!(renderer.render_event(&allow).is_empty());

        let long_detail = format!("\n\n{}\nsecond line", "x".repeat(220));
        let block = EventEnvelope::new(
            3,
            0,
            "s",
            AgentEvent::HookTriggered {
                turn: 1,
                phase: "pre_bash".into(),
                hook_name: "guard".into(),
                decision: "block".into(),
                detail: Some(long_detail),
                duration_ms: 2,
            },
        );
        let out = renderer.render_event(&block);
        assert!(out.starts_with("\r\x1b[2K"), "must clear active TTY spinner line: {out:?}");
        assert!(out.contains("hook [pre_bash/guard] block:"));
        assert!(out.contains('…'));
        assert!(!out.contains("second line"));
    }

    #[test]
    fn renders_subagent_and_ipc_events_flushing_assistant_stream_and_stripping_ansi() {
        let mut spec = UiSpec::default();
        spec.options.color = false;
        let mut renderer = UiRenderer::new(spec, true);

        // Start streaming assistant text (no trailing newline yet).
        let _ = renderer.render_event(&EventEnvelope::new(
            1,
            0,
            "s",
            AgentEvent::TextDelta {
                turn: 1,
                delta: "Working on it".into(),
            },
        ));
        assert!(renderer.in_assistant);

        let spawned = renderer.render_event(&EventEnvelope::new(
            2,
            0,
            "s",
            AgentEvent::SubagentSpawned {
                agent_id: "ag-1".into(),
                name: "explorer".into(),
                role: "explorer".into(),
                mode: "background".into(),
                parent_call_id: None,
                workdir: "/repo".into(),
            },
        ));
        assert!(!renderer.in_assistant, "must flush inline assistant stream");
        assert!(spawned.contains("subagent spawned `explorer`"));

        let ipc = renderer.render_event(&EventEnvelope::new(
            3,
            0,
            "s",
            AgentEvent::IpcMessageReceived {
                from_session: "sess-2".into(),
                msg_id: "m1".into(),
                preview: "\x1b[31mALERT\x1b[0m\nline2\x07".into(),
            },
        ));
        assert!(!ipc.contains('\x1b'));
        assert!(!ipc.contains('\x07'));
        assert!(ipc.contains("ipc from `sess-2`: ALERT line2"));
    }
}
