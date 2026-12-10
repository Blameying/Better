use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const DEFAULT_UI_TOML: &str = include_str!("default_ui.toml");

/// How model thinking / reasoning tokens are displayed in the inline UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningDisplay {
    /// Fold thinking into a single live-updating line (`▸ Thought for 1.2s (...)`),
    /// expandable on demand via `Ctrl+O` or `/thinking show`.
    #[default]
    Collapsed,
    /// Stream full thinking tokens inline as they arrive.
    Expanded,
    /// Do not display thinking tokens.
    Hidden,
}

impl ReasoningDisplay {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Collapsed => "collapsed",
            Self::Expanded => "expanded",
            Self::Hidden => "hidden",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "collapse" | "collapsed" | "fold" | "folded" => Some(Self::Collapsed),
            "expand" | "expanded" | "full" | "on" => Some(Self::Expanded),
            "hide" | "hidden" | "off" | "none" => Some(Self::Hidden),
            _ => None,
        }
    }
}

/// How tool calls (e.g. `bash`) are displayed in the inline UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ToolDisplay {
    /// Fold each tool call into a single live-updating summary line (`▸ bash · ... ✓`),
    /// expandable on demand via `Ctrl+O` or `/tools show`.
    #[default]
    Collapsed,
    /// Show full tool header, command, exit status, and output preview lines.
    Expanded,
    /// Do not display tool calls inline (still captured for `/tools show`).
    Hidden,
}

impl ToolDisplay {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Collapsed => "collapsed",
            Self::Expanded => "expanded",
            Self::Hidden => "hidden",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "collapse" | "collapsed" | "fold" | "folded" => Some(Self::Collapsed),
            "expand" | "expanded" | "full" | "on" => Some(Self::Expanded),
            "hide" | "hidden" | "off" | "none" => Some(Self::Hidden),
            _ => None,
        }
    }
}

/// Global UI behavior toggles parsed from `ui.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiOptions {
    pub color: bool,
    pub show_reasoning: bool,
    pub reasoning_display: ReasoningDisplay,
    pub tool_display: ToolDisplay,
    pub render_markdown: bool,
    pub code_theme: String,
    pub show_bash_command: bool,
    pub tool_output_preview_lines: usize,
    pub rule_char: String,
    pub banner_gap: usize,
    pub completion_max_items: usize,
    pub completion_col_width: usize,
}

impl Default for UiOptions {
    fn default() -> Self {
        Self {
            color: true,
            show_reasoning: true,
            reasoning_display: ReasoningDisplay::Collapsed,
            tool_display: ToolDisplay::Collapsed,
            render_markdown: true,
            code_theme: "base16-ocean.dark".to_string(),
            show_bash_command: true,
            tool_output_preview_lines: 12,
            rule_char: "─".to_string(),
            banner_gap: 3,
            completion_max_items: 6,
            completion_col_width: 18,
        }
    }
}

/// Declarative definition of one UI element.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ElementSpec {
    pub enabled: bool,
    pub style: Option<String>,
    pub template: String,
}

impl Default for ElementSpec {
    fn default() -> Self {
        Self {
            enabled: true,
            style: None,
            template: String::new(),
        }
    }
}

/// Declarative half-block pixel-art sprite rendered with 24-bit TrueColor (`▀` / `▄` / `█`).
/// Each character in `rows` represents one square pixel mapped through `palette`
/// (`"transparent"` or omitted = terminal background). Every two pixel rows pack into
/// one terminal line so icons stay crisp and aspect-ratio accurate.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpriteSpec {
    pub palette: HashMap<String, String>,
    pub rows: Vec<String>,
}

/// Complete declarative UI specification. Users can override any subset of options,
/// theme tokens, sprites, or element templates via `~/.better/ui.toml` or `--ui-config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UiSpec {
    #[serde(default)]
    pub options: UiOptions,
    #[serde(default)]
    pub theme: HashMap<String, String>,
    #[serde(default)]
    pub sprites: HashMap<String, SpriteSpec>,
    #[serde(default)]
    pub elements: HashMap<String, ElementSpec>,
}

impl Default for UiSpec {
    fn default() -> Self {
        toml::from_str(DEFAULT_UI_TOML).expect("built-in default_ui.toml must be valid")
    }
}

impl UiSpec {
    /// Load default UI spec and deep-merge any user TOML/JSON overrides on top.
    /// If `path` is absent on disk, falls back to the built-in default spec.
    pub fn load_with_override(path: Option<&Path>) -> anyhow::Result<Self> {
        let mut base: toml::Value = toml::from_str(DEFAULT_UI_TOML)?;
        if let Some(p) = path
            && p.is_file()
        {
            merge_override_file(&mut base, p)?;
        }
        let spec: UiSpec = base.try_into()?;
        Ok(spec)
    }

    /// Load UI spec using an explicit `--ui-config` path (which must exist and be a regular file)
    /// or falling back to an optional default path (`~/.better/ui.toml`).
    pub fn load_explicit_or_default(
        explicit: Option<&Path>,
        default_path: &Path,
    ) -> anyhow::Result<Self> {
        if let Some(p) = explicit {
            if !p.exists() {
                anyhow::bail!("UI config file does not exist: {}", p.display());
            }
            if !p.is_file() {
                anyhow::bail!("UI config path is not a file: {}", p.display());
            }
            let mut base: toml::Value = toml::from_str(DEFAULT_UI_TOML)?;
            merge_override_file(&mut base, p)?;
            let spec: UiSpec = base.try_into()?;
            return Ok(spec);
        }
        Self::load_with_override(Some(default_path))
    }
}

fn strip_json_nulls(val: &mut serde_json::Value) {
    match val {
        serde_json::Value::Object(map) => {
            map.retain(|_, v| !v.is_null());
            for v in map.values_mut() {
                strip_json_nulls(v);
            }
        }
        serde_json::Value::Array(items) => {
            items.retain(|v| !v.is_null());
            for item in items {
                strip_json_nulls(item);
            }
        }
        _ => {}
    }
}

fn merge_override_file(base: &mut toml::Value, p: &Path) -> anyhow::Result<()> {
    let raw = fs::read_to_string(p)?;
    let user_val: toml::Value = if p
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    {
        let mut jv: serde_json::Value = serde_json::from_str(&raw)?;
        strip_json_nulls(&mut jv);
        toml::Value::try_from(jv)?
    } else {
        toml::from_str(&raw)?
    };
    merge_toml(base, user_val);
    Ok(())
}

fn merge_toml(base: &mut toml::Value, overlay: toml::Value) {
    match (base, overlay) {
        (toml::Value::Table(b), toml::Value::Table(o)) => {
            for (k, v) in o {
                match b.get_mut(&k) {
                    Some(existing) => merge_toml(existing, v),
                    None => {
                        b.insert(k, v);
                    }
                }
            }
        }
        (slot, val) => *slot = val,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_json_nulls_removes_array_and_object_nulls() {
        let mut val = serde_json::json!({
            "a": null,
            "b": [1, null, {"x": null, "y": "ok"}, null]
        });
        strip_json_nulls(&mut val);
        assert_eq!(val, serde_json::json!({"b": [1, {"y": "ok"}]}));
        assert!(toml::Value::try_from(val).is_ok());
    }
}
