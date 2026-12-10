use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Parsed metadata from a `skills/<name>/SKILL.md` frontmatter block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillMeta {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub triggers: Vec<String>,
    #[serde(default)]
    pub requires: Vec<String>,
}

/// Parsed metadata from a `sub_agents/<name>/AGENT.md` frontmatter block.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubAgentMeta {
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub max_turns: Option<u64>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default)]
    pub disallowed_tools: Vec<String>,
    #[serde(default)]
    pub isolation: Option<String>,
    #[serde(default)]
    pub background: bool,
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
}

enum FrontmatterFormat {
    YamlSubset,
    Toml,
}

/// Split a Markdown document into `(format, frontmatter_block, body)`.
/// Supports `---` (YAML subset) and `+++` (TOML) delimiters at the very start of the file.
fn split_frontmatter(content: &str) -> Result<(FrontmatterFormat, &str, &str), String> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let (delim, fmt) = if content.starts_with("---\n") || content.starts_with("---\r\n") {
        ("---", FrontmatterFormat::YamlSubset)
    } else if content.starts_with("+++\n") || content.starts_with("+++\r\n") {
        ("+++", FrontmatterFormat::Toml)
    } else {
        return Err("missing frontmatter header (expected opening `---` or `+++`)".to_string());
    };

    let after_open = &content[delim.len()..];
    let after_open = after_open
        .strip_prefix("\r\n")
        .or_else(|| after_open.strip_prefix('\n'))
        .ok_or_else(|| "malformed frontmatter opening line".to_string())?;

    let mut offset = 0;
    for line in after_open.split_inclusive('\n') {
        let clean = line.trim_end_matches(['\r', '\n']);
        if clean == delim {
            let block = &after_open[..offset];
            let body = &after_open[offset + line.len()..];
            return Ok((fmt, block, body));
        }
        offset += line.len();
    }

    Err(format!("unclosed frontmatter block (missing closing `{delim}`)"))
}

#[derive(Debug, Clone)]
enum YamlVal {
    Scalar(String),
    List(Vec<String>),
}

/// Strip an unquoted trailing `# ...` comment while respecting single/double quotes and escapes.
fn strip_inline_comment(raw: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut prev_space = true;

    for (idx, ch) in raw.char_indices() {
        if let Some(q) = quote {
            if q == '"' && escaped {
                escaped = false;
                continue;
            }
            if q == '"' && ch == '\\' {
                escaped = true;
                continue;
            }
            if ch == q {
                quote = None;
            }
            prev_space = false;
            continue;
        }
        match ch {
            '"' | '\'' => {
                quote = Some(ch);
                prev_space = false;
            }
            '#' if prev_space => {
                return raw[..idx].trim_end();
            }
            c if c.is_whitespace() => {
                prev_space = true;
            }
            _ => {
                prev_space = false;
            }
        }
    }
    raw
}

/// Parse a YAML scalar string: handles double-quoted (with `\"`, `\\`, `\n`, `\t`),
/// single-quoted (with `''`), and unquoted scalars. Rejects unterminated quotes.
fn parse_scalar(raw: &str) -> Result<String, String> {
    let s = strip_inline_comment(raw).trim();
    if let Some(rest) = s.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                let esc = chars
                    .next()
                    .ok_or_else(|| format!("unterminated escape sequence in `{s}`"))?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
            } else if ch == '"' {
                closed = true;
                break;
            } else {
                out.push(ch);
            }
        }
        if !closed {
            return Err(format!("unterminated double-quoted string: `{s}`"));
        }
        let trailing: String = chars.collect();
        if !trailing.trim().is_empty() {
            return Err(format!(
                "unexpected characters after closing quote in `{s}`"
            ));
        }
        return Ok(out);
    }

    if let Some(rest) = s.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        let mut closed = false;
        while let Some(ch) = chars.next() {
            if ch == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    closed = true;
                    break;
                }
            } else {
                out.push(ch);
            }
        }
        if !closed {
            return Err(format!("unterminated single-quoted string: `{s}`"));
        }
        let trailing: String = chars.collect();
        if !trailing.trim().is_empty() {
            return Err(format!(
                "unexpected characters after closing quote in `{s}`"
            ));
        }
        return Ok(out);
    }

    Ok(s.to_string())
}

fn parse_inline_list(raw: &str) -> Result<Vec<String>, String> {
    let stripped = strip_inline_comment(raw).trim();
    let inner = stripped
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| format!("invalid inline list: `{stripped}`"))?;
    let inner = inner.trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }

    let mut items = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in inner.chars() {
        match quote {
            Some('"') if escaped => {
                escaped = false;
                cur.push(ch);
            }
            Some('"') if ch == '\\' => {
                escaped = true;
                cur.push(ch);
            }
            Some(q) if ch == q => {
                quote = None;
                cur.push(ch);
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                cur.push(ch);
            }
            None if ch == ',' => {
                let item = parse_scalar(&cur)?;
                if !item.is_empty() {
                    items.push(item);
                }
                cur.clear();
            }
            None => cur.push(ch),
        }
    }
    if quote.is_some() {
        return Err(format!("unterminated string in list `{stripped}`"));
    }
    if !cur.trim().is_empty() {
        let tail = parse_scalar(&cur)?;
        if !tail.is_empty() {
            items.push(tail);
        }
    }
    Ok(items)
}

#[derive(Debug, Clone, Copy)]
enum BlockScalarStyle {
    Literal, // |
    Folded,  // >
}

fn parse_yaml_subset(block: &str) -> Result<BTreeMap<String, YamlVal>, String> {
    let mut map: BTreeMap<String, YamlVal> = BTreeMap::new();
    let lines: Vec<&str> = block.lines().collect();
    let mut idx = 0;

    while idx < lines.len() {
        let raw_line = lines[idx];
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if raw_line.starts_with(' ') || raw_line.starts_with('\t') {
            return Err(format!(
                "frontmatter line {line_no}: unexpected indentation `{trimmed}`"
            ));
        }

        let Some((k_raw, v_raw)) = trimmed.split_once(':') else {
            return Err(format!(
                "frontmatter line {line_no}: expected `key: value`, got `{trimmed}`"
            ));
        };
        let key = k_raw.trim().to_string();
        if key.is_empty() {
            return Err(format!("frontmatter line {line_no}: empty key"));
        }
        if map.contains_key(&key) {
            return Err(format!(
                "frontmatter line {line_no}: duplicate key `{key}`"
            ));
        }

        let val_str = strip_inline_comment(v_raw).trim();
        idx += 1;

        if matches!(val_str, "|" | "|-" | ">" | ">-") {
            let style = if val_str.starts_with('|') {
                BlockScalarStyle::Literal
            } else {
                BlockScalarStyle::Folded
            };
            let mut block_lines = Vec::new();
            let mut indent: Option<usize> = None;
            while idx < lines.len() {
                let next = lines[idx];
                if next.trim().is_empty() {
                    block_lines.push(String::new());
                    idx += 1;
                    continue;
                }
                let leading = next.chars().take_while(|c| *c == ' ').count();
                if leading == 0 {
                    break;
                }
                let base_indent = *indent.get_or_insert(leading);
                let stripped_line = if leading >= base_indent {
                    &next[base_indent..]
                } else {
                    next.trim_start()
                };
                block_lines.push(stripped_line.trim_end().to_string());
                idx += 1;
            }
            while block_lines.last().is_some_and(|l| l.is_empty()) {
                block_lines.pop();
            }
            let joined = match style {
                BlockScalarStyle::Literal => block_lines.join("\n"),
                BlockScalarStyle::Folded => block_lines
                    .into_iter()
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "),
            };
            map.insert(key, YamlVal::Scalar(joined));
            continue;
        }

        if val_str.is_empty() {
            let mut list = Vec::new();
            let mut saw_list_item = false;
            while idx < lines.len() {
                let next = lines[idx];
                let next_trim = next.trim();
                if next_trim.is_empty() || next_trim.starts_with('#') {
                    idx += 1;
                    continue;
                }
                if let Some(item_raw) = next_trim.strip_prefix('-')
                    && (item_raw.is_empty()
                        || item_raw.starts_with(' ')
                        || item_raw.starts_with('\t'))
                {
                    saw_list_item = true;
                    let item = parse_scalar(item_raw)?;
                    if !item.is_empty() {
                        list.push(item);
                    }
                    idx += 1;
                    continue;
                }
                break;
            }
            if saw_list_item {
                map.insert(key, YamlVal::List(list));
            } else {
                map.insert(key, YamlVal::Scalar(String::new()));
            }
        } else if val_str.starts_with('[') {
            let list = parse_inline_list(val_str)?;
            map.insert(key, YamlVal::List(list));
        } else {
            let scalar = parse_scalar(val_str)?;
            map.insert(key, YamlVal::Scalar(scalar));
        }
    }

    Ok(map)
}

fn get_scalar(map: &BTreeMap<String, YamlVal>, key: &str) -> Result<Option<String>, String> {
    match map.get(key) {
        None => Ok(None),
        Some(YamlVal::Scalar(s)) => Ok(Some(s.clone())),
        Some(YamlVal::List(_)) => Err(format!("frontmatter field `{key}` must be a scalar value")),
    }
}

fn get_list(map: &BTreeMap<String, YamlVal>, key: &str) -> Option<Vec<String>> {
    match map.get(key) {
        Some(YamlVal::List(items)) => Some(items.clone()),
        Some(YamlVal::Scalar(s)) if !s.trim().is_empty() => Some(vec![s.clone()]),
        _ => None,
    }
}

/// Parse `SKILL.md` frontmatter and return `(SkillMeta, body)`.
pub fn parse_skill_doc(content: &str) -> Result<(SkillMeta, &str), String> {
    let (fmt, block, body) = split_frontmatter(content)?;
    let meta = match fmt {
        FrontmatterFormat::Toml => {
            toml::from_str::<SkillMeta>(block).map_err(|e| format!("invalid TOML frontmatter: {e}"))?
        }
        FrontmatterFormat::YamlSubset => {
            let map = parse_yaml_subset(block)?;
            let name = get_scalar(&map, "name")?
                .ok_or_else(|| "missing required frontmatter field `name`".to_string())?;
            let description = get_scalar(&map, "description")?
                .ok_or_else(|| "missing required frontmatter field `description`".to_string())?;
            let triggers = get_list(&map, "triggers").unwrap_or_default();
            let requires = get_list(&map, "requires").unwrap_or_default();
            SkillMeta {
                name,
                description,
                triggers,
                requires,
            }
        }
    };
    Ok((meta, body))
}

/// Parse `AGENT.md` frontmatter and return `(SubAgentMeta, body)`.
pub fn parse_sub_agent_doc(content: &str) -> Result<(SubAgentMeta, &str), String> {
    let (fmt, block, body) = split_frontmatter(content)?;
    let mut meta = match fmt {
        FrontmatterFormat::Toml => toml::from_str::<SubAgentMeta>(block)
            .map_err(|e| format!("invalid TOML frontmatter: {e}"))?,
        FrontmatterFormat::YamlSubset => {
            let map = parse_yaml_subset(block)?;
            const ALLOWED_KEYS: &[&str] = &[
                "name",
                "description",
                "max_turns",
                "provider",
                "model",
                "tools",
                "disallowed_tools",
                "isolation",
                "background",
                "max_cost_usd",
            ];
            for key in map.keys() {
                if !ALLOWED_KEYS.contains(&key.as_str()) {
                    return Err(format!("unknown sub-agent frontmatter field `{key}`"));
                }
            }
            let name = get_scalar(&map, "name")?
                .ok_or_else(|| "missing required frontmatter field `name`".to_string())?;
            let description = get_scalar(&map, "description")?
                .ok_or_else(|| "missing required frontmatter field `description`".to_string())?;
            let max_turns = match get_scalar(&map, "max_turns")? {
                Some(raw) if raw.trim().is_empty() => {
                    return Err("frontmatter field `max_turns` cannot be empty".to_string());
                }
                Some(raw) => Some(
                    raw.parse::<u64>()
                        .map_err(|_| format!("invalid `max_turns` integer: `{raw}`"))?,
                ),
                None => None,
            };
            let provider = get_scalar(&map, "provider")?;
            let model = get_scalar(&map, "model")?;
            let tools = get_list(&map, "tools").unwrap_or_default();
            let disallowed_tools = get_list(&map, "disallowed_tools").unwrap_or_default();
            let isolation = get_scalar(&map, "isolation")?;
            let background = match get_scalar(&map, "background")? {
                Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                    "true" | "yes" | "1" => true,
                    "false" | "no" | "0" => false,
                    _ => return Err(format!("invalid `background` boolean: `{raw}`")),
                },
                None => false,
            };
            let max_cost_usd = match get_scalar(&map, "max_cost_usd")? {
                Some(raw) if raw.trim().is_empty() => {
                    return Err("frontmatter field `max_cost_usd` cannot be empty".to_string());
                }
                Some(raw) => Some(
                    raw.parse::<f64>()
                        .map_err(|_| format!("invalid `max_cost_usd` float: `{raw}`"))?,
                ),
                None => None,
            };
            SubAgentMeta {
                name,
                description,
                max_turns,
                provider,
                model,
                tools,
                disallowed_tools,
                isolation,
                background,
                max_cost_usd,
            }
        }
    };

    // Normalize optional fields consistently across YAML and TOML so downstream consumers never
    // fail open on padded/uppercase values (e.g., `" Worktree "` -> `"worktree"`).
    if let Some(ref mut p) = meta.provider {
        let norm = p.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return Err("frontmatter field `provider` cannot be empty".to_string());
        }
        *p = norm;
    }
    if let Some(ref mut m) = meta.model {
        let trimmed = m.trim().to_string();
        if trimmed.is_empty() {
            return Err("frontmatter field `model` cannot be empty".to_string());
        }
        *m = trimmed;
    }
    if let Some(ref mut iso) = meta.isolation {
        let norm = iso.trim().to_ascii_lowercase();
        if norm.is_empty() {
            return Err("frontmatter field `isolation` cannot be empty".to_string());
        }
        *iso = norm;
    }
    if let Some(cost) = meta.max_cost_usd
        && !cost.is_finite()
    {
        return Err(format!("frontmatter field `max_cost_usd` must be finite (got {cost})"));
    }
    for t in &mut meta.tools {
        *t = t.trim().to_string();
    }
    for t in &mut meta.disallowed_tools {
        *t = t.trim().to_string();
    }

    Ok((meta, body))
}
