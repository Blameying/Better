//! Session display name helpers: readable initial placeholders, zero-latency first-message
//! derivation, sanitization, and non-blocking LLM title generation.

use better_providers::{NullStreamSink, Provider, ProviderRequest, Usage};
use secrecy::SecretString;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Maximum Unicode scalar characters kept for a session display name.
pub const MAX_SESSION_NAME_CHARS: usize = 48;
/// Maximum Unicode scalar characters for a fast local placeholder derived from a user prompt.
const PLACEHOLDER_TITLE_MAX_CHARS: usize = 36;
/// Timeout for background LLM session title generation so slow endpoints never linger.
const TITLE_GEN_TIMEOUT: Duration = Duration::from_secs(15);

const ADJECTIVES: &[&str] = &[
    "amber", "brisk", "calm", "cedar", "clear", "cobalt", "coral", "crisp", "dawn", "ember",
    "fern", "frost", "gilded", "harbor", "indigo", "ivory", "jade", "kind", "lively", "lunar",
    "maple", "misty", "noble", "ochre", "olive", "pine", "quiet", "rapid", "river", "sage",
    "silver", "solar",
];

const NOUNS: &[&str] = &[
    "anchor", "badger", "beacon", "breeze", "canyon", "cliff", "compass", "crane", "delta",
    "falcon", "finches", "fjord", "forge", "glacier", "grove", "heron", "island", "kestrel",
    "lantern", "meadow", "otter", "peak", "pebble", "prism", "quail", "ridge", "robin", "spruce",
    "stream", "summit", "valley", "wren",
];

const TITLE_SYSTEM_PROMPT: &str = "Generate a concise, meaningful display title (3 to 6 words, max 32 characters) summarizing the user's task or topic. Use the same language as the user's message. Output ONLY the plain title text with no quotes, no markdown, no prefixes, and no trailing punctuation.";

/// Generate a readable, short placeholder display name (e.g. `amber-falcon`) seeded from `seed`.
pub fn generate_placeholder_name(seed: &str) -> String {
    // Simple deterministic FNV-1a mix over seed bytes so any UUID/session ID distributes evenly.
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in seed.as_bytes() {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let adj = ADJECTIVES[(hash as usize) % ADJECTIVES.len()];
    let noun = NOUNS[((hash >> 16) as usize) % NOUNS.len()];
    format!("{adj}-{noun}")
}

/// Sanitize a candidate session display name: strips ANSI escapes, control characters, surrounding
/// quotes/markdown prefixes, collapses whitespace to a single line, and bounds length.
pub fn sanitize_session_name(raw: &str) -> Option<String> {
    let stripped = strip_ansi_and_controls(raw);
    let first_line = stripped
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let mut s = first_line
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    // Strip common LLM prefixes, surrounding quotes/brackets, markdown wrappers, and trailing
    // punctuation to a strict fixpoint so `sanitize_session_name` is always idempotent.
    loop {
        let trimmed = s.trim();
        let mut next: Option<&str> = None;
        for prefix in [
            "# ", "## ", "### ", "- ", "* ", "Title:", "title:", "标题：", "标题:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                next = Some(rest);
                break;
            }
        }
        if next.is_none() {
            const PAIRS: &[(&str, &str)] = &[
                ("\"", "\""),
                ("'", "'"),
                ("`", "`"),
                ("**", "**"),
                ("“", "”"),
                ("‘", "’"),
                ("「", "」"),
                ("『", "』"),
                ("《", "》"),
            ];
            for &(open, close) in PAIRS {
                if let Some(inner) = trimmed
                    .strip_prefix(open)
                    .and_then(|t| t.strip_suffix(close))
                {
                    next = Some(inner);
                    break;
                }
            }
        }
        if next.is_none() {
            let trimmed_end = trimmed.trim_end_matches(['.', '。', ':', '：', ';', '；']);
            if trimmed_end.len() != trimmed.len() {
                next = Some(trimmed_end);
            }
        }
        match next {
            Some(inner) => s = inner.trim().to_string(),
            None => {
                s = trimmed.to_string();
                break;
            }
        }
    }

    if s.is_empty() {
        return None;
    }

    if s.chars().count() > MAX_SESSION_NAME_CHARS {
        let mut out: String = s.chars().take(MAX_SESSION_NAME_CHARS - 1).collect();
        out = out.trim_end().to_string();
        out.push('…');
        Some(out)
    } else {
        Some(s)
    }
}

/// Strip Better's injected first-message context blocks (`[environment]`, `[mcp]`,
/// `[project instructions: ...]`) so title derivation and LLM naming see only the human prompt.
pub fn strip_injected_context_prefix(raw: &str) -> &str {
    const PROJ_CLOSE: &str = "\n[/project instructions]";
    let mut rest = raw.trim_start();
    loop {
        if rest.starts_with("[project instructions:") {
            if let Some(pos) = rest.find(PROJ_CLOSE) {
                rest = rest[pos + PROJ_CLOSE.len()..].trim_start();
                continue;
            }
            match rest.find("\n\n") {
                Some(pos) => {
                    rest = rest[pos + 2..].trim_start();
                    continue;
                }
                None => return "",
            }
        }
        if rest.starts_with("[environment]\n") || rest.starts_with("[mcp]\n") {
            match rest.find("\n\n") {
                Some(pos) => {
                    rest = rest[pos + 2..].trim_start();
                    continue;
                }
                None => return "",
            }
        }
        break;
    }
    rest
}

/// Return `true` when `raw` looks like a human-authored prompt suitable for session title
/// derivation (excluding autonomous `<goal-steering>`, background `[notification:...]`,
/// `<task-notification>`, `[harness]` notes, IPC/scheduled wrappers, and compaction summaries).
pub fn is_human_prompt_for_title(raw: &str) -> bool {
    let clean = strip_injected_context_prefix(raw).trim();
    if clean.is_empty() {
        return false;
    }
    !(clean.starts_with("<goal-steering")
        || clean.starts_with("[notification:")
        || clean.starts_with("<task-notification>")
        || clean.starts_with("<peer-message")
        || clean.starts_with("[harness]")
        || clean.starts_with("[ipc-")
        || clean.starts_with("[scheduled")
        || clean.starts_with("[compacted")
        || clean.starts_with("Earlier conversation summary"))
}

/// Instant zero-latency fallback title derived from the first meaningful sentence of a user prompt.
pub fn derive_placeholder_title(raw_user_text: &str) -> Option<String> {
    if !is_human_prompt_for_title(raw_user_text) {
        return None;
    }
    let clean = strip_injected_context_prefix(raw_user_text).trim();
    // Stop at first newline or sentence terminator.
    let first_line = clean.lines().map(str::trim).find(|l| !l.is_empty())?;
    let mut end_byte = first_line.len();
    for (idx, ch) in first_line.char_indices() {
        if matches!(ch, '。' | '！' | '？') {
            end_byte = idx;
            break;
        }
        if matches!(ch, '.' | '!' | '?') {
            let next = first_line[idx + ch.len_utf8()..].chars().next();
            if next.is_none() || next.is_some_and(char::is_whitespace) {
                end_byte = idx;
                break;
            }
        }
    }
    let candidate = first_line[..end_byte].trim();
    let base = if candidate.is_empty() {
        first_line
    } else {
        candidate
    };
    let sanitized = sanitize_session_name(base)?;
    if sanitized.chars().count() > PLACEHOLDER_TITLE_MAX_CHARS {
        let mut out: String = sanitized
            .chars()
            .take(PLACEHOLDER_TITLE_MAX_CHARS - 1)
            .collect();
        out = out.trim_end().to_string();
        out.push('…');
        Some(out)
    } else {
        Some(sanitized)
    }
}

/// Extract up to `max_messages` human user prompts from transcript items (for turn-3 title
/// refinement or legacy session resume fallback).
pub fn extract_user_prompts_for_title(
    items: &[Value],
    max_messages: usize,
    max_total_chars: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut total_chars = 0usize;

    for item in items {
        if item.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let Some(text) = extract_plain_user_text(item) else {
            continue;
        };
        if !is_human_prompt_for_title(&text) {
            continue;
        }
        let clean = strip_injected_context_prefix(&text).trim();
        if clean.is_empty() {
            continue;
        }
        let remaining = max_total_chars.saturating_sub(total_chars);
        if remaining == 0 {
            break;
        }
        let slice: String = clean.chars().take(remaining.min(400)).collect();
        total_chars = total_chars.saturating_add(slice.chars().count());
        out.push(slice);
        if out.len() >= max_messages {
            break;
        }
    }
    out
}

fn extract_plain_user_text(item: &Value) -> Option<String> {
    if let Some(s) = item.get("content").and_then(Value::as_str) {
        return Some(s.to_string());
    }
    if let Some(arr) = item.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for elem in arr {
            if let Some(t) = elem.get("text").and_then(Value::as_str)
                && !t.trim().is_empty()
            {
                parts.push(t);
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

/// Result of a background LLM session title generation call.
#[derive(Debug, Clone)]
pub struct GeneratedTitle {
    pub title: String,
    pub model: String,
    pub usage: Usage,
}

/// Call the active provider asynchronously with a small, non-streaming single-turn request to
/// generate a concise, meaningful session title. Never fails loudly: returns `None` on timeout,
/// cancellation, auth absence, or provider error.
pub async fn generate_session_title(
    provider: Arc<dyn Provider>,
    model: String,
    api_base: String,
    api_key: Option<SecretString>,
    request_extra: Option<HashMap<String, Value>>,
    user_input: String,
    cancel: CancellationToken,
) -> Option<GeneratedTitle> {
    let trimmed = user_input.trim();
    if trimmed.is_empty() || cancel.is_cancelled() {
        return None;
    }
    let bounded: String = trimmed.chars().take(1200).collect();
    let items = vec![provider.make_user_message(&bounded, &[])];
    let sink = NullStreamSink;
    let req = ProviderRequest {
        model: &model,
        api_base: &api_base,
        api_key: api_key.as_ref(),
        system_prompt: TITLE_SYSTEM_PROMPT,
        items: &items,
        tools: &[],
        stream: false,
        session_id: "",
        prompt_cache_key: false,
        reasoning_effort: None,
        // Generous enough for reasoning models that emit thinking tokens before the short title.
        max_output_tokens: Some(256),
        parallel_tool_calls: false,
        keep_reasoning_items: false,
        request_ends: &[],
        request_extra: request_extra.as_ref(),
        workdir: Path::new("."),
    };

    let res = tokio::time::timeout(TITLE_GEN_TIMEOUT, provider.send(req, &sink, cancel)).await;
    match res {
        Ok(Ok(resp)) => sanitize_session_name(&resp.reply_text).map(|title| GeneratedTitle {
            title,
            model: resp.model,
            usage: resp.usage,
        }),
        _ => None,
    }
}

fn skip_csi_payload(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    while let Some(&c) = chars.peek() {
        if (' '..='?').contains(&c) {
            chars.next();
        } else {
            if ('@'..='~').contains(&c) {
                chars.next();
            }
            break;
        }
    }
}

fn skip_string_sequence_payload(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    const MAX_STRING_SEQUENCE_LEN: usize = 4096;
    let mut prev_esc = false;
    let mut scanned = 0usize;
    while let Some(&c) = chars.peek() {
        if c == '\n' || c == '\r' || scanned >= MAX_STRING_SEQUENCE_LEN {
            break;
        }
        chars.next();
        scanned += 1;
        if c == '\x07' || c == '\u{009c}' || (prev_esc && c == '\\') {
            break;
        }
        prev_esc = c == '\x1b';
    }
}

fn is_invisible_format_or_bidi(c: char) -> bool {
    matches!(
        c,
        '\u{061C}'
            | '\u{200B}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

fn strip_ansi_and_controls(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    skip_csi_payload(&mut chars);
                }
                Some(']' | 'P' | '_' | '^' | 'X') => {
                    chars.next();
                    skip_string_sequence_payload(&mut chars);
                }
                Some(c) if (' '..='/').contains(&c) => {
                    while let Some(next) = chars.peek().copied() {
                        if (' '..='/').contains(&next) {
                            chars.next();
                        } else {
                            if ('0'..='~').contains(&next) {
                                chars.next();
                            }
                            break;
                        }
                    }
                }
                Some(c) if ('0'..='~').contains(&c) => {
                    chars.next();
                }
                Some(_) | None => {}
            }
            continue;
        }
        match ch {
            '\u{009b}' => {
                skip_csi_payload(&mut chars);
                continue;
            }
            '\u{0090}' | '\u{0098}' | '\u{009d}' | '\u{009e}' | '\u{009f}' => {
                skip_string_sequence_payload(&mut chars);
                continue;
            }
            _ => {}
        }
        if is_invisible_format_or_bidi(ch) {
            continue;
        }
        if ch == '\n' || ch == '\r' || ch == '\u{0085}' {
            out.push('\n');
        } else if ch == '\t' || ch == '\x0b' || ch == '\x0c' {
            out.push(' ');
        } else if !ch.is_control() {
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_sanitization_and_context_stripping_work_cleanly() {
        let p1 = generate_placeholder_name("session-uuid-1");
        let p2 = generate_placeholder_name("session-uuid-2");
        assert!(p1.contains('-'));
        assert_ne!(p1, p2);

        assert_eq!(
            sanitize_session_name("  \"Title: Fix Rust borrow checker.\" \nextra"),
            Some("Fix Rust borrow checker".to_string())
        );
        // Idempotency and CJK/markdown wrapper stripping.
        assert_eq!(sanitize_session_name("\"Title:\"."), None);
        assert_eq!(
            sanitize_session_name("\"foo\"."),
            Some("foo".to_string())
        );
        assert_eq!(
            sanitize_session_name("- 《修复登录竞态》。"),
            Some("修复登录竞态".to_string())
        );
        for sample in ["\"Title:\".", "\"foo\".", "《标题：测试。》", "**`hello:`**"] {
            if let Some(once) = sanitize_session_name(sample) {
                assert_eq!(sanitize_session_name(&once), Some(once));
            }
        }
        assert_eq!(sanitize_session_name("\x1b[31m   \x1b[0m"), None);

        // Multi-paragraph AGENTS.md with closing sentinel must strip cleanly.
        let multi_para = "[environment]\nworkdir: /repo\nos: macos\n\n[project instructions: AGENTS.md]\nParagraph one.\n\nParagraph two.\n[/project instructions]\n\nFix the TUI resize bug. Details follow.";
        assert_eq!(
            strip_injected_context_prefix(multi_para),
            "Fix the TUI resize bug. Details follow."
        );
        assert_eq!(
            derive_placeholder_title(multi_para),
            Some("Fix the TUI resize bug".to_string())
        );
        // Legacy format without closing sentinel still strips single-paragraph blocks.
        let legacy = "[environment]\nworkdir: /repo\nos: macos\n\n[project instructions: AGENTS.md]\nUse offline.\n\nFix legacy bug.";
        assert_eq!(strip_injected_context_prefix(legacy), "Fix legacy bug.");
        assert!(!is_human_prompt_for_title(
            "<goal-steering type=\"continuation\">keep going</goal-steering>"
        ));
        assert!(!is_human_prompt_for_title(
            "[notification:subagent:w1]\nfinished"
        ));
        assert!(!is_human_prompt_for_title(
            "[harness] turn 1 | context 1200 / 128k"
        ));
        // C1 escapes and BiDi overrides are stripped while ZWJ emojis remain intact.
        assert_eq!(
            sanitize_session_name("\u{009b}31m\u{202E}Fix 👩‍💻 auth\u{009d}0;evil\u{009c}"),
            Some("Fix 👩‍💻 auth".to_string())
        );
        // Consecutive ESC does not leak CSI payload; tabs separate words rather than gluing them.
        assert_eq!(
            sanitize_session_name("\x1b\x1b[31mFix\tlogin\tbug\x1b[0m"),
            Some("Fix login bug".to_string())
        );
    }
}
