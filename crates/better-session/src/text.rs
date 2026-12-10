//! Shared terminal text sanitization and Unicode display-width truncation utilities.
//!
//! Single canonical ANSI CSI/OSC/DCS/APC/PM & C0/C1 control-character sanitizer shared across
//! `better-session`, `better-tui`, and `better-cli`.

use std::iter::Peekable;
use std::str::Chars;
use unicode_width::UnicodeWidthChar;

/// Maximum number of characters scanned inside an unterminated OSC/DCS/APC/PM/SOS payload
/// before bailing out so a stray introducer cannot swallow trailing document content to EOF.
const MAX_STRING_SEQUENCE_LEN: usize = 4096;

/// Skip ECMA-48 CSI parameter/intermediate bytes (`0x20..=0x3F`) and at most one final byte
/// (`0x40..=0x7E`), stopping without consuming newlines, ESC, or non-ASCII text.
fn skip_csi_payload(chars: &mut Peekable<Chars<'_>>) {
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

/// Skip string-sequence payload (OSC/DCS/APC/PM/SOS) until BEL, 7-bit ST, or 8-bit ST (`\u{009c}`),
/// stopping without consuming `\n`/`\r` or after `MAX_STRING_SEQUENCE_LEN` chars so stray C1/OSC
/// introducers cannot swallow trailing lines.
fn skip_string_sequence_payload(chars: &mut Peekable<Chars<'_>>) {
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

/// Skip an ANSI escape sequence immediately after consuming the leading `\x1b`.
/// Handles CSI (`ESC [`), string sequences (OSC `]`, DCS `P`, APC `_`, PM `^`, SOS `X`)
/// terminated by BEL (`\x07`), 7-bit ST (`ESC \`), or C1 8-bit ST (`\u{009c}`),
/// nF/intermediate sequences (`ESC` + `' '..='/'` + final `'0'..='~'`, e.g., `ESC ( B`),
/// and 2-byte ESC sequences.
fn skip_escape_sequence(chars: &mut Peekable<Chars<'_>>) {
    match chars.peek().copied() {
        Some('[') => {
            chars.next();
            skip_csi_payload(chars);
        }
        Some(']' | 'P' | '_' | '^' | 'X') => {
            chars.next();
            skip_string_sequence_payload(chars);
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
}

/// Skip 8-bit C1 sequence payloads if `ch` is a C1 introducer (CSI `\u{009b}`, DCS `\u{0090}`,
/// SOS `\u{0098}`, OSC `\u{009d}`, PM `\u{009e}`, APC `\u{009f}`). Returns `true` if handled.
fn skip_c1_introducer(ch: char, chars: &mut Peekable<Chars<'_>>) -> bool {
    match ch {
        '\u{009b}' => {
            skip_csi_payload(chars);
            true
        }
        '\u{0090}' | '\u{0098}' | '\u{009d}' | '\u{009e}' | '\u{009f}' => {
            skip_string_sequence_payload(chars);
            true
        }
        _ => false,
    }
}

/// Returns `true` for invisible Unicode format/zero-width/BiDi-override codepoints that can spoof
/// terminal labels or bypass width-based truncation.
/// Preserves `U+200C` (ZWNJ) and `U+200D` (ZWJ) so ligatures and ZWJ emoji sequences render intact.
pub fn is_invisible_format_or_bidi(c: char) -> bool {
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

/// Strip ANSI CSI/OSC/DCS/APC/PM/SOS escape sequences (both 7-bit ESC and 8-bit C1) and C0/C1
/// control characters while preserving `\n` and expanding `\t` to `tab_spaces`.
pub fn sanitize_terminal_multiline(raw: &str, tab_spaces: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            skip_escape_sequence(&mut chars);
            continue;
        }
        if skip_c1_introducer(ch, &mut chars) {
            continue;
        }
        if is_invisible_format_or_bidi(ch) {
            continue;
        }
        match ch {
            '\n' => out.push('\n'),
            '\t' => out.push_str(tab_spaces),
            '\r' => {}
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

/// Strip ANSI escape sequences and control characters, flattening newlines and tabs into spaces.
pub fn sanitize_terminal_single_line(raw: &str) -> String {
    sanitize_terminal_multiline(raw, "  ").replace('\n', " ")
}

/// Strip ANSI escape sequences (7-bit and 8-bit C1), invisible format/BiDi codepoints, and
/// collapse control characters (including newlines/tabs) into single separating spaces without
/// creating leading, trailing, or duplicate spaces.
pub fn sanitize_terminal_compact(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut pending_space = false;
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            skip_escape_sequence(&mut chars);
            continue;
        }
        if skip_c1_introducer(ch, &mut chars) {
            continue;
        }
        if is_invisible_format_or_bidi(ch) {
            continue;
        }
        if ch.is_control() {
            if !out.is_empty() && !out.ends_with(' ') {
                pending_space = true;
            }
        } else {
            if pending_space {
                if ch != ' ' {
                    out.push(' ');
                }
                pending_space = false;
            }
            out.push(ch);
        }
    }
    out
}

/// Sanitize a single-line string and truncate strictly by Unicode display column width (with a
/// scalar-count cap against zero-width floods), appending `…` when truncated so wide CJK glyphs
/// never overflow UI columns.
pub fn truncate_display_width(raw: &str, max_cols: usize) -> String {
    let clean: String = sanitize_terminal_single_line(raw)
        .chars()
        .filter(|&c| !is_invisible_format_or_bidi(c))
        .collect();
    if max_cols == 0 {
        return String::new();
    }
    let max_scalars = max_cols.saturating_mul(4).max(16);
    let total_w: usize = clean.chars().map(|c| c.width().unwrap_or(0)).sum();
    let total_scalars = clean.chars().count();
    if total_w <= max_cols && total_scalars <= max_scalars {
        return clean;
    }
    let budget = max_cols.saturating_sub(1);
    let mut out = String::new();
    let mut used = 0usize;
    for (kept, ch) in clean.chars().enumerate() {
        let cw = ch.width().unwrap_or(0);
        if (cw == 0 && budget == 0) || used + cw > budget || kept >= max_scalars.saturating_sub(1) {
            break;
        }
        out.push(ch);
        used += cw;
    }
    while out.ends_with('\u{200D}') {
        out.pop();
    }
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_csi_osc_and_truncates_cjk_by_width() {
        assert_eq!(
            sanitize_terminal_multiline("\x1b[31mred\x1b[0m \x1b]52;c;evil\x07ok\r\n\tln2", "  "),
            "red ok\n  ln2"
        );
        // C1 8-bit ST, 3-byte charset sequence ESC ( B, and SOS ESC X.
        assert_eq!(
            sanitize_terminal_multiline(
                "\x1b]0;title\u{009c}\x1b(Bhello\x1bXsecret\x1b\\ world",
                "  "
            ),
            "hello world"
        );
        assert_eq!(sanitize_terminal_compact("\nhello\n world\x07"), "hello world");
        // 8-bit C1 CSI/OSC introducers and zero-width / BiDi spoof characters are stripped.
        assert_eq!(
            sanitize_terminal_multiline("\u{009b}31mred\u{009d}52;c;ZGF0YQ==\u{009c} ok", "  "),
            "red ok"
        );
        assert_eq!(
            sanitize_terminal_compact("\u{200B}\u{202E}peer\u{FEFF}"),
            "peer"
        );
        assert_eq!(sanitize_terminal_compact("\u{200B}\u{200E}\u{200F}"), "");
        // ZWJ emoji sequences and ZWNJ scripts must be preserved intact.
        assert_eq!(sanitize_terminal_compact("👨‍👩‍👧‍👦 👩‍💻 🏳️‍🌈"), "👨‍👩‍👧‍👦 👩‍💻 🏳️‍🌈");
        assert_eq!(truncate_display_width("👩‍💻 build", 16), "👩‍💻 build");
        assert_eq!(sanitize_terminal_compact("می\u{200C}خواهم"), "می\u{200C}خواهم");
        // Unterminated CSI and C1 string introducers must not swallow subsequent lines or non-ASCII text.
        assert_eq!(
            sanitize_terminal_multiline("\x1b[31\nnext line\n\u{009b}中文ok", "  "),
            "\nnext line\n中文ok"
        );
        assert_eq!(
            sanitize_terminal_multiline("\u{009d}unterminated osc\nkept line", "  "),
            "\nkept line"
        );
        // Consecutive ESC, ESC+newline, ESC+CJK, BiDi in multiline, and ZWJ truncation without dangling joiner.
        assert_eq!(sanitize_terminal_multiline("\x1b\x1b[31mred\x1b[0m", "  "), "red");
        assert_eq!(sanitize_terminal_multiline("a\x1b\nb\x1b中文", "  "), "a\nb中文");
        assert_eq!(
            sanitize_terminal_multiline("safe\u{202E}👩‍💻", "  "),
            "safe👩‍💻"
        );
        let trunc_zwj = truncate_display_width("👨‍👩‍👧‍👦 build", 5);
        assert!(trunc_zwj.ends_with('…'));
        assert!(!trunc_zwj.trim_end_matches('…').ends_with('\u{200D}'));
        assert_eq!(truncate_display_width("中文宽度测试", 7), "中文宽…");
        assert_eq!(truncate_display_width("abc", 3), "abc");
        assert_eq!(truncate_display_width("\u{0301}ab", 1), "…");
    }
}
