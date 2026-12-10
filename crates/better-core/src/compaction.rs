use serde_json::Value;

use crate::config::CompactionConfig;

pub const COMPACTION_PREFIX: &str = "The conversation history before this point was compacted into the following summary:\n\n<summary>\n";
pub const COMPACTION_SUFFIX: &str = "\n</summary>";

pub const COMPACTION_SYSTEM_PROMPT: &str = "You are a context summarization assistant. Summarize the provided conversation accurately and concisely into structured Markdown covering:\n- Goal & Constraints (preserve environment/OS/workdir, project AGENTS.md/CLAUDE.md rules, and any active /goal objective & token budget)\n- Progress (Done / In Progress)\n- Errors & Dead Ends (preserve exact error messages, exit codes, and failed approaches)\n- Active Runtime State (preserve active subagent/teammate agent_ids, worktree branches/paths, open task_board IDs, and scheduled cron IDs)\n- Key Decisions, Files & Paths, and Next Steps\nDo not call tools or invent details.";

/// Rough token estimate (4 chars per token).
pub fn estimate_items_tokens(items: &[Value]) -> u64 {
    let chars: usize = items
        .iter()
        .map(|v| serde_json::to_string(v).map(|s| s.len()).unwrap_or(0))
        .sum();
    (chars as u64) / 4
}

/// Determine whether threshold compaction should run given the configured context window.
pub fn should_compact(
    cfg: &CompactionConfig,
    context_window: Option<u64>,
    current_tokens: u64,
) -> bool {
    if !cfg.enabled {
        return false;
    }
    let Some(window) = context_window else {
        return false;
    };
    let threshold = window.saturating_sub(cfg.reserve_tokens);
    threshold > 0 && current_tokens > threshold
}

/// Split `items` into `(to_summarize, kept_recent)` while preserving recent token budget
/// and never cutting in the middle of a tool-call/tool-result pair.
pub fn split_for_compaction(
    items: &[Value],
    keep_recent_tokens: u64,
) -> Option<(Vec<Value>, Vec<Value>)> {
    if items.len() < 4 {
        return None;
    }
    let mut kept_tokens: u64 = 0;
    let mut split_idx = items.len();
    while split_idx > 1 {
        let prev = split_idx - 1;
        let tok = estimate_items_tokens(&items[prev..split_idx]);
        if kept_tokens > 0 && kept_tokens + tok > keep_recent_tokens {
            break;
        }
        kept_tokens += tok;
        split_idx = prev;
    }
    // Avoid starting kept slice on an orphaned tool result.
    while split_idx < items.len() && is_tool_result(&items[split_idx]) {
        split_idx += 1;
    }
    if split_idx < 2 || split_idx >= items.len() {
        return None;
    }
    Some((items[..split_idx].to_vec(), items[split_idx..].to_vec()))
}

fn is_tool_result(item: &Value) -> bool {
    if item.get("role").and_then(Value::as_str) == Some("tool") {
        return true;
    }
    if item.get("type").and_then(Value::as_str) == Some("function_call_output") {
        return true;
    }
    item.get("content")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
        })
}

const MAX_SINGLE_ITEM_SUMMARY_CHARS: usize = 4_000;
const MAX_REASONING_SUMMARY_CHARS: usize = 400;

/// Sanitize a single transcript item before compaction: replace inline base64 image blobs with
/// `[image]`, trim verbose reasoning blocks so text/tool/error tails survive, and middle-truncate.
fn render_single_item_for_summary(item: &Value) -> String {
    let mut cleaned = item.clone();
    scrub_heavy_fields(&mut cleaned);
    let raw = serde_json::to_string(&cleaned).unwrap_or_default();
    crate::bash::truncate_middle(&raw, MAX_SINGLE_ITEM_SUMMARY_CHARS, None)
}

fn scrub_heavy_fields(val: &mut Value) {
    match val {
        Value::Object(map) => {
            // Replace OpenAI Chat `image_url`, OpenAI Responses `input_image`, and Anthropic `image` payloads.
            let is_image = matches!(
                map.get("type").and_then(Value::as_str),
                Some("image" | "image_url" | "input_image")
            );
            if is_image {
                map.clear();
                map.insert("type".into(), Value::String("image_omitted".into()));
                return;
            }
            let is_thinking = map.get("type").and_then(Value::as_str) == Some("thinking");
            if let Some(Value::String(r)) = map.get_mut("reasoning_content")
                && r.chars().count() > MAX_REASONING_SUMMARY_CHARS
            {
                *r = crate::bash::truncate_middle(r, MAX_REASONING_SUMMARY_CHARS, None);
            }
            if is_thinking
                && let Some(Value::String(t)) = map.get_mut("thinking")
                && t.chars().count() > MAX_REASONING_SUMMARY_CHARS
            {
                *t = crate::bash::truncate_middle(t, MAX_REASONING_SUMMARY_CHARS, None);
            }
            for v in map.values_mut() {
                scrub_heavy_fields(v);
            }
        }
        Value::Array(arr) => {
            for elem in arr.iter_mut() {
                scrub_heavy_fields(elem);
            }
        }
        _ => {}
    }
}

/// Render items to compact plain text for summarization with a bounded total character budget
/// so overflow compaction requests cannot themselves exceed the model's context window.
/// Always anchors `items[0]` (initial environment & project instructions) and fills remaining
/// budget from the **tail** (newest pre-split turns) so recent context is never dropped first.
pub fn render_for_summary_bounded(items: &[Value], max_total_chars: usize) -> String {
    if items.is_empty() {
        return String::new();
    }
    let lines: Vec<String> = items
        .iter()
        .enumerate()
        .map(|(idx, it)| format!("[{idx}] {}\n", render_single_item_for_summary(it)))
        .collect();

    if max_total_chars == 0 {
        return lines.concat();
    }
    let total_chars: usize = lines.iter().map(|l| l.chars().count()).sum();
    if total_chars <= max_total_chars {
        return lines.concat();
    }

    // Reserve item[0] (environment/project rules) first, then take newest items from the tail.
    let head = &lines[0];
    let head_chars = head.chars().count();
    if lines.len() == 1 || head_chars >= max_total_chars {
        return crate::bash::truncate_middle(head, max_total_chars, None);
    }

    let marker = "...[earlier middle turns omitted for summary budget]...\n";
    let marker_chars = marker.chars().count();
    let mut rem_budget = max_total_chars
        .saturating_sub(head_chars)
        .saturating_sub(marker_chars);

    let mut tail_indices = Vec::new();
    for idx in (1..lines.len()).rev() {
        let c = lines[idx].chars().count();
        if c <= rem_budget {
            rem_budget -= c;
            tail_indices.push(idx);
        } else {
            // If even the single newest item didn't fit whole, include a middle-truncated slice.
            if tail_indices.is_empty() && rem_budget > 32 {
                let partial = crate::bash::truncate_middle(&lines[idx], rem_budget, None);
                let mut out = String::new();
                out.push_str(head);
                if idx > 1 {
                    out.push_str(marker);
                }
                out.push_str(&partial);
                if !out.ends_with('\n') {
                    out.push('\n');
                }
                return out;
            }
            break;
        }
    }
    tail_indices.reverse();

    let mut out = String::new();
    out.push_str(head);
    if let Some(&first_tail) = tail_indices.first()
        && first_tail > 1
    {
        out.push_str(marker);
    }
    for idx in tail_indices {
        out.push_str(&lines[idx]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn render_for_summary_bounded_anchors_head_prefers_tail_and_scrubs_images() {
        let items = vec![
            json!({"role": "user", "content": "[environment] project rules anchor"}),
            json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", "A".repeat(4000))}}]}),
            json!({"role": "assistant", "content": format!("old_middle_noise {}", "M".repeat(600))}),
            json!({"role": "assistant", "content": "newest_recent_decision_kept"}),
        ];

        let rendered = render_for_summary_bounded(&items, 420);
        assert!(rendered.contains("project rules anchor"), "must keep items[0]");
        assert!(
            rendered.contains("newest_recent_decision_kept"),
            "must prefer newest tail turns over middle noise"
        );
        assert!(
            !rendered.contains("data:image/png;base64"),
            "must scrub raw base64 image payloads"
        );
        assert!(
            !rendered.contains("old_middle_noise"),
            "middle turn should be omitted before newest tail turn"
        );
    }
}
