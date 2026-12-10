use serde_json::{Value, json};

use crate::ProviderKind;

/// Canonical intermediate representation used when converting `transcript.json` across providers
/// (e.g., `/model` switching between DeepSeek/Chat, OpenAI Responses, and Anthropic Messages).
/// Provider-specific encrypted reasoning blocks are intentionally dropped during conversion.
#[derive(Debug, Clone)]
enum CanonicalItem {
    UserText(String),
    Assistant {
        text: String,
        tool_calls: Vec<(String, String, String)>, // (id, name, args_json)
    },
    ToolResult {
        call_id: String,
        output: String,
    },
}

/// Convert native transcript items from one provider format to another.
pub fn convert_transcript(items: &[Value], from: ProviderKind, to: ProviderKind) -> Vec<Value> {
    if from == to {
        return items.to_vec();
    }
    let canonical = to_canonical(items, from);
    from_canonical(&canonical, to)
}

fn to_canonical(items: &[Value], from: ProviderKind) -> Vec<CanonicalItem> {
    let mut out = Vec::new();
    match from {
        ProviderKind::OpenAiChat => {
            for it in items {
                match it.get("role").and_then(Value::as_str) {
                    Some("user") | Some("developer") | Some("system") => {
                        let text = extract_text(it.get("content"));
                        if !text.is_empty() {
                            out.push(CanonicalItem::UserText(text));
                        }
                    }
                    Some("assistant") => {
                        let text = extract_text(it.get("content"));
                        let calls = it
                            .get("tool_calls")
                            .and_then(Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .map(|c| {
                                        (
                                            c.get("id").and_then(Value::as_str).unwrap_or("call_0").to_string(),
                                            c.pointer("/function/name").and_then(Value::as_str).unwrap_or("").to_string(),
                                            c.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}").to_string(),
                                        )
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        out.push(CanonicalItem::Assistant { text, tool_calls: calls });
                    }
                    Some("tool") => {
                        let call_id = it
                            .get("tool_call_id")
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let output = extract_text(it.get("content"));
                        out.push(CanonicalItem::ToolResult { call_id, output });
                    }
                    _ => {}
                }
            }
        }
        ProviderKind::OpenAiResponses => {
            for it in items {
                match it.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        let role = it.get("role").and_then(Value::as_str).unwrap_or("user");
                        let text = extract_text(it.get("content"));
                        if role == "assistant" {
                            if !text.is_empty() {
                                out.push(CanonicalItem::Assistant {
                                    text,
                                    tool_calls: Vec::new(),
                                });
                            }
                        } else if !text.is_empty() {
                            out.push(CanonicalItem::UserText(text));
                        }
                    }
                    Some("function_call") => {
                        let id = it
                            .get("call_id")
                            .or_else(|| it.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let name = it.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                        let args = it.get("arguments").and_then(Value::as_str).unwrap_or("{}").to_string();
                        out.push(CanonicalItem::Assistant {
                            text: String::new(),
                            tool_calls: vec![(id, name, args)],
                        });
                    }
                    Some("function_call_output") => {
                        let call_id = it.get("call_id").and_then(Value::as_str).unwrap_or("call_0").to_string();
                        let output = extract_text(it.get("output"));
                        out.push(CanonicalItem::ToolResult { call_id, output });
                    }
                    _ => {}
                }
            }
        }
        ProviderKind::Anthropic => {
            for it in items {
                let role = it.get("role").and_then(Value::as_str).unwrap_or("");
                if role == "assistant" {
                    let mut text = String::new();
                    let mut calls = Vec::new();
                    if let Some(blocks) = it.get("content").and_then(Value::as_array) {
                        for b in blocks {
                            match b.get("type").and_then(Value::as_str) {
                                Some("text") => {
                                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                                        text.push_str(t);
                                    }
                                }
                                Some("tool_use") => {
                                    calls.push((
                                        b.get("id").and_then(Value::as_str).unwrap_or("call_0").to_string(),
                                        b.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                                        b.get("input").map(|v| v.to_string()).unwrap_or_else(|| "{}".into()),
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    if !text.is_empty() || !calls.is_empty() {
                        out.push(CanonicalItem::Assistant { text, tool_calls: calls });
                    }
                } else if role == "user" || role == "system" {
                    if let Some(blocks) = it.get("content").and_then(Value::as_array) {
                        let mut text_buf = Vec::new();
                        for b in blocks {
                            if b.get("type").and_then(Value::as_str) == Some("tool_result") {
                                out.push(CanonicalItem::ToolResult {
                                    call_id: b
                                        .get("tool_use_id")
                                        .and_then(Value::as_str)
                                        .unwrap_or("call_0")
                                        .to_string(),
                                    output: extract_text(b.get("content")),
                                });
                            } else if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text_buf.push(t.to_string());
                            }
                        }
                        if !text_buf.is_empty() {
                            out.push(CanonicalItem::UserText(text_buf.join("\n")));
                        }
                    } else {
                        let text = extract_text(it.get("content"));
                        if !text.is_empty() {
                            out.push(CanonicalItem::UserText(text));
                        }
                    }
                }
            }
        }
    }
    // Merge adjacent Assistant items (e.g. OpenAiResponses emits separate `message` and
    // multiple `function_call` items per turn) so OpenAI Chat & Anthropic receive a single
    // assistant turn containing both text and all parallel tool calls.
    let mut merged: Vec<CanonicalItem> = Vec::with_capacity(out.len());
    for item in out {
        match (merged.last_mut(), item) {
            (
                Some(CanonicalItem::Assistant {
                    text: prev_text,
                    tool_calls: prev_calls,
                }),
                CanonicalItem::Assistant { text, tool_calls },
            ) => {
                if !text.is_empty() {
                    if !prev_text.is_empty() {
                        prev_text.push('\n');
                    }
                    prev_text.push_str(&text);
                }
                prev_calls.extend(tool_calls);
            }
            (_, other) => merged.push(other),
        }
    }
    merged
}

fn from_canonical(items: &[CanonicalItem], to: ProviderKind) -> Vec<Value> {
    let mut out = Vec::new();
    for it in items {
        match (to, it) {
            (ProviderKind::OpenAiChat, CanonicalItem::UserText(t)) => {
                out.push(json!({ "role": "user", "content": t }));
            }
            (ProviderKind::OpenAiChat, CanonicalItem::Assistant { text, tool_calls }) => {
                if tool_calls.is_empty() {
                    out.push(json!({ "role": "assistant", "content": text }));
                } else {
                    let tcs: Vec<Value> = tool_calls
                        .iter()
                        .map(|(id, name, args)| {
                            json!({
                                "id": id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            })
                        })
                        .collect();
                    out.push(json!({
                        "role": "assistant",
                        "content": if text.is_empty() { Value::Null } else { json!(text) },
                        "tool_calls": tcs,
                    }));
                }
            }
            (ProviderKind::OpenAiChat, CanonicalItem::ToolResult { call_id, output }) => {
                out.push(json!({ "role": "tool", "tool_call_id": call_id, "content": output }));
            }
            (ProviderKind::OpenAiResponses, CanonicalItem::UserText(t)) => {
                out.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": [{ "type": "input_text", "text": t }]
                }));
            }
            (ProviderKind::OpenAiResponses, CanonicalItem::Assistant { text, tool_calls }) => {
                if !text.is_empty() {
                    out.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }]
                    }));
                }
                for (id, name, args) in tool_calls {
                    out.push(json!({
                        "type": "function_call",
                        "call_id": id,
                        "name": name,
                        "arguments": args,
                    }));
                }
            }
            (ProviderKind::OpenAiResponses, CanonicalItem::ToolResult { call_id, output }) => {
                out.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }));
            }
            (ProviderKind::Anthropic, CanonicalItem::UserText(t)) => {
                out.push(json!({ "role": "user", "content": [{ "type": "text", "text": t }] }));
            }
            (ProviderKind::Anthropic, CanonicalItem::Assistant { text, tool_calls }) => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(json!({ "type": "text", "text": text }));
                }
                for (id, name, args) in tool_calls {
                    let input: Value = serde_json::from_str(args).unwrap_or_else(|_| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input,
                    }));
                }
                if !blocks.is_empty() {
                    out.push(json!({ "role": "assistant", "content": blocks }));
                }
            }
            (ProviderKind::Anthropic, CanonicalItem::ToolResult { call_id, output }) => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": output,
                });
                // Group consecutive tool_result blocks into a single `role: "user"` turn as
                // required by Anthropic's Messages API for parallel tool calls.
                let appended = if let Some(prev) = out.last_mut()
                    && prev.get("role").and_then(Value::as_str) == Some("user")
                    && let Some(arr) = prev.get_mut("content").and_then(Value::as_array_mut)
                    && arr
                        .last()
                        .and_then(|b| b.get("type"))
                        .and_then(Value::as_str)
                        == Some("tool_result")
                {
                    arr.push(block.clone());
                    true
                } else {
                    false
                };
                if !appended {
                    out.push(json!({
                        "role": "user",
                        "content": [block]
                    }));
                }
            }
        }
    }
    out
}

fn extract_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_chat_to_anthropic_and_back() {
        let chat_items = vec![
            json!({ "role": "user", "content": "run ls" }),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "bash", "arguments": "{\"command\":\"ls\"}" }
                }]
            }),
            json!({ "role": "tool", "tool_call_id": "call_1", "content": "README.md\n" }),
        ];
        let anth = convert_transcript(&chat_items, ProviderKind::OpenAiChat, ProviderKind::Anthropic);
        assert_eq!(anth.len(), 3);
        assert_eq!(anth[1].pointer("/content/0/type").and_then(Value::as_str), Some("tool_use"));
        assert_eq!(anth[2].pointer("/content/0/type").and_then(Value::as_str), Some("tool_result"));

        let back = convert_transcript(&anth, ProviderKind::Anthropic, ProviderKind::OpenAiChat);
        assert_eq!(back.len(), 3);
        assert_eq!(back[2].get("tool_call_id").and_then(Value::as_str), Some("call_1"));
    }

    #[test]
    fn responses_parallel_tool_calls_merge_into_valid_anthropic_and_chat_turns() {
        let resp_items = vec![
            json!({
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "run two commands" }]
            }),
            json!({ "type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{\"command\":\"ls\"}" }),
            json!({ "type": "function_call", "call_id": "c2", "name": "bash", "arguments": "{\"command\":\"pwd\"}" }),
            json!({ "type": "function_call_output", "call_id": "c1", "output": "a\n" }),
            json!({ "type": "function_call_output", "call_id": "c2", "output": "/tmp\n" }),
        ];

        let anth = convert_transcript(
            &resp_items,
            ProviderKind::OpenAiResponses,
            ProviderKind::Anthropic,
        );
        assert_eq!(anth.len(), 3, "expected user + merged assistant + merged tool_results");
        assert_eq!(anth[1]["role"], "assistant");
        assert_eq!(anth[1]["content"].as_array().unwrap().len(), 2);
        assert_eq!(anth[2]["role"], "user");
        assert_eq!(anth[2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(anth[2]["content"][0]["tool_use_id"], "c1");
        assert_eq!(anth[2]["content"][1]["tool_use_id"], "c2");

        let chat = convert_transcript(
            &resp_items,
            ProviderKind::OpenAiResponses,
            ProviderKind::OpenAiChat,
        );
        assert_eq!(chat.len(), 4, "expected user + merged assistant + 2 tool messages");
        assert_eq!(chat[1]["tool_calls"].as_array().unwrap().len(), 2);
    }
}
