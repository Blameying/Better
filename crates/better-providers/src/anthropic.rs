use async_trait::async_trait;
use base64::Engine;
use better_protocol::ImageAttachment;
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};
use std::io::Read;
use std::path::Path;
use tokio_util::sync::CancellationToken;

use crate::error::parse_error_body;
use crate::sse::{
    HttpClients, IMAGE_REMOVED, is_json_response, read_json_value, read_sse_stream,
    send_json_request,
};
use crate::{
    Provider, ProviderError, ProviderKind, ProviderRequest, ProviderResponse, StreamDelta,
    StreamSink, ToolCallRequest, Usage,
};

const ANTHROPIC_VERSION: &str = "2023-06-01";
const CACHE_BREAKPOINTS: usize = 4;

/// Anthropic Messages API adapter (`/v1/messages`) with:
/// - 4-breakpoint historical prompt caching (`cache_points`) so tail edits to `transcript.json`
///   still hit pre-edit cache prefixes
/// - lossless thinking block preservation (signatures kept intact)
/// - streaming SSE parsing
pub struct AnthropicProvider {
    http: HttpClients,
}

impl Default for AnthropicProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicProvider {
    pub fn new() -> Self {
        Self {
            http: HttpClients::new(),
        }
    }

    /// Filter out invalid thinking blocks without signatures or empty text blocks only on the wire.
    fn sendable(items: &[Value]) -> Vec<Value> {
        let mut out = Vec::with_capacity(items.len());
        for m in items {
            if let Some(arr) = m.get("content").and_then(Value::as_array) {
                let kept: Vec<Value> = arr
                    .iter()
                    .filter(|b| match b.get("type").and_then(Value::as_str) {
                        Some("thinking") => !b
                            .get("signature")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .is_empty(),
                        Some("redacted_thinking") => !b
                            .get("data")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .is_empty(),
                        Some("text") => !b.get("text").and_then(Value::as_str).unwrap_or("").is_empty(),
                        _ => true,
                    })
                    .cloned()
                    .collect();
                if kept.is_empty() {
                    continue;
                }
                let mut cloned = m.clone();
                if let Some(obj) = cloned.as_object_mut() {
                    obj.insert("content".into(), Value::Array(kept));
                }
                out.push(cloned);
            } else if m
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
            {
                out.push(m.clone());
            }
        }
        out
    }

    /// Materialize local image blocks (`{"type":"image","path":"..."}`) onto the wire as base64,
    /// leaving `transcript.json` itself clean and guarding against special files/pipes.
    pub fn materialize_images(items: &[Value], workdir: &Path) -> Vec<Value> {
        fn image_mime(head: &[u8]) -> Option<&'static str> {
            if head.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
                Some("image/png")
            } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
                Some("image/jpeg")
            } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
                Some("image/gif")
            } else if head.len() >= 12 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
                Some("image/webp")
            } else {
                None
            }
        }

        fn valid_source(src: Option<&Value>) -> bool {
            let Some(obj) = src.and_then(Value::as_object) else {
                return false;
            };
            match obj.get("type").and_then(Value::as_str) {
                Some("url") => obj
                    .get("url")
                    .and_then(Value::as_str)
                    .is_some_and(|u| !u.is_empty()),
                Some("base64") => {
                    matches!(
                        obj.get("media_type").and_then(Value::as_str),
                        Some("image/png" | "image/jpeg" | "image/gif" | "image/webp")
                    ) && obj
                        .get("data")
                        .and_then(Value::as_str)
                        .is_some_and(|d| !d.is_empty())
                }
                _ => false,
            }
        }

        fn convert_block(block: &Value, workdir: &Path) -> Value {
            let kind = block.get("type").and_then(Value::as_str).unwrap_or("");
            if kind == "tool_result"
                && let Some(arr) = block.get("content").and_then(Value::as_array)
            {
                let mut cloned = block.clone();
                if let Some(obj) = cloned.as_object_mut() {
                    obj.insert(
                        "content".into(),
                        Value::Array(arr.iter().map(|b| convert_block(b, workdir)).collect()),
                    );
                }
                return cloned;
            }
            if kind != "image" || valid_source(block.get("source")) {
                return block.clone();
            }

            let cache_ctrl = block.get("cache_control").cloned();
            let unavailable = |reason: String| -> Value {
                let mut m = Map::new();
                m.insert("type".into(), json!("text"));
                m.insert("text".into(), json!(format!("[harness] image not sent: {reason}")));
                if let Some(cc) = &cache_ctrl {
                    m.insert("cache_control".into(), cc.clone());
                }
                Value::Object(m)
            };

            let Some(raw_path) = block.get("path").and_then(Value::as_str).filter(|s| !s.is_empty())
            else {
                return unavailable("missing or invalid source and no local image path.".into());
            };
            if raw_path.contains('\0') {
                return unavailable("local image path contains a NUL byte.".into());
            }
            let p = Path::new(raw_path);
            let resolved = if p.is_absolute() {
                p.to_path_buf()
            } else {
                workdir.join(p)
            };
            let Ok(meta) = std::fs::metadata(&resolved) else {
                return unavailable(format!("{raw_path:?} does not exist or is unreadable."));
            };
            if !meta.is_file() {
                return unavailable(format!("{raw_path:?} is not a regular file."));
            }
            if meta.len() > 8_000_000 {
                return unavailable(format!("{raw_path:?} exceeds 8 MB wire limit."));
            }
            let Ok(mut f) = std::fs::File::open(&resolved) else {
                return unavailable(format!("could not open {raw_path:?}."));
            };
            let mut bytes = Vec::new();
            if f.read_to_end(&mut bytes).is_err() {
                return unavailable(format!("could not read {raw_path:?}."));
            }
            let Some(mime) = image_mime(&bytes) else {
                return unavailable(format!(
                    "{raw_path:?} is not a supported PNG, JPEG, GIF or WEBP image."
                ));
            };
            let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let mut m = Map::new();
            m.insert("type".into(), json!("image"));
            m.insert(
                "source".into(),
                json!({
                    "type": "base64",
                    "media_type": mime,
                    "data": encoded,
                }),
            );
            if let Some(cc) = cache_ctrl {
                m.insert("cache_control".into(), cc);
            }
            Value::Object(m)
        }

        items
            .iter()
            .map(|m| {
                if let Some(arr) = m.get("content").and_then(Value::as_array) {
                    let mut cloned = m.clone();
                    if let Some(obj) = cloned.as_object_mut() {
                        obj.insert(
                            "content".into(),
                            Value::Array(arr.iter().map(|b| convert_block(b, workdir)).collect()),
                        );
                    }
                    cloned
                } else {
                    m.clone()
                }
            })
            .collect()
    }

    /// Compute explicit prompt-cache breakpoint indices where the last requests ended,
    /// protecting prefixes against tail edits in `transcript.json`.
    /// Reserves `reserved_breakpoints` slots (e.g. 1 for the cached `system` prompt block).
    pub fn compute_cache_points(
        request_ends: &[usize],
        messages: &[Value],
        reserved_breakpoints: usize,
    ) -> Vec<usize> {
        if messages.len() < 2 {
            return Vec::new();
        }
        let is_cacheable = |m: &Value| -> bool {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            if !matches!(role, "user" | "assistant") {
                return false;
            }
            let Some(blocks) = m.get("content").and_then(Value::as_array) else {
                return false;
            };
            let Some(last) = blocks.last() else {
                return false;
            };
            let kind = last.get("type").and_then(Value::as_str).unwrap_or("");
            !matches!(kind, "thinking" | "redacted_thinking")
                && !(kind == "text" && last.get("text").and_then(Value::as_str).unwrap_or("").is_empty())
                && last.get("cache_control").is_none()
        };

        let existing_breakpoints: usize = messages
            .iter()
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .filter(|b| b.get("cache_control").is_some())
            .count();

        let budget = CACHE_BREAKPOINTS.saturating_sub(reserved_breakpoints + existing_breakpoints);
        if budget == 0 {
            return Vec::new();
        }

        let mut ends: Vec<usize> = request_ends.to_vec();
        ends.sort_unstable();
        ends.dedup();
        ends.reverse();

        let mut points = Vec::new();
        for end in ends {
            if points.len() >= budget {
                break;
            }
            if end == 0 {
                continue;
            }
            let mut idx = (end - 1).min(messages.len() - 2);
            while !is_cacheable(&messages[idx]) {
                if idx == 0 {
                    break;
                }
                idx -= 1;
            }
            if is_cacheable(&messages[idx]) && !points.contains(&idx) {
                points.push(idx);
            }
        }
        points.sort_unstable();
        points
    }

    pub fn apply_cache_points(messages: &[Value], points: &[usize]) -> Vec<Value> {
        let point_set: HashSet<usize> = points.iter().copied().collect();
        messages
            .iter()
            .enumerate()
            .map(|(i, m)| {
                if !point_set.contains(&i) {
                    return m.clone();
                }
                let mut cloned = m.clone();
                if let Some(arr) = cloned.get_mut("content").and_then(Value::as_array_mut)
                    && let Some(last) = arr.last_mut().and_then(Value::as_object_mut) {
                        last.insert("cache_control".into(), json!({ "type": "ephemeral" }));
                    }
                cloned
            })
            .collect()
    }

    fn is_cacheable_message(m: &Value) -> bool {
        let Some(blocks) = m.get("content").and_then(Value::as_array) else {
            return false;
        };
        let Some(last) = blocks.last() else {
            return false;
        };
        let kind = last.get("type").and_then(Value::as_str).unwrap_or("");
        !matches!(kind, "thinking" | "redacted_thinking")
            && !(kind == "text"
                && last
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .is_empty())
            && last.get("cache_control").is_none()
    }

    fn count_existing_breakpoints(messages: &[Value]) -> usize {
        messages
            .iter()
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .filter(|b| b.get("cache_control").is_some())
            .count()
    }

    fn build_body(&self, req: &ProviderRequest<'_>) -> (Value, Vec<usize>, usize) {
        let clean_msgs = Self::materialize_images(&Self::sendable(req.items), req.workdir);
        let sent_count = clean_msgs.len();
        // Reserve 1 breakpoint for `system` cache_control + 1 for the final message cache_control.
        let mut points = Self::compute_cache_points(req.request_ends, &clean_msgs, 2);
        let existing = Self::count_existing_breakpoints(&clean_msgs);
        let used = 1 + existing + points.len();
        if !clean_msgs.is_empty() && used < CACHE_BREAKPOINTS {
            let mut idx = clean_msgs.len() - 1;
            loop {
                if Self::is_cacheable_message(&clean_msgs[idx]) && !points.contains(&idx) {
                    points.push(idx);
                    points.sort_unstable();
                    break;
                }
                if idx == 0 {
                    break;
                }
                idx -= 1;
            }
        }
        let marked_msgs = Self::apply_cache_points(&clean_msgs, &points);

        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                })
            })
            .collect();

        let max_tokens = req.max_output_tokens.unwrap_or(16_384);
        let mut body = Map::new();
        body.insert("model".into(), json!(req.model));
        body.insert("max_tokens".into(), json!(max_tokens));
        body.insert(
            "system".into(),
            json!([{
                "type": "text",
                "text": req.system_prompt,
                "cache_control": { "type": "ephemeral" }
            }]),
        );
        body.insert("messages".into(), Value::Array(marked_msgs));
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
            if !req.parallel_tool_calls {
                body.insert(
                    "tool_choice".into(),
                    json!({ "type": "auto", "disable_parallel_tool_use": true }),
                );
            }
        }
        if let Some(effort) = req.reasoning_effort
            && !matches!(effort, "none" | "off")
        {
            let low = req.model.to_ascii_lowercase();
            // Explicit allowlist for adaptive-thinking Claude releases (excludes Claude 3.x / 4.0 / 4.1 / 4.5).
            let supports_adaptive = low.contains("-4-6")
                || low.contains("-4.6")
                || low.contains("opus-5")
                || low.contains("sonnet-5")
                || low.contains("haiku-5")
                || low.contains("claude-5");
            if supports_adaptive {
                body.insert("thinking".into(), json!({ "type": "adaptive" }));
                body.insert("output_config".into(), json!({ "effort": effort }));
            }
        }
        body.insert("stream".into(), json!(req.stream));

        if let Some(extra) = req.request_extra {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone());
            }
        }
        (Value::Object(body), points, sent_count)
    }

    fn parse_usage(u: &Value) -> Usage {
        let base_in = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
        let cached = u
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_write = u
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let output = u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
        Usage {
            input_tokens: base_in + cached + cache_write,
            cached_tokens: cached,
            cache_write_tokens: cache_write,
            output_tokens: output,
            reasoning_tokens: 0,
        }
    }
}

#[derive(Default)]
struct StreamBlock {
    kind: String,
    text: String,
    thinking: String,
    signature: String,
    redacted_data: String,
    tool_id: String,
    tool_name: String,
    tool_json: String,
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::Anthropic
    }

    fn image_part_hint(&self) -> &'static str {
        "an image block"
    }

    fn make_user_message(&self, text: &str, images: &[ImageAttachment]) -> Value {
        let mut content = Vec::with_capacity(images.len() + 1);
        content.push(json!({ "type": "text", "text": text }));
        for img in images {
            content.push(json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img.media_type,
                    "data": img.base64_data,
                }
            }));
        }
        json!({
            "role": "user",
            "content": content,
        })
    }

    fn make_note_message(&self, text: &str) -> Value {
        json!({
            "role": "user",
            "content": [{ "type": "text", "text": text }],
        })
    }

    fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
        json!({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": output,
            }],
        })
    }

    fn open_tool_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: HashSet<&str> = items
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .filter_map(|m| m.get("content").and_then(Value::as_array))
            .flatten()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
            .filter_map(|b| b.get("tool_use_id").and_then(Value::as_str))
            .collect();

        let mut open = Vec::new();
        for m in items {
            if m.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            if let Some(blocks) = m.get("content").and_then(Value::as_array) {
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) == Some("tool_use")
                        && let Some(id) = b.get("id").and_then(Value::as_str)
                            && !answered.contains(id) {
                                open.push(id.to_string());
                            }
                }
            }
        }
        open
    }

    fn pair_missing_tool_calls(&self, items: &mut Vec<Value>, error_text: &str) -> usize {
        let missing: HashSet<String> = self.open_tool_calls(items).into_iter().collect();
        if missing.is_empty() {
            return 0;
        }
        let mut added = 0;
        let mut i = 0;
        while i < items.len() {
            let ids: Vec<String> = if items[i].get("role").and_then(Value::as_str) == Some("assistant") {
                items[i]
                    .get("content")
                    .and_then(Value::as_array)
                    .map(|blocks| {
                        blocks
                            .iter()
                            .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
                            .filter_map(|b| b.get("id").and_then(Value::as_str))
                            .filter(|id| missing.contains(*id))
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            if !ids.is_empty() {
                let blocks: Vec<Value> = ids
                    .iter()
                    .map(|id| {
                        json!({
                            "type": "tool_result",
                            "tool_use_id": id,
                            "content": error_text,
                            "is_error": true,
                        })
                    })
                    .collect();
                added += blocks.len();
                items.insert(
                    i + 1,
                    json!({
                        "role": "user",
                        "content": blocks,
                    }),
                );
                i += 2;
            } else {
                i += 1;
            }
        }
        added
    }

    fn strip_images(&self, items: &mut [Value]) -> usize {
        let mut removed = 0;
        for m in items.iter_mut() {
            if let Some(blocks) = m.get_mut("content").and_then(Value::as_array_mut) {
                for b in blocks.iter_mut() {
                    if b.get("type").and_then(Value::as_str) == Some("image") {
                        *b = json!({ "type": "text", "text": IMAGE_REMOVED });
                        removed += 1;
                    } else if b.get("type").and_then(Value::as_str) == Some("tool_result")
                        && let Some(nested) = b.get_mut("content").and_then(Value::as_array_mut)
                    {
                        for nb in nested.iter_mut() {
                            if nb.get("type").and_then(Value::as_str) == Some("image") {
                                *nb = json!({ "type": "text", "text": IMAGE_REMOVED });
                                removed += 1;
                            }
                        }
                    }
                }
            }
        }
        removed
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut removed = 0;
        for m in items.iter_mut() {
            if m.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            if let Some(blocks) = m.get_mut("content").and_then(Value::as_array_mut) {
                let before = blocks.len();
                blocks.retain(|b| {
                    !matches!(
                        b.get("type").and_then(Value::as_str),
                        Some("thinking") | Some("redacted_thinking")
                    )
                });
                removed += before - blocks.len();
            }
        }
        removed
    }

    async fn send(
        &self,
        req: ProviderRequest<'_>,
        sink: &dyn StreamSink,
        cancel: CancellationToken,
    ) -> Result<ProviderResponse, ProviderError> {
        if req.api_key.is_none() && !crate::sse::is_loopback(req.api_base) {
            return Err(ProviderError::MissingCredentials(
                "ANTHROPIC_API_KEY is required".into(),
            ));
        }
        let (body, cache_points, sent_item_count) = self.build_body(&req);
        let base = req.api_base.trim().trim_end_matches('/');
        let url = if base.ends_with("/v1") {
            format!("{base}/messages")
        } else {
            format!("{base}/v1/messages")
        };

        let mut builder = self
            .http
            .post(req.api_base, &url)
            .header("anthropic-version", ANTHROPIC_VERSION);
        if let Some(key) = req.api_key {
            builder = builder.header("x-api-key", key.expose_secret());
        }

        let resp = send_json_request(builder, &body, &cancel).await?;

        if is_json_response(req.stream, &resp) {
            let val = read_json_value(resp, &cancel).await?;
            let model = val
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or(req.model)
                .to_string();
            let stop_reason = val
                .get("stop_reason")
                .and_then(Value::as_str)
                .unwrap_or("end_turn");
            let usage = val.get("usage").map(Self::parse_usage).unwrap_or_default();
            let blocks = val
                .get("content")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let kept: Vec<Value> = blocks
                .into_iter()
                .filter(|b| {
                    req.keep_reasoning_items
                        || !matches!(
                            b.get("type").and_then(Value::as_str),
                            Some("thinking") | Some("redacted_thinking")
                        )
                })
                .collect();
            let mut reply_text = String::new();
            let mut tool_calls = Vec::new();
            for b in &kept {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = b.get("text").and_then(Value::as_str) {
                            reply_text.push_str(t);
                        }
                    }
                    Some("tool_use") => {
                        let id = b.get("id").and_then(Value::as_str).unwrap_or("call_0").to_string();
                        let name = b.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                        let args = b
                            .get("input")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "{}".into());
                        tool_calls.push(ToolCallRequest {
                            call_id: id,
                            name,
                            arguments_json: args,
                            invalid_reason: if stop_reason == "max_tokens" {
                                Some("response cut off at max_tokens".into())
                            } else {
                                None
                            },
                        });
                    }
                    _ => {}
                }
            }
            if !reply_text.is_empty() {
                sink.on_delta(StreamDelta::Text(reply_text.clone()));
            }
            return Ok(ProviderResponse {
                model,
                status: if stop_reason == "max_tokens" {
                    "incomplete".into()
                } else {
                    "completed".into()
                },
                new_items: if kept.is_empty() {
                    Vec::new()
                } else {
                    vec![json!({ "role": "assistant", "content": kept })]
                },
                tool_calls,
                reply_text,
                usage,
                refusal: if stop_reason == "refusal" {
                    Some("refusal".into())
                } else {
                    None
                },
                incomplete_reason: if stop_reason == "max_tokens" {
                    Some("max_tokens".into())
                } else {
                    None
                },
                cache_points,
                sent_item_count,
                raw_request_body: body,
                raw_request_key: "messages",
            });
        }

        let mut model = req.model.to_string();
        let mut stop_reason = String::new();
        let mut saw_message_stop = false;
        let mut usage = Usage::default();
        let mut blocks: BTreeMap<usize, StreamBlock> = BTreeMap::new();

        read_sse_stream(resp, cancel, |ev| {
            let data = ev.data.trim();
            if data.is_empty() {
                return Ok(());
            }
            let payload: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => return Ok(()),
            };
            let kind = ev
                .event
                .as_deref()
                .or_else(|| payload.get("type").and_then(Value::as_str))
                .unwrap_or("");
            match kind {
                "message_start" => {
                    if let Some(m) = payload.pointer("/message/model").and_then(Value::as_str) {
                        model = m.to_string();
                    }
                    if let Some(u) = payload.pointer("/message/usage") {
                        usage = Self::parse_usage(u);
                    }
                }
                "content_block_start" => {
                    let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let cb = payload.get("content_block").cloned().unwrap_or(Value::Null);
                    let cb_type = cb.get("type").and_then(Value::as_str).unwrap_or("").to_string();
                    let mut sb = StreamBlock {
                        kind: cb_type.clone(),
                        ..Default::default()
                    };
                    if cb_type == "tool_use" {
                        sb.tool_id = cb.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                        sb.tool_name = cb.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    } else if cb_type == "redacted_thinking" {
                        sb.redacted_data = cb.get("data").and_then(Value::as_str).unwrap_or("").to_string();
                    }
                    blocks.insert(idx, sb);
                }
                "content_block_delta" => {
                    let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let delta = payload.get("delta").unwrap_or(&Value::Null);
                    let entry = blocks.entry(idx).or_default();
                    match delta.get("type").and_then(Value::as_str) {
                        Some("text_delta") => {
                            if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                entry.text.push_str(t);
                                sink.on_delta(StreamDelta::Text(t.to_string()));
                            }
                        }
                        Some("thinking_delta") => {
                            if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                                entry.thinking.push_str(t);
                                sink.on_delta(StreamDelta::Reasoning(t.to_string()));
                            }
                        }
                        Some("signature_delta") => {
                            if let Some(s) = delta.get("signature").and_then(Value::as_str) {
                                entry.signature.push_str(s);
                            }
                        }
                        Some("input_json_delta") => {
                            if let Some(j) = delta.get("partial_json").and_then(Value::as_str) {
                                entry.tool_json.push_str(j);
                            }
                        }
                        _ => {}
                    }
                }
                "message_delta" => {
                    if let Some(sr) = payload.pointer("/delta/stop_reason").and_then(Value::as_str) {
                        stop_reason = sr.to_string();
                    }
                    if let Some(out) = payload.pointer("/usage/output_tokens").and_then(Value::as_u64)
                    {
                        usage.output_tokens = out;
                    }
                }
                "message_stop" => {
                    saw_message_stop = true;
                }
                "error" => {
                    let raw = payload.to_string();
                    let (code, message) = parse_error_body(&raw);
                    return Err(ProviderError::Http {
                        status: 200,
                        code,
                        message,
                        raw_body: raw,
                        retry_after_s: None,
                    });
                }
                _ => {}
            }
            Ok(())
        })
        .await?;

        if !saw_message_stop && stop_reason.is_empty() {
            return Err(ProviderError::StreamInterrupted(
                "Anthropic SSE stream closed before message_stop".into(),
            ));
        }

        let mut content_blocks = Vec::new();
        let mut reply_text = String::new();
        let mut tool_calls = Vec::new();
        let cut = stop_reason == "max_tokens" || stop_reason == "refusal";

        for (_idx, sb) in blocks {
            match sb.kind.as_str() {
                "text" => {
                    reply_text.push_str(&sb.text);
                    content_blocks.push(json!({ "type": "text", "text": sb.text }));
                }
                "thinking" if req.keep_reasoning_items => {
                    let mut obj = Map::new();
                    obj.insert("type".into(), json!("thinking"));
                    obj.insert("thinking".into(), json!(sb.thinking));
                    if !sb.signature.is_empty() {
                        obj.insert("signature".into(), json!(sb.signature));
                    }
                    content_blocks.push(Value::Object(obj));
                }
                "redacted_thinking" if req.keep_reasoning_items => {
                    content_blocks.push(json!({
                        "type": "redacted_thinking",
                        "data": sb.redacted_data,
                    }));
                }
                "tool_use" => {
                    let args_str = if sb.tool_json.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        sb.tool_json.clone()
                    };
                    let input_val: Value =
                        serde_json::from_str(&args_str).unwrap_or_else(|_| json!({}));
                    content_blocks.push(json!({
                        "type": "tool_use",
                        "id": sb.tool_id,
                        "name": sb.tool_name,
                        "input": input_val,
                    }));
                    tool_calls.push(ToolCallRequest {
                        call_id: sb.tool_id,
                        name: sb.tool_name,
                        arguments_json: args_str,
                        invalid_reason: if cut {
                            Some("response cut off before tool call finished".into())
                        } else {
                            None
                        },
                    });
                }
                _ => {}
            }
        }

        Ok(ProviderResponse {
            model,
            status: if stop_reason == "max_tokens" {
                "incomplete".into()
            } else {
                "completed".into()
            },
            new_items: if content_blocks.is_empty() {
                Vec::new()
            } else {
                vec![json!({ "role": "assistant", "content": content_blocks })]
            },
            tool_calls,
            reply_text,
            usage,
            refusal: if stop_reason == "refusal" {
                Some("refusal".into())
            } else {
                None
            },
            incomplete_reason: if stop_reason == "max_tokens" {
                Some("max_tokens".into())
            } else {
                None
            },
            cache_points,
            sent_item_count,
            raw_request_body: body,
            raw_request_key: "messages",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_historical_cache_points_within_budget() {
        let msgs: Vec<Value> = (0..10)
            .map(|i| {
                json!({
                    "role": if i % 2 == 0 { "user" } else { "assistant" },
                    "content": [{ "type": "text", "text": format!("msg {i}") }]
                })
            })
            .collect();
        let pts = AnthropicProvider::compute_cache_points(&[2, 4, 6, 8], &msgs, 2);
        assert_eq!(pts, vec![5, 7]);
        let marked = AnthropicProvider::apply_cache_points(&msgs, &pts);
        assert!(marked[7].pointer("/content/0/cache_control").is_some());
        assert!(marked[9].pointer("/content/0/cache_control").is_none());
    }

    #[test]
    fn materializes_local_png_image_blocks_on_wire() {
        let dir = std::env::temp_dir().join(format!("better-img-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let png = dir.join("dot.png");
        // Valid PNG magic header bytes
        std::fs::write(&png, b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();
        let items = vec![json!({
            "role": "user",
            "content": [{ "type": "image", "path": "dot.png" }]
        })];
        let wired = AnthropicProvider::materialize_images(&items, &dir);
        assert_eq!(
            wired[0].pointer("/content/0/source/media_type").and_then(Value::as_str),
            Some("image/png")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adaptive_thinking_allowlist_excludes_claude_3_5_and_4_5() {
        let items = vec![json!({
            "role": "user",
            "content": [{ "type": "text", "text": "hi" }]
        })];
        let provider = AnthropicProvider::new();
        let build = |model: &str| {
            let req = crate::ProviderRequest {
                model,
                api_base: "https://api.anthropic.com",
                api_key: None,
                system_prompt: "sys",
                items: &items,
                tools: &[],
                stream: false,
                session_id: "s1",
                prompt_cache_key: false,
                reasoning_effort: Some("high"),
                max_output_tokens: Some(1024),
                parallel_tool_calls: false,
                keep_reasoning_items: false,
                request_ends: &[],
                request_extra: None,
                workdir: std::path::Path::new("."),
            };
            provider.build_body(&req).0
        };

        for non_adaptive in [
            "claude-sonnet-4-5",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-5-20251101",
            "claude-haiku-4-5-20251001",
            "claude-3-5-sonnet-20241022",
            "claude-sonnet-4-20250514",
        ] {
            let body = build(non_adaptive);
            assert!(
                body.get("thinking").is_none(),
                "{non_adaptive} must not receive adaptive thinking"
            );
        }

        for adaptive in ["claude-sonnet-4-6", "claude-opus-4.6", "claude-opus-5", "claude-sonnet-5"]
        {
            let body = build(adaptive);
            assert_eq!(
                body.pointer("/thinking/type").and_then(Value::as_str),
                Some("adaptive"),
                "{adaptive} should receive adaptive thinking"
            );
        }
    }
}
