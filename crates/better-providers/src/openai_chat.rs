use async_trait::async_trait;
use better_protocol::ImageAttachment;
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};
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

/// OpenAI-compatible Chat Completions adapter (DeepSeek, OpenRouter, Gemini, Kimi, GLM, Qwen, Ollama, etc.).
pub struct OpenAiChatProvider {
    http: HttpClients,
}

impl Default for OpenAiChatProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiChatProvider {
    pub fn new() -> Self {
        Self {
            http: HttpClients::new(),
        }
    }

    fn build_body(&self, req: &ProviderRequest<'_>) -> Value {
        let mut messages = Vec::with_capacity(req.items.len() + 1);
        messages.push(json!({
            "role": "system",
            "content": req.system_prompt,
        }));

        let send_reasoning =
            req.keep_reasoning_items && should_send_reasoning(req.api_base, req.model, req.items);
        for item in req.items {
            if !send_reasoning
                && item.get("role").and_then(Value::as_str) == Some("assistant")
                && (item.get("reasoning_content").is_some() || item.get("reasoning_details").is_some())
                && let Some(obj) = item.as_object() {
                    let mut clean = obj.clone();
                    clean.remove("reasoning_content");
                    clean.remove("reasoning_details");
                    messages.push(Value::Object(clean));
                    continue;
                }
            messages.push(item.clone());
        }

        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    }
                })
            })
            .collect();

        let mut body = Map::new();
        body.insert("model".into(), json!(req.model));
        body.insert("messages".into(), Value::Array(messages));
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
            body.insert("parallel_tool_calls".into(), json!(req.parallel_tool_calls));
        }
        body.insert("stream".into(), json!(req.stream));
        if req.stream {
            body.insert("stream_options".into(), json!({ "include_usage": true }));
        }
        if let Some(max_toks) = req.max_output_tokens {
            body.insert("max_tokens".into(), json!(max_toks));
        }

        // Apply provider-appropriate reasoning effort if explicitly set and supported.
        if let Some(effort) = req.reasoning_effort {
            apply_chat_effort(&mut body, req.api_base, req.model, effort);
        }

        if let Some(extra) = req.request_extra {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone());
            }
        }

        Value::Object(body)
    }

    fn parse_usage(u: &Value) -> Usage {
        let input = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0);
        let output = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached = u
            .pointer("/prompt_tokens_details/cached_tokens")
            .or_else(|| u.get("prompt_cache_hit_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_write = u
            .pointer("/prompt_tokens_details/cache_write_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning = u
            .pointer("/completion_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        Usage {
            input_tokens: input,
            cached_tokens: cached,
            cache_write_tokens: cache_write,
            output_tokens: output,
            reasoning_tokens: reasoning,
        }
    }

    fn parse_non_stream_json(
        &self,
        val: Value,
        req_model: &str,
        keep_reasoning_items: bool,
        raw_req: Value,
    ) -> Result<ProviderResponse, ProviderError> {
        let model = val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(req_model)
            .to_string();
        let choice = val
            .pointer("/choices/0")
            .ok_or_else(|| ProviderError::InvalidResponse("missing choices[0]".into()))?;
        let finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop");
        let msg = choice
            .get("message")
            .ok_or_else(|| ProviderError::InvalidResponse("missing choices[0].message".into()))?;

        let reply_text = msg
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning = msg
            .get("reasoning_content")
            .or_else(|| msg.get("reasoning"))
            .and_then(Value::as_str)
            .map(ToString::to_string);

        let mut tool_calls = Vec::new();
        let mut assistant_obj = Map::new();
        assistant_obj.insert("role".into(), json!("assistant"));
        if !reply_text.is_empty() {
            assistant_obj.insert("content".into(), json!(reply_text));
        } else {
            assistant_obj.insert("content".into(), Value::Null);
        }
        if keep_reasoning_items
            && let Some(r) = reasoning
            && !r.is_empty()
        {
            assistant_obj.insert("reasoning_content".into(), json!(r));
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array)
            && !tcs.is_empty() {
                assistant_obj.insert("tool_calls".into(), Value::Array(tcs.clone()));
                for (idx, tc) in tcs.iter().enumerate() {
                    let call_id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("call_{idx}"));
                    let name = tc
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let arguments_json = tc
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}")
                        .to_string();
                    let invalid_reason = if finish_reason == "length" {
                        Some("response was cut off before tool call finished; not executed".into())
                    } else {
                        None
                    };
                    tool_calls.push(ToolCallRequest {
                        call_id,
                        name,
                        arguments_json,
                        invalid_reason,
                    });
                }
            }

        let usage = val.get("usage").map(Self::parse_usage).unwrap_or_default();
        let status = if finish_reason == "length" {
            "incomplete".to_string()
        } else {
            "completed".to_string()
        };
        let refusal = if finish_reason == "content_filter" {
            Some("content_filter".to_string())
        } else {
            msg.get("refusal").and_then(Value::as_str).map(ToString::to_string)
        };
        let incomplete_reason = if finish_reason == "length" {
            Some("length".to_string())
        } else {
            None
        };

        Ok(ProviderResponse {
            model,
            status,
            new_items: vec![Value::Object(assistant_obj)],
            tool_calls,
            reply_text,
            usage,
            refusal,
            incomplete_reason,
            cache_points: Vec::new(),
            sent_item_count: raw_req
                .get("messages")
                .and_then(Value::as_array)
                .map(|a| a.len().saturating_sub(1))
                .unwrap_or(0),
            raw_request_body: raw_req,
            raw_request_key: "messages",
        })
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[async_trait]
impl Provider for OpenAiChatProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::OpenAiChat
    }

    fn image_part_hint(&self) -> &'static str {
        "an image_url part"
    }

    fn make_user_message(&self, text: &str, images: &[ImageAttachment]) -> Value {
        if images.is_empty() {
            return json!({
                "role": "user",
                "content": text,
            });
        }
        let mut parts = Vec::with_capacity(images.len() + 1);
        parts.push(json!({ "type": "text", "text": text }));
        for img in images {
            parts.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:{};base64,{}", img.media_type, img.base64_data)
                }
            }));
        }
        json!({
            "role": "user",
            "content": parts,
        })
    }

    fn make_note_message(&self, text: &str) -> Value {
        json!({
            "role": "user",
            "content": text,
        })
    }

    fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
        json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": output,
        })
    }

    fn open_tool_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: HashSet<&str> = items
            .iter()
            .filter(|it| it.get("role").and_then(Value::as_str) == Some("tool"))
            .filter_map(|it| it.get("tool_call_id").and_then(Value::as_str))
            .collect();

        let mut open = Vec::new();
        for it in items {
            if it.get("role").and_then(Value::as_str) != Some("assistant") {
                continue;
            }
            if let Some(tcs) = it.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    if let Some(id) = tc.get("id").and_then(Value::as_str)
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
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|c| c.get("id").and_then(Value::as_str))
                            .filter(|id| missing.contains(*id))
                            .map(ToString::to_string)
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            for (offset, id) in ids.iter().enumerate() {
                items.insert(i + 1 + offset, self.make_tool_result(id, error_text));
                added += 1;
            }
            i += 1 + ids.len();
        }
        added
    }

    fn strip_images(&self, items: &mut [Value]) -> usize {
        let mut removed = 0;
        for item in items.iter_mut() {
            if let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts.iter_mut() {
                    if part.get("type").and_then(Value::as_str) == Some("image_url") {
                        *part = json!({ "type": "text", "text": IMAGE_REMOVED });
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut removed = 0;
        for item in items.iter_mut() {
            if let Some(obj) = item.as_object_mut() {
                if obj.remove("reasoning_content").is_some() {
                    removed += 1;
                }
                if obj.remove("reasoning_details").is_some() {
                    removed += 1;
                }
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
        let body = self.build_body(&req);
        let url = format!(
            "{}/chat/completions",
            req.api_base.trim().trim_end_matches('/')
        );
        let mut builder = self.http.post(req.api_base, &url);
        if let Some(key) = req.api_key {
            builder = builder.header("Authorization", format!("Bearer {}", key.expose_secret()));
        }

        let resp = send_json_request(builder, &body, &cancel).await?;

        if is_json_response(req.stream, &resp) {
            let val = read_json_value(resp, &cancel).await?;
            let parsed = self.parse_non_stream_json(val, req.model, req.keep_reasoning_items, body)?;
            if !parsed.reply_text.is_empty() {
                sink.on_delta(StreamDelta::Text(parsed.reply_text.clone()));
            }
            return Ok(parsed);
        }

        let mut model = req.model.to_string();
        let mut reply_text = String::new();
        let mut reasoning_text = String::new();
        let mut calls: BTreeMap<usize, PartialToolCall> = BTreeMap::new();
        let mut usage = Usage::default();
        let mut finish_reason: Option<String> = None;
        let mut refusal: Option<String> = None;
        let mut saw_done = false;

        read_sse_stream(resp, cancel, |ev| {
            let data = ev.data.trim();
            if data.is_empty() {
                return Ok(());
            }
            if data == "[DONE]" {
                saw_done = true;
                return Ok(());
            }
            let chunk: Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => return Ok(()),
            };
            if let Some(err_obj) = chunk.get("error") {
                let raw = err_obj.to_string();
                let (code, message) = parse_error_body(&chunk.to_string());
                return Err(ProviderError::Http {
                    status: 200,
                    code,
                    message,
                    raw_body: raw,
                    retry_after_s: None,
                });
            }
            if let Some(m) = chunk.get("model").and_then(Value::as_str) {
                model = m.to_string();
            }
            if let Some(u) = chunk.get("usage").filter(|v| !v.is_null()) {
                usage = Self::parse_usage(u);
            }
            if let Some(choice) = chunk.pointer("/choices/0") {
                if let Some(fr) = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    finish_reason = Some(fr.to_string());
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(r) = delta
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            delta
                                .get("reasoning")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                        })
                    {
                        reasoning_text.push_str(r);
                        sink.on_delta(StreamDelta::Reasoning(r.to_string()));
                    }
                    if let Some(c) = delta.get("content").and_then(Value::as_str)
                        && !c.is_empty() {
                            reply_text.push_str(c);
                            sink.on_delta(StreamDelta::Text(c.to_string()));
                        }
                    if let Some(rf) = delta.get("refusal").and_then(Value::as_str)
                        && !rf.is_empty() {
                            refusal.get_or_insert_with(String::new).push_str(rf);
                        }
                    if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
                        for (pos, tc) in tc_arr.iter().enumerate() {
                            let idx = tc
                                .get("index")
                                .and_then(Value::as_u64)
                                .map(|v| v as usize)
                                .unwrap_or(pos);
                            let entry = calls.entry(idx).or_default();
                            if let Some(id) = tc.get("id").and_then(Value::as_str)
                                && !id.is_empty() {
                                    entry.id = id.to_string();
                                }
                            if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str)
                            {
                                entry.name.push_str(name);
                            }
                            if let Some(args) =
                                tc.pointer("/function/arguments").and_then(Value::as_str)
                            {
                                entry.arguments.push_str(args);
                            }
                        }
                    }
                }
            }
            Ok(())
        })
        .await?;

        if !saw_done && finish_reason.is_none() {
            return Err(ProviderError::StreamInterrupted(
                "stream closed before [DONE] or finish_reason".into(),
            ));
        }

        let fr = finish_reason.as_deref().unwrap_or("stop");
        let mut assistant_obj = Map::new();
        assistant_obj.insert("role".into(), json!("assistant"));
        if !reply_text.is_empty() || calls.is_empty() {
            assistant_obj.insert("content".into(), json!(reply_text));
        } else {
            assistant_obj.insert("content".into(), Value::Null);
        }
        if req.keep_reasoning_items && !reasoning_text.is_empty() {
            assistant_obj.insert("reasoning_content".into(), json!(reasoning_text));
        }

        let mut tool_calls = Vec::new();
        if !calls.is_empty() {
            let mut tc_json = Vec::new();
            for (idx, tc) in calls {
                let id = if tc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id
                };
                let args = if tc.arguments.is_empty() {
                    "{}".to_string()
                } else {
                    tc.arguments
                };
                tc_json.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": args,
                    }
                }));
                let invalid_reason = if fr == "length" {
                    Some("response was cut off before tool call finished; not executed".into())
                } else {
                    None
                };
                tool_calls.push(ToolCallRequest {
                    call_id: id,
                    name: tc.name,
                    arguments_json: args,
                    invalid_reason,
                });
            }
            assistant_obj.insert("tool_calls".into(), Value::Array(tc_json));
        }

        let status_str = if fr == "length" {
            "incomplete".to_string()
        } else {
            "completed".to_string()
        };
        let refusal_out = if fr == "content_filter" {
            Some("content_filter".to_string())
        } else {
            refusal
        };
        let incomplete_reason = if fr == "length" {
            Some("length".to_string())
        } else {
            None
        };

        Ok(ProviderResponse {
            model,
            status: status_str,
            new_items: vec![Value::Object(assistant_obj)],
            tool_calls,
            reply_text,
            usage,
            refusal: refusal_out,
            incomplete_reason,
            cache_points: Vec::new(),
            sent_item_count: body
                .get("messages")
                .and_then(Value::as_array)
                .map(|a| a.len().saturating_sub(1))
                .unwrap_or(0),
            raw_request_body: body,
            raw_request_key: "messages",
        })
    }
}

fn should_send_reasoning(api_base: &str, model: &str, items: &[Value]) -> bool {
    let low_base = api_base.to_ascii_lowercase();
    let low_model = model.to_ascii_lowercase();
    low_base.contains("deepseek.com")
        || low_base.contains("moonshot.")
        || low_base.contains("bigmodel.cn")
        || low_base.contains("z.ai")
        || low_base.contains("openrouter.ai")
        || low_model.contains("deepseek-reasoner")
        || items
            .iter()
            .any(|i| i.get("reasoning_details").is_some())
}

fn apply_chat_effort(body: &mut Map<String, Value>, api_base: &str, model: &str, effort: &str) {
    let low_base = api_base.to_ascii_lowercase();
    let slug = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let off = matches!(effort, "none" | "off");

    // DeepSeek chat does not accept reasoning_effort; only reasoner / v3.2+ thinking models do.
    if low_base.contains("deepseek.com") || slug.starts_with("deepseek") {
        if slug == "deepseek-chat" {
            return;
        }
        if off {
            body.insert("thinking".into(), json!({ "type": "disabled" }));
        } else if slug == "deepseek-flash"
            || slug.contains("reasoner")
            || slug.starts_with("deepseek-v4")
        {
            body.insert("thinking".into(), json!({ "type": "enabled" }));
        }
        return;
    }

    if low_base.contains("openrouter.ai") {
        body.insert(
            "reasoning".into(),
            json!({ "effort": if off { "none" } else { effort } }),
        );
        return;
    }

    if !off
        && (slug.starts_with("o1")
            || slug.starts_with("o3")
            || slug.starts_with("o4")
            || slug.starts_with("gpt-5")
            || slug.starts_with("gpt-6")
            || slug.starts_with("gemini-"))
    {
        body.insert("reasoning_effort".into(), json!(effort));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::NullStreamSink;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn streams_text_and_tool_calls() {
        let server = MockServer::start().await;
        let sse_body = concat!(
            "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"content\":\"Checking \"},\"finish_reason\":null}]}\n\n",
            "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\"}}]},\"finish_reason\":null}]}\n\n",
            "data: {\"model\":\"deepseek-chat\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ls\\\",\\\"description\\\":\\\"List files\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":30,\"prompt_cache_hit_tokens\":80}}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&server)
            .await;

        let provider = OpenAiChatProvider::new();
        let items = vec![provider.make_user_message("list files", &[])];
        let req = ProviderRequest {
            model: "deepseek-chat",
            api_base: &format!("{}/v1", server.uri()),
            api_key: None,
            system_prompt: "sys",
            items: &items,
            tools: &[],
            stream: true,
            session_id: "s1",
            prompt_cache_key: true,
            reasoning_effort: Some("high"),
            max_output_tokens: None,
            parallel_tool_calls: true,
            keep_reasoning_items: true,
            request_ends: &[],
            request_extra: None,
            workdir: std::path::Path::new("."),
        };
        let resp = provider
            .send(req, &NullStreamSink, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(resp.reply_text, "Checking ");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].call_id, "call_1");
        assert_eq!(resp.tool_calls[0].name, "bash");
        assert_eq!(resp.usage.input_tokens, 120);
        assert_eq!(resp.usage.cached_tokens, 80);
    }

    #[test]
    fn pairs_missing_tool_calls() {
        let provider = OpenAiChatProvider::new();
        let mut items = vec![
            provider.make_user_message("hi", &[]),
            json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                ]
            }),
            provider.make_tool_result("c1", "ok"),
        ];
        assert_eq!(provider.open_tool_calls(&items), vec!["c2"]);
        assert_eq!(provider.pair_missing_tool_calls(&mut items, "interrupted"), 1);
        assert!(provider.open_tool_calls(&items).is_empty());
    }

    #[tokio::test]
    async fn empty_string_finish_reason_followed_by_premature_eof_returns_stream_interrupted() {
        let server = MockServer::start().await;
        // Compatible proxy quirk: sends `"finish_reason": ""` on intermediate chunks and drops
        // the TCP connection before `[DONE]` or a real non-empty finish_reason.
        let truncated_sse = concat!(
            "data: {\"model\":\"proxy-model\",\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"\"}]}\n\n",
            "data: {\"model\":\"proxy-model\",\"choices\":[{\"delta\":{\"content\":\" text\"},\"finish_reason\":\"\"}]}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(truncated_sse),
            )
            .mount(&server)
            .await;

        let provider = OpenAiChatProvider::new();
        let items = vec![provider.make_user_message("hello", &[])];
        let req = ProviderRequest {
            model: "proxy-model",
            api_base: &format!("{}/v1", server.uri()),
            api_key: None,
            system_prompt: "sys",
            items: &items,
            tools: &[],
            stream: true,
            session_id: "s-eof",
            prompt_cache_key: false,
            reasoning_effort: None,
            max_output_tokens: None,
            parallel_tool_calls: false,
            keep_reasoning_items: false,
            request_ends: &[],
            request_extra: None,
            workdir: std::path::Path::new("."),
        };
        let err = provider
            .send(req, &NullStreamSink, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(
            matches!(err, ProviderError::StreamInterrupted(_)),
            "expected StreamInterrupted, got {err:?}"
        );
    }

    #[tokio::test]
    async fn mid_stream_error_with_null_code_uses_type_for_retryable_classification() {
        let server = MockServer::start().await;
        let sse_error = concat!(
            "data: {\"model\":\"gpt-4.1\",\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"error\":{\"code\":null,\"type\":\"server_error\",\"message\":\"upstream overloaded\"}}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_error),
            )
            .mount(&server)
            .await;

        let provider = OpenAiChatProvider::new();
        let items = vec![provider.make_user_message("hello", &[])];
        let req = ProviderRequest {
            model: "gpt-4.1",
            api_base: &format!("{}/v1", server.uri()),
            api_key: None,
            system_prompt: "sys",
            items: &items,
            tools: &[],
            stream: true,
            session_id: "s-err",
            prompt_cache_key: false,
            reasoning_effort: None,
            max_output_tokens: None,
            parallel_tool_calls: false,
            keep_reasoning_items: false,
            request_ends: &[],
            request_extra: None,
            workdir: std::path::Path::new("."),
        };
        let err = provider
            .send(req, &NullStreamSink, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                ProviderError::Http {
                    status: 200,
                    code: Some(ref c),
                    ..
                } if c == "server_error"
            ),
            "expected Http(200, code=server_error) when code is null and type is server_error, got {err:?}"
        );
        assert_eq!(err.category(), crate::error::ErrorCategory::RetryableHttp);
        assert!(err.is_retryable());
    }
}
