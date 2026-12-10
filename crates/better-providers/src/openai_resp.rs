use async_trait::async_trait;
use better_protocol::ImageAttachment;
use secrecy::ExposeSecret;
use serde_json::{Map, Value, json};
use std::collections::HashSet;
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

/// OpenAI Responses API adapter (`/v1/responses`) with `store: false`, encrypted reasoning
/// continuity, `prompt_cache_key`, and SSE streaming.
pub struct OpenAiResponsesProvider {
    http: HttpClients,
}

impl Default for OpenAiResponsesProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiResponsesProvider {
    pub fn new() -> Self {
        Self {
            http: HttpClients::new(),
        }
    }

    fn sendable(items: &[Value]) -> Vec<Value> {
        items
            .iter()
            .filter(|it| {
                !(it.get("type").and_then(Value::as_str) == Some("reasoning")
                    && it
                        .get("encrypted_content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .is_empty())
            })
            .map(|it| {
                let kind = it.get("type").and_then(Value::as_str).unwrap_or("");
                if matches!(kind, "message" | "reasoning" | "function_call") && it.get("id").is_some()
                    && let Some(obj) = it.as_object() {
                        let mut clean = obj.clone();
                        clean.remove("id");
                        return Value::Object(clean);
                    }
                it.clone()
            })
            .collect()
    }

    fn build_body(&self, req: &ProviderRequest<'_>) -> Value {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();

        let mut body = Map::new();
        body.insert("model".into(), json!(req.model));
        body.insert("instructions".into(), json!(req.system_prompt));
        body.insert("input".into(), Value::Array(Self::sendable(req.items)));
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
            body.insert("parallel_tool_calls".into(), json!(req.parallel_tool_calls));
        }
        body.insert("store".into(), json!(false));
        body.insert(
            "include".into(),
            json!(["reasoning.encrypted_content"]),
        );
        body.insert("stream".into(), json!(req.stream));

        if let Some(effort) = req.reasoning_effort
            && !matches!(effort, "none" | "off") {
                body.insert("reasoning".into(), json!({ "effort": effort }));
            }
        if req.prompt_cache_key && !req.session_id.is_empty() {
            body.insert("prompt_cache_key".into(), json!(req.session_id));
        }
        if let Some(max_toks) = req.max_output_tokens {
            body.insert("max_output_tokens".into(), json!(max_toks));
        }
        if let Some(extra) = req.request_extra {
            for (k, v) in extra {
                body.insert(k.clone(), v.clone());
            }
        }
        Value::Object(body)
    }

    fn parse_usage(u: &Value) -> Usage {
        Usage {
            input_tokens: u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
            cached_tokens: u
                .pointer("/input_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            cache_write_tokens: u
                .pointer("/input_tokens_details/cache_write_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            output_tokens: u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
            reasoning_tokens: u
                .pointer("/output_tokens_details/reasoning_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        }
    }

    fn digest_response(
        &self,
        resp: &Value,
        req_model: &str,
        keep_reasoning: bool,
        raw_req: Value,
    ) -> ProviderResponse {
        let model = resp
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(req_model)
            .to_string();
        let status = resp
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("completed")
            .to_string();
        let usage = resp.get("usage").map(Self::parse_usage).unwrap_or_default();
        let incomplete_reason = resp
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .map(ToString::to_string);

        let mut new_items = Vec::new();
        let mut tool_calls = Vec::new();
        let mut reply_parts = Vec::new();
        let mut refusal = None;

        if let Some(outputs) = resp.get("output").and_then(Value::as_array) {
            for item in outputs {
                let kind = item.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "reasoning" && !keep_reasoning {
                    continue;
                }
                new_items.push(item.clone());

                match kind {
                    "message" => {
                        if let Some(content) = item.get("content").and_then(Value::as_array) {
                            for part in content {
                                match part.get("type").and_then(Value::as_str) {
                                    Some("output_text") | Some("text") => {
                                        if let Some(t) = part.get("text").and_then(Value::as_str) {
                                            reply_parts.push(t.to_string());
                                        }
                                    }
                                    Some("refusal") => {
                                        refusal = Some(
                                            part.get("refusal")
                                                .and_then(Value::as_str)
                                                .unwrap_or("refusal")
                                                .to_string(),
                                        );
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    "function_call" => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("call_0")
                            .to_string();
                        let name = item
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let arguments_json = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}")
                            .to_string();
                        let invalid_reason = if status == "incomplete" {
                            Some("response incomplete before tool call finished".into())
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
                    _ => {}
                }
            }
        }

        ProviderResponse {
            model,
            status,
            new_items,
            tool_calls,
            reply_text: reply_parts.join(""),
            usage,
            refusal,
            incomplete_reason,
            cache_points: Vec::new(),
            sent_item_count: raw_req
                .get("input")
                .and_then(Value::as_array)
                .map(Vec::len)
                .unwrap_or(0),
            raw_request_body: raw_req,
            raw_request_key: "input",
        }
    }
}

#[async_trait]
impl Provider for OpenAiResponsesProvider {
    fn kind(&self) -> ProviderKind {
        ProviderKind::OpenAiResponses
    }

    fn image_part_hint(&self) -> &'static str {
        "an input_image part"
    }

    fn make_user_message(&self, text: &str, images: &[ImageAttachment]) -> Value {
        let mut content = Vec::with_capacity(images.len() + 1);
        content.push(json!({ "type": "input_text", "text": text }));
        for img in images {
            content.push(json!({
                "type": "input_image",
                "image_url": format!("data:{};base64,{}", img.media_type, img.base64_data),
                "detail": "auto",
            }));
        }
        json!({
            "type": "message",
            "role": "user",
            "content": content,
        })
    }

    fn make_note_message(&self, text: &str) -> Value {
        json!({
            "type": "message",
            "role": "developer",
            "content": [{ "type": "input_text", "text": text }],
        })
    }

    fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
        json!({
            "type": "function_call_output",
            "call_id": call_id,
            "output": output,
        })
    }

    fn open_tool_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: HashSet<&str> = items
            .iter()
            .filter(|it| it.get("type").and_then(Value::as_str) == Some("function_call_output"))
            .filter_map(|it| it.get("call_id").and_then(Value::as_str))
            .collect();

        items
            .iter()
            .filter(|it| it.get("type").and_then(Value::as_str) == Some("function_call"))
            .filter_map(|it| it.get("call_id").and_then(Value::as_str))
            .filter(|id| !answered.contains(id))
            .map(ToString::to_string)
            .collect()
    }

    fn pair_missing_tool_calls(&self, items: &mut Vec<Value>, error_text: &str) -> usize {
        let open = self.open_tool_calls(items);
        let count = open.len();
        for id in open {
            items.push(self.make_tool_result(&id, error_text));
        }
        count
    }

    fn strip_images(&self, items: &mut [Value]) -> usize {
        let mut removed = 0;
        for item in items.iter_mut() {
            if let Some(parts) = item.get_mut("content").and_then(Value::as_array_mut) {
                for part in parts.iter_mut() {
                    if part.get("type").and_then(Value::as_str) == Some("input_image") {
                        *part = json!({ "type": "input_text", "text": IMAGE_REMOVED });
                        removed += 1;
                    }
                }
            }
        }
        removed
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let before = items.len();
        items.retain(|it| it.get("type").and_then(Value::as_str) != Some("reasoning"));
        before - items.len()
    }

    async fn send(
        &self,
        req: ProviderRequest<'_>,
        sink: &dyn StreamSink,
        cancel: CancellationToken,
    ) -> Result<ProviderResponse, ProviderError> {
        let body = self.build_body(&req);
        let url = format!("{}/responses", req.api_base.trim().trim_end_matches('/'));
        let mut builder = self.http.post(req.api_base, &url);
        if let Some(key) = req.api_key {
            builder = builder.header("Authorization", format!("Bearer {}", key.expose_secret()));
        }
        if req.prompt_cache_key && !req.session_id.is_empty() {
            builder = builder.header("session_id", req.session_id);
        }

        let resp = send_json_request(builder, &body, &cancel).await?;

        if is_json_response(req.stream, &resp) {
            let val = read_json_value(resp, &cancel).await?;
            let parsed = self.digest_response(&val, req.model, req.keep_reasoning_items, body);
            if !parsed.reply_text.is_empty() {
                sink.on_delta(StreamDelta::Text(parsed.reply_text.clone()));
            }
            return Ok(parsed);
        }

        let mut final_response: Option<Value> = None;

        read_sse_stream(resp, cancel, |ev| {
            let data = ev.data.trim();
            if data.is_empty() || data == "[DONE]" {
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
                "response.output_text.delta" => {
                    if let Some(d) = payload.get("delta").and_then(Value::as_str)
                        && !d.is_empty() {
                            sink.on_delta(StreamDelta::Text(d.to_string()));
                        }
                }
                "response.reasoning_summary_text.delta" => {
                    if let Some(d) = payload.get("delta").and_then(Value::as_str)
                        && !d.is_empty() {
                            sink.on_delta(StreamDelta::Reasoning(d.to_string()));
                        }
                }
                "response.completed" | "response.incomplete" => {
                    if let Some(r) = payload.get("response") {
                        final_response = Some(r.clone());
                    }
                }
                "response.failed" | "error" => {
                    let err_val = payload
                        .pointer("/response/error")
                        .or_else(|| payload.get("error"))
                        .unwrap_or(&payload);
                    let raw = err_val.to_string();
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

        let final_val = final_response.ok_or_else(|| {
            ProviderError::StreamInterrupted("responses stream ended without response.completed".into())
        })?;
        Ok(self.digest_response(&final_val, req.model, req.keep_reasoning_items, body))
    }
}
