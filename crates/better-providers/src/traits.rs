use async_trait::async_trait;
use better_protocol::ImageAttachment;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

use crate::{AnthropicProvider, OpenAiChatProvider, OpenAiResponsesProvider, ProviderError};

/// Supported wire protocols.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProviderKind {
    #[serde(rename = "openai-chat")]
    OpenAiChat,
    #[serde(rename = "openai-responses")]
    OpenAiResponses,
    #[serde(rename = "anthropic")]
    Anthropic,
}

impl ProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiChat => "openai-chat",
            Self::OpenAiResponses => "openai-responses",
            Self::Anthropic => "anthropic",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai-chat" | "chat" | "deepseek" => Some(Self::OpenAiChat),
            "openai-responses" | "responses" | "openai" => Some(Self::OpenAiResponses),
            "anthropic" | "claude" => Some(Self::Anthropic),
            _ => None,
        }
    }

    pub fn default_api_base(self) -> &'static str {
        match self {
            Self::OpenAiChat => "https://api.deepseek.com/v1",
            Self::OpenAiResponses => "https://api.openai.com/v1",
            Self::Anthropic => "https://api.anthropic.com",
        }
    }

    pub fn default_api_key_env(self) -> &'static str {
        match self {
            Self::OpenAiChat => "DEEPSEEK_API_KEY",
            Self::OpenAiResponses => "OPENAI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
        }
    }
}

/// Tool schema sent to the model (FreeHand ships exactly one tool: `bash`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Normalized tool call emitted by a model turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub invalid_reason: Option<String>,
}

/// Normalized token accounting returned by any provider.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
}

/// Streamed incremental output delivered to the runtime.
#[derive(Debug, Clone)]
pub enum StreamDelta {
    Text(String),
    Reasoning(String),
}

/// Sink implemented by the runtime to relay streaming chunks to protocol events.
pub trait StreamSink: Send + Sync {
    fn on_delta(&self, delta: StreamDelta);
}

/// No-op stream sink useful in tests and compaction summaries.
pub struct NullStreamSink;
impl StreamSink for NullStreamSink {
    fn on_delta(&self, _delta: StreamDelta) {}
}

/// Parameters for a single model turn.
pub struct ProviderRequest<'a> {
    pub model: &'a str,
    pub api_base: &'a str,
    pub api_key: Option<&'a SecretString>,
    pub system_prompt: &'a str,
    pub items: &'a [Value],
    pub tools: &'a [ToolSpec],
    pub stream: bool,
    pub session_id: &'a str,
    pub prompt_cache_key: bool,
    pub reasoning_effort: Option<&'a str>,
    pub max_output_tokens: Option<u64>,
    pub parallel_tool_calls: bool,
    pub keep_reasoning_items: bool,
    pub request_ends: &'a [usize],
    pub request_extra: Option<&'a HashMap<String, Value>>,
    pub workdir: &'a Path,
}

/// Normalized response from a single model call.
#[derive(Debug, Clone)]
pub struct ProviderResponse {
    pub model: String,
    pub status: String,
    pub new_items: Vec<Value>,
    pub tool_calls: Vec<ToolCallRequest>,
    pub reply_text: String,
    pub usage: Usage,
    pub refusal: Option<String>,
    pub incomplete_reason: Option<String>,
    pub cache_points: Vec<usize>,
    pub sent_item_count: usize,
    pub raw_request_body: Value,
    pub raw_request_key: &'static str,
}

/// Wire-protocol adapter trait.
#[async_trait]
pub trait Provider: Send + Sync {
    fn kind(&self) -> ProviderKind;

    /// Phrase interpolated into `{image_part}` inside `prompt.md`.
    fn image_part_hint(&self) -> &'static str;

    /// Construct a native user message item.
    fn make_user_message(&self, text: &str, images: &[ImageAttachment]) -> Value;

    /// Construct a native harness note (status line, edit notice, revert notice).
    fn make_note_message(&self, text: &str) -> Value;

    /// Construct a native tool-result item paired with `call_id`.
    fn make_tool_result(&self, call_id: &str, output: &str) -> Value;

    /// Return all tool `call_id`s currently missing a corresponding tool result.
    fn open_tool_calls(&self, items: &[Value]) -> Vec<String>;

    /// Insert synthetic error results for unpaired tool calls (e.g., after crash/cancel).
    fn pair_missing_tool_calls(&self, items: &mut Vec<Value>, error_text: &str) -> usize;

    /// Replace invalid image parts in-place with a placeholder text notice.
    fn strip_images(&self, items: &mut [Value]) -> usize;

    /// Remove provider-bound reasoning/thinking blocks in-place.
    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize;

    /// Execute one model API call.
    async fn send(
        &self,
        req: ProviderRequest<'_>,
        sink: &dyn StreamSink,
        cancel: CancellationToken,
    ) -> Result<ProviderResponse, ProviderError>;
}

/// Construct the concrete provider implementation for a given `ProviderKind`.
pub fn create_provider(kind: ProviderKind) -> Box<dyn Provider> {
    match kind {
        ProviderKind::OpenAiChat => Box::new(OpenAiChatProvider::new()),
        ProviderKind::OpenAiResponses => Box::new(OpenAiResponsesProvider::new()),
        ProviderKind::Anthropic => Box::new(AnthropicProvider::new()),
    }
}

/// Shared factory returning a pooled `Arc<dyn Provider>` per `ProviderKind`.
/// Enables parallel subagents to reuse underlying HTTP connection pools while allowing
/// deterministic mock injection in tests.
pub type SharedProviderFactory = Arc<dyn Fn(ProviderKind) -> Arc<dyn Provider> + Send + Sync>;

/// Default pooled provider factory caching one `Arc<dyn Provider>` per `ProviderKind`.
pub fn default_shared_provider_factory() -> SharedProviderFactory {
    let cache: Arc<Mutex<HashMap<ProviderKind, Arc<dyn Provider>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    Arc::new(move |kind| {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(kind)
            .or_insert_with(|| Arc::from(create_provider(kind)))
            .clone()
    })
}
