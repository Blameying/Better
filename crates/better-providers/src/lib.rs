//! Multi-provider API layer for Better.
//!
//! Supports three native wire formats:
//! - `openai-chat`: OpenAI-compatible Chat Completions (DeepSeek, Gemini, Kimi, GLM, Qwen, OpenRouter, Ollama, etc.)
//! - `openai-responses`: OpenAI Responses API (SSE streaming, prompt_cache_key, encrypted reasoning continuity)
//! - `anthropic`: Anthropic Messages API (adaptive thinking, 4-breakpoint prompt caching)

pub mod anthropic;
pub mod convert;
pub mod error;
pub mod models;
pub mod openai_chat;
pub mod openai_resp;
pub mod retry;
pub mod sse;
pub mod traits;

pub use anthropic::AnthropicProvider;
pub use convert::convert_transcript;
pub use error::{ErrorCategory, ProviderError};
pub use models::{ModelEntry, ModelsFetchError, fetch_models};
pub use openai_chat::OpenAiChatProvider;
pub use openai_resp::OpenAiResponsesProvider;
pub use retry::{RetryPolicy, execute_with_retry};
pub use traits::{
    NullStreamSink, Provider, ProviderKind, ProviderRequest, ProviderResponse,
    SharedProviderFactory, StreamDelta, StreamSink, ToolCallRequest, ToolSpec, Usage,
    create_provider, default_shared_provider_factory,
};
