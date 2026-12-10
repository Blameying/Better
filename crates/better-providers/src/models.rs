use secrecy::{ExposeSecret, SecretString};
use serde_json::Value;
use std::collections::HashSet;
use std::time::Duration;

use crate::sse::is_loopback;
use crate::traits::ProviderKind;

/// A model entry discovered live from a provider's `/models` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    pub display_name: Option<String>,
    pub context_window: Option<u64>,
}

/// Failure modes when probing a provider's `/models` endpoint during setup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelsFetchError {
    /// Endpoint explicitly rejected credentials (HTTP 401 or 403).
    AuthFailed { status: u16, message: String },
    /// Endpoint does not expose `/models`, timed out, or returned a non-auth error.
    Unavailable(String),
}

impl std::fmt::Display for ModelsFetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AuthFailed { status, message } => {
                if message.is_empty() {
                    write!(f, "authentication failed (HTTP {status})")
                } else {
                    write!(f, "authentication failed (HTTP {status}): {message}")
                }
            }
            Self::Unavailable(msg) => write!(f, "{msg}"),
        }
    }
}

/// Connect to a provider's `/models` endpoint to validate credentials and retrieve
/// the actual list of available models.
pub async fn fetch_models(
    provider: ProviderKind,
    api_base: &str,
    api_key: Option<&SecretString>,
) -> Result<Vec<ModelEntry>, ModelsFetchError> {
    const MAX_MODELS_BODY_BYTES: usize = 4 * 1024 * 1024;
    let base = api_base.trim().trim_end_matches('/');
    let url = match provider {
        ProviderKind::Anthropic => {
            if base.ends_with("/v1") {
                format!("{base}/models")
            } else {
                format!("{base}/v1/models")
            }
        }
        ProviderKind::OpenAiChat | ProviderKind::OpenAiResponses => {
            format!("{base}/models")
        }
    };

    let mut cb = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(12))
        .redirect(reqwest::redirect::Policy::none());
    if is_loopback(api_base) {
        cb = cb.no_proxy();
    }
    let client = cb
        .build()
        .map_err(|e| ModelsFetchError::Unavailable(format!("http client init failed: {e}")))?;

    let mut req = client
        .get(&url)
        .header("Accept", "application/json");

    match provider {
        ProviderKind::Anthropic => {
            req = req.header("anthropic-version", "2023-06-01");
            if let Some(k) = api_key {
                req = req.header("x-api-key", k.expose_secret());
            }
        }
        ProviderKind::OpenAiChat | ProviderKind::OpenAiResponses => {
            if let Some(k) = api_key {
                req = req.bearer_auth(k.expose_secret());
            }
        }
    }

    let mut resp = req
        .send()
        .await
        .map_err(|e| ModelsFetchError::Unavailable(format!("connection failed: {e}")))?;

    let status_code = resp.status();
    let status = status_code.as_u16();
    if status_code.is_redirection() {
        return Err(ModelsFetchError::Unavailable(
            crate::sse::format_redirect_message(status_code, resp.headers()),
        ));
    }

    if !status_code.is_success() {
        // Cap error body reads to 64 KiB so oversized 401/403 HTML/JSON responses are still
        // classified accurately instead of failing as a body-size overflow.
        const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
        let mut raw_err = Vec::new();
        while let Ok(Some(chunk)) = resp.chunk().await {
            let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(raw_err.len());
            if remaining == 0 {
                break;
            }
            let take = chunk.len().min(remaining);
            raw_err.extend_from_slice(&chunk[..take]);
            if raw_err.len() >= MAX_ERROR_BODY_BYTES {
                break;
            }
        }
        let body_text = String::from_utf8_lossy(&raw_err).into_owned();
        if status == 401 || status == 403 {
            let (_, msg) = crate::error::parse_error_body(&body_text);
            return Err(ModelsFetchError::AuthFailed {
                status,
                message: msg.chars().take(160).collect(),
            });
        }
        let (_, msg) = crate::error::parse_error_body(&body_text);
        let msg: String = msg.trim().chars().take(160).collect();
        return Err(ModelsFetchError::Unavailable(format!(
            "HTTP {status}{}",
            if msg.is_empty() {
                String::new()
            } else {
                format!(": {msg}")
            }
        )));
    }

    if resp
        .content_length()
        .is_some_and(|len| len > MAX_MODELS_BODY_BYTES as u64)
    {
        return Err(ModelsFetchError::Unavailable(format!(
            "models response exceeded {} bytes limit",
            MAX_MODELS_BODY_BYTES
        )));
    }
    let mut raw_body = Vec::new();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| ModelsFetchError::Unavailable(format!("failed to read response: {e}")))?
    {
        if raw_body.len().saturating_add(chunk.len()) > MAX_MODELS_BODY_BYTES {
            return Err(ModelsFetchError::Unavailable(format!(
                "models response exceeded {} bytes limit",
                MAX_MODELS_BODY_BYTES
            )));
        }
        raw_body.extend_from_slice(&chunk);
    }
    let body_text = String::from_utf8_lossy(&raw_body).into_owned();

    let val: Value = serde_json::from_str(&body_text)
        .map_err(|e| ModelsFetchError::Unavailable(format!("invalid JSON from /models: {e}")))?;

    Ok(parse_models_payload(&val))
}

fn parse_models_payload(val: &Value) -> Vec<ModelEntry> {
    let arr = val
        .get("data")
        .and_then(|v| v.as_array())
        .or_else(|| val.get("models").and_then(|v| v.as_array()))
        .or_else(|| val.as_array());

    let Some(items) = arr else {
        return Vec::new();
    };

    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item
            .get("id")
            .or_else(|| item.get("name"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        if !seen.insert(id.to_string()) {
            continue;
        }
        let display_name = item
            .get("display_name")
            .or_else(|| item.get("name"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != id)
            .map(ToString::to_string);
        let context_window = item
            .get("context_window")
            .or_else(|| item.get("context_length"))
            .or_else(|| item.get("max_context_length"))
            .and_then(|v| v.as_u64())
            .filter(|&w| w > 0);
        out.push(ModelEntry {
            id: id.to_string(),
            display_name,
            context_window,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn fetches_openai_compatible_models_and_context_window() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "object": "list",
                "data": [
                    { "id": "deepseek-flash", "name": "DeepSeek-V4.1-Flash", "context_window": 1048576 },
                    { "id": "deepseek-v4-pro", "name": "DeepSeek-V4-Pro", "context_window": 1048576 }
                ]
            })))
            .mount(&server)
            .await;

        let key = SecretString::from("sk-test".to_string());
        let models = fetch_models(
            ProviderKind::OpenAiChat,
            &format!("{}/v1", server.uri()),
            Some(&key),
        )
        .await
        .unwrap();

        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "deepseek-flash");
        assert_eq!(models[0].display_name.as_deref(), Some("DeepSeek-V4.1-Flash"));
        assert_eq!(models[0].context_window, Some(1_048_576));
    }

    #[tokio::test]
    async fn fetches_anthropic_models_and_reports_auth_failure() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("x-api-key", "bad-key"))
            .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
                "error": { "message": "invalid x-api-key" }
            })))
            .mount(&server)
            .await;

        let key = SecretString::from("bad-key".to_string());
        let err = fetch_models(ProviderKind::Anthropic, &server.uri(), Some(&key))
            .await
            .unwrap_err();
        assert!(matches!(
            err,
            ModelsFetchError::AuthFailed { status: 401, .. }
        ));
    }
}
