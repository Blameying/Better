use regex::Regex;
use std::sync::OnceLock;
use thiserror::Error;

/// Semantic category used by the runtime state machine to decide recovery vs retry vs abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCategory {
    RetryableHttp,
    RateLimited,
    Network,
    StreamInterrupted,
    RejectsTranscriptEdit,
    UnpairedToolCall,
    InvalidImage,
    InvalidReasoning,
    ContextFull,
    Authentication,
    QuotaExceeded,
    NonRetryable,
    Cancelled,
}

#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("request cancelled")]
    Cancelled,

    #[error("missing credentials: {0}")]
    MissingCredentials(String),

    #[error("HTTP {status}: {message}")]
    Http {
        status: u16,
        code: Option<String>,
        message: String,
        raw_body: String,
        retry_after_s: Option<f64>,
    },

    #[error("network error: {0}")]
    Network(String),

    #[error("stream interrupted: {0}")]
    StreamInterrupted(String),

    #[error("invalid response payload: {0}")]
    InvalidResponse(String),
}

impl ProviderError {
    pub fn retry_after_s(&self) -> Option<f64> {
        match self {
            Self::Http { retry_after_s, .. } => *retry_after_s,
            _ => None,
        }
    }

    pub fn raw_detail(&self) -> String {
        match self {
            Self::Http {
                message, raw_body, ..
            } => {
                if !message.is_empty() {
                    message.clone()
                } else {
                    raw_body.chars().take(1200).collect()
                }
            }
            other => other.to_string(),
        }
    }

    pub fn category(&self) -> ErrorCategory {
        match self {
            Self::Cancelled => ErrorCategory::Cancelled,
            Self::MissingCredentials(_) => ErrorCategory::Authentication,
            Self::Network(_) => ErrorCategory::Network,
            Self::StreamInterrupted(_) => ErrorCategory::StreamInterrupted,
            Self::InvalidResponse(_) => ErrorCategory::StreamInterrupted,
            Self::Http {
                status,
                code,
                message,
                raw_body,
                ..
            } => classify_http(*status, code.as_deref(), message, raw_body),
        }
    }

    pub fn is_retryable(&self) -> bool {
        matches!(
            self.category(),
            ErrorCategory::RetryableHttp
                | ErrorCategory::RateLimited
                | ErrorCategory::Network
                | ErrorCategory::StreamInterrupted
        )
    }

    pub fn rejects_transcript_edit(&self) -> bool {
        matches!(
            self.category(),
            ErrorCategory::RejectsTranscriptEdit | ErrorCategory::UnpairedToolCall
        )
    }
}

fn classify_http(status: u16, code: Option<&str>, message: &str, raw_body: &str) -> ErrorCategory {
    let combined = format!("{message} {raw_body}");
    let code_low = code.unwrap_or("").to_ascii_lowercase();

    if status == 401 || status == 403 || code_low == "invalid_api_key" || code_low == "authentication_error" {
        return ErrorCategory::Authentication;
    }
    if status == 402
        || matches!(
            code_low.as_str(),
            "insufficient_quota"
                | "quota_exceeded"
                | "usage_limit_reached"
                | "billing_hard_limit_reached"
        )
    {
        return ErrorCategory::QuotaExceeded;
    }
    if status == 429 || code_low == "rate_limit_exceeded" || code_low == "rate_limit_error" {
        return ErrorCategory::RateLimited;
    }
    if status == 408
        || status == 409
        || status >= 500
        || matches!(
            code_low.as_str(),
            "overloaded_error"
                | "api_error"
                | "server_error"
                | "internal_error"
                | "service_unavailable"
                | "timeout"
        )
    {
        return ErrorCategory::RetryableHttp;
    }

    if code_low == "context_length_exceeded" || context_overflow_re().is_match(&combined) {
        return ErrorCategory::ContextFull;
    }
    if status == 400 && unpaired_re().is_match(&combined) {
        return ErrorCategory::UnpairedToolCall;
    }
    if (status == 400 || status == 422) && image_error_re().is_match(&combined) {
        return ErrorCategory::InvalidImage;
    }
    if status == 400 && param_error_re().is_match(&combined) {
        return ErrorCategory::NonRetryable;
    }
    if status == 400 && reasoning_error_re().is_match(message) {
        return ErrorCategory::InvalidReasoning;
    }
    if status == 400 || status == 422 {
        return ErrorCategory::RejectsTranscriptEdit;
    }

    ErrorCategory::NonRetryable
}

fn param_error_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(\breasoning_effort\b|reasoning\.effort|\breasoning\b.*not supported|\beffort\b.*(invalid|unsupported)|\bmodel_not_found\b|unknown model|invalid.*max_tokens|unsupported parameter)")
            .expect("valid regex")
    })
}

fn unpaired_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(`tool_use` ids were found without `tool_result`|No tool output found for function call|must be followed by tool messages|not the same number of function calls and responses|tool_call_id.*not found)",
        )
        .expect("valid regex")
    })
}

fn context_overflow_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(context (length|window)|maximum context|prompt is too long|input token count.*exceeds|tokens.*exceeds.*limit)")
            .expect("valid regex")
    })
}

fn image_error_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(invalid_image|invalid image|input_image.*error|image data.*(invalid|decode))")
            .expect("valid regex")
    })
}

fn reasoning_error_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(reasoning_content|reasoning_details|\breasoning\s+(item|block|signature)|invalid\s+reasoning\b|missing\s+reasoning\b|encrypted_content|thinking.*signature|invalid.*thought)")
            .expect("valid regex")
    })
}

/// Extract a human-readable error message and optional error code from an HTTP error body.
pub fn parse_error_body(body: &str) -> (Option<String>, String) {
    fn non_empty_str<'a>(obj: &'a serde_json::Value, key: &str) -> Option<&'a str> {
        obj.get(key)
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
    }
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
        let err_obj = val.get("error").unwrap_or(&val);
        let code = non_empty_str(err_obj, "code")
            .or_else(|| non_empty_str(err_obj, "type"))
            .map(ToString::to_string);
        let msg = non_empty_str(err_obj, "message")
            .or_else(|| non_empty_str(err_obj, "detail"))
            .or_else(|| non_empty_str(&val, "message"))
            .map(ToString::to_string)
            .unwrap_or_else(|| body.chars().take(400).collect());
        return (code, msg);
    }
    (None, body.chars().take(400).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_mid_stream_transient_errors_and_reasoning_effort_precedence() {
        let overloaded = ProviderError::Http {
            status: 200,
            code: Some("overloaded_error".into()),
            message: "Overloaded".into(),
            raw_body: String::new(),
            retry_after_s: None,
        };
        assert_eq!(overloaded.category(), ErrorCategory::RetryableHttp);

        let param_err = ProviderError::Http {
            status: 400,
            code: Some("invalid_request_error".into()),
            message: "Unsupported parameter: 'reasoning_effort' is not supported with this model"
                .into(),
            raw_body: String::new(),
            retry_after_s: None,
        };
        assert_eq!(param_err.category(), ErrorCategory::NonRetryable);

        // OpenAI canonical payload with explicit `"code": null` must fall back to `"type"`.
        let (code, msg) = parse_error_body(
            r#"{"error":{"message":"internal failure","type":"server_error","param":null,"code":null}}"#,
        );
        assert_eq!(code.as_deref(), Some("server_error"));
        assert_eq!(msg, "internal failure");
        let sse_server_err = ProviderError::Http {
            status: 200,
            code,
            message: msg,
            raw_body: String::new(),
            retry_after_s: None,
        };
        assert_eq!(sse_server_err.category(), ErrorCategory::RetryableHttp);

        // OpenAI Responses unsupported `reasoning` param 400 with `"type":"invalid_request_error"`
        // in `raw_body` must NOT match `reasoning_error_re` and strip transcript reasoning.
        let resp_param = ProviderError::Http {
            status: 400,
            code: Some("invalid_request_error".into()),
            message: "The 'reasoning' parameter is not supported for this model".into(),
            raw_body: r#"{"error":{"message":"The 'reasoning' parameter is not supported for this model","type":"invalid_request_error","param":"reasoning","code":null}}"#.into(),
            retry_after_s: None,
        };
        assert_eq!(resp_param.category(), ErrorCategory::NonRetryable);
    }
}
