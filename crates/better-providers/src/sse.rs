use bytes::Bytes;
use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use crate::ProviderError;
use crate::error::parse_error_body;

pub(crate) const IMAGE_REMOVED: &str =
    "[harness] an attached image was removed because the API rejected it as invalid image data";

/// Parsed Server-Sent Event frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental SSE parser operating over arbitrary byte chunks.
#[derive(Default)]
pub struct SseParser {
    buf: Vec<u8>,
    current_event: Option<String>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn push(&mut self, chunk: &[u8]) -> Vec<SseEvent> {
        self.buf.extend_from_slice(chunk);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line = self.buf.drain(..=pos).collect::<Vec<u8>>();
            if line.ends_with(b"\n") {
                line.pop();
            }
            if line.ends_with(b"\r") {
                line.pop();
            }
            let text = String::from_utf8_lossy(&line);
            if text.is_empty() {
                if !self.data_lines.is_empty() {
                    out.push(SseEvent {
                        event: self.current_event.take(),
                        data: self.data_lines.join("\n"),
                    });
                    self.data_lines.clear();
                } else {
                    self.current_event = None;
                }
            } else if text.starts_with(':') {
                // SSE comment / keepalive
            } else if let Some(rest) = text.strip_prefix("event:") {
                self.current_event = Some(rest.trim().to_string());
            } else if let Some(rest) = text.strip_prefix("data:") {
                self.data_lines.push(rest.trim_start().to_string());
            }
        }
        out
    }

    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.buf.is_empty() {
            let line = String::from_utf8_lossy(&self.buf).trim_end_matches('\r').to_string();
            self.buf.clear();
            if let Some(rest) = line.strip_prefix("data:") {
                self.data_lines.push(rest.trim_start().to_string());
            }
        }
        if !self.data_lines.is_empty() {
            let ev = SseEvent {
                event: self.current_event.take(),
                data: self.data_lines.join("\n"),
            };
            self.data_lines.clear();
            return Some(ev);
        }
        None
    }
}

const SSE_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(180);

/// Drive a `reqwest::Response` byte stream through `SseParser` with cooperative cancellation
/// and a per-chunk idle timeout so half-open TCP sockets never hang indefinitely.
pub async fn read_sse_stream<F>(
    resp: reqwest::Response,
    cancel: CancellationToken,
    mut on_event: F,
) -> Result<(), ProviderError>
where
    F: FnMut(SseEvent) -> Result<(), ProviderError>,
{
    let mut stream = resp.bytes_stream();
    let mut parser = SseParser::default();

    loop {
        let next: Option<Result<Bytes, reqwest::Error>> = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
            _ = tokio::time::sleep(SSE_IDLE_TIMEOUT) => {
                return Err(ProviderError::StreamInterrupted(
                    format!("SSE stream idle for {}s", SSE_IDLE_TIMEOUT.as_secs()),
                ));
            }
            item = stream.next() => item,
        };

        match next {
            Some(Ok(chunk)) => {
                for ev in parser.push(&chunk) {
                    on_event(ev)?;
                }
            }
            Some(Err(err)) => {
                return Err(ProviderError::StreamInterrupted(err.to_string()));
            }
            None => {
                if let Some(ev) = parser.finish() {
                    on_event(ev)?;
                }
                return Ok(());
            }
        }
    }
}

/// Extract HTTP `Retry-After` seconds if present.
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<f64> {
    let val = headers.get(reqwest::header::RETRY_AFTER)?.to_str().ok()?;
    val.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Return true when `api_base` targets a local HTTP(S) loopback host
/// (`localhost`, `localhost.`, `127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.0.0.0/104`).
/// Used both to bypass system HTTP proxies and to allow keyless local inference servers.
pub fn is_loopback(api_base: &str) -> bool {
    let Ok(parsed) = url::Url::parse(api_base.trim()) else {
        return false;
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return false;
    }
    match parsed.host() {
        Some(url::Host::Domain(domain)) => {
            let host = domain.strip_suffix('.').unwrap_or(domain);
            host.eq_ignore_ascii_case("localhost")
        }
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        None => false,
    }
}

pub fn build_clients() -> (reqwest::Client, reqwest::Client) {
    let normal = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(SSE_IDLE_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("reqwest client builds");
    let direct = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .read_timeout(SSE_IDLE_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
        .expect("direct reqwest client builds");
    (normal, direct)
}

/// Shared pair of proxied + loopback-direct HTTP clients and request helpers used by all
/// provider adapters (`AnthropicProvider`, `OpenAiChatProvider`, `OpenAiResponsesProvider`).
pub struct HttpClients {
    client: reqwest::Client,
    direct_client: reqwest::Client,
}

impl Default for HttpClients {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClients {
    pub fn new() -> Self {
        let (client, direct_client) = build_clients();
        Self {
            client,
            direct_client,
        }
    }

    pub fn for_base(&self, api_base: &str) -> &reqwest::Client {
        if is_loopback(api_base) {
            &self.direct_client
        } else {
            &self.client
        }
    }

    pub fn post(&self, api_base: &str, url: &str) -> reqwest::RequestBuilder {
        self.for_base(api_base)
            .post(url)
            .header("Content-Type", "application/json")
            .header("User-Agent", "better/0.1.0")
    }
}

/// Format a concise, sanitized error message when an HTTP redirect is blocked by `Policy::none()`.
pub(crate) fn format_redirect_message(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
) -> String {
    let loc = headers
        .get(reqwest::header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .map(|raw| {
            let trimmed = raw.trim();
            let without_query = trimmed.split(['?', '#']).next().unwrap_or(trimmed);
            without_query
                .chars()
                .filter(|c| !c.is_control())
                .take(160)
                .collect::<String>()
        })
        .filter(|s| !s.is_empty());
    match loc {
        Some(target) => format!(
            "HTTP {} redirect blocked (Location: {target}); update api_base to the final URL",
            status.as_u16()
        ),
        None => format!(
            "HTTP {} redirect blocked; update api_base to the final URL",
            status.as_u16()
        ),
    }
}

/// Send a JSON `reqwest::RequestBuilder` with cooperative cancellation and uniform non-2xx
/// HTTP error parsing (`parse_error_body` + `Retry-After`).
pub async fn send_json_request(
    builder: reqwest::RequestBuilder,
    body: &serde_json::Value,
    cancel: &CancellationToken,
) -> Result<reqwest::Response, ProviderError> {
    let resp = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        res = builder.json(body).send() => {
            res.map_err(|e| ProviderError::Network(e.to_string()))?
        }
    };
    let status = resp.status();
    let retry_after = parse_retry_after(resp.headers());
    if status.is_redirection() {
        let message = format_redirect_message(status, resp.headers());
        return Err(ProviderError::Http {
            status: status.as_u16(),
            code: Some("redirect_blocked".into()),
            message,
            raw_body: String::new(),
            retry_after_s: retry_after,
        });
    }
    if !status.is_success() {
        const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;
        let mut resp = resp;
        let mut raw_bytes = Vec::new();
        loop {
            let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(raw_bytes.len());
            if remaining == 0 {
                break;
            }
            let chunk = tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
                res = resp.chunk() => match res {
                    Ok(Some(c)) => c,
                    Ok(None) | Err(_) => break,
                },
            };
            let take = chunk.len().min(remaining);
            raw_bytes.extend_from_slice(&chunk[..take]);
        }
        let raw = String::from_utf8_lossy(&raw_bytes).into_owned();
        let (code, message) = parse_error_body(&raw);
        return Err(ProviderError::Http {
            status: status.as_u16(),
            code,
            message,
            raw_body: raw,
            retry_after_s: retry_after,
        });
    }
    Ok(resp)
}

/// Return `true` when the response should be read as a complete JSON payload rather than SSE.
pub fn is_json_response(req_stream: bool, resp: &reqwest::Response) -> bool {
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    !req_stream || (!content_type.contains("event-stream") && content_type.contains("json"))
}

/// Read and parse a complete JSON response body with cooperative cancellation.
pub async fn read_json_value(
    resp: reqwest::Response,
    cancel: &CancellationToken,
) -> Result<serde_json::Value, ProviderError> {
    let raw = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(ProviderError::Cancelled),
        res = resp.text() => res.map_err(|e| ProviderError::StreamInterrupted(e.to_string()))?,
    };
    serde_json::from_str(&raw)
        .map_err(|e| ProviderError::InvalidResponse(format!("json parse failed: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn send_json_request_cancels_promptly_during_stalled_error_body() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            // Write HTTP 500 headers promising a 1024-byte body, then stall without closing.
            let _ = sock
                .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 1024\r\n\r\nerr")
                .await;
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        });

        let client = reqwest::Client::new();
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(60)).await;
            cancel_clone.cancel();
        });

        let res = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            send_json_request(
                client.post(format!("http://{addr}/v1/chat")),
                &serde_json::json!({"ok": true}),
                &cancel,
            ),
        )
        .await
        .expect("send_json_request must cancel promptly instead of hanging on stalled error body");
        assert!(matches!(res, Err(ProviderError::Cancelled)));
        server.abort();
    }
}
