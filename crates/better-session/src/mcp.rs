use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

const MCP_PROTOCOL_VERSION: &str = "2025-06-18";
const MCP_TIMEOUT_S: u64 = 120;

/// Configured MCP server entry under `mcp_servers` in `~/.better/config.json`.
/// Never injected into the model's tool schema; accessed on-demand via `better mcp`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpToolSummary {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

pub struct McpClient;

impl McpClient {
    pub async fn list_tools(cfg: &McpServerConfig) -> anyhow::Result<Vec<McpToolSummary>> {
        let resp = Self::request(cfg, "tools/list", json!({})).await?;
        let tools = resp
            .pointer("/result/tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        Ok(tools
            .into_iter()
            .map(|t| McpToolSummary {
                name: t
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                description: t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                input_schema: t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            })
            .collect())
    }

    pub async fn call_tool(
        cfg: &McpServerConfig,
        tool_name: &str,
        arguments: Value,
    ) -> anyhow::Result<Value> {
        let resp = Self::request(
            cfg,
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": arguments,
            }),
        )
        .await?;
        Ok(resp.get("result").cloned().unwrap_or(Value::Null))
    }

    async fn request(cfg: &McpServerConfig, method: &str, params: Value) -> anyhow::Result<Value> {
        let resp = if let Some(url) = &cfg.url {
            Self::request_http(url, &cfg.headers, method, params).await?
        } else if let Some(command) = &cfg.command {
            Self::request_stdio(command, cfg, method, params).await?
        } else {
            anyhow::bail!("MCP server must specify either `command` or `url`")
        };
        if let Some(err) = resp.get("error").filter(|v| !v.is_null()) {
            anyhow::bail!("MCP server error: {err}");
        }
        Ok(resp)
    }

    async fn request_stdio(
        command: &str,
        cfg: &McpServerConfig,
        method: &str,
        params: Value,
    ) -> anyhow::Result<Value> {
        let mut cmd = Command::new(command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(cwd) = &cfg.cwd {
            cmd.current_dir(cwd);
        }
        for (k, v) in &cfg.env {
            cmd.env(k, expand_env(v));
        }

        let mut child = cmd.spawn()?;
        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open MCP stdin"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open MCP stdout"))?;
        let mut reader = BufReader::new(stdout).lines();

        let timeout = std::time::Duration::from_secs(MCP_TIMEOUT_S);
        let res = tokio::time::timeout(timeout, async {
            let init = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": { "name": "better", "version": env!("CARGO_PKG_VERSION") }
                }
            });
            stdin
                .write_all(format!("{}\n", serde_json::to_string(&init)?).as_bytes())
                .await?;
            stdin.flush().await?;

            let init_val = read_jsonrpc_id(&mut reader, 1).await?;
            if let Some(err) = init_val.get("error").filter(|v| !v.is_null()) {
                anyhow::bail!("MCP initialize error: {err}");
            }

            let initialized = json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized",
            });
            stdin
                .write_all(format!("{}\n", serde_json::to_string(&initialized)?).as_bytes())
                .await?;

            let req = json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": method,
                "params": params,
            });
            stdin
                .write_all(format!("{}\n", serde_json::to_string(&req)?).as_bytes())
                .await?;
            stdin.flush().await?;

            read_jsonrpc_id(&mut reader, 2).await
        })
        .await;

        drop(stdin);
        let _ = child.kill().await;
        let _ = child.wait().await;
        match res {
            Ok(inner) => inner,
            Err(_) => anyhow::bail!("MCP stdio server timed out after {MCP_TIMEOUT_S}s"),
        }
    }

    async fn request_http(
        url: &str,
        headers: &HashMap<String, String>,
        method: &str,
        params: Value,
    ) -> anyhow::Result<Value> {
        let is_local = url.contains("://localhost")
            || url.contains("://127.0.0.1")
            || url.contains("://[::1]");
        let mut cb = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(MCP_TIMEOUT_S));
        if is_local {
            cb = cb.no_proxy();
        }
        let client = cb.build()?;

        // Step 1: perform MCP Streamable HTTP `initialize` handshake and capture Mcp-Session-Id.
        let init_payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": { "name": "better", "version": env!("CARGO_PKG_VERSION") }
            }
        });
        let mut init_req = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
        for (k, v) in headers {
            init_req = init_req.header(k, expand_env(v));
        }
        let init_resp = init_req.json(&init_payload).send().await?;
        if !init_resp.status().is_success() {
            let status = init_resp.status();
            let body = init_resp.text().await.unwrap_or_default();
            anyhow::bail!("MCP initialize HTTP {status}: {body}");
        }
        let session_id = init_resp
            .headers()
            .get("mcp-session-id")
            .and_then(|v| v.to_str().ok())
            .map(ToString::to_string);
        let init_text = init_resp.text().await.unwrap_or_default();
        if let Some(init_val) = parse_http_jsonrpc_response(&init_text, 1)
            && let Some(err) = init_val.get("error").filter(|v| !v.is_null())
        {
            anyhow::bail!("MCP initialize error: {err}");
        }

        // Step 1b: send required `notifications/initialized` notification per Streamable HTTP spec.
        let mut notif_builder = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
        if let Some(sid) = &session_id {
            notif_builder = notif_builder.header("Mcp-Session-Id", sid);
        }
        for (k, v) in headers {
            notif_builder = notif_builder.header(k, expand_env(v));
        }
        let _ = notif_builder
            .json(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
            .send()
            .await;

        // Step 2: send target request carrying Mcp-Session-Id if the server issued one.
        let mut req_builder = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION);
        if let Some(sid) = &session_id {
            req_builder = req_builder.header("Mcp-Session-Id", sid);
        }
        for (k, v) in headers {
            req_builder = req_builder.header(k, expand_env(v));
        }

        let payload = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "params": params,
        });
        let resp = req_builder.json(&payload).send().await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("MCP HTTP {status}: {body}");
        }
        let text = resp.text().await?;
        parse_http_jsonrpc_response(&text, 2)
            .ok_or_else(|| anyhow::anyhow!("unparseable MCP HTTP response (missing id=2)"))
    }
}

/// Parse either a plain JSON-RPC body (object or batch array) or an SSE event stream,
/// matching `id == want_id` so progress/log notifications emitted before the final result are skipped.
fn parse_http_jsonrpc_response(text: &str, want_id: i64) -> Option<Value> {
    let pick_value = |v: Value| -> Option<Value> {
        match v {
            Value::Array(arr) => {
                let mut fb: Option<Value> = None;
                for item in arr {
                    if item.get("id").and_then(Value::as_i64) == Some(want_id) {
                        return Some(item);
                    }
                    if fb.is_none()
                        && (item.get("result").is_some()
                            || item.get("error").is_some_and(|e| !e.is_null()))
                    {
                        fb = Some(item);
                    }
                }
                fb
            }
            other => Some(other),
        }
    };

    if let Ok(v) = serde_json::from_str::<Value>(text) {
        return pick_value(v);
    }
    let mut fallback: Option<Value> = None;
    let mut data_buf = String::new();
    for line in text.lines().chain(std::iter::once("")) {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            if !data_buf.is_empty() {
                if let Ok(v) = serde_json::from_str::<Value>(data_buf.trim())
                    && let Some(picked) = pick_value(v)
                {
                    if picked.get("id").and_then(Value::as_i64) == Some(want_id) {
                        return Some(picked);
                    }
                    if fallback.is_none()
                        && (picked.get("result").is_some()
                            || picked.get("error").is_some_and(|e| !e.is_null()))
                    {
                        fallback = Some(picked);
                    }
                }
                data_buf.clear();
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("data:") {
            if !data_buf.is_empty() {
                data_buf.push('\n');
            }
            data_buf.push_str(rest.trim_start());
        }
    }
    fallback
}

async fn read_jsonrpc_id(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    want_id: i64,
) -> anyhow::Result<Value> {
    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(trimmed)
            && val.get("id").and_then(Value::as_i64) == Some(want_id) {
                return Ok(val);
            }
    }
    anyhow::bail!("MCP server closed stdout before answering id={want_id}")
}

/// UTF-8 safe `${VAR}` environment variable expansion.
pub fn expand_env(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(pos) = rest.find("${") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 2..];
        if let Some(end) = after.find('}') {
            let var = &after[..end];
            if !var.is_empty()
                && var
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                out.push_str(&std::env::var(var).unwrap_or_default());
                rest = &after[end + 1..];
                continue;
            }
        }
        out.push_str("${");
        rest = after;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_env_preserves_utf8_and_expands_vars() {
        let path_val = std::env::var("PATH").unwrap_or_default();
        let expanded = expand_env("前缀-中文-${PATH}-后缀");
        assert_eq!(expanded, format!("前缀-中文-{path_val}-后缀"));
        assert_eq!(expand_env("中文原样${NONEXISTENT_BETTER_VAR_XYZ}保留"), "中文原样保留");
    }

    #[test]
    fn http_jsonrpc_parser_handles_batch_arrays_and_null_error_field() {
        let batch = r#"[{"jsonrpc":"2.0","method":"notifications/progress","params":{}},{"jsonrpc":"2.0","id":2,"result":{"tools":[]},"error":null}]"#;
        let picked = parse_http_jsonrpc_response(batch, 2).expect("must pick id=2 from batch");
        assert_eq!(picked.get("id").and_then(Value::as_i64), Some(2));
        assert!(
            picked.get("error").filter(|v| !v.is_null()).is_none(),
            "explicit error:null must not be treated as a server error"
        );
    }
}
