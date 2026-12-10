use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Markdown,
    Html,
}

/// Export a session's `transcript.json` into a clean standalone Markdown or HTML document.
pub fn export_session(session_dir: &Path, format: ExportFormat) -> anyhow::Result<String> {
    let tx_path = session_dir.join("transcript.json");
    let raw = fs::read_to_string(&tx_path)?;
    let val: Value = serde_json::from_str(&raw)?;
    let items = val
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut md = String::new();
    md.push_str(&format!(
        "# Better Session Export (`{}`)\n\n",
        session_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("session")
    ));

    for (idx, item) in items.iter().enumerate() {
        let role = item
            .get("role")
            .or_else(|| item.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("item");
        md.push_str(&format!("## {}. {}\n\n", idx + 1, role));
        let mut wrote_any = false;
        if let Some(text) = item.get("content").and_then(Value::as_str)
            && !text.is_empty()
        {
            md.push_str(text);
            md.push_str("\n\n");
            wrote_any = true;
        } else if let Some(blocks) = item.get("content").and_then(Value::as_array) {
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") | Some("output_text") => {
                        if let Some(t) = block.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            md.push_str(t);
                            md.push_str("\n\n");
                            wrote_any = true;
                        }
                    }
                    Some("thinking") => {
                        if let Some(t) = block.get("thinking").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            md.push_str("<details><summary>thinking</summary>\n\n");
                            md.push_str(t);
                            md.push_str("\n\n</details>\n\n");
                            wrote_any = true;
                        }
                    }
                    Some("tool_use") => {
                        let name = block.get("name").and_then(Value::as_str).unwrap_or("tool");
                        let input = block
                            .get("input")
                            .map(|v| serde_json::to_string_pretty(v).unwrap_or_default())
                            .unwrap_or_else(|| "{}".to_string());
                        md.push_str(&format!("### tool_use: `{name}`\n\n```json\n{input}\n```\n\n"));
                        wrote_any = true;
                    }
                    Some("tool_result") => {
                        let id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let body = match block.get("content") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => serde_json::to_string_pretty(other).unwrap_or_default(),
                            None => String::new(),
                        };
                        md.push_str(&format!("### tool_result `{id}`\n\n```\n{body}\n```\n\n"));
                        wrote_any = true;
                    }
                    _ => {
                        md.push_str("```json\n");
                        md.push_str(&serde_json::to_string_pretty(block)?);
                        md.push_str("\n```\n\n");
                        wrote_any = true;
                    }
                }
            }
        }
        if let Some(tcs) = item.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let name = tc
                    .pointer("/function/name")
                    .and_then(Value::as_str)
                    .unwrap_or("tool");
                let args = tc
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .unwrap_or("{}");
                md.push_str(&format!("### tool_call: `{name}`\n\n```json\n{args}\n```\n\n"));
                wrote_any = true;
            }
        }
        if !wrote_any {
            md.push_str("```json\n");
            md.push_str(&serde_json::to_string_pretty(item)?);
            md.push_str("\n```\n\n");
        }
    }

    match format {
        ExportFormat::Markdown => Ok(md),
        ExportFormat::Html => Ok(wrap_html(&md)),
    }
}

/// Export a session's `transcript.json` as Markdown or HTML with secrets redacted BEFORE HTML
/// entity escaping so secrets containing `&`, `<`, or `>` are scrubbed cleanly.
pub fn export_session_redacted(
    session_dir: &Path,
    format: ExportFormat,
    redactor: &crate::SecretRedactor,
) -> anyhow::Result<String> {
    let md = redactor.redact(&export_session(session_dir, ExportFormat::Markdown)?);
    match format {
        ExportFormat::Markdown => Ok(md),
        ExportFormat::Html => Ok(wrap_html(&md)),
    }
}

/// Export a session's `transcript.json` with secret redaction and write it atomically (`0o600` on
/// Unix) to `out_path`.
pub fn export_session_to_file_redacted(
    session_dir: &Path,
    format: ExportFormat,
    out_path: &Path,
    redactor: &crate::SecretRedactor,
) -> anyhow::Result<()> {
    let content = export_session_redacted(session_dir, format, redactor)?;
    crate::fs_util::write_atomic(out_path, content.as_bytes(), true)
}

fn wrap_html(md: &str) -> String {
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Better Session Export</title>\
         <style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;line-height:1.5}}\
         pre{{background:#16181d;color:#e6edf3;padding:1rem;border-radius:6px;overflow-x:auto}}</style></head>\
         <body><pre>{}</pre></body></html>\n",
        escape_html(md)
    )
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_export_redacts_secrets_containing_html_metacharacters() {
        let tmp = tempfile::tempdir().unwrap();
        let secret = "super&secret<token>value123";
        let transcript = serde_json::json!({
            "items": [
                { "role": "user", "content": format!("using {secret}") }
            ]
        });
        fs::write(
            tmp.path().join("transcript.json"),
            serde_json::to_vec(&transcript).unwrap(),
        )
        .unwrap();

        let mut redactor = crate::SecretRedactor::default();
        redactor.add_secret(secret);
        let html = export_session_redacted(tmp.path(), ExportFormat::Html, &redactor).unwrap();
        assert!(!html.contains("super&amp;secret"));
        assert!(!html.contains("super&secret"));
        assert!(html.contains("[REDACTED]"));
    }
}
