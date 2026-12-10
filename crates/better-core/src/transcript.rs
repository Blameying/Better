use better_protocol::{ImageAttachment, ReplayMessage, TranscriptEditSummary};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};

const IMAGE_TOKENS_EST: u64 = 1_500;

/// Outcome of polling `transcript.json` for external/model edits.
#[derive(Debug, Clone)]
pub enum EditDetection {
    Unchanged,
    Adopted {
        before_items: Vec<Value>,
        after_items: Vec<Value>,
        tail_kept: usize,
        summary: TranscriptEditSummary,
    },
    InvalidJson(String),
}

/// Manages `transcript.json` with SHA-256 change detection, lossless `Value` storage,
/// atomic writes, and `.state/transcript.last_good.json` rollback safety.
pub struct TranscriptStore {
    pub path: PathBuf,
    pub last_good_path: PathBuf,
    pub items: Vec<Value>,
    pub saved_sha: String,
    pub saved_len: usize,
    pub saved_bytes: usize,
    pub edit_pending: bool,
    pub context_est: Option<u64>,
}

impl TranscriptStore {
    pub fn new(session_dir: &Path) -> Self {
        Self {
            path: session_dir.join("transcript.json"),
            last_good_path: session_dir.join(".state").join("transcript.last_good.json"),
            items: Vec::new(),
            saved_sha: String::new(),
            saved_len: 0,
            saved_bytes: 0,
            edit_pending: false,
            context_est: None,
        }
    }

    pub fn save(&mut self, mark_good: bool) -> anyhow::Result<()> {
        let payload = json!({ "items": self.items });
        let mut raw = serde_json::to_vec_pretty(&payload)?;
        raw.push(b'\n');

        crate::write_atomic_bytes(&self.path, &raw)?;

        self.saved_bytes = raw.len();
        self.saved_sha = sha256_hex(&raw);
        self.saved_len = self.items.len();

        if mark_good && !self.edit_pending {
            crate::write_atomic_bytes(&self.last_good_path, &raw)?;
        }
        Ok(())
    }

    pub fn load_existing(&mut self) -> anyhow::Result<bool> {
        if !self.path.is_file() {
            return Ok(false);
        }
        let raw = fs::read(&self.path)?;
        match parse_items(&raw) {
            Ok(items) => {
                self.items = items;
                self.saved_bytes = raw.len();
                self.saved_sha = sha256_hex(&raw);
                self.saved_len = self.items.len();
                Ok(true)
            }
            Err(_) if self.last_good_path.is_file() => {
                let good_raw = fs::read(&self.last_good_path)?;
                let items = parse_items(&good_raw).map_err(|e| anyhow::anyhow!(e))?;
                self.items = items;
                self.saved_bytes = good_raw.len();
                self.saved_sha = String::new();
                self.saved_len = self.items.len();
                Ok(true)
            }
            Err(e) => Err(anyhow::anyhow!("corrupted transcript.json: {e}")),
        }
    }

    /// Detect whether the model (or user) edited `transcript.json` since our last save.
    /// Items appended in memory after `saved_len` (this turn's output and tool results)
    /// are preserved after the adopted edited items.
    pub fn poll_edits(&mut self, when: &str, last_context_tokens: u64) -> EditDetection {
        let Ok(raw) = fs::read(&self.path) else {
            return EditDetection::Unchanged;
        };
        let digest = sha256_hex(&raw);
        if digest == self.saved_sha {
            return EditDetection::Unchanged;
        }

        let parsed = match parse_items(&raw) {
            Ok(v) => v,
            Err(err) => {
                self.saved_sha = digest;
                return EditDetection::InvalidJson(err);
            }
        };

        let split_at = self.saved_len.min(self.items.len());
        let before_items = self.items[..split_at].to_vec();
        let tail = self.items[split_at..].to_vec();
        let tail_kept = tail.len();

        let t0 = self.context_est.unwrap_or(last_context_tokens);
        let (t1, img_before, img_after) = estimate_tokens(t0, &before_items, &parsed);
        self.context_est = t1;

        let summary = TranscriptEditSummary {
            when: when.to_string(),
            items_before: before_items.len(),
            items_after: parsed.len(),
            bytes_before: self.saved_bytes,
            bytes_after: raw.len(),
            tokens_before: (t0 > 0).then_some(t0),
            tokens_after_est: t1,
            images_before: img_before,
            images_after: img_after,
        };

        let after_items = parsed.clone();
        self.items = parsed;
        self.items.extend(tail);
        self.saved_sha = digest;
        self.saved_len = after_items.len();
        self.saved_bytes = raw.len();
        self.edit_pending = true;

        EditDetection::Adopted {
            before_items,
            after_items,
            tail_kept,
            summary,
        }
    }

    /// Restore `.state/transcript.last_good.json` when the upstream API rejects an edited transcript.
    pub fn revert_to_last_good(&mut self) -> anyhow::Result<bool> {
        if !self.last_good_path.is_file() {
            return Ok(false);
        }
        let raw = fs::read(&self.last_good_path)?;
        let items = parse_items(&raw).map_err(|e| anyhow::anyhow!(e))?;
        self.items = items;
        self.edit_pending = false;
        self.context_est = None;
        self.save(true)?;
        Ok(true)
    }
}

fn parse_items(raw: &[u8]) -> Result<Vec<Value>, String> {
    let val: Value = serde_json::from_slice(raw).map_err(|e| e.to_string())?;
    let arr = match val {
        Value::Object(mut obj) => obj
            .remove("items")
            .and_then(|v| v.as_array().cloned())
            .ok_or_else(|| "expected {\"items\": [ {...}, ... ]}".to_string())?,
        Value::Array(arr) => arr,
        _ => return Err("expected {\"items\": [ {...}, ... ]}".to_string()),
    };
    if !arr.iter().all(Value::is_object) {
        return Err("every transcript item must be a JSON object".to_string());
    }
    Ok(arr)
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    format!("{:x}", h.finalize())
}

fn text_size_and_images(value: &Value) -> (usize, usize) {
    fn walk(v: &Value, images: &mut usize) -> Value {
        match v {
            Value::Object(map) => {
                if matches!(
                    map.get("type").and_then(Value::as_str),
                    Some("input_image") | Some("image") | Some("image_url")
                ) {
                    *images += 1;
                    return json!({ "type": map.get("type") });
                }
                let stripped = map
                    .iter()
                    .map(|(k, child)| (k.clone(), walk(child, images)))
                    .collect();
                Value::Object(stripped)
            }
            Value::Array(arr) => Value::Array(arr.iter().map(|c| walk(c, images)).collect()),
            other => other.clone(),
        }
    }
    let mut images = 0;
    let stripped = walk(value, &mut images);
    let len = serde_json::to_string(&stripped).map(|s| s.len()).unwrap_or(0);
    (len, images)
}

fn estimate_tokens(t0: u64, before: &[Value], after: &[Value]) -> (Option<u64>, usize, usize) {
    let (b_chars, b_imgs) = text_size_and_images(&Value::Array(before.to_vec()));
    let (a_chars, a_imgs) = text_size_and_images(&Value::Array(after.to_vec()));
    if t0 == 0 || b_chars == 0 {
        return (None, b_imgs, a_imgs);
    }
    let text_tokens = t0.saturating_sub(b_imgs as u64 * IMAGE_TOKENS_EST);
    let scaled = ((text_tokens as f64) * (a_chars as f64) / (b_chars as f64)).round() as u64
        + a_imgs as u64 * IMAGE_TOKENS_EST;
    (Some(scaled), b_imgs, a_imgs)
}

/// Extract the tail `max_messages` user/assistant conversation turns from provider-formatted
/// `transcript.json` items into normalized, provider-agnostic `ReplayMessage` entries (covering
/// OpenAI Chat, OpenAI Responses, and Anthropic content schemas in one place).
///
/// Filters out `[harness]` runtime notes (which OpenAI Chat and Anthropic encode as `role: "user"`),
/// strips injected first-message context blocks (`[environment]`, `[mcp]`, `[project instructions]`),
/// and only counts extractable base64 image payloads.
pub fn extract_replay_messages(
    items: &[Value],
    max_messages: usize,
    max_images_per_msg: usize,
) -> Vec<ReplayMessage> {
    if max_messages == 0 {
        return Vec::new();
    }
    let candidates: Vec<(&str, &Value, String)> = items
        .iter()
        .filter_map(|item| {
            // Skip non-message items (e.g. Responses API `function_call`, `function_call_output`, `reasoning`).
            if let Some(item_type) = item.get("type").and_then(Value::as_str)
                && item_type != "message"
            {
                return None;
            }
            let role = match item.get("role").and_then(Value::as_str) {
                Some("user") => "user",
                Some("assistant") => "assistant",
                None if item.get("type").and_then(Value::as_str) == Some("message")
                    && item
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|arr| {
                            arr.iter()
                                .any(|e| e.get("type").and_then(Value::as_str) == Some("output_text"))
                        }) =>
                {
                    "assistant"
                }
                _ => return None,
            };

            let raw_text = extract_replay_text(item);
            let has_images =
                role == "user" && max_images_per_msg > 0 && replay_item_has_images(item);

            let text = if role == "user" {
                let trimmed = raw_text.trim();
                // Skip runtime-appended `[harness]` status lines / repair notes when no images are attached.
                if !has_images && trimmed.starts_with("[harness]") {
                    return None;
                }
                // Strip injected `[environment]` / `[mcp]` / `[project instructions: ...]` prefixes.
                let stripped = crate::title::strip_injected_context_prefix(&raw_text)
                    .trim()
                    .to_string();
                if stripped.is_empty() && !has_images {
                    return None;
                }
                stripped
            } else {
                raw_text
            };

            if text.trim().is_empty() && !has_images {
                return None;
            }
            Some((role, item, text))
        })
        .collect();

    let start = candidates.len().saturating_sub(max_messages);
    let mut out = Vec::with_capacity(candidates.len() - start);
    for (role, item, text) in candidates.into_iter().skip(start) {
        let images = if role == "user" && max_images_per_msg > 0 {
            extract_replay_images(item, max_images_per_msg)
        } else {
            Vec::new()
        };
        if text.trim().is_empty() && images.is_empty() {
            continue;
        }
        out.push(ReplayMessage {
            role: role.to_string(),
            text,
            images,
        });
    }
    out
}

/// Load `transcript.json` from `session_dir` (if present) and extract normalized replay messages.
pub fn load_replay_messages(
    session_dir: &Path,
    max_messages: usize,
    max_images_per_msg: usize,
) -> Vec<ReplayMessage> {
    let mut store = TranscriptStore::new(session_dir);
    if store.load_existing().unwrap_or(false) {
        extract_replay_messages(&store.items, max_messages, max_images_per_msg)
    } else {
        Vec::new()
    }
}

fn extract_single_base64_image(elem: &Value) -> Option<(&str, &str)> {
    // OpenAI Chat / Responses format: { "type": "image_url" | "input_image", "image_url": { "url": "data:..." } | "data:..." }
    let data_url = elem
        .get("image_url")
        .and_then(|v| v.get("url").and_then(Value::as_str).or_else(|| v.as_str()));
    if let Some(url) = data_url
        && let Some(rest) = url.strip_prefix("data:")
        && let Some((mime, b64)) = rest.split_once(";base64,")
    {
        return Some((mime, b64));
    }
    // Anthropic format: { "type": "image", "source": { "type": "base64", "media_type": ..., "data": ... } }
    if elem.get("type").and_then(Value::as_str) == Some("image")
        && let Some(src) = elem.get("source")
        && src.get("type").and_then(Value::as_str) == Some("base64")
        && let (Some(mime), Some(data)) = (
            src.get("media_type").and_then(Value::as_str),
            src.get("data").and_then(Value::as_str),
        )
    {
        return Some((mime, data));
    }
    None
}

fn replay_item_has_images(item: &Value) -> bool {
    let Some(arr) = item.get("content").and_then(Value::as_array) else {
        return false;
    };
    arr.iter().any(|elem| extract_single_base64_image(elem).is_some())
}

fn mime_extension(mime: &str) -> &'static str {
    match mime.trim().to_ascii_lowercase().as_str() {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        _ => "bin",
    }
}

fn extract_replay_images(item: &Value, max_images: usize) -> Vec<ImageAttachment> {
    let Some(arr) = item.get("content").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut img_num = 0usize;
    for elem in arr {
        if out.len() >= max_images {
            break;
        }
        if let Some((mime, b64)) = extract_single_base64_image(elem) {
            img_num += 1;
            let ext = mime_extension(mime);
            out.push(ImageAttachment {
                media_type: mime.to_string(),
                base64_data: b64.to_string(),
                label: Some(format!("image-{img_num}.{ext}")),
            });
        }
    }
    out
}

fn extract_replay_text(item: &Value) -> String {
    if let Some(s) = item.get("content").and_then(Value::as_str) {
        return s.to_string();
    }
    if let Some(arr) = item.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for elem in arr {
            let part_type = elem.get("type").and_then(Value::as_str);
            if matches!(part_type, None | Some("text" | "input_text" | "output_text"))
                && let Some(t) = elem.get("text").and_then(Value::as_str)
                && !t.trim().is_empty()
            {
                parts.push(t);
            }
        }
        return parts.join("\n");
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn detects_mid_turn_edit_and_preserves_tail_and_reverts() {
        let dir = tempdir().unwrap();
        let mut store = TranscriptStore::new(dir.path());
        store.items = vec![
            json!({ "role": "user", "content": "msg 1" }),
            json!({ "role": "assistant", "content": "long output" }),
        ];
        store.save(true).unwrap();

        // Simulate in-memory items appended during the current turn before polling disk.
        store
            .items
            .push(json!({ "role": "assistant", "content": "new turn" }));

        // Model edits transcript.json via bash to drop item 1.
        let edited = json!({ "items": [{ "role": "user", "content": "msg 1 (short)" }] });
        fs::write(&store.path, serde_json::to_vec_pretty(&edited).unwrap()).unwrap();

        match store.poll_edits("mid-turn", 1000) {
            EditDetection::Adopted {
                tail_kept, summary, ..
            } => {
                assert_eq!(tail_kept, 1);
                assert_eq!(summary.items_before, 2);
                assert_eq!(summary.items_after, 1);
                assert_eq!(store.items.len(), 2);
                assert_eq!(store.items[1]["content"], "new turn");
                assert!(store.edit_pending);
            }
            other => panic!("expected Adopted, got {other:?}"),
        }

        // Simulate API rejection -> revert to last_good.
        assert!(store.revert_to_last_good().unwrap());
        assert_eq!(store.items.len(), 2);
        assert_eq!(store.items[1]["content"], "long output");
        assert!(!store.edit_pending);
    }

    #[test]
    fn extract_replay_messages_filters_harness_notes_strips_injected_context_and_handles_responses() {
        let items = vec![
            // First user turn with injected `[environment]` prefix: prefix must be stripped.
            json!({
                "role": "user",
                "content": "[environment]\nworkdir: /tmp/repo\nos: macos (aarch64)\n\nFix login bug"
            }),
            // OpenAI Chat / Anthropic harness status line (`role: "user"`): must be skipped.
            json!({
                "role": "user",
                "content": "[harness] turn 1 | context 1.2k/128k | $0.0010"
            }),
            // Standalone incremental `/trust` project instructions block: must be skipped.
            json!({
                "role": "user",
                "content": "[project instructions: AGENTS.md]\nAlways run cargo test."
            }),
            // Non-base64 image URL with empty text: must not steal a replay slot.
            json!({
                "role": "user",
                "content": [{ "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }]
            }),
            // OpenAI Responses API assistant `type: "message"` item omitting explicit `role`.
            json!({
                "type": "message",
                "content": [{ "type": "output_text", "text": "Login bug fixed." }]
            }),
            // Non-message Responses API `function_call`: must be skipped.
            json!({
                "type": "function_call",
                "name": "bash",
                "arguments": "{}"
            }),
        ];

        let replayed = extract_replay_messages(&items, 20, 4);
        assert_eq!(replayed.len(), 2);
        assert_eq!(replayed[0].role, "user");
        assert_eq!(replayed[0].text, "Fix login bug");
        assert_eq!(replayed[1].role, "assistant");
        assert_eq!(replayed[1].text, "Login bug fixed.");
    }
}
