use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::meter::now_ms;

/// Content-addressed call trace stored OUTSIDE the session tree so the model cannot
/// accidentally discover or re-read context it explicitly pruned from `transcript.json`.
pub struct CallTrace {
    dir: PathBuf,
    blobs_dir: PathBuf,
    next_req: u64,
}

impl CallTrace {
    /// Place traces in a sibling `.traces/<session_name>` directory outside the session root.
    pub fn for_session(session_dir: &Path) -> Self {
        let name = session_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("default");
        let parent = session_dir.parent().unwrap_or(session_dir);
        let dir = parent.join(".traces").join(name);
        let blobs_dir = dir.join("blobs");
        let _ = fs::create_dir_all(&blobs_dir);
        Self {
            dir,
            blobs_dir,
            next_req: 1,
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn store_blob(&self, val: &Value) -> String {
        let raw = serde_json::to_vec(val).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(&raw);
        let digest = format!("{:x}", h.finalize());
        let path = self.blobs_dir.join(&digest);
        if !path.exists() {
            let _ = fs::write(path, raw);
        }
        digest
    }

    fn append(&self, record: &Value) {
        if let Ok(mut f) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.dir.join("trace.jsonl"))
            && let Ok(line) = serde_json::to_string(record) {
                let _ = writeln!(f, "{line}");
            }
    }

    pub fn record_request(
        &mut self,
        turn: u64,
        key: &str,
        body: &Value,
        cache_points: &[usize],
    ) -> u64 {
        let req_id = self.next_req;
        self.next_req += 1;

        let item_hashes: Vec<String> = body
            .get(key)
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(|it| self.store_blob(it)).collect())
            .unwrap_or_default();

        let mut frame = body.clone();
        if let Some(obj) = frame.as_object_mut() {
            obj.remove(key);
        }

        self.append(&json!({
            "ts_ms": now_ms(),
            "kind": "request",
            "req": req_id,
            "turn": turn,
            "key": key,
            "meta": frame,
            "list": item_hashes,
            "cache_points": cache_points,
        }));
        req_id
    }

    pub fn record_response(&self, req_id: u64, ok: bool, latency_s: f64, detail: Value) {
        self.append(&json!({
            "ts_ms": now_ms(),
            "kind": "response",
            "req": req_id,
            "ok": ok,
            "latency_s": (latency_s * 1000.0).round() / 1000.0,
            "detail": detail,
        }));
    }

    pub fn record_edit(&self, turn: u64, when: &str, before: &[Value], after: &[Value]) {
        let before_hashes: Vec<String> = before.iter().map(|v| self.store_blob(v)).collect();
        let after_hashes: Vec<String> = after.iter().map(|v| self.store_blob(v)).collect();
        self.append(&json!({
            "ts_ms": now_ms(),
            "kind": "transcript_edit",
            "turn": turn,
            "when": when,
            "before": before_hashes,
            "after": after_hashes,
        }));
    }
}
