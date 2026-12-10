//! Append-only trajectory writer, reader, blob store, and deterministic state reconstructor.
//!
//! All session trajectory records are written as versioned JSONL lines in
//! `<session_dir>/log/journal.jsonl`, with oversized context payloads (>64 KiB) stored
//! content-addressed under `<session_dir>/log/blobs/<sha256>.json`.

use anyhow::{Context, Result, bail};
use better_protocol::{
    BlobRef, ContextItemsPayload, ContextMutationReason, TrajectoryEvent, TrajectoryRecord,
    TranscriptDelta, decode_trajectory_record, encode_trajectory_record,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::meter::{SessionMeta, now_ms};

/// Payloads larger than 64 KiB are written to `<session_dir>/log/blobs/<sha256>.json`
/// instead of inlined into `log/journal.jsonl`.
pub const BLOB_INLINE_THRESHOLD_BYTES: usize = 64 * 1024;

/// Append-only writer managing `<session_dir>/log/journal.jsonl` and `<session_dir>/log/blobs/`.
#[derive(Debug, Clone)]
pub struct TrajectoryWriter {
    log_dir: PathBuf,
    journal_path: PathBuf,
    blobs_dir: PathBuf,
    agent_id: String,
    next_seq: u64,
}

impl TrajectoryWriter {
    /// Open (or initialize) a trajectory writer for `log_dir`, repairing any torn trailing line
    /// left by an abrupt crash and resuming `next_seq` from the last valid record.
    pub fn open(log_dir: &Path, agent_id: impl Into<String>) -> Self {
        let journal_path = log_dir.join("journal.jsonl");
        let blobs_dir = log_dir.join("blobs");
        let _ = repair_torn_trailing_line(&journal_path);
        let next_seq = scan_last_seq(&journal_path).map_or(1, |s| s.saturating_add(1));
        Self {
            log_dir: log_dir.to_path_buf(),
            journal_path,
            blobs_dir,
            agent_id: agent_id.into(),
            next_seq,
        }
    }

    /// True if at least one trajectory record has already been persisted in this session.
    pub fn has_records(&self) -> bool {
        self.next_seq > 1
    }

    pub fn last_seq(&self) -> u64 {
        self.next_seq.saturating_sub(1)
    }

    pub fn set_agent_id(&mut self, agent_id: impl Into<String>) {
        self.agent_id = agent_id.into();
    }

    pub fn journal_path(&self) -> &Path {
        &self.journal_path
    }

    pub fn blobs_dir(&self) -> &Path {
        &self.blobs_dir
    }

    /// Convert transcript items into an inline or content-addressed blob payload.
    pub fn make_payload(&self, items: Vec<Value>) -> ContextItemsPayload {
        self.make_payload_with_threshold(items, BLOB_INLINE_THRESHOLD_BYTES)
    }

    fn make_payload_with_threshold(
        &self,
        items: Vec<Value>,
        threshold_bytes: usize,
    ) -> ContextItemsPayload {
        if let Ok(raw) = serde_json::to_vec(&items)
            && raw.len() > threshold_bytes
            && let Ok(blob) = write_blob(&self.blobs_dir, &raw)
        {
            return ContextItemsPayload::Blob {
                blob,
                count: items.len(),
            };
        }
        ContextItemsPayload::Inline { items }
    }

    pub fn make_append(&self, items: Vec<Value>) -> TranscriptDelta {
        TranscriptDelta::Append {
            payload: self.make_payload(items),
        }
    }

    pub fn make_replace(&self, items: Vec<Value>) -> TranscriptDelta {
        TranscriptDelta::Replace {
            payload: self.make_payload(items),
        }
    }

    /// Append one strongly-typed event to `log/journal.jsonl` and return the stamped record.
    /// Advances `next_seq` only after the record is durably written.
    pub fn append(
        &mut self,
        turn: u64,
        span_id: Option<String>,
        parent_span_id: Option<String>,
        event: TrajectoryEvent,
    ) -> TrajectoryRecord {
        let seq = self.next_seq;
        let rec = TrajectoryRecord::new(
            seq,
            now_ms(),
            turn,
            self.agent_id.clone(),
            span_id,
            parent_span_id,
            event,
        );
        if self.write_record(&rec).is_ok() {
            self.next_seq = self.next_seq.saturating_add(1);
        }
        rec
    }

    fn write_record(&self, rec: &TrajectoryRecord) -> Result<()> {
        reject_symlink_path(&self.log_dir)?;
        reject_symlink_path(&self.journal_path)?;
        fs::create_dir_all(&self.log_dir)?;
        let line = encode_trajectory_record(rec)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.journal_path)?;
        writeln!(f, "{line}")?;
        Ok(())
    }
}

fn scan_last_seq(journal_path: &Path) -> Option<u64> {
    if reject_symlink_path(journal_path).is_err() || !journal_path.is_file() {
        return None;
    }
    let file = fs::File::open(journal_path).ok()?;
    let reader = BufReader::new(file);
    let mut last_seq: Option<u64> = None;
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = decode_trajectory_record(trimmed) {
            last_seq = Some(last_seq.map_or(rec.seq, |cur| cur.max(rec.seq)));
        }
    }
    last_seq
}

fn repair_torn_trailing_line(journal_path: &Path) -> Result<()> {
    if let Some(parent) = journal_path.parent() {
        reject_symlink_path(parent)?;
    }
    reject_symlink_path(journal_path)?;
    if !journal_path.is_file() {
        return Ok(());
    }
    let mut file = OpenOptions::new().read(true).write(true).open(journal_path)?;
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    file.seek(SeekFrom::End(-1))?;
    let mut last = [0u8; 1];
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok(());
    }
    // Truncate back to the last complete `\n` boundary so subsequent appends never concatenate
    // onto a crash-truncated trailing JSON line.
    file.seek(SeekFrom::Start(0))?;
    let mut data = Vec::with_capacity(len as usize);
    file.read_to_end(&mut data)?;
    let cut = data
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |pos| pos + 1);
    file.set_len(cut as u64)?;
    file.sync_all()?;
    Ok(())
}

fn normalize_lstat_path(path: &Path) -> PathBuf {
    path.components().collect()
}

fn reject_symlink_path(path: &Path) -> Result<()> {
    let norm = normalize_lstat_path(path);
    match fs::symlink_metadata(&norm) {
        Ok(meta) if meta.file_type().is_symlink() => {
            bail!("refusing to access symlinked trajectory path: {}", norm.display())
        }
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn write_blob(blobs_dir: &Path, raw: &[u8]) -> Result<BlobRef> {
    if let Some(parent) = blobs_dir.parent() {
        reject_symlink_path(parent)?;
    }
    reject_symlink_path(blobs_dir)?;
    fs::create_dir_all(blobs_dir)?;
    let mut hasher = Sha256::new();
    hasher.update(raw);
    let sha256 = format!("{:x}", hasher.finalize());
    let blob_path = blobs_dir.join(format!("{sha256}.json"));
    reject_symlink_path(&blob_path)?;
    if !blob_path.is_file() {
        crate::write_atomic_bytes(&blob_path, raw)?;
    }
    Ok(BlobRef {
        sha256,
        bytes: raw.len(),
    })
}

/// Read all [`TrajectoryRecord`] lines from `<session_dir>/log/journal.jsonl`, rejecting symlinks.
pub fn read_trajectory_records(journal_path: &Path) -> Result<Vec<TrajectoryRecord>> {
    if let Some(parent) = journal_path.parent() {
        reject_symlink_path(parent)?;
    }
    reject_symlink_path(journal_path)?;
    if !journal_path.exists() {
        return Ok(Vec::new());
    }
    if !journal_path.is_file() {
        bail!("trajectory journal is not a regular file: {}", journal_path.display());
    }
    let file = fs::File::open(journal_path)
        .with_context(|| format!("failed to open trajectory journal: {}", journal_path.display()))?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| {
            format!(
                "failed reading line {} of {}",
                idx + 1,
                journal_path.display()
            )
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec = decode_trajectory_record(trimmed).with_context(|| {
            format!(
                "invalid trajectory record at {}:{}",
                journal_path.display(),
                idx + 1
            )
        })?;
        records.push(rec);
    }
    Ok(records)
}

/// Resolve a [`ContextItemsPayload`] back into concrete transcript items.
pub fn resolve_payload(blobs_dir: &Path, payload: &ContextItemsPayload) -> Result<Vec<Value>> {
    match payload {
        ContextItemsPayload::Inline { items } => Ok(items.clone()),
        ContextItemsPayload::Blob { blob, .. } => {
            if !is_valid_sha256_hex(&blob.sha256) {
                bail!("invalid trajectory blob sha256: {}", blob.sha256);
            }
            reject_symlink_path(blobs_dir)?;
            let blob_path = blobs_dir.join(format!("{}.json", blob.sha256));
            reject_symlink_path(&blob_path)?;
            let raw = fs::read(&blob_path).with_context(|| {
                format!("missing trajectory blob {}", blob_path.display())
            })?;
            let items: Vec<Value> = serde_json::from_slice(&raw).with_context(|| {
                format!("corrupt trajectory blob {}", blob_path.display())
            })?;
            Ok(items)
        }
    }
}

/// Summary of one safe checkpoint in a session trajectory where forking produces valid context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkPoint {
    pub seq: u64,
    pub event_id: String,
    pub turn: u64,
    pub ts_ms: i64,
    pub kind: &'static str,
    pub summary: String,
}

fn update_pending_tool_calls(pending: &mut HashMap<String, usize>, event: &TrajectoryEvent) {
    match event {
        TrajectoryEvent::ModelCallFinished { tool_call_ids, .. } => {
            for id in tool_call_ids {
                if !id.is_empty() {
                    *pending.entry(id.clone()).or_insert(0) += 1;
                }
            }
        }
        TrajectoryEvent::ToolCallFinished { call_id, .. } => {
            if let Some(count) = pending.get_mut(call_id) {
                if *count <= 1 {
                    pending.remove(call_id);
                } else {
                    *count -= 1;
                }
            }
        }
        TrajectoryEvent::ContextMutated {
            reason:
                ContextMutationReason::ToolResultRepair
                | ContextMutationReason::InterruptRepair
                | ContextMutationReason::Compaction
                | ContextMutationReason::TranscriptEdit
                | ContextMutationReason::TranscriptRevert,
            ..
        } => {
            pending.clear();
        }
        _ => {}
    }
}

fn is_fork_candidate_event(event: &TrajectoryEvent) -> bool {
    !matches!(
        event,
        TrajectoryEvent::TurnStarted { .. }
            | TrajectoryEvent::ModelCallStarted { .. }
            | TrajectoryEvent::ToolCallStarted { .. }
            | TrajectoryEvent::HookTriggered { .. }
            | TrajectoryEvent::HarnessComponentUsed { .. }
            | TrajectoryEvent::SnapshotCaptured { .. }
    )
}

fn summarize_fork_point(event: &TrajectoryEvent) -> String {
    match event {
        TrajectoryEvent::SessionStarted { model, .. } => format!("session started ({model})"),
        TrajectoryEvent::SessionForked { origin } => {
            format!(
                "forked from {} #{}",
                origin.source_session_id, origin.source_event_seq
            )
        }
        TrajectoryEvent::TurnEnded { status, .. } => format!("turn ended ({status})"),
        TrajectoryEvent::UserInput { text, .. } => {
            let preview: String = text.trim().chars().take(60).collect();
            format!("user: {preview}")
        }
        TrajectoryEvent::UserQueued { text, .. } => {
            let preview: String = text.trim().chars().take(60).collect();
            format!("queued: {preview}")
        }
        TrajectoryEvent::UserContextInjected { .. } => "user context injected".to_string(),
        TrajectoryEvent::ModelCallFinished {
            reply_text,
            tool_call_count,
            ..
        } => {
            if *tool_call_count > 0 && reply_text.trim().is_empty() {
                format!("model requested {tool_call_count} tool call(s)")
            } else {
                let preview: String = reply_text.trim().chars().take(60).collect();
                format!("assistant: {preview}")
            }
        }
        TrajectoryEvent::ToolCallFinished { tool, is_error, .. } => {
            if *is_error {
                format!("tool {tool} (error)")
            } else {
                format!("tool {tool} (ok)")
            }
        }
        TrajectoryEvent::ContextMutated { reason, detail, .. } => {
            if let Some(d) = detail {
                format!("{reason:?}: {d}")
            } else {
                format!("{reason:?}")
            }
        }
        TrajectoryEvent::ModelSwitched { to_model, .. } => format!("switched model -> {to_model}"),
        TrajectoryEvent::Interrupted => "interrupted".to_string(),
        _ => event.kind_name().to_string(),
    }
}

/// Enumerate all safe fork checkpoints (where no tool calls are dangling without results).
pub fn list_fork_points(records: &[TrajectoryRecord]) -> Vec<ForkPoint> {
    let mut pending: HashMap<String, usize> = HashMap::new();
    let mut points = Vec::new();
    for rec in records {
        update_pending_tool_calls(&mut pending, &rec.event);
        if pending.is_empty() && is_fork_candidate_event(&rec.event) {
            points.push(ForkPoint {
                seq: rec.seq,
                event_id: rec.id.clone(),
                turn: rec.turn,
                ts_ms: rec.ts_ms,
                kind: rec.event.kind_name(),
                summary: summarize_fork_point(&rec.event),
            });
        }
    }
    points
}

/// Return the highest safe fork sequence number in `records`, if any.
pub fn latest_safe_fork_seq(records: &[TrajectoryRecord]) -> Option<u64> {
    list_fork_points(records).last().map(|fp| fp.seq)
}

/// Deterministic session state reconstructed by replaying `log/journal.jsonl` up to `target_seq`.
#[derive(Debug, Clone)]
pub struct ReconstructedState {
    pub target_seq: u64,
    pub target_event_id: String,
    pub turn: u64,
    pub transcript_items: Vec<Value>,
    pub active_model: Option<String>,
    pub active_provider: Option<String>,
    pub active_api_base: Option<String>,
    pub active_api_key_env: Option<String>,
    pub workdir: Option<String>,
    pub harness_digest: Option<String>,
    pub model_calls: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub last_context_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    pub tool_calls: u64,
    pub bash_calls: u64,
    pub transcript_edits: u64,
    pub component_hits: BTreeMap<String, u64>,
    pub hook_hits: BTreeMap<String, u64>,
    pub user_message_count: u64,
    pub prefix_records: Vec<TrajectoryRecord>,
    pub referenced_blobs: Vec<BlobRef>,
}

impl ReconstructedState {
    /// Materialize a fresh [`SessionMeta`] for a forked session initialized from this state.
    pub fn into_forked_meta(
        &self,
        new_session_id: String,
        display_name: Option<String>,
        forked_from: better_protocol::ForkOrigin,
    ) -> SessionMeta {
        let mut meta = SessionMeta::new(new_session_id);
        meta.turn = self.turn;
        meta.status = "idle".to_string();
        meta.model_calls = self.model_calls;
        meta.input_tokens = self.input_tokens;
        meta.cached_tokens = self.cached_tokens;
        meta.cache_write_tokens = self.cache_write_tokens;
        meta.output_tokens = self.output_tokens;
        meta.reasoning_tokens = self.reasoning_tokens;
        meta.last_context_tokens = self.last_context_tokens;
        meta.cost_usd = self.cost_usd;
        meta.cost_known = self.cost_known;
        meta.tool_calls = self.tool_calls;
        meta.bash_calls = self.bash_calls;
        meta.transcript_edits = self.transcript_edits;
        meta.harness_digest = self.harness_digest.clone();
        meta.component_hits = self.component_hits.clone();
        meta.hook_hits = self.hook_hits.clone();
        meta.user_message_count = self.user_message_count;
        meta.display_name = display_name;
        meta.display_name_explicit = meta.display_name.is_some();
        meta.forked_from = Some(forked_from);
        meta
    }
}

/// Deterministically reconstruct session state at `target_seq` (or the latest safe checkpoint
/// when `target_seq` is `None`) by reading `<session_dir>/log/journal.jsonl` and its blobs.
pub fn reconstruct_state_at(
    session_dir: &Path,
    target_seq: Option<u64>,
) -> Result<ReconstructedState> {
    reject_symlink_path(session_dir)?;
    let log_dir = session_dir.join("log");
    let journal_path = log_dir.join("journal.jsonl");
    let blobs_dir = log_dir.join("blobs");

    let records = read_trajectory_records(&journal_path)?;
    if records.is_empty() {
        bail!(
            "session has no trajectory events to reconstruct ({})",
            journal_path.display()
        );
    }

    let resolved_seq = match target_seq {
        Some(seq) => seq,
        None => latest_safe_fork_seq(&records).ok_or_else(|| {
            anyhow::anyhow!(
                "no safe fork checkpoint available yet (all recorded tool calls are still pending)"
            )
        })?,
    };

    let target_pos = records
        .iter()
        .position(|r| r.seq == resolved_seq)
        .ok_or_else(|| {
            let max_seq = records.last().map_or(0, |r| r.seq);
            anyhow::anyhow!(
                "trajectory event seq #{resolved_seq} not found (valid range: 1..={max_seq})"
            )
        })?;

    let prefix = &records[..=target_pos];
    let mut pending: HashMap<String, usize> = HashMap::new();
    let mut last_safe_before: Option<u64> = None;

    let mut transcript_items: Vec<Value> = Vec::new();
    let mut active_model: Option<String> = None;
    let mut active_provider: Option<String> = None;
    let mut active_api_base: Option<String> = None;
    let mut active_api_key_env: Option<String> = None;
    let mut workdir: Option<String> = None;
    let mut harness_digest: Option<String> = None;
    let mut turn: u64 = 0;
    let mut model_calls: u64 = 0;
    let mut input_tokens: u64 = 0;
    let mut cached_tokens: u64 = 0;
    let mut cache_write_tokens: u64 = 0;
    let mut output_tokens: u64 = 0;
    let mut reasoning_tokens: u64 = 0;
    let mut last_context_tokens: u64 = 0;
    let mut cost_usd: f64 = 0.0;
    let mut cost_known = true;
    let mut tool_calls: u64 = 0;
    let mut bash_calls: u64 = 0;
    let mut transcript_edits: u64 = 0;
    let mut component_hits: BTreeMap<String, u64> = BTreeMap::new();
    let mut hook_hits: BTreeMap<String, u64> = BTreeMap::new();
    let mut user_message_count: u64 = 0;
    let mut seen_blobs: HashSet<String> = HashSet::new();
    let mut referenced_blobs: Vec<BlobRef> = Vec::new();

    for rec in prefix {
        turn = turn.max(rec.turn);
        update_pending_tool_calls(&mut pending, &rec.event);
        if pending.is_empty() && is_fork_candidate_event(&rec.event) {
            last_safe_before = Some(rec.seq);
        }
        if let Some(blob) = rec.referenced_blob()
            && seen_blobs.insert(blob.sha256.clone())
        {
            referenced_blobs.push(blob.clone());
        }

        if let Some(delta) = rec.event.delta() {
            match delta {
                TranscriptDelta::Append { payload } => {
                    let items = resolve_payload(&blobs_dir, payload)?;
                    transcript_items.extend(items);
                }
                TranscriptDelta::Replace { payload } => {
                    transcript_items = resolve_payload(&blobs_dir, payload)?;
                }
            }
        }

        match &rec.event {
            TrajectoryEvent::SessionStarted {
                workdir: wd,
                model,
                provider,
                api_base,
                api_key_env,
                harness_digest: hd,
                ..
            } => {
                workdir = Some(wd.clone());
                if !model.trim().is_empty() {
                    active_model = Some(model.clone());
                }
                if !provider.trim().is_empty() {
                    active_provider = Some(provider.clone());
                }
                if api_base.is_some() {
                    active_api_base = api_base.clone();
                }
                if api_key_env.is_some() {
                    active_api_key_env = api_key_env.clone();
                }
                if hd.is_some() {
                    harness_digest = hd.clone();
                }
            }
            TrajectoryEvent::UserInput { .. } => {
                user_message_count = user_message_count.saturating_add(1);
            }
            TrajectoryEvent::ModelCallFinished {
                usage,
                cost_usd: call_cost,
                ..
            } => {
                model_calls = model_calls.saturating_add(1);
                input_tokens = input_tokens.saturating_add(usage.input_tokens);
                cached_tokens = cached_tokens.saturating_add(usage.cached_tokens);
                cache_write_tokens = cache_write_tokens.saturating_add(usage.cache_write_tokens);
                output_tokens = output_tokens.saturating_add(usage.output_tokens);
                reasoning_tokens = reasoning_tokens.saturating_add(usage.reasoning_tokens);
                if usage.input_tokens > 0 {
                    last_context_tokens = usage.input_tokens;
                }
                match call_cost {
                    Some(c) if c.is_finite() => cost_usd += *c,
                    _ => cost_known = false,
                }
            }
            TrajectoryEvent::ToolCallFinished { tool, .. } => {
                tool_calls = tool_calls.saturating_add(1);
                if tool == "bash" {
                    bash_calls = bash_calls.saturating_add(1);
                }
            }
            TrajectoryEvent::ContextMutated { reason, .. } => {
                if *reason == ContextMutationReason::TranscriptEdit {
                    transcript_edits = transcript_edits.saturating_add(1);
                }
                if matches!(
                    reason,
                    ContextMutationReason::Compaction
                        | ContextMutationReason::TranscriptEdit
                        | ContextMutationReason::TranscriptRevert
                ) {
                    last_context_tokens = crate::compaction::estimate_items_tokens(&transcript_items);
                }
            }
            TrajectoryEvent::ModelSwitched {
                to_model,
                to_provider,
                to_api_base,
                to_api_key_env,
                ..
            } => {
                if !to_model.trim().is_empty() {
                    active_model = Some(to_model.clone());
                }
                if !to_provider.trim().is_empty() {
                    active_provider = Some(to_provider.clone());
                }
                active_api_base = to_api_base.clone();
                active_api_key_env = to_api_key_env.clone();
            }
            TrajectoryEvent::HookTriggered {
                phase,
                hook_name,
                decision,
                ..
            } => {
                let key = format!("{phase}:{hook_name}:{decision}");
                *hook_hits.entry(key).or_insert(0) += 1;
            }
            TrajectoryEvent::HarnessComponentUsed { component, .. } => {
                *component_hits.entry(component.clone()).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    if !pending.is_empty() {
        let mut dangling: Vec<String> = pending.into_keys().collect();
        dangling.sort();
        let hint = match last_safe_before {
            Some(safe) => format!("; nearest earlier safe checkpoint is seq #{safe}"),
            None => String::new(),
        };
        bail!(
            "cannot fork at seq #{resolved_seq}: dangling tool call(s) without results ({}){hint}",
            dangling.join(", ")
        );
    }

    let target_rec = &prefix[prefix.len() - 1];
    if !is_fork_candidate_event(&target_rec.event) {
        let hint = match last_safe_before {
            Some(safe) => format!("; nearest earlier safe checkpoint is seq #{safe}"),
            None => String::new(),
        };
        bail!(
            "cannot fork at seq #{resolved_seq}: event `{}` is not a safe checkpoint{hint}",
            target_rec.event.kind_name()
        );
    }

    Ok(ReconstructedState {
        target_seq: target_rec.seq,
        target_event_id: target_rec.id.clone(),
        turn,
        transcript_items,
        active_model,
        active_provider,
        active_api_base,
        active_api_key_env,
        workdir,
        harness_digest,
        model_calls,
        input_tokens,
        cached_tokens,
        cache_write_tokens,
        output_tokens,
        reasoning_tokens,
        last_context_tokens,
        cost_usd,
        cost_known,
        tool_calls,
        bash_calls,
        transcript_edits,
        component_hits,
        hook_hits,
        user_message_count,
        prefix_records: prefix.to_vec(),
        referenced_blobs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_protocol::TrajectoryUsage;
    use serde_json::json;

    #[test]
    fn writer_blob_offload_reconstruct_and_safe_fork_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("log");
        let mut writer = TrajectoryWriter::open(&log_dir, "lead");
        assert!(!writer.has_records());

        let r1 = writer.append(
            0,
            None,
            None,
            TrajectoryEvent::SessionStarted {
                session_id: "sess-a".into(),
                workdir: "/tmp/repo".into(),
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                api_base: Some("https://api.deepseek.com/v1".into()),
                api_key_env: Some("DEEPSEEK_API_KEY".into()),
                harness_digest: Some("abc123".into()),
                forked_from: None,
            },
        );
        assert_eq!(r1.seq, 1);

        let r2 = writer.append(
            1,
            Some("turn-1".into()),
            None,
            TrajectoryEvent::UserInput {
                text: "inspect main.rs".into(),
                images: 0,
                delta: writer.make_append(vec![json!({"role": "user", "content": "inspect main.rs"})]),
            },
        );
        assert_eq!(r2.seq, 2);

        let r3 = writer.append(
            1,
            Some("mc-1".into()),
            Some("turn-1".into()),
            TrajectoryEvent::ModelCallFinished {
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                status: "completed".into(),
                start_ts_ms: 1000,
                end_ts_ms: 1450,
                duration_ms: 450,
                usage: TrajectoryUsage {
                    input_tokens: 500,
                    cached_tokens: 100,
                    cache_write_tokens: 0,
                    output_tokens: 80,
                    reasoning_tokens: 10,
                },
                cost_usd: Some(0.002),
                reply_text: String::new(),
                reasoning_preview: Some("check file".into()),
                tool_call_count: 1,
                tool_call_ids: vec!["call_1".into()],
                delta: writer.make_append(vec![json!({"role": "assistant", "tool_calls": [{"id": "call_1"}]})]),
            },
        );
        assert_eq!(r3.seq, 3);

        // Forking at seq #3 (before call_1 finishes) must be rejected as an unsafe dangling tool call.
        let unsafe_err = reconstruct_state_at(dir.path(), Some(3)).unwrap_err();
        assert!(
            unsafe_err.to_string().contains("dangling tool call"),
            "unexpected error: {unsafe_err}"
        );
        assert!(unsafe_err.to_string().contains("#2"));

        // Finish tool call -> becomes safe checkpoint.
        let r4 = writer.append(
            1,
            Some("tc-1".into()),
            Some("mc-1".into()),
            TrajectoryEvent::ToolCallFinished {
                call_id: "call_1".into(),
                tool: "bash".into(),
                start_ts_ms: 1460,
                end_ts_ms: 1600,
                duration_ms: 140,
                is_error: false,
                exit_code: Some(0),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: Some("ok".into()),
                child_refs: Vec::new(),
                delta: writer.make_append(vec![json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"})]),
            },
        );
        assert_eq!(r4.seq, 4);

        // Oversized compaction snapshot offloads cleanly to log/blobs/<sha256>.json.
        let big_text = "x".repeat(BLOB_INLINE_THRESHOLD_BYTES + 1024);
        let big_delta = writer.make_replace(vec![json!({"role": "user", "content": big_text})]);
        assert!(big_delta.blob_ref().is_some());
        let r5 = writer.append(
            2,
            None,
            None,
            TrajectoryEvent::ContextMutated {
                reason: ContextMutationReason::Compaction,
                detail: Some("compacted".into()),
                delta: big_delta,
            },
        );
        assert_eq!(r5.seq, 5);

        // Reconstructing at seq #4 sees the pre-compaction 3 items (no blob referenced).
        let at4 = reconstruct_state_at(dir.path(), Some(4)).unwrap();
        assert_eq!(at4.transcript_items.len(), 3);
        assert_eq!(at4.model_calls, 1);
        assert_eq!(at4.tool_calls, 1);
        assert_eq!(at4.bash_calls, 1);
        assert_eq!(at4.user_message_count, 1);
        assert!(at4.referenced_blobs.is_empty());

        // Reconstructing at latest (seq #5) resolves the offloaded blob losslessly.
        let at5 = reconstruct_state_at(dir.path(), None).unwrap();
        assert_eq!(at5.target_seq, 5);
        assert_eq!(at5.transcript_items.len(), 1);
        assert_eq!(at5.referenced_blobs.len(), 1);

        // Reopening TrajectoryWriter resumes sequence numbering without collision.
        let reopened = TrajectoryWriter::open(&log_dir, "lead");
        assert_eq!(reopened.last_seq(), 5);
    }

    #[test]
    fn resolve_payload_rejects_path_traversal_sha() {
        let dir = tempfile::tempdir().unwrap();
        let bad = ContextItemsPayload::Blob {
            blob: BlobRef {
                sha256: "../etc/passwd".into(),
                bytes: 10,
            },
            count: 1,
        };
        assert!(resolve_payload(dir.path(), &bad).is_err());
    }

    #[test]
    fn rejects_non_candidate_target_seq_duplicate_call_ids_and_repairs_torn_tail() {
        let dir = tempfile::tempdir().unwrap();
        let log_dir = dir.path().join("log");
        let mut writer = TrajectoryWriter::open(&log_dir, "lead");
        writer.append(
            0,
            None,
            None,
            TrajectoryEvent::SessionStarted {
                session_id: "s1".into(),
                workdir: "/tmp/repo".into(),
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                api_base: Some("https://api.deepseek.com/v1".into()),
                api_key_env: Some("DEEPSEEK_API_KEY".into()),
                harness_digest: None,
                forked_from: None,
            },
        );
        // seq #2: in-flight ModelCallStarted (not a safe checkpoint even with empty pending)
        let started = writer.append(
            1,
            Some("mc-1".into()),
            None,
            TrajectoryEvent::ModelCallStarted {
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                context_items: 1,
            },
        );
        assert_eq!(started.seq, 2);
        let err = reconstruct_state_at(dir.path(), Some(2)).unwrap_err();
        assert!(err.to_string().contains("not a safe checkpoint"));

        // seq #3: duplicate call_id ["dup", "dup"] — must require TWO ToolCallFinished records.
        writer.append(
            1,
            Some("mc-1".into()),
            None,
            TrajectoryEvent::ModelCallFinished {
                model: "deepseek-v3-snapshot".into(),
                provider: "openai-chat".into(),
                status: "completed".into(),
                start_ts_ms: 10,
                end_ts_ms: 20,
                duration_ms: 10,
                usage: TrajectoryUsage {
                    input_tokens: 180_000,
                    ..TrajectoryUsage::default()
                },
                cost_usd: Some(0.1),
                reply_text: String::new(),
                reasoning_preview: None,
                tool_call_count: 2,
                tool_call_ids: vec!["dup".into(), "dup".into()],
                delta: writer.make_append(vec![json!({"role": "assistant"})]),
            },
        );
        writer.append(
            1,
            None,
            None,
            TrajectoryEvent::ToolCallFinished {
                call_id: "dup".into(),
                tool: "bash".into(),
                start_ts_ms: 21,
                end_ts_ms: 22,
                duration_ms: 1,
                is_error: false,
                exit_code: Some(0),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: None,
                child_refs: Vec::new(),
                delta: writer.make_append(vec![json!({"role": "tool", "content": "1"})]),
            },
        );
        // Only 1 of 2 duplicate `dup` calls finished -> still unsafe!
        assert!(reconstruct_state_at(dir.path(), Some(4)).is_err());

        writer.append(
            1,
            None,
            None,
            TrajectoryEvent::ToolCallFinished {
                call_id: "dup".into(),
                tool: "bash".into(),
                start_ts_ms: 23,
                end_ts_ms: 24,
                duration_ms: 1,
                is_error: false,
                exit_code: Some(0),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: None,
                child_refs: Vec::new(),
                delta: writer.make_append(vec![json!({"role": "tool", "content": "2"})]),
            },
        );
        // seq #6: compaction shrinks context -> last_context_tokens must drop from 180k!
        writer.append(
            1,
            None,
            None,
            TrajectoryEvent::ContextMutated {
                reason: ContextMutationReason::Compaction,
                detail: Some("shrunk".into()),
                delta: writer.make_replace(vec![json!({"role": "user", "content": "short"})]),
            },
        );
        let at6 = reconstruct_state_at(dir.path(), Some(6)).unwrap();
        assert_eq!(at6.active_model.as_deref(), Some("deepseek-chat"));
        assert!(at6.last_context_tokens < 1_000);

        // Simulate crash leaving a torn trailing JSON line without `\n`.
        let mut f = OpenOptions::new()
            .append(true)
            .open(log_dir.join("journal.jsonl"))
            .unwrap();
        write!(f, "{{\"v\":1,\"seq\":7,\"truncated").unwrap();
        drop(f);

        // Reopening TrajectoryWriter truncates the torn tail and resumes cleanly at seq #7.
        let mut reopened = TrajectoryWriter::open(&log_dir, "lead");
        assert_eq!(reopened.last_seq(), 6);
        let r7 = reopened.append(2, None, None, TrajectoryEvent::Interrupted);
        assert_eq!(r7.seq, 7);
        let all = read_trajectory_records(&log_dir.join("journal.jsonl")).unwrap();
        assert_eq!(all.len(), 7);
    }
}
