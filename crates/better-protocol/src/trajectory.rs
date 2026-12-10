//! Strongly-typed, append-only trajectory event log schema shared across Better crates.
//!
//! Each session persists one JSON object per line in `<session_dir>/log/journal.jsonl`.
//! Oversized context payloads (e.g. Base64 images or large compaction snapshots) are stored
//! content-addressed under `<session_dir>/log/blobs/<sha256>.json` and referenced via [`BlobRef`].

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Current schema version stamped on every [`TrajectoryRecord`].
pub const TRAJECTORY_SCHEMA_VERSION: u32 = 1;

/// Normalized token accounting persisted on model calls inside the trajectory log.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryUsage {
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

/// Lineage metadata identifying the exact source session and event from which a session was forked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkOrigin {
    pub source_session_id: String,
    pub source_event_seq: u64,
    pub source_event_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_display_name: Option<String>,
}

/// Content-addressed reference to an immutable JSON blob at `<session_dir>/log/blobs/<sha256>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlobRef {
    pub sha256: String,
    pub bytes: usize,
}

/// Storage representation for transcript item lists carried by trajectory events.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "storage", rename_all = "snake_case")]
pub enum ContextItemsPayload {
    Inline { items: Vec<Value> },
    Blob { blob: BlobRef, count: usize },
}

impl ContextItemsPayload {
    pub fn item_count(&self) -> usize {
        match self {
            Self::Inline { items } => items.len(),
            Self::Blob { count, .. } => *count,
        }
    }

    pub fn blob_ref(&self) -> Option<&BlobRef> {
        match self {
            Self::Inline { .. } => None,
            Self::Blob { blob, .. } => Some(blob),
        }
    }
}

/// Deterministic context mutation applied to reconstruct `transcript.json` at any `seq`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TranscriptDelta {
    Append { payload: ContextItemsPayload },
    Replace { payload: ContextItemsPayload },
}

impl TranscriptDelta {
    pub fn blob_ref(&self) -> Option<&BlobRef> {
        match self {
            Self::Append { payload } | Self::Replace { payload } => payload.blob_ref(),
        }
    }
}

/// Link from a parent tool call (`spawn_agent` / `resume_subagent`) to a child agent's trajectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChildTrajectoryRef {
    pub agent_id: String,
    pub name: String,
    pub role: String,
    /// Relative path under the parent `session_dir`, e.g. `agents/<agent_id>/log/journal.jsonl`.
    pub journal_relpath: String,
}

/// Why a [`TrajectoryEvent::ContextMutated`] event modified the session transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContextMutationReason {
    Compaction,
    TranscriptEdit,
    TranscriptRevert,
    ProviderConvert,
    StripImages,
    StripReasoning,
    HarnessNote,
    ToolResultRepair,
    InterruptRepair,
}

/// Strongly-typed trajectory event variants covering Input, Model, Tool, Context, and Audit lanes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum TrajectoryEvent {
    SessionStarted {
        session_id: String,
        workdir: String,
        model: String,
        provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_base: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key_env: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        harness_digest: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        forked_from: Option<ForkOrigin>,
    },
    SessionForked {
        origin: ForkOrigin,
    },
    TurnStarted {
        turn_id: String,
    },
    TurnEnded {
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        start_ts_ms: i64,
        end_ts_ms: i64,
        duration_ms: u64,
    },
    UserInput {
        text: String,
        images: usize,
        delta: TranscriptDelta,
    },
    UserQueued {
        text: String,
        delta: TranscriptDelta,
    },
    UserContextInjected {
        text: String,
        delta: TranscriptDelta,
    },
    ModelCallStarted {
        model: String,
        provider: String,
        context_items: usize,
    },
    ModelCallFinished {
        model: String,
        provider: String,
        status: String,
        start_ts_ms: i64,
        end_ts_ms: i64,
        duration_ms: u64,
        usage: TrajectoryUsage,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cost_usd: Option<f64>,
        #[serde(default, skip_serializing_if = "String::is_empty")]
        reply_text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_preview: Option<String>,
        tool_call_count: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_call_ids: Vec<String>,
        delta: TranscriptDelta,
    },
    ToolCallStarted {
        call_id: String,
        tool: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        command: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        args: Option<Value>,
    },
    ToolCallFinished {
        call_id: String,
        tool: String,
        start_ts_ms: i64,
        end_ts_ms: i64,
        duration_ms: u64,
        is_error: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        #[serde(default)]
        killed: bool,
        #[serde(default)]
        blocked: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_preview: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        child_refs: Vec<ChildTrajectoryRef>,
        delta: TranscriptDelta,
    },
    ContextMutated {
        reason: ContextMutationReason,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        delta: TranscriptDelta,
    },
    ModelSwitched {
        from_model: String,
        from_provider: String,
        to_model: String,
        to_provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_api_base: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        to_api_key_env: Option<String>,
    },
    HookTriggered {
        phase: String,
        hook_name: String,
        decision: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    HarnessComponentUsed {
        component: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    SnapshotCaptured {
        snapshot_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
    },
    Interrupted,
}

impl TrajectoryEvent {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::SessionStarted { .. } => "session_started",
            Self::SessionForked { .. } => "session_forked",
            Self::TurnStarted { .. } => "turn_started",
            Self::TurnEnded { .. } => "turn_ended",
            Self::UserInput { .. } => "user_input",
            Self::UserQueued { .. } => "user_queued",
            Self::UserContextInjected { .. } => "user_context_injected",
            Self::ModelCallStarted { .. } => "model_call_started",
            Self::ModelCallFinished { .. } => "model_call_finished",
            Self::ToolCallStarted { .. } => "tool_call_started",
            Self::ToolCallFinished { .. } => "tool_call_finished",
            Self::ContextMutated { .. } => "context_mutated",
            Self::ModelSwitched { .. } => "model_switched",
            Self::HookTriggered { .. } => "hook_triggered",
            Self::HarnessComponentUsed { .. } => "harness_component_used",
            Self::SnapshotCaptured { .. } => "snapshot_captured",
            Self::Interrupted => "interrupted",
        }
    }

    pub fn delta(&self) -> Option<&TranscriptDelta> {
        match self {
            Self::UserInput { delta, .. }
            | Self::UserQueued { delta, .. }
            | Self::UserContextInjected { delta, .. }
            | Self::ModelCallFinished { delta, .. }
            | Self::ToolCallFinished { delta, .. }
            | Self::ContextMutated { delta, .. } => Some(delta),
            _ => None,
        }
    }

    pub fn referenced_blob(&self) -> Option<&BlobRef> {
        self.delta().and_then(TranscriptDelta::blob_ref)
    }
}

/// Versioned envelope written as a single JSON line in `<session_dir>/log/journal.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryRecord {
    pub v: u32,
    pub seq: u64,
    pub id: String,
    pub ts_ms: i64,
    pub turn: u64,
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub span_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_span_id: Option<String>,
    #[serde(flatten)]
    pub event: TrajectoryEvent,
}

impl TrajectoryRecord {
    pub fn new(
        seq: u64,
        ts_ms: i64,
        turn: u64,
        agent_id: impl Into<String>,
        span_id: Option<String>,
        parent_span_id: Option<String>,
        event: TrajectoryEvent,
    ) -> Self {
        Self {
            v: TRAJECTORY_SCHEMA_VERSION,
            seq,
            id: format!("ev-{seq:06}"),
            ts_ms,
            turn,
            agent_id: agent_id.into(),
            span_id,
            parent_span_id,
            event,
        }
    }

    pub fn referenced_blob(&self) -> Option<&BlobRef> {
        self.event.referenced_blob()
    }
}

/// Serialize one [`TrajectoryRecord`] into a single-line JSON string (without trailing newline).
pub fn encode_trajectory_record(record: &TrajectoryRecord) -> Result<String, serde_json::Error> {
    serde_json::to_string(record)
}

/// Deserialize one JSON line into a [`TrajectoryRecord`].
pub fn decode_trajectory_record(line: &str) -> Result<TrajectoryRecord, serde_json::Error> {
    serde_json::from_str(line.trim())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn trajectory_record_round_trips_inline_and_blob_deltas() {
        let rec = TrajectoryRecord::new(
            7,
            1_700_000_000_000,
            2,
            "lead",
            Some("span-mc-2".into()),
            Some("turn-2".into()),
            TrajectoryEvent::ModelCallFinished {
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                status: "completed".into(),
                start_ts_ms: 1_700_000_000_000,
                end_ts_ms: 1_700_000_001_250,
                duration_ms: 1_250,
                usage: TrajectoryUsage {
                    input_tokens: 1200,
                    cached_tokens: 300,
                    cache_write_tokens: 0,
                    output_tokens: 150,
                    reasoning_tokens: 40,
                },
                cost_usd: Some(0.0042),
                reply_text: "checking logs".into(),
                reasoning_preview: Some("inspect root dir".into()),
                tool_call_count: 1,
                tool_call_ids: vec!["call_1".into()],
                delta: TranscriptDelta::Append {
                    payload: ContextItemsPayload::Inline {
                        items: vec![json!({"role": "assistant", "content": "checking logs"})],
                    },
                },
            },
        );

        let encoded = encode_trajectory_record(&rec).unwrap();
        assert!(!encoded.contains('\n'));
        assert!(encoded.contains(r#""kind":"model_call_finished""#));
        let decoded = decode_trajectory_record(&encoded).unwrap();
        assert_eq!(decoded, rec);
        assert_eq!(decoded.event.kind_name(), "model_call_finished");
        assert!(decoded.referenced_blob().is_none());

        let blob_rec = TrajectoryRecord::new(
            8,
            1_700_000_002_000,
            2,
            "lead",
            None,
            None,
            TrajectoryEvent::ContextMutated {
                reason: ContextMutationReason::Compaction,
                detail: Some("compacted 42 items".into()),
                delta: TranscriptDelta::Replace {
                    payload: ContextItemsPayload::Blob {
                        blob: BlobRef {
                            sha256: "a".repeat(64),
                            bytes: 98_304,
                        },
                        count: 12,
                    },
                },
            },
        );
        let blob_encoded = encode_trajectory_record(&blob_rec).unwrap();
        let blob_decoded = decode_trajectory_record(&blob_encoded).unwrap();
        assert_eq!(blob_decoded, blob_rec);
        assert_eq!(
            blob_decoded.referenced_blob().unwrap().sha256,
            "a".repeat(64)
        );
    }
}
