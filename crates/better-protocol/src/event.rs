use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ImageAttachment, PROTOCOL_VERSION};

/// Provider-agnostic conversation turn extracted from `transcript.json` for frontend replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayMessage {
    pub role: String,
    pub text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

/// Terminal status of a completed or stopped turn/run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Done,
    Replied,
    Cancelled,
    ContextFull,
    StoppedMaxTurns,
    StoppedMaxCost,
    StoppedRefusal,
    Error,
}

/// Reason a context compaction pass was triggered.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompactionReason {
    Threshold,
    Overflow,
    Manual,
}

/// Real-time resource and cost snapshot emitted after each model call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeterSnapshot {
    pub turn: u64,
    pub model: String,
    pub provider: String,
    pub last_context_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    pub total_input_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_cache_write_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    pub elapsed_s: f64,
    pub transcript_items: usize,
    pub transcript_edits: u64,
}

/// Summary of an adopted self-edit to `transcript.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptEditSummary {
    pub when: String,
    pub items_before: usize,
    pub items_after: usize,
    pub bytes_before: usize,
    pub bytes_after: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_before: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_after_est: Option<u64>,
    pub images_before: usize,
    pub images_after: usize,
}

/// Preview metadata for a tool execution output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolOutputPreview {
    pub exit_code: Option<i32>,
    pub killed: bool,
    pub duration_s: f64,
    pub total_chars: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_output_path: Option<String>,
    pub text: String,
}

/// Standardized events emitted by the Better runtime to any frontend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    SessionReady {
        session_id: String,
        session_dir: String,
        workdir: String,
        model: String,
        provider: String,
        resumed: bool,
        transcript_path: String,
    },
    TurnStarted {
        turn: u64,
    },
    ModelCallStarted {
        turn: u64,
        model: String,
        provider: String,
    },
    TextDelta {
        turn: u64,
        delta: String,
    },
    ReasoningDelta {
        turn: u64,
        delta: String,
    },
    AssistantMessage {
        turn: u64,
        text: String,
    },
    ToolCallStarted {
        turn: u64,
        call_id: String,
        tool: String,
        command: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_s: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
    },
    ToolCallFinished {
        turn: u64,
        call_id: String,
        tool: String,
        output: ToolOutputPreview,
    },
    HookTriggered {
        turn: u64,
        phase: String,
        hook_name: String,
        decision: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
        duration_ms: u64,
    },
    HarnessComponentUsed {
        turn: u64,
        kind: String,
        path: String,
    },
    SubagentSpawned {
        agent_id: String,
        name: String,
        role: String,
        mode: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_call_id: Option<String>,
        workdir: String,
    },
    SubagentProgress {
        agent_id: String,
        turn: u64,
        tool_calls: u64,
        cost_usd: f64,
        status_line: String,
    },
    SubagentFinished {
        agent_id: String,
        status: RunStatus,
        summary: String,
        cost_usd: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        worktree_branch: Option<String>,
    },
    TeamMessage {
        team: String,
        from: String,
        to: String,
        kind: String,
        summary: String,
    },
    TaskBoardChanged {
        scope: String,
        task_id: u64,
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        owner: Option<String>,
    },
    IpcMessageReceived {
        from_session: String,
        msg_id: String,
        preview: String,
    },
    TranscriptEdited {
        turn: u64,
        summary: TranscriptEditSummary,
    },
    TranscriptReverted {
        turn: u64,
        reason: String,
    },
    ModelSwitched {
        from_model: String,
        to_model: String,
        from_provider: String,
        to_provider: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_base: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key_env: Option<String>,
    },
    RetryScheduled {
        turn: u64,
        layer: String,
        reason: String,
        attempt: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_retries: Option<u32>,
        wait_s: f64,
    },
    CompactionStarted {
        turn: u64,
        tokens_before: u64,
        reason: CompactionReason,
    },
    CompactionCompleted {
        turn: u64,
        tokens_before: u64,
        estimated_tokens_after: u64,
        old_items: usize,
        new_items: usize,
    },
    CompactionFailed {
        turn: u64,
        error: String,
    },
    MeterUpdated {
        meter: MeterSnapshot,
    },
    Notice {
        level: String,
        message: String,
    },
    TurnFinished {
        turn: u64,
        status: RunStatus,
        summary: String,
    },
    /// Emitted whenever a session's display name is initialized, auto-generated, or manually renamed.
    SessionRenamed {
        name: String,
        explicit: bool,
    },
    /// Emitted when all work in a session (lead turn, subagents, tasks, goal, and loops) settles
    /// and awaits user review while the user is not already viewing the latest message.
    SessionAttentionRaised {
        notification_id: u64,
        summary: String,
        completed_turn: u64,
    },
    /// Emitted when an active session attention notification is cleared (user viewed latest
    /// messages or new work resumed in the session).
    SessionAttentionCleared {
        notification_id: u64,
        reason: String,
    },
    /// Emitted whenever the session autonomous goal state changes (created, updated, paused, completed).
    GoalUpdated {
        active: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        objective: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        badge: Option<String>,
    },
    /// Emitted whenever the scheduled `/loop` task list changes.
    LoopsUpdated {
        active_count: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        badge: Option<String>,
    },
    /// Normalized full session snapshot emitted in response to `ClientCommand::QuerySessionState`.
    SessionStateSnapshot {
        display_name: String,
        model: String,
        provider: String,
        workdir: String,
        busy: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        goal_badge: Option<String>,
        active_loops: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attention_id: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attention_summary: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        replay_messages: Vec<ReplayMessage>,
    },
    StatusSnapshot {
        meter: MeterSnapshot,
        extra: Value,
    },
}

/// Versioned, ordered event envelope emitted over channels or JSONL streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventEnvelope {
    pub v: u32,
    pub seq: u64,
    pub ts_ms: i64,
    pub session_id: String,
    pub event: AgentEvent,
}

impl EventEnvelope {
    pub fn new(seq: u64, ts_ms: i64, session_id: impl Into<String>, event: AgentEvent) -> Self {
        Self {
            v: PROTOCOL_VERSION,
            seq,
            ts_ms,
            session_id: session_id.into(),
            event,
        }
    }
}
