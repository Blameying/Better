//! Standardized, versioned, transport-agnostic protocol between the Better runtime
//! and any frontend (inline REPL, headless JSONL stream, future TUI, or remote client).
//!
//! Design invariants:
//! - Every command (UI -> runtime) and event (runtime -> UI) is strictly typed and
//!   round-trips cleanly through JSONL.
//! - The runtime never writes directly to stdout/stderr or touches terminal state;
//!   it emits `EventEnvelope` values and receives `CommandEnvelope` values.
//! - UI elements remain completely decoupled: frontends render `AgentEvent` payloads
//!   through a declarative UI specification parser.

pub mod command;
pub mod codec;
pub mod event;
pub mod trajectory;

pub use codec::{ProtocolError, decode_command, decode_event, encode_command, encode_event};
pub use command::{ClientCommand, CommandEnvelope, ImageAttachment};
pub use event::{
    AgentEvent, CompactionReason, EventEnvelope, MeterSnapshot, ReplayMessage, RunStatus,
    ToolOutputPreview, TranscriptEditSummary,
};
pub use trajectory::{
    BlobRef, ChildTrajectoryRef, ContextItemsPayload, ContextMutationReason, ForkOrigin,
    TRAJECTORY_SCHEMA_VERSION, TrajectoryEvent, TrajectoryRecord, TrajectoryUsage,
    TranscriptDelta, decode_trajectory_record, encode_trajectory_record,
};

/// Wire protocol schema version included on every envelope.
pub const PROTOCOL_VERSION: u32 = 1;
