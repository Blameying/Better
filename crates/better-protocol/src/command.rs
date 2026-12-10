use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::PROTOCOL_VERSION;

/// Image payload attached by the user when submitting a message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAttachment {
    pub media_type: String,
    pub base64_data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Standardized commands sent from any frontend to the runtime engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientCommand {
    /// Submit a user turn (starts a new turn loop).
    Submit {
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ImageAttachment>,
    },
    /// Queue a message while a turn is currently running (mid-turn steering or next-call inbox).
    QueueMessage {
        text: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ImageAttachment>,
    },
    /// Inject a structured asynchronous notification (subagent completion, mailbox, or IPC)
    /// distinguished from human-typed `Submit` prompts.
    InjectNotification {
        source: String,
        text: String,
    },
    /// Request stopping an active managed subagent or teammate.
    StopSubagent {
        agent_id: String,
        #[serde(default)]
        graceful: bool,
    },
    /// Append user-shared context (e.g., `!shell` output) without invoking the model.
    AddContext { text: String },
    /// Cancel the currently running turn (aborts active stream and kills active bash process group).
    Cancel,
    /// Switch the active model and/or provider between turns, converting transcript format if needed.
    SwitchModel {
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        provider: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_base: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        api_key_env: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
    },
    /// Request an explicit context compaction pass.
    Compact {
        #[serde(default)]
        force: bool,
    },
    /// Request a snapshot of the current meter and session metadata.
    QueryStatus,
    /// Pass through a custom runtime setting patch (applied to config.json).
    UpdateConfig { patch: Value },
    /// Explicitly rename this session (persisted and locked against future auto-renaming).
    RenameSession { name: String },
    /// Report whether the user is currently viewing this session's latest messages (used by the
    /// decoupled attention engine to suppress or auto-clear completion notifications).
    SetViewingLatest { viewing: bool },
    /// Acknowledge that the user has viewed the latest messages of this session, clearing any
    /// active completion attention notification (if `notification_id` matches or is omitted).
    AcknowledgeAttention {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        notification_id: Option<u64>,
    },
    /// Manage or inspect the session autonomous goal (`/goal ...`).
    Goal { args: String },
    /// Manage or inspect scheduled recurring tasks (`/loop ...`).
    Loop { args: String },
    /// Roll back workspace changes to the latest git snapshot (`/undo`).
    Undo,
    /// Mark the session workdir as trusted, enabling project instructions and durable `/loop` tasks.
    TrustWorkdir,
    /// Send a direct message to a subagent/teammate (auto-resuming background agents if needed).
    MessageSubagent { agent_id: String, text: String },
    /// Send a secret-redacted IPC message to another live Better session.
    SendPeerMessage {
        peer_session_id: String,
        text: String,
    },
    /// Report whether the user is actively composing input (pauses scheduled `/loop` firing mid-typing).
    SetUserTyping { typing: bool },
    /// Request a full normalized session state snapshot (metadata, goal/loop/attention status,
    /// and provider-agnostic conversation replay messages).
    QuerySessionState,
    /// Gracefully shut down the runtime actor.
    Shutdown,
}

/// Versioned envelope wrapping a `ClientCommand`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CommandEnvelope {
    pub v: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub command: ClientCommand,
}

impl CommandEnvelope {
    pub fn new(command: ClientCommand) -> Self {
        Self {
            v: PROTOCOL_VERSION,
            id: None,
            command,
        }
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }
}
