//! In-process parallel subagents, shared file-backed mailbox, shared DAG task board,
//! and local cross-session IPC for Better.

pub mod attention;
pub mod bootstrap;
pub mod ipc;
pub mod runtime;
pub mod storage;
pub mod supervisor;
pub mod tools;

pub use attention::{
    AttentionNotification, AttentionTransition, SessionAttentionCoordinator, SessionWorkState,
    sample_session_work_state,
};
pub use bootstrap::{
    BootedSession, ResumeOverrides, SessionBootRequest, SessionOpenMode, SpawnedSession,
    boot_session_runtime, collect_extra_secrets,
};

pub use ipc::{
    IPC_HANDSHAKE_TIMEOUT, IPC_IDLE_TIMEOUT, IPC_PING_TIMEOUT, IPC_PROTOCOL_VERSION,
    IncomingIpcMessage, IpcClient, IpcFrame, IpcKind, IpcPeerUpdater, IpcServer, IpcServerConfig,
    MAX_BUFFERED_IPC_MESSAGES, MAX_IPC_CONCURRENT_CONNS, MAX_IPC_FRAME_BYTES, PeerDescriptor,
    validate_session_id, wrap_peer_message,
};

pub use runtime::{
    AgentMode, AgentSnapshot, AgentState, DEFAULT_MAX_DEPTH, DEFAULT_SUBAGENT_MAX_TURNS,
    IpcDelivery, IsolationMode, LEADER_AGENT_NAME, MAX_CONCURRENT_AGENTS, MAX_TOTAL_AGENTS,
    ManageAction, SpawnOutcome, SpawnRequest, TeamRuntime, TeamRuntimeConfig,
};
pub use storage::{
    ClaimOutcome, LockedFile, MAX_MAILBOX_FILE_BYTES, MAX_MAILBOX_MESSAGES,
    MAX_MAILBOX_TEXT_BYTES, Mailbox, MailboxKind, MailboxMessage, TASK_BOARD_VERSION, TaskBoard,
    TaskBoardState, TaskItem, TaskPatch, TaskStatus, derive_team_slug, validate_slug,
};
pub use supervisor::{SessionHandle, SessionHandleConfig, spawn_session_supervisor};
pub use tools::{
    ManageAgentTool, SendMessageTool, SpawnAgentTool, TaskBoardTool, build_team_tools,
};
