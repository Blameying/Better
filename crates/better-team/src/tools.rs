//! Four collaboration `AgentTool` implementations exposed to `AgentEngine`:
//! - `spawn_agent`: spawn parallel sync/background subagents or persistent teammates
//! - `manage_agent`: list, inspect status, wait for completion/idle, or stop agents
//! - `send_message`: message a peer/leader, broadcast (`*`), auto-resume a finished subagent, or send over cross-session IPC (`ipc:<session_id>`)
//! - `task_board`: create, list, inspect, claim, update, or delete shared DAG tasks

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use better_core::tools::{AgentTool, ToolExecContext, ToolExecOutput};
use better_protocol::ChildTrajectoryRef;
use better_providers::ToolSpec;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::runtime::{IsolationMode, ManageAction, SpawnRequest, TeamRuntime};
use crate::storage::{ClaimOutcome, MailboxKind, TaskPatch, TaskStatus};

/// Build the collaboration toolset for an agent at `depth`.
///
/// Main session (`depth < max_depth`) receives all 4 tools (`spawn_agent`, `manage_agent`,
/// `send_message`, `task_board`). Subagents at `depth >= max_depth` receive only `send_message`
/// and `task_board` to prevent recursive fan-out.
pub fn build_team_tools(
    runtime: Arc<TeamRuntime>,
    depth: u8,
    max_depth: u8,
) -> Vec<Arc<dyn AgentTool>> {
    let mut tools: Vec<Arc<dyn AgentTool>> = Vec::with_capacity(4);
    if depth < max_depth {
        tools.push(Arc::new(SpawnAgentTool {
            runtime: Arc::clone(&runtime),
        }));
        tools.push(Arc::new(ManageAgentTool {
            runtime: Arc::clone(&runtime),
        }));
    }
    tools.push(Arc::new(SendMessageTool {
        runtime: Arc::clone(&runtime),
        depth,
    }));
    tools.push(Arc::new(TaskBoardTool { runtime }));
    tools
}

pub struct SpawnAgentTool {
    runtime: Arc<TeamRuntime>,
}

#[async_trait]
impl AgentTool for SpawnAgentTool {
    fn name(&self) -> &str {
        "spawn_agent"
    }

    fn spec(&self) -> ToolSpec {
        let configured = self.runtime.configured_provider_presets();
        let provider_desc = if configured.is_empty() {
            "Optional service preset (`deepseek`, `openai`, `anthropic`, `openrouter`, `gemini`, `kimi`, `zhipu`, `qwen`) or protocol (`openai-chat`, `openai-responses`, `anthropic`) to run this subagent on a different provider using credentials from `~/.better/auth.json` or env vars. Defaults to the current session's provider.".to_string()
        } else {
            format!(
                "Optional service preset (`deepseek`, `openai`, `anthropic`, `openrouter`, `gemini`, `kimi`, `zhipu`, `qwen`) or protocol (`openai-chat`, `openai-responses`, `anthropic`) to run this subagent on a different provider. Defaults to the current session's provider. Configured keys detected for: {}.",
                configured.join(", ")
            )
        };
        ToolSpec {
            name: "spawn_agent".into(),
            description: "Spawn a parallel subagent or persistent teammate; multiple calls in the same turn run concurrently. In interactive sessions, prefer `background: true` for multi-step or parallel work (completion notifies automatically); use `background: false` (sync) only for quick lookups needed before replying. `persistent: true` always runs asynchronously in the background. Explicit `background` / `isolation` override any profile defaults.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Clear, self-contained task prompt for the spawned agent."
                    },
                    "name": {
                        "type": "string",
                        "description": "Optional lowercase slug name (e.g. `reviewer`, `worker-a`), unique per session and non-reserved (`lead`/`leader`/`all`). Auto-generated if omitted."
                    },
                    "profile": {
                        "type": "string",
                        "description": "Optional subagent profile slug from `sub_agents/<profile>/AGENT.md` in the harness (may set default model/provider/isolation/background/tools)."
                    },
                    "provider": {
                        "type": "string",
                        "description": provider_desc
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override for this agent (defaults to current session's model, or the target provider preset's default model when `provider` is switched)."
                    },
                    "isolation": {
                        "type": "string",
                        "enum": ["inherit", "worktree"],
                        "description": "Workspace isolation mode: `inherit` (default, shares parent workdir) or `worktree` (isolated Git worktree for concurrent file edits; preserved on a branch if modified, auto-cleaned if unchanged)."
                    },
                    "background": {
                        "type": "boolean",
                        "description": "If true, returns immediately with `agent_id` while the agent runs asynchronously and notifies on completion. If false (default unless overridden by profile or `persistent: true`), blocks the current tool batch until the subagent finishes."
                    },
                    "persistent": {
                        "type": "boolean",
                        "description": "If true, spawns an asynchronous persistent teammate (ignores `background: false`) that stays alive after its initial turn, listens for `send_message`, and automatically claims unblocked tasks from `task_board`. Default: false."
                    },
                    "max_turns": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Optional maximum model turns for this agent (default: 20)."
                    },
                    "max_cost_usd": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "description": "Optional per-agent USD cost cap (tighter cap with parent/profile applies)."
                    },
                    "task_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional pending task ID on `task_board` to claim immediately for this agent."
                    }
                },
                "required": ["prompt"],
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, _args: &Value) -> bool {
        true
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing required string field `prompt`"))?
            .to_string();
        let name = args.get("name").and_then(Value::as_str).map(String::from);
        let profile = args
            .get("profile")
            .and_then(Value::as_str)
            .map(String::from);
        let provider = args
            .get("provider")
            .and_then(Value::as_str)
            .map(String::from);
        let model = args.get("model").and_then(Value::as_str).map(String::from);
        let isolation = match args.get("isolation").and_then(Value::as_str) {
            Some(raw) => Some(IsolationMode::parse(raw)?),
            None => None,
        };
        let background = args.get("background").and_then(Value::as_bool);
        let persistent = args
            .get("persistent")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let max_turns = match args.get("max_turns") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| anyhow!("`max_turns` must be a positive integer"))?;
                if n == 0 || n > crate::runtime::MAX_SUBAGENT_TURNS {
                    bail!(
                        "`max_turns` must be between 1 and {} (got {n})",
                        crate::runtime::MAX_SUBAGENT_TURNS
                    );
                }
                Some(n)
            }
        };
        let max_cost_usd = match args.get("max_cost_usd") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let c = v
                    .as_f64()
                    .ok_or_else(|| anyhow!("`max_cost_usd` must be a positive number"))?;
                if !c.is_finite() || c <= 0.0 {
                    bail!("`max_cost_usd` must be a positive finite number (got {c})");
                }
                Some(c)
            }
        };
        let task_id = match args.get("task_id") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let id = v
                    .as_u64()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| anyhow!("`task_id` must be a positive integer"))?;
                Some(id)
            }
        };

        let req = SpawnRequest {
            name,
            prompt,
            profile,
            provider,
            model,
            isolation,
            background,
            persistent,
            max_turns,
            max_cost_usd,
            task_id,
            parent_call_id: Some(ctx.call_id.clone()),
        };

        let outcome = self.runtime.spawn_agent(req, &ctx.identity, cancel).await?;
        let child_ref = ChildTrajectoryRef {
            agent_id: outcome.agent_id.clone(),
            name: outcome.agent_id.clone(),
            role: if outcome.role.is_empty() {
                outcome.mode.as_str().to_string()
            } else {
                outcome.role.clone()
            },
            journal_relpath: format!("agents/{}/log/journal.jsonl", outcome.agent_id),
        };
        let text = serde_json::to_string_pretty(&outcome)?;
        Ok(ToolExecOutput::ok(text).with_child_refs(vec![child_ref]))
    }
}

pub struct ManageAgentTool {
    runtime: Arc<TeamRuntime>,
}

#[async_trait]
impl AgentTool for ManageAgentTool {
    fn name(&self) -> &str {
        "manage_agent"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "manage_agent".into(),
            description: "Inspect, wait for, or stop spawned subagents and persistent teammates (`list`, `status`, `wait`, `stop`).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "status", "wait", "stop"],
                        "description": "Operation to perform."
                    },
                    "agent_id": {
                        "type": "string",
                        "description": "Target agent ID (required for `status`, `wait`, `stop`)."
                    },
                    "timeout_s": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 3600,
                        "description": "Maximum seconds to wait for `wait` action (default: 120)."
                    },
                    "graceful": {
                        "type": "boolean",
                        "description": "For `stop` on a persistent teammate, send a cooperative `shutdown_request` before force-cancelling (default: true)."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        matches!(
            args.get("action").and_then(Value::as_str),
            Some("list" | "status" | "wait")
        )
    }

    async fn execute(
        &self,
        _ctx: &ToolExecContext,
        args: Value,
        cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        let action_str = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing required string field `action`"))?;

        let require_id = || -> Result<String> {
            args.get("agent_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .ok_or_else(|| anyhow!("`agent_id` is required for action `{action_str}`"))
        };

        let action = match action_str {
            "list" => ManageAction::List,
            "status" => ManageAction::Status {
                agent_id: require_id()?,
            },
            "wait" => ManageAction::Wait {
                agent_id: require_id()?,
                timeout_s: args.get("timeout_s").and_then(Value::as_u64).unwrap_or(120),
            },
            "stop" => ManageAction::Stop {
                agent_id: require_id()?,
                graceful: args
                    .get("graceful")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
            },
            other => bail!("unknown manage_agent action `{other}`"),
        };

        let output = self.runtime.manage_agent(action, cancel).await?;
        Ok(ToolExecOutput::ok(output))
    }
}

pub struct SendMessageTool {
    runtime: Arc<TeamRuntime>,
    depth: u8,
}

#[async_trait]
impl AgentTool for SendMessageTool {
    fn name(&self) -> &str {
        "send_message"
    }

    fn spec(&self) -> ToolSpec {
        let kinds: Vec<&str> = if self.depth == 0 {
            vec![
                "text",
                "task_assignment",
                "shutdown_request",
                "shutdown_response",
                "idle_notification",
            ]
        } else {
            vec![
                "text",
                "task_assignment",
                "shutdown_response",
                "idle_notification",
            ]
        };
        ToolSpec {
            name: "send_message".into(),
            description: "Send a message to another agent (`<agent_id>` or `lead`), broadcast to the team (`*`), auto-resume a finished one-shot subagent (stopped/failed agents are not auto-resumed), or message another live local Better session (`ipc:<session_id>`).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient: `<agent_id>`, `lead` (root session), `*` (broadcast), or `ipc:<session_id>`."
                    },
                    "content": {
                        "type": "string",
                        "description": "Message body (or reason for shutdown requests/responses)."
                    },
                    "kind": {
                        "type": "string",
                        "enum": kinds,
                        "description": "Optional structured message kind (default: `text`)."
                    },
                    "summary": {
                        "type": "string",
                        "description": "Optional short summary preview."
                    },
                    "task_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Required for `task_assignment`; optional for `idle_notification`."
                    },
                    "request_id": {
                        "type": "string",
                        "description": "Optional request ID for `shutdown_request` / `shutdown_response`."
                    },
                    "approve": {
                        "type": "boolean",
                        "description": "Approval flag for `shutdown_response` (default: true)."
                    }
                },
                "required": ["to", "content"],
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, _args: &Value) -> bool {
        true
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        let to = args
            .get("to")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing required string field `to`"))?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing required string field `content`"))?;
        let kind_str = args
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("text");
        let summary = args
            .get("summary")
            .and_then(Value::as_str)
            .map(String::from);

        let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
            "text" | "message" => MailboxKind::Text {
                text: content.to_string(),
                summary,
            },
            "task_assignment" => {
                let task_id = args
                    .get("task_id")
                    .and_then(Value::as_u64)
                    .filter(|n| *n > 0)
                    .ok_or_else(|| anyhow!("`task_id` is required for kind `task_assignment`"))?;
                MailboxKind::TaskAssignment {
                    task_id,
                    subject: content.to_string(),
                }
            }
            "shutdown_request" => {
                if ctx.identity.depth > 0 {
                    bail!("only the root leader session may send `shutdown_request`");
                }
                MailboxKind::ShutdownRequest {
                    request_id: args
                        .get("request_id")
                        .and_then(Value::as_str)
                        .map(String::from)
                        .unwrap_or_else(|| Uuid::new_v4().to_string()),
                    reason: content.to_string(),
                }
            }
            "shutdown_response" => MailboxKind::ShutdownResponse {
                request_id: args
                    .get("request_id")
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or_else(|| Uuid::new_v4().to_string()),
                approve: args.get("approve").and_then(Value::as_bool).unwrap_or(true),
                reason: Some(content.to_string()),
            },
            "idle_notification" => MailboxKind::IdleNotification {
                summary: summary.or_else(|| Some(content.to_string())),
                completed_task_id: args.get("task_id").and_then(Value::as_u64),
            },
            other => bail!("invalid mailbox message kind `{other}`"),
        };

        let sender = &ctx.identity.name;
        let out = self.runtime.send_message(sender, to, kind).await?;
        let mut child_refs = Vec::new();
        if let Some(snap) = self.runtime.list_agents().await.into_iter().find(|s| s.agent_id == to) {
            child_refs.push(ChildTrajectoryRef {
                agent_id: snap.agent_id.clone(),
                name: snap.agent_id.clone(),
                role: snap.role,
                journal_relpath: format!("agents/{}/log/journal.jsonl", snap.agent_id),
            });
        }
        Ok(ToolExecOutput::ok(out).with_child_refs(child_refs))
    }
}

pub struct TaskBoardTool {
    runtime: Arc<TeamRuntime>,
}

#[async_trait]
impl AgentTool for TaskBoardTool {
    fn name(&self) -> &str {
        "task_board"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "task_board".into(),
            description: "Inspect or update the shared persistent DAG task board (`list`, `get`, `create`, `claim`, `claim_next`, `update`, `delete`).".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "get", "create", "claim", "claim_next", "update", "delete"],
                        "description": "Task board operation."
                    },
                    "task_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Task ID (required for `get`, `claim`, `update`, `delete`)."
                    },
                    "subject": {
                        "type": "string",
                        "description": "Short task title (required for `create`, optional for `update`)."
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed task instructions (optional for `create`/`update`)."
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                        "description": "New status for `update`. Setting `in_progress` requires an `owner` (or use `claim`); setting `pending` automatically clears `owner`."
                    },
                    "owner": {
                        "type": "string",
                        "description": "Optional owner slug override; defaults to the caller's slug (`lead` for the root session) in `claim`/`claim_next`, or empty string `\"\"` to clear owner in `update`. Subagents may only pass their own slug or `\"\"`."
                    },
                    "blocked_by": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "description": "Task IDs that must complete before this task becomes ready (for `create` or adding dependencies in `update`)."
                    },
                    "blocks": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 1 },
                        "description": "Downstream task IDs blocked by this task (for `update`)."
                    },
                    "result": {
                        "type": "string",
                        "description": "Optional completion summary text (for `update`)."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        matches!(args.get("action").and_then(Value::as_str), Some("list" | "get"))
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("missing required string field `action`"))?;

        let board = self.runtime.task_board();
        match action {
            "list" => Ok(ToolExecOutput::ok(board.format_human().await?)),
            "get" => {
                let id = require_task_id(&args, "get")?;
                let task = board
                    .get_task(id)
                    .await?
                    .ok_or_else(|| anyhow!("task #{id} not found"))?;
                Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&task)?))
            }
            "create" => {
                let subject = args
                    .get("subject")
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("`subject` is required for `create`"))?;
                let description = args
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let blocked_by = parse_u64_array(args.get("blocked_by"))?;
                let task = board
                    .create_task(
                        self.runtime.redact(subject),
                        self.runtime.redact(description),
                        &blocked_by,
                    )
                    .await?;
                self.runtime.notify_task_board_changed(
                    task.id,
                    task.status.as_str(),
                    task.owner.clone(),
                );
                Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&task)?))
            }
            "claim" => {
                let id = require_task_id(&args, "claim")?;
                let requested_owner = args
                    .get("owner")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if ctx.identity.depth > 0
                    && let Some(other) = requested_owner
                    && other != ctx.identity.name
                {
                    bail!(
                        "subagent `{}` cannot claim task #{id} on behalf of `{other}`",
                        ctx.identity.name
                    );
                }
                let owner = requested_owner.unwrap_or(&ctx.identity.name);
                let outcome = board
                    .claim_task(id, owner, Some(self.runtime.session_id()), false)
                    .await?;
                match outcome {
                    ClaimOutcome::Claimed(task) => {
                        self.runtime.notify_task_board_changed(
                            task.id,
                            task.status.as_str(),
                            task.owner.clone(),
                        );
                        Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&*task)?))
                    }
                    ClaimOutcome::NotFound => {
                        Ok(ToolExecOutput::err(format!("task #{id} not found")))
                    }
                    ClaimOutcome::AlreadyCompleted => {
                        Ok(ToolExecOutput::err(format!("task #{id} is already completed")))
                    }
                    ClaimOutcome::Blocked {
                        unresolved_blockers,
                    } => Ok(ToolExecOutput::err(format!(
                        "task #{id} is blocked by unfinished tasks: {unresolved_blockers:?}"
                    ))),
                    ClaimOutcome::AlreadyClaimed { owner } => Ok(ToolExecOutput::err(format!(
                        "task #{id} is already claimed by `{owner}`"
                    ))),
                    ClaimOutcome::AgentBusy { active_task_id } => Ok(ToolExecOutput::err(format!(
                        "agent `{owner}` already owns active task #{active_task_id}"
                    ))),
                }
            }
            "claim_next" => {
                let requested_owner = args
                    .get("owner")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if ctx.identity.depth > 0
                    && let Some(other) = requested_owner
                    && other != ctx.identity.name
                {
                    bail!(
                        "subagent `{}` cannot claim tasks on behalf of `{other}`",
                        ctx.identity.name
                    );
                }
                let owner = requested_owner.unwrap_or(&ctx.identity.name);
                let empty = std::collections::HashSet::new();
                match board
                    .claim_next_available_filtered(
                        owner,
                        Some(self.runtime.session_id()),
                        true,
                        &empty,
                    )
                    .await?
                {
                    crate::storage::ClaimNextOutcome::Claimed(task) => {
                        self.runtime.notify_task_board_changed(
                            task.id,
                            task.status.as_str(),
                            task.owner.clone(),
                        );
                        Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&task)?))
                    }
                    crate::storage::ClaimNextOutcome::AgentBusy { active_task_id } => {
                        Ok(ToolExecOutput::ok(format!(
                            "Agent `{owner}` already owns in-progress task #{active_task_id}; complete or release it before claiming another."
                        )))
                    }
                    crate::storage::ClaimNextOutcome::NoneReady => Ok(ToolExecOutput::ok(
                        "No ready unblocked pending tasks available.",
                    )),
                }
            }
            "update" => {
                let id = require_task_id(&args, "update")?;
                let status = match args.get("status").and_then(Value::as_str) {
                    Some(raw) => Some(parse_task_status(raw)?),
                    None => None,
                };
                let owner = args.get("owner").and_then(Value::as_str).map(|s| {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed.to_string())
                    }
                });
                if ctx.identity.depth > 0
                    && let Some(Some(ref new_owner)) = owner
                    && new_owner != &ctx.identity.name
                {
                    bail!(
                        "subagent `{}` cannot reassign task #{id} owner to `{new_owner}`",
                        ctx.identity.name
                    );
                }
                let owner_session_id = owner.as_ref().map(|opt| {
                    opt.as_ref()
                        .map(|_| self.runtime.session_id().to_string())
                });
                let patch = TaskPatch {
                    subject: args
                        .get("subject")
                        .and_then(Value::as_str)
                        .map(|s| self.runtime.redact(s)),
                    description: args
                        .get("description")
                        .and_then(Value::as_str)
                        .map(|s| self.runtime.redact(s)),
                    status,
                    owner,
                    owner_session_id,
                    result: args
                        .get("result")
                        .and_then(Value::as_str)
                        .map(|s| self.runtime.redact(s)),
                    add_blocks: parse_u64_array(args.get("blocks"))?,
                    add_blocked_by: parse_u64_array(args.get("blocked_by"))?,
                };
                let task = board.update_task(id, patch).await?;
                self.runtime.notify_task_board_changed(
                    task.id,
                    task.status.as_str(),
                    task.owner.clone(),
                );
                Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&task)?))
            }
            "delete" => {
                let id = require_task_id(&args, "delete")?;
                let deleted = board.delete_task(id).await?;
                if deleted {
                    self.runtime.notify_task_board_changed(id, "deleted", None);
                    Ok(ToolExecOutput::ok(format!("Deleted task #{id}.")))
                } else {
                    Ok(ToolExecOutput::err(format!("task #{id} not found")))
                }
            }
            other => bail!("unknown task_board action `{other}`"),
        }
    }
}

fn require_task_id(args: &Value, action: &str) -> Result<u64> {
    args.get("task_id")
        .and_then(Value::as_u64)
        .filter(|id| *id > 0)
        .ok_or_else(|| anyhow!("positive integer `task_id` is required for `{action}`"))
}

fn parse_u64_array(val: Option<&Value>) -> Result<Vec<u64>> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    let arr = v
        .as_array()
        .ok_or_else(|| anyhow!("expected array of positive task IDs"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item
            .as_u64()
            .filter(|n| *n > 0)
            .ok_or_else(|| anyhow!("task dependency ID must be a positive integer"))?;
        out.push(id);
    }
    Ok(out)
}

fn parse_task_status(raw: &str) -> Result<TaskStatus> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pending" => Ok(TaskStatus::Pending),
        "in_progress" => Ok(TaskStatus::InProgress),
        "completed" => Ok(TaskStatus::Completed),
        other => bail!("invalid task status `{other}` (expected `pending`, `in_progress`, or `completed`)"),
    }
}
