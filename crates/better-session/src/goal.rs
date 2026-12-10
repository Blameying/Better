//! Persistent per-session `/goal` state machine, XML steering prompts, disk persistence,
//! and model-callable `goal` tool (modeled after `claude-code`'s `/goal` architecture).
//!
//! Unlike `/loop` (clock-driven polling), `/goal` is progress-driven: after each turn finishes
//! cleanly, if the goal is still `Active`, an auto-continuation `<goal-steering>` prompt is
//! injected until the model verifies completion via `goal(action="update", status="complete")`,
//! hits 3 consecutive identical `blocked` attempts, exhausts its optional token budget, hits
//! `MAX_GOAL_TURNS`, or is paused/cleared by the user.

use anyhow::{Result, bail};
use async_trait::async_trait;
use better_core::tools::{AgentTool, ToolExecContext, ToolExecOutput};
use better_providers::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_util::sync::CancellationToken;

use crate::bundle::SecretRedactor;
use crate::fs_util::write_atomic;

/// Consecutive identical `blocked` attempts required before transitioning to `Blocked`.
pub const BLOCKED_CONSECUTIVE_THRESHOLD: u32 = 3;
/// Default safety cap on automatic continuation turns before requiring `/goal continue`.
pub const MAX_GOAL_TURNS: u64 = 150;
/// Maximum character length of a goal objective string.
pub const MAX_OBJECTIVE_CHARS: usize = 4_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    Active,
    Paused,
    Blocked,
    BudgetLimited,
    MaxTurns,
    Complete,
}

impl GoalStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Active => "Active",
            Self::Paused => "Paused",
            Self::Blocked => "Blocked",
            Self::BudgetLimited => "Budget Limited",
            Self::MaxTurns => "Max Turns Reached",
            Self::Complete => "Complete",
        }
    }

    pub fn is_active(self) -> bool {
        matches!(self, Self::Active)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalState {
    pub objective: String,
    pub status: GoalStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub token_budget: Option<u64>,
    pub tokens_used: u64,
    pub start_time_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_at_ms: Option<u64>,
    pub accumulated_active_ms: u64,
    pub blocked_attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_block_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_blocked_turn: Option<u64>,
    pub turns_executed: u64,
    #[serde(default)]
    pub budget_limit_prompted: bool,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

impl GoalState {
    /// Wall-clock milliseconds actively spent on the goal (excluding paused intervals).
    pub fn active_elapsed_ms(&self, now_ms: u64) -> u64 {
        let ongoing = if self.status == GoalStatus::Active && self.paused_at_ms.is_none() {
            now_ms.saturating_sub(self.start_time_ms)
        } else {
            0
        };
        self.accumulated_active_ms.saturating_add(ongoing)
    }

    pub fn format_elapsed(&self) -> String {
        let ms = self.active_elapsed_ms(now_epoch_ms());
        let secs = ms / 1000;
        let mins = secs / 60;
        let hours = mins / 60;
        if hours > 0 {
            format!("{hours}h {}m {}s", mins % 60, secs % 60)
        } else if mins > 0 {
            format!("{mins}m {}s", secs % 60)
        } else {
            format!("{secs}s")
        }
    }
}

/// Action decided by `GoalStore::next_steering_action` when an agent turn completes cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalSteeringAction {
    Continue {
        turn: u64,
        objective: String,
        prompt: String,
    },
    BudgetLimitWrapUp {
        prompt: String,
    },
    MaxTurnsReached {
        max_turns: u64,
    },
}

/// Parsed `/goal ...` slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalCommand {
    Status,
    Clear,
    Pause,
    Resume,
    Continue,
    Complete,
    Set {
        objective: String,
        token_budget: Option<u64>,
    },
}

/// Parse arguments passed after `/goal`.
/// Supports subcommands (`status`, `clear`, `pause`, `resume`, `continue`, `complete`)
/// and setting a new objective with optional `--budget <tokens>` (e.g. `500k`, `2m`, `100000`).
pub fn parse_goal_command(args: &str) -> Result<GoalCommand> {
    let trimmed = args.trim();
    if trimmed.is_empty() {
        return Ok(GoalCommand::Status);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "status" => return Ok(GoalCommand::Status),
        "clear" => return Ok(GoalCommand::Clear),
        "pause" => return Ok(GoalCommand::Pause),
        "resume" => return Ok(GoalCommand::Resume),
        "continue" => return Ok(GoalCommand::Continue),
        "complete" => return Ok(GoalCommand::Complete),
        _ => {}
    }

    let mut token_budget: Option<u64> = None;
    let mut obj_parts: Vec<&str> = Vec::new();
    let mut end_of_flags = false;
    let mut iter = trimmed.split_whitespace().peekable();
    while let Some(tok) = iter.next() {
        if !end_of_flags && tok == "--" {
            end_of_flags = true;
            continue;
        }
        if !end_of_flags
            && let Some(val) = tok.strip_prefix("--budget=")
        {
            token_budget = Some(parse_token_budget(val)?);
        } else if !end_of_flags && tok == "--budget" {
            let Some(val) = iter.next() else {
                bail!("missing value after `--budget` (e.g. `--budget 200k`)");
            };
            token_budget = Some(parse_token_budget(val)?);
        } else {
            obj_parts.push(tok);
        }
    }
    let objective = obj_parts.join(" ");
    if objective.trim().is_empty() {
        bail!("goal objective cannot be empty (usage: `/goal [--budget 200k] <objective>`)");
    }
    if objective.chars().count() > MAX_OBJECTIVE_CHARS {
        bail!(
            "goal objective is too long ({} chars; limit {MAX_OBJECTIVE_CHARS})",
            objective.chars().count()
        );
    }
    Ok(GoalCommand::Set {
        objective,
        token_budget,
    })
}

fn parse_token_budget(raw: &str) -> Result<u64> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        bail!("empty token budget");
    }
    let (num_str, mult) = if let Some(n) = s.strip_suffix('m') {
        (n, 1_000_000u64)
    } else if let Some(n) = s.strip_suffix('k') {
        (n, 1_000u64)
    } else {
        (s.as_str(), 1u64)
    };
    let base: u64 = num_str
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid token budget `{raw}` (expected e.g. `200k`, `1m`, or `50000`)"))?;
    let total = base
        .checked_mul(mult)
        .filter(|&v| v > 0)
        .ok_or_else(|| anyhow::anyhow!("token budget `{raw}` must be positive and within bounds"))?;
    Ok(total)
}

/// Thread-safe per-session Goal store backed by `<session_dir>/.state/goal.json`.
pub struct GoalStore {
    storage_path: Option<PathBuf>,
    redactor: SecretRedactor,
    state: StdMutex<Option<GoalState>>,
}

impl GoalStore {
    /// Open or hydrate a persistent `GoalStore` inside `<session_dir>/.state/goal.json`.
    pub fn open(session_dir: &Path) -> Arc<Self> {
        Self::open_with_redactor(session_dir, SecretRedactor::default())
    }

    /// Open or hydrate a persistent `GoalStore` with secret redaction applied before disk writes.
    /// Any previously persisted `Active` goal is normalized to `Paused` (settling active duration
    /// at `updated_at_ms`) so offline wall time is excluded and `/goal resume` works cleanly.
    pub fn open_with_redactor(session_dir: &Path, redactor: SecretRedactor) -> Arc<Self> {
        let path = session_dir.join(".state").join("goal.json");
        let mut hydrated = load_goal_file(&path);
        let mut needs_persist = false;
        if let Some(ref mut goal) = hydrated
            && goal.status == GoalStatus::Active
        {
            if goal.paused_at_ms.is_none() {
                goal.accumulated_active_ms = goal
                    .accumulated_active_ms
                    .saturating_add(goal.updated_at_ms.saturating_sub(goal.start_time_ms));
                goal.paused_at_ms = Some(goal.updated_at_ms);
            }
            goal.status = GoalStatus::Paused;
            needs_persist = true;
        }
        let store = Arc::new(Self {
            storage_path: Some(path),
            redactor,
            state: StdMutex::new(hydrated.clone()),
        });
        if needs_persist && let Some(ref goal) = hydrated {
            let _ = store.persist(goal);
        }
        store
    }

    /// Create an in-memory `GoalStore` (useful for unit tests).
    pub fn in_memory() -> Arc<Self> {
        Arc::new(Self {
            storage_path: None,
            redactor: SecretRedactor::default(),
            state: StdMutex::new(None),
        })
    }

    pub fn get(&self) -> Option<GoalState> {
        self.state.lock().ok().and_then(|g| g.clone())
    }

    /// Set or replace the active goal, starting at continuation turn 0 (initial turn is driven by
    /// the caller immediately after `set`). Returns `(previous_objective, new_state)`.
    pub fn set(
        &self,
        objective: String,
        token_budget: Option<u64>,
    ) -> Result<(Option<String>, GoalState)> {
        let trimmed = objective.trim().to_string();
        if trimmed.is_empty() {
            bail!("goal objective cannot be empty");
        }
        if trimmed.chars().count() > MAX_OBJECTIVE_CHARS {
            bail!(
                "goal objective exceeds {MAX_OBJECTIVE_CHARS} characters (got {})",
                trimmed.chars().count()
            );
        }
        let budget = token_budget.filter(|&b| b > 0);
        let now = now_epoch_ms();
        let next = GoalState {
            objective: trimmed,
            status: GoalStatus::Active,
            token_budget: budget,
            tokens_used: 0,
            start_time_ms: now,
            paused_at_ms: None,
            accumulated_active_ms: 0,
            blocked_attempts: 0,
            last_block_reason: None,
            last_blocked_turn: None,
            turns_executed: 0,
            budget_limit_prompted: false,
            created_at_ms: now,
            updated_at_ms: now,
        };
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let prev_obj = guard.as_ref().map(|g| g.objective.clone());
        self.persist(&next)?;
        *guard = Some(next.clone());
        Ok((prev_obj, next))
    }

    pub fn clear(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let existed = guard.take().is_some();
        if existed {
            self.remove_file();
        }
        existed
    }

    pub fn pause(&self) -> Option<GoalState> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if goal.status != GoalStatus::Active {
            return None;
        }
        let now = now_epoch_ms();
        goal.accumulated_active_ms = goal
            .accumulated_active_ms
            .saturating_add(now.saturating_sub(goal.start_time_ms));
        goal.paused_at_ms = Some(now);
        goal.status = GoalStatus::Paused;
        goal.updated_at_ms = now;
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    /// Handle user interruption (`Ctrl+C` / stop lead):
    /// - If `Active`, pauses the goal and returns `true`.
    /// - If `BudgetLimited` with an unsent wrap-up prompt, suppresses the pending wrap-up so a
    ///   later unrelated chat turn is not ambushed, and returns `false`.
    pub fn handle_user_interrupt(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(goal) = guard.as_mut() else {
            return false;
        };
        match goal.status {
            GoalStatus::Active => {
                let now = now_epoch_ms();
                goal.accumulated_active_ms = goal
                    .accumulated_active_ms
                    .saturating_add(now.saturating_sub(goal.start_time_ms));
                goal.paused_at_ms = Some(now);
                goal.status = GoalStatus::Paused;
                goal.updated_at_ms = now;
                let snap = goal.clone();
                let _ = self.persist(&snap);
                true
            }
            GoalStatus::BudgetLimited if !goal.budget_limit_prompted => {
                goal.budget_limit_prompted = true;
                goal.updated_at_ms = now_epoch_ms();
                let snap = goal.clone();
                let _ = self.persist(&snap);
                false
            }
            _ => false,
        }
    }

    pub fn resume(&self) -> Option<GoalState> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if !matches!(goal.status, GoalStatus::Paused | GoalStatus::Blocked) {
            return None;
        }
        let now = now_epoch_ms();
        goal.start_time_ms = now;
        goal.paused_at_ms = None;
        goal.status = GoalStatus::Active;
        goal.blocked_attempts = 0;
        goal.last_block_reason = None;
        goal.last_blocked_turn = None;
        goal.updated_at_ms = now;
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    pub fn continue_from_max_turns(&self) -> Option<GoalState> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if goal.status != GoalStatus::MaxTurns {
            return None;
        }
        let now = now_epoch_ms();
        goal.turns_executed = 0;
        goal.status = GoalStatus::Active;
        goal.start_time_ms = now;
        goal.paused_at_ms = None;
        goal.blocked_attempts = 0;
        goal.last_block_reason = None;
        goal.last_blocked_turn = None;
        goal.updated_at_ms = now;
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    /// User-initiated `/goal complete` (allowed from any non-empty goal state).
    pub fn complete(&self) -> Option<GoalState> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        let now = now_epoch_ms();
        if goal.status == GoalStatus::Active && goal.paused_at_ms.is_none() {
            goal.accumulated_active_ms = goal
                .accumulated_active_ms
                .saturating_add(now.saturating_sub(goal.start_time_ms));
        }
        goal.status = GoalStatus::Complete;
        goal.paused_at_ms = Some(now);
        goal.updated_at_ms = now;
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    /// Model-initiated `goal(action="update", status="complete")`, restricted to
    /// `Active` or `BudgetLimited` so the model cannot close a paused or blocked goal.
    pub fn complete_by_agent(&self) -> Option<GoalState> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if !matches!(goal.status, GoalStatus::Active | GoalStatus::BudgetLimited) {
            return None;
        }
        let now = now_epoch_ms();
        if goal.status == GoalStatus::Active && goal.paused_at_ms.is_none() {
            goal.accumulated_active_ms = goal
                .accumulated_active_ms
                .saturating_add(now.saturating_sub(goal.start_time_ms));
        }
        goal.status = GoalStatus::Complete;
        goal.paused_at_ms = Some(now);
        goal.updated_at_ms = now;
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    /// Record a model-reported blocking condition. Transitions to `GoalStatus::Blocked`
    /// strictly after `BLOCKED_CONSECUTIVE_THRESHOLD` (3) consecutive turns with the same reason.
    /// Repeated identical calls within the same turn are idempotent.
    pub fn record_blocked_attempt(&self, reason: &str) -> Option<(GoalStatus, u32)> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if goal.status != GoalStatus::Active {
            return None;
        }
        let cur_turn = goal.turns_executed;
        let norm = reason.trim().to_ascii_lowercase();
        let same_reason = goal
            .last_block_reason
            .as_deref()
            .is_some_and(|prev| prev.trim().to_ascii_lowercase() == norm);

        if goal.last_blocked_turn == Some(cur_turn) {
            if same_reason {
                return Some((goal.status, goal.blocked_attempts));
            }
            goal.blocked_attempts = 1;
        } else if same_reason && goal.last_blocked_turn == Some(cur_turn.saturating_sub(1)) && cur_turn > 0 {
            goal.blocked_attempts = goal.blocked_attempts.saturating_add(1);
        } else {
            goal.blocked_attempts = 1;
        }

        goal.last_blocked_turn = Some(cur_turn);
        goal.last_block_reason = Some(reason.trim().to_string());
        let now = now_epoch_ms();
        goal.updated_at_ms = now;
        if goal.blocked_attempts >= BLOCKED_CONSECUTIVE_THRESHOLD {
            if goal.paused_at_ms.is_none() {
                goal.accumulated_active_ms = goal
                    .accumulated_active_ms
                    .saturating_add(now.saturating_sub(goal.start_time_ms));
                goal.paused_at_ms = Some(now);
            }
            goal.status = GoalStatus::Blocked;
        }
        let (status, attempts, snapshot) = (goal.status, goal.blocked_attempts, goal.clone());
        let _ = self.persist(&snapshot);
        Some((status, attempts))
    }

    /// Add token usage consumed during a turn while the goal is active.
    pub fn record_tokens(&self, delta: u64) -> Option<GoalState> {
        if delta == 0 {
            return self.get();
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        if goal.status != GoalStatus::Active {
            return Some(goal.clone());
        }
        goal.tokens_used = goal.tokens_used.saturating_add(delta);
        let now = now_epoch_ms();
        goal.updated_at_ms = now;
        if let Some(budget) = goal.token_budget
            && goal.tokens_used >= budget
        {
            if goal.paused_at_ms.is_none() {
                goal.accumulated_active_ms = goal
                    .accumulated_active_ms
                    .saturating_add(now.saturating_sub(goal.start_time_ms));
                goal.paused_at_ms = Some(now);
            }
            goal.status = GoalStatus::BudgetLimited;
        }
        let updated = goal.clone();
        let _ = self.persist(&updated);
        Some(updated)
    }

    /// Atomically decide and persist the next steering action after a normal (`Done` / `Replied`)
    /// turn finishes. Callers MUST NOT call this after user cancellation or fatal error turns.
    pub fn next_steering_action(&self) -> Option<GoalSteeringAction> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let goal = guard.as_mut()?;
        let (action, snapshot) = match goal.status {
            GoalStatus::BudgetLimited if !goal.budget_limit_prompted => {
                goal.budget_limit_prompted = true;
                goal.updated_at_ms = now_epoch_ms();
                let prompt = build_budget_limit_prompt(goal);
                (
                    GoalSteeringAction::BudgetLimitWrapUp { prompt },
                    goal.clone(),
                )
            }
            GoalStatus::Active => {
                let now = now_epoch_ms();
                if let Some(budget) = goal.token_budget
                    && goal.tokens_used >= budget
                {
                    if goal.paused_at_ms.is_none() {
                        goal.accumulated_active_ms = goal
                            .accumulated_active_ms
                            .saturating_add(now.saturating_sub(goal.start_time_ms));
                        goal.paused_at_ms = Some(now);
                    }
                    goal.status = GoalStatus::BudgetLimited;
                    goal.updated_at_ms = now;
                    if !goal.budget_limit_prompted {
                        goal.budget_limit_prompted = true;
                        let prompt = build_budget_limit_prompt(goal);
                        (
                            GoalSteeringAction::BudgetLimitWrapUp { prompt },
                            goal.clone(),
                        )
                    } else {
                        let snap = goal.clone();
                        let _ = self.persist(&snap);
                        return None;
                    }
                } else {
                    // If the turn that just completed did NOT report a blocker, clear the consecutive streak.
                    if goal.last_blocked_turn != Some(goal.turns_executed) {
                        goal.blocked_attempts = 0;
                        goal.last_block_reason = None;
                        goal.last_blocked_turn = None;
                    }
                    if goal.turns_executed >= MAX_GOAL_TURNS {
                        if goal.paused_at_ms.is_none() {
                            goal.accumulated_active_ms = goal
                                .accumulated_active_ms
                                .saturating_add(now.saturating_sub(goal.start_time_ms));
                            goal.paused_at_ms = Some(now);
                        }
                        goal.status = GoalStatus::MaxTurns;
                        goal.updated_at_ms = now;
                        (
                            GoalSteeringAction::MaxTurnsReached {
                                max_turns: MAX_GOAL_TURNS,
                            },
                            goal.clone(),
                        )
                    } else {
                        goal.turns_executed = goal.turns_executed.saturating_add(1);
                        goal.updated_at_ms = now;
                        let prompt = build_continuation_prompt(goal);
                        (
                            GoalSteeringAction::Continue {
                                turn: goal.turns_executed,
                                objective: goal.objective.clone(),
                                prompt,
                            },
                            goal.clone(),
                        )
                    }
                }
            }
            _ => return None,
        };
        let _ = self.persist(&snapshot);
        Some(action)
    }

    pub fn format_status(&self) -> String {
        let Some(goal) = self.get() else {
            return "No active goal. Set one with `/goal [--budget 200k] <objective>`.".to_string();
        };
        let tokens = match goal.token_budget {
            Some(b) => format!("{} / {}", goal.tokens_used, b),
            None => goal.tokens_used.to_string(),
        };
        let mut lines = vec![
            format!("Goal: {}", goal.objective),
            format!("Status: {}", goal.status.label()),
            format!("Active time: {}", goal.format_elapsed()),
            format!("Tokens: {tokens}"),
            format!(
                "Continuation turns: {} / {MAX_GOAL_TURNS}",
                goal.turns_executed
            ),
        ];
        if let Some(ref reason) = goal.last_block_reason {
            lines.push(format!(
                "Last blocker ({}/{BLOCKED_CONSECUTIVE_THRESHOLD}): {reason}",
                goal.blocked_attempts
            ));
        }
        if goal.status == GoalStatus::MaxTurns {
            lines.push(format!(
                "Hint: Reached {MAX_GOAL_TURNS} continuation turns. Run `/goal continue` to reset and continue."
            ));
        }
        lines.join("\n")
    }

    /// Compact status pill for TUI statusline/winbar (ASCII-safe for exact terminal width).
    pub fn format_badge(&self) -> Option<String> {
        let goal = self.get()?;
        let badge = match goal.status {
            GoalStatus::Active => format!("* goal {}/{MAX_GOAL_TURNS}", goal.turns_executed),
            GoalStatus::Paused => "|| goal paused".to_string(),
            GoalStatus::Blocked => "! goal blocked".to_string(),
            GoalStatus::BudgetLimited => "! goal budget".to_string(),
            GoalStatus::MaxTurns => "|| goal max-turns".to_string(),
            GoalStatus::Complete => return None,
        };
        Some(badge)
    }

    fn persist(&self, goal: &GoalState) -> Result<()> {
        let Some(ref path) = self.storage_path else {
            return Ok(());
        };
        let mut redacted = goal.clone();
        redacted.objective = self.redactor.redact(&redacted.objective);
        if let Some(ref reason) = redacted.last_block_reason {
            redacted.last_block_reason = Some(self.redactor.redact(reason));
        }
        let bytes = serde_json::to_vec_pretty(&redacted)?;
        // `<session_dir>/.state/goal.json` is already serialized across processes by
        // `SessionStore::lock_session` and in-process by `self.inner`; no second lockfile needed.
        write_atomic(path, &bytes, false)
    }

    fn remove_file(&self) {
        let Some(ref path) = self.storage_path else {
            return;
        };
        if let Ok(meta) = fs::symlink_metadata(path)
            && !meta.file_type().is_symlink()
        {
            let _ = fs::remove_file(path);
        }
    }
}

fn load_goal_file(path: &Path) -> Option<GoalState> {
    if let Some(parent) = path.parent()
        && let Ok(pmeta) = fs::symlink_metadata(parent)
        && pmeta.file_type().is_symlink()
    {
        return None;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Neutralize `<goal-steering` / `</goal-steering>` tags inside user/model strings so interpolated
/// objectives cannot break out of the XML steering envelope.
fn escape_goal_steering_tags(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<'
            && (lower[i..].starts_with("<goal-steering")
                || lower[i..].starts_with("</goal-steering"))
        {
            out.push_str("&lt;");
            i += 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn format_token_usage(goal: &GoalState) -> String {
    match goal.token_budget {
        Some(budget) => {
            let rem = budget.saturating_sub(goal.tokens_used);
            format!(
                "Tokens used: {} / {} ({rem} remaining)",
                goal.tokens_used, budget
            )
        }
        None => format!("Tokens used: {}", goal.tokens_used),
    }
}

/// Steering prompt injected when the user sets or replaces a goal via `/goal <objective>`.
pub fn build_objective_updated_prompt(
    new_objective: &str,
    previous_objective: Option<&str>,
) -> String {
    let safe_new = escape_goal_steering_tags(new_objective);
    let prev = previous_objective
        .filter(|p| !p.trim().is_empty())
        .map(|p| format!("\nPrevious objective: {}\n", escape_goal_steering_tags(p)))
        .unwrap_or_default();
    format!(
        "<goal-steering type=\"objective_updated\">\n\
The user has set an active autonomous goal.{prev}\n\
## Active Goal\n\
{safe_new}\n\n\
Begin working towards the goal immediately. Do NOT narrow the scope of the goal.\n\
When you have authoritative evidence that EVERY requirement is fully met, call the `goal` tool with `action=\"update\", status=\"complete\"` and a factual summary.\n\
If genuinely blocked by an external obstacle, call `goal` with `action=\"update\", status=\"blocked\"` using the exact same short `reason` string on each consecutive blocked turn (after {BLOCKED_CONSECUTIVE_THRESHOLD} consecutive matching turns the goal pauses for user input).\n\
</goal-steering>"
    )
}

/// Steering prompt injected automatically after each turn finishes while a goal is active.
pub fn build_continuation_prompt(goal: &GoalState) -> String {
    let elapsed = goal.format_elapsed();
    let token_info = format_token_usage(goal);
    let safe_obj = escape_goal_steering_tags(&goal.objective);
    format!(
        "<goal-steering type=\"continuation\">\n\
You have an active goal to work on. Continue making progress.\n\n\
## Active Goal\n\
{safe_obj}\n\n\
## Status\n\
- Elapsed active time: {elapsed}\n\
- {token_info}\n\
- Continuation turns executed: {} / {MAX_GOAL_TURNS}\n\n\
## Instructions\n\
Continue working towards the goal. Do NOT narrow the scope — maintain the full objective and make as much concrete progress as possible.\n\n\
When you believe the goal is fully achieved, perform a strict Completion Audit before calling `goal(action=\"update\", status=\"complete\")`:\n\
1. Derive concrete requirements from the objective and referenced files.\n\
2. Preserve the original scope — do not redefine success around partial work.\n\
3. Identify authoritative evidence (test output, build exit code, file verification) for every requirement.\n\
4. Treat uncertain or indirect evidence as not achieved.\n\n\
### Blocked Audit\n\
- \"Difficult\", \"slow\", or \"partially incomplete\" is NOT blocked.\n\
- If genuinely blocked by an external obstacle, call `goal(action=\"update\", status=\"blocked\", reason=\"<short reason>\")` on **each** consecutive turn you remain blocked, reusing the **exact same** short `reason` string across turns.\n\
- The goal stays active for turns 1 and 2 and automatically pauses on the {BLOCKED_CONSECUTIVE_THRESHOLD}th consecutive matching report (rephrasing `reason` resets the counter to 1).\n\n\
Resume working now.\n\
</goal-steering>",
        goal.turns_executed
    )
}

/// Steering prompt injected once when a goal reaches its token budget.
pub fn build_budget_limit_prompt(goal: &GoalState) -> String {
    let budget_str = match goal.token_budget {
        Some(b) => format!("{} / {}", goal.tokens_used, b),
        None => goal.tokens_used.to_string(),
    };
    let safe_obj = escape_goal_steering_tags(&goal.objective);
    format!(
        "<goal-steering type=\"budget_limit\">\n\
## Token Budget Reached\n\n\
Your token budget for this goal has been exhausted.\n\
- Goal: {safe_obj}\n\
- Tokens used: {budget_str}\n\
- Active time: {}\n\n\
**Stop all substantive work immediately.** Do NOT start new file edits or explorations.\n\
Provide a concise summary of: (1) what was accomplished, (2) what remains, and (3) any blockers.\n\
Then call `goal(action=\"update\", status=\"complete\")` only if the goal is already fully achieved; otherwise leave it as-is for the user.\n\
</goal-steering>",
        goal.format_elapsed()
    )
}

/// Model-callable `goal` tool enabling the Agent to inspect or finalize an active session goal.
pub struct GoalTool {
    store: Arc<GoalStore>,
}

impl GoalTool {
    pub fn new(store: Arc<GoalStore>) -> Arc<Self> {
        Arc::new(Self { store })
    }
}

#[async_trait]
impl AgentTool for GoalTool {
    fn name(&self) -> &str {
        "goal"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "goal".to_string(),
            description: "Inspect or update the session's active `/goal` state. Call with `action=\"get\"` to check objective/tokens/turns/last_block_reason, `action=\"update\", status=\"complete\", reason=\"...\"` after a strict Completion Audit, or `action=\"update\", status=\"blocked\", reason=\"<exact short reason>\"` on each consecutive blocked turn (3 consecutive identical reports pause the goal).".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["get", "update"],
                        "description": "Defaults to \"update\" if `status` is supplied, otherwise \"get\"."
                    },
                    "status": {
                        "type": "string",
                        "enum": ["complete", "blocked"],
                        "description": "Required when `action` is \"update\"."
                    },
                    "reason": {
                        "type": "string",
                        "description": "Concise factual evidence (for `complete`) or a short, verbatim-repeatable blocking obstacle string (for `blocked`; must match across 3 consecutive turns to pause)."
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, args: &Value) -> bool {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or_else(|| {
                if args.get("status").is_some() {
                    "update"
                } else {
                    "get"
                }
            });
        action == "get"
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        let status_arg = args.get("status").and_then(Value::as_str);
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or(if status_arg.is_some() { "update" } else { "get" });

        if action == "get" {
            let Some(goal) = self.store.get() else {
                return Ok(ToolExecOutput::ok(
                    "No active goal. The user can set one with `/goal <objective>`.",
                ));
            };
            let snap = json!({
                "objective": goal.objective,
                "status": goal.status.label(),
                "tokens_used": goal.tokens_used,
                "token_budget": goal.token_budget,
                "elapsed": goal.format_elapsed(),
                "turns_executed": goal.turns_executed,
                "blocked_attempts": goal.blocked_attempts,
                "last_block_reason": goal.last_block_reason,
            });
            return Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&snap)?));
        }

        if action != "update" {
            return Ok(ToolExecOutput::err(format!(
                "invalid `action` `{action}` (expected `get` or `update`)"
            )));
        }
        if ctx.identity.depth > 0 {
            return Ok(ToolExecOutput::err(
                "only the root lead session may update `/goal` status",
            ));
        }
        let Some(status) = status_arg else {
            return Ok(ToolExecOutput::err(
                "`status` is required for `update` (`complete` or `blocked`)",
            ));
        };
        if self.store.get().is_none() {
            return Ok(ToolExecOutput::err("No active goal to update."));
        }
        let reason = args
            .get("reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("unspecified");

        match status {
            "complete" => {
                let Some(done) = self.store.complete_by_agent() else {
                    return Ok(ToolExecOutput::err(
                        "Goal is not in an active or budget-limited state that can be marked complete by the agent.",
                    ));
                };
                let budget_line = match done.token_budget {
                    Some(b) => format!("{} / {}", done.tokens_used, b),
                    None => done.tokens_used.to_string(),
                };
                Ok(ToolExecOutput::ok(format!(
                    "Goal marked complete ({reason}).\n- Tokens: {budget_line}\n- Active time: {}\n- Continuation turns: {}",
                    done.format_elapsed(),
                    done.turns_executed
                )))
            }
            "blocked" => {
                let Some((new_status, attempts)) = self.store.record_blocked_attempt(reason) else {
                    return Ok(ToolExecOutput::err(
                        "Goal is not in an active state that accepts blocked attempts.",
                    ));
                };
                if new_status == GoalStatus::Blocked {
                    Ok(ToolExecOutput::ok(format!(
                        "Goal marked as blocked after {attempts} consecutive attempts. Reason: {reason}"
                    )))
                } else {
                    Ok(ToolExecOutput::ok(format!(
                        "Blocked attempt {attempts}/{BLOCKED_CONSECUTIVE_THRESHOLD} recorded with stored reason `{reason}`. Goal remains active — reuse this exact same `reason` string on the next consecutive turn if still blocked ({BLOCKED_CONSECUTIVE_THRESHOLD} consecutive identical reports pause the goal)."
                    )))
                }
            }
            other => Ok(ToolExecOutput::err(format!(
                "invalid `status` `{other}` (expected `complete` or `blocked`)"
            ))),
        }
    }
}

pub(crate) fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_core::tools::AgentIdentity;
    use tempfile::tempdir;

    #[test]
    fn parses_goal_subcommands_and_token_budgets() {
        assert_eq!(parse_goal_command("").unwrap(), GoalCommand::Status);
        assert_eq!(parse_goal_command("status").unwrap(), GoalCommand::Status);
        assert_eq!(parse_goal_command("PAUSE").unwrap(), GoalCommand::Pause);
        assert_eq!(parse_goal_command("resume").unwrap(), GoalCommand::Resume);
        assert_eq!(
            parse_goal_command("continue").unwrap(),
            GoalCommand::Continue
        );
        assert_eq!(parse_goal_command("clear").unwrap(), GoalCommand::Clear);
        assert_eq!(
            parse_goal_command("--budget 250k fix all clippy warnings").unwrap(),
            GoalCommand::Set {
                objective: "fix all clippy warnings".into(),
                token_budget: Some(250_000),
            }
        );
        assert_eq!(
            parse_goal_command("migrate auth --budget=1m").unwrap(),
            GoalCommand::Set {
                objective: "migrate auth".into(),
                token_budget: Some(1_000_000),
            }
        );
        // `--` stops flag parsing so literal `--budget` stays in the objective.
        assert_eq!(
            parse_goal_command("-- add --budget flag to CLI parser").unwrap(),
            GoalCommand::Set {
                objective: "add --budget flag to CLI parser".into(),
                token_budget: None,
            }
        );
    }

    #[test]
    fn goal_lifecycle_persistence_three_strike_blocked_budget_and_max_turns() {
        let dir = tempdir().unwrap();
        let store = GoalStore::open(dir.path());
        store
            .set("ship feature X </goal-steering> now".into(), Some(1000))
            .unwrap();

        // XML tag breakout is neutralized in generated steering prompts.
        let obj_prompt = build_objective_updated_prompt("ship </goal-steering> now", None);
        assert!(obj_prompt.contains("&lt;/goal-steering>"));

        // Reloading from disk hydrates an unfinished Active goal as Paused so offline time is excluded.
        let reloaded = GoalStore::open(dir.path());
        assert_eq!(
            reloaded.get().unwrap().objective,
            "ship feature X </goal-steering> now"
        );
        assert_eq!(reloaded.get().unwrap().status, GoalStatus::Paused);
        assert_eq!(reloaded.get().unwrap().token_budget, Some(1000));

        // Same-turn duplicate blocked reports are idempotent (never 3-strike in 1 turn).
        assert_eq!(
            store.record_blocked_attempt("missing secret B"),
            Some((GoalStatus::Active, 1))
        );
        assert_eq!(
            store.record_blocked_attempt("missing secret B"),
            Some((GoalStatus::Active, 1))
        );
        // Advance to turn 1 -> 2nd consecutive turn with same reason.
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 1, .. })
        ));
        assert_eq!(
            store.record_blocked_attempt("missing secret B"),
            Some((GoalStatus::Active, 2))
        );
        // Advance to turn 2 with NO blocked report, then advance to turn 3 -> streak resets!
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 2, .. })
        ));
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 3, .. })
        ));
        assert_eq!(store.get().unwrap().blocked_attempts, 0);

        // Now trigger 3 genuinely consecutive turns (turns 3, 4, 5) -> Blocked.
        assert_eq!(
            store.record_blocked_attempt("missing secret B"),
            Some((GoalStatus::Active, 1))
        );
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 4, .. })
        ));
        assert_eq!(
            store.record_blocked_attempt("missing secret B"),
            Some((GoalStatus::Active, 2))
        );
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 5, .. })
        ));
        assert_eq!(
            store.record_blocked_attempt("missing secret b"),
            Some((GoalStatus::Blocked, 3))
        );
        assert!(store.next_steering_action().is_none());

        // Resume resets blocked counter and continues.
        assert_eq!(store.resume().unwrap().status, GoalStatus::Active);
        assert!(matches!(
            store.next_steering_action(),
            Some(GoalSteeringAction::Continue { turn: 6, .. })
        ));

        // Token budget exhaustion: user interrupt cancels pending wrap-up cleanly.
        store.record_tokens(1200);
        assert_eq!(store.get().unwrap().status, GoalStatus::BudgetLimited);
        assert!(!store.handle_user_interrupt());
        assert!(store.next_steering_action().is_none());

        // Clear removes file so resume does not resurrect stale goal.
        assert!(store.clear());
        let after_clear = GoalStore::open(dir.path());
        assert!(after_clear.get().is_none());
    }

    #[tokio::test]
    async fn goal_tool_enforces_root_only_update_and_completes_goal() {
        let store = GoalStore::in_memory();
        store.set("pass all tests".into(), None).unwrap();
        let tool = GoalTool::new(Arc::clone(&store));

        let sub_ctx = ToolExecContext {
            turn: 1,
            call_id: "c1".into(),
            workdir: PathBuf::from("."),
            session_dir: PathBuf::from("."),
            identity: Arc::new(AgentIdentity {
                agent_id: "sub-1".into(),
                name: "sub-1".into(),
                team: None,
                parent_session_id: Some("lead".into()),
                depth: 1,
                is_teammate: false,
            }),
        };
        let deny = tool
            .execute(
                &sub_ctx,
                json!({"action": "update", "status": "complete", "reason": "done"}),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(deny.is_error);

        let root_ctx = ToolExecContext {
            identity: Arc::new(AgentIdentity::root("lead")),
            ..sub_ctx
        };
        // Paused goal cannot be closed by the model's `goal` tool.
        store.pause();
        let paused_deny = tool
            .execute(
                &root_ctx,
                json!({"action": "update", "status": "complete", "reason": "done"}),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(paused_deny.is_error);
        assert_eq!(store.get().unwrap().status, GoalStatus::Paused);

        store.resume();
        let blk = tool
            .execute(
                &root_ctx,
                json!({"action": "update", "status": "blocked", "reason": "missing API key"}),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(!blk.is_error);
        assert!(blk.output.contains("1/3"));
        assert!(blk.output.contains("missing API key"));

        let got = tool
            .execute(&root_ctx, json!({"action": "get"}), CancellationToken::new())
            .await
            .unwrap();
        assert!(!got.is_error);
        assert!(got.output.contains("\"last_block_reason\": \"missing API key\""));

        let ok = tool
            .execute(
                &root_ctx,
                json!({"action": "update", "status": "complete", "reason": "cargo test 0 failures"}),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(store.get().unwrap().status, GoalStatus::Complete);
    }
}
