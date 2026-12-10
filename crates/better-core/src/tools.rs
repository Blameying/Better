use async_trait::async_trait;
use better_protocol::ChildTrajectoryRef;
use better_providers::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::{Arc, Mutex as StdMutex};
use tokio_util::sync::CancellationToken;

/// Maximum number of concurrency-safe tools executed simultaneously in one turn batch.
pub const DEFAULT_MAX_PARALLEL_TOOLS: usize = 8;

/// Explicit, `Send + Sync` execution identity attached to an `AgentEngine` and passed into
/// every `AgentTool::execute` invocation (replacing fragile thread/task-local state).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentIdentity {
    pub agent_id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub team: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<String>,
    pub depth: u8,
    pub is_teammate: bool,
}

impl AgentIdentity {
    pub fn root(session_id: impl Into<String>) -> Self {
        Self {
            agent_id: session_id.into(),
            name: "lead".to_string(),
            team: None,
            parent_session_id: None,
            depth: 0,
            is_teammate: false,
        }
    }
}

/// Micro-USD conversion factor (`1 USD = 1_000_000 micro-USD`).
pub const MICRO_USD_PER_USD: f64 = 1_000_000.0;

pub fn usd_to_micro(usd: f64) -> u64 {
    if !usd.is_finite() || usd <= 0.0 {
        return 0;
    }
    let scaled = (usd * MICRO_USD_PER_USD).ceil();
    if scaled >= u64::MAX as f64 {
        u64::MAX
    } else {
        scaled as u64
    }
}

pub fn micro_to_usd(micro: u64) -> f64 {
    (micro as f64) / MICRO_USD_PER_USD
}

#[derive(Debug, Default)]
struct BudgetState {
    spent_micro_usd: u64,
    reserved_micro_usd: u64,
    exceeded: bool,
}

/// Shared cross-agent cost budget pool with atomic pre-call reservation (`try_reserve`) and
/// post-call reconciliation (`commit`). Cancels `exceeded` strictly when actual spend reaches
/// `cap_micro_usd` (never conflated with user/parent cancellation tokens).
#[derive(Debug)]
pub struct CostBudget {
    cap_micro_usd: u64,
    state: StdMutex<BudgetState>,
    exceeded: CancellationToken,
}

impl CostBudget {
    pub fn new(max_cost_usd: f64, _parent_cancel: &CancellationToken) -> Arc<Self> {
        let valid_cap = max_cost_usd.is_finite() && max_cost_usd > 0.0;
        let cap_micro_usd = if valid_cap {
            usd_to_micro(max_cost_usd)
        } else {
            0
        };
        let exceeded = CancellationToken::new();
        let initial_exceeded = !valid_cap || cap_micro_usd == 0;
        if initial_exceeded {
            exceeded.cancel();
        }
        Arc::new(Self {
            cap_micro_usd,
            state: StdMutex::new(BudgetState {
                spent_micro_usd: 0,
                reserved_micro_usd: 0,
                exceeded: initial_exceeded,
            }),
            exceeded,
        })
    }

    pub fn cap_usd(&self) -> f64 {
        micro_to_usd(self.cap_micro_usd)
    }

    pub fn spent_usd(&self) -> f64 {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        micro_to_usd(g.spent_micro_usd)
    }

    pub fn remaining_usd(&self) -> f64 {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let used = g.spent_micro_usd.saturating_add(g.reserved_micro_usd);
        micro_to_usd(self.cap_micro_usd.saturating_sub(used))
    }

    /// Returns `true` strictly when the cost budget itself has been exhausted.
    pub fn is_exceeded(&self) -> bool {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.exceeded || g.spent_micro_usd >= self.cap_micro_usd
    }

    /// Cancellation token that fires strictly on cost exhaustion.
    pub fn exceeded_token(&self) -> CancellationToken {
        self.exceeded.clone()
    }

    /// Atomically reserve `est_micro_usd` before issuing an LLM HTTP call.
    /// Fails if `spent + reserved + est > cap` or the budget is already exhausted.
    pub fn try_reserve(self: &Arc<Self>, est_micro_usd: u64) -> Result<BudgetReservation, f64> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.exceeded || g.spent_micro_usd >= self.cap_micro_usd {
            g.exceeded = true;
            self.exceeded.cancel();
            return Err(micro_to_usd(g.spent_micro_usd));
        }
        let projected = g
            .spent_micro_usd
            .saturating_add(g.reserved_micro_usd)
            .saturating_add(est_micro_usd);
        if projected > self.cap_micro_usd {
            return Err(micro_to_usd(
                g.spent_micro_usd.saturating_add(g.reserved_micro_usd),
            ));
        }
        g.reserved_micro_usd = g.reserved_micro_usd.saturating_add(est_micro_usd);
        Ok(BudgetReservation {
            budget: Arc::clone(self),
            reserved_micro_usd: est_micro_usd,
            committed: false,
        })
    }

    /// Record actual spend directly (e.g. without a prior reservation).
    pub fn record_actual(&self, actual_micro_usd: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.spent_micro_usd = g.spent_micro_usd.saturating_add(actual_micro_usd);
        if g.spent_micro_usd >= self.cap_micro_usd {
            g.exceeded = true;
            self.exceeded.cancel();
        }
    }

    fn commit_reservation(&self, reserved_micro_usd: u64, actual_micro_usd: u64) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.reserved_micro_usd = g.reserved_micro_usd.saturating_sub(reserved_micro_usd);
        g.spent_micro_usd = g.spent_micro_usd.saturating_add(actual_micro_usd);
        if g.spent_micro_usd >= self.cap_micro_usd {
            g.exceeded = true;
            self.exceeded.cancel();
        }
    }

    fn release_reservation(&self, reserved_micro_usd: u64) {
        if reserved_micro_usd == 0 {
            return;
        }
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.reserved_micro_usd = g.reserved_micro_usd.saturating_sub(reserved_micro_usd);
    }
}

/// RAII reservation handle: releases its reserved micro-USD automatically on drop if the call
/// fails or is cancelled before `commit()` is invoked.
pub struct BudgetReservation {
    budget: Arc<CostBudget>,
    reserved_micro_usd: u64,
    committed: bool,
}

impl BudgetReservation {
    /// Atomically release the reservation and record actual spend under the same lock.
    pub fn commit(mut self, actual_micro_usd: u64) {
        self.committed = true;
        self.budget
            .commit_reservation(self.reserved_micro_usd, actual_micro_usd);
    }
}

impl Drop for BudgetReservation {
    fn drop(&mut self) {
        if !self.committed {
            self.budget.release_reservation(self.reserved_micro_usd);
        }
    }
}

/// Execution context passed to every `AgentTool::execute` call.
#[derive(Debug, Clone)]
pub struct ToolExecContext {
    pub turn: u64,
    pub call_id: String,
    pub workdir: PathBuf,
    pub session_dir: PathBuf,
    pub identity: Arc<AgentIdentity>,
}

/// Structured output returned by an `AgentTool`.
#[derive(Debug, Clone)]
pub struct ToolExecOutput {
    pub output: String,
    pub is_error: bool,
    pub summary: Option<String>,
    pub child_refs: Vec<ChildTrajectoryRef>,
}

impl ToolExecOutput {
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: false,
            summary: None,
            child_refs: Vec::new(),
        }
    }

    pub fn err(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: true,
            summary: None,
            child_refs: Vec::new(),
        }
    }

    pub fn with_child_refs(mut self, child_refs: Vec<ChildTrajectoryRef>) -> Self {
        self.child_refs = child_refs;
        self
    }
}

/// Pluggable tool interface implemented by external orchestration crates (e.g., `better-team`)
/// so `better-core` stays decoupled from teams, worktrees, and IPC.
#[async_trait]
pub trait AgentTool: Send + Sync {
    fn name(&self) -> &str;
    fn spec(&self) -> ToolSpec;
    /// Return `true` when this tool call is safe to execute concurrently with adjacent
    /// concurrency-safe tool calls in the same model turn.
    fn is_concurrency_safe(&self, _args: &Value) -> bool {
        false
    }
    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        cancel: CancellationToken,
    ) -> anyhow::Result<ToolExecOutput>;
}
