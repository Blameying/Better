use better_core::SessionConfig;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Outer evolution scheduling mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvolveMode {
    /// Sequential refinement: each round builds on the previous accepted harness.
    Seq,
    /// Parallel exploration: each round proposes `agg_branches` independent edits from the base,
    /// rolls them out in isolated workspaces, and blind-selects among all safe candidates.
    Agg,
}

impl EvolveMode {
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "seq" | "sequential" => Ok(Self::Seq),
            "agg" | "aggregate" | "parallel" => Ok(Self::Agg),
            other => anyhow::bail!("unknown evolve mode `{other}` (expected `seq` or `agg`)"),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Seq => "seq",
            Self::Agg => "agg",
        }
    }
}

/// Configuration for one outer evolution run.
#[derive(Debug, Clone)]
pub struct EvolveConfig {
    pub task: String,
    pub task_slug: String,
    pub domain: String,
    pub mode: EvolveMode,
    pub rounds: usize,
    pub replicates: usize,
    pub agg_branches: usize,
    pub workdir: PathBuf,
    pub better_home: PathBuf,
    pub run_dir: PathBuf,
    pub base_harness_dir: Option<PathBuf>,
    pub require_clean: bool,
    pub max_total_cost_usd: f64,
    pub rollout_max_turns: u64,
    pub rollout_max_cost_usd: Option<f64>,
    pub proposer_max_turns: u64,
    pub selector_max_turns: u64,
    pub check_script_syntax: bool,
    /// Maximum number of active domain library entries (including `requires` closure) injected into proposer context.
    pub library_top_k: usize,
    pub session_template: SessionConfig,
}

impl EvolveConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.task.trim().is_empty() {
            anyhow::bail!("evolve task cannot be empty");
        }
        if self.rounds == 0 {
            anyhow::bail!("evolve rounds must be >= 1");
        }
        if self.replicates == 0 {
            anyhow::bail!("evolve replicates must be >= 1");
        }
        if self.mode == EvolveMode::Agg && self.agg_branches < 2 {
            anyhow::bail!("agg mode requires agg_branches >= 2");
        }
        if !self.max_total_cost_usd.is_finite() || self.max_total_cost_usd <= 0.0 {
            anyhow::bail!("max_total_cost_usd must be a positive finite number");
        }
        if let Some(rc) = self.rollout_max_cost_usd
            && (!rc.is_finite() || rc <= 0.0)
        {
            anyhow::bail!("rollout_max_cost_usd must be a positive finite number");
        }
        if self.rollout_max_turns == 0 {
            anyhow::bail!("rollout_max_turns must be >= 1");
        }
        if self.proposer_max_turns == 0 {
            anyhow::bail!("proposer_max_turns must be >= 1");
        }
        if self.selector_max_turns == 0 {
            anyhow::bail!("selector_max_turns must be >= 1");
        }
        Ok(())
    }
}

/// Sanitize a domain or task label into a safe single directory component (`[a-z0-9][a-z0-9_-]*`, <= 48 chars).
pub fn sanitize_slug(raw: &str, fallback: &str) -> String {
    sanitize_slug_max(raw, fallback, 48)
}

/// Sanitize into a safe single directory component capped at `max_len` ASCII characters.
pub fn sanitize_slug_max(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace() || ch == '/' || ch == '\\')
            && !out.is_empty()
            && !last_dash
        {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out.trim_matches(['-', '_']);
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}
