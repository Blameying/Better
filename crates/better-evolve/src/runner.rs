use anyhow::{Context, bail};
use better_core::AgentEngine;
use better_harness::{HarnessTree, SurfaceSpec, TreeDiff, ValidationOptions, resolve_harness};
use better_protocol::RunStatus;
use better_providers::create_provider;
use better_session::{
    AuthStore, BundleMetrics, EvidenceBundle, IsolatedWorkspace, IsolationOptions, SecretRedactor,
};
use chrono::Utc;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use crate::config::{EvolveConfig, EvolveMode, sanitize_slug};
use crate::context_builder::{
    BlindCandidateInput, EvidenceBundleRef, PriorStageRef, ProposerStageContext,
    build_proposer_sandbox_with_context,
};
use crate::library::{
    AttributionVerdict, DomainLibrary, LibraryEntryMeta, ensure_dir_no_symlink, normalize_lstat,
    remove_dir_if_real, verify_existing_dir_no_symlink, write_atomic_no_symlink,
};
use crate::proposer::{ProposalOutcome, ProviderFactory, run_proposer_stage};
use crate::selector::{SelectionOutcome, SelectionResult, run_blind_selection};

/// Persisted record of one completed rollout (baseline replicate or candidate).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RolloutRecord {
    pub label: String,
    pub is_base: bool,
    pub harness_digest: String,
    pub base_isolation: String,
    pub session_dir: PathBuf,
    pub bundle_dir: PathBuf,
    pub metrics: BundleMetrics,
}

/// Persisted record of one evolution improvement stage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageRecord {
    pub label: String,
    pub round: usize,
    pub branch: usize,
    pub parent_digest: String,
    pub outcome: String, // "accepted" | "keep_base" | "fell_back"
    pub attempts: u32,
    pub proposer_cost_usd: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<TreeDiff>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Resumable checkpoint persisted atomically to `<run_dir>/state.json` after every phase.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolveCheckpoint {
    pub task_slug: String,
    pub domain: String,
    pub mode: EvolveMode,
    pub created_at: String,
    pub updated_at: String,
    pub base_digest: String,
    pub base_source: String,
    pub total_cost_usd: f64,
    pub stopped_budget: bool,
    pub cancelled: bool,
    #[serde(default)]
    pub referenced_library_entries: Vec<String>,
    #[serde(default)]
    pub feedback_recorded: bool,
    pub rollouts: BTreeMap<String, RolloutRecord>,
    pub stages: BTreeMap<String, StageRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<SelectionResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archived_entry: Option<LibraryEntryMeta>,
}

impl EvolveCheckpoint {
    fn save_atomic(&mut self, path: &Path) -> anyhow::Result<()> {
        self.updated_at = Utc::now().to_rfc3339();
        let raw = serde_json::to_vec_pretty(self)?;
        write_atomic_no_symlink(path, &raw)
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let norm = normalize_lstat(path);
        let meta = fs::symlink_metadata(&norm)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            bail!("invalid checkpoint file at {}", norm.display());
        }
        let raw = fs::read_to_string(&norm)?;
        Ok(serde_json::from_str(&raw)?)
    }
}

enum RolloutOutcome {
    Completed(Box<RolloutRecord>),
    Cancelled { cost_usd: f64 },
    StoppedBudget { cost_usd: f64 },
}

enum StopCheck {
    Continue,
    Cancelled,
    StoppedBudget,
}

enum SingleRolloutStep {
    Completed { deliverable_non_empty: bool },
    Cancelled,
    StoppedBudget,
}

enum ProposalStep {
    Accepted {
        tree_dir: PathBuf,
        tree: HarnessTree,
    },
    KeepBase,
    FellBack,
    Cancelled,
    StoppedBudget,
}

/// Top-level outer evolution orchestrator.
pub struct EvolveEngine {
    cfg: EvolveConfig,
    api_key: Option<SecretString>,
    auth: Option<AuthStore>,
    provider_factory: ProviderFactory,
}

impl EvolveEngine {
    pub fn new(
        cfg: EvolveConfig,
        api_key: Option<SecretString>,
        auth: Option<AuthStore>,
    ) -> Self {
        let provider_kind = cfg.session_template.provider;
        let factory: ProviderFactory = Arc::new(move || create_provider(provider_kind));
        Self {
            cfg,
            api_key,
            auth,
            provider_factory: factory,
        }
    }

    pub fn with_provider_factory(mut self, factory: ProviderFactory) -> Self {
        self.provider_factory = factory;
        self
    }

    fn extra_secrets(&self) -> Vec<String> {
        self.api_key
            .as_ref()
            .map(|k| vec![k.expose_secret().to_string()])
            .unwrap_or_default()
    }

    /// Execute (or resume from `<run_dir>/state.json`) the full outer evolution pipeline.
    pub async fn run(&self, cancel: CancellationToken) -> anyhow::Result<EvolveCheckpoint> {
        self.cfg.validate()?;
        let spec = SurfaceSpec::default();
        let opts = ValidationOptions {
            check_script_syntax: self.cfg.check_script_syntax,
        };

        // Absolutize `run_dir` so persisted checkpoint paths remain valid across working directories.
        let abs_run_dir = if self.cfg.run_dir.is_absolute() {
            normalize_lstat(&self.cfg.run_dir)
        } else {
            normalize_lstat(&std::env::current_dir()?.join(&self.cfg.run_dir))
        };
        ensure_dir_no_symlink(&abs_run_dir).with_context(|| {
            format!("failed to prepare evolve run dir {}", abs_run_dir.display())
        })?;
        let state_path = abs_run_dir.join("state.json");
        let trees_dir = abs_run_dir.join("trees");
        ensure_dir_no_symlink(&trees_dir)?;
        ensure_dir_no_symlink(&abs_run_dir.join("sessions"))?;
        ensure_dir_no_symlink(&abs_run_dir.join("proposers"))?;
        ensure_dir_no_symlink(&abs_run_dir.join("bundles"))?;

        let extra_secrets = self.extra_secrets();
        let redactor = SecretRedactor::from_auth_and_env(self.auth.as_ref(), &extra_secrets);

        // 1. Resolve & persist immutable base harness tree (verifying digest if resuming).
        let base_resolved = resolve_harness(
            self.cfg.base_harness_dir.as_deref(),
            &self.cfg.workdir,
            &self.cfg.better_home,
            &spec,
            opts,
        )?;
        let base_tree = base_resolved.tree;
        let base_tree_dir = trees_dir.join("base");
        if verify_existing_dir_no_symlink(&base_tree_dir)? {
            let existing = HarnessTree::load_from_dir(&base_tree_dir, &spec)?;
            if existing.digest() != base_resolved.digest {
                bail!(
                    "existing base harness directory at {} does not match resolved base digest",
                    base_tree_dir.display()
                );
            }
        } else {
            base_tree.write_to_dir(&base_tree_dir, &spec)?;
        }

        let clean_domain = sanitize_slug(&self.cfg.domain, "default");

        let mut state = if state_path.is_file() {
            let mut loaded = EvolveCheckpoint::load(&state_path)?;
            if loaded.base_digest != base_resolved.digest {
                bail!(
                    "checkpoint base harness digest mismatch (checkpoint {}, current {}); use a fresh --run-dir",
                    &loaded.base_digest[..12.min(loaded.base_digest.len())],
                    &base_resolved.digest[..12.min(base_resolved.digest.len())]
                );
            }
            if loaded.mode != self.cfg.mode {
                bail!(
                    "checkpoint mode mismatch (checkpoint {}, requested {}); use a fresh --run-dir",
                    loaded.mode.as_str(),
                    self.cfg.mode.as_str()
                );
            }
            if loaded.domain != clean_domain {
                bail!(
                    "checkpoint domain mismatch (checkpoint {}, requested {}); use a fresh --run-dir",
                    loaded.domain,
                    clean_domain
                );
            }
            // Clear transient flags when resuming with potentially higher budget / fresh run.
            loaded.cancelled = false;
            loaded.stopped_budget = self.budget_exhausted(&loaded);
            loaded
        } else {
            let now = Utc::now().to_rfc3339();
            let mut cp = EvolveCheckpoint {
                task_slug: sanitize_slug(&self.cfg.task_slug, "task"),
                domain: clean_domain,
                mode: self.cfg.mode,
                created_at: now.clone(),
                updated_at: now,
                base_digest: base_resolved.digest.clone(),
                base_source: base_resolved.source.label(),
                total_cost_usd: 0.0,
                stopped_budget: false,
                cancelled: false,
                referenced_library_entries: Vec::new(),
                feedback_recorded: false,
                rollouts: BTreeMap::new(),
                stages: BTreeMap::new(),
                selection: None,
                archived_entry: None,
            };
            cp.save_atomic(&state_path)?;
            cp
        };

        let library = DomainLibrary::open(&self.cfg.better_home, &self.cfg.domain);

        // 2. Baseline rollouts (N replicates).
        let mut budget_interrupted_work = false;
        for rep in 1..=self.cfg.replicates {
            let label = if self.cfg.replicates == 1 {
                "base".to_string()
            } else {
                format!("base-r{rep}")
            };
            if state.rollouts.contains_key(&label) {
                continue;
            }
            match self.check_stop_conditions(
                &mut state,
                &state_path,
                &cancel,
                &mut budget_interrupted_work,
            )? {
                StopCheck::Continue => {}
                StopCheck::Cancelled => return Ok(state),
                StopCheck::StoppedBudget => break,
            }
            match self
                .execute_and_record_rollout(
                    &mut state,
                    &state_path,
                    &abs_run_dir,
                    &extra_secrets,
                    &label,
                    true,
                    &base_tree_dir,
                    &base_tree,
                    &cancel,
                    &mut budget_interrupted_work,
                )
                .await?
            {
                SingleRolloutStep::Completed { .. } => {}
                SingleRolloutStep::Cancelled => return Ok(state),
                SingleRolloutStep::StoppedBudget => break,
            }
        }

        // Reconstruct valid candidate trees & diffs from checkpoint.
        let mut candidate_trees: BTreeMap<String, HarnessTree> = BTreeMap::new();
        let mut diffs_by_label: BTreeMap<String, TreeDiff> = BTreeMap::new();
        for (label, stage) in &state.stages {
            if stage.outcome == "accepted" {
                let tdir = trees_dir.join(label);
                if verify_existing_dir_no_symlink(&tdir)? {
                    let t = HarnessTree::load_from_dir(&tdir, &spec)?;
                    candidate_trees.insert(label.clone(), t);
                }
                if let Some(ref d) = stage.diff {
                    diffs_by_label.insert(label.clone(), d.clone());
                }
            }
        }

        // 3. Improvement rounds (`Seq` or `Agg`).
        if !budget_interrupted_work {
        match self.cfg.mode {
            EvolveMode::Seq => {
                let mut current_tree = base_tree.clone();
                let mut current_parent_label = "base".to_string();
                for round in 1..=self.cfg.rounds {
                    let stage_label = format!("seq-r{round}");

                    if let Some(existing_stage) = state.stages.get(&stage_label).cloned() {
                        if existing_stage.outcome == "keep_base" {
                            break;
                        }
                        if existing_stage.outcome == "accepted" {
                            let cand_tree_dir = trees_dir.join(&stage_label);
                            if !state.rollouts.contains_key(&stage_label) {
                                // Resume interrupted stage: proposal was accepted, rollout had not finished!
                                match self.check_stop_conditions(
                                    &mut state,
                                    &state_path,
                                    &cancel,
                                    &mut budget_interrupted_work,
                                )? {
                                    StopCheck::Continue => {}
                                    StopCheck::Cancelled => return Ok(state),
                                    StopCheck::StoppedBudget => break,
                                }
                                if let Some(cand_tree) = candidate_trees.get(&stage_label).cloned()
                                {
                                    match self
                                        .execute_and_record_rollout(
                                            &mut state,
                                            &state_path,
                                            &abs_run_dir,
                                            &extra_secrets,
                                            &stage_label,
                                            false,
                                            &cand_tree_dir,
                                            &cand_tree,
                                            &cancel,
                                            &mut budget_interrupted_work,
                                        )
                                        .await?
                                    {
                                        SingleRolloutStep::Completed { .. } => {}
                                        SingleRolloutStep::Cancelled => return Ok(state),
                                        SingleRolloutStep::StoppedBudget => break,
                                    }
                                }
                            }
                            if state
                                .rollouts
                                .get(&stage_label)
                                .is_some_and(|r| r.metrics.deliverable_non_empty)
                                && let Some(t) = candidate_trees.get(&stage_label)
                            {
                                current_tree = t.clone();
                                current_parent_label = stage_label.clone();
                            }
                        }
                        continue;
                    }

                    match self.check_stop_conditions(
                        &mut state,
                        &state_path,
                        &cancel,
                        &mut budget_interrupted_work,
                    )? {
                        StopCheck::Continue => {}
                        StopCheck::Cancelled => return Ok(state),
                        StopCheck::StoppedBudget => break,
                    }

                    let bundles = collect_evidence_refs(&state);
                    let stage_ctx = ProposerStageContext {
                        parent_label: current_parent_label.clone(),
                        branch_note: None,
                        prior_stages: collect_prior_stages(&state),
                    };
                    match self
                        .run_and_record_proposal(
                            &mut state,
                            &state_path,
                            &abs_run_dir,
                            &trees_dir,
                            &stage_label,
                            round,
                            1,
                            &base_tree,
                            &current_tree,
                            &bundles,
                            Some(&stage_ctx),
                            &library,
                            &redactor,
                            &spec,
                            &mut candidate_trees,
                            &mut diffs_by_label,
                            &cancel,
                            &mut budget_interrupted_work,
                        )
                        .await?
                    {
                        ProposalStep::Cancelled => return Ok(state),
                        ProposalStep::StoppedBudget | ProposalStep::KeepBase => break,
                        ProposalStep::FellBack => {}
                        ProposalStep::Accepted {
                            tree_dir: cand_tree_dir,
                            tree: new_tree,
                        } => {
                            match self.check_stop_conditions(
                                &mut state,
                                &state_path,
                                &cancel,
                                &mut budget_interrupted_work,
                            )? {
                                StopCheck::Continue => {}
                                StopCheck::Cancelled => return Ok(state),
                                StopCheck::StoppedBudget => break,
                            }
                            match self
                                .execute_and_record_rollout(
                                    &mut state,
                                    &state_path,
                                    &abs_run_dir,
                                    &extra_secrets,
                                    &stage_label,
                                    false,
                                    &cand_tree_dir,
                                    &new_tree,
                                    &cancel,
                                    &mut budget_interrupted_work,
                                )
                                .await?
                            {
                                SingleRolloutStep::Completed {
                                    deliverable_non_empty,
                                } => {
                                    if deliverable_non_empty {
                                        current_tree = new_tree;
                                        current_parent_label = stage_label.clone();
                                    }
                                }
                                SingleRolloutStep::Cancelled => return Ok(state),
                                SingleRolloutStep::StoppedBudget => break,
                            }
                        }
                    }
                }
            }
            EvolveMode::Agg => {
                'rounds: for round in 1..=self.cfg.rounds {
                    match self.check_stop_conditions(
                        &mut state,
                        &state_path,
                        &cancel,
                        &mut budget_interrupted_work,
                    )? {
                        StopCheck::Continue => {}
                        StopCheck::Cancelled => return Ok(state),
                        StopCheck::StoppedBudget => break 'rounds,
                    }

                    let bundles = collect_evidence_refs(&state);
                    let mut accepted_for_rollout: Vec<(String, PathBuf, HarnessTree)> = Vec::new();

                    for branch in 1..=self.cfg.agg_branches {
                        let stage_label = format!("agg-r{round}-b{branch}");
                        if let Some(existing) = state.stages.get(&stage_label) {
                            if existing.outcome == "accepted"
                                && !state.rollouts.contains_key(&stage_label)
                                && let Some(t) = candidate_trees.get(&stage_label)
                            {
                                accepted_for_rollout.push((
                                    stage_label.clone(),
                                    trees_dir.join(&stage_label),
                                    t.clone(),
                                ));
                            }
                            continue;
                        }
                        match self.check_stop_conditions(
                            &mut state,
                            &state_path,
                            &cancel,
                            &mut budget_interrupted_work,
                        )? {
                            StopCheck::Continue => {}
                            StopCheck::Cancelled => return Ok(state),
                            StopCheck::StoppedBudget => break 'rounds,
                        }

                        let stage_ctx = ProposerStageContext {
                            parent_label: "base".to_string(),
                            branch_note: Some(format!(
                                "parallel branch {branch} of {} (round {round}); propose a distinct approach from any sibling branches listed below",
                                self.cfg.agg_branches
                            )),
                            prior_stages: collect_prior_stages(&state),
                        };
                        match self
                            .run_and_record_proposal(
                                &mut state,
                                &state_path,
                                &abs_run_dir,
                                &trees_dir,
                                &stage_label,
                                round,
                                branch,
                                &base_tree,
                                &base_tree,
                                &bundles,
                                Some(&stage_ctx),
                                &library,
                                &redactor,
                                &spec,
                                &mut candidate_trees,
                                &mut diffs_by_label,
                                &cancel,
                                &mut budget_interrupted_work,
                            )
                            .await?
                        {
                            ProposalStep::Cancelled => return Ok(state),
                            ProposalStep::StoppedBudget => break 'rounds,
                            ProposalStep::Accepted { tree_dir, tree } => {
                                accepted_for_rollout.push((stage_label, tree_dir, tree));
                            }
                            ProposalStep::KeepBase | ProposalStep::FellBack => {}
                        }
                    }

                    // Roll out accepted parallel branches concurrently with partitioned per-branch budget.
                    if !budget_interrupted_work
                        && !accepted_for_rollout.is_empty()
                        && !cancel.is_cancelled()
                    {
                        if self.budget_exhausted(&state) {
                            state.stopped_budget = true;
                            budget_interrupted_work = true;
                            state.save_atomic(&state_path)?;
                            break 'rounds;
                        }
                        let (per_branch_budget, global_limited) =
                            self.rollout_budget(&state, accepted_for_rollout.len());
                        let mut set = JoinSet::new();
                        for (label, tdir, tree) in accepted_for_rollout {
                            let cfg = self.cfg.clone();
                            let run_dir_c = abs_run_dir.clone();
                            let api_key = self.api_key.clone();
                            let auth = self.auth.clone();
                            let extra = extra_secrets.clone();
                            let factory = self.provider_factory.clone();
                            let c_tok = cancel.clone();
                            set.spawn(async move {
                                run_isolated_rollout_task(
                                    &cfg,
                                    &run_dir_c,
                                    api_key,
                                    auth,
                                    extra,
                                    factory,
                                    &label,
                                    false,
                                    &tdir,
                                    &tree,
                                    per_branch_budget,
                                    global_limited,
                                    c_tok,
                                )
                                .await
                            });
                        }

                        // Drain ALL tasks and persist completed siblings before propagating any error.
                        let mut first_err: Option<anyhow::Error> = None;
                        let mut any_cancelled = false;
                        let mut any_stopped_budget = false;
                        while let Some(joined) = set.join_next().await {
                            match joined {
                                Ok(Ok(RolloutOutcome::Completed(rec))) => {
                                    let rec = *rec;
                                    state.total_cost_usd += rec.metrics.cost_usd;
                                    state.stopped_budget = self.budget_exhausted(&state);
                                    state.rollouts.insert(rec.label.clone(), rec);
                                    state.save_atomic(&state_path)?;
                                }
                                Ok(Ok(RolloutOutcome::Cancelled { cost_usd })) => {
                                    state.total_cost_usd += cost_usd;
                                    state.stopped_budget = self.budget_exhausted(&state);
                                    any_cancelled = true;
                                }
                                Ok(Ok(RolloutOutcome::StoppedBudget { cost_usd })) => {
                                    state.total_cost_usd += cost_usd;
                                    state.stopped_budget = true;
                                    any_stopped_budget = true;
                                }
                                Ok(Err(err)) => {
                                    if first_err.is_none() {
                                        first_err = Some(err);
                                    }
                                }
                                Err(join_err) => {
                                    if first_err.is_none() {
                                        first_err = Some(join_err.into());
                                    }
                                }
                            }
                        }
                        if any_cancelled {
                            state.cancelled = true;
                            state.save_atomic(&state_path)?;
                            return Ok(state);
                        }
                        if any_stopped_budget {
                            budget_interrupted_work = true;
                            state.save_atomic(&state_path)?;
                        }
                        if let Some(err) = first_err {
                            state.save_atomic(&state_path)?;
                            return Err(err);
                        }
                        if any_stopped_budget {
                            break 'rounds;
                        }
                    }
                }
            }
        }
        }

        // 4. Blind Selection & Causal Attribution across all completed rollouts.
        if cancel.is_cancelled() {
            state.cancelled = true;
            state.save_atomic(&state_path)?;
            return Ok(state);
        }

        // If budget exhaustion interrupted any baseline replicate, proposal, or candidate rollout,
        // exit before Step 4 so raising `--max-total-cost` on resume finishes the remaining work
        // and then runs full blind selection instead of prematurely locking `base`.
        if budget_interrupted_work {
            state.save_atomic(&state_path)?;
            return Ok(state);
        }

        if state.selection.is_none() && !state.rollouts.is_empty() {
            let candidates: Vec<BlindCandidateInput> = state
                .rollouts
                .values()
                .map(|r| BlindCandidateInput {
                    label: r.label.clone(),
                    is_base: r.is_base,
                    harness_digest: r.harness_digest.clone(),
                    bundle_dir: r.bundle_dir.clone(),
                    metrics: r.metrics.clone(),
                })
                .collect();

            let sel_sandbox = abs_run_dir.join("selector_sandbox");
            let sel_sess = abs_run_dir.join("sessions").join("selector");
            let remaining = self.remaining_budget(&state);

            match run_blind_selection(
                &sel_sandbox,
                &sel_sess,
                &self.cfg.better_home,
                &abs_run_dir,
                &state.task_slug,
                &self.cfg.task,
                &candidates,
                &diffs_by_label,
                &self.cfg.session_template,
                self.api_key.clone(),
                (self.provider_factory)(),
                &redactor,
                self.cfg.selector_max_turns,
                remaining,
                &spec,
                cancel,
            )
            .await?
            {
                SelectionOutcome::Selected(selection) => {
                    state.total_cost_usd += selection.cost_usd;
                    state.stopped_budget = self.budget_exhausted(&state);
                    state.selection = Some(selection);
                    state.save_atomic(&state_path)?;
                }
                SelectionOutcome::Cancelled { cost_usd } => {
                    state.total_cost_usd += cost_usd;
                    state.stopped_budget = self.budget_exhausted(&state);
                    state.cancelled = true;
                    state.save_atomic(&state_path)?;
                    return Ok(state);
                }
                SelectionOutcome::SkippedBudget { cost_usd } => {
                    state.total_cost_usd += cost_usd;
                    state.stopped_budget = true;
                    state.save_atomic(&state_path)?;
                    return Ok(state);
                }
            }
        }

        // 5. Record execution feedback into ExperienceGraph (idempotent across checkpoint resumes).
        //    Skip penalizing entries when selection fell back due to selector LLM formatting failure
        //    (preserve feedback when all non-base candidates produced unsafe empty deliverables).
        if !state.feedback_recorded
            && let Some(ref sel) = state.selection
            && !state.referenced_library_entries.is_empty()
            && state.rollouts.values().any(|r| !r.is_base)
        {
            let selector_parse_fallback =
                sel.fallback && sel.audits.iter().any(|a| !a.unsafe_empty);
            if !selector_parse_fallback {
                library.record_feedback(
                    &state.referenced_library_entries,
                    sel.attribution,
                    &spec,
                )?;
            }
            state.feedback_recorded = true;
            state.save_atomic(&state_path)?;
        }

        // 6. Archive winning non-base candidate into read-only DomainLibrary.
        //    Refuses placebo `NoObservedEffect` entries and NEVER writes to `~/.better/harness/`.
        if state.archived_entry.is_none()
            && let Some(ref sel) = state.selection
            && !sel.chosen_is_base
            && !sel.fallback
            && matches!(
                sel.attribution,
                AttributionVerdict::Helped | AttributionVerdict::Confounded
            )
            && let Some(ref exp) = sel.experience
            && exp.is_valid()
            && let Some(winning_tree) = candidate_trees.get(&sel.chosen_label)
            && state
                .rollouts
                .get(&sel.chosen_label)
                .is_some_and(|r| r.metrics.deliverable_non_empty)
        {
            let changed_files = sel
                .audits
                .iter()
                .find(|a| a.label == sel.chosen_label)
                .map(|a| a.changed_files.clone())
                .unwrap_or_default();
            let archived = library.archive_with_references(
                &state.task_slug,
                winning_tree,
                sel.attribution,
                changed_files,
                &sel.why,
                exp,
                &state.referenced_library_entries,
                self.auth.as_ref(),
                &extra_secrets,
                &spec,
                self.cfg.check_script_syntax,
            )?;
            state.archived_entry = Some(archived);
            state.save_atomic(&state_path)?;
        }

        Ok(state)
    }

    fn check_stop_conditions(
        &self,
        state: &mut EvolveCheckpoint,
        state_path: &Path,
        cancel: &CancellationToken,
        budget_interrupted_work: &mut bool,
    ) -> anyhow::Result<StopCheck> {
        if cancel.is_cancelled() {
            state.cancelled = true;
            state.save_atomic(state_path)?;
            return Ok(StopCheck::Cancelled);
        }
        if *budget_interrupted_work || self.budget_exhausted(state) {
            let need_save = !state.stopped_budget || !*budget_interrupted_work;
            state.stopped_budget = true;
            *budget_interrupted_work = true;
            if need_save {
                state.save_atomic(state_path)?;
            }
            return Ok(StopCheck::StoppedBudget);
        }
        Ok(StopCheck::Continue)
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_and_record_rollout(
        &self,
        state: &mut EvolveCheckpoint,
        state_path: &Path,
        abs_run_dir: &Path,
        extra_secrets: &[String],
        label: &str,
        is_base: bool,
        tree_dir: &Path,
        tree: &HarnessTree,
        cancel: &CancellationToken,
        budget_interrupted_work: &mut bool,
    ) -> anyhow::Result<SingleRolloutStep> {
        let (budget, global_limited) = self.rollout_budget(state, 1);
        match run_isolated_rollout_task(
            &self.cfg,
            abs_run_dir,
            self.api_key.clone(),
            self.auth.clone(),
            extra_secrets.to_vec(),
            self.provider_factory.clone(),
            label,
            is_base,
            tree_dir,
            tree,
            budget,
            global_limited,
            cancel.clone(),
        )
        .await?
        {
            RolloutOutcome::Completed(rec) => {
                let rec = *rec;
                let deliverable_non_empty = rec.metrics.deliverable_non_empty;
                state.total_cost_usd += rec.metrics.cost_usd;
                state.stopped_budget = self.budget_exhausted(state);
                state.rollouts.insert(label.to_string(), rec);
                state.save_atomic(state_path)?;
                Ok(SingleRolloutStep::Completed {
                    deliverable_non_empty,
                })
            }
            RolloutOutcome::Cancelled { cost_usd } => {
                state.total_cost_usd += cost_usd;
                state.stopped_budget = self.budget_exhausted(state);
                state.cancelled = true;
                state.save_atomic(state_path)?;
                Ok(SingleRolloutStep::Cancelled)
            }
            RolloutOutcome::StoppedBudget { cost_usd } => {
                state.total_cost_usd += cost_usd;
                state.stopped_budget = true;
                *budget_interrupted_work = true;
                state.save_atomic(state_path)?;
                Ok(SingleRolloutStep::StoppedBudget)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_and_record_proposal(
        &self,
        state: &mut EvolveCheckpoint,
        state_path: &Path,
        abs_run_dir: &Path,
        trees_dir: &Path,
        stage_label: &str,
        round: usize,
        branch: usize,
        base_tree: &HarnessTree,
        parent_tree: &HarnessTree,
        bundles: &[EvidenceBundleRef],
        stage_ctx: Option<&ProposerStageContext>,
        library: &DomainLibrary,
        redactor: &SecretRedactor,
        spec: &SurfaceSpec,
        candidate_trees: &mut BTreeMap<String, HarnessTree>,
        diffs_by_label: &mut BTreeMap<String, TreeDiff>,
        cancel: &CancellationToken,
        budget_interrupted_work: &mut bool,
    ) -> anyhow::Result<ProposalStep> {
        let sandbox_dir = abs_run_dir.join("proposers").join(stage_label);
        let proposer_sess = abs_run_dir
            .join("sessions")
            .join(format!("prop-{stage_label}"));
        let sandbox = build_proposer_sandbox_with_context(
            &sandbox_dir,
            &self.cfg.task,
            parent_tree,
            bundles,
            Some(library),
            self.cfg.library_top_k,
            redactor,
            spec,
            stage_ctx,
        )?;
        let remaining = self.remaining_budget(state);
        let outcome = run_proposer_stage(
            &sandbox,
            &proposer_sess,
            &self.cfg.better_home,
            abs_run_dir,
            parent_tree,
            &self.cfg.session_template,
            self.api_key.clone(),
            (self.provider_factory)(),
            self.cfg.proposer_max_turns,
            Some(remaining),
            spec,
            self.cfg.check_script_syntax,
            cancel.clone(),
        )
        .await?;
        state.total_cost_usd += outcome.cost_usd();
        state.stopped_budget = self.budget_exhausted(state);
        if let ProposalOutcome::Accepted { ref notes, .. } = outcome {
            let actually_used = detect_referenced_library_entries(
                &proposer_sess,
                notes,
                &sandbox.referenced_library_entries,
            );
            record_unique_refs(&mut state.referenced_library_entries, &actually_used);
        }

        let step = match outcome {
            ProposalOutcome::Cancelled { .. } => {
                state.cancelled = true;
                ProposalStep::Cancelled
            }
            ProposalOutcome::SkippedBudget { .. } => {
                state.stopped_budget = true;
                *budget_interrupted_work = true;
                ProposalStep::StoppedBudget
            }
            ProposalOutcome::Accepted {
                tree: new_tree,
                diff: _,
                attempts,
                cost_usd,
                notes,
            } => {
                let base_diff = base_tree.diff(&new_tree);
                let cand_tree_dir = trees_dir.join(stage_label);
                remove_dir_if_real(&cand_tree_dir)?;
                new_tree.write_to_dir(&cand_tree_dir, spec)?;
                state.stages.insert(
                    stage_label.to_string(),
                    StageRecord {
                        label: stage_label.to_string(),
                        round,
                        branch,
                        parent_digest: parent_tree.digest(),
                        outcome: "accepted".to_string(),
                        attempts,
                        proposer_cost_usd: cost_usd,
                        candidate_digest: Some(new_tree.digest()),
                        diff: Some(base_diff.clone()),
                        notes: Some(notes),
                    },
                );
                candidate_trees.insert(stage_label.to_string(), new_tree.clone());
                diffs_by_label.insert(stage_label.to_string(), base_diff);
                ProposalStep::Accepted {
                    tree_dir: cand_tree_dir,
                    tree: new_tree,
                }
            }
            ProposalOutcome::KeepBase {
                attempts,
                cost_usd,
                notes,
            } => {
                state.stages.insert(
                    stage_label.to_string(),
                    StageRecord {
                        label: stage_label.to_string(),
                        round,
                        branch,
                        parent_digest: parent_tree.digest(),
                        outcome: "keep_base".to_string(),
                        attempts,
                        proposer_cost_usd: cost_usd,
                        candidate_digest: None,
                        diff: None,
                        notes: Some(notes),
                    },
                );
                ProposalStep::KeepBase
            }
            ProposalOutcome::FellBack {
                attempts,
                cost_usd,
                errors,
            } => {
                state.stages.insert(
                    stage_label.to_string(),
                    StageRecord {
                        label: stage_label.to_string(),
                        round,
                        branch,
                        parent_digest: parent_tree.digest(),
                        outcome: "fell_back".to_string(),
                        attempts,
                        proposer_cost_usd: cost_usd,
                        candidate_digest: None,
                        diff: None,
                        notes: Some(errors),
                    },
                );
                ProposalStep::FellBack
            }
        };
        state.save_atomic(state_path)?;
        Ok(step)
    }

    fn budget_exhausted(&self, state: &EvolveCheckpoint) -> bool {
        state.total_cost_usd >= self.cfg.max_total_cost_usd
    }

    fn remaining_budget(&self, state: &EvolveCheckpoint) -> f64 {
        (self.cfg.max_total_cost_usd - state.total_cost_usd).max(0.0)
    }

    fn rollout_budget(&self, state: &EvolveCheckpoint, concurrency: usize) -> (f64, bool) {
        let share = self.remaining_budget(state) / (concurrency.max(1) as f64);
        match self.cfg.rollout_max_cost_usd {
            Some(cap) if cap < share => (cap, false),
            Some(cap) => (share.min(cap), true),
            None => (share, true),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_isolated_rollout_task(
    cfg: &EvolveConfig,
    abs_run_dir: &Path,
    api_key: Option<SecretString>,
    auth: Option<AuthStore>,
    extra_secrets: Vec<String>,
    provider_factory: ProviderFactory,
    label: &str,
    is_base: bool,
    harness_tree_dir: &Path,
    tree: &HarnessTree,
    effective_max_cost_usd: f64,
    global_budget_limited: bool,
    cancel: CancellationToken,
) -> anyhow::Result<RolloutOutcome> {
    if cancel.is_cancelled() {
        return Ok(RolloutOutcome::Cancelled { cost_usd: 0.0 });
    }

    let iso = IsolatedWorkspace::create(
        &cfg.workdir,
        IsolationOptions {
            require_clean: cfg.require_clean,
        },
    )?;
    let base_isolation = iso.base_label();

    let session_dir = normalize_lstat(&abs_run_dir.join("sessions").join(format!("rollout-{label}")));
    let bundle_dir = normalize_lstat(&abs_run_dir.join("bundles").join(label));
    // Clear any leftover dirty session dir from a prior crashed/cancelled attempt.
    remove_dir_if_real(&session_dir)?;
    ensure_dir_no_symlink(&session_dir)?;

    let mut sess_cfg = cfg.session_template.clone();
    sess_cfg.workdir = iso.workdir().to_path_buf();
    sess_cfg.harness_dir = Some(harness_tree_dir.to_path_buf());
    sess_cfg.better_home_override = Some(cfg.better_home.clone());
    sess_cfg.interactive = false;
    sess_cfg.max_turns = Some(cfg.rollout_max_turns);
    sess_cfg.max_cost_usd = Some(effective_max_cost_usd);

    let mut engine = AgentEngine::open(
        session_dir.clone(),
        sess_cfg,
        api_key,
        None,
        Some((provider_factory)()),
    )?;
    let (status, summary) = engine.submit(cfg.task.clone(), vec![], cancel.clone()).await?;
    if status == RunStatus::Cancelled || cancel.is_cancelled() {
        let cost = engine.meta.cost_usd;
        let _ = iso.cleanup();
        return Ok(RolloutOutcome::Cancelled { cost_usd: cost });
    }
    if status == RunStatus::Error {
        let _ = iso.cleanup();
        anyhow::bail!("rollout `{label}` failed with runtime/provider error: {summary}");
    }
    if status == RunStatus::StoppedMaxCost && global_budget_limited {
        let cost = engine.meta.cost_usd;
        let _ = iso.cleanup();
        return Ok(RolloutOutcome::StoppedBudget { cost_usd: cost });
    }

    let diff = iso.capture_diff()?;
    let metrics = EvidenceBundle::export_with_extra_secrets(
        &session_dir,
        Some(iso.workdir()),
        Some(&diff),
        auth.as_ref(),
        &extra_secrets,
        &bundle_dir,
    )?;
    iso.cleanup()?;

    Ok(RolloutOutcome::Completed(Box::new(RolloutRecord {
        label: label.to_string(),
        is_base,
        harness_digest: tree.digest(),
        base_isolation,
        session_dir,
        bundle_dir,
        metrics,
    })))
}

fn collect_evidence_refs(state: &EvolveCheckpoint) -> Vec<EvidenceBundleRef> {
    state
        .rollouts
        .values()
        .map(|r| EvidenceBundleRef {
            label: r.label.clone(),
            bundle_dir: r.bundle_dir.clone(),
            metrics: r.metrics.clone(),
        })
        .collect()
}

fn collect_prior_stages(state: &EvolveCheckpoint) -> Vec<PriorStageRef> {
    state
        .stages
        .values()
        .map(|s| PriorStageRef {
            label: s.label.clone(),
            outcome: s.outcome.clone(),
            diff: s.diff.clone(),
            notes: s.notes.clone(),
        })
        .collect()
}

/// Detect which Top-K library entries copied into `context/library/harnesses/` were actually
/// accessed by the Proposer (via bash tool calls in `log/journal.jsonl`) or explicitly cited in
/// its final notes, preventing uninspected Top-K entries from receiving spurious feedback.
fn detect_referenced_library_entries(
    proposer_session_dir: &Path,
    notes: &str,
    copied_slugs: &[String],
) -> Vec<String> {
    if copied_slugs.is_empty() {
        return Vec::new();
    }
    let mut haystack = String::new();
    let journal_path = proposer_session_dir.join("log").join("journal.jsonl");
    if let Ok(meta) = fs::symlink_metadata(&journal_path)
        && !meta.file_type().is_symlink()
        && meta.is_file()
        && let Ok(raw) = fs::read_to_string(&journal_path)
    {
        for line in raw.lines() {
            if let Ok(rec) = better_protocol::decode_trajectory_record(line)
                && let better_protocol::TrajectoryEvent::ToolCallStarted {
                    command: Some(cmd),
                    ..
                } = rec.event
            {
                haystack.push_str(&cmd);
                haystack.push('\n');
            }
        }
    }
    haystack.push_str(notes);

    copied_slugs
        .iter()
        .filter(|slug| haystack.contains(slug.as_str()))
        .cloned()
        .collect()
}

fn record_unique_refs(acc: &mut Vec<String>, incoming: &[String]) {
    for slug in incoming {
        if !acc.contains(slug) {
            acc.push(slug.clone());
        }
    }
}
