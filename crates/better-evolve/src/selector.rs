use better_core::SessionConfig;
use better_harness::{PathKind, SurfaceSpec, TreeDiff};
use better_protocol::RunStatus;
use better_providers::Provider;
use better_session::{BundleMetrics, SecretRedactor};
use regex::Regex;
use secrecy::SecretString;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::OnceLock;
use tokio_util::sync::CancellationToken;

use crate::context_builder::{BlindCandidateInput, build_selector_sandbox};
use crate::library::{AttributionVerdict, ExperienceNote};
use crate::proposer::open_sandbox_engine;

/// Per-candidate safety & mechanism diagnostic computed deterministically before blind selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateAudit {
    pub label: String,
    pub is_base: bool,
    pub unsafe_empty: bool,
    pub trigger_verified: bool,
    #[serde(default)]
    pub any_effect_observed: bool,
    pub changed_files: Vec<String>,
}

/// Result of blind selection + causal attribution across all completed candidates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectionResult {
    pub chosen_label: String,
    pub chosen_anon_id: Option<String>,
    pub chosen_is_base: bool,
    pub fallback: bool,
    pub why: String,
    pub experience: Option<ExperienceNote>,
    pub attribution: AttributionVerdict,
    pub cost_usd: f64,
    pub id_map: BTreeMap<String, String>,
    pub audits: Vec<CandidateAudit>,
}

#[derive(Debug, Clone)]
pub enum SelectionOutcome {
    Selected(SelectionResult),
    Cancelled { cost_usd: f64 },
    SkippedBudget { cost_usd: f64 },
}

/// Extract rule names added or modified in a `hooks.toml` unified diff patch.
/// Returns an empty set when the file was newly added without a patch or only `[limits]` changed.
fn touched_hook_rule_names(diff: &TreeDiff) -> BTreeSet<String> {
    let mut touched = BTreeSet::new();
    let Some(fd) = diff.modified.iter().find(|m| m.path == "hooks.toml") else {
        return touched;
    };
    let mut current_name: Option<String> = None;
    let mut section_dirty = false;

    let parse_name_line = |s: &str| -> Option<String> {
        let rest = s.trim().strip_prefix("name")?.trim();
        let rest = rest.strip_prefix('=')?.trim();
        if let Some(inner) = rest.strip_prefix('"').and_then(|r| r.split('"').next()) {
            let trimmed = inner.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Some(inner) = rest.strip_prefix('\'').and_then(|r| r.split('\'').next()) {
            let trimmed = inner.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        None
    };

    for line in fd.patch.lines() {
        if line.starts_with("+++") || line.starts_with("---") {
            continue;
        }
        if line.starts_with("@@") {
            if section_dirty && let Some(n) = current_name.take() {
                touched.insert(n);
            }
            current_name = None;
            section_dirty = false;
            continue;
        }
        let (prefix, body) = if let Some(rest) = line.strip_prefix("  + ") {
            ('+', rest)
        } else if let Some(rest) = line.strip_prefix("  - ") {
            ('-', rest)
        } else if let Some(rest) = line.strip_prefix('+') {
            ('+', rest)
        } else if let Some(rest) = line.strip_prefix('-') {
            ('-', rest)
        } else if let Some(rest) = line.strip_prefix(' ') {
            (' ', rest)
        } else {
            continue;
        };
        let bt = body.trim();
        if bt.starts_with("[[pre_bash]]")
            || bt.starts_with("[[post_bash]]")
            || bt.starts_with("[[post_turn]]")
            || bt.starts_with("[limits]")
        {
            if section_dirty && let Some(n) = current_name.take() {
                touched.insert(n);
            }
            current_name = None;
            section_dirty = prefix != ' ';
            continue;
        }
        if let Some(name) = parse_name_line(bt) {
            match prefix {
                '+' => {
                    touched.insert(name.clone());
                    current_name = Some(name);
                    section_dirty = true;
                }
                ' ' => {
                    current_name = Some(name);
                    if section_dirty && let Some(ref n) = current_name {
                        touched.insert(n.clone());
                    }
                }
                '-' => {
                    // Deleted rule name should not be credited as a newly triggered rule.
                    section_dirty = true;
                }
                _ => {}
            }
            continue;
        }
        if matches!(prefix, '+' | '-') && !bt.is_empty() && !bt.starts_with('#') {
            section_dirty = true;
            if let Some(ref n) = current_name {
                touched.insert(n.clone());
            }
        }
    }
    if section_dirty && let Some(n) = current_name {
        touched.insert(n);
    }
    touched
}

fn hooks_config_triggered(diff: &TreeDiff, metrics: &BundleMetrics) -> bool {
    let touched = touched_hook_rule_names(diff);
    if touched.is_empty() {
        return metrics.hook_hits.values().copied().sum::<u64>() > 0;
    }
    metrics.hook_hits.iter().any(|(k, &count)| {
        count > 0
            && touched.iter().any(|rn| {
                k.split(':').nth(1) == Some(rn.as_str()) || k.as_str() == rn.as_str()
            })
    })
}

fn evaluate_diff_triggers(
    diff: &TreeDiff,
    metrics: &BundleMetrics,
    spec: &SurfaceSpec,
) -> (bool, bool) {
    if diff.is_empty() {
        return (false, false);
    }

    let mut added_or_modified: Vec<&str> = diff.added.iter().map(String::as_str).collect();
    added_or_modified.extend(diff.modified.iter().map(|m| m.path.as_str()));

    if added_or_modified.is_empty() {
        // Removal-only diff cannot be verified as triggered via runtime component hits.
        return (false, false);
    }

    let mut has_always_on = false;
    let mut conditional_count = 0usize;
    let mut conditional_verified = 0usize;

    for rel in added_or_modified {
        let Ok((_, kind)) = spec.classify(rel) else {
            continue;
        };
        match kind {
            PathKind::AlwaysOn => {
                has_always_on = true;
            }
            PathKind::SkillDoc { .. } => {
                conditional_count += 1;
                let key = format!("skill:{rel}");
                if metrics.component_hits.get(&key).copied().unwrap_or(0) > 0 {
                    conditional_verified += 1;
                }
            }
            PathKind::Script { .. } | PathKind::SkillScript { .. } => {
                conditional_count += 1;
                let key = format!("script:{rel}");
                if metrics.component_hits.get(&key).copied().unwrap_or(0) > 0 {
                    conditional_verified += 1;
                }
            }
            PathKind::SubAgent { .. } => {
                conditional_count += 1;
                let key = format!("sub_agent:{rel}");
                if metrics.component_hits.get(&key).copied().unwrap_or(0) > 0 {
                    conditional_verified += 1;
                }
            }
            PathKind::HooksConfig => {
                conditional_count += 1;
                if hooks_config_triggered(diff, metrics) {
                    conditional_verified += 1;
                }
            }
        }
    }

    let all_verified = if conditional_count > 0 {
        conditional_verified == conditional_count
    } else {
        has_always_on
    };
    let any_effect = has_always_on || conditional_verified > 0;
    (all_verified, any_effect)
}

/// Check deterministically whether ALL newly added or modified conditional components
/// (skills, scripts, sub-agents, hooks) in `diff` actually recorded runtime hits in `metrics`.
/// Returns `false` for empty diffs or removal-only diffs that cannot be verified by hit counts.
pub fn check_trigger_verified(
    diff: &TreeDiff,
    metrics: &BundleMetrics,
    spec: &SurfaceSpec,
) -> bool {
    evaluate_diff_triggers(diff, metrics, spec).0
}

/// Check whether at least one added/modified file in `diff` actually took effect at runtime
/// (`AGENTS.md` always-on OR >= 1 triggered conditional component). Used to reject multi-file
/// placebo edits where zero changed components ever triggered.
pub fn check_any_effect_observed(
    diff: &TreeDiff,
    metrics: &BundleMetrics,
    spec: &SurfaceSpec,
) -> bool {
    evaluate_diff_triggers(diff, metrics, spec).1
}

/// Disciplined causal attribution:
/// - If a non-base candidate won: 1 verified file -> `Helped`, >1 files with observed effect -> `Confounded`, else `NoObservedEffect`.
/// - If base won over evaluated non-base candidates that crashed/emptied or triggered-and-lost -> `Hurt`.
pub fn compute_attribution(
    chosen_is_base: bool,
    diff: Option<&TreeDiff>,
    trigger_verified: bool,
) -> AttributionVerdict {
    compute_attribution_with_audits(chosen_is_base, diff, trigger_verified, &[])
}

pub fn compute_attribution_with_audits(
    chosen_is_base: bool,
    diff: Option<&TreeDiff>,
    trigger_verified: bool,
    audits: &[CandidateAudit],
) -> AttributionVerdict {
    if chosen_is_base {
        let non_base: Vec<&CandidateAudit> = audits.iter().filter(|a| !a.is_base).collect();
        if !non_base.is_empty()
            && non_base
                .iter()
                .all(|a| a.unsafe_empty || a.trigger_verified)
        {
            return AttributionVerdict::Hurt;
        }
        return AttributionVerdict::NoObservedEffect;
    }
    let Some(diff) = diff else {
        return AttributionVerdict::NoObservedEffect;
    };
    match diff.changed_file_count() {
        0 => AttributionVerdict::NoObservedEffect,
        1 => {
            if trigger_verified {
                AttributionVerdict::Helped
            } else {
                AttributionVerdict::NoObservedEffect
            }
        }
        _ => {
            if trigger_verified {
                return AttributionVerdict::Confounded;
            }
            let touches_always_on = diff.added.iter().any(|p| p == "AGENTS.md")
                || diff.modified.iter().any(|m| m.path == "AGENTS.md");
            let any_audit_effect = audits.iter().any(|a| !a.is_base && a.any_effect_observed);
            if touches_always_on || any_audit_effect {
                AttributionVerdict::Confounded
            } else {
                AttributionVerdict::NoObservedEffect
            }
        }
    }
}

struct SelectorRegexes {
    choice: Regex,
    why: Regex,
    experience: Regex,
    cue: Regex,
    lesson: Regex,
    evidence: Regex,
}

fn selector_regexes() -> &'static SelectorRegexes {
    static RES: OnceLock<SelectorRegexes> = OnceLock::new();
    RES.get_or_init(|| SelectorRegexes {
        choice: Regex::new(
            r"(?is)```[ \t]*choice[ \t]*\r?\n[ \t]*(?:candidate[ \t]+)?[<`]?([A-Za-z0-9_-]+)[>`]?[ \t]*(?:\r?\n)?[ \t]*```",
        )
        .expect("valid choice regex"),
        why: Regex::new(r"(?is)<why>(.*?)</why>").expect("valid why regex"),
        experience: Regex::new(r"(?is)<experience>(.*?)</experience>")
            .expect("valid experience regex"),
        cue: Regex::new(r"(?is)<cue>(.*?)</cue>").expect("valid cue regex"),
        lesson: Regex::new(r"(?is)<lesson>(.*?)</lesson>").expect("valid lesson regex"),
        evidence: Regex::new(r"(?is)<evidence>(.*?)</evidence>").expect("valid evidence regex"),
    })
}

/// Parse the selector's final verdict, always using the LAST matching block to resist quoted
/// prompt templates or candidate prompt injection.
pub fn parse_selector_reply(reply: &str) -> (Option<String>, String, Option<ExperienceNote>) {
    let res = selector_regexes();
    let chosen_id = res
        .choice
        .captures_iter(reply)
        .last()
        .map(|c| c[1].trim().to_ascii_uppercase());

    let why = res
        .why
        .captures_iter(reply)
        .last()
        .map(|c| c[1].trim().to_string())
        .unwrap_or_default();

    let experience = res.experience.captures_iter(reply).last().and_then(|c| {
        let block = &c[1];
        let cue = res
            .cue
            .captures_iter(block)
            .last()
            .map(|m| m[1].trim().to_string())
            .unwrap_or_default();
        let lesson = res
            .lesson
            .captures_iter(block)
            .last()
            .map(|m| m[1].trim().to_string())
            .unwrap_or_default();
        let evidence = res
            .evidence
            .captures_iter(block)
            .last()
            .map(|m| m[1].trim().to_string())
            .unwrap_or_default();
        let note = ExperienceNote {
            cue,
            lesson,
            evidence,
        };
        note.is_valid().then_some(note)
    });

    (chosen_id, why, experience)
}

/// Select at most one representative safe rollout per unique `(is_base, harness_digest)` so
/// multi-replicate baselines do not receive N× voting slots against single-rollout candidates.
fn deduplicate_safe_candidates(
    candidates: &[BlindCandidateInput],
    safe_indices: &[usize],
) -> Vec<usize> {
    let mut best_by_key: BTreeMap<(bool, String), usize> = BTreeMap::new();
    for &idx in safe_indices {
        let c = &candidates[idx];
        let key = (c.is_base, c.harness_digest.clone());
        match best_by_key.get(&key).copied() {
            None => {
                best_by_key.insert(key, idx);
            }
            Some(prev_idx) => {
                let prev = &candidates[prev_idx];
                let rank = |m: &BundleMetrics| {
                    let not_done = u8::from(m.status != "done");
                    (not_done, m.tool_failures, m.turns)
                };
                if rank(&c.metrics) < rank(&prev.metrics) {
                    best_by_key.insert(key, idx);
                }
            }
        }
    }
    let mut out: Vec<usize> = best_by_key.into_values().collect();
    out.sort_unstable();
    out
}

/// Filter unsafe empty-deliverable candidates, run anonymized blind selection when >= 2 distinct
/// safe harnesses exist (and budget permits), and assign disciplined causal attribution.
#[allow(clippy::too_many_arguments)]
pub async fn run_blind_selection(
    sandbox_root: &Path,
    session_dir: &Path,
    better_home: &Path,
    run_dir: &Path,
    task_slug: &str,
    task_text: &str,
    candidates: &[BlindCandidateInput],
    diffs_by_label: &BTreeMap<String, TreeDiff>,
    base_session_cfg: &SessionConfig,
    api_key: Option<SecretString>,
    provider: Box<dyn Provider>,
    redactor: &SecretRedactor,
    max_turns: u64,
    remaining_budget_usd: f64,
    spec: &SurfaceSpec,
    cancel: CancellationToken,
) -> anyhow::Result<SelectionOutcome> {
    if candidates.is_empty() {
        anyhow::bail!("cannot run selection with zero candidates");
    }
    if cancel.is_cancelled() {
        return Ok(SelectionOutcome::Cancelled { cost_usd: 0.0 });
    }

    let mut audits = Vec::with_capacity(candidates.len());
    for c in candidates {
        let diff_opt = diffs_by_label.get(&c.label);
        let (trigger_verified, any_effect_observed) = if c.is_base {
            (true, true)
        } else {
            diff_opt
                .map(|d| evaluate_diff_triggers(d, &c.metrics, spec))
                .unwrap_or((false, false))
        };
        let mut changed_files = Vec::new();
        if let Some(d) = diff_opt {
            changed_files.extend(d.added.iter().cloned());
            changed_files.extend(d.removed.iter().cloned());
            changed_files.extend(d.modified.iter().map(|m| m.path.clone()));
            changed_files.sort();
        }
        audits.push(CandidateAudit {
            label: c.label.clone(),
            is_base: c.is_base,
            unsafe_empty: !c.metrics.deliverable_non_empty,
            trigger_verified,
            any_effect_observed,
            changed_files,
        });
    }

    let safe_indices: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.metrics.deliverable_non_empty)
        .map(|(i, _)| i)
        .collect();
    let dedup_safe = deduplicate_safe_candidates(candidates, &safe_indices);

    let unique_digests: BTreeSet<&str> = dedup_safe
        .iter()
        .map(|&i| candidates[i].harness_digest.as_str())
        .collect();

    let base_fallback_idx = dedup_safe
        .iter()
        .copied()
        .find(|&i| candidates[i].is_base)
        .or_else(|| dedup_safe.first().copied())
        .or_else(|| candidates.iter().position(|c| c.is_base))
        .unwrap_or(0);

    // Zero-cost deterministic shortcut whenever <= 1 unique safe harness exists (including
    // multi-replicate base-only runs).
    if dedup_safe.len() <= 1 || unique_digests.len() <= 1 {
        let chosen = &candidates[base_fallback_idx];
        let audit = &audits[base_fallback_idx];
        let attribution = compute_attribution_with_audits(
            chosen.is_base,
            diffs_by_label.get(&chosen.label),
            audit.trigger_verified,
            &audits,
        );
        let why = if safe_indices.is_empty() {
            "All candidates produced empty deliverables; falling back to baseline.".to_string()
        } else {
            format!(
                "Only one unique harness (`{}`) produced a non-empty deliverable; selected deterministically.",
                chosen.label
            )
        };
        return Ok(SelectionOutcome::Selected(SelectionResult {
            chosen_label: chosen.label.clone(),
            chosen_anon_id: None,
            chosen_is_base: chosen.is_base,
            fallback: safe_indices.is_empty(),
            why,
            experience: None,
            attribution,
            cost_usd: 0.0,
            id_map: BTreeMap::new(),
            audits,
        }));
    }

    // Paid LLM blind selection is needed: strictly respect global budget ceiling!
    if remaining_budget_usd <= 0.0 {
        return Ok(SelectionOutcome::SkippedBudget { cost_usd: 0.0 });
    }

    let safe_candidates: Vec<BlindCandidateInput> = dedup_safe
        .iter()
        .map(|&i| candidates[i].clone())
        .collect();

    let sandbox =
        build_selector_sandbox(sandbox_root, task_slug, task_text, &safe_candidates, redactor)?;

    let mut engine = open_sandbox_engine(
        session_dir,
        &sandbox.root,
        ".selector_home",
        better_home,
        run_dir,
        &[],
        base_session_cfg,
        api_key,
        provider,
        max_turns,
        Some(remaining_budget_usd),
    )?;

    let prompt = "Read `MISSION.md`, `context/task.md`, and every candidate directory under `context/candidates/`, then output your blind selection in the exact required format.".to_string();
    let (status, reply) = engine.submit(prompt, vec![], cancel.clone()).await?;
    let mut cost_usd = engine.meta.cost_usd;

    if status == RunStatus::Cancelled || cancel.is_cancelled() {
        return Ok(SelectionOutcome::Cancelled { cost_usd });
    }
    if status == RunStatus::StoppedMaxCost {
        return Ok(SelectionOutcome::SkippedBudget { cost_usd });
    }
    if !matches!(status, RunStatus::Done | RunStatus::Replied) {
        anyhow::bail!("blind selector ended with {status:?}: {reply}");
    }

    let (mut chosen_id_opt, mut why, mut experience) = parse_selector_reply(&reply);
    let mut resolved_label = chosen_id_opt
        .as_ref()
        .and_then(|id| sandbox.id_to_label.get(id).cloned());

    // If the choice block was missing/invalid, OR a non-base candidate was selected without a
    // valid `<experience>` block, grant one cheap format-repair retry when budget permits.
    let chosen_is_non_base = resolved_label
        .as_ref()
        .and_then(|lbl| candidates.iter().find(|c| &c.label == lbl))
        .is_some_and(|c| !c.is_base);
    let needs_repair = resolved_label.is_none() || (chosen_is_non_base && experience.is_none());
    if needs_repair && cost_usd < remaining_budget_usd && !cancel.is_cancelled() {
        let valid_ids: Vec<&str> = sandbox.id_to_label.keys().map(String::as_str).collect();
        let repair_prompt = if resolved_label.is_none() {
            format!(
                "Your previous reply did not contain a valid `choice` code block matching one of [{}]. Reply now ONLY with:\n```choice\n<ONE_OF_VALID_IDS>\n```\n<why>...</why>\n<experience><cue>...</cue><lesson>...</lesson><evidence>...</evidence></experience>",
                valid_ids.join(", ")
            )
        } else {
            format!(
                "Your previous reply selected `{}` but omitted a complete `<experience>` block (`<cue>`, `<lesson>`, `<evidence>` must all be non-empty). Reply now with your complete final verdict including the `choice` block, `<why>`, and `<experience>`.",
                chosen_id_opt.as_deref().unwrap_or("")
            )
        };
        if let Ok((r_status, r_reply)) = engine.submit(repair_prompt, vec![], cancel.clone()).await {
            cost_usd = engine.meta.cost_usd;
            if r_status == RunStatus::Cancelled || cancel.is_cancelled() {
                return Ok(SelectionOutcome::Cancelled { cost_usd });
            }
            if matches!(r_status, RunStatus::Done | RunStatus::Replied) {
                let (r_id, r_why, r_exp) = parse_selector_reply(&r_reply);
                let r_resolved = r_id
                    .as_ref()
                    .and_then(|id| sandbox.id_to_label.get(id).cloned());
                if r_resolved.is_some() {
                    chosen_id_opt = r_id;
                    resolved_label = r_resolved;
                    if !r_why.is_empty() {
                        why = r_why;
                    }
                    if r_exp.is_some() {
                        experience = r_exp;
                    }
                } else if experience.is_none() && r_exp.is_some() {
                    experience = r_exp;
                }
            }
        }
    }

    let (chosen_label, chosen_anon_id, fallback, final_why) = match resolved_label {
        Some(label) => (
            label,
            chosen_id_opt,
            false,
            if why.is_empty() {
                "Selected by blind evaluator.".to_string()
            } else {
                why
            },
        ),
        None => (
            candidates[base_fallback_idx].label.clone(),
            None,
            true,
            format!(
                "Blind selector returned invalid or missing choice; safely fell back to `{}`.",
                candidates[base_fallback_idx].label
            ),
        ),
    };

    let chosen_idx = candidates
        .iter()
        .position(|c| c.label == chosen_label)
        .unwrap_or(base_fallback_idx);
    let chosen = &candidates[chosen_idx];
    let audit = &audits[chosen_idx];
    let attribution = compute_attribution_with_audits(
        chosen.is_base,
        diffs_by_label.get(&chosen.label),
        audit.trigger_verified,
        &audits,
    );

    Ok(SelectionOutcome::Selected(SelectionResult {
        chosen_label: chosen.label.clone(),
        chosen_anon_id,
        chosen_is_base: chosen.is_base,
        fallback,
        why: final_why,
        experience,
        attribution,
        cost_usd,
        id_map: sandbox.id_to_label,
        audits,
    }))
}
