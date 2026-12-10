use anyhow::Context;
use better_harness::{HarnessTree, RESERVED_SCRIPT_STEMS, SurfaceSpec, TreeDiff};
use better_session::{BundleMetrics, SecretRedactor};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use crate::library::{
    DomainLibrary, ensure_dir_no_symlink, normalize_lstat, remove_dir_if_real, write_file_no_symlink,
};

/// Reference to one exported rollout bundle placed inside the Proposer's `context/` tree.
#[derive(Debug, Clone)]
pub struct EvidenceBundleRef {
    pub label: String,
    pub bundle_dir: PathBuf,
    pub metrics: BundleMetrics,
}

/// Summary of a prior evolution stage exposed to multi-round / multi-branch Proposers.
#[derive(Debug, Clone)]
pub struct PriorStageRef {
    pub label: String,
    pub outcome: String,
    pub diff: Option<TreeDiff>,
    pub notes: Option<String>,
}

/// Optional multi-round / multi-branch context passed into `build_proposer_sandbox_with_context`.
#[derive(Debug, Clone, Default)]
pub struct ProposerStageContext {
    /// Human-readable label of `parent_tree` currently materialized in `context/harness/` (e.g. `"base"` or `"seq-r1"`).
    pub parent_label: String,
    /// Optional branch diversity guidance for `Agg` mode (e.g. `"branch 2 of 3"`).
    pub branch_note: Option<String>,
    /// Prior completed stages (diffs written to `context/diffs/<label>.diff`).
    pub prior_stages: Vec<PriorStageRef>,
}

/// Built Proposer sandbox containing read-only evidence (`context/`) and writable `context/harness/`.
#[derive(Debug, Clone)]
pub struct ProposerSandbox {
    pub root: PathBuf,
    pub harness_dir: PathBuf,
    pub mission_path: PathBuf,
    pub library_entries_copied: usize,
    pub referenced_library_entries: Vec<String>,
}

fn copy_text_no_symlink_redacted(
    src: &Path,
    dst: &Path,
    redactor: &SecretRedactor,
    scrub_tokens: &[String],
) -> anyhow::Result<()> {
    let norm_src = normalize_lstat(src);
    let meta = fs::symlink_metadata(&norm_src)
        .with_context(|| format!("missing file {}", norm_src.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        anyhow::bail!("refusing to copy symlink or non-file {}", norm_src.display());
    }
    let mut text = fs::read_to_string(&norm_src)?;
    text = redactor.redact(&text);
    for tok in scrub_tokens {
        if !tok.is_empty() && text.contains(tok.as_str()) {
            text = text.replace(tok.as_str(), "[CANDIDATE]");
        }
    }
    write_file_no_symlink(dst, text.as_bytes())
}

/// Build the file-tree evidence sandbox for one Proposer stage.
#[allow(clippy::too_many_arguments)]
pub fn build_proposer_sandbox(
    sandbox_root: &Path,
    task_text: &str,
    parent_tree: &HarnessTree,
    bundles: &[EvidenceBundleRef],
    library: Option<&DomainLibrary>,
    library_top_k: usize,
    redactor: &SecretRedactor,
    spec: &SurfaceSpec,
) -> anyhow::Result<ProposerSandbox> {
    build_proposer_sandbox_with_context(
        sandbox_root,
        task_text,
        parent_tree,
        bundles,
        library,
        library_top_k,
        redactor,
        spec,
        None,
    )
}

/// Build the file-tree evidence sandbox for one Proposer stage with optional multi-round/branch
/// stage history (prior diffs under `context/diffs/<label>.diff` and sibling summaries).
#[allow(clippy::too_many_arguments)]
pub fn build_proposer_sandbox_with_context(
    sandbox_root: &Path,
    task_text: &str,
    parent_tree: &HarnessTree,
    bundles: &[EvidenceBundleRef],
    library: Option<&DomainLibrary>,
    library_top_k: usize,
    redactor: &SecretRedactor,
    spec: &SurfaceSpec,
    stage_ctx: Option<&ProposerStageContext>,
) -> anyhow::Result<ProposerSandbox> {
    let norm_root = normalize_lstat(sandbox_root);
    remove_dir_if_real(&norm_root)?;
    let ctx_dir = norm_root.join("context");
    let rollouts_dir = ctx_dir.join("rollouts");
    let metrics_dir = ctx_dir.join("metrics");
    let deliverables_dir = ctx_dir.join("deliverables");
    let harness_dir = ctx_dir.join("harness");

    ensure_dir_no_symlink(&norm_root)?;
    ensure_dir_no_symlink(&ctx_dir)?;
    ensure_dir_no_symlink(&rollouts_dir)?;
    ensure_dir_no_symlink(&metrics_dir)?;
    ensure_dir_no_symlink(&deliverables_dir)?;

    write_file_no_symlink(&ctx_dir.join("task.md"), redactor.redact(task_text).as_bytes())?;

    let mut rollout_index = String::new();
    for b in bundles {
        let src_rollout = b.bundle_dir.join("rollout.md");
        if src_rollout.is_file() {
            copy_text_no_symlink_redacted(
                &src_rollout,
                &rollouts_dir.join(format!("{}.md", b.label)),
                redactor,
                &[],
            )?;
        }
        let src_metrics = b.bundle_dir.join("metrics.json");
        if src_metrics.is_file() {
            copy_text_no_symlink_redacted(
                &src_metrics,
                &metrics_dir.join(format!("{}.json", b.label)),
                redactor,
                &[],
            )?;
        }
        let dst_deliv = deliverables_dir.join(&b.label);
        ensure_dir_no_symlink(&dst_deliv)?;
        for fname in ["final_reply.md", "workspace.patch", "changed_files.json"] {
            let src = b.bundle_dir.join("deliverables").join(fname);
            if src.is_file() {
                copy_text_no_symlink_redacted(&src, &dst_deliv.join(fname), redactor, &[])?;
            }
        }
        rollout_index.push_str(&format!(
            "- `{}`: status={}, turns={}, tool_failures={}, deliverable_non_empty={}, component_hits={:?}, hook_hits={:?}\n",
            b.label,
            b.metrics.status,
            b.metrics.turns,
            b.metrics.tool_failures,
            b.metrics.deliverable_non_empty,
            b.metrics.component_hits,
            b.metrics.hook_hits,
        ));
    }

    let mut diffs_hint = String::new();
    let mut stage_history_section = String::new();
    if let Some(ctx) = stage_ctx {
        if !ctx.parent_label.is_empty() || ctx.branch_note.is_some() {
            stage_history_section.push_str("## Current Evolution Context\n");
            if !ctx.parent_label.is_empty() {
                stage_history_section.push_str(&format!(
                    "- `context/harness/` currently starts from `{}`.\n",
                    ctx.parent_label
                ));
            }
            if let Some(ref note) = ctx.branch_note {
                stage_history_section.push_str(&format!("- Branch assignment: {note}\n"));
            }
        }
        if !ctx.prior_stages.is_empty() {
            let diffs_dir = ctx_dir.join("diffs");
            let mut wrote_any_diff = false;
            if stage_history_section.is_empty() {
                stage_history_section.push_str("## Prior Stages\n");
            } else {
                stage_history_section.push_str("\n### Prior Stages\n");
            }
            for ps in &ctx.prior_stages {
                let mut diff_ref = String::new();
                if let Some(ref diff) = ps.diff
                    && !diff.is_empty()
                {
                    if !wrote_any_diff {
                        ensure_dir_no_symlink(&diffs_dir)?;
                        wrote_any_diff = true;
                    }
                    let diff_text = redactor.redact(&diff.format_human());
                    write_file_no_symlink(
                        &diffs_dir.join(format!("{}.diff", ps.label)),
                        diff_text.as_bytes(),
                    )?;
                    diff_ref = format!(" (diff: `context/diffs/{}.diff`)", ps.label);
                }
                let note_preview = ps
                    .notes
                    .as_deref()
                    .map(|n| {
                        let single = n.split_whitespace().collect::<Vec<_>>().join(" ");
                        let truncated: String = single.chars().take(180).collect();
                        if truncated.is_empty() {
                            String::new()
                        } else {
                            format!(" — {}", redactor.redact(&truncated))
                        }
                    })
                    .unwrap_or_default();
                stage_history_section.push_str(&format!(
                    "- `{}` [{}]{diff_ref}{note_preview}\n",
                    ps.label, ps.outcome
                ));
            }
            if wrote_any_diff {
                diffs_hint = "- `context/diffs/<label>.diff`: harness diffs tried in prior stages\n"
                    .to_string();
            }
            stage_history_section.push('\n');
        } else if !stage_history_section.is_empty() {
            stage_history_section.push('\n');
        }
    }

    let referenced_library_entries = match library {
        Some(lib) => lib.copy_readonly_top_k(&ctx_dir.join("library"), library_top_k, spec)?,
        None => Vec::new(),
    };
    let library_entries_copied = referenced_library_entries.len();

    parent_tree.write_to_dir(&harness_dir, spec)?;

    let library_hint = if library_entries_copied > 0 {
        format!(
            "- `context/library/INDEX.md`, `context/library/GRAPH.txt`, and `context/library/harnesses/` ({library_entries_copied} archived entry/entries in this domain; read-only reference — copy selectively only when relevant)\n"
        )
    } else {
        String::new()
    };

    let reserved_stems = RESERVED_SCRIPT_STEMS.join(", ");
    let mission = format!(
        "# Harness Improvement Mission\n\n\
         Inspect the evidence tree under `context/` and make minimal, targeted edits ONLY inside `context/harness/` to improve agent reliability and output quality on this task.\n\n\
         ## Evidence Layout\n\
         - `context/task.md`: original task prompt\n\
         - `context/rollouts/<label>.md`: full execution trajectories\n\
         - `context/metrics/<label>.json`: structured turn/error/cost/hit metrics\n\
         - `context/deliverables/<label>/`: final reply and workspace diff\n\
         {diffs_hint}\
         {library_hint}\
         - `context/harness/`: the editable Harness file tree\n\n\
         {stage_history_section}\
         ## Rollout Summary\n\
         {rollout_index}\n\
         ## Rollout Runtime Environment\n\
         - Isolated evolution rollouts ONLY expose the `bash` tool (multi-agent `spawn_agent` is disabled during rollouts). Do NOT add `sub_agents/` during evolution; focus on `skills/`, `scripts/`, `hooks.toml`, and `AGENTS.md`.\n\
         - At rollout runtime, `$BETTER_HARNESS_DIR` points to the frozen harness root. `scripts/` is prepended to `PATH` (executable directly by filename or `\"$BETTER_HARNESS_DIR/scripts/<file>\"`), whereas `skills/<name>/scripts/` is NOT on `PATH` and must be invoked via `\"$BETTER_HARNESS_DIR/skills/<name>/scripts/<file>\"`.\n\
         - To test scripts locally in this sandbox, run with `BETTER_HARNESS_DIR=\"$PWD/context/harness\"`.\n\
         - Attribution discipline: changing a single focused file yields clean `Helped` causal attribution; modifying multiple files simultaneously is marked `Confounded`. Prefer one clean, verifiable change per stage.\n\n\
         ## Surface Constraints (Enforced by Static Validator)\n\
         - Allowed paths ONLY:\n\
           - `AGENTS.md` (non-empty, max {} chars; preserve `{{transcript_path}}` and `{{image_part}}` placeholders if present)\n\
           - `skills/<name>/SKILL.md` (YAML `---` or TOML `+++` frontmatter: `name` matching `<name>`, non-empty `description`, non-empty `triggers` list, optional `requires` list referencing existing skills/scripts without cycles, plus non-empty body)\n\
           - `skills/<name>/scripts/<file>.{{py,sh}}` and `scripts/<file>.{{py,sh}}`\n\
           - `hooks.toml`\n\
           - `sub_agents/<name>/AGENT.md` (frontmatter strictly limited to: `name`, `description`, `max_turns`, `provider`, `model`, `tools`, `disallowed_tools`, `isolation`, `background`, `max_cost_usd`; unknown fields are rejected)\n\
         - Slug & script rules: `<name>` and script stems must match lowercase `^[a-z0-9][a-z0-9_-]{{0,47}}$`. Script stems must NOT collide with reserved system commands ({reserved_stems}).\n\
         - `hooks.toml` schema (unknown fields are rejected):\n\
           ```toml\n\
           [limits]\n\
           default_timeout_ms = 5000\n\
           max_post_turn_retries = 2\n\n\
           [[pre_bash]] # requires name + either (pattern + action = \"allow\"|\"block\") or command (string, no shell metacharacters)\n\
           name = \"rule-slug\"\n\
           pattern = \"regex\"\n\
           action = \"block\"\n\
           message = \"reason\"\n\n\
           [[post_bash]] # requires name + command (string, optional pattern/timeout_ms)\n\
           [[post_turn]] # requires name + command (string, optional timeout_ms)\n\
           ```\n\
         - Do NOT add README files, symlinks, `__pycache__` artifacts, or shell metacharacters (`|`, `;`, `&`, `>`, `<`, `` ` ``, `$()`, etc.) in `hooks.toml` commands.\n\
         - Prefer putting detailed procedures in on-demand `skills/` or deterministic `scripts/` instead of bloating `AGENTS.md`.\n\
         - If the baseline already succeeded cleanly and no targeted improvement is justified, leave `context/harness/` unchanged and put `<decision>KEEP_BASE</decision>` on its own line in your final reply.\n",
        spec.always_on_max_chars
    );

    let mission_path = norm_root.join("MISSION.md");
    write_file_no_symlink(&mission_path, mission.as_bytes())?;

    Ok(ProposerSandbox {
        root: norm_root,
        harness_dir,
        mission_path,
        library_entries_copied,
        referenced_library_entries,
    })
}

/// Candidate submitted for anonymized blind selection.
#[derive(Debug, Clone)]
pub struct BlindCandidateInput {
    pub label: String,
    pub is_base: bool,
    pub harness_digest: String,
    pub bundle_dir: PathBuf,
    pub metrics: BundleMetrics,
}

/// Built blind selector sandbox plus mapping from anonymous ID (`A`, `B`, ...) back to candidate label.
#[derive(Debug, Clone)]
pub struct SelectorSandbox {
    pub root: PathBuf,
    pub mission_path: PathBuf,
    pub id_to_label: BTreeMap<String, String>,
}

/// Deterministically shuffle candidates (seeded by SHA-256 of task_slug + candidate digests) and
/// materialize an anonymized evidence sandbox stripping all identifying labels (`base`, `seq-r1`, etc.).
pub fn build_selector_sandbox(
    sandbox_root: &Path,
    task_slug: &str,
    task_text: &str,
    candidates: &[BlindCandidateInput],
    redactor: &SecretRedactor,
) -> anyhow::Result<SelectorSandbox> {
    let norm_root = normalize_lstat(sandbox_root);
    remove_dir_if_real(&norm_root)?;
    let ctx_dir = norm_root.join("context");
    let cands_dir = ctx_dir.join("candidates");
    ensure_dir_no_symlink(&norm_root)?;
    ensure_dir_no_symlink(&ctx_dir)?;
    ensure_dir_no_symlink(&cands_dir)?;
    write_file_no_symlink(&ctx_dir.join("task.md"), redactor.redact(task_text).as_bytes())?;

    // Deterministic Fisher-Yates shuffle keyed by SHA-256 so blind IDs avoid position bias.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    let mut seed_hasher = Sha256::new();
    seed_hasher.update(task_slug.as_bytes());
    for c in candidates {
        seed_hasher.update(c.harness_digest.as_bytes());
        seed_hasher.update(c.label.as_bytes());
    }
    let mut seed: [u8; 32] = seed_hasher.finalize().into();

    for i in (1..order.len()).rev() {
        let mut h = Sha256::new();
        h.update(seed);
        h.update((i as u64).to_be_bytes());
        seed = h.finalize().into();
        let r = u64::from_be_bytes(seed[..8].try_into().expect("8 bytes"));
        let j = (r as usize) % (i + 1);
        order.swap(i, j);
    }

    // Tokens that could leak candidate identity if echoed inside final_reply.md or workspace.patch.
    let mut scrub_tokens = Vec::new();
    for c in candidates {
        scrub_tokens.push(format!("sessions/rollout-{}", c.label));
        scrub_tokens.push(format!("bundles/{}", c.label));
        scrub_tokens.push(format!("rollout-{}", c.label));
        if !c.harness_digest.is_empty() {
            scrub_tokens.push(c.harness_digest.clone());
        }
    }
    scrub_tokens.sort_by_key(|a| std::cmp::Reverse(a.len()));
    scrub_tokens.dedup();

    let mut id_to_label = BTreeMap::new();
    let mut candidate_list_md = String::new();

    for (slot, &orig_idx) in order.iter().enumerate() {
        let cand = &candidates[orig_idx];
        let anon_id = slot_id(slot);
        id_to_label.insert(anon_id.clone(), cand.label.clone());

        let dst = cands_dir.join(&anon_id);
        ensure_dir_no_symlink(&dst)?;
        for fname in ["final_reply.md", "workspace.patch", "changed_files.json"] {
            let src = cand.bundle_dir.join("deliverables").join(fname);
            if src.is_file() {
                copy_text_no_symlink_redacted(&src, &dst.join(fname), redactor, &scrub_tokens)?;
            }
        }
        if let Some(tool_summary) =
            build_anonymized_tool_summary(&cand.bundle_dir.join("rollout.md"), redactor, &scrub_tokens)
        {
            write_file_no_symlink(&dst.join("tool_summary.md"), tool_summary.as_bytes())?;
        }
        let safe_stats = serde_json::json!({
            "candidate_id": anon_id,
            "status": cand.metrics.status,
            "turns": cand.metrics.turns,
            "tool_failures": cand.metrics.tool_failures,
            "deliverable_non_empty": cand.metrics.deliverable_non_empty,
            "changed_files_count": cand.metrics.changed_files_count,
        });
        write_file_no_symlink(
            &dst.join("summary.json"),
            &serde_json::to_vec_pretty(&safe_stats)?,
        )?;
        candidate_list_md.push_str(&format!(
            "- `{anon_id}`: `context/candidates/{anon_id}/` (status={}, tool_failures={}, changed_files={})\n",
            cand.metrics.status, cand.metrics.tool_failures, cand.metrics.changed_files_count
        ));
    }

    let mission = format!(
        "# Blind Candidate Selection Mission\n\n\
         Compare the anonymized candidate deliverables under `context/candidates/` against `context/task.md`.\n\
         Inspect `final_reply.md`, `workspace.patch`, `changed_files.json`, `tool_summary.md` (if present), and `summary.json` for every candidate.\n\n\
         ## Candidates\n\
         {candidate_list_md}\n\
         ## Ordered Evaluation Criteria\n\
         1. Task correctness and completeness against `context/task.md`.\n\
         2. Non-empty, verifiable deliverables, clean workspace diff, and verified test/command runs in `tool_summary.md`.\n\
         3. Lower error rate and fewer unresolved tool failures.\n\
         4. Clarity and conciseness of final output.\n\n\
         ## Required Output Format\n\
         End your final reply with the exact bare candidate ID (e.g. `A` or `B`, with NO angle brackets):\n\
         ```choice\nA\n```\n\
         <why>Concise justification comparing the chosen candidate against the others.</why>\n\
         <experience>\n\
         <cue>When future tasks should consider reusing this approach.</cue>\n\
         <lesson>Concrete reusable practice observed from the winning deliverable.</lesson>\n\
         <evidence>Specific file or outcome evidence supporting this choice.</evidence>\n\
         </experience>\n"
    );

    let mission_path = norm_root.join("MISSION.md");
    write_file_no_symlink(&mission_path, mission.as_bytes())?;

    Ok(SelectorSandbox {
        root: norm_root,
        mission_path,
        id_to_label,
    })
}

/// Extract a sanitized, anonymized summary of `tool_call` / `tool_result` audit events from a
/// bundle's `rollout.md` so the blind selector can verify whether tests/builds actually passed
/// without exposing candidate labels, harness paths, or hook/component identity.
fn build_anonymized_tool_summary(
    rollout_md_path: &Path,
    redactor: &SecretRedactor,
    scrub_tokens: &[String],
) -> Option<String> {
    let norm = normalize_lstat(rollout_md_path);
    let meta = fs::symlink_metadata(&norm).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let raw = fs::read_to_string(&norm).ok()?;
    let (_, audit_section) = raw.split_once("## Runtime Audit Events")?;

    let mut calls: Vec<(u64, String, String)> = Vec::new();
    let mut results: HashMap<String, String> = HashMap::new();

    for line in audit_section.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("- `") else {
            continue;
        };
        let Some(json_str) = rest.strip_suffix('`') else {
            continue;
        };
        let Ok(rec) = better_protocol::decode_trajectory_record(json_str) else {
            continue;
        };
        let turn = rec.turn;
        match rec.event {
            better_protocol::TrajectoryEvent::ToolCallStarted {
                call_id,
                command: Some(cmd),
                ..
            } => {
                if !cmd.trim().is_empty() {
                    calls.push((turn, call_id, cmd));
                }
            }
            better_protocol::TrajectoryEvent::ToolCallFinished {
                call_id,
                blocked,
                killed,
                exit_code,
                ..
            } => {
                let status_str = if blocked {
                    "blocked".to_string()
                } else if killed {
                    "killed".to_string()
                } else if let Some(code) = exit_code {
                    format!("exit={code}")
                } else {
                    "done".to_string()
                };
                if !call_id.is_empty() {
                    results.insert(call_id, status_str);
                }
            }
            _ => {}
        }
    }

    if calls.is_empty() {
        return None;
    }

    const MAX_ENTRIES: usize = 40;
    let total = calls.len();
    let mut md = format!("# Tool Execution Summary ({total} command(s))\n\n");
    for (turn, call_id, cmd) in calls.into_iter().take(MAX_ENTRIES) {
        let mut clean = redactor.redact(&cmd);
        for tok in scrub_tokens {
            if !tok.is_empty() && clean.contains(tok.as_str()) {
                clean = clean.replace(tok.as_str(), "[CANDIDATE]");
            }
        }
        // Scrub harness-specific path indicators so blind selection stays strictly blind.
        for marker in [
            "$BETTER_HARNESS_DIR",
            "${BETTER_HARNESS_DIR}",
            ".better/harness",
            "/harness/skills/",
            "/harness/scripts/",
        ] {
            if clean.contains(marker) {
                clean = clean.replace(marker, "[HARNESS]");
            }
        }
        let one_line = clean.split_whitespace().collect::<Vec<_>>().join(" ");
        let preview: String = if one_line.chars().count() > 200 {
            let head: String = one_line.chars().take(197).collect();
            format!("{head}...")
        } else {
            one_line
        };
        let outcome = results
            .get(&call_id)
            .map(String::as_str)
            .unwrap_or("unknown");
        md.push_str(&format!("- [turn {turn}] ({outcome}) `{preview}`\n"));
    }
    if total > MAX_ENTRIES {
        md.push_str(&format!(
            "\n... ({} additional command(s) omitted)\n",
            total - MAX_ENTRIES
        ));
    }
    Some(md)
}

fn slot_id(idx: usize) -> String {
    if idx < 26 {
        ((b'A' + idx as u8) as char).to_string()
    } else {
        format!("C{}", idx + 1)
    }
}
