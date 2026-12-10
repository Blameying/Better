use anyhow::bail;
use better_core::SessionConfig;
use better_harness::{
    HarnessTree, PathKind, RESERVED_SCRIPT_STEMS, SurfaceSpec, TreeDiff, ValidationOptions,
    validate_dir, validate_tree,
};
use better_protocol::RunStatus;
use better_providers::create_provider;
use better_session::{AuthStore, SecretRedactor, detect_recovery_episodes};
use regex::Regex;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::library::{
    absolutize_lexical, atomic_replace_dir, canonical_lexical, ensure_dir_no_symlink,
    reject_leaf_symlink, remove_dir_if_real, write_atomic_no_symlink, write_file_no_symlink,
};
use crate::proposer::{ProviderFactory, STAGE_ATTEMPTS, open_sandbox_engine};

/// Configuration for extracting reusable skill drafts from a single session's recovery episodes.
#[derive(Debug, Clone)]
pub struct ExtractConfig {
    pub session_dir: PathBuf,
    /// Target harness directory used as baseline for diffing & overlap detection.
    /// Never modified by `SkillExtractor::run`; apply requires explicit `apply_skill_draft`.
    pub target_harness_dir: PathBuf,
    /// Staging output directory where validated `harness/` and `DRAFT_REPORT.md` are written.
    pub out_dir: PathBuf,
    pub better_home: PathBuf,
    pub max_turns: u64,
    pub max_cost_usd: f64,
    pub check_script_syntax: bool,
    pub session_template: SessionConfig,
}

/// Validated skill draft produced from recovery episodes, ready for human review & confirmation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillDraftResult {
    pub episodes_count: usize,
    pub attempts: u32,
    pub cost_usd: f64,
    pub draft_dir: PathBuf,
    pub report_path: PathBuf,
    pub base_tree: HarnessTree,
    pub draft_tree: HarnessTree,
    pub diff: TreeDiff,
    /// Redacted human-readable diff text (prevents leaking secrets from untouched baseline lines).
    #[serde(default)]
    pub redacted_diff_human: String,
    pub added_skills: Vec<String>,
    pub modified_skills: Vec<String>,
    /// Added or modified non-skill files (`AGENTS.md`, `hooks.toml`, `scripts/*`, `sub_agents/*`).
    #[serde(default)]
    pub non_skill_changes: Vec<String>,
    /// Existing files removed by the draft.
    #[serde(default)]
    pub removed_files: Vec<String>,
    pub notes: String,
}

impl SkillDraftResult {
    /// Human-readable preview displaying changed files, security warnings for executable/non-skill
    /// changes, and full contents of all newly added files and modified skills/executables.
    pub fn format_preview(&self) -> String {
        let mut out = format!(
            "Skill draft ready ({} recovery episode(s), {} attempt(s), ${:.4})\n",
            self.episodes_count, self.attempts, self.cost_usd
        );
        out.push_str(&format!("  draft harness : {}\n", self.draft_dir.display()));
        out.push_str(&format!("  draft report  : {}\n", self.report_path.display()));
        if !self.added_skills.is_empty() {
            out.push_str(&format!(
                "  added skills  : {}\n",
                self.added_skills.join(", ")
            ));
        }
        if !self.modified_skills.is_empty() {
            out.push_str(&format!(
                "  overlap/edits : {} (modifies existing skill(s))\n",
                self.modified_skills.join(", ")
            ));
        }
        if !self.non_skill_changes.is_empty() {
            out.push_str(&format!(
                "  WARNING (non-skill changes): {}\n",
                self.non_skill_changes.join(", ")
            ));
        }
        if !self.removed_files.is_empty() {
            out.push_str(&format!(
                "  WARNING (removed files)    : {}\n",
                self.removed_files.join(", ")
            ));
        }

        out.push_str("\nDiff vs target harness:\n");
        let diff_txt = if self.redacted_diff_human.is_empty() {
            self.diff.format_human()
        } else {
            self.redacted_diff_human.clone()
        };
        out.push_str(&diff_txt);

        // Display full content for EVERY newly added file (including hooks.toml and scripts)
        // plus modified skills and modified executable/hook files so reviewers never approve blind.
        let spec = SurfaceSpec::default();
        let mut preview_paths: Vec<&str> = Vec::new();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for rel in &self.diff.added {
            if seen.insert(rel.as_str()) {
                preview_paths.push(rel.as_str());
            }
        }
        for fd in &self.diff.modified {
            let show_full = matches!(
                spec.classify(&fd.path),
                Ok((
                    _,
                    PathKind::SkillDoc { .. }
                        | PathKind::HooksConfig
                        | PathKind::Script { .. }
                        | PathKind::SkillScript { .. }
                ))
            );
            if show_full && seen.insert(fd.path.as_str()) {
                preview_paths.push(fd.path.as_str());
            }
        }
        for rel in preview_paths {
            if let Some(content) = self.draft_tree.files.get(rel) {
                out.push_str(&format!("\n--- {rel} ---\n{content}"));
                if !content.ends_with('\n') {
                    out.push('\n');
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ExtractOutcome {
    /// Deterministic detector found zero failure-to-recovery episodes (0 LLM calls, $0.00).
    NoRecoveryEpisodes { total_tool_calls: usize },
    /// Extractor determined episodes were one-off/transient and no reusable skill was warranted.
    NoSkillNeeded {
        episodes_count: usize,
        cost_usd: f64,
        notes: String,
    },
    /// Validated skill draft staged to `draft_dir` for human review.
    DraftReady(Box<SkillDraftResult>),
    /// Extractor output failed static `SurfaceSpec` validation after retry (fail-closed).
    ValidationFailed {
        episodes_count: usize,
        attempts: u32,
        cost_usd: f64,
        errors: String,
    },
    Cancelled {
        cost_usd: f64,
    },
}

fn no_skill_standalone_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?im)^[ \t]*<decision>\s*NO_SKILL\s*</decision>[ \t]*$")
            .expect("valid standalone no_skill regex")
    })
}

fn no_skill_inline_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<decision>\s*NO_SKILL\s*</decision>")
            .expect("valid inline no_skill regex")
    })
}

/// RAII guard for ephemeral extractor workspace & session dirs placed in system temp dir,
/// guaranteeing cleanup on normal exit, error, or panic without colliding with `session_dir`/`out_dir`.
struct TempSandboxGuard {
    root: PathBuf,
}

impl TempSandboxGuard {
    fn create() -> anyhow::Result<Self> {
        let base = std::env::temp_dir().join(format!("better-extract-{}", Uuid::new_v4()));
        ensure_dir_no_symlink(&base)?;
        Ok(Self { root: base })
    }
}

impl Drop for TempSandboxGuard {
    fn drop(&mut self) {
        let _ = remove_dir_if_real(&self.root);
    }
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    a == b || a.starts_with(b) || b.starts_with(a)
}

/// Prevent `out_dir` from colliding with or overwriting active harnesses, `better_home`,
/// or immutable session snapshots (`<session_dir>/harness`, `log`, `.state`) without `--apply`.
fn validate_out_dir_isolation(
    out_dir: &Path,
    target_harness_dir: &Path,
    better_home: &Path,
    session_dir: &Path,
) -> anyhow::Result<()> {
    let c_out = canonical_lexical(out_dir)?;
    let c_target = canonical_lexical(target_harness_dir)?;
    let c_home = canonical_lexical(better_home)?;
    let c_sess = canonical_lexical(session_dir)?;

    if paths_overlap(&c_out, &c_target) {
        bail!(
            "draft output directory ({}) must not equal, contain, or be inside target harness directory ({})",
            c_out.display(),
            c_target.display()
        );
    }
    if c_out == c_home
        || paths_overlap(&c_out, &c_home.join("harness"))
        || paths_overlap(&c_out, &c_home.join("library"))
    {
        bail!(
            "draft output directory ({}) must not overlap protected Better home paths under {}",
            c_out.display(),
            c_home.display()
        );
    }
    if c_out == c_sess
        || paths_overlap(&c_out, &c_sess.join("harness"))
        || paths_overlap(&c_out, &c_sess.join("log"))
        || paths_overlap(&c_out, &c_sess.join(".state"))
    {
        bail!(
            "draft output directory ({}) must not overlap immutable session snapshot paths under {}",
            c_out.display(),
            c_sess.display()
        );
    }
    Ok(())
}

/// Lightweight single-session skill draft extractor.
pub struct SkillExtractor {
    cfg: ExtractConfig,
    api_key: Option<SecretString>,
    auth: Option<AuthStore>,
    provider_factory: ProviderFactory,
}

impl SkillExtractor {
    pub fn new(
        cfg: ExtractConfig,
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

    pub async fn run(&self, cancel: CancellationToken) -> anyhow::Result<ExtractOutcome> {
        if cancel.is_cancelled() {
            return Ok(ExtractOutcome::Cancelled { cost_usd: 0.0 });
        }
        if !self.cfg.max_cost_usd.is_finite() || self.cfg.max_cost_usd <= 0.0 {
            bail!(
                "max_cost_usd must be a finite positive number (got {})",
                self.cfg.max_cost_usd
            );
        }
        if self.cfg.max_turns == 0 {
            bail!("max_turns must be at least 1");
        }

        let extra_secrets: Vec<String> = self
            .api_key
            .as_ref()
            .map(|s| vec![s.expose_secret().to_string()])
            .unwrap_or_default();

        // 1. Deterministic zero-cost recovery detection.
        let report =
            detect_recovery_episodes(&self.cfg.session_dir, self.auth.as_ref(), &extra_secrets)?;
        if !report.has_episodes() {
            return Ok(ExtractOutcome::NoRecoveryEpisodes {
                total_tool_calls: report.total_tool_calls,
            });
        }

        let spec = SurfaceSpec::default();
        let abs_target = absolutize_lexical(&self.cfg.target_harness_dir)?;
        let abs_out = absolutize_lexical(&self.cfg.out_dir)?;
        let abs_home = absolutize_lexical(&self.cfg.better_home)?;
        let abs_sess = absolutize_lexical(&self.cfg.session_dir)?;

        // Reject symlinked target/output paths before touching disk, and enforce strict path
        // isolation so `run()` can NEVER overwrite active harnesses.
        reject_leaf_symlink(&abs_target)?;
        reject_leaf_symlink(&abs_out)?;
        validate_out_dir_isolation(&abs_out, &abs_target, &abs_home, &abs_sess)?;

        // 2. Load baseline harness tree from target_harness_dir (or builtin default if absent).
        let base_tree = match fs::symlink_metadata(&abs_target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    bail!(
                        "refusing to read symlink or non-directory target harness at {}",
                        abs_target.display()
                    );
                }
                HarnessTree::load_from_dir(&abs_target, &spec)?
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                HarnessTree::default_builtin()
            }
            Err(err) => return Err(err.into()),
        };

        // 3. Build isolated ephemeral extraction sandbox in system temp dir (RAII auto-cleaned).
        let temp_guard = TempSandboxGuard::create()?;
        let sandbox_root = temp_guard.root.join("sandbox");
        let sandbox_sess = temp_guard.root.join("session");
        ensure_dir_no_symlink(&sandbox_root)?;
        ensure_dir_no_symlink(&sandbox_sess)?;

        let ctx_dir = sandbox_root.join("context");
        let current_dir = ctx_dir.join("current_harness");
        let draft_work_dir = ctx_dir.join("draft_harness");
        ensure_dir_no_symlink(&ctx_dir)?;
        write_file_no_symlink(
            &ctx_dir.join("episodes.md"),
            report.format_markdown().as_bytes(),
        )?;
        base_tree.write_to_dir(&current_dir, &spec)?;
        base_tree.write_to_dir(&draft_work_dir, &spec)?;

        let mission = build_extraction_mission(&spec, report.episodes.len());
        write_file_no_symlink(&sandbox_root.join("MISSION.md"), mission.as_bytes())?;

        // 4. Launch isolated AgentEngine with built-in default harness and SandboxGuardHook.
        let mut engine = open_sandbox_engine(
            &sandbox_sess,
            &sandbox_root,
            ".extractor_home",
            &abs_home,
            &abs_out,
            &[abs_target.clone(), abs_sess.clone()],
            &self.cfg.session_template,
            self.api_key.clone(),
            (self.provider_factory)(),
            self.cfg.max_turns,
            Some(self.cfg.max_cost_usd),
        )?;

        let redactor = SecretRedactor::from_auth_and_env(self.auth.as_ref(), &extra_secrets);
        let episodes_count = report.episodes.len();

        let mut prompt = "Read `MISSION.md`, `context/episodes.md`, and `context/current_harness/`. Edit ONLY files inside `context/draft_harness/` to extract a reusable skill (or refine an overlapping existing skill) for the observed recovery pattern, or reply `<decision>NO_SKILL</decision>` if the failures were one-off typos/transient issues.".to_string();
        let mut last_errors = String::new();

        for attempt in 1..=STAGE_ATTEMPTS {
            let (status, reply) = engine.submit(prompt.clone(), vec![], cancel.clone()).await?;
            let cost_usd = engine.meta.cost_usd;

            match status {
                RunStatus::Cancelled => {
                    return Ok(ExtractOutcome::Cancelled { cost_usd });
                }
                RunStatus::Error | RunStatus::ContextFull | RunStatus::StoppedRefusal => {
                    bail!(
                        "skill extractor stopped unsuccessfully ({status:?}, cost=${cost_usd:.4}): {}",
                        redactor.redact(reply.trim())
                    );
                }
                RunStatus::StoppedMaxTurns | RunStatus::StoppedMaxCost => {
                    bail!(
                        "skill extractor stopped before completion ({status:?}, cost=${cost_usd:.4}): {}",
                        redactor.redact(reply.trim())
                    );
                }
                RunStatus::Done | RunStatus::Replied => {
                    if cancel.is_cancelled() {
                        return Ok(ExtractOutcome::Cancelled { cost_usd });
                    }
                }
            }

            if no_skill_standalone_regex().is_match(&reply) {
                return Ok(ExtractOutcome::NoSkillNeeded {
                    episodes_count,
                    cost_usd,
                    notes: redactor.redact(&reply),
                });
            }

            let val_opts = ValidationOptions {
                check_script_syntax: self.cfg.check_script_syntax,
            };
            match validate_dir(&draft_work_dir, &spec, val_opts) {
                Ok((mut draft_tree, val_report)) if val_report.is_valid() => {
                    // Redact ONLY files that were newly added or modified relative to `base_tree`
                    // so untouched baseline files never generate spurious diffs or get clobbered.
                    for (rel, content) in draft_tree.files.iter_mut() {
                        let changed = base_tree.files.get(rel).is_none_or(|orig| orig != content);
                        if changed {
                            *content = redactor.redact(content);
                        }
                    }
                    let post_redact = validate_tree(&draft_tree, &spec, val_opts);
                    if !post_redact.is_valid() {
                        last_errors = redactor.redact(&post_redact.format_human());
                    } else {
                        let diff = base_tree.diff(&draft_tree);
                        if diff.is_empty() {
                            return Ok(ExtractOutcome::NoSkillNeeded {
                                episodes_count,
                                cost_usd,
                                notes: redactor.redact(&reply),
                            });
                        }

                        let (added_skills, modified_skills, non_skill_changes, removed_files) =
                            classify_draft_changes(&diff, &spec);
                        let redacted_diff_human = redactor.redact(&diff.format_human());

                        ensure_dir_no_symlink(&abs_out)?;
                        let staged_harness_dir = abs_out.join("harness");
                        write_tree_atomic_no_symlink(&draft_tree, &staged_harness_dir, &spec)?;

                        let report_path = abs_out.join("DRAFT_REPORT.md");
                        let notes = redactor.redact(&reply);
                        let draft_result = SkillDraftResult {
                            episodes_count,
                            attempts: attempt,
                            cost_usd,
                            draft_dir: staged_harness_dir,
                            report_path: report_path.clone(),
                            base_tree: base_tree.clone(),
                            draft_tree,
                            diff,
                            redacted_diff_human,
                            added_skills,
                            modified_skills,
                            non_skill_changes,
                            removed_files,
                            notes,
                        };
                        let report_md = render_draft_report_md(&draft_result, &report);
                        write_atomic_no_symlink(&report_path, report_md.as_bytes())?;

                        return Ok(ExtractOutcome::DraftReady(Box::new(draft_result)));
                    }
                }
                Ok((_, val_report)) => {
                    if no_skill_inline_regex().is_match(&reply) {
                        return Ok(ExtractOutcome::NoSkillNeeded {
                            episodes_count,
                            cost_usd,
                            notes: redactor.redact(&reply),
                        });
                    }
                    last_errors = redactor.redact(&val_report.format_human());
                }
                Err(err) => {
                    if no_skill_inline_regex().is_match(&reply) {
                        return Ok(ExtractOutcome::NoSkillNeeded {
                            episodes_count,
                            cost_usd,
                            notes: redactor.redact(&reply),
                        });
                    }
                    last_errors = redactor.redact(&err.to_string());
                }
            }

            if attempt < STAGE_ATTEMPTS && engine.meta.cost_usd < self.cfg.max_cost_usd {
                prompt = format!(
                    "Static validation of `context/draft_harness/` failed:\n\n{last_errors}\n\nFix these exact issues inside `context/draft_harness/`, or reply `<decision>NO_SKILL</decision>`."
                );
            } else {
                return Ok(ExtractOutcome::ValidationFailed {
                    episodes_count,
                    attempts: attempt,
                    cost_usd,
                    errors: last_errors,
                });
            }
        }

        Ok(ExtractOutcome::ValidationFailed {
            episodes_count,
            attempts: STAGE_ATTEMPTS,
            cost_usd: engine.meta.cost_usd,
            errors: last_errors,
        })
    }
}

/// Atomically materialize a validated `HarnessTree` into `target_harness_dir` (e.g. `.better/harness`
/// or `~/.better/harness`). Must ONLY be called after explicit human confirmation.
pub fn apply_skill_draft(
    draft_tree: &HarnessTree,
    target_harness_dir: &Path,
    spec: &SurfaceSpec,
    check_script_syntax: bool,
) -> anyhow::Result<()> {
    let report = validate_tree(
        draft_tree,
        spec,
        ValidationOptions {
            check_script_syntax,
        },
    );
    if !report.is_valid() {
        bail!(
            "refusing to apply invalid skill draft:\n{}",
            report.format_human()
        );
    }
    write_tree_atomic_no_symlink(draft_tree, target_harness_dir, spec)
}

fn write_tree_atomic_no_symlink(
    tree: &HarnessTree,
    target_dir: &Path,
    spec: &SurfaceSpec,
) -> anyhow::Result<()> {
    let abs_target = absolutize_lexical(target_dir)?;
    atomic_replace_dir(&abs_target, true, true, |staging| {
        tree.write_to_dir(staging, spec)?;
        Ok(())
    })
}

fn classify_draft_changes(
    diff: &TreeDiff,
    spec: &SurfaceSpec,
) -> (Vec<String>, Vec<String>, Vec<String>, Vec<String>) {
    let mut added_skills = Vec::new();
    let mut modified_skills = Vec::new();
    let mut non_skill_changes = Vec::new();
    let mut removed_files = diff.removed.clone();

    for rel in &diff.added {
        match spec.classify(rel) {
            Ok((_, PathKind::SkillDoc { name })) => added_skills.push(name),
            _ => non_skill_changes.push(rel.clone()),
        }
    }
    for fd in &diff.modified {
        match spec.classify(&fd.path) {
            Ok((_, PathKind::SkillDoc { name })) => modified_skills.push(name),
            _ => non_skill_changes.push(fd.path.clone()),
        }
    }

    added_skills.sort();
    added_skills.dedup();
    modified_skills.sort();
    modified_skills.dedup();
    non_skill_changes.sort();
    non_skill_changes.dedup();
    removed_files.sort();
    removed_files.dedup();
    (
        added_skills,
        modified_skills,
        non_skill_changes,
        removed_files,
    )
}

fn build_extraction_mission(spec: &SurfaceSpec, episodes_count: usize) -> String {
    let reserved_stems = RESERVED_SCRIPT_STEMS.join(", ");
    format!(
        "# Skill Draft Extraction Mission\n\n\
         {episodes_count} failure-to-recovery episode(s) were detected in a completed session.\n\
         Inspect `context/episodes.md` and the current baseline harness in `context/current_harness/`.\n\
         If the episodes reveal a reusable troubleshooting or workflow procedure, edit ONLY files inside `context/draft_harness/`.\n\n\
         ## Guidelines\n\
         1. Prefer creating a focused on-demand skill `context/draft_harness/skills/<name>/SKILL.md` (and optional helper script under `skills/<name>/scripts/<file>.{{py,sh}}` or `scripts/<file>.{{py,sh}}`) instead of expanding `AGENTS.md`.\n\
         2. Check `context/current_harness/skills/` first: if an existing skill already covers this topic, refine that existing skill instead of creating a duplicate.\n\
         3. Keep `SKILL.md` concise and concrete: include YAML frontmatter (`name`, `description`, `triggers`, optional `requires`), the error symptom/cue, deterministic verification steps, and the exact fix.\n\
         4. Surface rules enforced by validator:\n\
            - `AGENTS.md`: non-empty, <= {} chars (if edited, preserve `{{transcript_path}}` and `{{image_part}}` placeholders).\n\
            - Slugs (`<name>` and script stems): lowercase `^[a-z0-9][a-z0-9_-]{{0,47}}$`.\n\
            - `skills/<name>/SKILL.md`: frontmatter `name` must exactly match `<name>`, with non-empty `description`, non-empty `triggers` list, and non-empty Markdown body; `requires` must reference existing skills or scripts without cycles.\n\
            - Scripts: `.py` or `.sh` only; stems must NOT collide with reserved system commands ({reserved_stems}).\n\
            - Runtime paths: `scripts/` is prepended to `PATH` (run directly by filename or via `\"$BETTER_HARNESS_DIR/scripts/<file>\"`); `skills/<name>/scripts/` is NOT on `PATH` and must be invoked via `\"$BETTER_HARNESS_DIR/skills/<name>/scripts/<file>\"`. Test locally with `BETTER_HARNESS_DIR=\"$PWD/context/draft_harness\"`.\n\
            - Do NOT add README files, symlinks, or `__pycache__` artifacts.\n\
         5. If the failures were one-off typos, network blips, or task-specific noise that should NOT become a reusable skill, leave `context/draft_harness/` unchanged and reply with `<decision>NO_SKILL</decision>` on its own line.\n",
        spec.always_on_max_chars
    )
}

fn render_draft_report_md(
    result: &SkillDraftResult,
    recovery: &better_session::RecoveryReport,
) -> String {
    let mut md = String::from("# Skill Draft Extraction Report\n\n");
    md.push_str(&format!(
        "- recovery_episodes: {}\n\
         - attempts: {}\n\
         - cost_usd: {:.6}\n\
         - draft_harness: `{}`\n",
        result.episodes_count,
        result.attempts,
        result.cost_usd,
        result.draft_dir.display()
    ));
    if !result.added_skills.is_empty() {
        md.push_str(&format!(
            "- added_skills: {}\n",
            result.added_skills.join(", ")
        ));
    }
    if !result.modified_skills.is_empty() {
        md.push_str(&format!(
            "- modified_skills (overlap): {}\n",
            result.modified_skills.join(", ")
        ));
    }
    if !result.non_skill_changes.is_empty() {
        md.push_str(&format!(
            "- WARNING non_skill_changes: {}\n",
            result.non_skill_changes.join(", ")
        ));
    }
    if !result.removed_files.is_empty() {
        md.push_str(&format!(
            "- WARNING removed_files: {}\n",
            result.removed_files.join(", ")
        ));
    }
    md.push_str("\n## Diff Summary\n\n```text\n");
    md.push_str(&result.redacted_diff_human);
    md.push_str("```\n");
    if !result.diff.added.is_empty() {
        md.push_str("\n## Newly Added Files\n");
        for rel in &result.diff.added {
            if let Some(content) = result.draft_tree.files.get(rel) {
                md.push_str(&format!("\n### `{rel}`\n\n```text\n{content}"));
                if !content.ends_with('\n') {
                    md.push('\n');
                }
                md.push_str("```\n");
            }
        }
    }
    md.push_str("\n## Extractor Notes\n\n");
    md.push_str(result.notes.trim());
    md.push_str("\n\n---\n\n");
    md.push_str(&recovery.format_markdown());
    md
}
