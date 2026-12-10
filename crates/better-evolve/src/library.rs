use anyhow::{Context, bail};
use better_harness::{HarnessTree, SurfaceSpec, ValidationOptions, validate_tree};
use better_session::{AuthStore, SecretRedactor};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

use crate::config::{sanitize_slug, sanitize_slug_max};
use crate::graph::ExperienceGraph;

/// Causal attribution verdict assigned after comparing a candidate against the baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttributionVerdict {
    Helped,
    Hurt,
    NoObservedEffect,
    Confounded,
}

impl AttributionVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Helped => "helped",
            Self::Hurt => "hurt",
            Self::NoObservedEffect => "no_observed_effect",
            Self::Confounded => "confounded",
        }
    }
}

/// Structured experience note captured when archiving an adopted candidate harness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExperienceNote {
    pub cue: String,
    pub lesson: String,
    pub evidence: String,
}

impl ExperienceNote {
    pub fn is_valid(&self) -> bool {
        !self.cue.trim().is_empty()
            && !self.lesson.trim().is_empty()
            && !self.evidence.trim().is_empty()
    }
}

/// Persisted metadata stored alongside each archived harness tree in `<library>/<domain>/harnesses/<entry>/meta.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryEntryMeta {
    pub entry_slug: String,
    pub domain: String,
    pub task_slug: String,
    pub digest: String,
    pub attribution: AttributionVerdict,
    pub changed_files: Vec<String>,
    pub why: String,
    pub experience: ExperienceNote,
    pub created_at: String,
}

/// Per-domain read-only experience archive rooted at `<better_home>/library/<domain>/`.
///
/// Never modifies `~/.better/harness/` automatically; promotion requires an explicit call to
/// `promote_to_default_harness`.
#[derive(Debug, Clone)]
pub struct DomainLibrary {
    root: PathBuf,
    domain: String,
}

pub(crate) use better_session::fs_util::{
    absolutize_lexical, atomic_replace_dir, ensure_dir_no_symlink, normalize_lstat,
    reject_leaf_symlink, remove_dir_if_real, verify_no_symlink_under_root,
};

pub(crate) fn canonical_lexical(path: &Path) -> anyhow::Result<PathBuf> {
    Ok(better_session::fs_util::canonicalize_existing_prefix(path))
}

pub(crate) fn verify_existing_dir_no_symlink(dir: &Path) -> anyhow::Result<bool> {
    let norm = normalize_lstat(dir);
    match fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                bail!(
                    "refusing to use symlink or non-directory at {}",
                    norm.display()
                );
            }
            Ok(true)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

pub(crate) fn write_file_no_symlink(path: &Path, data: &[u8]) -> anyhow::Result<()> {
    let norm = normalize_lstat(path);
    reject_leaf_symlink(&norm)?;
    fs::write(&norm, data).with_context(|| format!("failed to write {}", norm.display()))
}

pub(crate) fn write_atomic_no_symlink(path: &Path, data: &[u8]) -> anyhow::Result<()> {
    better_session::fs_util::write_atomic(path, data, false)
}

fn is_safe_entry_slug(slug: &str) -> bool {
    !slug.is_empty() && sanitize_slug(slug, "") == slug
}

impl DomainLibrary {
    pub fn open(better_home: &Path, domain: &str) -> Self {
        let clean_domain = sanitize_slug(domain, "default");
        Self {
            root: better_home.join("library"),
            domain: clean_domain,
        }
    }

    pub fn library_root(better_home: &Path) -> PathBuf {
        better_home.join("library")
    }

    pub fn domain(&self) -> &str {
        &self.domain
    }

    pub fn dir(&self) -> PathBuf {
        self.root.join(&self.domain)
    }

    pub fn index_path(&self) -> PathBuf {
        self.dir().join("INDEX.md")
    }

    pub fn graph_path(&self) -> PathBuf {
        self.dir().join("graph.json")
    }

    pub fn load_graph(&self, spec: &SurfaceSpec) -> anyhow::Result<ExperienceGraph> {
        ExperienceGraph::load_or_rebuild(self, spec)
    }

    /// Record real rollout feedback for entries referenced in a run, updating `graph.json`.
    pub fn record_feedback(
        &self,
        referenced_entries: &[String],
        verdict: AttributionVerdict,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<()> {
        if referenced_entries.is_empty() {
            return Ok(());
        }
        let mut graph = self.load_graph(spec)?;
        if graph.record_feedback(referenced_entries, verdict) {
            if !self.verify_domain_dirs()? {
                bail!("library domain directory missing for `{}`", self.domain);
            }
            graph.save_atomic(&self.graph_path())?;
        }
        Ok(())
    }

    /// Prune (deprecate) low-SNR active nodes in `graph.json` non-destructively.
    pub fn prune_graph(
        &self,
        max_no_effect: u64,
        dry_run: bool,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<Vec<String>> {
        let mut graph = self.load_graph(spec)?;
        let pruned = graph.prune(max_no_effect, dry_run);
        if !dry_run && !pruned.is_empty() {
            if !self.verify_domain_dirs()? {
                bail!("library domain directory missing for `{}`", self.domain);
            }
            graph.save_atomic(&self.graph_path())?;
        }
        Ok(pruned)
    }

    pub fn entry_dir(&self, entry_slug: &str) -> PathBuf {
        let clean = sanitize_slug(entry_slug, "entry");
        self.dir().join("harnesses").join(clean)
    }

    pub(crate) fn verify_domain_dirs(&self) -> anyhow::Result<bool> {
        if !verify_existing_dir_no_symlink(&self.root)? {
            return Ok(false);
        }
        verify_existing_dir_no_symlink(&self.dir())
    }

    pub(crate) fn verify_ancestor_dirs(&self) -> anyhow::Result<bool> {
        if !self.verify_domain_dirs()? {
            return Ok(false);
        }
        verify_existing_dir_no_symlink(&self.dir().join("harnesses"))
    }

    /// List all domain names currently present under `<better_home>/library/`.
    pub fn list_domains(better_home: &Path) -> Vec<String> {
        let root = Self::library_root(better_home);
        if !verify_existing_dir_no_symlink(&root).unwrap_or(false) {
            return Vec::new();
        }
        let Ok(entries) = fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if let Ok(meta) = fs::symlink_metadata(&path)
                && !meta.file_type().is_symlink()
                && meta.is_dir()
                && let Some(name) = entry.file_name().to_str()
                && is_safe_entry_slug(name)
            {
                out.push(name.to_string());
            }
        }
        out.sort();
        out
    }

    /// List all archived entries in this domain, propagating symlink/non-directory ancestor errors.
    pub fn list_entries_checked(&self) -> anyhow::Result<Vec<LibraryEntryMeta>> {
        if !self.verify_ancestor_dirs()? {
            return Ok(Vec::new());
        }
        let harnesses_dir = self.dir().join("harnesses");
        let entries = fs::read_dir(&harnesses_dir)?;
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(dir_name) = entry.file_name().to_str().map(String::from) else {
                continue;
            };
            if !is_safe_entry_slug(&dir_name) {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(&path)
                && !meta.file_type().is_symlink()
                && meta.is_dir()
            {
                let meta_path = path.join("meta.json");
                if let Ok(m) = fs::symlink_metadata(&meta_path)
                    && !m.file_type().is_symlink()
                    && m.is_file()
                    && let Ok(raw) = fs::read_to_string(&meta_path)
                    && let Ok(parsed) = serde_json::from_str::<LibraryEntryMeta>(&raw)
                    && parsed.entry_slug == dir_name
                    && is_safe_entry_slug(&parsed.entry_slug)
                {
                    out.push(parsed);
                }
            }
        }
        out.sort_by(|a, b| a.entry_slug.cmp(&b.entry_slug));
        Ok(out)
    }

    /// List all archived entries in this domain, sorted by `entry_slug`.
    /// Rejects symlinked directories/metadata and any `meta.entry_slug` that does not match its directory name.
    pub fn list_entries(&self) -> Vec<LibraryEntryMeta> {
        self.list_entries_checked().unwrap_or_default()
    }

    pub fn load_entry(&self, entry_slug: &str) -> anyhow::Result<(LibraryEntryMeta, HarnessTree)> {
        self.load_entry_with_spec(entry_slug, &SurfaceSpec::default())
    }

    pub fn load_entry_with_spec(
        &self,
        entry_slug: &str,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<(LibraryEntryMeta, HarnessTree)> {
        if !is_safe_entry_slug(entry_slug) {
            bail!("invalid library entry slug `{entry_slug}`");
        }
        if !self.verify_ancestor_dirs()? {
            bail!("library entry not found: {}/{}", self.domain, entry_slug);
        }
        let ed = self.dir().join("harnesses").join(entry_slug);
        if !verify_existing_dir_no_symlink(&ed)? {
            bail!("library entry not found: {}/{}", self.domain, entry_slug);
        }
        let meta_path = ed.join("meta.json");
        let meta_stat = fs::symlink_metadata(&meta_path)
            .with_context(|| format!("library entry not found: {}/{}", self.domain, entry_slug))?;
        if meta_stat.file_type().is_symlink() || !meta_stat.is_file() {
            bail!("invalid library metadata at {}", meta_path.display());
        }
        let meta: LibraryEntryMeta = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        if meta.entry_slug != entry_slug {
            bail!(
                "library metadata slug mismatch (`{}` != `{entry_slug}`)",
                meta.entry_slug
            );
        }
        let tree = HarnessTree::load_from_dir(&ed.join("harness"), spec)?;
        Ok((meta, tree))
    }

    /// Archive a validated candidate harness and its experience note into this domain's library.
    /// Redacts secrets before writing and rebuilds `INDEX.md` deterministically from disk.
    #[allow(clippy::too_many_arguments)]
    pub fn archive(
        &self,
        task_slug: &str,
        harness: &HarnessTree,
        attribution: AttributionVerdict,
        changed_files: Vec<String>,
        why: &str,
        experience: &ExperienceNote,
        auth: Option<&AuthStore>,
        extra_secrets: &[String],
        spec: &SurfaceSpec,
        check_script_syntax: bool,
    ) -> anyhow::Result<LibraryEntryMeta> {
        self.archive_with_references(
            task_slug,
            harness,
            attribution,
            changed_files,
            why,
            experience,
            &[],
            auth,
            extra_secrets,
            spec,
            check_script_syntax,
        )
    }

    /// Archive an entry while also reinforcing `co_succeeded` edges with `referenced_entries`.
    #[allow(clippy::too_many_arguments)]
    pub fn archive_with_references(
        &self,
        task_slug: &str,
        harness: &HarnessTree,
        attribution: AttributionVerdict,
        changed_files: Vec<String>,
        why: &str,
        experience: &ExperienceNote,
        referenced_entries: &[String],
        auth: Option<&AuthStore>,
        extra_secrets: &[String],
        spec: &SurfaceSpec,
        check_script_syntax: bool,
    ) -> anyhow::Result<LibraryEntryMeta> {
        if !experience.is_valid() {
            bail!("cannot archive library entry with empty cue, lesson, or evidence");
        }

        let redactor = SecretRedactor::from_auth_and_env(auth, extra_secrets);
        let mut clean_tree = harness.clone();
        for content in clean_tree.files.values_mut() {
            *content = redactor.redact(content);
        }

        let report = validate_tree(
            &clean_tree,
            spec,
            ValidationOptions {
                check_script_syntax,
            },
        );
        if !report.is_valid() {
            bail!(
                "refusing to archive invalid harness into library:\n{}",
                report.format_human()
            );
        }

        let digest = clean_tree.digest();
        let short_digest = &digest[..8.min(digest.len())];
        // Cap task prefix to 39 chars so `{prefix}-{8-char-digest}` fits strictly inside 48 chars
        // and `sanitize_slug(&entry_slug, "") == entry_slug` always holds.
        let prefix = sanitize_slug_max(task_slug, "task", 39);
        let entry_slug = format!("{prefix}-{short_digest}");
        debug_assert!(is_safe_entry_slug(&entry_slug));

        ensure_dir_no_symlink(&self.root)?;
        verify_no_symlink_under_root(&self.root, &self.dir().join("harnesses"))?;
        ensure_dir_no_symlink(&self.dir())?;
        ensure_dir_no_symlink(&self.dir().join("harnesses"))?;

        let entry_dir = self.dir().join("harnesses").join(&entry_slug);
        let clean_exp = ExperienceNote {
            cue: redactor.redact(experience.cue.trim()),
            lesson: redactor.redact(experience.lesson.trim()),
            evidence: redactor.redact(experience.evidence.trim()),
        };
        let meta = LibraryEntryMeta {
            entry_slug: entry_slug.clone(),
            domain: self.domain.clone(),
            task_slug: sanitize_slug(task_slug, "task"),
            digest: digest.clone(),
            attribution,
            changed_files: changed_files
                .into_iter()
                .map(|p| redactor.redact(&p))
                .collect(),
            why: redactor.redact(why.trim()),
            experience: clean_exp,
            created_at: Utc::now().to_rfc3339(),
        };
        let exp_md = format_experience_md(&meta);
        let meta_bytes = serde_json::to_vec_pretty(&meta)?;

        atomic_replace_dir(&entry_dir, true, false, |staging_dir| {
            ensure_dir_no_symlink(staging_dir)?;
            clean_tree.write_to_dir(&staging_dir.join("harness"), spec)?;
            write_file_no_symlink(&staging_dir.join("EXPERIENCE.md"), exp_md.as_bytes())?;
            write_file_no_symlink(&staging_dir.join("meta.json"), &meta_bytes)?;
            Ok(())
        })?;

        self.rebuild_index()?;
        let mut graph = self.load_graph(spec)?;
        graph.on_archive(&meta, &clean_tree, referenced_entries, spec);
        graph.save_atomic(&self.graph_path())?;
        Ok(meta)
    }

    /// Rebuild `<domain>/INDEX.md` deterministically from validated on-disk entries.
    pub fn rebuild_index(&self) -> anyhow::Result<()> {
        if !self.verify_domain_dirs()? {
            ensure_dir_no_symlink(&self.root)?;
            ensure_dir_no_symlink(&self.dir())?;
        }
        let entries = self.list_entries_checked()?;
        let md = render_index_md(&self.domain, &entries);
        write_atomic_no_symlink(&self.index_path(), md.as_bytes())
    }

    /// Copy a read-only Top-K active subgraph snapshot (ranked by experience graph score plus
    /// transitive `requires` dependencies) into a proposer sandbox `dst_dir`.
    /// Returns the list of copied `entry_slug`s for feedback tracking.
    pub fn copy_readonly_top_k(
        &self,
        dst_dir: &Path,
        max_entries: usize,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<Vec<String>> {
        if max_entries == 0 {
            return Ok(Vec::new());
        }
        let graph = self.load_graph(spec)?;
        let selected_slugs = graph.select_top_k_subgraph(max_entries);
        if selected_slugs.is_empty() {
            return Ok(Vec::new());
        }
        ensure_dir_no_symlink(dst_dir)?;
        ensure_dir_no_symlink(&dst_dir.join("harnesses"))?;

        let mut copied_metas = Vec::new();
        let mut copied_slugs = Vec::new();
        for slug in &selected_slugs {
            if !is_safe_entry_slug(slug) {
                continue;
            }
            if let Ok((meta, tree)) = self.load_entry_with_spec(slug, spec) {
                let target = dst_dir.join("harnesses").join(&meta.entry_slug);
                ensure_dir_no_symlink(&target)?;
                tree.write_to_dir(&target.join("harness"), spec)?;
                let exp_md = format_experience_md(&meta);
                write_file_no_symlink(&target.join("EXPERIENCE.md"), exp_md.as_bytes())?;
                copied_slugs.push(meta.entry_slug.clone());
                copied_metas.push(meta);
            }
        }
        if !copied_metas.is_empty() {
            let idx_md = render_index_md(&self.domain, &copied_metas);
            write_file_no_symlink(&dst_dir.join("INDEX.md"), idx_md.as_bytes())?;
            let slug_set: std::collections::BTreeSet<&str> =
                copied_slugs.iter().map(String::as_str).collect();
            write_file_no_symlink(
                &dst_dir.join("GRAPH.txt"),
                graph.format_human_filtered(&slug_set).as_bytes(),
            )?;
        }
        Ok(copied_slugs)
    }

    /// Copy all active validated entries into a proposer sandbox `dst_dir`.
    pub fn copy_readonly_to(&self, dst_dir: &Path, spec: &SurfaceSpec) -> anyhow::Result<usize> {
        Ok(self.copy_readonly_top_k(dst_dir, usize::MAX, spec)?.len())
    }

    /// Explicitly promote a validated library entry into a user's default harness directory
    /// (e.g., `~/.better/harness`) using an atomic staged swap.
    pub fn promote_to_default_harness(
        &self,
        entry_slug: &str,
        target_harness_dir: &Path,
        force: bool,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<LibraryEntryMeta> {
        let (entry_meta, tree) = self.load_entry_with_spec(entry_slug, spec)?;
        let report = validate_tree(&tree, spec, ValidationOptions::default());
        if !report.is_valid() {
            bail!(
                "library entry `{entry_slug}` failed static validation:\n{}",
                report.format_human()
            );
        }

        atomic_replace_dir(target_harness_dir, force, false, |staging| {
            tree.write_to_dir(staging, spec)?;
            Ok(())
        })?;

        Ok(entry_meta)
    }
}

fn render_index_md(domain: &str, entries: &[LibraryEntryMeta]) -> String {
    let mut md = format!("# Better Experience Library: `{domain}`\n\n");
    if entries.is_empty() {
        md.push_str("_No archived entries yet._\n");
    } else {
        md.push_str(
            "Entries are read-only references. Inspect `EXPERIENCE.md` and `harness/` before selectively copying relevant components.\n\n",
        );
        for e in entries {
            md.push_str(&format!(
                "- `{}` (digest `{}`, attribution: `{}`): {}\n  - Cue: {}\n  - Lesson: {}\n  - Files: `harnesses/{}/EXPERIENCE.md`, `harnesses/{}/harness/`\n",
                e.entry_slug,
                &e.digest[..12.min(e.digest.len())],
                e.attribution.as_str(),
                e.why,
                e.experience.cue,
                e.experience.lesson,
                e.entry_slug,
                e.entry_slug,
            ));
        }
    }
    md
}

fn format_experience_md(meta: &LibraryEntryMeta) -> String {
    let files = if meta.changed_files.is_empty() {
        "(none)".to_string()
    } else {
        meta.changed_files.join(", ")
    };
    format!(
        "# Experience: `{}`\n\n\
         - domain: `{}`\n\
         - task: `{}`\n\
         - digest: `{}`\n\
         - attribution: `{}`\n\
         - changed_files: {}\n\
         - created_at: {}\n\n\
         ## Why Selected\n\n{}\n\n\
         ## Cue\n\n{}\n\n\
         ## Lesson\n\n{}\n\n\
         ## Evidence\n\n{}\n",
        meta.entry_slug,
        meta.domain,
        meta.task_slug,
        meta.digest,
        meta.attribution.as_str(),
        files,
        meta.created_at,
        meta.why,
        meta.experience.cue,
        meta.experience.lesson,
        meta.experience.evidence
    )
}
