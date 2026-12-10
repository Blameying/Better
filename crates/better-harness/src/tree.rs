use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path};

use crate::DEFAULT_AGENTS_MD;
use crate::error::HarnessError;
use crate::spec::{IGNORED_METADATA_FILES, PathKind, SurfaceSpec, normalize_rel};

/// In-memory deterministic representation of a Harness file tree.
/// Keys are normalized forward-slash relative paths; `BTreeMap` guarantees stable iteration and hashing.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HarnessTree {
    pub files: BTreeMap<String, String>,
}

/// Summary of differences between two Harness trees (`base` -> `target`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TreeDiff {
    pub base_digest: String,
    pub target_digest: String,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub modified: Vec<FileDiff>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDiff {
    pub path: String,
    pub lines_added: usize,
    pub lines_removed: usize,
    pub patch: String,
}

impl TreeDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.modified.is_empty()
    }

    pub fn changed_file_count(&self) -> usize {
        self.added.len() + self.removed.len() + self.modified.len()
    }

    pub fn format_human(&self) -> String {
        if self.is_empty() {
            return format!(
                "No differences (digest {}).",
                &self.base_digest[..12.min(self.base_digest.len())]
            );
        }
        let mut out = String::new();
        out.push_str(&format!(
            "digest: {} -> {}\n",
            &self.base_digest[..12.min(self.base_digest.len())],
            &self.target_digest[..12.min(self.target_digest.len())]
        ));
        for p in &self.added {
            out.push_str(&format!("+ {p} (added)\n"));
        }
        for p in &self.removed {
            out.push_str(&format!("- {p} (removed)\n"));
        }
        for m in &self.modified {
            out.push_str(&format!(
                "~ {} (+{}, -{})\n",
                m.path, m.lines_added, m.lines_removed
            ));
            if !m.patch.is_empty() {
                out.push_str(&m.patch);
                if !m.patch.ends_with('\n') {
                    out.push('\n');
                }
            }
        }
        out
    }
}

/// Reject if the final path component itself is a symbolic link (ancestor symlinks like `/var` on macOS remain allowed).
pub(crate) fn ensure_dir_not_symlink(root: &Path) -> Result<(), HarnessError> {
    match fs::symlink_metadata(root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HarnessError::SymlinkForbidden {
                    path: root.to_path_buf(),
                });
            }
            if !meta.is_dir() {
                return Err(HarnessError::DirNotFound {
                    path: root.to_path_buf(),
                });
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Err(HarnessError::DirNotFound {
            path: root.to_path_buf(),
        }),
        Err(err) => Err(HarnessError::io(root, err)),
    }
}

/// Convert a relative `Path` strictly from `Component::Normal` OS segments to forward-slash UTF-8
/// without rewriting literal backslashes inside Unix filenames.
pub(crate) fn rel_path_strict(rel_path: &Path) -> Result<String, HarnessError> {
    let mut parts = Vec::new();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(os) => {
                let s = os.to_str().ok_or_else(|| HarnessError::InvalidPath {
                    path: rel_path.display().to_string(),
                    reason: "filename is not valid UTF-8".to_string(),
                })?;
                parts.push(s);
            }
            _ => {
                return Err(HarnessError::InvalidPath {
                    path: rel_path.display().to_string(),
                    reason: "non-normal path component inside harness directory".to_string(),
                });
            }
        }
    }
    Ok(parts.join("/"))
}

/// Read a regular file with bounded allocation and re-verified file metadata to prevent TOCTOU/OOM.
pub(crate) fn read_bounded_utf8(
    path: &Path,
    rel: &str,
    max_bytes: u64,
) -> Result<String, HarnessError> {
    let file = File::open(path).map_err(|e| HarnessError::io(path, e))?;
    let meta = file.metadata().map_err(|e| HarnessError::io(path, e))?;
    if !meta.is_file() {
        return Err(HarnessError::InvalidPath {
            path: rel.to_string(),
            reason: "only regular files are permitted in harness tree".to_string(),
        });
    }
    if meta.len() > max_bytes {
        return Err(HarnessError::FileTooLarge {
            path: rel.to_string(),
            size: meta.len(),
            limit: max_bytes,
        });
    }

    let mut bytes = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| HarnessError::io(path, e))?;
    if bytes.len() as u64 > max_bytes {
        return Err(HarnessError::FileTooLarge {
            path: rel.to_string(),
            size: bytes.len() as u64,
            limit: max_bytes,
        });
    }

    String::from_utf8(bytes).map_err(|_| HarnessError::InvalidUtf8 {
        path: rel.to_string(),
    })
}

impl HarnessTree {
    /// Built-in minimal default harness tree containing only `AGENTS.md`.
    pub fn default_builtin() -> Self {
        let mut files = BTreeMap::new();
        files.insert("AGENTS.md".to_string(), DEFAULT_AGENTS_MD.to_string());
        Self { files }
    }

    /// Starter harness tree with example skill, script, and `hooks.toml` (all passing validation).
    pub fn starter_with_examples() -> Self {
        let mut tree = Self::default_builtin();
        tree.files.insert(
            "skills/code-check/SKILL.md".to_string(),
            concat!(
                "---\n",
                "name: code-check\n",
                "description: Run quick static checks and summarize failures before replying.\n",
                "triggers:\n",
                "  - \"before finishing a code change\"\n",
                "  - \"when asked to verify build or tests\"\n",
                "---\n\n",
                "# Code Check\n\n",
                "1. Run the project's test and lint commands before concluding.\n",
                "2. Report concrete command outcomes and file paths.\n"
            )
            .to_string(),
        );
        tree.files.insert(
            "scripts/repo_status.sh".to_string(),
            "#!/usr/bin/env bash\nset -euo pipefail\ngit status --short\n".to_string(),
        );
        tree.files.insert(
            "hooks.toml".to_string(),
            concat!(
                "[limits]\n",
                "default_timeout_ms = 5000\n",
                "max_post_turn_retries = 2\n\n",
                "[[pre_bash]]\n",
                "name = \"block-rm-rf-root\"\n",
                "pattern = \"rm\\\\s+-rf\\\\s+/(\\\\s|$)\"\n",
                "action = \"block\"\n",
                "message = \"Refused destructive rm -rf on root directory.\"\n"
            )
            .to_string(),
        );
        tree
    }

    /// Insert or replace a file after normalizing its relative path.
    pub fn insert(&mut self, raw_rel: &str, content: impl Into<String>) -> Result<String, HarnessError> {
        let rel = normalize_rel(raw_rel)?;
        self.files.insert(rel.clone(), content.into());
        Ok(rel)
    }

    pub fn get(&self, rel: &str) -> Option<&str> {
        self.files.get(rel).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Deterministic SHA-256 hex digest over sorted `(path, content)` entries with length prefixes.
    pub fn digest(&self) -> String {
        let mut hasher = Sha256::new();
        for (path, content) in &self.files {
            hasher.update((path.len() as u64).to_be_bytes());
            hasher.update(path.as_bytes());
            hasher.update((content.len() as u64).to_be_bytes());
            hasher.update(content.as_bytes());
        }
        format!("{:x}", hasher.finalize())
    }

    /// Strict load from disk: rejects symlinks (including root), non-UTF-8 files/names,
    /// oversized files, excessive nesting depth, duplicate keys, or disallowed paths.
    pub fn load_from_dir(root: &Path, spec: &SurfaceSpec) -> Result<Self, HarnessError> {
        ensure_dir_not_symlink(root)?;
        let mut tree = HarnessTree::default();
        collect_dir_strict(root, root, 0, spec, &mut tree)?;
        Ok(tree)
    }

    /// Write all files in this tree into `root`, enforcing `spec`, rejecting symlinks (including `root`),
    /// and marking `.sh`/`.py` scripts executable on Unix.
    pub fn write_to_dir(&self, root: &Path, spec: &SurfaceSpec) -> Result<(), HarnessError> {
        if let Ok(meta) = fs::symlink_metadata(root)
            && meta.file_type().is_symlink()
        {
            return Err(HarnessError::SymlinkForbidden {
                path: root.to_path_buf(),
            });
        }
        fs::create_dir_all(root).map_err(|e| HarnessError::io(root, e))?;

        for (raw_rel, content) in &self.files {
            let (rel, kind) = spec.classify(raw_rel)?;
            let target = root.join(&rel);

            // Reject symlinks anywhere along intermediate relative segments or target itself.
            let mut cursor = root.to_path_buf();
            for seg in rel.split('/') {
                cursor.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cursor)
                    && meta.file_type().is_symlink()
                {
                    return Err(HarnessError::SymlinkForbidden { path: cursor });
                }
            }

            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| HarnessError::io(parent, e))?;
            }
            fs::write(&target, content.as_bytes()).map_err(|e| HarnessError::io(&target, e))?;

            #[cfg(unix)]
            if matches!(kind, PathKind::Script { .. } | PathKind::SkillScript { .. })
                && (rel.ends_with(".sh") || rel.ends_with(".py"))
            {
                use std::os::unix::fs::PermissionsExt;
                let perms = fs::Permissions::from_mode(0o755);
                fs::set_permissions(&target, perms).map_err(|e| HarnessError::io(&target, e))?;
            }
        }
        Ok(())
    }

    /// Compute structured diff from `self` (base) to `other` (target).
    pub fn diff(&self, other: &HarnessTree) -> TreeDiff {
        let mut keys = BTreeSet::new();
        keys.extend(self.files.keys().cloned());
        keys.extend(other.files.keys().cloned());

        let mut added = Vec::new();
        let mut removed = Vec::new();
        let mut modified = Vec::new();

        for key in keys {
            match (self.files.get(&key), other.files.get(&key)) {
                (None, Some(_)) => added.push(key),
                (Some(_), None) => removed.push(key),
                (Some(old), Some(new)) if old != new => {
                    let (lines_added, lines_removed, patch) = simple_line_diff(old, new);
                    modified.push(FileDiff {
                        path: key,
                        lines_added,
                        lines_removed,
                        patch,
                    });
                }
                _ => {}
            }
        }

        TreeDiff {
            base_digest: self.digest(),
            target_digest: other.digest(),
            added,
            removed,
            modified,
        }
    }
}

fn collect_dir_strict(
    root: &Path,
    dir: &Path,
    depth: usize,
    spec: &SurfaceSpec,
    out: &mut HarnessTree,
) -> Result<(), HarnessError> {
    if depth > spec.max_dir_depth {
        return Err(HarnessError::DepthExceeded {
            path: dir.to_path_buf(),
            max_depth: spec.max_dir_depth,
        });
    }

    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| HarnessError::io(dir, e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| HarnessError::io(dir, e))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str()
            && IGNORED_METADATA_FILES.contains(&name)
        {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| HarnessError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            return Err(HarnessError::SymlinkForbidden { path });
        }
        if meta.is_dir() {
            collect_dir_strict(root, &path, depth + 1, spec, out)?;
            continue;
        }
        if !meta.is_file() {
            return Err(HarnessError::InvalidPath {
                path: path.display().to_string(),
                reason: "only regular files are permitted in harness tree".to_string(),
            });
        }

        let rel_path = path.strip_prefix(root).map_err(|_| HarnessError::InvalidPath {
            path: path.display().to_string(),
            reason: "failed to compute path relative to harness root".to_string(),
        })?;
        let rel_str = rel_path_strict(rel_path)?;
        let (rel, _) = spec.classify(&rel_str)?;

        let content = read_bounded_utf8(&path, &rel, spec.max_file_bytes)?;
        if out.files.insert(rel.clone(), content).is_some() {
            return Err(HarnessError::DuplicatePath { path: rel });
        }
    }

    Ok(())
}

/// Compact LCS-based line diff for human inspection and attribution summaries.
fn simple_line_diff(old: &str, new: &str) -> (usize, usize, String) {
    let a: Vec<&str> = old.lines().collect();
    let b: Vec<&str> = new.lines().collect();

    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix + prefix < a.len()
        && suffix + prefix < b.len()
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];

    if a_mid.len().saturating_mul(b_mid.len()) > 200_000 {
        let mut patch = String::new();
        for l in a_mid {
            patch.push_str(&format!("  - {l}\n"));
        }
        for l in b_mid {
            patch.push_str(&format!("  + {l}\n"));
        }
        return (b_mid.len(), a_mid.len(), patch);
    }

    let m = a_mid.len();
    let n = b_mid.len();
    let mut dp = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i][j] = if a_mid[i] == b_mid[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut i = 0;
    let mut j = 0;
    let mut added = 0;
    let mut removed = 0;
    let mut patch = String::new();

    while i < m && j < n {
        if a_mid[i] == b_mid[j] {
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            patch.push_str(&format!("  - {}\n", a_mid[i]));
            removed += 1;
            i += 1;
        } else {
            patch.push_str(&format!("  + {}\n", b_mid[j]));
            added += 1;
            j += 1;
        }
    }
    while i < m {
        patch.push_str(&format!("  - {}\n", a_mid[i]));
        removed += 1;
        i += 1;
    }
    while j < n {
        patch.push_str(&format!("  + {}\n", b_mid[j]));
        added += 1;
        j += 1;
    }

    (added, removed, patch)
}
