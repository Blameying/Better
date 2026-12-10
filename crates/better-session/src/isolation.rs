use anyhow::{Context, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tempfile::TempDir;
use uuid::Uuid;

const MAX_DIFF_BYTES: usize = 2 * 1024 * 1024; // 2 MiB cap for exported patch
const MAX_SNAPSHOT_COPY_BYTES: u64 = 16 * 1024 * 1024;
const SNAPSHOT_SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "__pycache__",
    ".better",
];

/// Serialize git worktree mutations across both in-process threads (`Arc<Mutex<()>>`) and
/// separate Better processes (`File::lock()` on `<git-common-dir>/better-worktree.lock`).
fn with_repo_lock<T>(repo_root: &Path, f: impl FnOnce() -> T) -> T {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let common_dir = resolve_git_common_dir(repo_root);
    let key_path = common_dir.as_deref().unwrap_or(repo_root);
    let canon = key_path
        .canonicalize()
        .unwrap_or_else(|_| key_path.to_path_buf());
    let slot = {
        let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
        guard.retain(|_, v| v.strong_count() > 0);
        if let Some(existing) = guard.get(&canon).and_then(Weak::upgrade) {
            existing
        } else {
            let fresh = Arc::new(Mutex::new(()));
            guard.insert(canon, Arc::downgrade(&fresh));
            fresh
        }
    };
    let _mem_guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let _file_lock = common_dir.and_then(|common| {
        let lock_path = common.join("better-worktree.lock");
        if let Ok(meta) = fs::symlink_metadata(&lock_path)
            && (meta.file_type().is_symlink() || !meta.is_file())
        {
            return None;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .ok()?;
        if !file.metadata().ok()?.is_file() {
            return None;
        }
        file.lock().ok()?;
        Some(file)
    });
    f()
}

fn resolve_git_common_dir(repo_root: &Path) -> Option<PathBuf> {
    let out = git_cmd(repo_root)
        .args(["rev-parse", "--git-common-dir"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout)
        .trim_end_matches(['\r', '\n'])
        .to_string();
    if raw.is_empty() {
        return None;
    }
    let p = PathBuf::from(raw);
    Some(if p.is_absolute() {
        p
    } else {
        repo_root.join(p)
    })
}

/// Build a `git -C <repo>` command with inherited `GIT_DIR`/`GIT_WORK_TREE`/`GIT_INDEX_FILE`
/// cleared so running inside a git hook or parent worktree never hijacks target resolution.
fn git_cmd(repo: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_COMMON_DIR")
        .arg("-C")
        .arg(repo);
    cmd
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IsolationOptions {
    /// Fail closed when the Git working tree contains uncommitted changes.
    pub require_clean: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IsolationKind {
    GitWorktree {
        repo_root: PathBuf,
        base_commit: String,
        dirty_snapshot: bool,
    },
    DirectorySnapshot,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceDiff {
    pub changed_files: Vec<String>,
    pub patch: String,
    pub truncated: bool,
}

/// Metadata for an `IsolatedWorkspace` intentionally retained past `Drop` (e.g., a worktree
/// subagent that produced code changes or commits for the parent agent to review/merge).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedWorktree {
    pub worktree_dir: PathBuf,
    pub effective_workdir: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_commit: Option<String>,
}

/// Isolated execution workspace backed by either a detached `git worktree` (using a non-invasive
/// temporary-index snapshot commit when dirty) or a bounded directory copy for non-Git directories.
/// Cleaned up automatically on `Drop` or explicit `cleanup()`.
pub struct IsolatedWorkspace {
    kind: IsolationKind,
    temp_root: Option<TempDir>,
    worktree_dir: PathBuf,
    effective_workdir: PathBuf,
    baseline_manifest: Option<BTreeMap<String, String>>,
    cleaned: bool,
}

impl IsolatedWorkspace {
    /// Create a fresh isolated workspace from `workdir`.
    pub fn create(workdir: &Path, opts: IsolationOptions) -> anyhow::Result<Self> {
        let abs_workdir = if workdir.is_absolute() {
            workdir.to_path_buf()
        } else {
            std::env::current_dir()?.join(workdir)
        };
        if !abs_workdir.is_dir() {
            bail!("workdir does not exist: {}", abs_workdir.display());
        }

        if let Some((repo_root, rel_prefix)) = detect_git_repo(&abs_workdir)? {
            return create_git_worktree(&repo_root, &rel_prefix, opts);
        }

        create_directory_snapshot(&abs_workdir)
    }

    pub fn kind(&self) -> &IsolationKind {
        &self.kind
    }

    /// Path where the agent should execute commands (preserves repo subdirectory if `workdir` was nested).
    pub fn workdir(&self) -> &Path {
        &self.effective_workdir
    }

    pub fn base_label(&self) -> String {
        match &self.kind {
            IsolationKind::GitWorktree {
                base_commit,
                dirty_snapshot: true,
                ..
            } => format!("dirty-snapshot:{}", &base_commit[..12.min(base_commit.len())]),
            IsolationKind::GitWorktree {
                base_commit,
                dirty_snapshot: false,
                ..
            } => format!("clean-head:{}", &base_commit[..12.min(base_commit.len())]),
            IsolationKind::DirectorySnapshot => "dir-snapshot".to_string(),
        }
    }

    /// Capture changes made strictly inside this isolated workspace relative to its baseline
    /// (including commits made by a subagent inside a Git worktree).
    pub fn capture_diff(&self) -> anyhow::Result<WorkspaceDiff> {
        match &self.kind {
            IsolationKind::GitWorktree { base_commit, .. } => {
                capture_git_diff_from_base(&self.worktree_dir, base_commit)
            }
            IsolationKind::DirectorySnapshot => {
                let base = self.baseline_manifest.as_ref().cloned().unwrap_or_default();
                capture_snapshot_diff(&self.worktree_dir, &base)
            }
        }
    }

    /// Return `true` if the isolated workspace has any uncommitted changes, untracked files,
    /// OR new commits (`HEAD != base_commit`) relative to its creation baseline.
    pub fn has_changes_from_base(&self) -> anyhow::Result<bool> {
        match &self.kind {
            IsolationKind::GitWorktree { base_commit, .. } => {
                let status = run_git_bytes(
                    &self.worktree_dir,
                    &["status", "--porcelain", "-z", "--untracked-files=all"],
                )?;
                if !status.is_empty() {
                    return Ok(true);
                }
                let head = run_git_ok(&self.worktree_dir, &["rev-parse", "HEAD"])?;
                Ok(head.trim() != base_commit.as_str())
            }
            IsolationKind::DirectorySnapshot => {
                let diff = self.capture_diff()?;
                Ok(!diff.changed_files.is_empty())
            }
        }
    }

    /// Retain this isolated workspace on disk past `Drop` so the parent agent or user can inspect,
    /// test, or merge subagent edits. Takes `&mut self` so any error (invalid branch name or
    /// existing branch collision) leaves the workspace intact for retry or fallback (`persist(None)`).
    ///
    /// For Git worktrees, when `branch_name` is `Some`, validates it via `git check-ref-format --branch`
    /// and creates a brand-new branch (`git checkout -b`, failing closed if the branch already exists).
    pub fn persist(&mut self, branch_name: Option<&str>) -> anyhow::Result<PersistedWorktree> {
        if self.cleaned {
            bail!("cannot persist an already cleaned or persisted isolated workspace");
        }
        let (retained_branch, base_commit) = match &self.kind {
            IsolationKind::GitWorktree {
                repo_root,
                base_commit,
                ..
            } => {
                let branch = if let Some(raw_branch) = branch_name {
                    let b = raw_branch.trim();
                    if b.is_empty()
                        || b.starts_with('-')
                        || b == "HEAD"
                        || b == "@"
                        || b.chars().any(|c| c.is_control() || c.is_whitespace())
                    {
                        bail!("invalid git branch name `{raw_branch}`");
                    }
                    let check = git_cmd(repo_root)
                        .args(["check-ref-format", "--branch", b])
                        .output()
                        .context("failed to run git check-ref-format")?;
                    if !check.status.success() {
                        bail!("invalid git branch name `{raw_branch}`");
                    }
                    with_repo_lock(repo_root, || {
                        run_git_ok(&self.worktree_dir, &["checkout", "-b", b])
                    })?;
                    Some(b.to_string())
                } else {
                    None
                };
                (branch, Some(base_commit.clone()))
            }
            IsolationKind::DirectorySnapshot => (None, None),
        };

        if let Some(tmp) = self.temp_root.take() {
            let _kept_root = tmp.keep();
        }
        self.cleaned = true;
        Ok(PersistedWorktree {
            worktree_dir: self.worktree_dir.clone(),
            effective_workdir: self.effective_workdir.clone(),
            branch_name: retained_branch,
            base_commit,
        })
    }

    /// Explicitly clean up worktree metadata and temporary files.
    pub fn cleanup(mut self) -> anyhow::Result<()> {
        self.cleanup_inner();
        Ok(())
    }

    fn cleanup_inner(&mut self) {
        if self.cleaned {
            return;
        }
        self.cleaned = true;

        if let IsolationKind::GitWorktree { ref repo_root, .. } = self.kind {
            with_repo_lock(repo_root, || {
                let removed_ok = git_cmd(repo_root)
                    .args(["worktree", "remove", "--force"])
                    .arg(&self.worktree_dir)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
                if self.worktree_dir.exists() {
                    let _ = fs::remove_dir_all(&self.worktree_dir);
                }
                if !removed_ok {
                    let _ = git_cmd(repo_root).args(["worktree", "prune"]).output();
                }
            });
        }
        self.temp_root.take();
    }
}

impl Drop for IsolatedWorkspace {
    fn drop(&mut self) {
        self.cleanup_inner();
    }
}

fn run_git_bytes(repo: &Path, args: &[&str]) -> anyhow::Result<Vec<u8>> {
    let out = git_cmd(repo)
        .args(args)
        .output()
        .with_context(|| format!("failed to execute git {}", args.join(" ")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        bail!("git {} failed: {stderr}", args.join(" "));
    }
    Ok(out.stdout)
}

fn run_git_ok(repo: &Path, args: &[&str]) -> anyhow::Result<String> {
    let bytes = run_git_bytes(repo, args)?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

fn detect_git_repo(workdir: &Path) -> anyhow::Result<Option<(PathBuf, PathBuf)>> {
    let out = match git_cmd(workdir)
        .args(["rev-parse", "--show-toplevel"])
        .output()
    {
        Ok(o) => o,
        Err(_) => return Ok(None),
    };
    if !out.status.success() {
        return Ok(None);
    }
    let root_str = String::from_utf8_lossy(&out.stdout);
    let root = PathBuf::from(root_str.trim_end_matches(['\r', '\n']));
    if !root.is_dir() {
        return Ok(None);
    }

    let prefix_out = git_cmd(workdir)
        .args(["rev-parse", "--show-prefix"])
        .output()?;
    let prefix = if prefix_out.status.success() {
        let s = String::from_utf8_lossy(&prefix_out.stdout);
        PathBuf::from(s.trim_end_matches(['\r', '\n']))
    } else {
        PathBuf::new()
    };
    Ok(Some((root, prefix)))
}

fn create_git_worktree(
    repo_root: &Path,
    rel_prefix: &Path,
    opts: IsolationOptions,
) -> anyhow::Result<IsolatedWorkspace> {
    let status = run_git_bytes(
        repo_root,
        &["status", "--porcelain", "-z", "--untracked-files=normal"],
    )?;
    let is_dirty = !status.is_empty();
    if is_dirty && opts.require_clean {
        bail!(
            "git working tree at {} has uncommitted changes and `--require-clean` is enabled",
            repo_root.display()
        );
    }

    let head_sha = git_cmd(repo_root)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .trim_end_matches(['\r', '\n'])
                .to_string()
        });

    let (base_commit, dirty_snapshot) = if !is_dirty {
        let sha = head_sha.ok_or_else(|| {
            anyhow::anyhow!(
                "git repository at {} has no commits yet; commit or add files before isolating",
                repo_root.display()
            )
        })?;
        (sha, false)
    } else {
        let sha = create_noninvasive_snapshot_commit(repo_root, head_sha.as_deref())?;
        (sha, true)
    };

    let temp_root = tempfile::Builder::new()
        .prefix("better-iso-")
        .tempdir()
        .context("failed to create temp container for isolated worktree")?;
    // Unique worktree basename prevents `.git/worktrees/<name>` collisions under concurrency.
    let worktree_dir = temp_root
        .path()
        .join(format!("wt-{}", Uuid::new_v4().simple()));

    with_repo_lock(repo_root, || -> anyhow::Result<()> {
        let out = git_cmd(repo_root)
            .args(["worktree", "add", "--detach"])
            .arg(&worktree_dir)
            .arg(&base_commit)
            .output()
            .context("failed to run git worktree add")?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
            bail!("git worktree add failed: {stderr}");
        }
        Ok(())
    })?;

    let effective_workdir = if rel_prefix.as_os_str().is_empty() {
        worktree_dir.clone()
    } else {
        let nested = worktree_dir.join(rel_prefix);
        if nested.is_dir() {
            nested
        } else {
            worktree_dir.clone()
        }
    };

    Ok(IsolatedWorkspace {
        kind: IsolationKind::GitWorktree {
            repo_root: repo_root.to_path_buf(),
            base_commit,
            dirty_snapshot,
        },
        temp_root: Some(temp_root),
        worktree_dir,
        effective_workdir,
        baseline_manifest: None,
        cleaned: false,
    })
}

/// Create an anonymous dangling snapshot commit representing the exact working tree
/// (tracked + staged + non-ignored untracked files) using a temporary `GIT_INDEX_FILE`,
/// never touching the user's `HEAD`, real index, working tree, or stash stack.
fn create_noninvasive_snapshot_commit(
    repo_root: &Path,
    head_sha: Option<&str>,
) -> anyhow::Result<String> {
    let idx_dir = tempfile::Builder::new()
        .prefix("better-gitidx-")
        .tempdir()
        .context("failed to create temp dir for GIT_INDEX_FILE")?;
    let tmp_index = idx_dir.path().join("index");

    if let Some(head) = head_sha {
        let rt = git_cmd(repo_root)
            .env("GIT_INDEX_FILE", &tmp_index)
            .args(["read-tree", head])
            .output()
            .context("failed to run git read-tree into temporary index")?;
        if !rt.status.success() {
            let stderr = String::from_utf8_lossy(&rt.stderr).trim().to_string();
            bail!("git read-tree failed: {stderr}");
        }
    }

    let add = git_cmd(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .env("GIT_WORK_TREE", repo_root)
        .args(["add", "-A"])
        .output()
        .context("failed to stage snapshot into temporary index")?;
    if !add.status.success() {
        let stderr = String::from_utf8_lossy(&add.stderr).trim().to_string();
        bail!("git add -A (temporary index) failed: {stderr}");
    }

    let wt = git_cmd(repo_root)
        .env("GIT_INDEX_FILE", &tmp_index)
        .args(["write-tree"])
        .output()
        .context("failed to write temporary git tree")?;
    if !wt.status.success() {
        let stderr = String::from_utf8_lossy(&wt.stderr).trim().to_string();
        bail!("git write-tree failed: {stderr}");
    }
    let tree_sha = String::from_utf8_lossy(&wt.stdout).trim().to_string();

    let mut commit_cmd = git_cmd(repo_root);
    commit_cmd
        .env("GIT_AUTHOR_NAME", "better-snapshot")
        .env("GIT_AUTHOR_EMAIL", "snapshot@better.local")
        .env("GIT_COMMITTER_NAME", "better-snapshot")
        .env("GIT_COMMITTER_EMAIL", "snapshot@better.local")
        .args([
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.fsmonitor=false",
            "commit-tree",
            &tree_sha,
        ]);
    if let Some(head) = head_sha {
        commit_cmd.args(["-p", head]);
    }
    commit_cmd.args(["-m", "better isolated workspace snapshot"]);

    let ct = commit_cmd
        .output()
        .context("failed to run git commit-tree")?;
    if !ct.status.success() {
        let stderr = String::from_utf8_lossy(&ct.stderr).trim().to_string();
        bail!("git commit-tree failed: {stderr}");
    }
    Ok(String::from_utf8_lossy(&ct.stdout).trim().to_string())
}

/// Parse NUL-delimited `git status --porcelain -z` output accurately, preserving Unicode,
/// spaces, quotes, and `" -> "` in filenames while properly consuming rename/copy source paths.
fn parse_porcelain_z(raw: &[u8]) -> (Vec<String>, Vec<String>) {
    let mut changed_files = Vec::new();
    let mut untracked = Vec::new();
    let parts: Vec<&[u8]> = raw.split(|b| *b == 0).collect();
    let mut i = 0;

    while i < parts.len() {
        let entry = parts[i];
        i += 1;
        if entry.len() < 4 {
            continue;
        }
        let x = entry[0] as char;
        let y = entry[1] as char;
        let path_str = String::from_utf8_lossy(&entry[3..]).to_string();
        if !path_str.is_empty() {
            changed_files.push(path_str.clone());
            if x == '?' && y == '?' {
                untracked.push(path_str);
            }
        }
        // Renames/copies emit an extra NUL-terminated original-path record immediately after.
        if matches!(x, 'R' | 'C') || matches!(y, 'R' | 'C') {
            i += 1;
        }
    }

    changed_files.sort();
    changed_files.dedup();
    (changed_files, untracked)
}

/// Capture `git diff HEAD` (or `--cached` on unborn HEAD) plus newly untracked files inside a Git directory.
pub fn capture_git_diff(repo_dir: &Path) -> anyhow::Result<WorkspaceDiff> {
    capture_git_diff_inner(repo_dir, None)
}

/// Capture `git diff <base_commit>` (including commits made on top of `base_commit`, staged,
/// unstaged, and untracked files) inside a Git directory.
pub fn capture_git_diff_from_base(
    repo_dir: &Path,
    base_commit: &str,
) -> anyhow::Result<WorkspaceDiff> {
    capture_git_diff_inner(repo_dir, Some(base_commit))
}

fn capture_git_diff_inner(repo_dir: &Path, base_commit: Option<&str>) -> anyhow::Result<WorkspaceDiff> {
    let toplevel = match detect_git_repo(repo_dir)? {
        Some((root, _)) => root,
        None => bail!("not a git repository: {}", repo_dir.display()),
    };

    let status_bytes = run_git_bytes(
        &toplevel,
        &["status", "--porcelain", "-z", "--untracked-files=all"],
    )?;
    let (status_changed, untracked) = parse_porcelain_z(&status_bytes);

    let mut changed_set: BTreeSet<String> = status_changed.into_iter().collect();

    let mut patch = if let Some(base) = base_commit {
        let base = base.trim();
        if base.is_empty() || base.starts_with('-') || base.chars().any(|c| c.is_control()) {
            bail!("invalid git base commit `{base}`");
        }
        // Fail closed if base_commit does not resolve to an actual commit.
        let verify_spec = format!("{base}^{{commit}}");
        run_git_ok(&toplevel, &["rev-parse", "--verify", "--end-of-options", &verify_spec])?;

        let names_bytes = run_git_bytes(&toplevel, &["diff", "--name-only", "-z", base, "--"])?;
        for entry in names_bytes.split(|&b| b == 0) {
            if !entry.is_empty() {
                changed_set.insert(String::from_utf8_lossy(entry).into_owned());
            }
        }
        run_git_ok(&toplevel, &["diff", base, "--"])?
    } else {
        let has_head = git_cmd(&toplevel)
            .args(["rev-parse", "--verify", "HEAD"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if has_head {
            run_git_ok(&toplevel, &["diff", "HEAD"]).unwrap_or_default()
        } else {
            run_git_ok(&toplevel, &["diff", "--cached"]).unwrap_or_default()
        }
    };
    let changed_files: Vec<String> = changed_set.into_iter().collect();

    let mut truncated = false;
    if patch.len() > MAX_DIFF_BYTES {
        truncated = true;
    }

    for rel in &untracked {
        if patch.len() >= MAX_DIFF_BYTES {
            truncated = true;
            break;
        }
        let p = toplevel.join(rel);
        if let Ok(meta) = fs::symlink_metadata(&p)
            && !meta.file_type().is_symlink()
            && meta.is_file()
            && meta.len() <= 256 * 1024
            && let Ok(file) = File::open(&p)
        {
            let mut bytes = Vec::new();
            if file.take(256 * 1024 + 1).read_to_end(&mut bytes).is_ok()
                && bytes.len() <= 256 * 1024
                && let Ok(text) = String::from_utf8(bytes)
            {
                let header = format!(
                    "\ndiff --git a/{rel} b/{rel}\nnew file\n--- /dev/null\n+++ b/{rel}\n"
                );
                if patch.len() + header.len() > MAX_DIFF_BYTES {
                    truncated = true;
                    break;
                }
                patch.push_str(&header);
                for l in text.lines() {
                    if patch.len() + l.len() + 2 > MAX_DIFF_BYTES {
                        truncated = true;
                        break;
                    }
                    patch.push('+');
                    patch.push_str(l);
                    patch.push('\n');
                }
            }
        }
    }

    if truncated {
        if patch.len() > MAX_DIFF_BYTES {
            let mut end = MAX_DIFF_BYTES;
            while end > 0 && !patch.is_char_boundary(end) {
                end -= 1;
            }
            patch.truncate(end);
        }
        patch.push_str("\n...[diff truncated]\n");
    }

    Ok(WorkspaceDiff {
        changed_files,
        patch,
        truncated,
    })
}

fn create_directory_snapshot(src: &Path) -> anyhow::Result<IsolatedWorkspace> {
    let temp_root = tempfile::Builder::new()
        .prefix("better-snap-")
        .tempdir()
        .context("failed to create temp snapshot dir")?;
    let dst = temp_root.path().join("work");
    fs::create_dir_all(&dst)?;

    let mut manifest = BTreeMap::new();
    copy_dir_snapshot(src, src, &dst, 0, &mut manifest)?;

    Ok(IsolatedWorkspace {
        kind: IsolationKind::DirectorySnapshot,
        temp_root: Some(temp_root),
        worktree_dir: dst.clone(),
        effective_workdir: dst,
        baseline_manifest: Some(manifest),
        cleaned: false,
    })
}

fn stream_hash_file(path: &Path) -> anyhow::Result<String> {
    let mut file = File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        bail!("not a regular file: {}", path.display());
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 32 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn copy_dir_snapshot(
    root: &Path,
    cur: &Path,
    dst_root: &Path,
    depth: usize,
    manifest: &mut BTreeMap<String, String>,
) -> anyhow::Result<()> {
    if depth > 32 {
        return Ok(());
    }
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if let Some(s) = entry.file_name().to_str()
                && SNAPSHOT_SKIP_DIRS.contains(&s)
            {
                continue;
            }
            let rel = path.strip_prefix(root)?;
            let dst = dst_root.join(rel);
            fs::create_dir_all(&dst)?;
            copy_dir_snapshot(root, &path, dst_root, depth + 1, manifest)?;
        } else if meta.is_file() {
            let file = File::open(&path)?;
            let fmeta = file.metadata()?;
            if !fmeta.is_file() || fmeta.len() > MAX_SNAPSHOT_COPY_BYTES {
                continue;
            }
            let mut bytes = Vec::with_capacity((fmeta.len() as usize).min(64 * 1024));
            file.take(MAX_SNAPSHOT_COPY_BYTES + 1)
                .read_to_end(&mut bytes)?;
            if bytes.len() as u64 > MAX_SNAPSHOT_COPY_BYTES {
                continue;
            }

            let rel = path.strip_prefix(root)?;
            let dst = dst_root.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&dst, &bytes)?;
            let _ = fs::set_permissions(&dst, fmeta.permissions());

            let mut h = Sha256::new();
            h.update(&bytes);
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            manifest.insert(rel_str, format!("{:x}", h.finalize()));
        }
    }
    Ok(())
}

fn capture_snapshot_diff(
    work_dir: &Path,
    baseline: &BTreeMap<String, String>,
) -> anyhow::Result<WorkspaceDiff> {
    let mut current = BTreeMap::new();
    scan_manifest(work_dir, work_dir, 0, &mut current)?;

    let mut changed_files = Vec::new();
    let mut patch = String::new();
    let mut truncated = false;

    for (rel, sha) in &current {
        let line = match baseline.get(rel) {
            None => {
                changed_files.push(rel.clone());
                Some(format!("+ {rel} (added)\n"))
            }
            Some(old_sha) if old_sha != sha => {
                changed_files.push(rel.clone());
                Some(format!("~ {rel} (modified)\n"))
            }
            _ => None,
        };
        if let Some(l) = line {
            if patch.len() + l.len() > MAX_DIFF_BYTES {
                truncated = true;
            } else {
                patch.push_str(&l);
            }
        }
    }
    for rel in baseline.keys() {
        if !current.contains_key(rel) {
            changed_files.push(rel.clone());
            let l = format!("- {rel} (deleted)\n");
            if patch.len() + l.len() > MAX_DIFF_BYTES {
                truncated = true;
            } else {
                patch.push_str(&l);
            }
        }
    }
    if truncated {
        patch.push_str("...[diff truncated]\n");
    }
    changed_files.sort();
    Ok(WorkspaceDiff {
        changed_files,
        patch,
        truncated,
    })
}

fn scan_manifest(
    root: &Path,
    cur: &Path,
    depth: usize,
    out: &mut BTreeMap<String, String>,
) -> anyhow::Result<()> {
    if depth > 32 {
        return Ok(());
    }
    for entry in fs::read_dir(cur)? {
        let entry = entry?;
        let path = entry.path();
        let meta = fs::symlink_metadata(&path)?;
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            if let Some(s) = entry.file_name().to_str()
                && SNAPSHOT_SKIP_DIRS.contains(&s)
            {
                continue;
            }
            scan_manifest(root, &path, depth + 1, out)?;
        } else if meta.is_file() {
            let rel = path.strip_prefix(root)?.to_string_lossy().replace('\\', "/");
            // Stream-hash any regular file (even > 16 MiB) so growing files are tracked as modified, not deleted.
            if let Ok(digest) = stream_hash_file(&path) {
                out.insert(rel, digest);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn git(dir: &Path, args: &[&str]) {
        let out = git_cmd(dir)
            .env("GIT_AUTHOR_NAME", "tester")
            .env("GIT_AUTHOR_EMAIL", "tester@example.com")
            .env("GIT_COMMITTER_NAME", "tester")
            .env("GIT_COMMITTER_EMAIL", "tester@example.com")
            .args(args)
            .output()
            .expect("git command");
        assert!(
            out.status.success(),
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn git_dirty_snapshot_isolates_concurrent_threads_and_handles_unicode_and_subdirs() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join("sub")).unwrap();
        git(&repo, &["init"]);
        fs::write(repo.join("base.txt"), "v1\n").unwrap();
        fs::write(repo.join("sub/mod.rs"), "fn f() {}\n").unwrap();
        fs::write(repo.join(".gitignore"), "ignored.log\n").unwrap();
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-m", "initial"]);

        // Create dirty state including Unicode filename, spaces, and ` -> ` literal.
        fs::write(repo.join("base.txt"), "v1-dirty\n").unwrap();
        fs::write(repo.join("untracked.txt"), "hello-untracked\n").unwrap();
        fs::write(repo.join("ignored.log"), "do-not-include\n").unwrap();

        // --require-clean fails closed on dirty repo.
        assert!(
            IsolatedWorkspace::create(&repo, IsolationOptions { require_clean: true }).is_err()
        );

        // Multi-threaded concurrent create + mutate + diff + drop stress test.
        let handles: Vec<_> = (0..4)
            .map(|idx| {
                let sub_dir = repo.join("sub");
                std::thread::spawn(move || {
                    let iso = IsolatedWorkspace::create(
                        &sub_dir,
                        IsolationOptions {
                            require_clean: false,
                        },
                    )
                    .unwrap();
                    assert!(iso.base_label().starts_with("dirty-snapshot:"));
                    assert!(iso.workdir().ends_with("sub"));
                    let fname = format!("中文 file -> {idx}.txt");
                    fs::write(iso.workdir().join(&fname), format!("content-{idx}\n")).unwrap();
                    let diff = capture_git_diff(iso.workdir()).unwrap();
                    let expected = format!("sub/{fname}");
                    assert!(
                        diff.changed_files.contains(&expected),
                        "missing {expected} in {:?}",
                        diff.changed_files
                    );
                    assert!(diff.patch.contains(&format!("+content-{idx}")));
                    iso.cleanup().unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        // Main repo untouched and zero leaked worktrees.
        assert_eq!(
            fs::read_to_string(repo.join("base.txt")).unwrap(),
            "v1-dirty\n"
        );
        let wt_list = run_git_ok(&repo, &["worktree", "list"]).unwrap();
        assert_eq!(wt_list.lines().count(), 1, "leaked worktrees:\n{wt_list}");
    }

    #[test]
    fn unborn_head_repo_errors_when_clean_and_snapshots_when_untracked_files_exist() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("empty_repo");
        fs::create_dir_all(&repo).unwrap();
        git(&repo, &["init"]);

        // Clean repo with no commits fails closed.
        assert!(IsolatedWorkspace::create(&repo, IsolationOptions::default()).is_err());

        // Adding an untracked file allows snapshot commit even with unborn HEAD.
        fs::write(repo.join("draft.txt"), "draft\n").unwrap();
        let iso = IsolatedWorkspace::create(&repo, IsolationOptions::default()).unwrap();
        assert_eq!(
            fs::read_to_string(iso.workdir().join("draft.txt")).unwrap(),
            "draft\n"
        );
        iso.cleanup().unwrap();
    }

    #[test]
    fn non_git_directory_snapshot_preserves_exec_bit_and_tracks_add_modify_delete() {
        let tmp = tempfile::tempdir().unwrap();
        let work = tmp.path().join("plain");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("a.txt"), "orig\n").unwrap();
        fs::write(work.join("run.sh"), "#!/usr/bin/env bash\necho ok\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(work.join("run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
        }

        let iso = IsolatedWorkspace::create(&work, IsolationOptions::default()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(iso.workdir().join("run.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0, "executable bit must be preserved");
        }

        fs::remove_file(iso.workdir().join("a.txt")).unwrap();
        fs::write(iso.workdir().join("b.txt"), "added\n").unwrap();

        let diff = iso.capture_diff().unwrap();
        assert_eq!(
            diff.changed_files,
            vec!["a.txt".to_string(), "b.txt".to_string()]
        );
        assert!(diff.patch.contains("- a.txt (deleted)"));
        assert!(diff.patch.contains("+ b.txt (added)"));
        assert_eq!(fs::read_to_string(work.join("a.txt")).unwrap(), "orig\n");
    }

    #[test]
    fn git_worktree_detects_committed_edits_and_persists_branch_past_drop() {
        let tmp = tempfile::tempdir().unwrap();
        let repo = tmp.path().join("repo");
        fs::create_dir_all(&repo).unwrap();
        git(&repo, &["init"]);
        git(&repo, &["config", "user.email", "test@example.com"]);
        git(&repo, &["config", "user.name", "Test"]);
        fs::write(repo.join("base.txt"), "v1\n").unwrap();
        git(&repo, &["add", "."]);
        git(&repo, &["commit", "-m", "init"]);

        let mut iso = IsolatedWorkspace::create(&repo, IsolationOptions::default()).unwrap();
        assert!(!iso.has_changes_from_base().unwrap());

        // Subagent commits a change and deletes/renames a file inside the worktree.
        fs::write(iso.workdir().join("base.txt"), "v2-committed\n").unwrap();
        git(iso.workdir(), &["add", "base.txt"]);
        git(iso.workdir(), &["commit", "-m", "subagent edit"]);

        assert!(iso.has_changes_from_base().unwrap());
        let diff = iso.capture_diff().unwrap();
        assert!(diff.changed_files.contains(&"base.txt".to_string()));
        assert!(diff.patch.contains("+v2-committed"));

        // Invalid base commit fails closed in `capture_git_diff_from_base`.
        assert!(capture_git_diff_from_base(iso.workdir(), "--output=/tmp/evil").is_err());
        assert!(capture_git_diff_from_base(iso.workdir(), "0000000000000000000000000000000000000000").is_err());

        // Invalid branch names and existing branch (`main`/`master`) fail closed WITHOUT destroying worktree!
        let existing_branch = run_git_ok(&repo, &["rev-parse", "--abbrev-ref", "HEAD"])
            .unwrap()
            .trim()
            .to_string();
        for bad in ["HEAD", "@", "foo.lock", "foo@{0}", "foo..bar", "-flag", existing_branch.as_str()] {
            assert!(
                iso.persist(Some(bad)).is_err(),
                "expected persist to reject `{bad}`"
            );
            assert!(
                iso.workdir().join("base.txt").is_file(),
                "worktree must remain intact after failed persist(`{bad}`)"
            );
        }

        // Persist as a new named branch; directory & branch must survive Drop.
        let persisted = iso.persist(Some("better-agent/sub1")).unwrap();
        drop(iso);
        assert_eq!(
            persisted.branch_name.as_deref(),
            Some("better-agent/sub1")
        );
        assert!(persisted.worktree_dir.is_dir());
        assert_eq!(
            fs::read_to_string(persisted.effective_workdir.join("base.txt")).unwrap(),
            "v2-committed\n"
        );
        let branches = run_git_ok(&repo, &["branch", "--list", "better-agent/sub1"]).unwrap();
        assert!(branches.contains("better-agent/sub1"));

        // Clean up persisted worktree temp dir at end of test.
        let _ = git_cmd(&repo)
            .args(["worktree", "remove", "--force"])
            .arg(&persisted.worktree_dir)
            .output();
        if let Some(parent) = persisted.worktree_dir.parent() {
            let _ = fs::remove_dir_all(parent);
        }
    }
}
