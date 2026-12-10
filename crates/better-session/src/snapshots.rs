use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// One recorded per-turn checkpoint stored in `<session>/snapshots.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotRecord {
    pub turn: u64,
    pub commit: String,
    pub created_at: String,
    pub label: String,
}

/// Per-turn working-directory snapshots backed by a private bare git repository under
/// `~/.better/snapshots/<name>-<hash>/`, borrowing the project's `.git/objects` via
/// `objects/info/alternates` without touching the project's own repository or index.
pub struct Snapshots {
    git_dir: PathBuf,
    workdir: PathBuf,
    index_path: PathBuf,
    disabled_reason: Option<String>,
}

impl Snapshots {
    pub fn new(home_dir: &Path, session_dir: &Path, workdir: &Path) -> Self {
        let canon = workdir
            .canonicalize()
            .unwrap_or_else(|_| workdir.to_path_buf());
        let user_home = dirs::home_dir()
            .and_then(|p| p.canonicalize().ok())
            .unwrap_or_else(|| PathBuf::from("/"));

        let disabled_reason = if canon == user_home || canon == Path::new("/") {
            Some(format!("undo snapshots disabled in {}", canon.display()))
        } else {
            None
        };

        let mut h = Sha256::new();
        h.update(canon.to_string_lossy().as_bytes());
        let digest = format!("{:x}", h.finalize());
        let short = &digest[..16];
        let base = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("root");
        let git_dir = home_dir.join("snapshots").join(format!("{base}-{short}"));
        let index_path = session_dir.join("snapshots.json");

        Self {
            git_dir,
            workdir: canon,
            index_path,
            disabled_reason,
        }
    }

    pub fn disabled_reason(&self) -> Option<&str> {
        self.disabled_reason.as_deref()
    }

    fn ensure_repo(&self) -> anyhow::Result<()> {
        if !self.git_dir.join("HEAD").is_file() {
            fs::create_dir_all(&self.git_dir)?;
            let status = Command::new("git")
                .args(["init", "--bare", "--quiet"])
                .arg(&self.git_dir)
                .status()?;
            if !status.success() {
                anyhow::bail!("git init --bare failed");
            }
            // Borrow project's git object store when available.
            let proj_objects = self.workdir.join(".git").join("objects");
            if proj_objects.is_dir() {
                let alt = self.git_dir.join("objects").join("info").join("alternates");
                if let Some(parent) = alt.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::write(alt, format!("{}\n", proj_objects.display()));
            }
            // Standard noise excludes inside the private snapshot repo.
            let exclude = self.git_dir.join("info").join("exclude");
            if let Some(parent) = exclude.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(
                exclude,
                "target/\nnode_modules/\n.venv/\nvenv/\n__pycache__/\n*.pyc\n.DS_Store\n",
            );
        }
        Ok(())
    }

    fn git(&self, args: &[&str]) -> anyhow::Result<String> {
        let out = Command::new("git")
            .args([
                "-c",
                "core.fsmonitor=false",
                "-c",
                "core.quotePath=false",
                "-c",
                "user.name=better",
                "-c",
                "user.email=better@localhost",
                "-c",
                "commit.gpgsign=false",
            ])
            .arg(format!("--git-dir={}", self.git_dir.display()))
            .arg(format!("--work-tree={}", self.workdir.display()))
            .args(args)
            .output()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            anyhow::bail!("git {:?} failed: {}", args, err.trim());
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }

    fn acquire_repo_lock(&self) -> anyhow::Result<fs::File> {
        crate::fs_util::acquire_state_file_lock(&self.git_dir.join("snapshot.state"))
    }

    /// Capture a checkpoint of the working directory before a turn mutates files.
    pub fn capture(&self, turn: u64, label: &str) -> anyhow::Result<Option<SnapshotRecord>> {
        self.capture_cancellable(turn, label, &tokio_util::sync::CancellationToken::new())
    }

    /// Capture a checkpoint while honoring `cancel` so a cancelled turn does not commit a phantom
    /// snapshot into `snapshots.json` after the turn has already aborted.
    pub fn capture_cancellable(
        &self,
        turn: u64,
        label: &str,
        cancel: &tokio_util::sync::CancellationToken,
    ) -> anyhow::Result<Option<SnapshotRecord>> {
        if self.disabled_reason.is_some() || cancel.is_cancelled() {
            return Ok(None);
        }
        let _lock = self.acquire_repo_lock()?;
        if cancel.is_cancelled() {
            return Ok(None);
        }
        self.ensure_repo()?;
        self.git(&["add", "-A"])?;
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let tree = self.git(&["write-tree"])?;
        let parent = self.git(&["rev-parse", "--verify", "HEAD"]).ok();
        let mut commit_args = vec!["commit-tree", &tree, "-m", label];
        let parent_ref;
        if let Some(p) = parent {
            parent_ref = p;
            commit_args.push("-p");
            commit_args.push(&parent_ref);
        }
        let commit = self.git(&commit_args)?;
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let _ = self.git(&["update-ref", "HEAD", &commit]);

        let rec = SnapshotRecord {
            turn,
            commit,
            created_at: Utc::now().to_rfc3339(),
            label: label.to_string(),
        };
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let mut history = self.list()?;
        history.push(rec.clone());
        crate::fs_util::write_atomic(
            &self.index_path,
            &serde_json::to_vec_pretty(&history)?,
            false,
        )?;
        Ok(Some(rec))
    }

    pub fn list(&self) -> anyhow::Result<Vec<SnapshotRecord>> {
        if !self.index_path.is_file() {
            return Ok(Vec::new());
        }
        let txt = fs::read_to_string(&self.index_path)?;
        Ok(serde_json::from_str(&txt)?)
    }

    /// Restore the working tree to the most recent captured snapshot (popping it from the stack).
    pub fn undo_last(&self) -> anyhow::Result<Option<SnapshotRecord>> {
        if let Some(reason) = &self.disabled_reason {
            anyhow::bail!("{reason}");
        }
        let _lock = self.acquire_repo_lock()?;
        let mut history = self.list()?;
        let Some(rec) = history.pop() else {
            return Ok(None);
        };
        self.ensure_repo()?;
        // Restore `.gitignore` files from `rec.commit` BEFORE staging untracked files so that
        // if the turn removed or weakened `.gitignore`, previously ignored files (e.g. `.env`)
        // are not staged and permanently deleted by `read-tree --reset -u`.
        // Propagate any restoration failure rather than silently proceeding into `git add -A`.
        let tree_files = self.git(&["ls-tree", "-r", "--name-only", &rec.commit])?;
        for rel_path in tree_files
            .lines()
            .filter(|p| *p == ".gitignore" || p.ends_with("/.gitignore"))
        {
            let parent_exists = Path::new(rel_path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .is_none_or(|p| self.workdir.join(p).is_dir());
            if parent_exists {
                self.git(&["checkout", rec.commit.as_str(), "--", rel_path])?;
            }
        }
        // Stage any non-ignored files created during the turn into the private snapshot index so
        // `read-tree --reset -u` removes newly created files as well as reverting modified ones.
        self.git(&["add", "-A"])?;
        self.git(&["read-tree", "--reset", "-u", &rec.commit])?;
        crate::fs_util::write_atomic(
            &self.index_path,
            &serde_json::to_vec_pretty(&history)?,
            false,
        )?;
        Ok(Some(rec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn capture_and_undo_restores_modified_files() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let sess = dir.path().join("sess");
        let work = dir.path().join("work");
        fs::create_dir_all(&sess).unwrap();
        fs::create_dir_all(&work).unwrap();

        let file = work.join("hello.txt");
        fs::write(&file, "v1\n").unwrap();

        let snap = Snapshots::new(&home, &sess, &work);
        let rec = snap.capture(1, "before turn 1").unwrap().unwrap();
        assert!(!rec.commit.is_empty());

        fs::write(&file, "v2 broken\n").unwrap();
        let newly_created = work.join("extra_created.txt");
        fs::write(&newly_created, "temp\n").unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "v2 broken\n");

        let undone = snap.undo_last().unwrap().unwrap();
        assert_eq!(undone.turn, 1);
        assert_eq!(fs::read_to_string(&file).unwrap(), "v1\n");
        assert!(
            !newly_created.exists(),
            "undo_last must remove files created after the snapshot"
        );
    }

    #[test]
    fn undo_preserves_gitignored_files_even_if_turn_deleted_gitignore() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let sess = dir.path().join("sess");
        let work = dir.path().join("work");
        fs::create_dir_all(&sess).unwrap();
        fs::create_dir_all(&work).unwrap();

        fs::write(work.join(".gitignore"), ".env\n").unwrap();
        fs::write(work.join(".env"), "SECRET=keep_me\n").unwrap();
        fs::write(work.join("main.txt"), "v1\n").unwrap();

        let snap = Snapshots::new(&home, &sess, &work);
        snap.capture(1, "before turn 1").unwrap().unwrap();

        // Turn removes `.gitignore` and edits `main.txt`.
        fs::remove_file(work.join(".gitignore")).unwrap();
        fs::write(work.join("main.txt"), "v2\n").unwrap();

        snap.undo_last().unwrap().unwrap();
        assert_eq!(fs::read_to_string(work.join("main.txt")).unwrap(), "v1\n");
        assert_eq!(fs::read_to_string(work.join(".gitignore")).unwrap(), ".env\n");
        assert_eq!(
            fs::read_to_string(work.join(".env")).unwrap(),
            "SECRET=keep_me\n",
            "undo must never delete previously gitignored files when .gitignore was deleted"
        );
    }
}
