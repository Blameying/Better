use anyhow::{Context, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, Notify, OwnedMutexGuard};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

pub const TASK_BOARD_VERSION: u32 = 1;
pub const MAX_MAILBOX_TEXT_BYTES: usize = 64 * 1024;
pub const MAX_MAILBOX_FILE_BYTES: usize = 512 * 1024;
pub const MAX_MAILBOX_MESSAGES: usize = 500;

const RESERVED_SLUGS: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Fail-closed identifier validation for team, scope, and agent names:
/// lowercase ASCII `[a-z0-9][a-z0-9_-]{0,47}`, preventing path traversal, macOS/Windows
/// case-folding collisions, and Windows reserved device filenames.
pub fn validate_slug(raw: &str) -> anyhow::Result<&str> {
    if raw.is_empty() || raw.len() > 48 {
        bail!("invalid identifier `{raw}` (must be 1..=48 lowercase ASCII chars)");
    }
    let bytes = raw.as_bytes();
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        bail!("invalid identifier `{raw}` (must start with a-z or 0-9)");
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_' || *b == b'-')
    {
        bail!("invalid identifier `{raw}` (allowed characters: a-z, 0-9, `_`, `-`)");
    }
    if RESERVED_SLUGS.contains(&raw) {
        bail!("invalid identifier `{raw}` (reserved OS device name)");
    }
    Ok(raw)
}

/// Derive a canonical team / task-board slug from an optional explicit `--team` name or `session_id`.
/// Shared across CLI, REPL, and TUI so sessions resumed across frontends attach to the identical scope.
pub fn derive_team_slug(explicit: Option<&str>, session_id: &str) -> anyhow::Result<String> {
    if let Some(raw) = explicit {
        return Ok(validate_slug(raw)?.to_string());
    }
    let mut cleaned: String = session_id
        .chars()
        .map(|c| {
            let lc = c.to_ascii_lowercase();
            if lc.is_ascii_lowercase() || lc.is_ascii_digit() || lc == '-' || lc == '_' {
                lc
            } else {
                '-'
            }
        })
        .collect();
    if cleaned.is_empty() {
        return Ok("s-session".to_string());
    }
    if !cleaned
        .as_bytes()
        .first()
        .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    {
        cleaned = format!("s-{cleaned}");
    }
    if cleaned.len() > 48 {
        cleaned = hash_truncate_slug(&cleaned, session_id);
    }
    if let Ok(valid) = validate_slug(&cleaned) {
        return Ok(valid.to_string());
    }
    let mut prefixed = format!("s-{cleaned}");
    if prefixed.len() > 48 {
        prefixed = hash_truncate_slug(&prefixed, session_id);
    }
    Ok(validate_slug(&prefixed)
        .map(str::to_string)
        .unwrap_or_else(|_| "s-session".to_string()))
}

fn hash_truncate_slug(candidate: &str, raw_session_id: &str) -> String {
    let digest = Sha256::digest(raw_session_id.as_bytes());
    let mut suffix = String::with_capacity(8);
    for b in &digest[..4] {
        use std::fmt::Write as _;
        let _ = write!(&mut suffix, "{b:02x}");
    }
    let prefix = candidate.get(..39).unwrap_or(candidate);
    format!("{prefix}-{suffix}")
}

pub(crate) use better_session::fs_util::{
    absolutize_lexical, canonicalize_existing_prefix, ensure_dir_under_root,
    read_file_bounded_under_root, verify_no_symlink_under_root,
};

pub(crate) fn write_atomic_under_root(root: &Path, path: &Path, data: &[u8]) -> anyhow::Result<()> {
    better_session::fs_util::write_atomic_under_root(root, path, data, false)
}

/// Atomically write a sensitive file under `root` with `0o600` permissions on Unix (and `0o700`
/// on its parent directory) so other local users cannot read capability tokens.
pub(crate) fn write_atomic_private_under_root(
    root: &Path,
    path: &Path,
    data: &[u8],
) -> anyhow::Result<()> {
    better_session::fs_util::write_atomic_under_root(root, path, data, true)
}

pub(crate) fn read_file_under_root(root: &Path, path: &Path) -> anyhow::Result<Option<String>> {
    read_file_bounded_under_root(root, path, 16 * 1024 * 1024)
}

fn process_mutex_for(lock_path: &Path) -> Arc<AsyncMutex<()>> {
    static MAP: OnceLock<StdMutex<HashMap<PathBuf, Weak<AsyncMutex<()>>>>> = OnceLock::new();
    let key = canonicalize_existing_prefix(lock_path);
    let map = MAP.get_or_init(|| StdMutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|_, v| v.strong_count() > 0);
    if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    let fresh = Arc::new(AsyncMutex::new(()));
    guard.insert(key, Arc::downgrade(&fresh));
    fresh
}

/// Cross-process + intra-process exclusive file lock backed by Rust 1.89's `std::fs::File::lock()`.
///
/// The `.lock` file is never unlinked on release so concurrent lockers always serialize on the
/// exact same inode; if the holding process crashes or is `SIGKILL`ed, the OS kernel releases
/// the lock immediately.
pub struct LockedFile {
    _file: File,
    _mem_guard: OwnedMutexGuard<()>,
}

impl LockedFile {
    /// Acquire both the in-process async mutex and the OS kernel exclusive lock on `lock_path`,
    /// validating all path components at or below `root` contain no symlinks.
    pub async fn acquire_under(root: &Path, lock_path: &Path) -> anyhow::Result<Self> {
        let abs_root = absolutize_lexical(root)?;
        let abs_lock = absolutize_lexical(lock_path)?;
        let mutex = process_mutex_for(&abs_lock);
        let mem_guard = mutex.lock_owned().await;

        let file = tokio::task::spawn_blocking(move || -> anyhow::Result<File> {
            verify_no_symlink_under_root(&abs_root, &abs_lock)?;
            if let Some(parent) = abs_lock.parent() {
                ensure_dir_under_root(&abs_root, parent)?;
            }
            if let Ok(meta) = fs::symlink_metadata(&abs_lock)
                && (meta.file_type().is_symlink() || !meta.is_file())
            {
                bail!("refusing to lock symlink or non-file: {}", abs_lock.display());
            }
            let f = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&abs_lock)
                .with_context(|| format!("failed to open lock file {}", abs_lock.display()))?;
            if !f.metadata()?.is_file() {
                bail!("lock target is not a regular file: {}", abs_lock.display());
            }
            f.lock()
                .with_context(|| format!("failed to acquire OS lock on {}", abs_lock.display()))?;
            Ok(f)
        })
        .await
        .context("lock acquisition task panicked")??;

        Ok(Self {
            _file: file,
            _mem_guard: mem_guard,
        })
    }

    /// Convenience wrapper anchoring symlink checks to `lock_path`'s parent directory.
    pub async fn acquire(lock_path: &Path) -> anyhow::Result<Self> {
        let abs = absolutize_lexical(lock_path)?;
        let root = abs
            .parent()
            .ok_or_else(|| anyhow::anyhow!("lock path has no parent: {}", abs.display()))?
            .to_path_buf();
        Self::acquire_under(&root, &abs).await
    }
}

/// Execute a blocking storage transaction while holding `LockedFile::acquire_under(root, lock_path)`
/// so all file reads, JSON parsing, atomic writes, and `sync_all()` calls stay off Tokio worker threads.
async fn with_locked_blocking<T, F>(root: PathBuf, lock_path: PathBuf, f: F) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> anyhow::Result<T> + Send + 'static,
{
    let _guard = LockedFile::acquire_under(&root, &lock_path).await?;
    tokio::task::spawn_blocking(f)
        .await
        .context("storage worker task panicked")?
}

// ============================================================================
// Shared Persistent DAG Task Board (`~/.better/teams/<scope>/board.json`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    Pending,
    InProgress,
    Completed,
}

impl TaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskItem {
    pub id: u64,
    pub subject: String,
    #[serde(default)]
    pub description: String,
    pub status: TaskStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_session_id: Option<String>,
    #[serde(default)]
    pub blocks: BTreeSet<u64>,
    #[serde(default)]
    pub blocked_by: BTreeSet<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskBoardState {
    pub version: u32,
    pub next_id: u64,
    pub tasks: BTreeMap<u64, TaskItem>,
}

impl Default for TaskBoardState {
    fn default() -> Self {
        Self {
            version: TASK_BOARD_VERSION,
            next_id: 1,
            tasks: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TaskPatch {
    pub subject: Option<String>,
    pub description: Option<String>,
    pub status: Option<TaskStatus>,
    /// `Some(Some(owner))` sets owner, `Some(None)` clears owner, `None` leaves unchanged.
    pub owner: Option<Option<String>>,
    pub owner_session_id: Option<Option<String>>,
    pub result: Option<String>,
    pub add_blocks: Vec<u64>,
    pub add_blocked_by: Vec<u64>,
}

/// Outcome of `TaskBoard::claim_next_available_filtered`.
#[derive(Debug, Clone)]
pub enum ClaimNextOutcome {
    Claimed(Box<TaskItem>),
    AgentBusy { active_task_id: u64 },
    NoneReady,
}

fn owner_matches_session(
    task: &TaskItem,
    owner: &str,
    owner_session_id: Option<&str>,
) -> bool {
    task.owner.as_deref() == Some(owner)
        && match (owner_session_id, task.owner_session_id.as_deref()) {
            (Some(want), Some(have)) => want == have,
            _ => true,
        }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ClaimOutcome {
    Claimed(Box<TaskItem>),
    NotFound,
    AlreadyCompleted,
    AlreadyClaimed { owner: String },
    Blocked { unresolved_blockers: Vec<u64> },
    AgentBusy { active_task_id: u64 },
}

/// Single-file atomic DAG task board persisted at `<better_home>/teams/<scope>/board.json`
/// and serialized across threads & OS processes via `board.lock`.
#[derive(Debug, Clone)]
pub struct TaskBoard {
    root: PathBuf,
    dir: PathBuf,
    scope: String,
}

impl TaskBoard {
    pub fn open(better_home: &Path, scope: &str) -> anyhow::Result<Self> {
        let clean = validate_slug(scope)?;
        Ok(Self {
            root: better_home.to_path_buf(),
            dir: better_home.join("teams").join(clean),
            scope: clean.to_string(),
        })
    }

    pub fn scope(&self) -> &str {
        &self.scope
    }

    pub fn board_path(&self) -> PathBuf {
        self.dir.join("board.json")
    }

    pub fn lock_path(&self) -> PathBuf {
        self.dir.join("board.lock")
    }

    fn load_unlocked(root: &Path, board_path: &Path) -> anyhow::Result<TaskBoardState> {
        match read_file_under_root(root, board_path)? {
            Some(raw) => {
                let mut state: TaskBoardState =
                    serde_json::from_str(&raw).context("corrupt task board JSON")?;
                if state.version != TASK_BOARD_VERSION {
                    bail!(
                        "unsupported task board schema version {} (expected {})",
                        state.version,
                        TASK_BOARD_VERSION
                    );
                }
                if state.next_id == 0 {
                    state.next_id = 1;
                }
                if let Some(&max_id) = state.tasks.keys().next_back() {
                    let min_next = max_id
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("task ID space exhausted"))?;
                    if state.next_id < min_next {
                        state.next_id = min_next;
                    }
                }
                Ok(state)
            }
            None => Ok(TaskBoardState::default()),
        }
    }

    fn save_unlocked(root: &Path, board_path: &Path, state: &TaskBoardState) -> anyhow::Result<()> {
        let raw = serde_json::to_vec(state)?;
        write_atomic_under_root(root, board_path, &raw)
    }

    pub async fn load(&self) -> anyhow::Result<TaskBoardState> {
        let root = self.root.clone();
        let board_path = self.board_path();
        with_locked_blocking(root.clone(), self.lock_path(), move || {
            Self::load_unlocked(&root, &board_path)
        })
        .await
    }

    pub async fn get_task(&self, id: u64) -> anyhow::Result<Option<TaskItem>> {
        let state = self.load().await?;
        Ok(state.tasks.get(&id).cloned())
    }

    pub async fn list_tasks(&self) -> anyhow::Result<Vec<TaskItem>> {
        let state = self.load().await?;
        Ok(state.tasks.into_values().collect())
    }

    pub async fn create_task(
        &self,
        subject: impl Into<String>,
        description: impl Into<String>,
        blocked_by: &[u64],
    ) -> anyhow::Result<TaskItem> {
        let subject = subject.into();
        if subject.trim().is_empty() {
            bail!("task subject cannot be empty");
        }
        let description = description.into();
        let blocked_by = blocked_by.to_vec();
        let root = self.root.clone();
        let board_path = self.board_path();

        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            let mut blocker_set = BTreeSet::new();
            for b in blocked_by {
                if !state.tasks.contains_key(&b) {
                    bail!("blocked_by task #{b} does not exist");
                }
                blocker_set.insert(b);
            }

            let id = state.next_id;
            state.next_id = state
                .next_id
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("task ID space exhausted"))?;
            let now = Utc::now().to_rfc3339();
            let item = TaskItem {
                id,
                subject: subject.trim().to_string(),
                description: description.trim().to_string(),
                status: TaskStatus::Pending,
                owner: None,
                owner_session_id: None,
                blocks: BTreeSet::new(),
                blocked_by: blocker_set.clone(),
                result: None,
                created_at: now.clone(),
                updated_at: now,
            };
            for b in blocker_set {
                if let Some(upstream) = state.tasks.get_mut(&b) {
                    upstream.blocks.insert(id);
                }
            }
            state.tasks.insert(id, item.clone());
            Self::save_unlocked(&root, &board_path, &state)?;
            Ok(item)
        })
        .await
    }

    pub async fn update_task(&self, id: u64, patch: TaskPatch) -> anyhow::Result<TaskItem> {
        if let Some(Some(ref new_owner)) = patch.owner {
            validate_slug(new_owner)?;
        }
        let root = self.root.clone();
        let board_path = self.board_path();

        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            if !state.tasks.contains_key(&id) {
                bail!("task #{id} not found");
            }

            for &target in &patch.add_blocks {
                if target == id {
                    bail!("task #{id} cannot block itself");
                }
                if !state.tasks.contains_key(&target) {
                    bail!("target task #{target} in add_blocks does not exist");
                }
            }
            for &blocker in &patch.add_blocked_by {
                if blocker == id {
                    bail!("task #{id} cannot be blocked by itself");
                }
                if !state.tasks.contains_key(&blocker) {
                    bail!("blocker task #{blocker} in add_blocked_by does not exist");
                }
            }

            let mut next_tasks = state.tasks.clone();
            for &target in &patch.add_blocks {
                if let Some(t) = next_tasks.get_mut(&id) {
                    t.blocks.insert(target);
                }
                if let Some(t) = next_tasks.get_mut(&target) {
                    t.blocked_by.insert(id);
                }
            }
            for &blocker in &patch.add_blocked_by {
                if let Some(t) = next_tasks.get_mut(&blocker) {
                    t.blocks.insert(id);
                }
                if let Some(t) = next_tasks.get_mut(&id) {
                    t.blocked_by.insert(blocker);
                }
            }
            if let Some(cycle) = detect_task_cycle(&next_tasks) {
                bail!("cyclic task dependency rejected: {cycle}");
            }

            let now = Utc::now().to_rfc3339();
            let item = next_tasks
                .get_mut(&id)
                .ok_or_else(|| anyhow::anyhow!("task #{id} not found"))?;
            if let Some(subj) = patch.subject {
                if subj.trim().is_empty() {
                    bail!("task subject cannot be empty");
                }
                item.subject = subj.trim().to_string();
            }
            if let Some(desc) = patch.description {
                item.description = desc.trim().to_string();
            }
            if let Some(own) = patch.owner {
                item.owner = own;
            }
            if let Some(sid) = patch.owner_session_id {
                item.owner_session_id = sid;
            }
            if let Some(st) = patch.status {
                item.status = st;
                if st == TaskStatus::Pending {
                    // Pending tasks are unowned so they remain discoverable by `claim_next_available`.
                    item.owner = None;
                    item.owner_session_id = None;
                }
            }
            if item.status == TaskStatus::InProgress && item.owner.is_none() {
                bail!("task #{id} cannot be `in_progress` without an `owner`");
            }
            if let Some(res) = patch.result {
                item.result = Some(res);
            }
            item.updated_at = now;
            let updated = item.clone();

            state.tasks = next_tasks;
            Self::save_unlocked(&root, &board_path, &state)?;
            Ok(updated)
        })
        .await
    }

    pub async fn delete_task(&self, id: u64) -> anyhow::Result<bool> {
        let root = self.root.clone();
        let board_path = self.board_path();
        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            if state.tasks.remove(&id).is_none() {
                return Ok(false);
            }
            for t in state.tasks.values_mut() {
                t.blocks.remove(&id);
                t.blocked_by.remove(&id);
            }
            Self::save_unlocked(&root, &board_path, &state)?;
            Ok(true)
        })
        .await
    }

    /// Atomically claim task `#id` for `owner` (`owner_session_id`), verifying it is unblocked
    /// (every upstream `blocked_by` task is `Completed`) and optionally that `owner` has no other
    /// active `InProgress` task.
    pub async fn claim_task(
        &self,
        id: u64,
        owner: &str,
        owner_session_id: Option<&str>,
        check_busy: bool,
    ) -> anyhow::Result<ClaimOutcome> {
        let owner = validate_slug(owner)?.to_string();
        let owner_sid = owner_session_id.map(String::from);
        let root = self.root.clone();
        let board_path = self.board_path();

        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            let Some(task) = state.tasks.get(&id) else {
                return Ok(ClaimOutcome::NotFound);
            };
            if task.status == TaskStatus::Completed {
                return Ok(ClaimOutcome::AlreadyCompleted);
            }
            if let Some(ref existing) = task.owner {
                if existing != &owner {
                    return Ok(ClaimOutcome::AlreadyClaimed {
                        owner: existing.clone(),
                    });
                }
                if task.status == TaskStatus::InProgress
                    && let Some(ref existing_sid) = task.owner_session_id
                    && owner_sid.as_deref() != Some(existing_sid.as_str())
                {
                    return Ok(ClaimOutcome::AlreadyClaimed {
                        owner: format!("{existing}@{existing_sid}"),
                    });
                }
            }
            let unresolved: Vec<u64> = task
                .blocked_by
                .iter()
                .copied()
                .filter(|b| {
                    state
                        .tasks
                        .get(b)
                        .is_some_and(|t| t.status != TaskStatus::Completed)
                })
                .collect();
            if !unresolved.is_empty() {
                return Ok(ClaimOutcome::Blocked {
                    unresolved_blockers: unresolved,
                });
            }
            if check_busy
                && let Some(busy) = state.tasks.values().find(|t| {
                    t.id != id
                        && t.status == TaskStatus::InProgress
                        && owner_matches_session(t, &owner, owner_sid.as_deref())
                })
            {
                return Ok(ClaimOutcome::AgentBusy {
                    active_task_id: busy.id,
                });
            }

            let now = Utc::now().to_rfc3339();
            let t = state.tasks.get_mut(&id).expect("checked above");
            t.status = TaskStatus::InProgress;
            t.owner = Some(owner);
            t.owner_session_id = owner_sid;
            t.updated_at = now;
            let claimed = t.clone();
            Self::save_unlocked(&root, &board_path, &state)?;
            Ok(ClaimOutcome::Claimed(Box::new(claimed)))
        })
        .await
    }

    /// Atomically claim the lowest-ID `Pending`, unblocked task (unowned or pre-assigned to `owner`),
    /// skipping any IDs in `skip_ids` and reporting `AgentBusy` distinctly from `NoneReady`.
    pub async fn claim_next_available_filtered(
        &self,
        owner: &str,
        owner_session_id: Option<&str>,
        check_busy: bool,
        skip_ids: &std::collections::HashSet<u64>,
    ) -> anyhow::Result<ClaimNextOutcome> {
        let owner = validate_slug(owner)?.to_string();
        let owner_sid = owner_session_id.map(String::from);
        let skip = skip_ids.clone();
        let root = self.root.clone();
        let board_path = self.board_path();

        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            if check_busy
                && let Some(busy) = state.tasks.values().find(|t| {
                    t.status == TaskStatus::InProgress
                        && owner_matches_session(t, &owner, owner_sid.as_deref())
                })
            {
                return Ok(ClaimNextOutcome::AgentBusy {
                    active_task_id: busy.id,
                });
            }

            let candidate_id = state
                .tasks
                .values()
                .find(|t| {
                    t.status == TaskStatus::Pending
                        && !skip.contains(&t.id)
                        && (t.owner.is_none()
                            || owner_matches_session(t, &owner, owner_sid.as_deref()))
                        && t.blocked_by.iter().all(|b| {
                            state
                                .tasks
                                .get(b)
                                .is_none_or(|up| up.status == TaskStatus::Completed)
                        })
                })
                .map(|t| t.id);

            let Some(id) = candidate_id else {
                return Ok(ClaimNextOutcome::NoneReady);
            };
            let now = Utc::now().to_rfc3339();
            let t = state.tasks.get_mut(&id).expect("found above");
            t.status = TaskStatus::InProgress;
            t.owner = Some(owner);
            t.owner_session_id = owner_sid;
            t.updated_at = now;
            let claimed = t.clone();
            Self::save_unlocked(&root, &board_path, &state)?;
            Ok(ClaimNextOutcome::Claimed(Box::new(claimed)))
        })
        .await
    }

    /// Release all non-completed tasks owned by `(owner, owner_session_id)` back to `Pending`.
    pub async fn release_owner_tasks(
        &self,
        owner: &str,
        owner_session_id: Option<&str>,
    ) -> anyhow::Result<Vec<u64>> {
        let owner = validate_slug(owner)?.to_string();
        let owner_sid = owner_session_id.map(String::from);
        let root = self.root.clone();
        let board_path = self.board_path();
        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            let now = Utc::now().to_rfc3339();
            let mut released = Vec::new();
            for t in state.tasks.values_mut() {
                if t.status != TaskStatus::Completed
                    && owner_matches_session(t, &owner, owner_sid.as_deref())
                {
                    t.status = TaskStatus::Pending;
                    t.owner = None;
                    t.owner_session_id = None;
                    t.updated_at = now.clone();
                    released.push(t.id);
                }
            }
            if !released.is_empty() {
                Self::save_unlocked(&root, &board_path, &state)?;
            }
            Ok(released)
        })
        .await
    }

    /// Reclaim `InProgress` tasks whose `owner_session_id` is no longer alive (e.g., after `SIGKILL`).
    /// Returns `(task_id, old_owner, dead_session_id)` for each reclaimed task.
    pub async fn reclaim_dead_owner_tasks<F>(
        &self,
        mut is_session_alive: F,
    ) -> anyhow::Result<Vec<(u64, String, String)>>
    where
        F: FnMut(&str) -> bool + Send + 'static,
    {
        let root = self.root.clone();
        let board_path = self.board_path();
        with_locked_blocking(root.clone(), self.lock_path(), move || {
            let mut state = Self::load_unlocked(&root, &board_path)?;
            let now = Utc::now().to_rfc3339();
            let mut reclaimed = Vec::new();
            for t in state.tasks.values_mut() {
                if t.status == TaskStatus::InProgress
                    && let Some(ref sid) = t.owner_session_id
                    && !is_session_alive(sid)
                {
                    let old_owner = t.owner.take().unwrap_or_else(|| "unknown".into());
                    let dead_sid = sid.clone();
                    t.owner_session_id = None;
                    t.status = TaskStatus::Pending;
                    t.updated_at = now.clone();
                    reclaimed.push((t.id, old_owner, dead_sid));
                }
            }
            if !reclaimed.is_empty() {
                Self::save_unlocked(&root, &board_path, &state)?;
            }
            Ok(reclaimed)
        })
        .await
    }

    pub async fn format_human(&self) -> anyhow::Result<String> {
        let state = self.load().await?;
        let mut out = format!(
            "Task Board `{}` ({} task(s))\n",
            self.scope,
            state.tasks.len()
        );
        if state.tasks.is_empty() {
            out.push_str("  (empty)\n");
            return Ok(out);
        }
        for t in state.tasks.values() {
            let owner = t.owner.as_deref().unwrap_or("-");
            let unresolved: Vec<String> = t
                .blocked_by
                .iter()
                .filter(|b| {
                    state
                        .tasks
                        .get(b)
                        .is_some_and(|u| u.status != TaskStatus::Completed)
                })
                .map(|b| format!("#{b}"))
                .collect();
            let block_note = if unresolved.is_empty() {
                String::new()
            } else {
                format!(" blocked_by=[{}]", unresolved.join(","))
            };
            out.push_str(&format!(
                "  #{:<3} [{:<11}] owner={:<16} {}{}\n",
                t.id,
                t.status.as_str(),
                owner,
                t.subject,
                block_note
            ));
        }
        Ok(out)
    }
}

/// 3-color DFS detecting any directed cycle across `blocks` edges (`u -> v` means `u` blocks `v`).
fn detect_task_cycle(tasks: &BTreeMap<u64, TaskItem>) -> Option<String> {
    let mut state: BTreeMap<u64, u8> = BTreeMap::new();
    let mut stack: Vec<u64> = Vec::new();

    fn dfs(
        node: u64,
        tasks: &BTreeMap<u64, TaskItem>,
        state: &mut BTreeMap<u64, u8>,
        stack: &mut Vec<u64>,
    ) -> Option<String> {
        state.insert(node, 1);
        stack.push(node);
        if let Some(item) = tasks.get(&node) {
            for &next in &item.blocks {
                match state.get(&next).copied().unwrap_or(0) {
                    0 => {
                        if let Some(c) = dfs(next, tasks, state, stack) {
                            return Some(c);
                        }
                    }
                    1 => {
                        if let Some(pos) = stack.iter().position(|&n| n == next) {
                            let mut parts: Vec<String> =
                                stack[pos..].iter().map(|n| format!("#{n}")).collect();
                            parts.push(format!("#{next}"));
                            return Some(parts.join(" -> "));
                        }
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(node, 2);
        None
    }

    for &id in tasks.keys() {
        if state.get(&id).copied().unwrap_or(0) == 0
            && let Some(c) = dfs(id, tasks, &mut state, &mut stack)
        {
            return Some(c);
        }
    }
    None
}

// ============================================================================
// Shared File-Backed Mailbox + In-Process Wakeup (`~/.better/teams/<team>/inboxes/`)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MailboxKind {
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
    },
    IdleNotification {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        completed_task_id: Option<u64>,
    },
    ShutdownRequest {
        request_id: String,
        reason: String,
    },
    ShutdownResponse {
        request_id: String,
        approve: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    TaskAssignment {
        task_id: u64,
        subject: String,
    },
}

impl MailboxKind {
    pub fn is_control(&self) -> bool {
        matches!(
            self,
            Self::ShutdownRequest { .. }
                | Self::ShutdownResponse { .. }
                | Self::TaskAssignment { .. }
        )
    }

    pub fn is_shutdown_request(&self) -> bool {
        matches!(self, Self::ShutdownRequest { .. })
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Text { .. } => "text",
            Self::IdleNotification { .. } => "idle_notification",
            Self::ShutdownRequest { .. } => "shutdown_request",
            Self::ShutdownResponse { .. } => "shutdown_response",
            Self::TaskAssignment { .. } => "task_assignment",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailboxMessage {
    pub id: String,
    pub from: String,
    pub to: String,
    pub ts_ms: u64,
    pub read: bool,
    pub kind: MailboxKind,
}

fn inbox_notify_for(inbox_path: &Path) -> Arc<Notify> {
    static NOTIFIES: OnceLock<StdMutex<HashMap<PathBuf, Weak<Notify>>>> = OnceLock::new();
    let key = canonicalize_existing_prefix(inbox_path);
    let map = NOTIFIES.get_or_init(|| StdMutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|_, v| v.strong_count() > 0);
    if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    let fresh = Arc::new(Notify::new());
    guard.insert(key, Arc::downgrade(&fresh));
    fresh
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// File-backed team mailbox rooted at `<better_home>/teams/<team>/inboxes/`.
/// Combines OS-locked JSON persistence with an in-process `tokio::sync::Notify` wakeup path.
#[derive(Debug, Clone)]
pub struct Mailbox {
    root: PathBuf,
    inboxes_dir: PathBuf,
    team: String,
}

impl Mailbox {
    pub fn open(better_home: &Path, team: &str) -> anyhow::Result<Self> {
        let clean = validate_slug(team)?;
        Ok(Self {
            root: better_home.to_path_buf(),
            inboxes_dir: better_home.join("teams").join(clean).join("inboxes"),
            team: clean.to_string(),
        })
    }

    pub fn team(&self) -> &str {
        &self.team
    }

    pub fn inbox_path(&self, agent: &str) -> anyhow::Result<PathBuf> {
        let clean = validate_slug(agent)?;
        Ok(self.inboxes_dir.join(format!("{clean}.json")))
    }

    fn lock_path(&self, agent: &str) -> anyhow::Result<PathBuf> {
        let clean = validate_slug(agent)?;
        Ok(self.inboxes_dir.join(format!("{clean}.lock")))
    }

    fn load_unlocked(root: &Path, path: &Path) -> anyhow::Result<Vec<MailboxMessage>> {
        match read_file_under_root(root, path)? {
            Some(raw) => Ok(serde_json::from_str(&raw).context("corrupt mailbox JSON")?),
            None => Ok(Vec::new()),
        }
    }

    fn save_unlocked(root: &Path, path: &Path, msgs: &mut Vec<MailboxMessage>) -> anyhow::Result<()> {
        let bytes = compact_and_serialize(msgs)?;
        write_atomic_under_root(root, path, &bytes)
    }

    pub async fn send(
        &self,
        from: &str,
        to: &str,
        kind: MailboxKind,
    ) -> anyhow::Result<MailboxMessage> {
        let from = validate_slug(from)?;
        let to = validate_slug(to)?;
        let msg = MailboxMessage {
            id: Uuid::new_v4().to_string(),
            from: from.to_string(),
            to: to.to_string(),
            ts_ms: now_ms(),
            read: false,
            kind,
        };
        let encoded_len = serde_json::to_vec(&msg)?.len();
        if encoded_len > MAX_MAILBOX_TEXT_BYTES {
            bail!(
                "mailbox message exceeds {} byte limit (got {} bytes)",
                MAX_MAILBOX_TEXT_BYTES,
                encoded_len
            );
        }

        let inbox = self.inbox_path(to)?;
        let lock = self.lock_path(to)?;
        let root = self.root.clone();
        let inbox_bg = inbox.clone();
        let msg_bg = msg.clone();
        with_locked_blocking(root.clone(), lock, move || {
            let mut msgs = Self::load_unlocked(&root, &inbox_bg)?;
            msgs.push(msg_bg);
            Self::save_unlocked(&root, &inbox_bg, &mut msgs)
        })
        .await?;

        inbox_notify_for(&inbox).notify_waiters();
        Ok(msg)
    }

    /// Broadcast an arbitrary `MailboxKind` to every unique valid recipient except `from`.
    /// Validates ALL recipient slugs upfront so invalid input never leaves a partial broadcast.
    pub async fn broadcast_kind(
        &self,
        from: &str,
        recipients: &[String],
        kind: MailboxKind,
    ) -> anyhow::Result<Vec<MailboxMessage>> {
        let from = validate_slug(from)?;
        let mut validated = Vec::with_capacity(recipients.len());
        let mut seen = BTreeSet::new();
        for to in recipients {
            let slug = validate_slug(to)?;
            if slug != from && seen.insert(slug) {
                validated.push(slug.to_string());
            }
        }
        let mut sent = Vec::with_capacity(validated.len());
        for to in validated {
            sent.push(self.send(from, &to, kind.clone()).await?);
        }
        Ok(sent)
    }

    pub async fn list_all(&self, agent: &str) -> anyhow::Result<Vec<MailboxMessage>> {
        let inbox = self.inbox_path(agent)?;
        let lock = self.lock_path(agent)?;
        let root = self.root.clone();
        with_locked_blocking(root.clone(), lock, move || Self::load_unlocked(&root, &inbox)).await
    }

    pub async fn peek_unread(&self, agent: &str) -> anyhow::Result<Vec<MailboxMessage>> {
        let all = self.list_all(agent).await?;
        Ok(prioritize_unread(
            all.into_iter().filter(|m| !m.read).collect(),
        ))
    }

    /// Atomically read all unread messages for `agent`, mark them read on disk, and return them
    /// ordered with unread `ShutdownRequest`s first (preventing starvation by peer chatter).
    pub async fn take_unread(&self, agent: &str) -> anyhow::Result<Vec<MailboxMessage>> {
        let inbox = self.inbox_path(agent)?;
        let lock = self.lock_path(agent)?;
        let root = self.root.clone();
        with_locked_blocking(root.clone(), lock, move || {
            let mut msgs = Self::load_unlocked(&root, &inbox)?;
            let mut taken = Vec::new();
            for m in &mut msgs {
                if !m.read {
                    m.read = true;
                    taken.push(m.clone());
                }
            }
            if !taken.is_empty() {
                Self::save_unlocked(&root, &inbox, &mut msgs)?;
            }
            Ok(prioritize_unread(taken))
        })
        .await
    }

    /// Single-shot bounded wait for unread messages for `agent`.
    /// Registers and enables `Notify` before checking disk (preventing lost wakeups), then waits
    /// up to `timeout` (or `cancel`) and returns `Ok(Some(unread))` if messages arrived or
    /// `Ok(None)` when `timeout` or `cancel` triggered with no unread messages.
    pub async fn wait_for_unread_once(
        &self,
        agent: &str,
        timeout: Duration,
        cancel: CancellationToken,
    ) -> anyhow::Result<Option<Vec<MailboxMessage>>> {
        if cancel.is_cancelled() {
            return Ok(None);
        }
        let inbox = self.inbox_path(agent)?;
        let notify = inbox_notify_for(&inbox);
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let unread = self.take_unread(agent).await?;
        if !unread.is_empty() {
            return Ok(Some(unread));
        }

        tokio::select! {
            biased;
            _ = cancel.cancelled() => Ok(None),
            _ = notified => {
                let unread = self.take_unread(agent).await?;
                Ok((!unread.is_empty()).then_some(unread))
            }
            _ = tokio::time::sleep(timeout) => {
                let unread = self.take_unread(agent).await?;
                Ok((!unread.is_empty()).then_some(unread))
            }
        }
    }
}

fn prioritize_unread(mut msgs: Vec<MailboxMessage>) -> Vec<MailboxMessage> {
    msgs.sort_by(|a, b| {
        let rank = |m: &MailboxMessage| -> u8 {
            if m.kind.is_shutdown_request() {
                0
            } else if m.kind.is_control() {
                1
            } else {
                2
            }
        };
        rank(a)
            .cmp(&rank(b))
            .then_with(|| a.ts_ms.cmp(&b.ts_ms))
            .then_with(|| a.id.cmp(&b.id))
    });
    msgs
}

/// Single-pass `O(N)` priority-preserving compaction + serialization bounded by
/// `MAX_MAILBOX_MESSAGES` and `MAX_MAILBOX_FILE_BYTES`.
/// Never evicts unread control messages (`ShutdownRequest`, `ShutdownResponse`, `TaskAssignment`).
fn compact_and_serialize(msgs: &mut Vec<MailboxMessage>) -> anyhow::Result<Vec<u8>> {
    let mut encoded: Vec<Vec<u8>> = Vec::with_capacity(msgs.len());
    let mut total_payload_bytes: usize = 0;
    for m in msgs.iter() {
        let bytes = serde_json::to_vec(m)?;
        total_payload_bytes += bytes.len();
        encoded.push(bytes);
    }

    let array_len = |count: usize, payload: usize| -> usize {
        if count == 0 {
            2
        } else {
            2 + payload + (count - 1)
        }
    };

    let mut drop_flags = vec![false; msgs.len()];
    let mut remaining_count = msgs.len();
    let mut remaining_payload = total_payload_bytes;

    // Pass 1: drop oldest read messages first.
    if remaining_count > MAX_MAILBOX_MESSAGES
        || array_len(remaining_count, remaining_payload) > MAX_MAILBOX_FILE_BYTES
    {
        for (i, m) in msgs.iter().enumerate() {
            if remaining_count <= MAX_MAILBOX_MESSAGES
                && array_len(remaining_count, remaining_payload) <= MAX_MAILBOX_FILE_BYTES
            {
                break;
            }
            if m.read {
                drop_flags[i] = true;
                remaining_count -= 1;
                remaining_payload -= encoded[i].len();
            }
        }
    }

    // Pass 2: drop oldest unread non-control messages; NEVER drop unread control messages.
    if remaining_count > MAX_MAILBOX_MESSAGES
        || array_len(remaining_count, remaining_payload) > MAX_MAILBOX_FILE_BYTES
    {
        for (i, m) in msgs.iter().enumerate() {
            if remaining_count <= MAX_MAILBOX_MESSAGES
                && array_len(remaining_count, remaining_payload) <= MAX_MAILBOX_FILE_BYTES
            {
                break;
            }
            if !drop_flags[i] && !m.read && !m.kind.is_control() {
                drop_flags[i] = true;
                remaining_count -= 1;
                remaining_payload -= encoded[i].len();
            }
        }
    }

    let mut out = Vec::with_capacity(array_len(remaining_count, remaining_payload));
    out.push(b'[');
    let mut first = true;
    let mut kept = Vec::with_capacity(remaining_count);
    for ((m, bytes), dropped) in msgs.drain(..).zip(encoded).zip(drop_flags) {
        if !dropped {
            if !first {
                out.push(b',');
            }
            first = false;
            out.extend_from_slice(&bytes);
            kept.push(m);
        }
    }
    out.push(b']');
    *msgs = kept;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn validate_slug_enforces_strict_lowercase_and_rejects_traversal_and_reserved() {
        assert!(validate_slug("agent-1").is_ok());
        assert!(validate_slug("researcher_01").is_ok());
        assert!(validate_slug("").is_err());
        assert!(validate_slug("Alice").is_err());
        assert!(validate_slug("../auth").is_err());
        assert!(validate_slug("a/b").is_err());
        assert!(validate_slug("-leading").is_err());
        assert!(validate_slug("con").is_err());
        assert!(validate_slug("nul").is_err());
        assert!(validate_slug(&"a".repeat(49)).is_err());
    }

    #[tokio::test]
    async fn task_board_handles_dag_cycles_concurrent_claims_delete_invariants_and_reclaim() {
        let tmp = tempdir().unwrap();
        let board = TaskBoard::open(tmp.path(), "alpha").unwrap();

        let t1 = board.create_task("Design API", "Draft types", &[]).await.unwrap();
        let t2 = board
            .create_task("Implement API", "Write code", &[t1.id])
            .await
            .unwrap();
        let t3 = board
            .create_task("Write tests", "Add tests", &[t2.id])
            .await
            .unwrap();

        // Cycle t3 -> t1 must be rejected without corrupting state.
        assert!(
            board
                .update_task(
                    t3.id,
                    TaskPatch {
                        add_blocks: vec![t1.id],
                        ..Default::default()
                    }
                )
                .await
                .is_err()
        );

        // Cannot set InProgress without an owner.
        assert!(
            board
                .update_task(
                    t1.id,
                    TaskPatch {
                        status: Some(TaskStatus::InProgress),
                        ..Default::default()
                    }
                )
                .await
                .is_err()
        );

        // Claiming blocked t2 fails with Blocked([t1.id]).
        assert_eq!(
            board.claim_task(t2.id, "worker-1", Some("sess-1"), true).await.unwrap(),
            ClaimOutcome::Blocked {
                unresolved_blockers: vec![t1.id]
            }
        );

        // 8 concurrent workers racing to claim t1: strictly 1 succeeds!
        let mut set = tokio::task::JoinSet::new();
        for i in 0..8 {
            let b = board.clone();
            let owner = format!("worker-{i}");
            set.spawn(async move {
                b.claim_task(t1.id, &owner, Some("sess-live"), true)
                    .await
                    .unwrap()
            });
        }
        let mut wins = 0;
        let mut winner = String::new();
        while let Some(res) = set.join_next().await {
            if let ClaimOutcome::Claimed(item) = res.unwrap() {
                wins += 1;
                winner = item.owner.unwrap();
            }
        }
        assert_eq!(wins, 1);

        // Different session with same owner slug cannot hijack an active InProgress task.
        assert!(matches!(
            board
                .claim_task(t1.id, &winner, Some("sess-other"), false)
                .await
                .unwrap(),
            ClaimOutcome::AlreadyClaimed { .. }
        ));

        // Complete t1 -> unlocks t2 for `claim_next_available`.
        board
            .update_task(
                t1.id,
                TaskPatch {
                    status: Some(TaskStatus::Completed),
                    result: Some("done".into()),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let ClaimNextOutcome::Claimed(next) = board
            .claim_next_available_filtered(
                &winner,
                Some("sess-dead"),
                true,
                &std::collections::HashSet::new(),
            )
            .await
            .unwrap()
        else {
            panic!("t2 should now be claimable");
        };
        assert_eq!(next.id, t2.id);

        // Dead session reclaim resets t2 back to Pending.
        let reclaimed = board
            .reclaim_dead_owner_tasks(|sid| sid == "sess-live")
            .await
            .unwrap();
        assert_eq!(reclaimed.len(), 1);
        assert_eq!(reclaimed[0].0, t2.id);
        let t2_after = board.get_task(t2.id).await.unwrap().unwrap();
        assert_eq!(t2_after.status, TaskStatus::Pending);
        assert!(t2_after.owner.is_none());

        // Deleting t2 cleans up dangling edges in t1.blocks and t3.blocked_by, and preserves next_id!
        assert!(board.delete_task(t2.id).await.unwrap());
        let t3_after = board.get_task(t3.id).await.unwrap().unwrap();
        assert!(t3_after.blocked_by.is_empty());
        let t4 = board.create_task("New task", "", &[]).await.unwrap();
        assert_eq!(t4.id, 4);
    }

    #[tokio::test]
    async fn mailbox_wakes_across_canonical_paths_broadcasts_caps_control_and_compacts_linearly() {
        let tmp = tempdir().unwrap();
        let mb_raw = Mailbox::open(tmp.path(), "alpha").unwrap();
        let canon_home = fs::canonicalize(tmp.path()).unwrap();
        let mb_canon = Mailbox::open(&canon_home, "alpha").unwrap();

        // Waiter uses raw path (e.g. /var/folders on macOS), sender uses canonical path (/private/var).
        let cancel = CancellationToken::new();
        let mb_wait = mb_raw.clone();
        let waiter = tokio::spawn(async move {
            mb_wait
                .wait_for_unread_once("worker-1", Duration::from_secs(10), cancel)
                .await
                .unwrap()
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        mb_canon
            .send(
                "lead",
                "worker-1",
                MailboxKind::Text {
                    text: "hello".into(),
                    summary: None,
                },
            )
            .await
            .unwrap();
        let batch = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("should wake immediately via canonicalized Notify key")
            .unwrap()
            .unwrap();
        assert_eq!(batch.len(), 1);

        // Broadcast rejects invalid recipient upfront without partial delivery.
        assert!(
            mb_raw
                .broadcast_kind(
                    "lead",
                    &["worker-1".into(), "../bad".into()],
                    MailboxKind::Text {
                        text: "nope".into(),
                        summary: None,
                    },
                )
                .await
                .is_err()
        );
        assert!(mb_raw.peek_unread("worker-1").await.unwrap().is_empty());

        // Valid broadcast skips sender and deduplicates recipients.
        let sent = mb_raw
            .broadcast_kind(
                "lead",
                &[
                    "lead".into(),
                    "worker-1".into(),
                    "worker-1".into(),
                    "worker-2".into(),
                ],
                MailboxKind::Text {
                    text: "sync up".into(),
                    summary: Some("sync".into()),
                },
            )
            .await
            .unwrap();
        assert_eq!(sent.len(), 2);

        // Oversized control message (ShutdownRequest) is rejected cleanly.
        assert!(
            mb_raw
                .send(
                    "lead",
                    "worker-1",
                    MailboxKind::ShutdownRequest {
                        request_id: "r1".into(),
                        reason: "z".repeat(MAX_MAILBOX_TEXT_BYTES + 100),
                    },
                )
                .await
                .is_err()
        );

        // Unread ShutdownRequest is prioritized ahead of regular unread chatter.
        mb_raw
            .send(
                "lead",
                "worker-1",
                MailboxKind::ShutdownRequest {
                    request_id: "req-1".into(),
                    reason: "done".into(),
                },
            )
            .await
            .unwrap();
        let ordered = mb_raw.take_unread("worker-1").await.unwrap();
        assert_eq!(ordered.len(), 2);
        assert!(ordered[0].kind.is_shutdown_request());

        // Compaction under > 512 KiB drops regular messages but NEVER drops unread ShutdownRequest.
        mb_raw
            .send(
                "lead",
                "worker-3",
                MailboxKind::ShutdownRequest {
                    request_id: "sacred-1".into(),
                    reason: "must survive".into(),
                },
            )
            .await
            .unwrap();
        let big = "x".repeat(40 * 1024);
        for _ in 0..16 {
            mb_raw
                .send(
                    "peer",
                    "worker-3",
                    MailboxKind::Text {
                        text: big.clone(),
                        summary: None,
                    },
                )
                .await
                .unwrap();
        }
        let surviving = mb_raw.list_all("worker-3").await.unwrap();
        assert!(surviving.iter().any(|m| {
            matches!(
                &m.kind,
                MailboxKind::ShutdownRequest { request_id, .. } if request_id == "sacred-1"
            )
        }));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn storage_rejects_symlinks_under_root_and_allows_symlinked_parent_above_root() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir().unwrap();
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();

        // 1. Symlink inside `better_home` (`teams -> outside`) MUST be rejected.
        let home = tmp.path().join("home");
        fs::create_dir_all(&home).unwrap();
        symlink(&outside, home.join("teams")).unwrap();

        let board = TaskBoard::open(&home, "alpha").unwrap();
        assert!(board.create_task("evil", "", &[]).await.is_err());

        let mb = Mailbox::open(&home, "alpha").unwrap();
        assert!(
            mb.send(
                "lead",
                "worker-1",
                MailboxKind::Text {
                    text: "hi".into(),
                    summary: None,
                },
            )
            .await
            .is_err()
        );

        // 2. Legitimate OS/home symlink strictly ABOVE `better_home` (like Fedora `/home -> /var/home`) works!
        let real_parent = tmp.path().join("real_parent");
        fs::create_dir_all(real_parent.join("better_home")).unwrap();
        let sym_parent = tmp.path().join("sym_parent");
        symlink(&real_parent, &sym_parent).unwrap();
        let board_ok = TaskBoard::open(&sym_parent.join("better_home"), "beta").unwrap();
        assert_eq!(board_ok.create_task("ok", "", &[]).await.unwrap().id, 1);
    }
}
