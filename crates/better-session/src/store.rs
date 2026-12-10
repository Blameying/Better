use better_core::SessionConfig;
use better_harness::{HarnessTree, SurfaceSpec};
use better_protocol::{
    ForkOrigin, TrajectoryEvent, TrajectoryRecord, encode_trajectory_record,
};
use better_providers::ProviderKind;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use uuid::Uuid;

use crate::mcp::McpServerConfig;

/// Global user configuration stored in `~/.better/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UserSettings {
    pub model: String,
    pub provider: ProviderKind,
    pub api_base: String,
    pub api_key_env: String,
    pub reasoning_effort: Option<String>,
    pub bash_timeout_s: u64,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub compaction_enabled: bool,
    pub ui_config_path: Option<PathBuf>,
    pub trusted_dirs: Vec<PathBuf>,
    pub mcp_servers: HashMap<String, McpServerConfig>,
}

impl Default for UserSettings {
    fn default() -> Self {
        Self {
            model: "deepseek-flash".to_string(),
            provider: ProviderKind::OpenAiChat,
            api_base: ProviderKind::OpenAiChat.default_api_base().to_string(),
            api_key_env: ProviderKind::OpenAiChat.default_api_key_env().to_string(),
            reasoning_effort: None,
            bash_timeout_s: 120,
            max_turns: Some(1000),
            max_cost_usd: None,
            compaction_enabled: false,
            ui_config_path: None,
            trusted_dirs: Vec::new(),
            mcp_servers: HashMap::new(),
        }
    }
}

/// Metadata saved in `<session>/session.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInfo {
    pub id: String,
    pub workdir: PathBuf,
    pub created_at: String,
    #[serde(default)]
    pub updated_at: Option<String>,
    pub interactive: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<ForkOrigin>,
}

/// Options controlling independent-session forking (`SessionStore::fork_session`).
#[derive(Debug, Clone, Default)]
pub struct ForkSessionOptions {
    /// Target trajectory event sequence number; `None` forks from the latest safe checkpoint.
    pub target_seq: Option<u64>,
    /// Optional explicit display name for the forked session.
    pub display_name: Option<String>,
    /// Optional model override for the forked session.
    pub model_override: Option<String>,
    /// Optional working directory override (never modifies files on disk).
    pub workdir_override: Option<PathBuf>,
    /// Optional interactive flag override (defaults to source session's setting).
    pub interactive: Option<bool>,
}

impl SessionInfo {
    pub fn sort_key(&self) -> &str {
        self.updated_at
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.created_at)
    }

    fn cmp_recency_desc(&self, other: &Self) -> std::cmp::Ordering {
        let a_ts = chrono::DateTime::parse_from_rfc3339(self.sort_key())
            .ok()
            .map(|dt| dt.with_timezone(&Utc));
        let b_ts = chrono::DateTime::parse_from_rfc3339(other.sort_key())
            .ok()
            .map(|dt| dt.with_timezone(&Utc));
        match (b_ts, a_ts) {
            (Some(b), Some(a)) => b.cmp(&a),
            _ => other.sort_key().cmp(self.sort_key()),
        }
        .then_with(|| other.id.cmp(&self.id))
    }
}

/// Advisory cross-process file lock held while a session is executing a turn.
/// Released automatically when dropped.
pub struct SessionLock {
    _file: File,
}

/// Manages `~/.better/` layout: global settings, sessions, trusted folders, and `AGENTS.md` loading.
pub struct SessionStore {
    pub home: PathBuf,
}

impl SessionStore {
    pub fn default_home() -> PathBuf {
        if let Ok(env_home) = std::env::var("BETTER_HOME")
            && !env_home.trim().is_empty() {
                return PathBuf::from(env_home);
            }
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".better")
    }

    pub fn new(home: PathBuf) -> Self {
        Self { home }
    }

    pub fn sessions_dir(&self) -> PathBuf {
        self.home.join("sessions")
    }

    pub fn settings_path(&self) -> PathBuf {
        self.home.join("config.json")
    }

    pub fn ui_config_path(&self, settings: &UserSettings) -> PathBuf {
        settings
            .ui_config_path
            .clone()
            .unwrap_or_else(|| self.home.join("ui.toml"))
    }

    pub fn load_settings(&self) -> anyhow::Result<UserSettings> {
        let p = self.settings_path();
        match fs::symlink_metadata(&p) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    anyhow::bail!("refusing to read symlinked settings file: {}", p.display());
                }
                if !meta.is_file() {
                    anyhow::bail!("settings path is not a regular file: {}", p.display());
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(UserSettings::default());
            }
            Err(err) => return Err(err.into()),
        }
        let txt = fs::read_to_string(&p)?;
        Ok(serde_json::from_str(&txt)?)
    }

    fn lock_settings_file(&self) -> anyhow::Result<File> {
        crate::fs_util::acquire_state_file_lock(&self.settings_path())
    }

    fn save_settings_unlocked(&self, settings: &UserSettings) -> anyhow::Result<()> {
        fs::create_dir_all(&self.home)?;
        let p = self.settings_path();
        let raw = serde_json::to_vec_pretty(settings)?;
        crate::fs_util::write_atomic(&p, &raw, false)?;
        Ok(())
    }

    pub fn save_settings(&self, settings: &UserSettings) -> anyhow::Result<()> {
        let _lock = self.lock_settings_file()?;
        self.save_settings_unlocked(settings)
    }

    /// Atomically load, mutate, and persist `~/.better/config.json` under the global settings lock
    /// so concurrent sessions modifying different fields never overwrite each other.
    pub fn update_settings<F>(&self, mutate: F) -> anyhow::Result<UserSettings>
    where
        F: FnOnce(&mut UserSettings),
    {
        let _lock = self.lock_settings_file()?;
        let mut settings = self.load_settings()?;
        mutate(&mut settings);
        self.save_settings_unlocked(&settings)?;
        Ok(settings)
    }

    pub fn create_session(
        &self,
        workdir: &Path,
        base_cfg: &SessionConfig,
        interactive: bool,
    ) -> anyhow::Result<(SessionInfo, PathBuf)> {
        let id = format!(
            "{}-{}",
            Utc::now().format("%Y%m%d-%H%M%S"),
            &Uuid::new_v4().to_string()[..8]
        );
        let dir = self.sessions_dir().join(&id);
        fs::create_dir_all(&dir)?;

        let now = Utc::now().to_rfc3339();
        let info = SessionInfo {
            id,
            workdir: workdir.canonicalize().unwrap_or_else(|_| workdir.to_path_buf()),
            created_at: now.clone(),
            updated_at: Some(now),
            interactive,
            display_name: None,
            forked_from: None,
        };
        let mut cfg = base_cfg.clone();
        cfg.workdir = info.workdir.clone();
        cfg.interactive = interactive;
        cfg.save_atomic(&dir.join("config.json"))?;

        crate::fs_util::write_atomic(
            &dir.join("session.json"),
            &serde_json::to_vec_pretty(&info)?,
            false,
        )?;
        Ok((info, dir))
    }

    /// Fork an existing session at `opts.target_seq` (or its latest safe trajectory checkpoint
    /// when `None`) into a completely independent new session directory. Never mutates files in
    /// the working directory.
    pub fn fork_session(
        &self,
        source_session_dir: &Path,
        opts: ForkSessionOptions,
    ) -> anyhow::Result<(SessionInfo, PathBuf)> {
        let norm_src = crate::fs_util::normalize_lstat(source_session_dir);
        let src_meta = fs::symlink_metadata(&norm_src).map_err(|e| {
            anyhow::anyhow!(
                "source session directory not accessible ({}): {e}",
                norm_src.display()
            )
        })?;
        if src_meta.file_type().is_symlink() || !src_meta.is_dir() {
            anyhow::bail!(
                "source session path must be a real directory: {}",
                norm_src.display()
            );
        }

        let reconstructed = better_core::reconstruct_state_at(&norm_src, opts.target_seq)?;

        let read_opt_file = |path: &Path| -> anyhow::Result<Option<String>> {
            crate::fs_util::verify_no_symlink_under_root(&norm_src, path)?;
            match fs::symlink_metadata(path) {
                Ok(m) if m.file_type().is_symlink() => {
                    anyhow::bail!("refusing to read symlinked file: {}", path.display())
                }
                Ok(m) if m.is_file() => Ok(Some(fs::read_to_string(path)?)),
                Ok(_) => Ok(None),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(e.into()),
            }
        };

        let src_info: Option<SessionInfo> = read_opt_file(&norm_src.join("session.json"))?
            .and_then(|s| serde_json::from_str(&s).ok());
        let src_meta_json: Option<better_core::meter::SessionMeta> =
            read_opt_file(&norm_src.join(".state/meta.json"))?
                .and_then(|s| serde_json::from_str(&s).ok());
        let src_cfg: SessionConfig = read_opt_file(&norm_src.join("config.json"))?
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let source_session_id = src_info
            .as_ref()
            .map(|i| i.id.clone())
            .or_else(|| src_meta_json.as_ref().map(|m| m.session_id.clone()))
            .unwrap_or_else(|| {
                norm_src
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            });
        let source_display_name = src_meta_json
            .as_ref()
            .and_then(|m| m.display_name.clone())
            .or_else(|| src_info.as_ref().and_then(|i| i.display_name.clone()));

        let fork_display_name = if let Some(raw) = opts.display_name.as_deref() {
            better_core::sanitize_session_name(raw)
        } else {
            let base = source_display_name
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&source_session_id);
            let candidate = if opts.target_seq.is_some() {
                format!("{base} (fork @#{})", reconstructed.target_seq)
            } else {
                format!("{base} (fork)")
            };
            better_core::sanitize_session_name(&candidate)
        };

        let origin = ForkOrigin {
            source_session_id,
            source_event_seq: reconstructed.target_seq,
            source_event_id: reconstructed.target_event_id.clone(),
            source_display_name,
        };

        let workdir_raw = opts
            .workdir_override
            .or_else(|| src_info.as_ref().map(|i| i.workdir.clone()))
            .unwrap_or_else(|| src_cfg.workdir.clone());
        let workdir = workdir_raw.canonicalize().unwrap_or(workdir_raw);
        let interactive = opts
            .interactive
            .or_else(|| src_info.as_ref().map(|i| i.interactive))
            .unwrap_or(src_cfg.interactive);

        let mut cfg = src_cfg;
        cfg.workdir = workdir.clone();
        cfg.interactive = interactive;
        if let Some(ref active_provider) = reconstructed.active_provider
            && let Some(kind) = ProviderKind::parse(active_provider)
        {
            if kind != cfg.provider {
                cfg.provider = kind;
                cfg.api_base = reconstructed
                    .active_api_base
                    .clone()
                    .unwrap_or_else(|| kind.default_api_base().to_string());
                cfg.api_key_env = reconstructed
                    .active_api_key_env
                    .clone()
                    .unwrap_or_else(|| kind.default_api_key_env().to_string());
            } else {
                if let Some(ref base) = reconstructed.active_api_base {
                    cfg.api_base = base.clone();
                }
                if let Some(ref env_name) = reconstructed.active_api_key_env {
                    cfg.api_key_env = env_name.clone();
                }
            }
        }
        if let Some(ref active_model) = reconstructed.active_model {
            cfg.model = active_model.clone();
        }
        let prev_model_before_override = cfg.model.clone();
        let applied_model_override = opts.model_override.filter(|m| !m.trim().is_empty());
        if let Some(ref model_override) = applied_model_override {
            cfg.model = model_override.clone();
        }

        let id = format!(
            "{}-{}",
            Utc::now().format("%Y%m%d-%H%M%S"),
            &Uuid::new_v4().to_string()[..8]
        );
        let new_dir = self.sessions_dir().join(&id);

        let write_result = (|| -> anyhow::Result<SessionInfo> {
            fs::create_dir_all(new_dir.join(".state"))?;
            fs::create_dir_all(new_dir.join("log/outputs"))?;

            // Copy frozen harness snapshot if present (rejecting symlinks), and record its actual
            // digest so forks survive historical `--harness` overrides without digest drift.
            let mut copied_harness_digest: Option<String> = None;
            let src_harness = norm_src.join("harness");
            crate::fs_util::verify_no_symlink_under_root(&norm_src, &src_harness)?;
            if let Ok(hm) = fs::symlink_metadata(&src_harness) {
                if hm.file_type().is_symlink() {
                    anyhow::bail!(
                        "refusing to copy symlinked harness directory: {}",
                        src_harness.display()
                    );
                }
                if hm.is_dir() {
                    let spec = SurfaceSpec::default();
                    let tree = HarnessTree::load_from_dir(&src_harness, &spec)?;
                    copied_harness_digest = Some(tree.digest());
                    tree.write_to_dir(&new_dir.join("harness"), &spec)?;
                }
            } else if let Some(legacy_prompt) = read_opt_file(&norm_src.join("prompt.md"))? {
                crate::fs_util::write_atomic(
                    &new_dir.join("prompt.md"),
                    legacy_prompt.as_bytes(),
                    false,
                )?;
            }

            cfg.save_atomic(&new_dir.join("config.json"))?;

            // Materialize transcript.json & .state/transcript.last_good.json.
            let mut tx_bytes =
                serde_json::to_vec_pretty(&serde_json::json!({ "items": reconstructed.transcript_items }))?;
            tx_bytes.push(b'\n');
            crate::fs_util::write_atomic(&new_dir.join("transcript.json"), &tx_bytes, false)?;
            crate::fs_util::write_atomic(
                &new_dir.join(".state/transcript.last_good.json"),
                &tx_bytes,
                false,
            )?;
            let mut hasher = Sha256::new();
            hasher.update(&tx_bytes);
            let tx_sha = format!("{:x}", hasher.finalize());

            let mut meta = reconstructed.into_forked_meta(
                id.clone(),
                fork_display_name.clone(),
                origin.clone(),
            );
            meta.transcript_sha = tx_sha;
            meta.harness_digest = copied_harness_digest;
            meta.harness_source = src_meta_json.and_then(|m| m.harness_source);
            crate::fs_util::write_atomic(
                &new_dir.join(".state/meta.json"),
                &serde_json::to_vec_pretty(&meta)?,
                false,
            )?;

            // Copy only blobs referenced by the forked trajectory prefix.
            if !reconstructed.referenced_blobs.is_empty() {
                let src_blobs = norm_src.join("log/blobs");
                crate::fs_util::verify_no_symlink_under_root(&norm_src, &src_blobs)?;
                let dst_blobs = new_dir.join("log/blobs");
                fs::create_dir_all(&dst_blobs)?;
                for blob in &reconstructed.referenced_blobs {
                    let src_blob = src_blobs.join(format!("{}.json", blob.sha256));
                    crate::fs_util::verify_no_symlink_under_root(&norm_src, &src_blob)?;
                    let bm = fs::symlink_metadata(&src_blob)?;
                    if bm.file_type().is_symlink() || !bm.is_file() {
                        anyhow::bail!(
                            "refusing to copy invalid trajectory blob: {}",
                            src_blob.display()
                        );
                    }
                    let raw = fs::read(&src_blob)?;
                    crate::fs_util::write_atomic(
                        &dst_blobs.join(format!("{}.json", blob.sha256)),
                        &raw,
                        false,
                    )?;
                }
            }

            // Write prefix trajectory records + SessionForked boundary marker (+ ModelSwitched
            // when a model override was requested so chained forks keep the overridden model).
            let mut journal_buf = String::new();
            for rec in &reconstructed.prefix_records {
                journal_buf.push_str(&encode_trajectory_record(rec)?);
                journal_buf.push('\n');
            }
            let next_seq = reconstructed.target_seq.saturating_add(1);
            let fork_marker = TrajectoryRecord::new(
                next_seq,
                better_core::meter::now_ms(),
                reconstructed.turn,
                "lead",
                None,
                None,
                TrajectoryEvent::SessionForked {
                    origin: origin.clone(),
                },
            );
            journal_buf.push_str(&encode_trajectory_record(&fork_marker)?);
            journal_buf.push('\n');
            if let Some(ref model_override) = applied_model_override
                && model_override != &prev_model_before_override
            {
                let switch_rec = TrajectoryRecord::new(
                    next_seq.saturating_add(1),
                    better_core::meter::now_ms(),
                    reconstructed.turn,
                    "lead",
                    None,
                    None,
                    TrajectoryEvent::ModelSwitched {
                        from_model: prev_model_before_override,
                        from_provider: cfg.provider.as_str().to_string(),
                        to_model: model_override.clone(),
                        to_provider: cfg.provider.as_str().to_string(),
                        to_api_base: Some(cfg.api_base.clone()),
                        to_api_key_env: Some(cfg.api_key_env.clone()),
                    },
                );
                journal_buf.push_str(&encode_trajectory_record(&switch_rec)?);
                journal_buf.push('\n');
            }
            crate::fs_util::write_atomic(
                &new_dir.join("log/journal.jsonl"),
                journal_buf.as_bytes(),
                false,
            )?;

            let now = Utc::now().to_rfc3339();
            let info = SessionInfo {
                id: id.clone(),
                workdir,
                created_at: now.clone(),
                updated_at: Some(now),
                interactive,
                display_name: fork_display_name,
                forked_from: Some(origin),
            };
            crate::fs_util::write_atomic(
                &new_dir.join("session.json"),
                &serde_json::to_vec_pretty(&info)?,
                false,
            )?;
            Ok(info)
        })();

        match write_result {
            Ok(info) => Ok((info, new_dir)),
            Err(err) => {
                let _ = fs::remove_dir_all(&new_dir);
                Err(err)
            }
        }
    }

    pub fn touch_session(&self, session_dir: &Path) -> anyhow::Result<()> {
        match fs::symlink_metadata(session_dir) {
            Ok(meta) if meta.file_type().is_symlink() => {
                anyhow::bail!(
                    "refusing to touch symlinked session directory: {}",
                    session_dir.display()
                );
            }
            Ok(meta) if !meta.is_dir() => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
            Ok(_) => {}
        }
        let meta = session_dir.join("session.json");
        match fs::symlink_metadata(&meta) {
            Ok(m) if m.file_type().is_symlink() => {
                anyhow::bail!("refusing to touch symlinked session metadata: {}", meta.display());
            }
            Ok(m) if !m.is_file() => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
            Ok(_) => {}
        }
        let _lock = crate::fs_util::acquire_state_file_lock(&meta)?;
        match fs::symlink_metadata(&meta) {
            Ok(m) if m.file_type().is_symlink() => {
                anyhow::bail!("refusing to touch symlinked session metadata: {}", meta.display());
            }
            Ok(m) if !m.is_file() => return Ok(()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err.into()),
            Ok(_) => {}
        }
        let txt = fs::read_to_string(&meta)?;
        let mut info: SessionInfo = serde_json::from_str(&txt)?;
        info.updated_at = Some(Utc::now().to_rfc3339());
        crate::fs_util::write_atomic(&meta, &serde_json::to_vec_pretty(&info)?, false)?;
        Ok(())
    }

    pub fn latest_session_for(&self, workdir: &Path) -> Option<(SessionInfo, PathBuf)> {
        let canon = workdir.canonicalize().unwrap_or_else(|_| workdir.to_path_buf());
        self.list_sessions().into_iter().find(|(info, _)| {
            info.workdir
                .canonicalize()
                .unwrap_or_else(|_| info.workdir.clone())
                == canon
        })
    }

    pub fn find_session(&self, id_or_prefix: &str) -> Option<(SessionInfo, PathBuf)> {
        let q = id_or_prefix.trim();
        if q.is_empty() {
            return None;
        }
        let sessions = self.list_sessions();
        sessions
            .iter()
            .find(|(info, _)| info.id == q)
            .or_else(|| {
                sessions
                    .iter()
                    .find(|(info, _)| info.display_name.as_deref() == Some(q))
            })
            .or_else(|| sessions.iter().find(|(info, _)| info.id.starts_with(q)))
            .cloned()
    }

    pub fn list_sessions(&self) -> Vec<(SessionInfo, PathBuf)> {
        const MAX_SESSION_JSON_BYTES: u64 = 256 * 1024;
        let root = self.sessions_dir();
        let Ok(root_meta) = fs::symlink_metadata(&root) else {
            return Vec::new();
        };
        if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
            return Vec::new();
        }
        let Ok(entries) = fs::read_dir(&root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let dir = entry.path();
            let meta = dir.join("session.json");
            let Ok(meta_stat) = fs::symlink_metadata(&meta) else {
                continue;
            };
            if meta_stat.file_type().is_symlink()
                || !meta_stat.is_file()
                || meta_stat.len() > MAX_SESSION_JSON_BYTES
            {
                continue;
            }
            if let Ok(txt) = fs::read_to_string(meta)
                && let Ok(info) = serde_json::from_str::<SessionInfo>(&txt)
            {
                out.push((info, dir));
            }
        }
        out.sort_by(|a, b| a.0.cmp_recency_desc(&b.0));
        out
    }

    pub fn lock_session(&self, session_dir: &Path) -> anyhow::Result<SessionLock> {
        let state_dir = session_dir.join(".state");
        fs::create_dir_all(&state_dir)?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(state_dir.join("session.lock"))?;
        file.try_lock().map_err(|_| {
            anyhow::anyhow!(
                "session {} is already locked by another process",
                session_dir.display()
            )
        })?;
        Ok(SessionLock { _file: file })
    }

    pub fn is_trusted(&self, settings: &UserSettings, workdir: &Path) -> bool {
        let canon = workdir.canonicalize().unwrap_or_else(|_| workdir.to_path_buf());
        settings.trusted_dirs.iter().any(|t| {
            let tc = t.canonicalize().unwrap_or_else(|_| t.clone());
            canon.starts_with(&tc)
        })
    }

    pub fn trust_dir(&self, workdir: &Path) -> anyhow::Result<()> {
        let _lock = self.lock_settings_file()?;
        let mut settings = self.load_settings()?;
        let canon = workdir.canonicalize().unwrap_or_else(|_| workdir.to_path_buf());
        if !settings.trusted_dirs.contains(&canon) {
            settings.trusted_dirs.push(canon);
            self.save_settings_unlocked(&settings)?;
        }
        Ok(())
    }

    /// Build the optional environment/project context block prepended to the first message:
    /// working directory, OS, configured MCP server names (no schemas!), and `AGENTS.md` / `CLAUDE.md`
    /// if the directory is explicitly trusted.
    pub fn build_first_message_context(
        &self,
        settings: &UserSettings,
        workdir: &Path,
    ) -> String {
        let mut parts = Vec::new();
        parts.push(format!(
            "[environment]\nworkdir: {}\nos: {} ({})",
            workdir.display(),
            std::env::consts::OS,
            std::env::consts::ARCH
        ));

        if !settings.mcp_servers.is_empty() {
            let mut names: Vec<&String> = settings.mcp_servers.keys().collect();
            names.sort();
            let list = names
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            parts.push(format!(
                "[mcp]\nConfigured MCP servers: {list}\nUse `better mcp tools <server>` to inspect schemas on demand, and `better mcp call <server> <tool> '<json>'` to invoke a tool."
            ));
        }

        if let Some(proj) = self.build_project_instructions_context(settings, workdir) {
            parts.push(proj);
        }

        parts.join("\n\n")
    }

    /// Return ONLY the trusted project instructions block (`AGENTS.md` / `CLAUDE.md`) for
    /// incremental injection after `/trust` on an already-started or resumed session.
    /// Bounded to avoid bloating the initial context on repositories with very large docs.
    pub fn build_project_instructions_context(
        &self,
        settings: &UserSettings,
        workdir: &Path,
    ) -> Option<String> {
        const MAX_PROJECT_INSTRUCTIONS_CHARS: usize = 16_384;
        if !self.is_trusted(settings, workdir) {
            return None;
        }
        for candidate in ["AGENTS.md", "CLAUDE.md"] {
            let p = workdir.join(candidate);
            if p.is_file()
                && let Ok(content) = fs::read_to_string(&p)
            {
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    let body = if trimmed.chars().count() > MAX_PROJECT_INSTRUCTIONS_CHARS {
                        better_core::bash::truncate_middle(
                            trimmed,
                            MAX_PROJECT_INSTRUCTIONS_CHARS,
                            Some(&p.display().to_string()),
                        )
                    } else {
                        trimmed.to_string()
                    };
                    return Some(format!(
                        "[project instructions: {candidate}]\n{body}\n[/project instructions]"
                    ));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn find_session_rejects_empty_and_prioritizes_exact_id_and_display_name() {
        let dir = TempDir::new().unwrap();
        let store = SessionStore::new(dir.path().to_path_buf());
        let wd = dir.path().join("repo");
        fs::create_dir_all(&wd).unwrap();

        let (mut s1, d1) = store
            .create_session(&wd, &SessionConfig::default(), true)
            .unwrap();
        s1.display_name = Some("2026".to_string());
        fs::write(d1.join("session.json"), serde_json::to_vec_pretty(&s1).unwrap()).unwrap();

        let (s2, _d2) = store
            .create_session(&wd, &SessionConfig::default(), true)
            .unwrap();

        assert!(store.find_session("").is_none());
        assert!(store.find_session("   ").is_none());
        // Exact display_name "2026" must win over ID prefix "2026..." on newer session s2.
        assert_eq!(store.find_session("2026").unwrap().0.id, s1.id);
        assert_eq!(store.find_session(&s2.id).unwrap().0.id, s2.id);
        assert_eq!(store.find_session(&s2.id[..12]).unwrap().0.id, s2.id);
    }

    #[test]
    fn touch_session_skips_missing_metadata_without_creating_lockfile() {
        let dir = TempDir::new().unwrap();
        let store = SessionStore::new(dir.path().to_path_buf());
        let empty_sess = dir.path().join("empty_session");
        fs::create_dir_all(&empty_sess).unwrap();

        store.touch_session(&empty_sess).unwrap();
        assert!(
            !empty_sess.join(".session.json.lock").exists(),
            "touch_session must not create a stray lockfile when session.json is absent"
        );
    }

    #[test]
    fn fork_session_creates_independent_session_copies_referenced_blobs_and_preserves_workdir() {
        let dir = TempDir::new().unwrap();
        let store = SessionStore::new(dir.path().join("home"));
        let wd = dir.path().join("repo");
        fs::create_dir_all(&wd).unwrap();
        fs::write(wd.join("keep.txt"), "untouched").unwrap();

        let (src_info, src_dir) = store
            .create_session(&wd, &SessionConfig::default(), true)
            .unwrap();
        fs::create_dir_all(src_dir.join(".state")).unwrap();
        fs::create_dir_all(src_dir.join("log")).unwrap();
        let mut tw = better_core::TrajectoryWriter::open(&src_dir.join("log"), "lead");
        tw.append(
            0,
            None,
            None,
            TrajectoryEvent::SessionStarted {
                session_id: src_info.id.clone(),
                workdir: wd.display().to_string(),
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                api_base: Some("https://api.deepseek.com/v1".into()),
                api_key_env: Some("DEEPSEEK_API_KEY".into()),
                harness_digest: None,
                forked_from: None,
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::UserInput {
                text: "turn 1".into(),
                images: 0,
                delta: tw.make_append(vec![serde_json::json!({"role": "user", "content": "turn 1"})]),
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::ModelCallFinished {
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                status: "completed".into(),
                start_ts_ms: 10,
                end_ts_ms: 20,
                duration_ms: 10,
                usage: better_protocol::TrajectoryUsage {
                    input_tokens: 100,
                    cached_tokens: 0,
                    cache_write_tokens: 0,
                    output_tokens: 25,
                    reasoning_tokens: 0,
                },
                cost_usd: Some(0.001),
                reply_text: "reply 1".into(),
                reasoning_preview: None,
                tool_call_count: 0,
                tool_call_ids: Vec::new(),
                delta: tw.make_append(vec![serde_json::json!({"role": "assistant", "content": "reply 1"})]),
            },
        );
        let big = "z".repeat(better_core::BLOB_INLINE_THRESHOLD_BYTES + 256);
        let big_delta = tw.make_append(vec![serde_json::json!({"role": "user", "content": big})]);
        assert!(big_delta.blob_ref().is_some());
        tw.append(
            2,
            None,
            None,
            TrajectoryEvent::UserInput {
                text: "turn 2 big".into(),
                images: 0,
                delta: big_delta,
            },
        );

        // 1. Fork at historical seq #3 (before the oversized turn 2 blob).
        let (fork_mid, fork_mid_dir) = store
            .fork_session(
                &src_dir,
                ForkSessionOptions {
                    target_seq: Some(3),
                    display_name: Some("Branch Mid".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_ne!(fork_mid.id, src_info.id);
        assert_eq!(fork_mid.display_name.as_deref(), Some("Branch Mid"));
        assert_eq!(fork_mid.forked_from.as_ref().unwrap().source_session_id, src_info.id);
        assert_eq!(fork_mid.forked_from.as_ref().unwrap().source_event_seq, 3);
        let mid_tx: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(fork_mid_dir.join("transcript.json")).unwrap())
                .unwrap();
        assert_eq!(mid_tx["items"].as_array().unwrap().len(), 2);
        assert!(!fork_mid_dir.join("log/blobs").exists());

        // 2. Fork at latest checkpoint (seq #4, includes blob) and verify blob was copied cleanly.
        let (fork_tip, fork_tip_dir) = store
            .fork_session(&src_dir, ForkSessionOptions::default())
            .unwrap();
        assert_eq!(fork_tip.forked_from.as_ref().unwrap().source_event_seq, 4);
        let tip_reconstructed = better_core::reconstruct_state_at(&fork_tip_dir, None).unwrap();
        assert_eq!(tip_reconstructed.transcript_items.len(), 3);
        assert_eq!(tip_reconstructed.target_seq, 5); // 4 prefix records + 1 SessionForked marker
        assert_eq!(fs::read_to_string(wd.join("keep.txt")).unwrap(), "untouched");
    }

    #[test]
    fn fork_session_restores_pre_switch_provider_endpoints_and_preserves_chained_model_override() {
        let dir = TempDir::new().unwrap();
        let store = SessionStore::new(dir.path().join("home"));
        let wd = dir.path().join("repo");
        fs::create_dir_all(&wd).unwrap();

        let cfg = SessionConfig {
            provider: ProviderKind::Anthropic,
            model: "claude-sonnet-4-6".into(),
            api_base: "https://api.anthropic.com".into(),
            api_key_env: "ANTHROPIC_API_KEY".into(),
            ..SessionConfig::default()
        };
        let (src_info, src_dir) = store.create_session(&wd, &cfg, true).unwrap();
        fs::create_dir_all(src_dir.join(".state")).unwrap();
        fs::create_dir_all(src_dir.join("log")).unwrap();

        let mut tw = better_core::TrajectoryWriter::open(&src_dir.join("log"), "lead");
        tw.append(
            0,
            None,
            None,
            TrajectoryEvent::SessionStarted {
                session_id: src_info.id.clone(),
                workdir: wd.display().to_string(),
                model: "gpt-4.1".into(),
                provider: "openai-responses".into(),
                api_base: Some("https://custom.openai.local/v1".into()),
                api_key_env: Some("CUSTOM_OPENAI_KEY".into()),
                harness_digest: None,
                forked_from: None,
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::UserInput {
                text: "before switch".into(),
                images: 0,
                delta: tw.make_append(vec![serde_json::json!({"role": "user", "content": "before switch"})]),
            },
        );
        tw.append(
            1,
            None,
            None,
            TrajectoryEvent::ModelSwitched {
                from_model: "gpt-4.1".into(),
                from_provider: "openai-responses".into(),
                to_model: "claude-sonnet-4-6".into(),
                to_provider: "anthropic".into(),
                to_api_base: Some("https://api.anthropic.com".into()),
                to_api_key_env: Some("ANTHROPIC_API_KEY".into()),
            },
        );

        // Fork at seq #2 (before switching to Anthropic): must restore OpenAI Responses endpoint + env.
        let (_f1, f1_dir) = store
            .fork_session(
                &src_dir,
                ForkSessionOptions {
                    target_seq: Some(2),
                    model_override: Some("gpt-4.1-mini".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        let f1_cfg: SessionConfig =
            serde_json::from_str(&fs::read_to_string(f1_dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(f1_cfg.provider, ProviderKind::OpenAiResponses);
        assert_eq!(f1_cfg.model, "gpt-4.1-mini");
        assert_eq!(f1_cfg.api_base, "https://custom.openai.local/v1");
        assert_eq!(f1_cfg.api_key_env, "CUSTOM_OPENAI_KEY");

        // Chained fork before any new model call must preserve `gpt-4.1-mini` override.
        let (_f2, f2_dir) = store
            .fork_session(&f1_dir, ForkSessionOptions::default())
            .unwrap();
        let f2_cfg: SessionConfig =
            serde_json::from_str(&fs::read_to_string(f2_dir.join("config.json")).unwrap()).unwrap();
        assert_eq!(f2_cfg.model, "gpt-4.1-mini");
        assert_eq!(f2_cfg.api_base, "https://custom.openai.local/v1");
    }
}
