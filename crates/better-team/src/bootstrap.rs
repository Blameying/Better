//! Shared session bootstrap pipeline used by both `better-cli` (REPL / headless / stdio-protocol)
//! and `better-tui` (initial session + spawned workspace tabs).
//!
//! Centralizes harness pre-validation, `--session-dir` symlink rejection and existing-session
//! detection, `SessionLock` acquisition with cleanup-on-error rollback, `AgentEngine` opening,
//! provider/credential sync and `ResumeOverrides` overlay, cumulative `CostBudget` seeding,
//! `SecretRedactor` construction, `TeamRuntime` + autonomy stores/tools wiring, and `IpcServer`.

use anyhow::{Result, anyhow, bail};
use better_core::tools::CostBudget;
use better_core::{
    AgentEngine, AgentHandle, SessionConfig, extract_replay_messages, usd_to_micro,
};
use better_harness::{SurfaceSpec, ValidationOptions, resolve_harness};
use better_protocol::{EventEnvelope, ReplayMessage};
use better_providers::{ProviderKind, SharedProviderFactory, default_shared_provider_factory};
use better_session::{
    AuthStore, CronStore, GoalStore, SecretRedactor, SessionLock, SessionStore, SkillCatalog,
    Snapshots, UserSettings, build_autonomy_tools,
};
use secrecy::ExposeSecret;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::broadcast;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::attention::SessionAttentionCoordinator;
use crate::ipc::{IpcClient, IpcServer, IpcServerConfig};
use crate::runtime::{DEFAULT_MAX_DEPTH, IpcDelivery, TeamRuntime, TeamRuntimeConfig};
use crate::storage::derive_team_slug;
use crate::supervisor::{SessionHandle, SessionHandleConfig, spawn_session_supervisor};
use crate::tools::build_team_tools;

/// Explicit CLI overrides forwarded onto resumed sessions so flags such as `-c -m ...`,
/// `-c --provider ...`, `-c --max-cost ...`, or `-c --max-turns ...` are honored consistently
/// in both CLI and TUI.
#[derive(Debug, Clone, Default)]
pub struct ResumeOverrides {
    pub provider: Option<ProviderKind>,
    pub model: Option<String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
    pub reasoning_effort: Option<String>,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
}

impl ResumeOverrides {
    fn has_model_override(&self) -> bool {
        self.provider.is_some()
            || self.model.is_some()
            || self.api_base.is_some()
            || self.api_key_env.is_some()
            || self.reasoning_effort.is_some()
    }
}

/// How the bootstrapper should locate or open the target session directory.
#[derive(Debug, Clone)]
pub enum SessionOpenMode {
    /// Resolve via `--session-dir` / `--session` / `--continue` or create a new session in `store`.
    Resolve {
        continue_last: bool,
        session_id: Option<String>,
        session_dir: Option<PathBuf>,
    },
}

/// Parameters for booting a full Better session runtime (`AgentEngine` + `TeamRuntime` + optional
/// autonomy stores + optional `IpcServer`).
pub struct SessionBootRequest<'a> {
    pub store: &'a SessionStore,
    pub auth: &'a AuthStore,
    pub settings: &'a UserSettings,
    pub base_cfg: SessionConfig,
    pub workdir: PathBuf,
    pub interactive: bool,
    /// Open `GoalStore` & `CronStore` and register autonomy tools (when `inherited_depth == 0`).
    pub enable_autonomy: bool,
    pub open_mode: SessionOpenMode,
    pub explicit_team: Option<String>,
    pub ipc_auto_wake: bool,
    pub inherited_depth: u8,
    pub resume_overrides: ResumeOverrides,
    /// Optional provider factory override (defaults to `default_shared_provider_factory()`).
    pub provider_factory: Option<SharedProviderFactory>,
    /// Optional shared `IpcClient` to reuse across multiple live sessions (e.g. TUI).
    pub ipc_client: Option<Arc<IpcClient>>,
    /// Optional explicit initial display name (e.g. from TUI New Session modal); persisted and
    /// locked against automatic model renaming.
    pub initial_display_name: Option<String>,
    /// Whether to start a local `IpcServer` (disable in unit tests that do not need sockets).
    pub start_ipc: bool,
}

/// Fully configured, locked, unspawned session runtime returned by [`boot_session_runtime`].
pub struct BootedSession {
    pub engine: AgentEngine,
    pub team_runtime: Arc<TeamRuntime>,
    pub attention: Arc<SessionAttentionCoordinator>,
    pub ipc_server: Option<IpcServer>,
    pub ipc_client: Arc<IpcClient>,
    pub redactor: SecretRedactor,
    pub ipc_warn: Option<String>,
    pub lock: SessionLock,
    pub goal_store: Option<Arc<GoalStore>>,
    pub cron_store: Option<Arc<CronStore>>,
    pub snapshots: Arc<Snapshots>,
    pub skill_catalog: Arc<SkillCatalog>,
    pub store_home: PathBuf,
    pub session_id: String,
    pub display_name: String,
    pub session_dir: PathBuf,
    pub workdir: PathBuf,
    pub model: String,
    pub provider: String,
    pub api_key_env: String,
    pub team_slug: String,
    pub resumed: bool,
    pub first_ctx: Option<String>,
    pub replay_messages: Vec<ReplayMessage>,
}

/// Spawned session engine handles paired with the remaining runtime resources.
pub struct SpawnedSession {
    pub session: SessionHandle,
    pub handle: AgentHandle,
    pub worker: JoinHandle<()>,
    pub lead_rx: broadcast::Receiver<EventEnvelope>,
    pub team_runtime: Arc<TeamRuntime>,
    pub attention: Arc<SessionAttentionCoordinator>,
    pub ipc_server: Option<IpcServer>,
    pub ipc_warn: Option<String>,
    pub lock: SessionLock,
    pub goal_store: Option<Arc<GoalStore>>,
    pub cron_store: Option<Arc<CronStore>>,
    pub snapshots: Arc<Snapshots>,
    pub skill_catalog: Arc<SkillCatalog>,
    pub session_id: String,
    pub display_name: String,
    pub session_dir: PathBuf,
    pub workdir: PathBuf,
    pub model: String,
    pub provider: String,
    pub api_key_env: String,
    pub team_slug: String,
    pub resumed: bool,
    pub first_ctx: Option<String>,
    pub replay_messages: Vec<ReplayMessage>,
}

struct CancelOnDrop(CancellationToken);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct AbortOnDrop(tokio::task::AbortHandle);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

impl BootedSession {
    /// Subscribe to the engine's event bus, spawn the `AgentEngine` actor task and its unified
    /// `SessionSupervisor` (driving `/goal`, `/loop`, model sync, and attention reconciliation),
    /// and attach its `AgentHandle` to `team_runtime` and `ipc_server`.
    pub fn spawn(self) -> SpawnedSession {
        let lead_rx = self.engine.bus.subscribe();
        let (handle, engine_worker) = self.engine.spawn();
        self.team_runtime.attach_parent_handle(handle.clone());
        let ipc_updater = self.ipc_server.as_ref().map(|srv| {
            srv.attach_parent_handle(handle.clone());
            srv.peer_updater()
        });
        let session = SessionHandle::new(SessionHandleConfig {
            agent: handle.clone(),
            team_runtime: Arc::clone(&self.team_runtime),
            attention: Arc::clone(&self.attention),
            goal_store: self.goal_store.clone(),
            cron_store: self.cron_store.clone(),
            snapshots: Arc::clone(&self.snapshots),
            skill_catalog: Arc::clone(&self.skill_catalog),
            store_home: self.store_home,
            session_dir: self.session_dir.clone(),
            workdir: self.workdir.clone(),
            ipc_client: self.ipc_client,
            redactor: self.redactor,
        });
        let supervisor_cancel = CancellationToken::new();
        let supervisor =
            spawn_session_supervisor(session.clone(), ipc_updater, supervisor_cancel.clone());
        let worker = tokio::spawn(async move {
            let _cancel_guard = CancelOnDrop(supervisor_cancel);
            let _engine_abort = AbortOnDrop(engine_worker.abort_handle());
            let _supervisor_abort = AbortOnDrop(supervisor.abort_handle());
            let _ = engine_worker.await;
            drop(_cancel_guard);
            let _ = supervisor.await;
        });
        SpawnedSession {
            session,
            handle,
            worker,
            lead_rx,
            team_runtime: self.team_runtime,
            attention: self.attention,
            ipc_server: self.ipc_server,
            ipc_warn: self.ipc_warn,
            lock: self.lock,
            goal_store: self.goal_store,
            cron_store: self.cron_store,
            snapshots: self.snapshots,
            skill_catalog: self.skill_catalog,
            session_id: self.session_id,
            display_name: self.display_name,
            session_dir: self.session_dir,
            workdir: self.workdir,
            model: self.model,
            provider: self.provider,
            api_key_env: self.api_key_env,
            team_slug: self.team_slug,
            resumed: self.resumed,
            first_ctx: self.first_ctx,
            replay_messages: self.replay_messages,
        }
    }
}

/// Collect secret values (>= 8 bytes, deduplicated) for the specified API key env variable names
/// from `AuthStore` / process environment so `SecretRedactor` scrubs custom key env vars too.
pub fn collect_extra_secrets(auth: &AuthStore, key_envs: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for env_name in key_envs {
        let trimmed = env_name.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(sec) = auth.resolve_key(trimmed) {
            let val = sec.expose_secret();
            if val.len() >= 8 && !out.iter().any(|s| s == val) {
                out.push(val.to_string());
            }
        }
    }
    out
}

/// Detect whether `dir` already contains persisted Better session artifacts.
fn is_existing_session_dir(dir: &Path) -> bool {
    dir.join(".state/meta.json").is_file()
        || dir.join("transcript.json").is_file()
        || dir.join("config.json").is_file()
}

/// Boot a Better session runtime (new or resumed) with identical validation, locking, rollback,
/// resume-override, cost-budget, team-runtime, autonomy-store, and IPC semantics across CLI and TUI.
pub async fn boot_session_runtime(req: SessionBootRequest<'_>) -> Result<BootedSession> {
    let SessionBootRequest {
        store,
        auth,
        settings,
        mut base_cfg,
        workdir,
        interactive,
        enable_autonomy,
        open_mode,
        explicit_team,
        ipc_auto_wake,
        inherited_depth,
        resume_overrides,
        provider_factory,
        ipc_client,
        initial_display_name,
        start_ipc,
    } = req;

    base_cfg.workdir = workdir.clone();
    base_cfg.interactive = interactive;
    base_cfg.agent_depth = inherited_depth;

    let (session_dir, resumed, created_by_store, canonical_session_id) = match open_mode {
        SessionOpenMode::Resolve {
            continue_last,
            session_id,
            session_dir,
        } => {
            // Pre-validate explicit `--harness` (or new-session harness) before creating a fresh
            // session directory so a failed run never leaves an orphaned session behind.
            let explicit_existing = session_dir
                .as_deref()
                .is_some_and(is_existing_session_dir);
            if base_cfg.harness_dir.is_some()
                || (session_id.is_none() && !continue_last && !explicit_existing)
            {
                resolve_harness(
                    base_cfg.harness_dir.as_deref(),
                    &workdir,
                    &store.home,
                    &SurfaceSpec::default(),
                    ValidationOptions::default(),
                )?;
            }

            if let Some(explicit_dir) = session_dir {
                let norm: PathBuf = explicit_dir.components().collect();
                if let Ok(meta) = std::fs::symlink_metadata(&norm)
                    && meta.file_type().is_symlink()
                {
                    bail!(
                        "refusing to use symlink as --session-dir: {}",
                        norm.display()
                    );
                }
                std::fs::create_dir_all(&norm)?;
                let existing_id = std::fs::read_to_string(norm.join("session.json"))
                    .ok()
                    .and_then(|txt| serde_json::from_str::<better_session::SessionInfo>(&txt).ok())
                    .and_then(|info| {
                        crate::ipc::validate_session_id(info.id.trim())
                            .ok()
                            .map(str::to_string)
                    });
                (norm, explicit_existing, false, existing_id)
            } else if let Some(id) = session_id {
                let (info, dir) = store
                    .find_session(&id)
                    .ok_or_else(|| anyhow!("session not found: {id}"))?;
                (dir, true, false, Some(info.id))
            } else if continue_last {
                match store.latest_session_for(&workdir) {
                    Some((info, dir)) => (dir, true, false, Some(info.id)),
                    None => {
                        let (info, dir) = store.create_session(&workdir, &base_cfg, interactive)?;
                        (dir, false, true, Some(info.id))
                    }
                }
            } else {
                let (info, dir) = store.create_session(&workdir, &base_cfg, interactive)?;
                (dir, false, true, Some(info.id))
            }
        }
    };
    base_cfg.session_id_override = canonical_session_id;

    let cleanup_new_dir = |dir: &Path| {
        if created_by_store {
            let _ = std::fs::remove_dir_all(dir);
        }
    };

    let lock = match store.lock_session(&session_dir) {
        Ok(l) => l,
        Err(err) => {
            cleanup_new_dir(&session_dir);
            return Err(err);
        }
    };

    let api_key = auth.resolve_key(&base_cfg.api_key_env);
    let provider_factory = provider_factory.unwrap_or_else(default_shared_provider_factory);
    let initial_provider = provider_factory(base_cfg.provider);

    let mut engine = match AgentEngine::open_with_shared_provider(
        session_dir.clone(),
        base_cfg.clone(),
        api_key,
        None,
        Some(initial_provider),
    ) {
        Ok(eng) => eng
            .with_credential_resolver(Arc::new(auth.clone()))
            .with_initial_display_name(initial_display_name.as_deref()),
        Err(err) => {
            drop(lock);
            cleanup_new_dir(&session_dir);
            return Err(err);
        }
    };

    // Resumed sessions load their persisted `config.json`, which may use a different provider,
    // API key env var, or workdir than global defaults. Sync provider & credentials BEFORE any
    // resume override (`switch_model`) or prompt reload so `image_part_hint()` and wire format
    // always match `engine.cfg`.
    let mut need_prompt_reload = false;
    if engine.cfg.provider != base_cfg.provider {
        engine.provider = provider_factory(engine.cfg.provider);
        need_prompt_reload = true;
    }
    if engine.cfg.api_key_env != base_cfg.api_key_env {
        engine.api_key = auth.resolve_key(&engine.cfg.api_key_env);
    }

    // Overlay explicit CLI overrides on resumed sessions so `-c --max-cost ...`, `-c -m ...`,
    // `-c --provider ...`, or mode switches (`interactive`) are honored consistently.
    if resumed {
        let mut cfg_changed = false;
        if resume_overrides.has_model_override() {
            let next_model = resume_overrides
                .model
                .clone()
                .unwrap_or_else(|| engine.cfg.model.clone());
            if let Err(err) = engine.switch_model(
                next_model,
                resume_overrides.provider,
                resume_overrides.api_base.clone(),
                resume_overrides.api_key_env.clone(),
                None,
                resume_overrides.reasoning_effort.clone(),
            ) {
                drop(engine);
                drop(lock);
                cleanup_new_dir(&session_dir);
                return Err(err);
            }
            if resume_overrides.provider.is_some() {
                engine.provider = provider_factory(engine.cfg.provider);
                need_prompt_reload = true;
            } else {
                need_prompt_reload = false;
            }
        }
        if let Some(mt) = resume_overrides.max_turns {
            engine.cfg.max_turns = Some(mt);
            cfg_changed = true;
        }
        if let Some(mc) = resume_overrides.max_cost_usd {
            engine.cfg.max_cost_usd = Some(mc);
            cfg_changed = true;
        }
        if engine.cfg.interactive != interactive {
            engine.cfg.interactive = interactive;
            cfg_changed = true;
            need_prompt_reload = true;
        }
        if cfg_changed {
            let _ = engine
                .cfg
                .save_atomic(&engine.session_dir.join("config.json"));
        }
    }
    if need_prompt_reload && let Err(err) = engine.load_or_init_prompt() {
        drop(engine);
        drop(lock);
        cleanup_new_dir(&session_dir);
        return Err(err);
    }

    let actual_model = engine.cfg.model.clone();
    let actual_provider = engine.cfg.provider.as_str().to_string();
    let actual_api_key_env = engine.cfg.api_key_env.clone();
    let actual_workdir = engine.cfg.workdir.clone();
    let actual_session_dir = engine.session_dir.clone();
    let session_id = engine.meta.session_id.clone();
    let display_name = engine.display_name();
    let attention = SessionAttentionCoordinator::new(session_id.clone(), engine.bus.clone());
    {
        let att_ack = Arc::clone(&attention);
        engine = engine.with_attention_ack_handler(move |nid| {
            let _ = att_ack.acknowledge(nid);
        });
        let att_view = Arc::clone(&attention);
        engine = engine.with_viewing_latest_handler(move |viewing| {
            let _ = att_view.set_viewing_latest(viewing);
        });
    }

    let team_slug = match derive_team_slug(explicit_team.as_deref(), &session_id) {
        Ok(slug) => slug,
        Err(err) => {
            drop(engine);
            drop(lock);
            cleanup_new_dir(&actual_session_dir);
            return Err(err);
        }
    };

    let budget_root_cancel = CancellationToken::new();
    let shared_budget = engine
        .cfg
        .max_cost_usd
        .filter(|c| c.is_finite() && *c > 0.0)
        .map(|cap| {
            let budget = CostBudget::new(cap, &budget_root_cancel);
            // Seed existing spend on resumed sessions so subagents cannot exceed cumulative cap.
            if engine.meta.cost_known && engine.meta.cost_usd > 0.0 {
                budget.record_actual(usd_to_micro(engine.meta.cost_usd));
            }
            budget
        });
    if let Some(ref budget) = shared_budget {
        engine = engine.with_shared_budget(Arc::clone(budget));
    }

    let harness_snapshot_dir = actual_session_dir.join("harness");
    let parent_harness_snapshot_dir = std::fs::symlink_metadata(&harness_snapshot_dir)
        .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
        .then_some(harness_snapshot_dir);
    let extra_secrets = collect_extra_secrets(auth, &[actual_api_key_env.as_str()]);
    let redactor = SecretRedactor::from_auth_and_env(Some(auth), &extra_secrets);
    let ipc_client_arc =
        ipc_client.unwrap_or_else(|| Arc::new(IpcClient::new(store.home.clone())));
    let ipc_delivery: Arc<dyn IpcDelivery> = ipc_client_arc.clone();

    let team_runtime = match TeamRuntime::new(TeamRuntimeConfig {
        session_id: session_id.clone(),
        team_name: team_slug.clone(),
        task_scope: team_slug.clone(),
        better_home: store.home.clone(),
        parent_workdir: actual_workdir.clone(),
        parent_session_dir: actual_session_dir.clone(),
        parent_cfg: engine.cfg.clone(),
        parent_harness_tree: engine.harness_tree.clone(),
        parent_harness_snapshot_dir,
        provider_factory,
        credentials: Arc::new(auth.clone()),
        parent_bus: engine.bus.clone(),
        shared_budget,
        redactor: redactor.clone(),
        max_depth: DEFAULT_MAX_DEPTH,
        ipc_delivery: Some(ipc_delivery),
    }) {
        Ok(rt) => rt,
        Err(err) => {
            drop(engine);
            drop(lock);
            cleanup_new_dir(&actual_session_dir);
            return Err(err);
        }
    };
    team_runtime.set_project_instructions(
        store.build_project_instructions_context(settings, &actual_workdir),
    );

    let (goal_store, cron_store) = if enable_autonomy && inherited_depth == 0 {
        let durable_allowed = store.is_trusted(settings, &actual_workdir);
        let gs = GoalStore::open_with_redactor(&actual_session_dir, redactor.clone());
        let cs = CronStore::open(&actual_workdir, durable_allowed, redactor.clone());
        (Some(gs), Some(cs))
    } else {
        (None, None)
    };

    let mut session_tools = build_team_tools(
        Arc::clone(&team_runtime),
        inherited_depth,
        DEFAULT_MAX_DEPTH,
    );
    if inherited_depth == 0
        && let (Some(gs), Some(cs)) = (&goal_store, &cron_store)
    {
        session_tools.extend(build_autonomy_tools(Arc::clone(gs), Arc::clone(cs)));
    }
    engine = engine.with_tools(session_tools);

    let (ipc_server, ipc_warn) = if start_ipc {
        match IpcServer::start(IpcServerConfig {
            better_home: store.home.clone(),
            session_id: session_id.clone(),
            display_name: Some(display_name.clone()),
            workdir: actual_workdir.clone(),
            model: actual_model.clone(),
            team: Some(team_slug.clone()),
            session_dir: Some(actual_session_dir.clone()),
            bus: engine.bus.clone(),
            redactor: redactor.clone(),
            auto_wake: ipc_auto_wake,
        })
        .await
        {
            Ok(srv) => (Some(srv), None),
            Err(err) => (None, Some(format!("local IPC server disabled: {err}"))),
        }
    } else {
        (None, None)
    };

    // Build initial turn context for fresh sessions and 0-turn forked sessions whose
    // transcript has no items yet so `[environment]`, `[mcp]`, and `AGENTS.md` are never lost.
    let first_ctx = if !resumed || (engine.meta.forked_from.is_some() && engine.transcript.items.is_empty()) {
        let ctx = store.build_first_message_context(settings, &actual_workdir);
        (!ctx.is_empty()).then_some(ctx)
    } else {
        None
    };

    let replay_messages = if resumed {
        extract_replay_messages(&engine.transcript.items, 20, 4)
    } else {
        Vec::new()
    };
    let snapshots = Arc::new(Snapshots::new(&store.home, &actual_session_dir, &actual_workdir));
    let skill_catalog = Arc::new(SkillCatalog::from_harness_tree(engine.harness_tree.as_ref()));

    // Wire first-message context, idle inbox auto-wake, and pre-turn git `/undo` snapshot capture
    // directly into `AgentEngine` so no frontend has to prepend `first_ctx`, poll `pending_inbox`,
    // or block `ClientCommand::Submit` ingestion on `git add -A`. Single-shot `-p` headless mode
    // (`!interactive && !enable_autonomy`) keeps `auto_wake_inbox = false` so it can batch-wait
    // for all background subagents before synthesizing once.
    let snap_hook = Arc::clone(&snapshots);
    engine = engine
        .with_first_context(first_ctx.clone())
        .with_auto_wake_inbox(interactive || (enable_autonomy && inherited_depth == 0))
        .with_pre_turn_hook(move |turn, cancel| {
            let label = format!("before user turn {turn}");
            match snap_hook.capture_cancellable(turn, &label, &cancel) {
                Ok(Some(rec)) => Some((rec.commit, Some(rec.label))),
                _ => None,
            }
        });

    Ok(BootedSession {
        engine,
        team_runtime,
        attention,
        ipc_server,
        ipc_client: ipc_client_arc,
        redactor,
        ipc_warn,
        lock,
        goal_store,
        cron_store,
        snapshots,
        skill_catalog,
        store_home: store.home.clone(),
        session_id,
        display_name,
        session_dir: actual_session_dir,
        workdir: actual_workdir,
        model: actual_model,
        provider: actual_provider,
        api_key_env: actual_api_key_env,
        team_slug,
        resumed,
        first_ctx,
        replay_messages,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::SecretString;
    use tempfile::tempdir;

    #[tokio::test]
    async fn boot_resumes_config_only_dir_applies_overrides_and_reloads_prompt() {
        let tmp = tempdir().unwrap();
        let home = tmp.path().join("home");
        let workdir = tmp.path().join("repo");
        let sess_dir = tmp.path().join("explicit-sess");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::create_dir_all(&sess_dir).unwrap();

        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        auth.save_key("ANTHROPIC_API_KEY", &SecretString::from("sk-ant-test-key-123456".to_string()))
            .unwrap();
        let settings = store.load_settings().unwrap();

        // Seed a `config.json`-only session directory (no `transcript.json` or `.state/meta.json` yet)
        // saved previously as non-interactive OpenAiChat.
        let saved_cfg = SessionConfig {
            provider: ProviderKind::OpenAiChat,
            model: "deepseek-chat".into(),
            api_base: ProviderKind::OpenAiChat.default_api_base().into(),
            api_key_env: "DEEPSEEK_API_KEY".into(),
            workdir: workdir.clone(),
            better_home_override: Some(home.clone()),
            interactive: false,
            max_turns: Some(2),
            max_cost_usd: Some(0.5),
            ..SessionConfig::default()
        };
        saved_cfg
            .save_atomic(&sess_dir.join("config.json"))
            .unwrap();

        // Resume with cross-provider switch + interactive flip + max_turns/max_cost overrides.
        let booted = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: SessionConfig {
                provider: ProviderKind::OpenAiChat,
                model: "deepseek-chat".into(),
                better_home_override: Some(home.clone()),
                ..SessionConfig::default()
            },
            workdir: workdir.clone(),
            interactive: true,
            enable_autonomy: true,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: Some(sess_dir.clone()),
            },
            explicit_team: Some("boot-test".into()),
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides {
                provider: Some(ProviderKind::Anthropic),
                model: Some("claude-sonnet-4-6".into()),
                api_base: Some(ProviderKind::Anthropic.default_api_base().into()),
                api_key_env: Some("ANTHROPIC_API_KEY".into()),
                reasoning_effort: None,
                max_turns: Some(7),
                max_cost_usd: Some(2.5),
            },
            provider_factory: None,
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await
        .unwrap();

        assert!(booted.resumed, "config.json-only dir must be detected as resumed");
        assert!(booted.first_ctx.is_none());
        assert_eq!(booted.provider, "anthropic");
        assert_eq!(booted.model, "claude-sonnet-4-6");
        assert_eq!(booted.api_key_env, "ANTHROPIC_API_KEY");
        assert_eq!(booted.engine.cfg.provider, ProviderKind::Anthropic);
        assert_eq!(booted.engine.cfg.max_turns, Some(7));
        assert_eq!(booted.engine.cfg.max_cost_usd, Some(2.5));
        assert!(booted.engine.cfg.interactive);
        assert!(booted.goal_store.is_some());
        assert!(booted.cron_store.is_some());
        // System prompt must have been reloaded with both interactive mode and Anthropic image hint.
        assert!(
            booted.engine.prompt.contains("an image block"),
            "expected Anthropic image hint in reloaded prompt"
        );
        assert!(
            !booted.engine.prompt.contains("an image_url part"),
            "stale OpenAI Chat image hint must be cleared after provider switch"
        );

        // Persisted config.json must reflect the overlaid overrides.
        let reloaded_cfg: SessionConfig =
            serde_json::from_str(&std::fs::read_to_string(sess_dir.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(reloaded_cfg.provider, ProviderKind::Anthropic);
        assert_eq!(reloaded_cfg.model, "claude-sonnet-4-6");
        assert_eq!(reloaded_cfg.max_turns, Some(7));
        assert_eq!(reloaded_cfg.max_cost_usd, Some(2.5));
        assert!(reloaded_cfg.interactive);

        drop(booted);

        // Resume again WITHOUT overrides while global default is OpenAiChat:
        // provider and credential sync must match persisted Anthropic config.json.
        let booted2 = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: SessionConfig {
                provider: ProviderKind::OpenAiChat,
                model: "deepseek-chat".into(),
                better_home_override: Some(home.clone()),
                ..SessionConfig::default()
            },
            workdir: workdir.clone(),
            interactive: true,
            enable_autonomy: false,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: Some(sess_dir.clone()),
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: None,
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await
        .unwrap();

        assert_eq!(booted2.engine.provider.kind(), ProviderKind::Anthropic);
        assert!(booted2.engine.api_key.is_some());
        assert!(booted2.goal_store.is_none());
        assert!(booted2.cron_store.is_none());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn boot_rejects_symlink_session_dir_and_rolls_back_failed_new_session() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let home = tmp.path().join("home");
        let workdir = tmp.path().join("repo");
        let real_target = tmp.path().join("real_target");
        let link_dir = tmp.path().join("sess_link");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::create_dir_all(&real_target).unwrap();
        symlink(&real_target, &link_dir).unwrap();

        let store = SessionStore::new(home.clone());
        let auth = AuthStore::new(&home);
        let settings = store.load_settings().unwrap();

        let sym_err = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: SessionConfig {
                better_home_override: Some(home.clone()),
                ..SessionConfig::default()
            },
            workdir: workdir.clone(),
            interactive: true,
            enable_autonomy: false,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: Some(link_dir),
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: None,
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await;
        assert!(sym_err.is_err());

        // Invalid explicit team slug on a newly created session must roll back the new directory.
        let bad_team = boot_session_runtime(SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: SessionConfig {
                better_home_override: Some(home.clone()),
                ..SessionConfig::default()
            },
            workdir,
            interactive: true,
            enable_autonomy: false,
            open_mode: SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            explicit_team: Some("../escape".into()),
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: ResumeOverrides::default(),
            provider_factory: None,
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await;
        assert!(bad_team.is_err());
        assert!(
            store.list_sessions().is_empty(),
            "failed boot must roll back newly created session directory"
        );
    }
}
