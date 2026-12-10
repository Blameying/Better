use better_providers::ProviderKind;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Optional auto-compaction settings (OFF by default, matching FreeHand's philosophy).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CompactionConfig {
    pub enabled: bool,
    pub reserve_tokens: u64,
    pub keep_recent_tokens: u64,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            reserve_tokens: 16_384,
            keep_recent_tokens: 20_000,
        }
    }
}

/// Environment inheritance policy for spawned bash subprocesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellEnvInherit {
    All,
    Core,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ShellEnvPolicy {
    pub inherit: ShellEnvInherit,
    pub ignore_default_excludes: bool,
    pub exclude: Vec<String>,
    pub include_only: Vec<String>,
    pub set: HashMap<String, String>,
}

impl Default for ShellEnvPolicy {
    fn default() -> Self {
        Self {
            inherit: ShellEnvInherit::All,
            ignore_default_excludes: false,
            exclude: Vec::new(),
            include_only: Vec::new(),
            set: HashMap::new(),
        }
    }
}

/// Custom per-token pricing override (USD per token).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenPrice {
    pub input: f64,
    pub cached_input: f64,
    #[serde(default)]
    pub cache_write: Option<f64>,
    pub output: f64,
    #[serde(default)]
    pub long_above: Option<u64>,
    #[serde(default)]
    pub long_input: Option<f64>,
    #[serde(default)]
    pub long_cached_input: Option<f64>,
    #[serde(default)]
    pub long_output: Option<f64>,
}

/// Runtime configuration stored per session in `config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SessionConfig {
    pub model: String,
    pub provider: ProviderKind,
    pub api_base: String,
    pub api_key_env: String,
    pub stream: bool,
    pub prompt_cache_key: bool,
    pub reasoning_effort: Option<String>,
    pub max_output_tokens: Option<u64>,
    pub parallel_tool_calls: bool,
    pub keep_reasoning_items: bool,
    pub workdir: PathBuf,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub status_line: bool,
    pub max_turns: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub context_window: Option<u64>,
    pub pricing_per_token: Option<TokenPrice>,
    pub compaction: CompactionConfig,
    pub shell_env_policy: ShellEnvPolicy,
    pub request_max_retries: u32,
    pub request_extra: Option<HashMap<String, Value>>,
    pub interactive: bool,
    /// Enable asynchronous model-generated session display names for interactive root sessions.
    pub auto_title: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub harness_dir: Option<PathBuf>,
    /// Runtime-only override for Better's user home (`~/.better`), used for hermetic tests and evolution runs.
    #[serde(skip)]
    pub better_home_override: Option<PathBuf>,
    /// Runtime-only subagent nesting depth (0 = root session). Exported to bash subprocesses as
    /// `BETTER_AGENT_DEPTH` so nested CLI invocations cannot bypass recursion limits.
    #[serde(skip)]
    pub agent_depth: u8,
    /// Runtime-only canonical session identifier supplied by `SessionStore` when opening a fresh
    /// session so `session.json`, `.state/meta.json`, `EventBus`, `TeamRuntime`, and `IpcServer`
    /// all share a single session ID.
    #[serde(skip)]
    pub session_id_override: Option<String>,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            model: "deepseek-flash".to_string(),
            provider: ProviderKind::OpenAiChat,
            api_base: ProviderKind::OpenAiChat.default_api_base().to_string(),
            api_key_env: ProviderKind::OpenAiChat.default_api_key_env().to_string(),
            stream: true,
            prompt_cache_key: true,
            reasoning_effort: None,
            max_output_tokens: None,
            parallel_tool_calls: true,
            keep_reasoning_items: true,
            workdir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            bash_timeout_s: 120,
            tool_output_max_chars: 40_000,
            status_line: true,
            max_turns: Some(1000),
            max_cost_usd: None,
            context_window: None,
            pricing_per_token: None,
            compaction: CompactionConfig::default(),
            shell_env_policy: ShellEnvPolicy::default(),
            request_max_retries: 4,
            request_extra: None,
            interactive: false,
            auto_title: true,
            harness_dir: None,
            better_home_override: None,
            agent_depth: 0,
            session_id_override: None,
        }
    }
}

impl SessionConfig {
    pub fn load_or_write(path: &Path, fallback: &SessionConfig) -> anyhow::Result<Self> {
        if path.is_file() {
            let text = std::fs::read_to_string(path)?;
            let mut cfg: Self = serde_json::from_str(&text)?;
            cfg.better_home_override = fallback.better_home_override.clone();
            cfg.agent_depth = fallback.agent_depth;
            cfg.session_id_override = fallback.session_id_override.clone();
            return Ok(cfg);
        }
        fallback.save_atomic(path)?;
        Ok(fallback.clone())
    }

    pub fn save_atomic(&self, path: &Path) -> anyhow::Result<()> {
        let raw = serde_json::to_vec_pretty(self)?;
        crate::write_atomic_bytes(path, &raw)
    }

    /// Filter environment variables for spawned `bash` commands (preventing accidental
    /// credential leaks while keeping core shell utilities working).
    pub fn build_subprocess_env(&self, session_dir: &Path) -> HashMap<String, String> {
        const DEFAULT_EXCLUDES: &[&str] = &[
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "MOONSHOT_API_KEY",
            "DASHSCOPE_API_KEY",
            "ZAI_API_KEY",
            "ZHIPU_API_KEY",
            "MINIMAX_API_KEY",
            "XAI_API_KEY",
            "GROQ_API_KEY",
            "MISTRAL_API_KEY",
        ];
        const CORE_VARS: &[&str] = &[
            "PATH", "HOME", "USER", "SHELL", "TERM", "LANG", "LC_ALL", "TMPDIR", "PWD",
        ];

        let policy = &self.shell_env_policy;
        let mut env: HashMap<String, String> = match policy.inherit {
            ShellEnvInherit::All => std::env::vars().collect(),
            ShellEnvInherit::Core => std::env::vars()
                .filter(|(k, _)| CORE_VARS.contains(&k.as_str()))
                .collect(),
            ShellEnvInherit::None => HashMap::new(),
        };

        if !policy.include_only.is_empty() {
            env.retain(|k, _| policy.include_only.iter().any(|p| p == k));
        }

        if !policy.ignore_default_excludes {
            for secret in DEFAULT_EXCLUDES {
                env.remove(*secret);
            }
            if !self.api_key_env.is_empty() {
                env.remove(&self.api_key_env);
            }
        }

        for ex in &policy.exclude {
            env.remove(ex);
        }

        for (k, v) in &policy.set {
            env.insert(k.clone(), v.clone());
        }

        let abs_session_dir = if session_dir.is_absolute() {
            session_dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(session_dir))
                .unwrap_or_else(|_| session_dir.to_path_buf())
        };

        env.insert(
            "BETTER_SESSION".to_string(),
            abs_session_dir.display().to_string(),
        );
        let inherited_depth = env
            .get("BETTER_AGENT_DEPTH")
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let effective_depth = inherited_depth.max(self.agent_depth);
        if effective_depth > 0 {
            env.insert(
                "BETTER_AGENT_DEPTH".to_string(),
                effective_depth.to_string(),
            );
        }

        let harness_dir = abs_session_dir.join("harness");
        let valid_harness_dir = std::fs::symlink_metadata(&harness_dir)
            .map(|m| !m.file_type().is_symlink() && m.is_dir())
            .unwrap_or(false);

        if valid_harness_dir {
            env.insert(
                "BETTER_HARNESS_DIR".to_string(),
                harness_dir.display().to_string(),
            );
            let scripts_dir = harness_dir.join("scripts");
            let valid_scripts_dir = std::fs::symlink_metadata(&scripts_dir)
                .map(|m| !m.file_type().is_symlink() && m.is_dir())
                .unwrap_or(false);
            if valid_scripts_dir {
                let mut paths = vec![scripts_dir];
                if let Some(existing) = env.get("PATH") {
                    paths.extend(std::env::split_paths(existing));
                }
                if let Ok(joined) = std::env::join_paths(paths)
                    && let Ok(joined_str) = joined.into_string()
                {
                    env.insert("PATH".to_string(), joined_str);
                }
            }
        } else {
            env.remove("BETTER_HARNESS_DIR");
        }
        env
    }
}
