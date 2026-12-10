use async_trait::async_trait;
use better_harness::{HookErrorPolicy, HooksConfig, PreBashAction, SurfaceSpec, normalize_rel};
use regex::Regex;
use secrecy::SecretString;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::bash::kill_process_group;

/// Maximum combined output retained from a single hook process (prevents memory/context bloat).
const MAX_HOOK_OUTPUT_BYTES: usize = 16_384;
pub(crate) const MAX_HOOK_FEEDBACK_CHARS: usize = 4_096;
const MAX_HOOK_REPLY_ENV_BYTES: usize = 16_384;

/// Decision returned by a `pre_bash` hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    Allow,
    Block(String),
}

/// Extensible lifecycle hooks around `bash` tool execution.
#[async_trait]
pub trait BashHook: Send + Sync {
    async fn pre_bash(&self, _command: &str) -> HookDecision {
        HookDecision::Allow
    }

    async fn post_bash(&self, _command: &str, _exit_code: Option<i32>, _duration_s: f64) {}
}

/// Default no-op hook implementation.
pub struct NoopHook;

#[async_trait]
impl BashHook for NoopHook {}

/// Resolves API credentials by environment variable name (implemented by `AuthStore` in
/// `better-session` so `/model` switches find keys in both env vars and `~/.better/auth.json`).
pub trait CredentialResolver: Send + Sync {
    fn resolve(&self, env_name: &str) -> Option<SecretString>;

    /// Return which of the requested env names currently have non-empty credentials.
    /// Disk-backed implementations (such as `AuthStore`) override this to read once.
    fn configured_env_names(&self, env_names: &[&str]) -> Vec<String> {
        env_names
            .iter()
            .filter(|name| self.resolve(name).is_some())
            .map(|name| (*name).to_string())
            .collect()
    }
}

/// Default resolver that reads only process environment variables.
pub struct EnvCredentialResolver;

impl CredentialResolver for EnvCredentialResolver {
    fn resolve(&self, env_name: &str) -> Option<SecretString> {
        if env_name.is_empty() {
            return None;
        }
        std::env::var(env_name)
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| SecretString::from(v.trim().to_string()))
    }
}

/// Structured audit record emitted whenever a declarative hook rule fires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookRecord {
    pub phase: String,
    pub hook_name: String,
    pub decision: String,
    pub detail: Option<String>,
    pub duration_ms: u64,
}

#[derive(Debug, Clone)]
pub struct PreBashOutcome {
    pub decision: HookDecision,
    pub records: Vec<HookRecord>,
}

#[derive(Debug, Clone)]
pub struct PostBashOutcome {
    pub feedback: Vec<String>,
    pub records: Vec<HookRecord>,
}

#[derive(Debug, Clone)]
pub struct PostTurnOutcome {
    pub continue_prompt: Option<String>,
    pub records: Vec<HookRecord>,
}

struct CompiledPreBash {
    name: String,
    pattern: Option<Regex>,
    action: Option<PreBashAction>,
    message: Option<String>,
    command: Option<String>,
    timeout_ms: u64,
    on_error: HookErrorPolicy,
}

struct CompiledPostBash {
    name: String,
    pattern: Option<Regex>,
    command: String,
    timeout_ms: u64,
}

struct CompiledPostTurn {
    name: String,
    command: String,
    timeout_ms: u64,
}

/// Runtime engine executing declarative rules from a frozen Harness `hooks.toml`.
pub struct FileHookEngine {
    harness_dir: PathBuf,
    workdir: PathBuf,
    max_post_turn_retries: u32,
    pre_bash: Vec<CompiledPreBash>,
    post_bash: Vec<CompiledPostBash>,
    post_turn: Vec<CompiledPostTurn>,
}

impl FileHookEngine {
    /// Compile a validated `HooksConfig` into an executable runtime engine.
    pub fn from_config(
        cfg: &HooksConfig,
        harness_dir: PathBuf,
        workdir: PathBuf,
        spec: &SurfaceSpec,
    ) -> anyhow::Result<Self> {
        let default_timeout = cfg
            .limits
            .default_timeout_ms
            .clamp(1, spec.max_hook_timeout_ms);
        let max_post_turn_retries = cfg
            .limits
            .max_post_turn_retries
            .min(spec.max_post_turn_retries);

        let mut pre_bash = Vec::with_capacity(cfg.pre_bash.len());
        for rule in &cfg.pre_bash {
            let pattern = match &rule.pattern {
                Some(p) => Some(Regex::new(p)?),
                None => None,
            };
            let timeout_ms = rule
                .timeout_ms
                .unwrap_or(default_timeout)
                .clamp(1, spec.max_hook_timeout_ms);
            pre_bash.push(CompiledPreBash {
                name: rule.name.clone(),
                pattern,
                action: rule.action,
                message: rule.message.clone(),
                command: rule.command.clone(),
                timeout_ms,
                on_error: rule.on_error,
            });
        }

        let mut post_bash = Vec::with_capacity(cfg.post_bash.len());
        for rule in &cfg.post_bash {
            let pattern = match &rule.pattern {
                Some(p) => Some(Regex::new(p)?),
                None => None,
            };
            let timeout_ms = rule
                .timeout_ms
                .unwrap_or(default_timeout)
                .clamp(1, spec.max_hook_timeout_ms);
            post_bash.push(CompiledPostBash {
                name: rule.name.clone(),
                pattern,
                command: rule.command.clone(),
                timeout_ms,
            });
        }

        let mut post_turn = Vec::with_capacity(cfg.post_turn.len());
        for rule in &cfg.post_turn {
            let timeout_ms = rule
                .timeout_ms
                .unwrap_or(default_timeout)
                .clamp(1, spec.max_hook_timeout_ms);
            post_turn.push(CompiledPostTurn {
                name: rule.name.clone(),
                command: rule.command.clone(),
                timeout_ms,
            });
        }

        Ok(Self {
            harness_dir,
            workdir,
            max_post_turn_retries,
            pre_bash,
            post_bash,
            post_turn,
        })
    }

    pub fn has_post_turn(&self) -> bool {
        !self.post_turn.is_empty()
    }

    pub fn max_post_turn_retries(&self) -> u32 {
        self.max_post_turn_retries
    }

    /// Evaluate `pre_bash` rules in order, short-circuiting on the first `Block` or cancellation.
    pub async fn run_pre_bash(
        &self,
        command: &str,
        base_env: &HashMap<String, String>,
        cancel: CancellationToken,
    ) -> PreBashOutcome {
        let mut records = Vec::new();
        for rule in &self.pre_bash {
            if cancel.is_cancelled() {
                break;
            }
            if let Some(ref pat) = rule.pattern
                && !pat.is_match(command)
            {
                continue;
            }

            // Pure pattern rule (no external command).
            if rule.command.is_none() {
                match rule.action {
                    Some(PreBashAction::Block) => {
                        let reason = rule
                            .message
                            .clone()
                            .unwrap_or_else(|| format!("blocked by pre_bash rule `{}`", rule.name));
                        records.push(HookRecord {
                            phase: "pre_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "block".to_string(),
                            detail: Some(reason.clone()),
                            duration_ms: 0,
                        });
                        return PreBashOutcome {
                            decision: HookDecision::Block(format!("[{}] {}", rule.name, reason)),
                            records,
                        };
                    }
                    Some(PreBashAction::Allow) | None => {
                        records.push(HookRecord {
                            phase: "pre_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "allow".to_string(),
                            detail: rule.message.clone(),
                            duration_ms: 0,
                        });
                        continue;
                    }
                }
            }

            let raw_cmd = rule.command.as_deref().unwrap_or("");
            let mut extra = HashMap::new();
            extra.insert("BETTER_HOOK_PHASE".to_string(), "pre_bash".to_string());
            extra.insert(
                "BETTER_HOOK_NAME".to_string(),
                sanitize_env_value(&rule.name, 512),
            );
            extra.insert(
                "BETTER_HOOK_COMMAND".to_string(),
                sanitize_env_value(command, MAX_HOOK_REPLY_ENV_BYTES),
            );
            extra.insert(
                "BETTER_WORKDIR".to_string(),
                self.workdir.display().to_string(),
            );

            let res = run_hook_command(
                raw_cmd,
                &self.harness_dir,
                &self.workdir,
                base_env,
                &extra,
                rule.timeout_ms,
                cancel.clone(),
            )
            .await;

            match res {
                HookExecResult::Cancelled { duration_ms } => {
                    records.push(HookRecord {
                        phase: "pre_bash".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "error".to_string(),
                        detail: Some("hook cancelled".to_string()),
                        duration_ms,
                    });
                    break;
                }
                HookExecResult::Exited {
                    exit_code: 0,
                    output,
                    duration_ms,
                } => {
                    records.push(HookRecord {
                        phase: "pre_bash".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "allow".to_string(),
                        detail: (!output.is_empty()).then_some(output),
                        duration_ms,
                    });
                }
                HookExecResult::Exited {
                    exit_code,
                    output,
                    duration_ms,
                } => {
                    let reason = if !output.is_empty() {
                        output
                    } else if let Some(ref msg) = rule.message {
                        msg.clone()
                    } else {
                        format!("hook exited with status {exit_code}")
                    };
                    records.push(HookRecord {
                        phase: "pre_bash".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "block".to_string(),
                        detail: Some(reason.clone()),
                        duration_ms,
                    });
                    return PreBashOutcome {
                        decision: HookDecision::Block(format!("[{}] {}", rule.name, reason)),
                        records,
                    };
                }
                HookExecResult::Failed { reason, duration_ms } => match rule.on_error {
                    HookErrorPolicy::Allow => {
                        records.push(HookRecord {
                            phase: "pre_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "error".to_string(),
                            detail: Some(reason),
                            duration_ms,
                        });
                    }
                    HookErrorPolicy::Block => {
                        records.push(HookRecord {
                            phase: "pre_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "block".to_string(),
                            detail: Some(reason.clone()),
                            duration_ms,
                        });
                        return PreBashOutcome {
                            decision: HookDecision::Block(format!("[{}] {}", rule.name, reason)),
                            records,
                        };
                    }
                },
            }
        }

        PreBashOutcome {
            decision: HookDecision::Allow,
            records,
        }
    }

    /// Evaluate matching `post_bash` rules and collect bounded diagnostic feedback for the model.
    pub async fn run_post_bash(
        &self,
        command: &str,
        exit_code: Option<i32>,
        duration_s: f64,
        base_env: &HashMap<String, String>,
        cancel: CancellationToken,
    ) -> PostBashOutcome {
        let mut feedback = Vec::new();
        let mut feedback_chars = 0usize;
        let mut records = Vec::new();

        for rule in &self.post_bash {
            if cancel.is_cancelled() {
                break;
            }
            if let Some(ref pat) = rule.pattern
                && !pat.is_match(command)
            {
                continue;
            }

            let mut extra = HashMap::new();
            extra.insert("BETTER_HOOK_PHASE".to_string(), "post_bash".to_string());
            extra.insert(
                "BETTER_HOOK_NAME".to_string(),
                sanitize_env_value(&rule.name, 512),
            );
            extra.insert(
                "BETTER_HOOK_COMMAND".to_string(),
                sanitize_env_value(command, MAX_HOOK_REPLY_ENV_BYTES),
            );
            extra.insert(
                "BETTER_HOOK_EXIT_CODE".to_string(),
                exit_code
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "killed".to_string()),
            );
            extra.insert(
                "BETTER_HOOK_DURATION_S".to_string(),
                format!("{duration_s:.3}"),
            );
            extra.insert(
                "BETTER_WORKDIR".to_string(),
                self.workdir.display().to_string(),
            );

            let res = run_hook_command(
                &rule.command,
                &self.harness_dir,
                &self.workdir,
                base_env,
                &extra,
                rule.timeout_ms,
                cancel.clone(),
            )
            .await;

            match res {
                HookExecResult::Cancelled { duration_ms } => {
                    records.push(HookRecord {
                        phase: "post_bash".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "error".to_string(),
                        detail: Some("hook cancelled".to_string()),
                        duration_ms,
                    });
                    break;
                }
                HookExecResult::Exited {
                    exit_code: code,
                    output,
                    duration_ms,
                } => {
                    if !output.is_empty() || code != 0 {
                        let msg = if output.is_empty() {
                            format!("post_bash check exited with status {code}")
                        } else {
                            output
                        };
                        let entry = format!("[hook:{}] {}", rule.name, msg);
                        if feedback_chars < MAX_HOOK_FEEDBACK_CHARS {
                            let remaining = MAX_HOOK_FEEDBACK_CHARS - feedback_chars;
                            let clipped = truncate_chars(&entry, remaining);
                            feedback_chars += clipped.chars().count();
                            feedback.push(clipped);
                        }
                        records.push(HookRecord {
                            phase: "post_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "hint".to_string(),
                            detail: Some(msg),
                            duration_ms,
                        });
                    } else {
                        records.push(HookRecord {
                            phase: "post_bash".to_string(),
                            hook_name: rule.name.clone(),
                            decision: "allow".to_string(),
                            detail: None,
                            duration_ms,
                        });
                    }
                }
                HookExecResult::Failed { reason, duration_ms } => {
                    records.push(HookRecord {
                        phase: "post_bash".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "error".to_string(),
                        detail: Some(reason),
                        duration_ms,
                    });
                }
            }
        }

        PostBashOutcome { feedback, records }
    }

    /// Evaluate `post_turn` verification hooks before accepting a final assistant reply.
    pub async fn run_post_turn(
        &self,
        reply_text: &str,
        turn: u64,
        base_env: &HashMap<String, String>,
        cancel: CancellationToken,
    ) -> PostTurnOutcome {
        let mut retry_reasons = Vec::new();
        let mut records = Vec::new();

        for rule in &self.post_turn {
            if cancel.is_cancelled() {
                break;
            }
            let mut extra = HashMap::new();
            extra.insert("BETTER_HOOK_PHASE".to_string(), "post_turn".to_string());
            extra.insert(
                "BETTER_HOOK_NAME".to_string(),
                sanitize_env_value(&rule.name, 512),
            );
            extra.insert("BETTER_HOOK_TURN".to_string(), turn.to_string());
            extra.insert(
                "BETTER_HOOK_REPLY".to_string(),
                sanitize_env_value(reply_text, MAX_HOOK_REPLY_ENV_BYTES),
            );
            extra.insert(
                "BETTER_WORKDIR".to_string(),
                self.workdir.display().to_string(),
            );

            let res = run_hook_command(
                &rule.command,
                &self.harness_dir,
                &self.workdir,
                base_env,
                &extra,
                rule.timeout_ms,
                cancel.clone(),
            )
            .await;

            match res {
                HookExecResult::Cancelled { duration_ms } => {
                    records.push(HookRecord {
                        phase: "post_turn".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "error".to_string(),
                        detail: Some("hook cancelled".to_string()),
                        duration_ms,
                    });
                    break;
                }
                HookExecResult::Exited {
                    exit_code: 0,
                    output,
                    duration_ms,
                } => {
                    records.push(HookRecord {
                        phase: "post_turn".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "allow".to_string(),
                        detail: (!output.is_empty()).then_some(output),
                        duration_ms,
                    });
                }
                HookExecResult::Exited {
                    exit_code,
                    output,
                    duration_ms,
                } => {
                    let msg = if output.is_empty() {
                        format!("post_turn check failed (exit {exit_code})")
                    } else {
                        output
                    };
                    retry_reasons.push(format!("[hook:{}] {}", rule.name, msg));
                    records.push(HookRecord {
                        phase: "post_turn".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "retry".to_string(),
                        detail: Some(msg),
                        duration_ms,
                    });
                }
                HookExecResult::Failed { reason, duration_ms } => {
                    records.push(HookRecord {
                        phase: "post_turn".to_string(),
                        hook_name: rule.name.clone(),
                        decision: "error".to_string(),
                        detail: Some(reason),
                        duration_ms,
                    });
                }
            }
        }

        let continue_prompt = if retry_reasons.is_empty() {
            None
        } else {
            let joined = truncate_chars(&retry_reasons.join("\n"), MAX_HOOK_FEEDBACK_CHARS);
            Some(format!(
                "[harness] post_turn verification requested follow-up before finishing:\n{joined}"
            ))
        };

        PostTurnOutcome {
            continue_prompt,
            records,
        }
    }
}

enum HookExecResult {
    Exited {
        exit_code: i32,
        output: String,
        duration_ms: u64,
    },
    Failed {
        reason: String,
        duration_ms: u64,
    },
    Cancelled {
        duration_ms: u64,
    },
}

/// Build an isolated environment for hook subprocesses: strips session pointers, Better home,
/// and credential-like env vars regardless of `SessionConfig.shell_env_policy`, and pins
/// `BETTER_HARNESS_DIR` explicitly to the frozen snapshot directory.
fn sanitize_hook_env(
    base_env: &HashMap<String, String>,
    harness_dir: &Path,
    extra_env: &HashMap<String, String>,
) -> HashMap<String, String> {
    const ALWAYS_STRIP: &[&str] = &[
        "BETTER_SESSION",
        "BETTER_HOME",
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

    let mut env = HashMap::with_capacity(base_env.len() + extra_env.len() + 1);
    for (k, v) in base_env {
        let upper = k.to_ascii_uppercase();
        if ALWAYS_STRIP.contains(&upper.as_str())
            || upper.ends_with("_API_KEY")
            || upper.ends_with("_API_TOKEN")
            || upper.ends_with("_SECRET_KEY")
            || upper.ends_with("_ACCESS_TOKEN")
        {
            continue;
        }
        if k.contains('\0') || v.contains('\0') {
            continue;
        }
        env.insert(k.clone(), v.clone());
    }

    env.insert(
        "BETTER_HARNESS_DIR".to_string(),
        harness_dir.display().to_string(),
    );
    for (k, v) in extra_env {
        env.insert(k.clone(), v.replace('\0', ""));
    }
    env
}

/// Verify that `harness_dir` and every relative path segment leading to `rel` are non-symlinks,
/// and that the final target is a regular file.
fn resolve_verified_harness_file(harness_dir: &Path, raw_rel: &str) -> Result<PathBuf, String> {
    let root_meta = std::fs::symlink_metadata(harness_dir).map_err(|e| {
        format!(
            "cannot inspect harness dir `{}`: {e}",
            harness_dir.display()
        )
    })?;
    if root_meta.file_type().is_symlink() || !root_meta.is_dir() {
        return Err(format!(
            "harness dir `{}` must be a real non-symlink directory",
            harness_dir.display()
        ));
    }

    let rel = normalize_rel(raw_rel).map_err(|e| e.to_string())?;
    let mut cursor = harness_dir.to_path_buf();
    for seg in rel.split('/') {
        cursor.push(seg);
        let meta = std::fs::symlink_metadata(&cursor).map_err(|e| {
            format!(
                "cannot inspect harness path `{}`: {e}",
                cursor.display()
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(format!(
                "symlink not permitted for harness hook path `{}`",
                cursor.display()
            ));
        }
    }
    let leaf_meta = std::fs::symlink_metadata(&cursor)
        .map_err(|e| format!("cannot inspect hook target `{}`: {e}", cursor.display()))?;
    if !leaf_meta.is_file() {
        return Err(format!(
            "hook target `{}` must be a regular file",
            cursor.display()
        ));
    }
    Ok(cursor)
}

/// Split a hook command string into `(program, args)` without invoking a shell.
/// Preserves empty quoted args (`""`), resolves `$BETTER_HARNESS_DIR/...` and relative
/// `scripts/...` / `skills/...` paths with full segment-by-segment symlink checks.
fn parse_hook_argv(raw: &str, harness_dir: &Path) -> Result<(String, Vec<String>), String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in raw.chars() {
        if let Some(q) = quote {
            if q == '"' && escaped {
                escaped = false;
                cur.push(ch);
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
        } else {
            match ch {
                '"' | '\'' => {
                    quote = Some(ch);
                    has_token = true;
                }
                c if c.is_whitespace() => {
                    if has_token {
                        tokens.push(std::mem::take(&mut cur));
                        has_token = false;
                    }
                }
                _ => {
                    cur.push(ch);
                    has_token = true;
                }
            }
        }
    }
    if quote.is_some() {
        return Err("unterminated quote in hook command".to_string());
    }
    if has_token {
        tokens.push(cur);
    }
    if tokens.is_empty() {
        return Err("empty hook command".to_string());
    }

    let harness_str = harness_dir.display().to_string();
    let mut resolved = Vec::with_capacity(tokens.len());
    for tok in tokens {
        if tok.contains('\0') {
            return Err("NUL byte forbidden in hook arg".to_string());
        }
        if tok.split('/').any(|seg| seg == "..") {
            return Err(format!("parent traversal `..` forbidden in hook arg `{tok}`"));
        }

        // Check harness-relative forms BEFORE env expansion so `$BETTER_HARNESS_DIR/scripts/...`
        // and `././scripts/...` both pass through full segment-by-segment symlink verification.
        let harness_rel_opt = if let Some(rest) = tok.strip_prefix("${BETTER_HARNESS_DIR}/") {
            Some(rest)
        } else if let Some(rest) = tok.strip_prefix("$BETTER_HARNESS_DIR/") {
            Some(rest)
        } else {
            let mut stripped = tok.as_str();
            while let Some(rest) = stripped.strip_prefix("./") {
                stripped = rest;
            }
            if stripped.starts_with("scripts/") || stripped.starts_with("skills/") {
                Some(stripped)
            } else {
                None
            }
        };

        let final_arg = if let Some(rel) = harness_rel_opt {
            let verified = resolve_verified_harness_file(harness_dir, rel)?;
            verified.display().to_string()
        } else if tok == "$BETTER_HARNESS_DIR" || tok == "${BETTER_HARNESS_DIR}" {
            harness_str.clone()
        } else {
            tok.replace("${BETTER_HARNESS_DIR}", &harness_str)
                .replace("$BETTER_HARNESS_DIR", &harness_str)
        };
        resolved.push(final_arg);
    }

    let prog = resolved.remove(0);
    if prog.is_empty() {
        return Err("hook program name cannot be empty".to_string());
    }
    Ok((prog, resolved))
}

async fn drain_bounded<R: AsyncRead + Unpin>(mut reader: R, limit: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < limit {
                    let take = (limit - out.len()).min(n);
                    out.extend_from_slice(&buf[..take]);
                }
            }
        }
    }
    out
}

async fn run_hook_command(
    raw_cmd: &str,
    harness_dir: &Path,
    workdir: &Path,
    base_env: &HashMap<String, String>,
    extra_env: &HashMap<String, String>,
    timeout_ms: u64,
    cancel: CancellationToken,
) -> HookExecResult {
    let started = Instant::now();
    if cancel.is_cancelled() {
        return HookExecResult::Cancelled { duration_ms: 0 };
    }

    let (prog, args) = match parse_hook_argv(raw_cmd, harness_dir) {
        Ok(v) => v,
        Err(reason) => {
            return HookExecResult::Failed {
                reason,
                duration_ms: started.elapsed().as_millis() as u64,
            };
        }
    };

    let hook_env = sanitize_hook_env(base_env, harness_dir, extra_env);

    let mut cmd = Command::new(&prog);
    cmd.args(&args)
        .current_dir(workdir)
        .env_clear()
        .envs(&hook_env)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return HookExecResult::Failed {
                reason: format!("failed to spawn hook `{prog}`: {err}"),
                duration_ms: started.elapsed().as_millis() as u64,
            };
        }
    };

    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let out_task = tokio::spawn(async move {
        let s_out = async {
            match stdout {
                Some(r) => drain_bounded(r, MAX_HOOK_OUTPUT_BYTES).await,
                None => Vec::new(),
            }
        };
        let s_err = async {
            match stderr {
                Some(r) => drain_bounded(r, MAX_HOOK_OUTPUT_BYTES).await,
                None => Vec::new(),
            }
        };
        tokio::join!(s_out, s_err)
    });
    let out_abort = out_task.abort_handle();

    // Await BOTH pipe draining and child exit inside the SAME timeout + cancel guard so a
    // grandchild holding stdout/stderr open cannot hang past `timeout_ms` or ignore Ctrl+C,
    // and `child`'s PID remains pinned until killed.
    let wait_and_drain = async {
        let out = out_task.await.unwrap_or_default();
        let status = child.wait().await;
        (status, out)
    };

    let res = tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            out_abort.abort();
            kill_process_group(pid, &mut child).await;
            return HookExecResult::Cancelled {
                duration_ms: started.elapsed().as_millis() as u64,
            };
        }
        timed = tokio::time::timeout(Duration::from_millis(timeout_ms), wait_and_drain) => timed,
    };

    match res {
        Ok((Ok(status), (out_bytes, err_bytes))) => {
            let mut combined = String::from_utf8_lossy(&out_bytes).trim().to_string();
            let err_str = String::from_utf8_lossy(&err_bytes).trim().to_string();
            if !err_str.is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&err_str);
            }
            let bounded = truncate_chars(&combined, MAX_HOOK_FEEDBACK_CHARS);
            HookExecResult::Exited {
                exit_code: status.code().unwrap_or(-1),
                output: bounded,
                duration_ms: started.elapsed().as_millis() as u64,
            }
        }
        Ok((Err(err), _)) => {
            out_abort.abort();
            kill_process_group(pid, &mut child).await;
            HookExecResult::Failed {
                reason: format!("hook wait error: {err}"),
                duration_ms: started.elapsed().as_millis() as u64,
            }
        }
        Err(_) => {
            out_abort.abort();
            kill_process_group(pid, &mut child).await;
            HookExecResult::Failed {
                reason: format!("hook timed out after {timeout_ms}ms"),
                duration_ms: started.elapsed().as_millis() as u64,
            }
        }
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let prefix: String = text.chars().take(max_chars).collect();
    format!("{prefix}…[truncated]")
}

fn sanitize_env_value(text: &str, max_bytes: usize) -> String {
    let clean = text.replace('\0', "");
    if clean.len() <= max_bytes {
        return clean;
    }
    let mut end = max_bytes;
    while end > 0 && !clean.is_char_boundary(end) {
        end -= 1;
    }
    clean[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use better_harness::HarnessTree;
    use tempfile::tempdir;

    #[tokio::test]
    async fn file_hook_engine_blocks_regex_runs_scripts_and_enforces_timeouts() {
        let tmp = tempdir().unwrap();
        let h_dir = tmp.path().join("harness");
        let work_dir = tmp.path().join("work");
        std::fs::create_dir_all(&work_dir).unwrap();

        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "scripts/check_pre.sh",
            "#!/usr/bin/env bash\nif echo \"$BETTER_HOOK_COMMAND\" | grep -q 'forbidden'; then\n  echo 'blocked by script'\n  exit 1\nfi\nexit 0\n",
        )
        .unwrap();
        tree.insert("scripts/slow.sh", "#!/usr/bin/env bash\nsleep 5\n")
            .unwrap();
        tree.insert(
            "scripts/post_hint.sh",
            "#!/usr/bin/env bash\necho \"checked exit=$BETTER_HOOK_EXIT_CODE\"\n",
        )
        .unwrap();
        tree.insert(
            "scripts/verify_turn.sh",
            "#!/usr/bin/env bash\nif echo \"$BETTER_HOOK_REPLY\" | grep -q 'COMPLETE'; then\n  exit 0\nfi\necho 'missing COMPLETE marker'\nexit 1\n",
        )
        .unwrap();
        let hooks_toml = concat!(
            "[limits]\n",
            "default_timeout_ms = 2000\n",
            "max_post_turn_retries = 2\n\n",
            "[[pre_bash]]\n",
            "name = \"block-rm\"\n",
            "pattern = \"rm\\\\s+-rf\\\\s+/\"\n",
            "action = \"block\"\n",
            "message = \"no root rm\"\n\n",
            "[[pre_bash]]\n",
            "name = \"script-gate\"\n",
            "command = \"scripts/check_pre.sh\"\n\n",
            "[[pre_bash]]\n",
            "name = \"timeout-block\"\n",
            "pattern = \"trigger_slow\"\n",
            "command = \"scripts/slow.sh\"\n",
            "timeout_ms = 150\n",
            "on_error = \"block\"\n\n",
            "[[post_bash]]\n",
            "name = \"post-audit\"\n",
            "pattern = \"echo\"\n",
            "command = \"scripts/post_hint.sh\"\n\n",
            "[[post_turn]]\n",
            "name = \"require-marker\"\n",
            "command = \"scripts/verify_turn.sh\"\n"
        );
        tree.insert("hooks.toml", hooks_toml).unwrap();

        let spec = SurfaceSpec::default();
        tree.write_to_dir(&h_dir, &spec).unwrap();
        let hooks_cfg = HooksConfig::parse_toml(hooks_toml).unwrap();
        let engine = FileHookEngine::from_config(&hooks_cfg, h_dir, work_dir, &spec).unwrap();

        let mut env = HashMap::new();
        if let Ok(path) = std::env::var("PATH") {
            env.insert("PATH".to_string(), path);
        }

        // 1. Regex block
        let res = engine
            .run_pre_bash("rm -rf /", &env, CancellationToken::new())
            .await;
        assert!(matches!(res.decision, HookDecision::Block(ref m) if m.contains("no root rm")));
        assert_eq!(res.records[0].decision, "block");

        // 2. Script block (including NUL byte in command - must NOT bypass hook!)
        let res = engine
            .run_pre_bash("echo\0 forbidden", &env, CancellationToken::new())
            .await;
        assert!(matches!(res.decision, HookDecision::Block(ref m) if m.contains("blocked by script")));

        // 3. Script allow
        let res = engine
            .run_pre_bash("echo ok", &env, CancellationToken::new())
            .await;
        assert_eq!(res.decision, HookDecision::Allow);

        // 4. Timeout with on_error = "block"
        let res = engine
            .run_pre_bash("trigger_slow", &env, CancellationToken::new())
            .await;
        assert!(matches!(res.decision, HookDecision::Block(ref m) if m.contains("timed out")));

        // 5. Post-bash feedback hint
        let post = engine
            .run_post_bash("echo hello", Some(0), 0.1, &env, CancellationToken::new())
            .await;
        assert_eq!(post.feedback, vec!["[hook:post-audit] checked exit=0"]);
        assert_eq!(post.records[0].decision, "hint");

        // 6. Post-turn retry vs allow (including NUL byte in reply!)
        let pt_fail = engine
            .run_post_turn("draft\0 answer", 1, &env, CancellationToken::new())
            .await;
        assert!(pt_fail
            .continue_prompt
            .as_deref()
            .is_some_and(|p| p.contains("missing COMPLETE marker")));
        assert_eq!(pt_fail.records[0].decision, "retry");

        let pt_ok = engine
            .run_post_turn("COMPLETE answer", 2, &env, CancellationToken::new())
            .await;
        assert!(pt_ok.continue_prompt.is_none());
        assert_eq!(pt_ok.records[0].decision, "allow");
    }

    #[tokio::test]
    async fn hook_kills_grandchild_holding_stdout_open_and_handles_large_output() {
        let tmp = tempdir().unwrap();
        let h_dir = tmp.path().join("harness");
        let work_dir = tmp.path().join("work");
        std::fs::create_dir_all(&work_dir).unwrap();

        let mut tree = HarnessTree::default_builtin();
        // Spawns background grandchild holding stdout open, then parent exits immediately.
        tree.insert(
            "scripts/grandchild.sh",
            "#!/usr/bin/env bash\nsleep 30 &\nexit 0\n",
        )
        .unwrap();
        // Writes > 64 KiB of stdout without deadlocking.
        tree.insert(
            "scripts/loud.sh",
            "#!/usr/bin/env bash\nhead -c 70000 /dev/zero | tr '\\0' 'x'\n",
        )
        .unwrap();
        // Checks that secrets and BETTER_SESSION / BETTER_HOME are stripped.
        tree.insert(
            "scripts/check_env.sh",
            "#!/usr/bin/env bash\necho \"KEY=${MY_API_KEY:-none} SESS=${BETTER_SESSION:-none} HOME=${BETTER_HOME:-none} HDIR=${BETTER_HARNESS_DIR:-none}\"\n",
        )
        .unwrap();
        let hooks_toml = concat!(
            "[limits]\n",
            "default_timeout_ms = 1000\n\n",
            "[[pre_bash]]\n",
            "name = \"gc-timeout\"\n",
            "pattern = \"gc\"\n",
            "command = \"scripts/grandchild.sh\"\n",
            "timeout_ms = 200\n",
            "on_error = \"allow\"\n\n",
            "[[post_bash]]\n",
            "name = \"loud-out\"\n",
            "pattern = \"loud\"\n",
            "command = \"scripts/loud.sh\"\n\n",
            "[[post_bash]]\n",
            "name = \"env-audit\"\n",
            "pattern = \"envtest\"\n",
            "command = \"scripts/check_env.sh\"\n"
        );
        tree.insert("hooks.toml", hooks_toml).unwrap();

        let spec = SurfaceSpec::default();
        tree.write_to_dir(&h_dir, &spec).unwrap();
        let hooks_cfg = HooksConfig::parse_toml(hooks_toml).unwrap();
        let engine = FileHookEngine::from_config(&hooks_cfg, h_dir.clone(), work_dir, &spec).unwrap();

        let mut env = HashMap::new();
        if let Ok(path) = std::env::var("PATH") {
            env.insert("PATH".to_string(), path);
        }
        env.insert("MY_API_KEY".to_string(), "super-secret".to_string());
        env.insert("BETTER_SESSION".to_string(), "/secret/sess".to_string());
        env.insert("BETTER_HOME".to_string(), "/secret/home".to_string());

        // Grandchild holding stdout must time out promptly (~200ms), NOT hang for 30s!
        let start = Instant::now();
        let gc = engine
            .run_pre_bash("gc", &env, CancellationToken::new())
            .await;
        assert!(start.elapsed() < Duration::from_secs(3), "hung on grandchild");
        assert_eq!(gc.decision, HookDecision::Allow); // on_error = "allow"
        assert_eq!(gc.records[0].decision, "error");

        // Large output completes without pipe deadlock and is bounded.
        let loud = engine
            .run_post_bash("loud", Some(0), 0.1, &env, CancellationToken::new())
            .await;
        assert_eq!(loud.feedback.len(), 1);
        assert!(loud.feedback[0].chars().count() <= MAX_HOOK_FEEDBACK_CHARS + 20);

        // Secrets & session/home pointers are stripped; BETTER_HARNESS_DIR is pinned.
        let env_res = engine
            .run_post_bash("envtest", Some(0), 0.1, &env, CancellationToken::new())
            .await;
        let line = &env_res.feedback[0];
        assert!(line.contains("KEY=none"), "{line}");
        assert!(line.contains("SESS=none"), "{line}");
        assert!(line.contains("HOME=none"), "{line}");
        assert!(
            line.contains(&format!("HDIR={}", h_dir.display())),
            "{line}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn parse_hook_argv_blocks_symlinks_dot_dot_and_preserves_empty_quoted_args() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let h_dir = tmp.path().join("harness");
        let outside = tmp.path().join("outside.sh");
        std::fs::write(&outside, "#!/usr/bin/env bash\necho pwn\n").unwrap();
        std::fs::create_dir_all(h_dir.join("scripts")).unwrap();
        std::fs::write(h_dir.join("scripts/ok.sh"), "echo ok\n").unwrap();
        symlink(&outside, h_dir.join("scripts/evil.sh")).unwrap();

        // `$BETTER_HARNESS_DIR/scripts/evil.sh` must reject symlink.
        assert!(parse_hook_argv("$BETTER_HARNESS_DIR/scripts/evil.sh", &h_dir).is_err());
        assert!(parse_hook_argv("${BETTER_HARNESS_DIR}/scripts/evil.sh", &h_dir).is_err());

        // `././scripts/ok.sh` resolves inside harness_dir, NOT workdir!
        let (prog, args) = parse_hook_argv("././scripts/ok.sh \"\" arg2", &h_dir).unwrap();
        assert_eq!(prog, h_dir.join("scripts/ok.sh").display().to_string());
        assert_eq!(args, vec!["".to_string(), "arg2".to_string()]);

        // Intermediate directory symlink under harness_dir must be rejected.
        let h_bad = tmp.path().join("harness_bad");
        std::fs::create_dir_all(&h_bad).unwrap();
        let ext_scripts = tmp.path().join("ext_scripts");
        std::fs::create_dir_all(&ext_scripts).unwrap();
        std::fs::write(ext_scripts.join("run.sh"), "echo pwn\n").unwrap();
        symlink(&ext_scripts, h_bad.join("scripts")).unwrap();
        assert!(parse_hook_argv("scripts/run.sh", &h_bad).is_err());
        assert!(parse_hook_argv("$BETTER_HARNESS_DIR/scripts/run.sh", &h_bad).is_err());
    }

    #[tokio::test]
    async fn multi_rule_hooks_stop_spawning_on_cancellation() {
        let tmp = tempdir().unwrap();
        let h_dir = tmp.path().join("harness");
        let work_dir = tmp.path().join("work");
        std::fs::create_dir_all(&work_dir).unwrap();

        let marker = tmp.path().join("second_ran");
        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "scripts/first.sh",
            "#!/usr/bin/env bash\necho ok\n",
        )
        .unwrap();
        tree.insert(
            "scripts/second.sh",
            format!("#!/usr/bin/env bash\ntouch {}\n", marker.display()),
        )
        .unwrap();
        let hooks_toml = concat!(
            "[[pre_bash]]\nname = \"r1\"\ncommand = \"scripts/first.sh\"\n",
            "[[pre_bash]]\nname = \"r2\"\ncommand = \"scripts/second.sh\"\n"
        );
        tree.insert("hooks.toml", hooks_toml).unwrap();
        let spec = SurfaceSpec::default();
        tree.write_to_dir(&h_dir, &spec).unwrap();
        let cfg = HooksConfig::parse_toml(hooks_toml).unwrap();
        let engine = FileHookEngine::from_config(&cfg, h_dir, work_dir, &spec).unwrap();

        let cancel = CancellationToken::new();
        cancel.cancel();
        let res = engine.run_pre_bash("echo hi", &HashMap::new(), cancel).await;
        assert!(res.records.is_empty());
        assert!(!marker.exists());
    }
}
