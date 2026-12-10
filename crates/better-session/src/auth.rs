use better_core::CredentialResolver;
use better_providers::ProviderKind;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Preset definition for `better login <service>` and quick switching.
#[derive(Debug, Clone)]
pub struct ServicePreset {
    pub id: &'static str,
    pub label: &'static str,
    pub provider: ProviderKind,
    pub api_key_env: &'static str,
    pub api_base: &'static str,
    pub default_model: &'static str,
}

const PRESETS: &[ServicePreset] = &[
    ServicePreset {
        id: "deepseek",
        label: "DeepSeek",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "DEEPSEEK_API_KEY",
        api_base: "https://api.deepseek.com/v1",
        default_model: "deepseek-flash",
    },
    ServicePreset {
        id: "openai",
        label: "OpenAI (Responses)",
        provider: ProviderKind::OpenAiResponses,
        api_key_env: "OPENAI_API_KEY",
        api_base: "https://api.openai.com/v1",
        default_model: "gpt-4.1-mini",
    },
    ServicePreset {
        id: "anthropic",
        label: "Anthropic (Messages)",
        provider: ProviderKind::Anthropic,
        api_key_env: "ANTHROPIC_API_KEY",
        api_base: "https://api.anthropic.com",
        default_model: "claude-sonnet-4-6",
    },
    ServicePreset {
        id: "openrouter",
        label: "OpenRouter",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "OPENROUTER_API_KEY",
        api_base: "https://openrouter.ai/api/v1",
        default_model: "deepseek/deepseek-chat",
    },
    ServicePreset {
        id: "gemini",
        label: "Google Gemini (OpenAI-compat)",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "GEMINI_API_KEY",
        api_base: "https://generativelanguage.googleapis.com/v1beta/openai",
        default_model: "gemini-2.5-flash",
    },
    ServicePreset {
        id: "kimi",
        label: "Moonshot Kimi",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "MOONSHOT_API_KEY",
        api_base: "https://api.moonshot.cn/v1",
        default_model: "kimi-k2.5",
    },
    ServicePreset {
        id: "zhipu",
        label: "Zhipu GLM",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "ZHIPU_API_KEY",
        api_base: "https://open.bigmodel.cn/api/paas/v4",
        default_model: "glm-4.7",
    },
    ServicePreset {
        id: "qwen",
        label: "Alibaba Qwen",
        provider: ProviderKind::OpenAiChat,
        api_key_env: "DASHSCOPE_API_KEY",
        api_base: "https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model: "qwen3-max",
    },
];

pub fn service_presets() -> &'static [ServicePreset] {
    PRESETS
}

pub fn service_preset(id: &str) -> Option<&'static ServicePreset> {
    let low = id.trim().to_ascii_lowercase();
    PRESETS.iter().find(|p| p.id == low)
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct AuthFile {
    #[serde(default)]
    api_keys: HashMap<String, String>,
}

/// Manages local API keys stored under `~/.better/auth.json` with restrictive permissions.
/// Environment variables always take precedence over saved keys.
#[derive(Debug, Clone)]
pub struct AuthStore {
    path: PathBuf,
}

impl CredentialResolver for AuthStore {
    fn resolve(&self, env_name: &str) -> Option<SecretString> {
        self.resolve_key(env_name)
    }

    fn configured_env_names(&self, env_names: &[&str]) -> Vec<String> {
        let stored = self.read_file().ok();
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for &raw in env_names {
            let env_name = raw.trim();
            if env_name.is_empty() || !seen.insert(env_name) {
                continue;
            }
            let in_env = std::env::var(env_name)
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false);
            let in_file = stored
                .as_ref()
                .and_then(|f| f.api_keys.get(env_name))
                .map(|v| !v.trim().is_empty())
                .unwrap_or(false);
            if in_env || in_file {
                out.push(env_name.to_string());
            }
        }
        out
    }
}

impl AuthStore {
    pub fn new(home_dir: &Path) -> Self {
        Self {
            path: home_dir.join("auth.json"),
        }
    }

    pub fn resolve_key(&self, env_name: &str) -> Option<SecretString> {
        let env_name = env_name.trim();
        if env_name.is_empty() {
            return None;
        }
        if let Ok(val) = std::env::var(env_name)
            && !val.trim().is_empty()
        {
            return Some(SecretString::from(val.trim().to_string()));
        }
        let data = self.read_file().ok()?;
        data.api_keys
            .get(env_name)
            .filter(|v| !v.trim().is_empty())
            .map(|v| SecretString::from(v.trim().to_string()))
    }

    /// Return the set of env-var names that currently have a non-empty key saved in `auth.json`
    /// or set in the process environment for the requested `env_names` (reads `auth.json` at most once).
    pub fn configured_env_names<'a>(
        &self,
        env_names: impl IntoIterator<Item = &'a str>,
    ) -> std::collections::HashSet<String> {
        let file_keys = self
            .read_file()
            .map(|d| d.api_keys)
            .unwrap_or_default();
        let mut out = std::collections::HashSet::new();
        for raw in env_names {
            let env_name = raw.trim();
            if env_name.is_empty() {
                continue;
            }
            let in_env = std::env::var(env_name).is_ok_and(|v| !v.trim().is_empty());
            let in_file = file_keys
                .get(env_name)
                .is_some_and(|v| !v.trim().is_empty());
            if in_env || in_file {
                out.insert(env_name.to_string());
            }
        }
        out
    }

    /// Return all saved API key values strictly for in-memory secret redaction during export.
    pub fn stored_secret_values(&self) -> Vec<String> {
        let Ok(data) = self.read_file() else {
            return Vec::new();
        };
        data.api_keys
            .into_values()
            .map(|v| v.trim().to_string())
            .filter(|v| v.len() >= 8)
            .collect()
    }

    fn lock_auth_file(&self) -> anyhow::Result<fs::File> {
        crate::fs_util::acquire_state_file_lock(&self.path)
    }

    pub fn save_key(&self, env_name: &str, key: &SecretString) -> anyhow::Result<()> {
        let env_name = env_name.trim();
        if env_name.is_empty() {
            anyhow::bail!("API key environment variable name must not be empty");
        }
        let secret = key.expose_secret().trim();
        if secret.is_empty() {
            anyhow::bail!("API key value must not be empty");
        }
        let _lock = self.lock_auth_file()?;
        let mut data = self.read_file()?;
        data.api_keys
            .insert(env_name.to_string(), secret.to_string());
        self.write_file(&data)
    }

    pub fn remove_key(&self, env_name: &str) -> anyhow::Result<bool> {
        let env_name = env_name.trim();
        if env_name.is_empty() {
            return Ok(false);
        }
        let _lock = self.lock_auth_file()?;
        let mut data = self.read_file()?;
        let existed = data.api_keys.remove(env_name).is_some();
        if existed {
            self.write_file(&data)?;
        }
        Ok(existed)
    }

    fn write_file(&self, data: &AuthFile) -> anyhow::Result<()> {
        let raw = serde_json::to_vec_pretty(data)?;
        crate::fs_util::write_atomic(&self.path, &raw, true)
    }

    pub fn list_configured_envs(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .read_file()
            .unwrap_or_default()
            .api_keys
            .into_iter()
            .filter(|(k, v)| !k.trim().is_empty() && !v.trim().is_empty())
            .map(|(k, _)| k)
            .collect();
        keys.sort();
        keys
    }

    fn read_file(&self) -> anyhow::Result<AuthFile> {
        match fs::symlink_metadata(&self.path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    anyhow::bail!("refusing to read symlinked auth file: {}", self.path.display());
                }
                if !meta.is_file() {
                    anyhow::bail!("auth path is not a regular file: {}", self.path.display());
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(AuthFile::default());
            }
            Err(err) => return Err(err.into()),
        }
        let txt = fs::read_to_string(&self.path)?;
        Ok(serde_json::from_str(&txt)?)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tempfile::tempdir;

    #[test]
    fn save_and_remove_key_preserve_0600_permissions() {
        let dir = tempdir().unwrap();
        let store = AuthStore::new(dir.path());
        store
            .save_key("KEY_A", &SecretString::from("sk-secret-aaaa".to_string()))
            .unwrap();
        store
            .save_key("KEY_B", &SecretString::from("sk-secret-bbbb".to_string()))
            .unwrap();
        let mode_after_save = fs::metadata(&store.path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode_after_save, 0o600);

        assert!(store.remove_key("KEY_A").unwrap());
        let mode_after_remove = fs::metadata(&store.path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode_after_remove, 0o600);
    }
}
