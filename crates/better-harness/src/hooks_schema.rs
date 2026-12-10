use serde::{Deserialize, Serialize};

/// Declarative runtime hooks schema loaded from `hooks.toml`.
/// Shared between Phase 1 static validation (`better-harness`) and Phase 2 execution (`better-core`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HooksConfig {
    pub limits: HooksLimits,
    pub pre_bash: Vec<PreBashRule>,
    pub post_bash: Vec<PostBashRule>,
    pub post_turn: Vec<PostTurnRule>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HooksLimits {
    pub default_timeout_ms: u64,
    pub max_post_turn_retries: u32,
}

impl Default for HooksLimits {
    fn default() -> Self {
        Self {
            default_timeout_ms: 5_000,
            max_post_turn_retries: 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreBashAction {
    Allow,
    Block,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookErrorPolicy {
    #[default]
    Allow,
    Block,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreBashRule {
    pub name: String,
    #[serde(default)]
    pub pattern: Option<String>,
    #[serde(default)]
    pub action: Option<PreBashAction>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub on_error: HookErrorPolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostBashRule {
    pub name: String,
    #[serde(default)]
    pub pattern: Option<String>,
    pub command: String,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PostTurnRule {
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

impl HooksConfig {
    pub fn parse_toml(raw: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(raw)
    }

    pub fn total_rules(&self) -> usize {
        self.pre_bash.len() + self.post_bash.len() + self.post_turn.len()
    }
}
