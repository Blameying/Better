use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

use crate::error::HarnessError;

/// Classification of a normalized relative path on the editable harness surface.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PathKind {
    AlwaysOn,
    SkillDoc { name: String },
    SkillScript { skill: String, file: String },
    Script { file: String },
    HooksConfig,
    SubAgent { name: String },
}

/// Declarative specification of the allowed editable harness surface.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SurfaceSpec {
    pub always_on_file: String,
    pub always_on_max_chars: usize,
    pub hooks_file: String,
    pub max_file_bytes: u64,
    pub max_dir_depth: usize,
    pub max_hook_timeout_ms: u64,
    pub max_post_turn_retries: u32,
}

impl Default for SurfaceSpec {
    fn default() -> Self {
        Self {
            always_on_file: "AGENTS.md".to_string(),
            always_on_max_chars: 4096,
            hooks_file: "hooks.toml".to_string(),
            max_file_bytes: 1_048_576, // 1 MiB
            max_dir_depth: 16,
            max_hook_timeout_ms: 10_000,
            max_post_turn_retries: 2,
        }
    }
}

/// OS metadata filenames quietly ignored when scanning a directory from disk.
pub const IGNORED_METADATA_FILES: &[&str] = &[".DS_Store"];

/// Reserved command basenames that cannot be shadowed by harness scripts.
pub const RESERVED_SCRIPT_STEMS: &[&str] = &[
    "bash", "sh", "zsh", "python", "python3", "git", "rm", "mv", "cp", "ls", "cat", "sed", "awk",
    "grep", "find", "env", "better",
];

struct CompiledPatterns {
    skill_doc: Regex,
    skill_script: Regex,
    script: Regex,
    sub_agent: Regex,
}

fn patterns() -> &'static CompiledPatterns {
    static PATS: OnceLock<CompiledPatterns> = OnceLock::new();
    PATS.get_or_init(|| CompiledPatterns {
        skill_doc: Regex::new(r"^skills/([a-z0-9][a-z0-9_-]*)/SKILL\.md$")
            .expect("valid skill_doc regex"),
        skill_script: Regex::new(
            r"^skills/([a-z0-9][a-z0-9_-]*)/scripts/([A-Za-z0-9][A-Za-z0-9_.-]*)$",
        )
        .expect("valid skill_script regex"),
        script: Regex::new(r"^scripts/([a-z0-9][a-z0-9_-]*\.(?:py|sh))$")
            .expect("valid script regex"),
        sub_agent: Regex::new(r"^sub_agents/([a-z0-9][a-z0-9_-]*)/AGENT\.md$")
            .expect("valid sub_agent regex"),
    })
}

/// Normalize a relative path inside a harness tree, strictly rejecting traversal, absolute paths,
/// backslashes, control characters, leading/trailing whitespace, trailing slashes, and empty segments.
pub fn normalize_rel(raw: &str) -> Result<String, HarnessError> {
    if raw.is_empty() {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "path is empty".to_string(),
        });
    }
    if raw.chars().any(|c| c.is_control()) {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "path contains control characters".to_string(),
        });
    }
    if raw != raw.trim() {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "leading or trailing whitespace is not permitted".to_string(),
        });
    }
    if raw.contains('\\') {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "backslashes are not permitted in harness relative paths".to_string(),
        });
    }
    if raw.starts_with('/') {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "absolute paths are not permitted".to_string(),
        });
    }
    if raw.ends_with('/') {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "trailing slash is not permitted".to_string(),
        });
    }

    let mut stripped = raw;
    while let Some(rest) = stripped.strip_prefix("./") {
        stripped = rest;
    }
    if stripped.is_empty() {
        return Err(HarnessError::InvalidPath {
            path: raw.to_string(),
            reason: "path resolves to empty".to_string(),
        });
    }

    let mut segments = Vec::new();
    for seg in stripped.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(HarnessError::InvalidPath {
                path: raw.to_string(),
                reason: format!("disallowed path segment `{seg}`"),
            });
        }
        if seg != seg.trim() {
            return Err(HarnessError::InvalidPath {
                path: raw.to_string(),
                reason: format!("segment `{seg}` contains leading or trailing whitespace"),
            });
        }
        segments.push(seg);
    }

    Ok(segments.join("/"))
}

impl SurfaceSpec {
    /// Normalize and classify a path against this surface allowlist.
    pub fn classify(&self, raw_rel: &str) -> Result<(String, PathKind), HarnessError> {
        let rel = normalize_rel(raw_rel)?;
        if rel == self.always_on_file {
            return Ok((rel, PathKind::AlwaysOn));
        }
        if rel == self.hooks_file {
            return Ok((rel, PathKind::HooksConfig));
        }

        let pats = patterns();
        if let Some(caps) = pats.skill_doc.captures(&rel) {
            let name = caps[1].to_string();
            return Ok((rel, PathKind::SkillDoc { name }));
        }
        if let Some(caps) = pats.skill_script.captures(&rel) {
            let skill = caps[1].to_string();
            let file = caps[2].to_string();
            return Ok((rel, PathKind::SkillScript { skill, file }));
        }
        if let Some(caps) = pats.script.captures(&rel) {
            let file = caps[1].to_string();
            let stem = file.split('.').next().unwrap_or("");
            if RESERVED_SCRIPT_STEMS.contains(&stem) {
                return Err(HarnessError::InvalidPath {
                    path: rel,
                    reason: format!("script name `{file}` shadows a reserved command"),
                });
            }
            return Ok((rel, PathKind::Script { file }));
        }
        if let Some(caps) = pats.sub_agent.captures(&rel) {
            let name = caps[1].to_string();
            return Ok((rel, PathKind::SubAgent { name }));
        }

        Err(HarnessError::DisallowedPath { path: rel })
    }

    /// Non-throwing predicate checking whether a path is permitted on this surface.
    pub fn is_allowed(&self, raw_rel: &str) -> bool {
        self.classify(raw_rel).is_ok()
    }
}
