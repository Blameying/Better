use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::error::HarnessError;
use crate::frontmatter::{parse_skill_doc, parse_sub_agent_doc};
use crate::hooks_schema::HooksConfig;
use crate::spec::{IGNORED_METADATA_FILES, PathKind, SurfaceSpec};
use crate::tree::{HarnessTree, ensure_dir_not_symlink, read_bounded_utf8, rel_path_strict};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationSeverity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub path: String,
    pub code: String,
    pub severity: ValidationSeverity,
    pub message: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn is_valid(&self) -> bool {
        self.error_count() == 0
    }

    pub fn error_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Warning)
            .count()
    }

    pub fn push_error(
        &mut self,
        path: impl Into<String>,
        code: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.issues.push(ValidationIssue {
            path: path.into(),
            code: code.into(),
            severity: ValidationSeverity::Error,
            message: message.into(),
        });
    }

    pub fn push_warning(
        &mut self,
        path: impl Into<String>,
        code: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.issues.push(ValidationIssue {
            path: path.into(),
            code: code.into(),
            severity: ValidationSeverity::Warning,
            message: message.into(),
        });
    }

    pub fn format_human(&self) -> String {
        if self.issues.is_empty() {
            return "OK (0 errors, 0 warnings)".to_string();
        }
        let mut out = String::new();
        for issue in &self.issues {
            let tag = match issue.severity {
                ValidationSeverity::Error => "ERROR",
                ValidationSeverity::Warning => "WARN ",
            };
            out.push_str(&format!(
                "[{tag}] {} ({}): {}\n",
                issue.path, issue.code, issue.message
            ));
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidationOptions {
    /// Run external syntax checks (`bash -n` for `.sh`, `python3` `compile(..., 'exec')` for `.py`).
    pub check_script_syntax: bool,
}

impl Default for ValidationOptions {
    fn default() -> Self {
        Self {
            check_script_syntax: true,
        }
    }
}

/// Validate an in-memory `HarnessTree` against `SurfaceSpec`.
pub fn validate_tree(
    tree: &HarnessTree,
    spec: &SurfaceSpec,
    opts: ValidationOptions,
) -> ValidationReport {
    let mut report = ValidationReport::default();

    let mut classified: Vec<(String, PathKind, &str)> = Vec::new();
    for (raw_rel, content) in &tree.files {
        match spec.classify(raw_rel) {
            Ok((norm, kind)) => {
                if norm != *raw_rel {
                    report.push_error(
                        raw_rel,
                        "PATH_NOT_NORMALIZED",
                        format!("path must be normalized as `{norm}`"),
                    );
                }
                if content.len() as u64 > spec.max_file_bytes {
                    report.push_error(
                        &norm,
                        "FILE_TOO_LARGE",
                        format!(
                            "file size {} bytes exceeds limit {} bytes",
                            content.len(),
                            spec.max_file_bytes
                        ),
                    );
                }
                classified.push((norm, kind, content.as_str()));
            }
            Err(HarnessError::DisallowedPath { path }) => {
                report.push_error(
                    path,
                    "PATH_NOT_ALLOWED",
                    "file path is outside the allowed harness surface",
                );
            }
            Err(err) => {
                report.push_error(raw_rel, "PATH_INVALID", err.to_string());
            }
        }
    }

    match tree.files.get(&spec.always_on_file) {
        None => {
            report.push_error(
                &spec.always_on_file,
                "ALWAYS_ON_MISSING",
                format!(
                    "required always-on instruction file `{}` is missing",
                    spec.always_on_file
                ),
            );
        }
        Some(content) => {
            if content.trim().is_empty() {
                report.push_error(
                    &spec.always_on_file,
                    "ALWAYS_ON_EMPTY",
                    "always-on instruction file cannot be empty",
                );
            }
            let char_count = content.chars().count();
            if char_count > spec.always_on_max_chars {
                report.push_error(
                    &spec.always_on_file,
                    "ALWAYS_ON_TOO_LONG",
                    format!(
                        "always-on file has {char_count} chars, exceeding cap of {} chars; move details into skills/ or scripts/",
                        spec.always_on_max_chars
                    ),
                );
            }
        }
    }

    let skill_dirs: BTreeSet<String> = classified
        .iter()
        .filter_map(|(_, kind, _)| match kind {
            PathKind::SkillDoc { name } => Some(name.clone()),
            _ => None,
        })
        .collect();

    let mut skill_deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut skill_paths: BTreeMap<String, String> = BTreeMap::new();

    for (rel, kind, content) in &classified {
        match kind {
            PathKind::AlwaysOn => {}
            PathKind::SkillDoc { name } => {
                skill_paths.insert(name.clone(), rel.clone());
                let deps = validate_skill_doc(rel, name, content, &skill_dirs, tree, spec, &mut report);
                skill_deps.insert(name.clone(), deps);
            }
            PathKind::SkillScript { skill, .. } => {
                if !skill_dirs.contains(skill) {
                    report.push_error(
                        rel,
                        "ORPHAN_SKILL_SCRIPT",
                        format!(
                            "script belongs to skill `{skill}`, but `skills/{skill}/SKILL.md` does not exist"
                        ),
                    );
                }
                if opts.check_script_syntax {
                    check_script_syntax(rel, content, &mut report);
                }
            }
            PathKind::Script { .. } => {
                if opts.check_script_syntax {
                    check_script_syntax(rel, content, &mut report);
                }
            }
            PathKind::HooksConfig => {
                validate_hooks_toml(rel, content, tree, spec, &mut report);
            }
            PathKind::SubAgent { name } => {
                validate_sub_agent_doc(rel, name, content, &mut report);
            }
        }
    }

    detect_skill_dependency_cycles(&skill_deps, &skill_paths, &mut report);

    report
}

/// Scan a directory on disk and collect ALL path, symlink, UTF-8, size, depth, and content validation
/// issues into a single `ValidationReport`.
pub fn validate_dir(
    root: &Path,
    spec: &SurfaceSpec,
    opts: ValidationOptions,
) -> Result<(HarnessTree, ValidationReport), HarnessError> {
    ensure_dir_not_symlink(root)?;

    let mut tree = HarnessTree::default();
    let mut pre_report = ValidationReport::default();
    scan_dir_collecting_issues(root, root, 0, spec, &mut tree, &mut pre_report)?;

    let mut report = validate_tree(&tree, spec, opts);
    pre_report.issues.append(&mut report.issues);
    Ok((tree, pre_report))
}

fn scan_dir_collecting_issues(
    root: &Path,
    dir: &Path,
    depth: usize,
    spec: &SurfaceSpec,
    tree: &mut HarnessTree,
    report: &mut ValidationReport,
) -> Result<(), HarnessError> {
    if depth > spec.max_dir_depth {
        let rel_display = dir
            .strip_prefix(root)
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| dir.display().to_string());
        report.push_error(
            rel_display,
            "DEPTH_EXCEEDED",
            format!("directory nesting exceeds maximum depth {}", spec.max_dir_depth),
        );
        return Ok(());
    }

    let mut entries: Vec<_> = fs::read_dir(dir)
        .map_err(|e| HarnessError::io(dir, e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| HarnessError::io(dir, e))?;
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let name_os = entry.file_name();
        if let Some(name) = name_os.to_str()
            && IGNORED_METADATA_FILES.contains(&name)
        {
            continue;
        }
        let path = entry.path();
        let rel_path = path.strip_prefix(root).unwrap_or(&path);
        let rel_display = rel_path.display().to_string();

        let meta = fs::symlink_metadata(&path).map_err(|e| HarnessError::io(&path, e))?;
        if meta.file_type().is_symlink() {
            report.push_error(
                rel_display,
                "SYMLINK_FORBIDDEN",
                "symbolic links are not permitted inside a harness tree",
            );
            continue;
        }
        if meta.is_dir() {
            scan_dir_collecting_issues(root, &path, depth + 1, spec, tree, report)?;
            continue;
        }
        if !meta.is_file() {
            report.push_error(
                rel_display,
                "NON_REGULAR_FILE",
                "only regular files are permitted inside a harness tree",
            );
            continue;
        }

        let rel_strict = match rel_path_strict(rel_path) {
            Ok(s) => s,
            Err(err) => {
                report.push_error(rel_display, "PATH_INVALID", err.to_string());
                continue;
            }
        };

        let (rel, _) = match spec.classify(&rel_strict) {
            Ok(v) => v,
            Err(HarnessError::DisallowedPath { path }) => {
                report.push_error(
                    path,
                    "PATH_NOT_ALLOWED",
                    "file path is outside the allowed harness surface",
                );
                continue;
            }
            Err(err) => {
                report.push_error(rel_strict, "PATH_INVALID", err.to_string());
                continue;
            }
        };

        match read_bounded_utf8(&path, &rel, spec.max_file_bytes) {
            Ok(content) => {
                if tree.files.insert(rel.clone(), content).is_some() {
                    report.push_error(
                        rel,
                        "DUPLICATE_PATH",
                        "duplicate normalized path in harness directory",
                    );
                }
            }
            Err(HarnessError::FileTooLarge { size, limit, .. }) => {
                report.push_error(
                    &rel,
                    "FILE_TOO_LARGE",
                    format!("file size {size} bytes exceeds limit {limit} bytes"),
                );
            }
            Err(HarnessError::InvalidUtf8 { .. }) => {
                report.push_error(rel, "INVALID_UTF8", "file must be valid UTF-8 text");
            }
            Err(HarnessError::InvalidPath { reason, .. }) => {
                report.push_error(rel, "NON_REGULAR_FILE", reason);
            }
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

fn validate_skill_doc(
    rel: &str,
    dir_name: &str,
    content: &str,
    skill_dirs: &BTreeSet<String>,
    tree: &HarnessTree,
    spec: &SurfaceSpec,
    report: &mut ValidationReport,
) -> Vec<String> {
    let mut skill_refs = Vec::new();
    match parse_skill_doc(content) {
        Err(reason) => {
            report.push_error(rel, "SKILL_FRONTMATTER_INVALID", reason);
        }
        Ok((meta, body)) => {
            if meta.name.trim().is_empty() {
                report.push_error(rel, "SKILL_NAME_EMPTY", "frontmatter `name` cannot be empty");
            } else if meta.name != dir_name {
                report.push_error(
                    rel,
                    "SKILL_NAME_MISMATCH",
                    format!(
                        "frontmatter `name` (`{}`) must match directory name (`{dir_name}`)",
                        meta.name
                    ),
                );
            }
            if meta.description.trim().is_empty() {
                report.push_error(
                    rel,
                    "SKILL_DESCRIPTION_EMPTY",
                    "frontmatter `description` cannot be empty",
                );
            }
            if meta.triggers.is_empty() || meta.triggers.iter().all(|t| t.trim().is_empty()) {
                report.push_error(
                    rel,
                    "SKILL_TRIGGERS_EMPTY",
                    "frontmatter `triggers` must include at least one non-empty trigger condition",
                );
            }
            if body.trim().is_empty() {
                report.push_error(
                    rel,
                    "SKILL_BODY_EMPTY",
                    "skill document body cannot be empty",
                );
            }

            let mut seen_req = BTreeSet::new();
            for raw_req in &meta.requires {
                let req = raw_req.trim();
                if req.is_empty()
                    || req.chars().any(|c| c.is_control())
                    || req.contains('\\')
                {
                    report.push_error(
                        rel,
                        "SKILL_REQUIRE_INVALID",
                        format!("invalid `requires` dependency `{raw_req}`"),
                    );
                    continue;
                }
                if req.contains('/') {
                    match spec.classify(req) {
                        Ok((norm, PathKind::Script { .. } | PathKind::SkillScript { .. })) => {
                            if !seen_req.insert(format!("script:{norm}")) {
                                continue;
                            }
                            if !tree.files.contains_key(&norm) {
                                report.push_error(
                                    rel,
                                    "SKILL_REQUIRE_MISSING",
                                    format!(
                                        "required script `{norm}` does not exist in harness tree"
                                    ),
                                );
                            }
                        }
                        Ok((_, PathKind::SkillDoc { name: target_skill })) => {
                            if !seen_req.insert(format!("skill:{target_skill}")) {
                                continue;
                            }
                            if target_skill == dir_name {
                                report.push_error(
                                    rel,
                                    "SKILL_REQUIRE_CYCLE",
                                    format!("skill `{dir_name}` cannot require itself"),
                                );
                            } else if !skill_dirs.contains(&target_skill) {
                                report.push_error(
                                    rel,
                                    "SKILL_REQUIRE_MISSING",
                                    format!(
                                        "required skill `{target_skill}` does not exist in harness tree"
                                    ),
                                );
                            } else {
                                skill_refs.push(target_skill);
                            }
                        }
                        _ => {
                            report.push_error(
                                rel,
                                "SKILL_REQUIRE_INVALID",
                                format!(
                                    "required dependency `{req}` must be a skill name or harness script path"
                                ),
                            );
                        }
                    }
                } else {
                    match spec.classify(&format!("skills/{req}/SKILL.md")) {
                        Ok((_, PathKind::SkillDoc { name: target_skill })) => {
                            if !seen_req.insert(format!("skill:{target_skill}")) {
                                continue;
                            }
                            if target_skill == dir_name {
                                report.push_error(
                                    rel,
                                    "SKILL_REQUIRE_CYCLE",
                                    format!("skill `{dir_name}` cannot require itself"),
                                );
                            } else if !skill_dirs.contains(&target_skill) {
                                report.push_error(
                                    rel,
                                    "SKILL_REQUIRE_MISSING",
                                    format!(
                                        "required skill `{target_skill}` does not exist in harness tree"
                                    ),
                                );
                            } else {
                                skill_refs.push(target_skill);
                            }
                        }
                        _ => {
                            report.push_error(
                                rel,
                                "SKILL_REQUIRE_INVALID",
                                format!("invalid `requires` dependency `{raw_req}`"),
                            );
                        }
                    }
                }
            }
        }
    }
    skill_refs
}

/// Detect directed cycles across skill `requires` dependencies via 3-color DFS.
fn detect_skill_dependency_cycles(
    deps: &BTreeMap<String, Vec<String>>,
    skill_paths: &BTreeMap<String, String>,
    report: &mut ValidationReport,
) {
    // 0 = unvisited, 1 = visiting (on stack), 2 = visited
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    let mut stack: Vec<&str> = Vec::new();
    let mut reported: BTreeSet<String> = BTreeSet::new();

    fn dfs<'a>(
        node: &'a str,
        deps: &'a BTreeMap<String, Vec<String>>,
        skill_paths: &BTreeMap<String, String>,
        state: &mut BTreeMap<&'a str, u8>,
        stack: &mut Vec<&'a str>,
        reported: &mut BTreeSet<String>,
        report: &mut ValidationReport,
    ) {
        state.insert(node, 1);
        stack.push(node);
        if let Some(children) = deps.get(node) {
            for child in children {
                match state.get(child.as_str()).copied().unwrap_or(0) {
                    0 => dfs(child, deps, skill_paths, state, stack, reported, report),
                    1 => {
                        if let Some(pos) = stack.iter().position(|&n| n == child.as_str()) {
                            let mut cycle: Vec<&str> = stack[pos..].to_vec();
                            cycle.push(child.as_str());
                            let cycle_str = cycle.join(" -> ");
                            if reported.insert(cycle_str.clone()) {
                                let path = skill_paths
                                    .get(node)
                                    .cloned()
                                    .unwrap_or_else(|| format!("skills/{node}/SKILL.md"));
                                report.push_error(
                                    path,
                                    "SKILL_REQUIRE_CYCLE",
                                    format!("cyclic skill dependency detected: {cycle_str}"),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(node, 2);
    }

    for node in deps.keys() {
        if state.get(node.as_str()).copied().unwrap_or(0) == 0 {
            dfs(
                node.as_str(),
                deps,
                skill_paths,
                &mut state,
                &mut stack,
                &mut reported,
                report,
            );
        }
    }
}

fn validate_sub_agent_doc(rel: &str, dir_name: &str, content: &str, report: &mut ValidationReport) {
    match parse_sub_agent_doc(content) {
        Err(reason) => {
            report.push_error(rel, "SUBAGENT_FRONTMATTER_INVALID", reason);
        }
        Ok((meta, body)) => {
            if meta.name.trim().is_empty() {
                report.push_error(
                    rel,
                    "SUBAGENT_NAME_EMPTY",
                    "frontmatter `name` cannot be empty",
                );
            } else if meta.name != dir_name {
                report.push_error(
                    rel,
                    "SUBAGENT_NAME_MISMATCH",
                    format!(
                        "frontmatter `name` (`{}`) must match directory name (`{dir_name}`)",
                        meta.name
                    ),
                );
            }
            if meta.description.trim().is_empty() {
                report.push_error(
                    rel,
                    "SUBAGENT_DESCRIPTION_EMPTY",
                    "frontmatter `description` cannot be empty",
                );
            }
            match meta.max_turns {
                None => {
                    report.push_error(
                        rel,
                        "SUBAGENT_MAX_TURNS_MISSING",
                        "frontmatter `max_turns` is required for sub-agents",
                    );
                }
                Some(0) => {
                    report.push_error(
                        rel,
                        "SUBAGENT_MAX_TURNS_INVALID",
                        "frontmatter `max_turns` must be >= 1",
                    );
                }
                Some(_) => {}
            }
            if let Some(ref provider) = meta.provider {
                let norm = provider.trim().to_ascii_lowercase();
                let valid = !norm.is_empty()
                    && !provider.chars().any(|c| c.is_control())
                    && matches!(
                        norm.as_str(),
                        "deepseek"
                            | "openai"
                            | "anthropic"
                            | "openrouter"
                            | "gemini"
                            | "kimi"
                            | "zhipu"
                            | "qwen"
                            | "openai-chat"
                            | "chat"
                            | "openai-responses"
                            | "responses"
                            | "claude"
                    );
                if !valid {
                    report.push_error(
                        rel,
                        "SUBAGENT_PROVIDER_INVALID",
                        format!(
                            "invalid sub-agent `provider` value `{provider}` (expected a known service preset or protocol name)"
                        ),
                    );
                }
            }
            if let Some(ref model) = meta.model
                && (model.trim().is_empty() || model.chars().any(|c| c.is_control()))
            {
                report.push_error(
                    rel,
                    "SUBAGENT_MODEL_INVALID",
                    format!("invalid sub-agent `model` value `{model}`"),
                );
            }
            if let Some(ref iso) = meta.isolation {
                let norm_iso = iso.trim().to_ascii_lowercase();
                if !matches!(norm_iso.as_str(), "inherit" | "worktree") {
                    report.push_error(
                        rel,
                        "SUBAGENT_ISOLATION_INVALID",
                        format!(
                            "invalid sub-agent `isolation` value `{iso}` (expected `inherit` or `worktree`)"
                        ),
                    );
                }
            }
            if let Some(cost) = meta.max_cost_usd
                && (!cost.is_finite() || cost <= 0.0)
            {
                report.push_error(
                    rel,
                    "SUBAGENT_MAX_COST_INVALID",
                    format!("frontmatter `max_cost_usd` must be finite and > 0 (got {cost})"),
                );
            }
            for (field, list) in [
                ("tools", &meta.tools),
                ("disallowed_tools", &meta.disallowed_tools),
            ] {
                for tool in list {
                    let t = tool.trim();
                    let valid = !t.is_empty()
                        && t.chars()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
                    if !valid {
                        report.push_error(
                            rel,
                            "SUBAGENT_TOOL_INVALID",
                            format!("invalid tool name `{tool}` in `{field}`"),
                        );
                    }
                }
            }
            if body.trim().is_empty() {
                report.push_error(
                    rel,
                    "SUBAGENT_BODY_EMPTY",
                    "sub-agent document body cannot be empty",
                );
            }
        }
    }
}

fn validate_hooks_toml(
    rel: &str,
    content: &str,
    tree: &HarnessTree,
    spec: &SurfaceSpec,
    report: &mut ValidationReport,
) {
    let cfg = match HooksConfig::parse_toml(content) {
        Ok(c) => c,
        Err(err) => {
            report.push_error(rel, "HOOKS_TOML_INVALID", format!("invalid TOML: {err}"));
            return;
        }
    };

    if cfg.limits.default_timeout_ms == 0
        || cfg.limits.default_timeout_ms > spec.max_hook_timeout_ms
    {
        report.push_error(
            rel,
            "HOOK_TIMEOUT_OUT_OF_RANGE",
            format!(
                "`limits.default_timeout_ms` ({}) must be in 1..={}",
                cfg.limits.default_timeout_ms, spec.max_hook_timeout_ms
            ),
        );
    }
    if cfg.limits.max_post_turn_retries > spec.max_post_turn_retries {
        report.push_error(
            rel,
            "HOOK_RETRIES_OUT_OF_RANGE",
            format!(
                "`limits.max_post_turn_retries` ({}) exceeds maximum {}",
                cfg.limits.max_post_turn_retries, spec.max_post_turn_retries
            ),
        );
    }

    let mut seen_pre = BTreeSet::new();
    for rule in &cfg.pre_bash {
        check_rule_name(rel, "pre_bash", &rule.name, &mut seen_pre, report);
        check_timeout(rel, &rule.name, rule.timeout_ms, spec, report);
        if let Some(pat) = &rule.pattern {
            check_regex(rel, &rule.name, pat, report);
        }
        if rule.pattern.is_none() && rule.command.is_none() {
            report.push_error(
                rel,
                "HOOK_RULE_INCOMPLETE",
                format!(
                    "pre_bash rule `{}` must define `pattern` and/or `command`",
                    rule.name
                ),
            );
        }
        if rule.command.is_none() && rule.action.is_none() {
            report.push_error(
                rel,
                "HOOK_ACTION_MISSING",
                format!(
                    "pre_bash rule `{}` has no `command` and must define `action` (`block` or `allow`)",
                    rule.name
                ),
            );
        }
        if rule.command.is_some() && rule.action.is_some() {
            report.push_error(
                rel,
                "HOOK_ACTION_AMBIGUOUS",
                format!(
                    "pre_bash rule `{}` cannot set both `command` and `action`",
                    rule.name
                ),
            );
        }
        if let Some(cmd) = &rule.command {
            check_hook_command_ref(rel, &rule.name, cmd, tree, spec, report);
        }
    }

    let mut seen_post = BTreeSet::new();
    for rule in &cfg.post_bash {
        check_rule_name(rel, "post_bash", &rule.name, &mut seen_post, report);
        check_timeout(rel, &rule.name, rule.timeout_ms, spec, report);
        if let Some(pat) = &rule.pattern {
            check_regex(rel, &rule.name, pat, report);
        }
        check_hook_command_ref(rel, &rule.name, &rule.command, tree, spec, report);
    }

    let mut seen_turn = BTreeSet::new();
    for rule in &cfg.post_turn {
        check_rule_name(rel, "post_turn", &rule.name, &mut seen_turn, report);
        check_timeout(rel, &rule.name, rule.timeout_ms, spec, report);
        check_hook_command_ref(rel, &rule.name, &rule.command, tree, spec, report);
    }
}

fn check_rule_name(
    rel: &str,
    phase: &str,
    name: &str,
    seen: &mut BTreeSet<String>,
    report: &mut ValidationReport,
) {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        report.push_error(
            rel,
            "HOOK_NAME_EMPTY",
            format!("{phase} rule has empty `name`"),
        );
    } else if !seen.insert(trimmed.to_string()) {
        report.push_error(
            rel,
            "HOOK_NAME_DUPLICATE",
            format!("duplicate {phase} rule name `{trimmed}`"),
        );
    }
}

fn check_timeout(
    rel: &str,
    rule_name: &str,
    timeout_ms: Option<u64>,
    spec: &SurfaceSpec,
    report: &mut ValidationReport,
) {
    if let Some(ms) = timeout_ms
        && (ms == 0 || ms > spec.max_hook_timeout_ms)
    {
        report.push_error(
            rel,
            "HOOK_TIMEOUT_OUT_OF_RANGE",
            format!(
                "rule `{rule_name}` timeout_ms ({ms}) must be in 1..={}",
                spec.max_hook_timeout_ms
            ),
        );
    }
}

fn check_regex(rel: &str, rule_name: &str, pattern: &str, report: &mut ValidationReport) {
    if pattern.trim().is_empty() {
        report.push_error(
            rel,
            "HOOK_PATTERN_EMPTY",
            format!("rule `{rule_name}` has empty regex `pattern`"),
        );
        return;
    }
    if let Err(err) = Regex::new(pattern) {
        report.push_error(
            rel,
            "HOOK_REGEX_INVALID",
            format!("rule `{rule_name}` has invalid regex `{pattern}`: {err}"),
        );
    }
}

fn check_hook_command_ref(
    rel: &str,
    rule_name: &str,
    cmd: &str,
    tree: &HarnessTree,
    spec: &SurfaceSpec,
    report: &mut ValidationReport,
) {
    if cmd.trim().is_empty() {
        report.push_error(
            rel,
            "HOOK_COMMAND_EMPTY",
            format!("rule `{rule_name}` has empty `command`"),
        );
        return;
    }
    if cmd.chars().any(|c| c.is_control()) {
        report.push_error(
            rel,
            "HOOK_COMMAND_UNSAFE",
            format!("rule `{rule_name}` command contains control characters or newlines"),
        );
        return;
    }
    for forbidden in [";", "|", "&", "`", "$(", "<", ">"] {
        if cmd.contains(forbidden) {
            report.push_error(
                rel,
                "HOOK_COMMAND_UNSAFE",
                format!(
                    "rule `{rule_name}` command contains disallowed shell metacharacter `{forbidden}`; move multi-step logic into a harness script"
                ),
            );
            return;
        }
    }

    for token in cmd.split_whitespace() {
        let mut candidate = token.trim_matches(['"', '\'']);
        if candidate.split('/').any(|seg| seg == "..") {
            report.push_error(
                rel,
                "HOOK_COMMAND_PATH_ESCAPE",
                format!("rule `{rule_name}` command contains parent traversal `..` in `{token}`"),
            );
            continue;
        }
        if let Some(rest) = candidate.strip_prefix("$BETTER_HARNESS_DIR/") {
            candidate = rest;
        } else if let Some(rest) = candidate.strip_prefix("${BETTER_HARNESS_DIR}/") {
            candidate = rest;
        }
        while let Some(rest) = candidate.strip_prefix("./") {
            candidate = rest;
        }
        if candidate.starts_with("scripts/") || candidate.starts_with("skills/") {
            if !tree.files.contains_key(candidate) {
                report.push_error(
                    rel,
                    "HOOK_SCRIPT_MISSING",
                    format!(
                        "rule `{rule_name}` references harness script `{candidate}` which does not exist in the tree"
                    ),
                );
            } else {
                match spec.classify(candidate) {
                    Ok((_, PathKind::Script { .. } | PathKind::SkillScript { .. })) => {}
                    _ => {
                        report.push_error(
                            rel,
                            "HOOK_SCRIPT_INVALID_KIND",
                            format!(
                                "rule `{rule_name}` references `{candidate}`, which is not an executable harness script"
                            ),
                        );
                    }
                }
            }
        }
    }
}

fn check_script_syntax(rel: &str, content: &str, report: &mut ValidationReport) {
    if rel.ends_with(".sh") {
        let tmp = match tempfile::Builder::new().suffix(".sh").tempfile() {
            Ok(t) => t,
            Err(err) => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    format!("could not create temp file for shell syntax check: {err}"),
                );
                return;
            }
        };
        if let Err(err) = fs::write(tmp.path(), content.as_bytes()) {
            report.push_warning(
                rel,
                "SYNTAX_CHECK_SKIPPED",
                format!("could not write temp file for shell syntax check: {err}"),
            );
            return;
        }
        match Command::new("bash").arg("-n").arg(tmp.path()).output() {
            Ok(out) if !out.status.success() => {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                report.push_error(
                    rel,
                    "SCRIPT_SYNTAX_ERROR",
                    format!("bash syntax check failed: {stderr}"),
                );
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    "bash not found in PATH; skipped shell syntax check",
                );
            }
            Err(err) => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    format!("could not run bash syntax check: {err}"),
                );
            }
        }
    } else if rel.ends_with(".py") {
        let tmp = match tempfile::Builder::new().suffix(".py").tempfile() {
            Ok(t) => t,
            Err(err) => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    format!("could not create temp file for Python syntax check: {err}"),
                );
                return;
            }
        };
        if let Err(err) = fs::write(tmp.path(), content.as_bytes()) {
            report.push_warning(
                rel,
                "SYNTAX_CHECK_SKIPPED",
                format!("could not write temp file for Python syntax check: {err}"),
            );
            return;
        }
        match Command::new("python3")
            .args([
                "-c",
                "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')",
            ])
            .arg(tmp.path())
            .output()
        {
            Ok(out) if !out.status.success() => {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                report.push_error(
                    rel,
                    "SCRIPT_SYNTAX_ERROR",
                    format!("python3 syntax check failed: {stderr}"),
                );
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    "python3 not found in PATH; skipped Python syntax check",
                );
            }
            Err(err) => {
                report.push_warning(
                    rel,
                    "SYNTAX_CHECK_SKIPPED",
                    format!("could not run python3 syntax check: {err}"),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_sub_agent_provider_field() {
        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "sub_agents/good-agent/AGENT.md",
            "---\nname: good-agent\ndescription: Valid cross-provider agent\nmax_turns: 10\nprovider: anthropic\nmodel: claude-sonnet-4-6\n---\nInstructions.\n",
        )
        .unwrap();
        let ok_report = validate_tree(
            &tree,
            &SurfaceSpec::default(),
            ValidationOptions {
                check_script_syntax: false,
            },
        );
        assert!(ok_report.is_valid(), "unexpected errors: {}", ok_report.format_human());

        tree.insert(
            "sub_agents/bad-agent/AGENT.md",
            "---\nname: bad-agent\ndescription: Invalid provider agent\nmax_turns: 10\nprovider: https://evil.example\n---\nInstructions.\n",
        )
        .unwrap();
        let bad_report = validate_tree(
            &tree,
            &SurfaceSpec::default(),
            ValidationOptions {
                check_script_syntax: false,
            },
        );
        assert!(!bad_report.is_valid());
        assert!(
            bad_report
                .issues
                .iter()
                .any(|i| i.code == "SUBAGENT_PROVIDER_INVALID"),
            "expected SUBAGENT_PROVIDER_INVALID, got: {}",
            bad_report.format_human()
        );
    }
}
