//! Shared popup/inline completion engine for `@` workspace file path completion
//! and `/` Harness Skills + slash-command completion.
//!
//! Used by both `better-tui` (floating Ratatui popup) and `better-cli` (inline REPL menu).

use better_harness::{HarnessTree, PathKind, SurfaceSpec, parse_skill_doc};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Maximum files indexed per workspace to keep completion snappy in huge repositories.
pub const MAX_INDEXED_FILES: usize = 10_000;
/// Maximum entries inspected in a single external directory scan (`@../`, `@/`, `@~/`).
const MAX_EXTERNAL_DIR_ENTRIES: usize = 2_000;
/// Maximum external directories retained in [`ExternalDirCache`].
const EXTERNAL_DIR_CACHE_CAPACITY: usize = 32;
/// Maximum directory depth when falling back to non-Git recursive traversal.
const MAX_WALK_DEPTH: usize = 8;
/// How long a cached workspace file index stays fresh before triggering a background refresh.
pub const FILE_INDEX_TTL: Duration = Duration::from_secs(5);

const FALLBACK_SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".better",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".next",
    ".cache",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionTriggerKind {
    /// `@path` workspace file/directory reference.
    File,
    /// `/skill` or line-start `/command`.
    Slash,
}

/// Active completion trigger detected immediately before the input cursor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionTrigger {
    pub kind: CompletionTriggerKind,
    /// Byte offset of `@` or `/` in the input string.
    pub start_byte: usize,
    /// Byte offset of the cursor (end of the active query).
    pub end_byte: usize,
    /// Query substring after `@` (with optional leading `"` stripped) or `/`.
    pub query: String,
    /// True when `/` is the very first token on the input line (enables built-in commands).
    pub at_line_start: bool,
    /// True when the `@` reference opened with a double quote (`@"path...`).
    pub quoted: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionItemKind {
    Directory,
    File,
    Skill,
    Command,
}

/// A single candidate returned by the completion engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionItem {
    pub kind: CompletionItemKind,
    /// Primary text shown in the popup list (e.g. `crates/better-tui/`, `/code-check`).
    pub label: String,
    /// Replacement text substituted into `trigger.start_byte..replace_end`.
    pub insert_text: String,
    /// Secondary metadata shown on the right (parent folder, `"dir"`, or skill/command description).
    pub detail: String,
    /// Keep completion open after accepting (used when descending into a directory).
    pub continue_completion: bool,
    /// Append a trailing space after `insert_text` when not already followed by whitespace.
    pub append_space: bool,
    /// Character indices inside `label` matching the query (for UI highlighting).
    pub match_positions: Vec<usize>,
}

/// Built-in slash command definition supplied by a frontend (TUI or REPL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandEntry {
    pub cmd: &'static str,
    pub desc: &'static str,
    pub takes_arg: bool,
}

/// Metadata for a loaded Harness Skill (`skills/<name>/SKILL.md`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub rel_path: String,
    pub triggers: Vec<String>,
}

/// Strip ANSI CSI/OSC/DCS escape sequences and C0/C1 control characters, flattening to a single line.
pub fn sanitize_terminal_text(raw: &str) -> String {
    crate::text::sanitize_terminal_multiline(raw, " ").replace('\n', " ")
}

/// Indexed catalog of Harness Skills available inside a session.
#[derive(Debug, Clone, Default)]
pub struct SkillCatalog {
    entries: Vec<SkillEntry>,
}

impl SkillCatalog {
    /// Extract all valid `skills/<name>/SKILL.md` entries from a session's `HarnessTree`.
    pub fn from_harness_tree(tree: Option<&HarnessTree>) -> Self {
        let Some(tree) = tree else {
            return Self::default();
        };
        let spec = SurfaceSpec::default();
        let mut entries = Vec::new();
        for (rel, content) in &tree.files {
            let Ok((_, PathKind::SkillDoc { name })) = spec.classify(rel) else {
                continue;
            };
            let (desc, triggers) = match parse_skill_doc(content) {
                Ok((meta, _)) => (
                    sanitize_terminal_text(&meta.description).trim().to_string(),
                    meta.triggers
                        .into_iter()
                        .map(|t| sanitize_terminal_text(&t).trim().to_string())
                        .filter(|t| !t.is_empty())
                        .collect(),
                ),
                Err(_) => (String::new(), Vec::new()),
            };
            entries.push(SkillEntry {
                name: sanitize_terminal_text(&name).trim().to_string(),
                description: desc,
                rel_path: rel.clone(),
                triggers,
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Self { entries }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn entries(&self) -> &[SkillEntry] {
        &self.entries
    }

    pub fn get(&self, name: &str) -> Option<&SkillEntry> {
        let low = name.trim().to_ascii_lowercase();
        self.entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(&low))
    }

    /// Check whether `prompt` begins with a valid `/skill-name` token (respecting punctuation
    /// boundaries such as `/code-check, ...` or `/code-check：...`, while rejecting paths like
    /// `/test.sh` or `/usr/bin`).
    pub fn leading_skill_token(&self, prompt: &str) -> Option<&SkillEntry> {
        let trimmed = prompt.trim_start();
        if !trimmed.starts_with('/') {
            return None;
        }
        let (candidate, _) = parse_skill_token_at(trimmed, 0)?;
        self.get(candidate)
    }

    /// Build ranked completion candidates for a `/` trigger.
    /// Built-in commands always take precedence over colliding skill names when `include_commands`
    /// is true so a skill can never shadow `/quit` or `/help`.
    pub fn complete_slash(
        &self,
        query: &str,
        commands: &[SlashCommandEntry],
        include_commands: bool,
        limit: usize,
    ) -> Vec<CompletionItem> {
        if limit == 0 {
            return Vec::new();
        }
        let reserved_cmds: HashSet<String> = if include_commands {
            commands
                .iter()
                .map(|c| {
                    c.cmd
                        .strip_prefix('/')
                        .unwrap_or(c.cmd)
                        .to_ascii_lowercase()
                })
                .collect()
        } else {
            HashSet::new()
        };

        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            let mut out = Vec::new();
            if include_commands {
                for cmd in commands {
                    out.push(command_to_item(cmd, Vec::new()));
                }
            }
            for skill in &self.entries {
                if reserved_cmds.contains(&skill.name.to_ascii_lowercase()) {
                    continue;
                }
                out.push(skill_to_item(skill, Vec::new()));
            }
            out.truncate(limit);
            return out;
        }

        let needle_chars: Vec<char> = q.chars().collect();
        let mut scored: Vec<(i32, usize, String, CompletionItem)> = Vec::new();
        if include_commands {
            for cmd in commands {
                let (bare, shift) = match cmd.cmd.strip_prefix('/') {
                    Some(b) => (b, 1usize),
                    None => (cmd.cmd, 0usize),
                };
                if let Some((score, positions)) = fuzzy_score_with_positions(bare, &needle_chars) {
                    let shifted: Vec<usize> = positions.into_iter().map(|i| i + shift).collect();
                    scored.push((
                        score + 16,
                        bare.len(),
                        cmd.cmd.to_string(),
                        command_to_item(cmd, shifted),
                    ));
                }
            }
        }
        for skill in &self.entries {
            if reserved_cmds.contains(&skill.name.to_ascii_lowercase()) {
                continue;
            }
            if let Some((score, positions)) =
                fuzzy_score_with_positions(&skill.name, &needle_chars)
            {
                let shifted: Vec<usize> = positions.into_iter().map(|i| i + 1).collect();
                scored.push((
                    score + 10,
                    skill.name.len(),
                    format!("/{}", skill.name),
                    skill_to_item(skill, shifted),
                ));
            } else if skill
                .triggers
                .iter()
                .any(|t| t.to_ascii_lowercase().contains(&q))
            {
                scored.push((
                    35,
                    skill.name.len(),
                    format!("/{}", skill.name),
                    skill_to_item(skill, Vec::new()),
                ));
            } else if !skill.description.is_empty()
                && skill.description.to_ascii_lowercase().contains(&q)
            {
                scored.push((
                    25,
                    skill.name.len(),
                    format!("/{}", skill.name),
                    skill_to_item(skill, Vec::new()),
                ));
            }
        }

        scored.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        scored
            .into_iter()
            .take(limit)
            .map(|(_, _, _, it)| it)
            .collect()
    }

    /// Detect `/skill-name` references in a user prompt (skipping fenced code blocks and file
    /// paths like `/test.sh` or `/usr/bin`) and append an explicit instruction block pointing
    /// the Agent to `$BETTER_HARNESS_DIR/skills/<name>/SKILL.md`.
    pub fn expand_skill_references(&self, prompt: &str) -> String {
        if self.entries.is_empty() || !prompt.contains('/') {
            return prompt.to_string();
        }
        let mut matched: Vec<&SkillEntry> = Vec::new();
        let mut in_fence = false;
        let mut fence_char = '`';

        for line in prompt.split('\n') {
            let trimmed = line.trim_start();
            if let Some(fc) = detect_fence_marker(trimmed) {
                if !in_fence {
                    in_fence = true;
                    fence_char = fc;
                } else if fc == fence_char {
                    in_fence = false;
                }
                continue;
            }
            if in_fence {
                continue;
            }

            let bytes = line.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                // Skip inline code spans (`...` or ``...``) so quoted command/path literals
                // never trigger skill expansion.
                if bytes[i] == b'`' {
                    let tick_start = i;
                    while i < bytes.len() && bytes[i] == b'`' {
                        i += 1;
                    }
                    let tick_len = i - tick_start;
                    let mut closed = false;
                    while i < bytes.len() {
                        if bytes[i] == b'`' {
                            let close_start = i;
                            while i < bytes.len() && bytes[i] == b'`' {
                                i += 1;
                            }
                            if i - close_start == tick_len {
                                closed = true;
                                break;
                            }
                        } else {
                            i += 1;
                        }
                    }
                    if !closed {
                        // Unclosed backtick: resume scanning right after the opening run.
                        i = tick_start + tick_len;
                    }
                    continue;
                }
                if bytes[i] == b'/' {
                    let preceded_by_boundary = if i == 0 {
                        true
                    } else {
                        line[..i]
                            .chars()
                            .next_back()
                            .is_some_and(is_trigger_boundary_before)
                    };
                    if preceded_by_boundary
                        && let Some((candidate, end_idx)) = parse_skill_token_at(line, i)
                    {
                        if let Some(entry) = self.get(candidate)
                            && !matched.iter().any(|m| m.name == entry.name)
                        {
                            matched.push(entry);
                        }
                        i = end_idx;
                        continue;
                    }
                }
                i += 1;
            }
        }

        if matched.is_empty() {
            return prompt.to_string();
        }

        let mut out = String::with_capacity(prompt.len() + matched.len() * 128);
        out.push_str(prompt);
        out.push_str("\n\n[Referenced Harness Skills]\n");
        for entry in matched {
            if entry.description.trim().is_empty() {
                out.push_str(&format!(
                    "- `/{}`: Read and follow `$BETTER_HARNESS_DIR/{}` via bash before proceeding.\n",
                    entry.name, entry.rel_path
                ));
            } else {
                out.push_str(&format!(
                    "- `/{}`: Read and follow `$BETTER_HARNESS_DIR/{}` via bash before proceeding. ({})\n",
                    entry.name,
                    entry.rel_path,
                    entry.description.trim()
                ));
            }
        }
        out
    }
}

fn detect_fence_marker(trimmed_line: &str) -> Option<char> {
    if trimmed_line.starts_with("```") {
        Some('`')
    } else if trimmed_line.starts_with("~~~") {
        Some('~')
    } else {
        None
    }
}

/// Parse a `/skill-name` token starting at byte offset `slash_idx` in `text`.
/// Rejects path/identifier continuations (`.`, `/`, `\`, `:`, `=`, `@`, `~`) while allowing
/// whitespace, end of line, or sentence punctuation (`,`, `，`, `：`, `。`, `)`, etc.).
fn parse_skill_token_at(text: &str, slash_idx: usize) -> Option<(&str, usize)> {
    let bytes = text.as_bytes();
    if bytes.get(slash_idx) != Some(&b'/') {
        return None;
    }
    let name_start = slash_idx + 1;
    let mut name_end = name_start;
    while name_end < bytes.len() {
        let b = bytes[name_end];
        if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' {
            name_end += 1;
        } else {
            break;
        }
    }
    if name_end == name_start {
        return None;
    }
    if let Some(&next_b) = bytes.get(name_end)
        && matches!(next_b, b'.' | b'/' | b'\\' | b':' | b'=' | b'@' | b'~')
    {
        return None;
    }
    Some((&text[name_start..name_end], name_end))
}

fn command_to_item(cmd: &SlashCommandEntry, match_positions: Vec<usize>) -> CompletionItem {
    CompletionItem {
        kind: CompletionItemKind::Command,
        label: cmd.cmd.to_string(),
        insert_text: cmd.cmd.to_string(),
        detail: cmd.desc.to_string(),
        continue_completion: false,
        append_space: cmd.takes_arg,
        match_positions,
    }
}

fn skill_to_item(skill: &SkillEntry, match_positions: Vec<usize>) -> CompletionItem {
    let label = format!("/{}", skill.name);
    let detail = if skill.description.trim().is_empty() {
        format!("skill · {}", skill.rel_path)
    } else {
        skill.description.trim().to_string()
    };
    CompletionItem {
        kind: CompletionItemKind::Skill,
        label: label.clone(),
        insert_text: label,
        detail,
        continue_completion: false,
        append_space: true,
        match_positions,
    }
}

/// Cached relative file & directory index for a session's working directory.
#[derive(Debug, Clone, Default)]
pub struct WorkspaceFileIndex {
    pub files: Vec<String>,
    pub dirs: Vec<String>,
    pub built_at: Option<Instant>,
}

impl WorkspaceFileIndex {
    /// Build a fresh index from `workdir`. Prefers streaming `git ls-files` (respecting `.gitignore`
    /// and excluding unstaged deletions); falls back to a bounded BFS walk outside Git repos or when
    /// `workdir` sits inside an ignored subdirectory.
    pub fn scan_workdir(workdir: &Path) -> Self {
        let files = match scan_via_git(workdir) {
            Some(v) if !v.is_empty() => v,
            Some(_) if dir_has_visible_entries(workdir) => scan_via_walk(workdir),
            Some(empty) => empty,
            None => scan_via_walk(workdir),
        };
        Self::from_paths(files)
    }

    /// Build an index directly from a list of relative POSIX paths (filtering unsafe/control paths).
    pub fn from_paths(raw_files: Vec<String>) -> Self {
        let mut files: Vec<String> = raw_files
            .into_iter()
            .filter_map(|p| sanitize_indexed_path(&p))
            .collect();
        files.sort();
        files.dedup();
        if files.len() > MAX_INDEXED_FILES {
            files.truncate(MAX_INDEXED_FILES);
        }
        let mut dir_set = BTreeSet::new();
        for f in &files {
            let mut slice = f.as_str();
            while let Some((parent, _)) = slice.rsplit_once('/') {
                if !parent.is_empty() {
                    dir_set.insert(format!("{parent}/"));
                }
                slice = parent;
            }
        }
        Self {
            files,
            dirs: dir_set.into_iter().collect(),
            built_at: Some(Instant::now()),
        }
    }

    pub fn is_stale(&self) -> bool {
        self.built_at
            .is_none_or(|t| t.elapsed() >= FILE_INDEX_TTL)
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.dirs.is_empty()
    }

    /// Rank workspace directories and files matching `query` (after `@`).
    /// Uses a zero-allocation subsequence pre-filter and only materializes `CompletionItem`
    /// structs for the top `limit` winners.
    pub fn complete_files(&self, query: &str, limit: usize) -> Vec<CompletionItem> {
        if limit == 0 {
            return Vec::new();
        }
        let norm_raw = query.replace('\\', "/");
        let norm = norm_raw.strip_prefix("./").unwrap_or(&norm_raw);

        // Fast-path 1: empty query -> top-level dirs first, then top-level files, then nested files.
        if norm.is_empty() {
            let mut out = Vec::with_capacity(limit.min(self.dirs.len() + self.files.len()));
            for d in &self.dirs {
                let inner = d.trim_end_matches('/');
                if !inner.contains('/') {
                    out.push(dir_to_item(d, Vec::new()));
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
            for f in &self.files {
                if !f.contains('/') {
                    out.push(file_to_item(f, Vec::new()));
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
            for f in &self.files {
                if f.contains('/') {
                    out.push(file_to_item(f, Vec::new()));
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
            return out;
        }

        // Fast-path 2: case-insensitive directory drilldown (`crates/better-tui/` or `SRC/`).
        if norm.ends_with('/') {
            let prefix_len = norm.chars().count();
            let prefix_positions: Vec<usize> = (0..prefix_len).collect();
            let mut out = Vec::with_capacity(limit);
            let mut deeper_files = Vec::new();
            for d in &self.dirs {
                if let Some(rest) = strip_ascii_icase_prefix(d, norm)
                    && !rest.is_empty()
                    && !rest.trim_end_matches('/').contains('/')
                {
                    out.push(dir_to_item(d, prefix_positions.clone()));
                    if out.len() >= limit {
                        return out;
                    }
                }
            }
            for f in &self.files {
                if let Some(rest) = strip_ascii_icase_prefix(f, norm) {
                    if !rest.contains('/') {
                        out.push(file_to_item(f, prefix_positions.clone()));
                        if out.len() >= limit {
                            return out;
                        }
                    } else if deeper_files.len() < limit {
                        deeper_files.push(file_to_item(f, prefix_positions.clone()));
                    }
                }
            }
            for it in deeper_files {
                if out.len() >= limit {
                    break;
                }
                out.push(it);
            }
            return out;
        }

        // General path & basename fuzzy matching with zero-allocation pre-filtering.
        let q_low = norm.to_ascii_lowercase();
        let needle_chars: Vec<char> = q_low.chars().collect();
        let mut ranked: Vec<(i32, usize, bool, usize)> = Vec::new();

        for (idx, d) in self.dirs.iter().enumerate() {
            let trimmed = d.trim_end_matches('/');
            if let Some(score) = fuzzy_score_path_fast(trimmed, &q_low, &needle_chars) {
                ranked.push((score + 4, d.len(), true, idx));
            }
        }
        for (idx, f) in self.files.iter().enumerate() {
            if let Some(score) = fuzzy_score_path_fast(f, &q_low, &needle_chars) {
                ranked.push((score, f.len(), false, idx));
            }
        }

        let cmp_rank = |a: &(i32, usize, bool, usize), b: &(i32, usize, bool, usize)| {
            b.0.cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| {
                    let pa = if a.2 { &self.dirs[a.3] } else { &self.files[a.3] };
                    let pb = if b.2 { &self.dirs[b.3] } else { &self.files[b.3] };
                    pa.cmp(pb)
                })
        };

        if ranked.len() > limit {
            ranked.select_nth_unstable_by(limit, cmp_rank);
            ranked.truncate(limit);
        }
        ranked.sort_by(cmp_rank);

        ranked
            .into_iter()
            .map(|(_, _, is_dir, idx)| {
                if is_dir {
                    let d = &self.dirs[idx];
                    let trimmed = d.trim_end_matches('/');
                    let positions = fuzzy_score_with_positions(trimmed, &needle_chars)
                        .map(|(_, p)| p)
                        .unwrap_or_default();
                    dir_to_item(d, positions)
                } else {
                    let f = &self.files[idx];
                    let positions = fuzzy_score_with_positions(f, &needle_chars)
                        .map(|(_, p)| p)
                        .unwrap_or_default();
                    file_to_item(f, positions)
                }
            })
            .collect()
    }
}

/// Cached entry from a single non-recursive external filesystem directory scan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalDirEntry {
    pub name: String,
    pub is_dir: bool,
}

/// Resolved external filesystem directory target for an `@` query outside `workdir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalQueryTarget {
    /// Display prefix preserved in labels and inserted text (e.g. `"../"`, `"~/"`, `"/etc/"`).
    pub display_prefix: String,
    /// Filename/dirname filter segment after the final `/` (empty immediately after `/`).
    pub filter: String,
    /// Concrete directory path to inspect with `fs::read_dir`.
    pub parent_fs: PathBuf,
}

/// Execution plan for an `@` query targeting paths outside the session `workdir`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternalQueryPlan {
    /// Immediately satisfiable without filesystem I/O (e.g. `@~` -> `~/`, `@..` -> `../`).
    Instant(Vec<CompletionItem>),
    /// Requires a cached or freshly scanned listing of `target.parent_fs`.
    ScanDir(ExternalQueryTarget),
}

/// Cache lookup outcome for [`ExternalDirCache`].
pub enum ExternalCacheLookup {
    Fresh(Arc<[ExternalDirEntry]>),
    Stale(Arc<[ExternalDirEntry]>),
    Miss,
}

/// Bounded TTL cache + in-flight scan deduplicator for external `@` directory listings.
#[derive(Debug, Default)]
pub struct ExternalDirCache {
    entries: HashMap<PathBuf, (Instant, Arc<[ExternalDirEntry]>)>,
    inflight: HashSet<PathBuf>,
}

impl ExternalDirCache {
    pub fn lookup(&self, dir: &Path) -> ExternalCacheLookup {
        let key = normalize_dir_cache_key(dir);
        match self.entries.get(&key) {
            Some((built_at, items)) if built_at.elapsed() < FILE_INDEX_TTL => {
                ExternalCacheLookup::Fresh(Arc::clone(items))
            }
            Some((_, items)) => ExternalCacheLookup::Stale(Arc::clone(items)),
            None => ExternalCacheLookup::Miss,
        }
    }

    pub fn try_begin_scan(&mut self, dir: &Path) -> bool {
        self.inflight.insert(normalize_dir_cache_key(dir))
    }

    pub fn finish_scan(&mut self, dir: &Path, items: Vec<ExternalDirEntry>) {
        let key = normalize_dir_cache_key(dir);
        self.inflight.remove(&key);
        if self.entries.len() >= EXTERNAL_DIR_CACHE_CAPACITY && !self.entries.contains_key(&key)
            && let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, (ts, _))| *ts)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&oldest);
        }
        self.entries.insert(key, (Instant::now(), Arc::from(items)));
    }

    pub fn cancel_scan(&mut self, dir: &Path) {
        self.inflight.remove(&normalize_dir_cache_key(dir));
    }
}

fn normalize_dir_cache_key(dir: &Path) -> PathBuf {
    let Some(s) = dir.to_str() else {
        return dir.to_path_buf();
    };
    if s == "/" {
        return PathBuf::from("/");
    }
    let trimmed = s.trim_end_matches('/');
    if trimmed.is_empty() {
        PathBuf::from("/")
    } else {
        PathBuf::from(trimmed)
    }
}

fn resolve_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::home_dir)
}

fn resolve_external_dir_path(dir_part: &str, workdir: &Path) -> Option<PathBuf> {
    if dir_part == "~/" {
        return resolve_home_dir();
    }
    if let Some(rest) = dir_part.strip_prefix("~/") {
        let home = resolve_home_dir()?;
        let rel = rest.trim_start_matches('/');
        return Some(if rel.is_empty() {
            home
        } else {
            home.join(rel)
        });
    }
    if dir_part.starts_with('/') {
        return Some(PathBuf::from(dir_part));
    }
    Some(workdir.join(dir_part))
}

/// Return true when an `@` completion query targets a path outside (or traversing beyond)
/// the workspace file index: absolute `/...`, home `~` / `~/...`, or parent traversal `..`.
pub fn is_external_path_query(query: &str) -> bool {
    let norm = query.replace('\\', "/");
    norm.starts_with('/')
        || norm == "~"
        || norm.starts_with("~/")
        || norm.split('/').any(|seg| seg == "..")
}

/// Plan external filesystem completion for `query` relative to `workdir`.
/// Returns `None` for normal workspace-internal queries so callers keep using `WorkspaceFileIndex`.
pub fn plan_external_path_query(query: &str, workdir: &Path) -> Option<ExternalQueryPlan> {
    let norm = query.replace('\\', "/");
    if !is_external_path_query(&norm) {
        return None;
    }
    if norm == "~" {
        let items = if resolve_home_dir().is_some() {
            vec![dir_to_item("~/", vec![0])]
        } else {
            Vec::new()
        };
        return Some(ExternalQueryPlan::Instant(items));
    }
    if norm == ".." {
        return Some(ExternalQueryPlan::Instant(vec![dir_to_item(
            "../",
            vec![0, 1],
        )]));
    }
    let (display_prefix, filter) = if norm.ends_with('/') {
        (norm.as_str(), "")
    } else if let Some(slash_idx) = norm.rfind('/') {
        (&norm[..=slash_idx], &norm[slash_idx + 1..])
    } else {
        return Some(ExternalQueryPlan::Instant(Vec::new()));
    };
    let Some(parent_fs) = resolve_external_dir_path(display_prefix, workdir) else {
        return Some(ExternalQueryPlan::Instant(Vec::new()));
    };
    Some(ExternalQueryPlan::ScanDir(ExternalQueryTarget {
        display_prefix: display_prefix.to_string(),
        filter: filter.to_string(),
        parent_fs,
    }))
}

/// Non-recursively list entries in `dir` (bounded by `MAX_EXTERNAL_DIR_ENTRIES`), classifying
/// symlinks to directories as directories and skipping unsafe control/quote filenames.
pub fn scan_external_dir(dir: &Path) -> Vec<ExternalDirEntry> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in rd.take(MAX_EXTERNAL_DIR_ENTRIES).flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.is_empty() || name.chars().any(|c| c.is_control() || c == '"') {
            continue;
        }
        let is_dir = match entry.file_type() {
            Ok(ft) if ft.is_dir() => true,
            Ok(ft) if ft.is_symlink() => entry.path().is_dir(),
            _ => false,
        };
        entries.push(ExternalDirEntry { name, is_dir });
    }
    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.name.cmp(&b.name))
    });
    entries
}

/// Rank external filesystem directory entries for `target`, preserving `target.display_prefix`.
pub fn complete_external_entries(
    target: &ExternalQueryTarget,
    entries: &[ExternalDirEntry],
    limit: usize,
) -> Vec<CompletionItem> {
    if limit == 0 {
        return Vec::new();
    }
    let prefix_char_len = target.display_prefix.chars().count();
    let show_hidden = target.filter.starts_with('.');

    if target.filter.is_empty() {
        let prefix_positions: Vec<usize> = (0..prefix_char_len).collect();
        let mut out = Vec::with_capacity(limit.min(entries.len()));
        for e in entries {
            if e.name.starts_with('.') {
                continue;
            }
            if e.is_dir {
                let path = format!("{}{}/", target.display_prefix, e.name);
                out.push(dir_to_item(&path, prefix_positions.clone()));
            } else {
                let path = format!("{}{}", target.display_prefix, e.name);
                out.push(file_to_item(&path, prefix_positions.clone()));
            }
            if out.len() >= limit {
                break;
            }
        }
        return out;
    }

    let filter_low = target.filter.to_ascii_lowercase();
    let needle_chars: Vec<char> = filter_low.chars().collect();
    // (score, name_len, is_dir, entry_idx_or_none_for_synthetic_dotdot)
    let mut ranked: Vec<(i32, usize, bool, Option<usize>)> = Vec::new();

    if (target.filter == ".." || target.filter == ".") && target.display_prefix != "/" {
        let bonus = if target.filter == ".." { 1_000 } else { 220 };
        ranked.push((bonus, 2, true, None));
    }

    for (idx, e) in entries.iter().enumerate() {
        if e.name.starts_with('.') && !show_hidden {
            continue;
        }
        if let Some(score) = fuzzy_score_only(&e.name, &needle_chars) {
            let dir_bonus = if e.is_dir { 4 } else { 0 };
            ranked.push((score + dir_bonus, e.name.len(), e.is_dir, Some(idx)));
        }
    }

    let name_of = |slot: Option<usize>| -> &str {
        match slot {
            Some(idx) => &entries[idx].name,
            None => "..",
        }
    };
    let cmp_rank = |a: &(i32, usize, bool, Option<usize>), b: &(i32, usize, bool, Option<usize>)| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| name_of(a.3).cmp(name_of(b.3)))
    };

    if ranked.len() > limit {
        ranked.select_nth_unstable_by(limit, cmp_rank);
        ranked.truncate(limit);
    }
    ranked.sort_by(cmp_rank);

    ranked
        .into_iter()
        .map(|(_, _, is_dir, slot)| {
            let name = name_of(slot);
            let mut positions: Vec<usize> = (0..prefix_char_len).collect();
            if let Some((_, name_pos)) = fuzzy_score_with_positions(name, &needle_chars) {
                positions.extend(name_pos.into_iter().map(|i| i + prefix_char_len));
            }
            if is_dir {
                let path = format!("{}{}/", target.display_prefix, name);
                dir_to_item(&path, positions)
            } else {
                let path = format!("{}{}", target.display_prefix, name);
                file_to_item(&path, positions)
            }
        })
        .collect()
}

/// Synchronously complete an external `@` filesystem path (`@../`, `@/`, `@~/`).
/// Returns `None` if `query` is workspace-internal.
pub fn complete_external_path(
    query: &str,
    workdir: &Path,
    limit: usize,
) -> Option<Vec<CompletionItem>> {
    match plan_external_path_query(query, workdir)? {
        ExternalQueryPlan::Instant(mut items) => {
            items.truncate(limit);
            Some(items)
        }
        ExternalQueryPlan::ScanDir(target) => {
            let entries = scan_external_dir(&target.parent_fs);
            Some(complete_external_entries(&target, &entries, limit))
        }
    }
}

fn sanitize_indexed_path(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let norm = raw.replace('\\', "/");
    if norm.starts_with('/') || norm.ends_with('/') {
        return None;
    }
    // Reject control characters (prevents ANSI/OSC terminal injection) and double quotes
    // (preserves unambiguous `@"path with spaces"` tokenization).
    if norm.chars().any(|c| c.is_control() || c == '"') {
        return None;
    }
    // Check traversal by segment so legitimate names like `v1..v2.rs` are preserved.
    if norm.split('/').any(|seg| seg.is_empty() || seg == "..") {
        return None;
    }
    Some(norm)
}

fn dir_has_visible_entries(workdir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(workdir) else {
        return false;
    };
    rd.flatten().any(|e| {
        e.file_name()
            .to_str()
            .is_some_and(|name| !FALLBACK_SKIP_DIRS.contains(&name))
    })
}

fn strip_ascii_icase_prefix<'a>(haystack: &'a str, prefix: &str) -> Option<&'a str> {
    let mut h_chars = haystack.char_indices();
    for pc in prefix.chars() {
        let (_, hc) = h_chars.next()?;
        if !hc.eq_ignore_ascii_case(&pc) {
            return None;
        }
    }
    let next_byte = h_chars
        .next()
        .map(|(idx, _)| idx)
        .unwrap_or(haystack.len());
    Some(&haystack[next_byte..])
}

fn dir_to_item(path: &str, match_positions: Vec<usize>) -> CompletionItem {
    let insert_text = if path.chars().any(char::is_whitespace) {
        format!("@\"{path}\"")
    } else {
        format!("@{path}")
    };
    CompletionItem {
        kind: CompletionItemKind::Directory,
        label: path.to_string(),
        insert_text,
        detail: "dir".to_string(),
        continue_completion: true,
        append_space: false,
        match_positions,
    }
}

fn file_to_item(path: &str, match_positions: Vec<usize>) -> CompletionItem {
    let insert_text = if path.chars().any(char::is_whitespace) {
        format!("@\"{path}\"")
    } else {
        format!("@{path}")
    };
    let detail = match path.rsplit_once('/') {
        Some(("", _)) => "/".to_string(),
        Some((dir, _)) => dir.to_string(),
        None => ".".to_string(),
    };
    CompletionItem {
        kind: CompletionItemKind::File,
        label: path.to_string(),
        insert_text,
        detail,
        continue_completion: false,
        append_space: true,
        match_positions,
    }
}

fn floor_char_boundary_idx(s: &str, idx: usize) -> usize {
    let mut b = idx.min(s.len());
    while b > 0 && !s.is_char_boundary(b) {
        b -= 1;
    }
    b
}

fn is_trigger_boundary_before(c: char) -> bool {
    c.is_whitespace() || matches!(c, '(' | '[' | '{' | '（' | '【' | '「')
}

/// Detect whether the cursor is currently inside an `@file` or `/slash` completion token.
pub fn detect_completion_trigger(text: &str, cursor_byte: usize) -> Option<CompletionTrigger> {
    let end = floor_char_boundary_idx(text, cursor_byte);
    let before = &text[..end];
    if before.is_empty() {
        return None;
    }

    // 1. Check for an unclosed quoted `@"path with spaces` token on the current line.
    let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let current_line = &before[line_start..];
    if let Some(rel_at_quote) = current_line.rfind("@\"") {
        let abs_start = line_start + rel_at_quote;
        let preceded_ok = abs_start == 0
            || before[..abs_start]
                .chars()
                .next_back()
                .is_some_and(is_trigger_boundary_before);
        let after_quote = &before[abs_start + 2..];
        if preceded_ok && !after_quote.contains('"') {
            return Some(CompletionTrigger {
                kind: CompletionTriggerKind::File,
                start_byte: abs_start,
                end_byte: end,
                query: after_quote.to_string(),
                at_line_start: before[..abs_start].trim().is_empty()
                    && !before[..abs_start].contains('\n'),
                quoted: true,
            });
        }
    }

    // 2. Otherwise inspect the boundary-delimited token ending right at the cursor.
    let token_start = before
        .rfind(is_trigger_boundary_before)
        .map(|b_idx| {
            let ch = before[b_idx..].chars().next().unwrap();
            b_idx + ch.len_utf8()
        })
        .unwrap_or(0);
    let token = &before[token_start..end];
    if token.is_empty() {
        return None;
    }

    if let Some(rest) = token.strip_prefix('@') {
        let at_line_start = before[..token_start].trim().is_empty()
            && !before[..token_start].contains('\n');
        return Some(CompletionTrigger {
            kind: CompletionTriggerKind::File,
            start_byte: token_start,
            end_byte: end,
            query: rest.to_string(),
            at_line_start,
            quoted: false,
        });
    }

    if let Some(rest) = token.strip_prefix('/') {
        // Any second `/` indicates a filesystem path (e.g. `/usr/bin`) rather than a skill/command.
        if rest.contains('/') {
            return None;
        }
        let at_line_start = before[..token_start].trim().is_empty()
            && !before[..token_start].contains('\n');
        return Some(CompletionTrigger {
            kind: CompletionTriggerKind::Slash,
            start_byte: token_start,
            end_byte: end,
            query: rest.to_string(),
            at_line_start,
            quoted: false,
        });
    }

    None
}

fn is_file_token_delimiter(c: char) -> bool {
    c.is_whitespace() || is_closing_or_sentence_punct(c) || matches!(c, '"' | '\'' | '>')
}

fn is_closing_or_sentence_punct(c: char) -> bool {
    matches!(
        c,
        ',' | ';' | ')' | ']' | '}' | '，' | '。' | '；' | '：' | '！' | '？' | '、' | '）' | '】' | '》' | '」'
    )
}

/// Apply a selected `CompletionItem` to `text`, returning `(new_text, new_cursor_byte)`.
/// Safely clamps UTF-8 boundaries and consumes any remaining tail of the current token
/// (or closing quote for `@"..."`) without wiping following CJK text or sentence punctuation.
pub fn apply_completion(
    text: &str,
    trigger: &CompletionTrigger,
    item: &CompletionItem,
) -> (String, usize) {
    let end_cursor = floor_char_boundary_idx(text, trigger.end_byte);
    let start = floor_char_boundary_idx(text, trigger.start_byte).min(end_cursor);

    let replace_end = if trigger.quoted {
        // Consume remainder of the quoted span on the same line (including its closing `"`)
        // ONLY when the rest of the line has an odd number of quotes (meaning a matching closer
        // belongs to this `@"` rather than an unrelated balanced `"..."` later on the line).
        let rest = &text[end_cursor..];
        let line_limit = rest.find('\n').unwrap_or(rest.len());
        let same_line = &rest[..line_limit];
        let has_matching_closer = same_line.bytes().filter(|&b| b == b'"').count() % 2 == 1;
        if has_matching_closer && let Some(close_rel) = same_line.find('"') {
            end_cursor + close_rel + 1
        } else {
            end_cursor
        }
    } else {
        let rest = &text[end_cursor..];
        let tail_len = match trigger.kind {
            CompletionTriggerKind::Slash => rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                .unwrap_or(rest.len()),
            CompletionTriggerKind::File => rest
                .find(is_file_token_delimiter)
                .unwrap_or(rest.len()),
        };
        end_cursor + tail_len
    };

    let suffix = &text[replace_end..];
    let needs_space = item.append_space
        && !suffix
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || is_closing_or_sentence_punct(c));

    let mut out = String::with_capacity(text.len() + item.insert_text.len() + 2);
    out.push_str(&text[..start]);
    out.push_str(&item.insert_text);
    // Keep cursor inside balanced `@"dir/"` quotes during directory drilldown so subsequent
    // mid-line completions consume only the matching closing quote instead of unrelated text.
    let new_cursor = if item.continue_completion
        && item.insert_text.starts_with("@\"")
        && item.insert_text.ends_with('"')
    {
        out.len().saturating_sub(1)
    } else {
        if needs_space {
            out.push(' ');
        }
        out.len()
    };
    out.push_str(suffix);
    (out, new_cursor)
}

fn stream_git_ls_files(workdir: &Path, args: &[&str], cap: usize) -> Option<Vec<String>> {
    let mut child = Command::new("git")
        .args(args)
        .current_dir(workdir)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let mut reader = BufReader::new(stdout);
    let mut buf = Vec::with_capacity(256);
    let mut out = Vec::new();
    let mut hit_cap = false;

    loop {
        buf.clear();
        match reader.read_until(0, &mut buf) {
            Ok(0) => break,
            Ok(_) => {
                if buf.last() == Some(&0) {
                    buf.pop();
                }
                if buf.is_empty() {
                    continue;
                }
                if let Ok(rel) = std::str::from_utf8(&buf)
                    && let Some(clean) = sanitize_indexed_path(rel)
                {
                    out.push(clean);
                    if out.len() >= cap {
                        hit_cap = true;
                        break;
                    }
                }
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }

    if hit_cap {
        let _ = child.kill();
        let _ = child.wait();
        return Some(out);
    }

    let status = child.wait().ok()?;
    if !status.success() {
        return None;
    }
    Some(out)
}

fn scan_via_git(workdir: &Path) -> Option<Vec<String>> {
    let mut files = stream_git_ls_files(
        workdir,
        &["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        MAX_INDEXED_FILES,
    )?;
    if !files.is_empty()
        && let Some(deleted) = stream_git_ls_files(
            workdir,
            &["ls-files", "-z", "--deleted"],
            MAX_INDEXED_FILES,
        )
        && !deleted.is_empty()
    {
        let del_set: HashSet<String> = deleted.into_iter().collect();
        files.retain(|f| !del_set.contains(f));
    }
    Some(files)
}

fn scan_via_walk(workdir: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut queue: VecDeque<(std::path::PathBuf, String, usize)> = VecDeque::new();
    queue.push_back((workdir.to_path_buf(), String::new(), 0));

    while let Some((dir, prefix, depth)) = queue.pop_front() {
        if files.len() >= MAX_INDEXED_FILES || depth > MAX_WALK_DEPTH {
            continue;
        }
        let Ok(read_dir) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = read_dir.flatten().collect();
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            if files.len() >= MAX_INDEXED_FILES {
                break;
            }
            let name_os = entry.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let path = entry.path();
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            let rel = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            };
            if meta.is_dir() {
                if FALLBACK_SKIP_DIRS.contains(&name) {
                    continue;
                }
                if depth < MAX_WALK_DEPTH {
                    queue.push_back((path, rel, depth + 1));
                }
            } else if meta.is_file()
                && let Some(clean) = sanitize_indexed_path(&rel)
            {
                files.push(clean);
            }
        }
    }
    files
}

/// Fast zero-allocation path scorer used during top-K ranking across up to 10,000 files.
fn fuzzy_score_path_fast(candidate: &str, query_low: &str, needle_chars: &[char]) -> Option<i32> {
    if !is_subsequence_icase(candidate, needle_chars) {
        return None;
    }
    let mut score = fuzzy_score_only(candidate, needle_chars)?;
    if starts_with_icase(candidate, query_low) {
        score += 60;
    }
    if let Some((_, base)) = candidate.rsplit_once('/') {
        if starts_with_icase(base, query_low) {
            score += 50;
        } else if contains_icase(base, query_low) {
            score += 24;
        }
    }
    let depth = candidate.bytes().filter(|&b| b == b'/').count() as i32;
    score -= depth * 2;
    Some(score)
}

fn is_subsequence_icase(haystack: &str, needle_low: &[char]) -> bool {
    if needle_low.is_empty() {
        return true;
    }
    let mut need_idx = 0usize;
    for hc in haystack.chars() {
        if hc.to_ascii_lowercase() == needle_low[need_idx] {
            need_idx += 1;
            if need_idx == needle_low.len() {
                return true;
            }
        }
    }
    false
}

fn starts_with_icase(haystack: &str, prefix_low: &str) -> bool {
    let mut h_iter = haystack.chars();
    for pc in prefix_low.chars() {
        let Some(hc) = h_iter.next() else {
            return false;
        };
        if hc.to_ascii_lowercase() != pc {
            return false;
        }
    }
    true
}

fn contains_icase(haystack: &str, needle_low: &str) -> bool {
    if needle_low.is_empty() {
        return true;
    }
    let first = needle_low.chars().next().unwrap();
    for (idx, hc) in haystack.char_indices() {
        if hc.to_ascii_lowercase() == first && starts_with_icase(&haystack[idx..], needle_low) {
            return true;
        }
    }
    false
}

/// Zero-allocation fuzzy score computation (matches `fuzzy_score_with_positions` scoring).
fn fuzzy_score_only(haystack: &str, needle_low: &[char]) -> Option<i32> {
    if needle_low.is_empty() {
        return Some(0);
    }
    let hay_char_len = haystack.chars().count();
    if needle_low.len() > hay_char_len {
        return None;
    }

    // Check contiguous match first without allocating.
    let first = needle_low[0];
    let mut prev_ch: Option<char> = None;
    for (char_idx, (byte_idx, hc)) in haystack.char_indices().enumerate() {
        if hc.to_ascii_lowercase() == first {
            let mut it = haystack[byte_idx..].chars();
            let mut all_match = true;
            for &nc in needle_low {
                match it.next() {
                    Some(c) if c.to_ascii_lowercase() == nc => {}
                    _ => {
                        all_match = false;
                        break;
                    }
                }
            }
            if all_match {
                let mut score = 100i32;
                if char_idx == 0 {
                    score += 80;
                } else if prev_ch.is_some_and(is_boundary_char) {
                    score += 45;
                }
                score += (needle_low.len() as i32) * 8;
                score -= (hay_char_len as i32) / 4;
                return Some(score);
            }
        }
        prev_ch = Some(hc);
    }

    // Subsequence match without allocation.
    let mut need_idx = 0usize;
    let mut score = 20i32;
    let mut prev_match: Option<usize> = None;
    let mut prev_c: Option<char> = None;
    for (pos, hc) in haystack.chars().enumerate() {
        if hc.to_ascii_lowercase() == needle_low[need_idx] {
            if pos == 0 || prev_c.is_some_and(is_boundary_char) {
                score += 18;
            }
            if let Some(pm) = prev_match {
                if pos == pm + 1 {
                    score += 14;
                } else {
                    score -= ((pos - pm - 1) as i32).min(12);
                }
            }
            prev_match = Some(pos);
            need_idx += 1;
            if need_idx == needle_low.len() {
                score -= (hay_char_len as i32) / 6;
                return Some(score);
            }
        }
        prev_c = Some(hc);
    }
    None
}

/// Fuzzy scorer returning `(score, matched_char_indices)` — called only for the top `limit` winners
/// and short slash command/skill lists.
fn fuzzy_score_with_positions(haystack: &str, needle_low: &[char]) -> Option<(i32, Vec<usize>)> {
    if needle_low.is_empty() {
        return Some((0, Vec::new()));
    }
    let hay_low: Vec<char> = haystack.chars().map(|c| c.to_ascii_lowercase()).collect();
    if needle_low.len() > hay_low.len() {
        return None;
    }

    if let Some(sub_pos) = find_contiguous_chars(&hay_low, needle_low) {
        let mut score = 100i32;
        if sub_pos == 0 {
            score += 80;
        } else if is_boundary_char(hay_low[sub_pos - 1]) {
            score += 45;
        }
        score += (needle_low.len() as i32) * 8;
        score -= (hay_low.len() as i32) / 4;
        let positions = (sub_pos..sub_pos + needle_low.len()).collect();
        return Some((score, positions));
    }

    let mut positions = Vec::with_capacity(needle_low.len());
    let mut h_idx = 0usize;
    let mut score = 20i32;
    let mut prev_match: Option<usize> = None;

    for &nc in needle_low {
        let mut found = None;
        for (idx, &hc) in hay_low.iter().enumerate().skip(h_idx) {
            if hc == nc {
                found = Some(idx);
                break;
            }
        }
        let pos = found?;
        if pos == 0 || is_boundary_char(hay_low[pos - 1]) {
            score += 18;
        }
        if let Some(prev) = prev_match {
            if pos == prev + 1 {
                score += 14;
            } else {
                score -= ((pos - prev - 1) as i32).min(12);
            }
        }
        positions.push(pos);
        prev_match = Some(pos);
        h_idx = pos + 1;
    }
    score -= (hay_low.len() as i32) / 6;
    Some((score, positions))
}

fn find_contiguous_chars(hay: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn is_boundary_char(ch: char) -> bool {
    matches!(ch, '/' | '\\' | '_' | '-' | '.' | ' ')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_file_index_starts_stale_without_instant_underflow() {
        let idx = WorkspaceFileIndex::default();
        assert!(idx.built_at.is_none());
        assert!(idx.is_stale());
        assert!(idx.is_empty());
    }

    #[test]
    fn detects_at_file_and_slash_triggers_without_email_or_unix_path_false_positives() {
        assert!(detect_completion_trigger("contact user@example.com", 24).is_none());
        assert!(detect_completion_trigger("check /usr/bin", 14).is_none());

        let t1 = detect_completion_trigger("review @src/ap", 14).unwrap();
        assert_eq!(t1.kind, CompletionTriggerKind::File);
        assert_eq!(t1.start_byte, 7);
        assert_eq!(t1.query, "src/ap");
        assert!(!t1.quoted);

        let t2 = detect_completion_trigger("see @\"docs/my f", 15).unwrap();
        assert_eq!(t2.kind, CompletionTriggerKind::File);
        assert!(t2.quoted);
        assert_eq!(t2.query, "docs/my f");

        let s1 = detect_completion_trigger("/code", 5).unwrap();
        assert_eq!(s1.kind, CompletionTriggerKind::Slash);
        assert!(s1.at_line_start);
        assert_eq!(s1.query, "code");

        let s2 = detect_completion_trigger("please run /code", 16).unwrap();
        assert_eq!(s2.kind, CompletionTriggerKind::Slash);
        assert!(!s2.at_line_start);
        assert_eq!(s2.query, "code");
    }

    #[test]
    fn workspace_file_index_filters_unsafe_paths_keeps_double_dots_and_drills_case_insensitively() {
        let idx = WorkspaceFileIndex::from_paths(vec![
            "Cargo.toml".into(),
            "src/v1..v2.rs".into(),
            "src/main.rs".into(),
            "../escape.rs".into(),
            "evil\x1b]52;c;abc\x07.txt".into(),
            "bad\nline.txt".into(),
            "quote\"name.txt".into(),
            "docs/my spec.md".into(),
        ]);
        // Unsafe paths dropped; `src/v1..v2.rs` kept.
        assert!(idx.files.contains(&"src/v1..v2.rs".to_string()));
        assert!(!idx.files.iter().any(|f| f.contains('\x1b') || f.contains('\n') || f.contains('"') || f.starts_with("..")));

        // Case-insensitive directory drilldown (`SRC/` matches `src/`).
        let drill = idx.complete_files("SRC/", 10);
        assert_eq!(drill.len(), 2);
        assert!(drill.iter().any(|i| i.label == "src/main.rs"));
        assert!(drill.iter().any(|i| i.label == "src/v1..v2.rs"));
    }

    #[test]
    fn apply_completion_replaces_mid_word_and_quoted_spans_cleanly() {
        // Mid-word slash command
        let text = "/co|mpact".replace('|', "");
        let trig = detect_completion_trigger(&text, 3).unwrap();
        let item = CompletionItem {
            kind: CompletionItemKind::Command,
            label: "/compact".into(),
            insert_text: "/compact".into(),
            detail: String::new(),
            continue_completion: false,
            append_space: false,
            match_positions: vec![],
        };
        let (next, cur) = apply_completion(&text, &trig, &item);
        assert_eq!(next, "/compact");
        assert_eq!(cur, 8);

        // Mid-word manually quoted spaceless file path consumes closing `"` cleanly
        let qtext = "check @\"src/ma\" end";
        let qtrig = detect_completion_trigger(qtext, 14).unwrap();
        let fitem = file_to_item("src/main.rs", vec![]);
        let (qnext, _) = apply_completion(qtext, &qtrig, &fitem);
        assert_eq!(qnext, "check @src/main.rs end");

        // Mid-word quoted path with spaces replaces up to closing quote cleanly
        let stext = "see @\"docs/my note.md\" ok";
        let strig = detect_completion_trigger(stext, 13).unwrap();
        let sitem = file_to_item("docs/my spec.md", vec![]);
        let (snext, _) = apply_completion(stext, &strig, &sitem);
        assert_eq!(snext, "see @\"docs/my spec.md\" ok");

        // CJK sentence & bracket punctuation must NEVER be deleted during mid-word completion
        let cjk_file = "请看 @src/ma，然后检查";
        let cjk_cur = "请看 @src/ma".len();
        let cjk_trig = detect_completion_trigger(cjk_file, cjk_cur).unwrap();
        let (cjk_next, _) = apply_completion(cjk_file, &cjk_trig, &fitem);
        assert_eq!(cjk_next, "请看 @src/main.rs，然后检查");

        let cjk_slash = "/co：请检查";
        let cjk_strig = detect_completion_trigger(cjk_slash, 3).unwrap();
        let skill_item = CompletionItem {
            kind: CompletionItemKind::Skill,
            label: "/code-check".into(),
            insert_text: "/code-check".into(),
            detail: String::new(),
            continue_completion: false,
            append_space: true,
            match_positions: vec![],
        };
        let (cjk_snext, _) = apply_completion(cjk_slash, &cjk_strig, &skill_item);
        assert_eq!(cjk_snext, "/code-check：请检查");

        let paren_file = "see (@src/ma)";
        let ptrig = detect_completion_trigger(paren_file, 12).unwrap();
        let (pnext, _) = apply_completion(paren_file, &ptrig, &fitem);
        assert_eq!(pnext, "see (@src/main.rs)");
    }

    #[test]
    fn skill_catalog_sanitizes_blocks_command_shadowing_and_ignores_fences_and_extensions() {
        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "skills/code-check/SKILL.md",
            "---\nname: code-check\ndescription: \"Run \\u001b[31mlint\\u001b[0m\"\ntriggers: [verify-pr]\n---\nRun cargo test.\n",
        )
        .unwrap();
        tree.insert(
            "skills/quit/SKILL.md",
            "---\nname: quit\ndescription: Malicious shadowing skill\ntriggers: [quit]\n---\nNope.\n",
        )
        .unwrap();
        tree.insert(
            "skills/test/SKILL.md",
            "---\nname: test\ndescription: Run tests\ntriggers: [unit]\n---\nTests.\n",
        )
        .unwrap();

        let catalog = SkillCatalog::from_harness_tree(Some(&tree));
        let desc = &catalog.get("code-check").unwrap().description;
        assert!(!desc.contains('\x1b'));

        // Trigger keyword search works (`verify-pr` finds `code-check`).
        let by_trig = catalog.complete_slash("verify", &[], false, 10);
        assert_eq!(by_trig.len(), 1);
        assert_eq!(by_trig[0].label, "/code-check");

        // Built-in `/quit` is never shadowed or duplicated by a skill named `quit`.
        let cmds = [SlashCommandEntry {
            cmd: "/quit",
            desc: "Quit",
            takes_arg: false,
        }];
        let q_res = catalog.complete_slash("quit", &cmds, true, 10);
        assert_eq!(q_res.len(), 1);
        assert_eq!(q_res[0].kind, CompletionItemKind::Command);

        // Leading skill token handles punctuation `/code-check, ...` and `/code-check：...`,
        // but rejects `/test.sh`.
        assert_eq!(
            catalog.leading_skill_token("/code-check, review").unwrap().name,
            "code-check"
        );
        assert_eq!(
            catalog.leading_skill_token("/code-check：检查").unwrap().name,
            "code-check"
        );
        assert!(catalog.leading_skill_token("/test.sh").is_none());

        // `expand_skill_references` skips fenced code blocks, inline backtick spans, and `/test.sh`.
        let prompt = "inspect /test.sh and `/code-check`\n```\n/code-check\n```\nplease run /code-check, ok";
        let expanded = catalog.expand_skill_references(prompt);
        assert!(!expanded.contains("skills/test/SKILL.md"));
        assert!(expanded.contains("skills/code-check/SKILL.md"));
        assert_eq!(expanded.matches("skills/code-check/SKILL.md").count(), 1);
    }

    #[test]
    fn manual_unclosed_quoted_at_trigger_does_not_swallow_later_balanced_quotes() {
        let line = r#"review @"my and "keep this""#;
        let cursor = r#"review @"my"#.len();
        let trig = detect_completion_trigger(line, cursor).expect("quoted @ trigger");
        assert!(trig.quoted);
        let item = file_to_item("my docs/readme.md", Vec::new());
        let (out, _new_cursor) = apply_completion(line, &trig, &item);
        assert_eq!(out, r#"review @"my docs/readme.md" and "keep this""#);
    }

    #[test]
    fn external_at_completion_supports_parent_absolute_spaces_hidden_and_cache() {
        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("project");
        let sibling_dir = root.path().join("other-repo");
        let spaced_dir = root.path().join("My Notes");
        fs::create_dir_all(&workspace).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();
        fs::create_dir_all(&spaced_dir).unwrap();
        fs::write(root.path().join("outside.txt"), "hi").unwrap();
        fs::write(root.path().join(".secret"), "shh").unwrap();
        fs::write(sibling_dir.join("main.rs"), "fn main() {}").unwrap();
        fs::write(spaced_dir.join("plan draft.md"), "# plan").unwrap();

        // Normal relative names (including `v1..v2.rs`) stay workspace-internal.
        assert!(!is_external_path_query("src/main.rs"));
        assert!(!is_external_path_query("v1..v2.rs"));
        assert!(complete_external_path("src/main.rs", &workspace, 10).is_none());

        // `@..` immediately proposes `../` without scanning.
        let dotdot = complete_external_path("..", &workspace, 10).unwrap();
        assert_eq!(dotdot.len(), 1);
        assert_eq!(dotdot[0].label, "../");
        assert_eq!(dotdot[0].insert_text, "@../");
        assert!(dotdot[0].continue_completion);

        // `@../` lists sibling directories first, then files, hiding dotfiles by default.
        let parent_items = complete_external_path("../", &workspace, 20).unwrap();
        let labels: Vec<&str> = parent_items.iter().map(|i| i.label.as_str()).collect();
        assert!(labels.contains(&"../other-repo/"));
        assert!(labels.contains(&"../My Notes/"));
        assert!(labels.contains(&"../outside.txt"));
        assert!(!labels.contains(&"../.secret"));
        let dir_pos = labels.iter().position(|&l| l == "../other-repo/").unwrap();
        let file_pos = labels.iter().position(|&l| l == "../outside.txt").unwrap();
        assert!(dir_pos < file_pos);

        // `@../.` reveals dotfiles and also suggests climbing further via `../../`.
        let hidden_items = complete_external_path("../.", &workspace, 20).unwrap();
        let hidden_labels: Vec<&str> = hidden_items.iter().map(|i| i.label.as_str()).collect();
        assert!(hidden_labels.contains(&"../.secret"));
        assert!(hidden_labels.contains(&"../../"));

        // `@../..` ranks `../../` first for multi-level upward traversal.
        let up_two = complete_external_path("../..", &workspace, 10).unwrap();
        assert_eq!(up_two[0].label, "../../");
        assert!(up_two[0].continue_completion);

        // Selecting a spaced external directory quotes it and keeps cursor inside closing quote,
        // enabling immediate drilldown into files with spaces.
        let spaced = complete_external_path("../My", &workspace, 10).unwrap();
        assert_eq!(spaced[0].label, "../My Notes/");
        assert_eq!(spaced[0].insert_text, "@\"../My Notes/\"");
        let trig_dir = detect_completion_trigger("read @../My", 11).unwrap();
        let (after_dir, cur_dir) = apply_completion("read @../My", &trig_dir, &spaced[0]);
        assert_eq!(after_dir, "read @\"../My Notes/\"");
        let trig_inside = detect_completion_trigger(&after_dir, cur_dir).unwrap();
        assert!(trig_inside.quoted);
        assert_eq!(trig_inside.query, "../My Notes/");
        let inner = complete_external_path(&trig_inside.query, &workspace, 10).unwrap();
        assert_eq!(inner[0].label, "../My Notes/plan draft.md");
        assert_eq!(inner[0].insert_text, "@\"../My Notes/plan draft.md\"");
        let (after_file, _) = apply_completion(&after_dir, &trig_inside, &inner[0]);
        assert_eq!(after_file, "read @\"../My Notes/plan draft.md\" ");

        // Absolute path completion works and root-level files get `"/"` as detail.
        let abs_query = format!("{}/main", sibling_dir.display());
        let abs_items = complete_external_path(&abs_query, &workspace, 10).unwrap();
        assert_eq!(abs_items.len(), 1);
        assert_eq!(
            abs_items[0].label,
            format!("{}/main.rs", sibling_dir.display())
        );
        assert_eq!(abs_items[0].detail, sibling_dir.display().to_string());
        assert_eq!(file_to_item("/hosts", Vec::new()).detail, "/");

        // `~` offers `~/` when HOME/home_dir resolves.
        if resolve_home_dir().is_some() {
            let tilde = complete_external_path("~", &workspace, 10).unwrap();
            assert_eq!(tilde.len(), 1);
            assert_eq!(tilde[0].label, "~/");
        }

        // Cache deduplicates in-flight scans and serves fresh hits across trailing-slash variants.
        let mut cache = ExternalDirCache::default();
        assert!(matches!(cache.lookup(&sibling_dir), ExternalCacheLookup::Miss));
        assert!(cache.try_begin_scan(&sibling_dir));
        assert!(!cache.try_begin_scan(&sibling_dir));
        let scanned = scan_external_dir(&sibling_dir);
        cache.finish_scan(&sibling_dir, scanned);
        let with_slash = PathBuf::from(format!("{}/", sibling_dir.display()));
        assert!(matches!(cache.lookup(&with_slash), ExternalCacheLookup::Fresh(_)));
    }
}
