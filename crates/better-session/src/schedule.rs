//! Local-timezone 5-field cron parser, `/loop` interval parser, session + durable
//! scheduled task store, and model-callable `cron_create` / `cron_list` / `cron_delete` tools
//! (modeled after `claude-code`'s `/loop` and `ScheduleCronTool` architecture).

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use better_core::tools::{AgentTool, ToolExecContext, ToolExecOutput};
use better_providers::ToolSpec;
use chrono::{
    DateTime, Datelike, Duration as ChronoDuration, Local, LocalResult, NaiveDate, TimeZone,
    Timelike, Utc,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::bundle::SecretRedactor;
use crate::fs_util::{acquire_state_file_lock, write_atomic};
use crate::goal::{GoalStore, GoalTool, now_epoch_ms};

/// Maximum active scheduled jobs per session/project.
pub const MAX_CRON_JOBS: usize = 50;
/// Maximum character length of a scheduled task prompt.
pub const MAX_CRON_PROMPT_CHARS: usize = 4_000;
/// Default auto-expiry window for recurring tasks (7 days, matching `claude-code`).
pub const DEFAULT_MAX_AGE_DAYS: u64 = 7;
/// Default interval used when `/loop <prompt>` omits an explicit cadence.
pub const DEFAULT_LOOP_INTERVAL: &str = "10m";
const MS_PER_DAY: u64 = 24 * 60 * 60 * 1000;

/// Parsed standard 5-field cron expression (`M H DoM Mon DoW`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronFields {
    pub minute: Vec<u32>,
    pub hour: Vec<u32>,
    pub day_of_month: Vec<u32>,
    pub month: Vec<u32>,
    pub day_of_week: Vec<u32>,
}

/// Parse a 5-field cron expression (`minute hour day-of-month month day-of-week`).
/// Supports `*`, `*/N`, `N`, `N-M`, `N-M/S`, and comma lists. `DoW=7` is accepted as Sunday (`0`).
pub fn parse_cron_expression(expr: &str) -> Option<CronFields> {
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() != 5 {
        return None;
    }
    let ranges = [
        (0u32, 59u32, false),
        (0u32, 23u32, false),
        (1u32, 31u32, false),
        (1u32, 12u32, false),
        (0u32, 6u32, true),
    ];
    let mut expanded = Vec::with_capacity(5);
    for (part, (min, max, is_dow)) in parts.into_iter().zip(ranges) {
        expanded.push(expand_cron_field(part, min, max, is_dow)?);
    }
    Some(CronFields {
        minute: expanded.remove(0),
        hour: expanded.remove(0),
        day_of_month: expanded.remove(0),
        month: expanded.remove(0),
        day_of_week: expanded.remove(0),
    })
}

fn expand_cron_field(field: &str, min: u32, max: u32, is_dow: bool) -> Option<Vec<u32>> {
    let mut out = BTreeSet::new();
    for part in field.split(',') {
        if part.is_empty() {
            return None;
        }
        if let Some(step_str) = part.strip_prefix("*/") {
            let step: u32 = step_str.parse().ok()?;
            if step == 0 {
                return None;
            }
            let mut v = min;
            while v <= max {
                out.insert(v);
                v = v.saturating_add(step);
                if v == u32::MAX {
                    break;
                }
            }
            continue;
        }
        if part == "*" {
            for v in min..=max {
                out.insert(v);
            }
            continue;
        }
        if let Some((range_part, step_part)) = part.split_once('/') {
            let step: u32 = step_part.parse().ok()?;
            if step == 0 {
                return None;
            }
            let (lo, hi) = parse_cron_range(range_part, min, max, is_dow)?;
            let mut v = lo;
            while v <= hi {
                out.insert(if is_dow && v == 7 { 0 } else { v });
                v = v.saturating_add(step);
                if v == u32::MAX {
                    break;
                }
            }
            continue;
        }
        if part.contains('-') {
            let (lo, hi) = parse_cron_range(part, min, max, is_dow)?;
            for v in lo..=hi {
                out.insert(if is_dow && v == 7 { 0 } else { v });
            }
            continue;
        }
        let mut n: u32 = part.parse().ok()?;
        if is_dow && n == 7 {
            n = 0;
        }
        if n < min || n > max {
            return None;
        }
        out.insert(n);
    }
    if out.is_empty() {
        None
    } else {
        Some(out.into_iter().collect())
    }
}

fn parse_cron_range(raw: &str, min: u32, max: u32, is_dow: bool) -> Option<(u32, u32)> {
    let (a, b) = raw.split_once('-')?;
    let lo: u32 = a.parse().ok()?;
    let hi: u32 = b.parse().ok()?;
    let eff_max = if is_dow { 7 } else { max };
    if lo > hi || lo < min || hi > eff_max {
        return None;
    }
    Some((lo, hi))
}

/// Convert a local calendar date's `00:00:00` (or the earliest valid minute on that date if
/// midnight itself falls inside a spring-forward DST gap) to UTC.
fn local_midnight_utc(date: NaiveDate) -> Option<DateTime<Utc>> {
    for mins in 0..180u32 {
        let ndt = date.and_hms_opt(mins / 60, mins % 60, 0)?;
        match Local.from_local_datetime(&ndt) {
            LocalResult::Single(dt) => return Some(dt.with_timezone(&Utc)),
            LocalResult::Ambiguous(early, _) => return Some(early.with_timezone(&Utc)),
            LocalResult::None => continue,
        }
    }
    None
}

/// Compute the next epoch timestamp (ms) strictly after `from_ms` matching `fields` in local time.
/// Uses local calendar boundaries converted safely to UTC so midnight schedules and DST
/// spring-forward/fall-back transitions are never skipped and never panic.
pub fn next_cron_run_ms(expr: &str, from_ms: u64) -> Option<u64> {
    let fields = parse_cron_expression(expr)?;
    let dom_wild = fields.day_of_month.len() == 31;
    let dow_wild = fields.day_of_week.len() == 7;

    let from_secs = (from_ms / 1000) as i64;
    let start_utc = Utc.timestamp_opt(from_secs, 0).single()?;
    // Round strictly up to the next whole minute boundary.
    let mut cur_utc = start_utc
        .with_second(0)?
        .with_nanosecond(0)?
        + ChronoDuration::minutes(1);

    let limit_utc = cur_utc + ChronoDuration::days(366);
    while cur_utc <= limit_utc {
        let local = cur_utc.with_timezone(&Local);
        let mon = local.month();
        if !fields.month.contains(&mon) {
            let (next_year, next_mon) = if mon == 12 {
                (local.year() + 1, 1)
            } else {
                (local.year(), mon + 1)
            };
            let next_date = NaiveDate::from_ymd_opt(next_year, next_mon, 1)?;
            let jumped = local_midnight_utc(next_date)?;
            cur_utc = jumped.max(cur_utc + ChronoDuration::minutes(1));
            continue;
        }

        let dom = local.day();
        let dow = local.weekday().num_days_from_sunday();
        let day_ok = match (dom_wild, dow_wild) {
            (true, true) => true,
            (true, false) => fields.day_of_week.contains(&dow),
            (false, true) => fields.day_of_month.contains(&dom),
            (false, false) => fields.day_of_month.contains(&dom) || fields.day_of_week.contains(&dow),
        };
        if !day_ok {
            let next_date = local.date_naive().succ_opt()?;
            let jumped = local_midnight_utc(next_date)?;
            cur_utc = jumped.max(cur_utc + ChronoDuration::minutes(1));
            continue;
        }

        let hr = local.hour();
        if !fields.hour.contains(&hr) {
            // Cap step at 30 minutes so half-hour DST offset shifts never jump past `:00`.
            let skip_mins = (60 - local.minute() as i64).clamp(1, 30);
            cur_utc += ChronoDuration::minutes(skip_mins);
            continue;
        }

        let min = local.minute();
        if !fields.minute.contains(&min) {
            cur_utc += ChronoDuration::minutes(1);
            continue;
        }

        return u64::try_from(cur_utc.timestamp_millis()).ok();
    }
    None
}

/// Produce a short human-readable cadence summary for a 5-field cron expression.
pub fn cron_to_human(expr: &str) -> String {
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() != 5 {
        return expr.to_string();
    }
    match (parts[0], parts[1], parts[2], parts[3], parts[4]) {
        ("*", "*", "*", "*", "*") => "every 1 minute".to_string(),
        (m, "*", "*", "*", "*") if m.starts_with("*/") => {
            format!("every {} minutes", &m[2..])
        }
        ("0", "*", "*", "*", "*") => "every 1 hour".to_string(),
        ("0", h, "*", "*", "*") if h.starts_with("*/") => {
            format!("every {} hours", &h[2..])
        }
        ("0", "0", "*", "*", "*") => "every day at 00:00".to_string(),
        ("0", "0", d, "*", "*") if d.starts_with("*/") => {
            format!("every {} days at 00:00", &d[2..])
        }
        _ => format!("cron `{expr}`"),
    }
}

/// Parsed `/loop ...` slash command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopCommand {
    List,
    Clear,
    Delete {
        id: String,
    },
    Schedule {
        cron: String,
        human_schedule: String,
        prompt: String,
        durable: bool,
        rounded_note: Option<String>,
    },
}

/// Parse arguments after `/loop`, following `claude-code`'s exact priority rules:
/// 1. Subcommands: empty/`list`, `clear`, `delete|cancel|stop|rm <id>`.
/// 2. Optional `--durable` flag to persist in `<workdir>/.better/scheduled_tasks.json`.
/// 3. Leading interval token (`5m`, `30s`, `2h`, `1d`).
/// 4. Trailing `every <N><unit>` / `every <N> <unit-word>` clause (ignored for non-time phrases like `check every PR`).
/// 5. Default interval `10m` (`*/10 * * * *`).
pub fn parse_loop_command(args: &str) -> Result<LoopCommand> {
    let trimmed = args.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("list") {
        return Ok(LoopCommand::List);
    }
    if trimmed.eq_ignore_ascii_case("clear") {
        return Ok(LoopCommand::Clear);
    }
    let mut tokens: Vec<&str> = trimmed.split_whitespace().collect();

    // Only treat `delete|cancel|stop|rm` as a delete subcommand when invoked as 1 or 2 tokens
    // (so natural prompts like `/loop stop stale containers every 5m` are scheduled normally).
    if let Some(&first) = tokens.first()
        && matches!(
            first.to_ascii_lowercase().as_str(),
            "delete" | "cancel" | "stop" | "rm"
        )
    {
        if tokens.len() == 1 {
            bail!("usage: `/loop delete <job_id>`");
        }
        if tokens.len() == 2 {
            if tokens[1] == "--durable" {
                bail!("`--durable` is only valid when scheduling a new loop");
            }
            return Ok(LoopCommand::Delete {
                id: tokens[1].to_string(),
            });
        }
    }

    // Extract optional `--durable` flag.
    let mut durable = false;
    tokens.retain(|&tok| {
        if tok == "--durable" {
            durable = true;
            false
        } else {
            true
        }
    });
    if tokens.is_empty() {
        if durable {
            bail!("missing prompt after `--durable` (usage: `/loop --durable [interval] <prompt>`)");
        }
        return Ok(LoopCommand::List);
    }
    if durable
        && tokens.len() == 1
        && matches!(
            tokens[0].to_ascii_lowercase().as_str(),
            "list" | "clear" | "delete" | "cancel" | "stop" | "rm"
        )
    {
        bail!("`--durable` is only valid when scheduling a new loop");
    }

    // Rule 1: Leading interval token (`^\d+[smhd]$`).
    if let Some((n, unit)) = parse_compact_interval(tokens[0]) {
        let prompt = tokens[1..].join(" ");
        if prompt.trim().is_empty() {
            bail!(
                "missing prompt after interval `{}` (usage: `/loop [interval] <prompt>`)",
                tokens[0]
            );
        }
        let (cron, rounded_note) = interval_to_cron(n, unit)?;
        let human_schedule = cron_to_human(&cron);
        return Ok(LoopCommand::Schedule {
            cron,
            human_schedule,
            prompt,
            durable,
            rounded_note,
        });
    }

    // Rule 2: Trailing `every <N><unit>` or `every <N> <unit-word>`.
    if tokens.len() >= 3
        && tokens[tokens.len() - 2].eq_ignore_ascii_case("every")
        && let Some((n, unit)) = parse_compact_interval(tokens[tokens.len() - 1])
    {
        let prompt = tokens[..tokens.len() - 2].join(" ");
        if !prompt.trim().is_empty() {
            let (cron, rounded_note) = interval_to_cron(n, unit)?;
            let human_schedule = cron_to_human(&cron);
            return Ok(LoopCommand::Schedule {
                cron,
                human_schedule,
                prompt,
                durable,
                rounded_note,
            });
        }
    }
    if tokens.len() >= 4
        && tokens[tokens.len() - 3].eq_ignore_ascii_case("every")
        && let Ok(n) = tokens[tokens.len() - 2].parse::<u64>()
        && let Some(unit) = parse_unit_word(tokens[tokens.len() - 1])
    {
        let prompt = tokens[..tokens.len() - 3].join(" ");
        if !prompt.trim().is_empty() {
            let (cron, rounded_note) = interval_to_cron(n, unit)?;
            let human_schedule = cron_to_human(&cron);
            return Ok(LoopCommand::Schedule {
                cron,
                human_schedule,
                prompt,
                durable,
                rounded_note,
            });
        }
    }

    // Rule 3: Default interval (`10m`).
    let prompt = tokens.join(" ");
    let cron = "*/10 * * * *".to_string();
    let human_schedule = cron_to_human(&cron);
    Ok(LoopCommand::Schedule {
        cron,
        human_schedule,
        prompt,
        durable,
        rounded_note: None,
    })
}

fn parse_compact_interval(tok: &str) -> Option<(u64, char)> {
    let low = tok.trim().to_ascii_lowercase();
    if low.len() < 2 {
        return None;
    }
    let unit = low.chars().last()?;
    if !matches!(unit, 's' | 'm' | 'h' | 'd') {
        return None;
    }
    let num_part = &low[..low.len() - 1];
    if !num_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let num: u64 = num_part.parse().ok()?;
    Some((num, unit))
}

fn parse_unit_word(word: &str) -> Option<char> {
    match word.trim().to_ascii_lowercase().as_str() {
        "s" | "sec" | "secs" | "second" | "seconds" => Some('s'),
        "m" | "min" | "mins" | "minute" | "minutes" => Some('m'),
        "h" | "hr" | "hrs" | "hour" | "hours" => Some('h'),
        "d" | "day" | "days" => Some('d'),
        _ => None,
    }
}

fn interval_to_cron(n: u64, unit: char) -> Result<(String, Option<String>)> {
    if n == 0 {
        bail!("interval must be greater than 0");
    }
    match unit {
        's' => {
            let mins = n.div_ceil(60).max(1);
            let note = if !n.is_multiple_of(60) || n < 60 {
                Some(format!("rounded `{n}s` up to `{mins}m` (minimum cron granularity is 1m)"))
            } else {
                None
            };
            let (cron, inner_note) = interval_to_cron(mins, 'm')?;
            Ok((cron, inner_note.or(note)))
        }
        'm' => {
            if n == 1 {
                Ok(("* * * * *".to_string(), None))
            } else if n <= 59 {
                let note = if !60u64.is_multiple_of(n) {
                    Some(format!(
                        "`*/{n}` resets at top of each hour (uneven gap at :00)"
                    ))
                } else {
                    None
                };
                Ok((format!("*/{n} * * * *"), note))
            } else {
                let hours = ((n as f64) / 60.0).round().max(1.0) as u64;
                let note = if hours.checked_mul(60) != Some(n) {
                    Some(format!("rounded `{n}m` to `{hours}h`"))
                } else {
                    None
                };
                let (cron, inner) = interval_to_cron(hours, 'h')?;
                Ok((cron, inner.or(note)))
            }
        }
        'h' => {
            if n == 1 {
                Ok(("0 * * * *".to_string(), None))
            } else if n <= 23 {
                let note = if !24u64.is_multiple_of(n) {
                    Some(format!(
                        "`0 */{n}` resets at midnight (uneven gap at 00:00)"
                    ))
                } else {
                    None
                };
                Ok((format!("0 */{n} * * *"), note))
            } else {
                let days = ((n as f64) / 24.0).round().max(1.0) as u64;
                let note = if days.checked_mul(24) != Some(n) {
                    Some(format!("rounded `{n}h` to `{days}d`"))
                } else {
                    None
                };
                let (cron, inner) = interval_to_cron(days, 'd')?;
                Ok((cron, inner.or(note)))
            }
        }
        'd' => {
            let clamped = n.clamp(1, 31);
            let note = if clamped != n {
                Some(format!("clamped `{n}d` to `{clamped}d`"))
            } else {
                None
            };
            let cron = if clamped == 1 {
                "0 0 * * *".to_string()
            } else {
                format!("0 0 */{clamped} * *")
            };
            Ok((cron, note))
        }
        _ => bail!("unsupported interval unit `{unit}`"),
    }
}

/// A single scheduled prompt job (recurring or one-shot, session-only or durable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CronTask {
    pub id: String,
    pub cron: String,
    pub prompt: String,
    pub created_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_fired_at_ms: Option<u64>,
    #[serde(default = "default_true")]
    pub recurring: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub durable: bool,
    #[serde(default = "default_max_age_days")]
    pub max_age_days: u64,
    #[serde(skip)]
    pub next_fire_at_ms: Option<u64>,
}

fn default_true() -> bool {
    true
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn default_max_age_days() -> u64 {
    DEFAULT_MAX_AGE_DAYS
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct DurableCronFile {
    #[serde(default)]
    tasks: Vec<CronTask>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DurableFileStamp {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn stamp_from_metadata(meta: &fs::Metadata) -> DurableFileStamp {
    #[cfg(unix)]
    let (dev, ino) = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    DurableFileStamp {
        #[cfg(unix)]
        dev,
        #[cfg(unix)]
        ino,
        len: meta.len(),
        modified: meta.modified().ok(),
    }
}

fn read_durable_file_stamp(path: &Path) -> std::io::Result<DurableFileStamp> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "durable schedule path is not a regular file",
        ));
    }
    Ok(stamp_from_metadata(&meta))
}

enum DurableLockOutcome {
    /// Durable persistence is disabled or `scheduled_tasks.json` does not exist on disk.
    Absent,
    /// Acquired advisory file lock and loaded/parsed the durable file cleanly.
    Loaded {
        _lock: fs::File,
        path: PathBuf,
        pruned: bool,
    },
    /// Durable file exists on disk but is a symlink, unreadable, non-regular, or corrupt JSON.
    /// Callers must not overwrite or delete the file or silently drop in-memory durable entries.
    Error(anyhow::Error),
}

struct CronStoreInner {
    durable_path: Option<PathBuf>,
    last_durable_stamp: Option<DurableFileStamp>,
    tasks: Vec<CronTask>,
}

/// Thread-safe per-session + optional durable scheduled task store.
/// Durable tasks persist to `<workdir>/.better/scheduled_tasks.json` ONLY when the workspace
/// has been explicitly trusted by the user (`durable_allowed == true` or `enable_durable`).
pub struct CronStore {
    redactor: SecretRedactor,
    /// Serializes disk I/O (`flock`, reads, atomic writes) so `state` is never held across I/O.
    io_lock: StdMutex<()>,
    /// Fast in-memory snapshot lock; safe to acquire on UI render frames without blocking on disk.
    state: StdMutex<CronStoreInner>,
}

impl CronStore {
    /// Open a `CronStore` for `workdir`.
    /// When `durable_allowed` is `false` (untrusted workspace), `<workdir>/.better/scheduled_tasks.json`
    /// is never read or written and `--durable` requests fail closed.
    pub fn open(workdir: &Path, durable_allowed: bool, redactor: SecretRedactor) -> Arc<Self> {
        if !durable_allowed {
            return Arc::new(Self {
                redactor,
                io_lock: StdMutex::new(()),
                state: StdMutex::new(CronStoreInner {
                    durable_path: None,
                    last_durable_stamp: None,
                    tasks: Vec::new(),
                }),
            });
        }
        let path = workdir.join(".better").join("scheduled_tasks.json");
        let now = now_epoch_ms();
        let (hydrated, stamp) = match load_durable_tasks_checked(&path, now, true) {
            Some((tasks, _, stamp)) => (tasks, Some(stamp)),
            None => (Vec::new(), None),
        };
        Arc::new(Self {
            redactor,
            io_lock: StdMutex::new(()),
            state: StdMutex::new(CronStoreInner {
                durable_path: Some(path),
                last_durable_stamp: stamp,
                tasks: hydrated,
            }),
        })
    }

    pub fn durable_enabled(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .durable_path
            .is_some()
    }

    /// Enable project-local durable persistence mid-session (e.g. immediately after `/trust`)
    /// and hydrate any existing tasks from `<workdir>/.better/scheduled_tasks.json` without
    /// creating `.better/` if no file exists yet.
    pub fn enable_durable(&self, workdir: &Path) {
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let path = workdir.join(".better").join("scheduled_tasks.json");
        let now = now_epoch_ms();
        let already = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .durable_path
            .as_deref()
            == Some(path.as_path());
        let hydrated_with_stamp = if !already && fs::symlink_metadata(&path).is_ok() {
            load_durable_tasks_checked(&path, now, true).map(|(tasks, _, stamp)| (tasks, stamp))
        } else {
            None
        };
        let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
        inner.durable_path = Some(path);
        if let Some((hydrated, stamp)) = hydrated_with_stamp {
            inner.last_durable_stamp = Some(stamp);
            inner.tasks.retain(|t| !t.durable);
            for dt in hydrated {
                if inner.tasks.len() < MAX_CRON_JOBS {
                    inner.tasks.push(dt);
                }
            }
        }
    }

    pub fn add_task(
        &self,
        cron: &str,
        prompt: &str,
        recurring: bool,
        durable: bool,
    ) -> Result<CronTask> {
        self.add_task_at(cron, prompt, recurring, durable, now_epoch_ms())
    }

    pub fn add_task_at(
        &self,
        cron: &str,
        prompt: &str,
        recurring: bool,
        durable: bool,
        now_ms: u64,
    ) -> Result<CronTask> {
        let cron_trimmed = cron.trim();
        let prompt_trimmed = prompt.trim();
        if prompt_trimmed.is_empty() {
            bail!("scheduled task prompt cannot be empty");
        }
        if prompt_trimmed.chars().count() > MAX_CRON_PROMPT_CHARS {
            bail!(
                "scheduled task prompt exceeds {MAX_CRON_PROMPT_CHARS} characters (got {})",
                prompt_trimmed.chars().count()
            );
        }
        if parse_cron_expression(cron_trimmed).is_none() {
            bail!("invalid 5-field cron expression `{cron_trimmed}` (expected `M H DoM Mon DoW`)");
        }
        let now = now_ms;
        let next_fire = next_cron_run_ms(cron_trimmed, now).ok_or_else(|| {
            anyhow!("cron expression `{cron_trimmed}` does not match any date in the next year")
        })?;
        let id = Uuid::new_v4().simple().to_string()[..8].to_string();
        let task = CronTask {
            id,
            cron: cron_trimmed.to_string(),
            prompt: prompt_trimmed.to_string(),
            created_at_ms: now,
            last_fired_at_ms: None,
            recurring,
            durable,
            max_age_days: DEFAULT_MAX_AGE_DAYS,
            next_fire_at_ms: Some(next_fire),
        };

        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (inner.durable_path.clone(), inner.tasks.clone())
        };
        if durable && durable_path.is_none() {
            bail!(
                "durable scheduled tasks require a trusted workspace (run `/trust` first, or omit `--durable` for a session-only loop)"
            );
        }
        let durable_lock = if durable {
            let path = durable_path.expect("checked durable_path.is_some()");
            let lk = acquire_state_file_lock(&path)?;
            sync_durable_tasks_strict(&mut working, &path, now)?;
            Some((lk, path))
        } else {
            None
        };
        prune_expired_in_place(&mut working, now);
        if working.len() >= MAX_CRON_JOBS {
            bail!("too many scheduled jobs (max {MAX_CRON_JOBS}); delete one first");
        }
        working.push(task.clone());
        let mut updated_stamp: Option<Option<DurableFileStamp>> = None;
        if let Some((_, path)) = durable_lock.as_ref() {
            let durable_list = durable_only(&working);
            self.write_durable_locked(path, &durable_list)?;
            updated_stamp = Some(read_durable_file_stamp(path).ok());
        }
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = updated_stamp {
                inner.last_durable_stamp = st;
            }
        }
        drop(durable_lock);
        Ok(task)
    }

    /// Record that job `id` just executed immediately (e.g. initial `/loop` run), advancing
    /// `last_fired_at_ms` and `next_fire_at_ms` past `now_ms` to avoid an immediate double fire.
    pub fn mark_fired(&self, id: &str, now_ms: u64) {
        let target = id.trim();
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (inner.durable_path.clone(), inner.tasks.clone())
        };
        let durable_lk = try_lock_existing_durable(durable_path.as_deref(), &mut working, now_ms);
        let can_mutate_durable = matches!(durable_lk, DurableLockOutcome::Loaded { .. });
        let mut dirty_durable = false;
        let mut prev_durable_task = None;
        if let Some(task) = working.iter_mut().find(|t| t.id == target)
            && (!task.durable || can_mutate_durable)
        {
            if task.durable {
                prev_durable_task = Some(task.clone());
            }
            task.last_fired_at_ms = Some(now_ms);
            task.next_fire_at_ms = next_cron_run_ms(&task.cron, now_ms);
            if task.durable {
                dirty_durable = true;
            }
        }
        let mut new_stamp: Option<Option<DurableFileStamp>> = None;
        match &durable_lk {
            DurableLockOutcome::Loaded { path, .. } => {
                if dirty_durable
                    && self
                        .write_durable_locked(path, &durable_only(&working))
                        .is_err()
                    && let Some(prev) = prev_durable_task
                    && let Some(slot) = working.iter_mut().find(|t| t.id == prev.id)
                {
                    *slot = prev;
                }
                new_stamp = Some(read_durable_file_stamp(path).ok());
            }
            DurableLockOutcome::Absent => {
                new_stamp = Some(None);
            }
            DurableLockOutcome::Error(_) => {}
        }
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = new_stamp {
                inner.last_durable_stamp = st;
            }
        }
        drop(durable_lk);
    }

    pub fn list_tasks(&self) -> Vec<CronTask> {
        let now = now_epoch_ms();
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (inner.durable_path.clone(), inner.tasks.clone())
        };
        let durable_lk = try_lock_existing_durable(durable_path.as_deref(), &mut working, now);
        let new_stamp = match &durable_lk {
            DurableLockOutcome::Loaded { path, .. } => Some(read_durable_file_stamp(path).ok()),
            DurableLockOutcome::Absent => Some(None),
            DurableLockOutcome::Error(_) => None,
        };
        prune_expired_in_place(&mut working, now);
        let out = working.clone();
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = new_stamp {
                inner.last_durable_stamp = st;
            }
        }
        drop(durable_lk);
        out
    }

    /// Pure in-memory count of non-expired scheduled tasks (zero filesystem I/O or `flock`,
    /// safe to call on every UI render frame).
    pub fn active_count(&self) -> usize {
        let now = now_epoch_ms();
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tasks
            .iter()
            .filter(|t| !is_expired(t, now))
            .count()
    }

    /// Pure in-memory snapshot of non-expired scheduled tasks (zero filesystem I/O or `flock`,
    /// safe to call on every UI render frame).
    pub fn list_tasks_cached(&self) -> Vec<CronTask> {
        let now = now_epoch_ms();
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tasks
            .iter()
            .filter(|t| !is_expired(t, now))
            .cloned()
            .collect()
    }

    /// Delete a scheduled task by ID, surfacing durable persistence/parse errors instead of
    /// silently reporting `false` ("not found").
    pub fn delete_task_checked(&self, id: &str) -> Result<bool> {
        let target = id.trim();
        let now = now_epoch_ms();
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (inner.durable_path.clone(), inner.tasks.clone())
        };
        let durable_lk = try_lock_existing_durable(durable_path.as_deref(), &mut working, now);
        let can_mutate_durable = matches!(durable_lk, DurableLockOutcome::Loaded { .. });
        let snapshot_before = working.clone();
        let mut removed_durable = false;
        working.retain(|t| {
            if t.id == target {
                if t.durable && !can_mutate_durable {
                    return true;
                }
                if t.durable {
                    removed_durable = true;
                }
                false
            } else {
                true
            }
        });
        let removed = working.len() < snapshot_before.len();
        let mut new_stamp: Option<Option<DurableFileStamp>> = None;
        let result = match durable_lk {
            DurableLockOutcome::Loaded { _lock, path, .. } => {
                if removed
                    && removed_durable
                    && let Err(err) = self.write_durable_locked(&path, &durable_only(&working))
                {
                    working = snapshot_before;
                    let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    inner.tasks = working;
                    drop(_lock);
                    return Err(err);
                }
                new_stamp = Some(read_durable_file_stamp(&path).ok());
                drop(_lock);
                Ok(removed)
            }
            DurableLockOutcome::Absent => {
                new_stamp = Some(None);
                Ok(removed)
            }
            DurableLockOutcome::Error(err) => {
                if removed {
                    Ok(true)
                } else {
                    Err(err)
                }
            }
        };
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = new_stamp {
                inner.last_durable_stamp = st;
            }
        }
        result
    }

    pub fn delete_task(&self, id: &str) -> bool {
        self.delete_task_checked(id).unwrap_or(false)
    }

    /// Clear all scheduled tasks in this store (both session-only and durable), surfacing durable
    /// read/parse/write failures without overwriting a corrupt or unreadable durable file.
    pub fn clear_all_checked(&self) -> Result<usize> {
        let now = now_epoch_ms();
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (inner.durable_path.clone(), inner.tasks.clone())
        };
        let durable_lk = try_lock_existing_durable(durable_path.as_deref(), &mut working, now);
        let before = working.len();
        let mut new_stamp: Option<Option<DurableFileStamp>> = None;
        let result = match durable_lk {
            DurableLockOutcome::Loaded { _lock, path, .. } => {
                match self.write_durable_locked(&path, &[]) {
                    Ok(()) => {
                        working.clear();
                        new_stamp = Some(read_durable_file_stamp(&path).ok());
                        drop(_lock);
                        Ok(before)
                    }
                    Err(err) => {
                        // Failed to clear durable file on disk; only clear session-only tasks so cache stays accurate.
                        working.retain(|t| t.durable);
                        drop(_lock);
                        Err(err)
                    }
                }
            }
            DurableLockOutcome::Absent => {
                working.clear();
                new_stamp = Some(None);
                Ok(before)
            }
            DurableLockOutcome::Error(err) => {
                // Never overwrite or wipe a corrupt/unreadable/symlinked durable file; clear
                // session-only tasks and surface the persistence error.
                working.retain(|t| t.durable);
                Err(err)
            }
        };
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = new_stamp {
                inner.last_durable_stamp = st;
            }
        }
        result
    }

    /// Clear all scheduled tasks in this store (both session-only and durable).
    pub fn clear_all(&self) -> usize {
        self.clear_all_checked().unwrap_or(0)
    }

    /// Pop at most one due scheduled task at `now_ms`.
    /// - Avoids touching `.better/` or creating lockfiles when no durable file exists on disk.
    /// - Skips `flock` and JSON parsing on idle ticks when the durable file metadata stamp is
    ///   unchanged and no durable task is due or expired.
    /// - Coordinates durable task firing across sessions/processes via lockfile + reload-merge so
    ///   sibling sessions sharing a `workdir` never double-fire the same durable occurrence.
    /// - Recurring tasks older than `max_age_days` expire and are removed automatically.
    /// - One-shot tasks are deleted upon firing.
    /// - Recurring tasks update `last_fired_at_ms` and recompute `next_fire_at_ms` from `now_ms`.
    pub fn take_next_due_task(&self, now_ms: u64) -> Option<CronTask> {
        let _io = self.io_lock.lock().unwrap_or_else(|e| e.into_inner());
        let (durable_path, last_stamp, mut working) = {
            let inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            (
                inner.durable_path.clone(),
                inner.last_durable_stamp,
                inner.tasks.clone(),
            )
        };

        let mut skip_durable_lock = false;
        let mut stamp_update: Option<Option<DurableFileStamp>> = None;
        if let Some(path) = durable_path.as_deref() {
            match read_durable_file_stamp(path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    working.retain(|t| !t.durable);
                    stamp_update = Some(None);
                    skip_durable_lock = true;
                }
                Ok(stamp) => {
                    let any_durable_due_or_expired = working.iter().any(|t| {
                        t.durable
                            && (is_expired(t, now_ms)
                                || t.next_fire_at_ms.is_some_and(|nf| nf <= now_ms))
                    });
                    if Some(stamp) == last_stamp && !any_durable_due_or_expired {
                        skip_durable_lock = true;
                    }
                }
                Err(_) => {}
            }
        } else {
            skip_durable_lock = true;
        }

        let durable_lk = if skip_durable_lock {
            DurableLockOutcome::Absent
        } else {
            try_lock_existing_durable(durable_path.as_deref(), &mut working, now_ms)
        };
        let can_touch_durable = matches!(durable_lk, DurableLockOutcome::Loaded { .. });
        let mut dirty_durable = matches!(
            durable_lk,
            DurableLockOutcome::Loaded { pruned: true, .. }
        );
        dirty_durable |= prune_expired_in_place(&mut working, now_ms);
        let before_fire = working.clone();

        let due_idx = working
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.durable || can_touch_durable)
            .filter_map(|(i, t)| t.next_fire_at_ms.filter(|&nf| nf <= now_ms).map(|nf| (i, nf)))
            .min_by_key(|&(_, nf)| nf)
            .map(|(i, _)| i);

        let mut due = if let Some(idx) = due_idx {
            let task_snapshot = working[idx].clone();
            if task_snapshot.durable {
                dirty_durable = true;
            }
            if task_snapshot.recurring {
                working[idx].last_fired_at_ms = Some(now_ms);
                working[idx].next_fire_at_ms = next_cron_run_ms(&working[idx].cron, now_ms);
                if working[idx].next_fire_at_ms.is_none() {
                    working.remove(idx);
                }
            } else {
                working.remove(idx);
            }
            Some(task_snapshot)
        } else {
            None
        };

        if let DurableLockOutcome::Loaded { ref path, .. } = durable_lk {
            if dirty_durable
                && self
                    .write_durable_locked(path, &durable_only(&working))
                    .is_err()
            {
                // If persisting a durable fire failed, roll back so we don't silently diverge or
                // report a durable occurrence as consumed without persisting it.
                if due.as_ref().is_some_and(|t| t.durable) {
                    working = before_fire;
                    due = None;
                }
            }
            stamp_update = Some(read_durable_file_stamp(path).ok());
        } else if !skip_durable_lock && matches!(durable_lk, DurableLockOutcome::Absent) {
            stamp_update = Some(None);
        }
        {
            let mut inner = self.state.lock().unwrap_or_else(|e| e.into_inner());
            inner.tasks = working;
            if let Some(st) = stamp_update {
                inner.last_durable_stamp = st;
            }
        }
        drop(durable_lk);
        due
    }

    pub fn format_list_for_tool(&self) -> String {
        let tasks = self.list_tasks();
        if tasks.is_empty() {
            return "No active scheduled cron jobs. Use `cron_create` to schedule one.".to_string();
        }
        let mut lines = Vec::with_capacity(tasks.len() + 2);
        lines.push(format!("Scheduled cron jobs ({}):", tasks.len()));
        for t in tasks {
            let scope = if t.durable { "durable" } else { "session" };
            let kind = if t.recurring { "recurring" } else { "once" };
            let next_str = t
                .next_fire_at_ms
                .and_then(|ms| Utc.timestamp_millis_opt(ms as i64).single())
                .map(|dt| dt.with_timezone(&Local).format("%H:%M:%S").to_string())
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "- `{}` [{} · {} · next {}] `{}` ({}) — {}",
                t.id,
                kind,
                scope,
                next_str,
                t.cron,
                cron_to_human(&t.cron),
                t.prompt
            ));
        }
        lines.push("Use `cron_delete(id=...)` to cancel a job.".to_string());
        lines.join("\n")
    }

    pub fn format_list(&self) -> String {
        let tasks = self.list_tasks();
        if tasks.is_empty() {
            return format!(
                "No active scheduled loops.\nUsage: `/loop [interval] <prompt>` (e.g. `/loop 5m check CI`, default {DEFAULT_LOOP_INTERVAL})."
            );
        }
        let mut lines = Vec::with_capacity(tasks.len() + 2);
        lines.push(format!("Scheduled loops ({}):", tasks.len()));
        for t in tasks {
            let scope = if t.durable { "durable" } else { "session" };
            let kind = if t.recurring { "recurring" } else { "once" };
            let next_str = t
                .next_fire_at_ms
                .and_then(|ms| Utc.timestamp_millis_opt(ms as i64).single())
                .map(|dt| dt.with_timezone(&Local).format("%H:%M:%S").to_string())
                .unwrap_or_else(|| "-".to_string());
            lines.push(format!(
                "- `{}` [{} · {} · next {}] `{}` ({}) — {}",
                t.id,
                kind,
                scope,
                next_str,
                t.cron,
                cron_to_human(&t.cron),
                t.prompt
            ));
        }
        lines.push("Cancel with `/loop delete <id>` or `/loop clear`.".to_string());
        lines.join("\n")
    }

    fn write_durable_locked(&self, path: &Path, durable_tasks: &[CronTask]) -> Result<()> {
        if durable_tasks.is_empty() {
            match fs::symlink_metadata(path) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    bail!("refusing to remove symlinked durable schedule file: {}", path.display());
                }
                Ok(_) => fs::remove_file(path)?,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            return Ok(());
        }
        let redacted_tasks: Vec<CronTask> = durable_tasks
            .iter()
            .cloned()
            .map(|mut t| {
                t.prompt = self.redactor.redact(&t.prompt);
                t
            })
            .collect();
        let file = DurableCronFile {
            tasks: redacted_tasks,
        };
        let bytes = serde_json::to_vec_pretty(&file)?;
        write_atomic(path, &bytes, false)
    }
}

/// Lock and sync durable tasks ONLY when `<workdir>/.better/scheduled_tasks.json` already exists.
/// Never creates `.better/` or its lockfile on read/poll in clean workspaces, and distinguishes
/// `NotFound` from symlink/read/parse failures so callers never wipe corrupt durable files.
fn try_lock_existing_durable(
    durable_path: Option<&Path>,
    tasks: &mut Vec<CronTask>,
    now_ms: u64,
) -> DurableLockOutcome {
    let Some(path) = durable_path.map(Path::to_path_buf) else {
        return DurableLockOutcome::Absent;
    };
    if let Some(parent) = path.parent()
        && let Ok(pmeta) = fs::symlink_metadata(parent)
        && pmeta.file_type().is_symlink()
    {
        return DurableLockOutcome::Error(anyhow!(
            "refusing to use symlinked durable schedule directory: {}",
            parent.display()
        ));
    }
    match fs::symlink_metadata(&path) {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            // File removed externally (or never created): clear stale in-memory durable entries
            // without creating `.better/` or lockfiles.
            tasks.retain(|t| !t.durable);
            return DurableLockOutcome::Absent;
        }
        Err(err) => return DurableLockOutcome::Error(err.into()),
        Ok(meta) if meta.file_type().is_symlink() => {
            return DurableLockOutcome::Error(anyhow!(
                "refusing to read symlinked durable schedule file: {}",
                path.display()
            ));
        }
        Ok(meta) if !meta.is_file() => {
            return DurableLockOutcome::Error(anyhow!(
                "durable schedule path is not a regular file: {}",
                path.display()
            ));
        }
        Ok(_) => {}
    }
    let lk = match acquire_state_file_lock(&path) {
        Ok(lk) => lk,
        Err(err) => return DurableLockOutcome::Error(err),
    };
    if matches!(
        fs::symlink_metadata(&path),
        Err(ref err) if err.kind() == std::io::ErrorKind::NotFound
    ) {
        tasks.retain(|t| !t.durable);
        return DurableLockOutcome::Absent;
    }
    match sync_durable_tasks_strict(tasks, &path, now_ms) {
        Ok(pruned) => DurableLockOutcome::Loaded {
            _lock: lk,
            path,
            pruned,
        },
        Err(err) => DurableLockOutcome::Error(err),
    }
}

fn is_expired(task: &CronTask, now_ms: u64) -> bool {
    let eff_age = task.max_age_days.clamp(1, DEFAULT_MAX_AGE_DAYS);
    task.recurring && now_ms.saturating_sub(task.created_at_ms) >= eff_age.saturating_mul(MS_PER_DAY)
}

fn prune_expired_in_place(tasks: &mut Vec<CronTask>, now_ms: u64) -> bool {
    let mut dirty_durable = false;
    tasks.retain(|t| {
        let exp = is_expired(t, now_ms);
        if exp && t.durable {
            dirty_durable = true;
        }
        !exp
    });
    dirty_durable
}

fn durable_only(tasks: &[CronTask]) -> Vec<CronTask> {
    tasks.iter().filter(|t| t.durable).cloned().collect()
}

/// Strict sync that fails closed on symlinks, unreadable files, or corrupt durable JSON instead of
/// silently wiping previously stored durable tasks.
fn sync_durable_tasks_strict(tasks: &mut Vec<CronTask>, path: &Path, now_ms: u64) -> Result<bool> {
    if let Some(parent) = path.parent()
        && let Ok(pmeta) = fs::symlink_metadata(parent)
        && pmeta.file_type().is_symlink()
    {
        bail!("refusing to use symlinked durable schedule directory: {}", parent.display());
    }
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to read symlinked durable schedule file: {}", path.display());
            }
            if !meta.is_file() {
                bail!("durable schedule path is not a regular file: {}", path.display());
            }
            let raw = fs::read_to_string(path)?;
            let file: DurableCronFile = serde_json::from_str(&raw).map_err(|e| {
                anyhow!(
                    "corrupt durable schedule file {}: {e}",
                    path.display()
                )
            })?;
            let (disk_tasks, pruned_any) = hydrate_durable_file(file, now_ms, false);
            merge_loaded_durable_tasks(tasks, disk_tasks, now_ms);
            Ok(pruned_any)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            tasks.retain(|t| !t.durable);
            Ok(false)
        }
        Err(err) => Err(err.into()),
    }
}

fn merge_loaded_durable_tasks(
    tasks: &mut Vec<CronTask>,
    disk_tasks: Vec<CronTask>,
    now_ms: u64,
) {
    let existing_durable: HashMap<String, CronTask> = tasks
        .iter()
        .filter(|t| t.durable)
        .map(|t| (t.id.clone(), t.clone()))
        .collect();
    tasks.retain(|t| !t.durable);

    for mut dt in disk_tasks {
        if let Some(prev) = existing_durable.get(&dt.id)
            && prev.last_fired_at_ms == dt.last_fired_at_ms
            && prev.cron == dt.cron
            && prev.next_fire_at_ms.is_some()
        {
            dt.next_fire_at_ms = prev.next_fire_at_ms;
        } else if dt.recurring {
            // Newly discovered recurring durable task: anchor at the latest of last_fired_at_ms
            // and now_ms (matching `open()`) to avoid bursting missed historical occurrences.
            let anchor = dt.last_fired_at_ms.unwrap_or(now_ms).max(now_ms);
            dt.next_fire_at_ms = next_cron_run_ms(&dt.cron, anchor);
        } else {
            // Newly discovered one-shot durable task: preserve `created_at_ms`-anchored
            // `next_fire_at_ms` from `hydrate_durable_file` so overdue one-shots still fire.
            if dt.next_fire_at_ms.is_none() {
                let anchor = dt.last_fired_at_ms.unwrap_or(dt.created_at_ms);
                dt.next_fire_at_ms = next_cron_run_ms(&dt.cron, anchor);
            }
        }
        if dt.next_fire_at_ms.is_some() {
            tasks.push(dt);
        }
    }
}

fn load_durable_tasks_checked(
    path: &Path,
    now_ms: u64,
    anchor_at_now: bool,
) -> Option<(Vec<CronTask>, bool, DurableFileStamp)> {
    use std::io::Read;
    if let Some(parent) = path.parent()
        && let Ok(pmeta) = fs::symlink_metadata(parent)
        && pmeta.file_type().is_symlink()
    {
        return None;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let mut f = fs::File::open(path).ok()?;
    let fmeta = f.metadata().ok()?;
    if !fmeta.is_file() {
        return None;
    }
    let mut raw = String::new();
    f.read_to_string(&mut raw).ok()?;
    let file = serde_json::from_str::<DurableCronFile>(&raw).ok()?;
    let (tasks, pruned) = hydrate_durable_file(file, now_ms, anchor_at_now);
    Some((tasks, pruned, stamp_from_metadata(&fmeta)))
}

fn hydrate_durable_file(
    file: DurableCronFile,
    now_ms: u64,
    anchor_at_now: bool,
) -> (Vec<CronTask>, bool) {
    let mut out = Vec::new();
    let mut pruned_any = file.tasks.is_empty();
    for mut t in file.tasks {
        if parse_cron_expression(&t.cron).is_none()
            || t.prompt.trim().is_empty()
            || t.prompt.chars().count() > MAX_CRON_PROMPT_CHARS
        {
            pruned_any = true;
            continue;
        }
        t.max_age_days = t.max_age_days.clamp(1, DEFAULT_MAX_AGE_DAYS);
        if t.created_at_ms > now_ms {
            t.created_at_ms = now_ms;
        }
        if is_expired(&t, now_ms) {
            pruned_any = true;
            continue;
        }
        t.durable = true;
        // Anchor recurring tasks at `now_ms` on startup to avoid bursting missed historical
        // occurrences, while keeping one-shot durable tasks anchored at `created_at_ms` so
        // overdue one-shots still fire instead of being pushed into next year.
        let anchor = if anchor_at_now && t.recurring {
            t.last_fired_at_ms.unwrap_or(now_ms).max(now_ms)
        } else {
            t.last_fired_at_ms.unwrap_or(t.created_at_ms)
        };
        t.next_fire_at_ms = next_cron_run_ms(&t.cron, anchor);
        if t.next_fire_at_ms.is_some() {
            out.push(t);
            if out.len() >= MAX_CRON_JOBS {
                break;
            }
        } else {
            pruned_any = true;
        }
    }
    (out, pruned_any)
}

/// Model-callable `cron_create` tool.
pub struct CronCreateTool {
    store: Arc<CronStore>,
}

impl CronCreateTool {
    pub fn new(store: Arc<CronStore>) -> Arc<Self> {
        Arc::new(Self { store })
    }
}

#[async_trait]
impl AgentTool for CronCreateTool {
    fn name(&self) -> &str {
        "cron_create"
    }

    fn spec(&self) -> ToolSpec {
        let durable_desc = if self.store.durable_enabled() {
            "true = persist to `.better/scheduled_tasks.json` (workspace is trusted); false (default) = session-only."
        } else {
            "true = persist to `.better/scheduled_tasks.json` (currently unavailable because workspace is untrusted; use `durable: false` for session-only); false (default) = session-only."
        };
        ToolSpec {
            name: "cron_create".to_string(),
            description: format!(
                "Schedule a recurring or one-shot prompt using a 5-field local-time cron expression (`M H DoM Mon DoW`, e.g. `*/5 * * * *`). Recurring jobs auto-expire after {DEFAULT_MAX_AGE_DAYS} days. Scheduled jobs only fire while the session is idle and no `/goal` is active."
            ),
            parameters: json!({
                "type": "object",
                "properties": {
                    "cron": {
                        "type": "string",
                        "description": "5-field local-time cron expression: `M H DoM Mon DoW`."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Prompt to execute each time the schedule fires."
                    },
                    "recurring": {
                        "type": "boolean",
                        "description": "true (default) = repeat on every match; false = fire once and delete."
                    },
                    "durable": {
                        "type": "boolean",
                        "description": durable_desc
                    }
                },
                "required": ["cron", "prompt"],
                "additionalProperties": false
            }),
        }
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        if ctx.identity.depth > 0 {
            return Ok(ToolExecOutput::err(
                "only the root lead session may create scheduled cron jobs",
            ));
        }
        let Some(cron) = args.get("cron").and_then(Value::as_str) else {
            return Ok(ToolExecOutput::err("missing required string field `cron`"));
        };
        let Some(prompt) = args.get("prompt").and_then(Value::as_str) else {
            return Ok(ToolExecOutput::err("missing required string field `prompt`"));
        };
        let recurring = args
            .get("recurring")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let durable = args
            .get("durable")
            .and_then(Value::as_bool)
            .unwrap_or(false);

        if durable && !self.store.durable_enabled() {
            return Ok(ToolExecOutput::err(
                "durable scheduled tasks require a trusted workspace; retry with `durable: false` for a session-only schedule (or ask the user to trust the workspace)",
            ));
        }

        match self.store.add_task(cron, prompt, recurring, durable) {
            Ok(task) => {
                let res = json!({
                    "id": task.id,
                    "cron": task.cron,
                    "human_schedule": cron_to_human(&task.cron),
                    "recurring": task.recurring,
                    "durable": task.durable,
                    "max_age_days": task.max_age_days,
                });
                Ok(ToolExecOutput::ok(serde_json::to_string_pretty(&res)?))
            }
            Err(err) => Ok(ToolExecOutput::err(err.to_string())),
        }
    }
}

/// Model-callable `cron_list` tool.
pub struct CronListTool {
    store: Arc<CronStore>,
}

impl CronListTool {
    pub fn new(store: Arc<CronStore>) -> Arc<Self> {
        Arc::new(Self { store })
    }
}

#[async_trait]
impl AgentTool for CronListTool {
    fn name(&self) -> &str {
        "cron_list"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "cron_list".to_string(),
            description: "List all active scheduled `/loop` and cron jobs in the current session."
                .to_string(),
            parameters: json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    fn is_concurrency_safe(&self, _args: &Value) -> bool {
        true
    }

    async fn execute(
        &self,
        _ctx: &ToolExecContext,
        _args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        Ok(ToolExecOutput::ok(self.store.format_list_for_tool()))
    }
}

/// Model-callable `cron_delete` tool.
pub struct CronDeleteTool {
    store: Arc<CronStore>,
}

impl CronDeleteTool {
    pub fn new(store: Arc<CronStore>) -> Arc<Self> {
        Arc::new(Self { store })
    }
}

#[async_trait]
impl AgentTool for CronDeleteTool {
    fn name(&self) -> &str {
        "cron_delete"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "cron_delete".to_string(),
            description: "Cancel and remove a scheduled cron / `/loop` job by its ID.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Job ID returned by `cron_create` or `/loop list`."
                    }
                },
                "required": ["id"],
                "additionalProperties": false
            }),
        }
    }

    async fn execute(
        &self,
        ctx: &ToolExecContext,
        args: Value,
        _cancel: CancellationToken,
    ) -> Result<ToolExecOutput> {
        if ctx.identity.depth > 0 {
            return Ok(ToolExecOutput::err(
                "only the root lead session may delete scheduled cron jobs",
            ));
        }
        let Some(id) = args.get("id").and_then(Value::as_str) else {
            return Ok(ToolExecOutput::err("missing required string field `id`"));
        };
        match self.store.delete_task_checked(id) {
            Ok(true) => Ok(ToolExecOutput::ok(format!("Deleted scheduled job `{id}`."))),
            Ok(false) => Ok(ToolExecOutput::err(format!(
                "scheduled job `{id}` not found"
            ))),
            Err(err) => Ok(ToolExecOutput::err(format!(
                "failed to delete scheduled job `{id}`: {err}"
            ))),
        }
    }
}

/// Build the full Lead-only autonomy toolset (`goal`, `cron_create`, `cron_list`, `cron_delete`).
pub fn build_autonomy_tools(
    goal_store: Arc<GoalStore>,
    cron_store: Arc<CronStore>,
) -> Vec<Arc<dyn AgentTool>> {
    vec![
        GoalTool::new(goal_store),
        CronCreateTool::new(Arc::clone(&cron_store)),
        CronListTool::new(Arc::clone(&cron_store)),
        CronDeleteTool::new(cron_store),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parses_five_field_cron_and_computes_future_runs() {
        let fields = parse_cron_expression("*/15 9-17 * * 1-5").unwrap();
        assert_eq!(fields.minute, vec![0, 15, 30, 45]);
        assert_eq!(fields.hour, vec![9, 10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(fields.day_of_week, vec![1, 2, 3, 4, 5]);

        // Sunday alias 7 maps to 0
        let sun = parse_cron_expression("0 0 * * 5-7").unwrap();
        assert_eq!(sun.day_of_week, vec![0, 5, 6]);

        assert!(parse_cron_expression("*/0 * * * *").is_none());
        assert!(parse_cron_expression("60 * * * *").is_none());
        assert!(parse_cron_expression("* * *").is_none());

        let now = now_epoch_ms();
        let next = next_cron_run_ms("*/5 * * * *", now).unwrap();
        assert!(next > now);
        assert!(next - now <= 6 * 60 * 1000);

        // Midnight schedule on a specific date must NOT be skipped when starting at 14:20 on the prior day.
        let june14_1420 = Local
            .with_ymd_and_hms(2026, 6, 14, 14, 20, 0)
            .earliest()
            .unwrap();
        let june15_0000 = Local
            .with_ymd_and_hms(2026, 6, 15, 0, 0, 0)
            .earliest()
            .unwrap();
        let next_mid = next_cron_run_ms("0 0 15 6 *", june14_1420.timestamp_millis() as u64)
            .expect("must find June 15 00:00");
        assert_eq!(next_mid, june15_0000.timestamp_millis() as u64);
    }

    #[test]
    fn parses_loop_command_priority_rules() {
        assert_eq!(parse_loop_command("").unwrap(), LoopCommand::List);
        assert_eq!(parse_loop_command("list").unwrap(), LoopCommand::List);
        assert_eq!(parse_loop_command("clear").unwrap(), LoopCommand::Clear);
        assert_eq!(
            parse_loop_command("delete abcd1234").unwrap(),
            LoopCommand::Delete {
                id: "abcd1234".into()
            }
        );

        // Natural-language prompts starting with `stop`/`delete` are NOT hijacked as Delete.
        match parse_loop_command("stop stale containers every 5m").unwrap() {
            LoopCommand::Schedule { cron, prompt, .. } => {
                assert_eq!(cron, "*/5 * * * *");
                assert_eq!(prompt, "stop stale containers");
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Reject bare `--durable`, subcommand + `--durable`, and zero intervals.
        assert!(parse_loop_command("--durable").is_err());
        assert!(parse_loop_command("list --durable").is_err());
        assert!(parse_loop_command("0m check").is_err());
        // Huge intervals clamp without integer overflow panic.
        assert!(parse_loop_command("18446744073709551615h check").is_ok());

        // Rule 1: leading interval
        match parse_loop_command("5m /code-check").unwrap() {
            LoopCommand::Schedule { cron, prompt, .. } => {
                assert_eq!(cron, "*/5 * * * *");
                assert_eq!(prompt, "/code-check");
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Rule 2: trailing `every` clause
        match parse_loop_command("check deploy every 20m").unwrap() {
            LoopCommand::Schedule { cron, prompt, .. } => {
                assert_eq!(cron, "*/20 * * * *");
                assert_eq!(prompt, "check deploy");
            }
            other => panic!("unexpected: {other:?}"),
        }
        match parse_loop_command("run tests every 2 hours --durable").unwrap() {
            LoopCommand::Schedule {
                cron,
                prompt,
                durable,
                ..
            } => {
                assert_eq!(cron, "0 */2 * * *");
                assert_eq!(prompt, "run tests");
                assert!(durable);
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Rule 3: non-time "every" phrase keeps default 10m
        match parse_loop_command("check every PR").unwrap() {
            LoopCommand::Schedule { cron, prompt, .. } => {
                assert_eq!(cron, "*/10 * * * *");
                assert_eq!(prompt, "check every PR");
            }
            other => panic!("unexpected: {other:?}"),
        }

        // Seconds round up to 1m
        match parse_loop_command("30s check build").unwrap() {
            LoopCommand::Schedule {
                cron,
                rounded_note,
                ..
            } => {
                assert_eq!(cron, "* * * * *");
                assert!(rounded_note.is_some());
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn cron_store_trust_gate_dedup_mark_fired_and_expiry() {
        let dir = tempdir().unwrap();
        let trusted = CronStore::open(dir.path(), true, SecretRedactor::default());

        // Polling/counting/listing on a clean trusted workspace must NEVER create `.better/`.
        assert_eq!(trusted.active_count(), 0);
        assert!(trusted.list_tasks().is_empty());
        assert!(trusted.take_next_due_task(now_epoch_ms()).is_none());
        assert!(!dir.path().join(".better").exists());

        let one_shot = trusted
            .add_task("* * * * *", "one-shot ping", false, false)
            .unwrap();
        // Session-only tasks also must NOT create `.better/`.
        assert!(!dir.path().join(".better").exists());

        let rec = trusted
            .add_task("*/5 * * * *", "recurring check", true, true)
            .unwrap();
        assert_eq!(trusted.active_count(), 2);

        // Untrusted store MUST ignore on-disk `.better/scheduled_tasks.json` and refuse `--durable`,
        // then `enable_durable` mid-session immediately activates durable persistence & hydration.
        let untrusted = CronStore::open(dir.path(), false, SecretRedactor::default());
        assert_eq!(untrusted.active_count(), 0);
        assert!(untrusted.add_task("*/5 * * * *", "x", true, true).is_err());
        untrusted.enable_durable(dir.path());
        assert!(untrusted.durable_enabled());
        assert_eq!(untrusted.active_count(), 1);
        assert_eq!(untrusted.list_tasks()[0].id, rec.id);

        // Two trusted sessions share durable state cleanly without double-firing the same tick.
        let sibling = CronStore::open(dir.path(), true, SecretRedactor::default());
        assert_eq!(sibling.active_count(), 1);
        assert_eq!(sibling.list_tasks()[0].id, rec.id);

        // Fire one-shot at its due timestamp -> auto-deleted.
        let due_one = one_shot.next_fire_at_ms.unwrap();
        let fired = trusted.take_next_due_task(due_one).unwrap();
        assert_eq!(fired.id, one_shot.id);
        assert_eq!(trusted.active_count(), 1);

        // Fire durable recurring job on session A -> session B sees updated disk state and does NOT double-fire.
        let due_rec = sibling.list_tasks()[0].next_fire_at_ms.unwrap();
        assert_eq!(trusted.take_next_due_task(due_rec).unwrap().id, rec.id);
        assert!(sibling.take_next_due_task(due_rec + 500).is_none());

        // `mark_fired` advances next_fire past immediate initial execution.
        let next_after = trusted.list_tasks()[0].next_fire_at_ms.unwrap();
        trusted.mark_fired(&rec.id, next_after + 1000);
        assert!(trusted.take_next_due_task(next_after + 1500).is_none());

        // Advance past 7-day max age -> recurring task auto-expires.
        let expired_ts = rec.created_at_ms + 8 * MS_PER_DAY;
        assert!(trusted.take_next_due_task(expired_ts).is_none());
        assert_eq!(trusted.active_count(), 0);
    }

    #[test]
    fn corrupt_durable_file_is_never_wiped_and_overdue_one_shot_fires_on_reopen() {
        let dir = tempdir().unwrap();
        let better_dir = dir.path().join(".better");
        fs::create_dir_all(&better_dir).unwrap();
        let sched_path = better_dir.join("scheduled_tasks.json");

        // 1. Corrupt durable JSON: `clear_all_checked` and `delete_task_checked` must return Err
        //    and preserve the corrupt file on disk untouched.
        let corrupt = "{ not valid json";
        fs::write(&sched_path, corrupt).unwrap();
        let store = CronStore::open(dir.path(), true, SecretRedactor::default());
        assert!(store.clear_all_checked().is_err());
        assert!(store.delete_task_checked("missing").is_err());
        assert_eq!(fs::read_to_string(&sched_path).unwrap(), corrupt);

        // 2. Overdue one-shot durable task: `open()` must preserve its `created_at_ms`-anchored
        //    schedule so `take_next_due_task(now)` fires it immediately instead of pushing it out.
        let now = now_epoch_ms();
        let created_past = now.saturating_sub(10 * 60 * 1000);
        let one_shot_file = DurableCronFile {
            tasks: vec![CronTask {
                id: "oneshot1".into(),
                cron: "* * * * *".into(),
                prompt: "run overdue one-shot".into(),
                created_at_ms: created_past,
                last_fired_at_ms: None,
                recurring: false,
                durable: true,
                max_age_days: DEFAULT_MAX_AGE_DAYS,
                next_fire_at_ms: None,
            }],
        };
        fs::write(
            &sched_path,
            serde_json::to_vec_pretty(&one_shot_file).unwrap(),
        )
        .unwrap();

        let reopened = CronStore::open(dir.path(), true, SecretRedactor::default());
        let tasks = reopened.list_tasks_cached();
        assert_eq!(tasks.len(), 1);
        assert!(
            tasks[0].next_fire_at_ms.unwrap() <= now,
            "overdue one-shot durable task should remain due upon reopen"
        );
        let fired = reopened.take_next_due_task(now);
        assert_eq!(fired.as_ref().map(|t| t.id.as_str()), Some("oneshot1"));
    }
}
