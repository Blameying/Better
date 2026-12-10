use better_protocol::ToolOutputPreview;
use better_providers::ToolSpec;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::hooks::{BashHook, HookDecision};

/// Return the built-in `bash` tool schema with `command`, `description`, and bounded `timeout_s`.
pub fn bash_tool_specs(user: &str, default_timeout_s: u64) -> Vec<ToolSpec> {
    vec![ToolSpec {
        name: "bash".to_string(),
        description: format!(
            "Run a bash command (bash -lc) as {user} in the session working directory. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds (default {default_timeout_s}s, allowed range 1..=86400). For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
        ),
        parameters: json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "timeout_s": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 86400,
                    "description": format!("Seconds before the command is killed (1..=86400, default {default_timeout_s}).")
                },
                "description": {
                    "type": "string",
                    "description": "Required: a clear, concise description of what this command does, in active voice and in the person's language. Keep it brief and do not echo raw flags or long paths."
                }
            },
            "required": ["command", "description"],
            "additionalProperties": false
        }),
    }]
}

#[derive(Debug, Clone)]
pub struct ParsedBashArgs {
    pub command: String,
    pub description: Option<String>,
    pub timeout_s: u64,
}

pub fn parse_bash_args(raw_json: &str, default_timeout_s: u64) -> Result<ParsedBashArgs, String> {
    let val: Value =
        serde_json::from_str(raw_json).map_err(|e| format!("bash: arguments are not valid JSON ({e})"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "bash: arguments must be a JSON object; nothing was run".to_string())?;
    let command = obj
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "bash: missing or invalid argument `command`; nothing was run".to_string())?
        .to_string();
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let timeout_s = match obj.get("timeout_s") {
        None | Some(Value::Null) => default_timeout_s,
        Some(Value::Number(n)) => n
            .as_u64()
            .or_else(|| n.as_f64().map(|f| f.max(0.0) as u64))
            .ok_or_else(|| "bash: timeout_s must be a positive integer".to_string())?,
        Some(Value::String(s)) => s
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("bash: timeout_s must be a number of seconds, got {s:?}"))?,
        Some(other) => {
            return Err(format!(
                "bash: timeout_s must be a number of seconds, got {other}"
            ));
        }
    };
    if !(1..=86_400).contains(&timeout_s) {
        return Err(format!(
            "bash: timeout_s must be between 1 and 86400 seconds, got {timeout_s}; the command was not run"
        ));
    }
    Ok(ParsedBashArgs {
        command,
        description,
        timeout_s,
    })
}

/// Truncate long outputs in the middle, preserving both head and tail plus the full file path.
pub fn truncate_middle(text: &str, limit: usize, full_path: Option<&str>) -> String {
    let char_count = text.chars().count();
    if limit == 0 || char_count <= limit {
        return text.to_string();
    }
    let head = limit / 2;
    let tail = limit - head;
    let removed = char_count - head - tail;
    let head_str: String = text.chars().take(head).collect();
    let tail_str: String = text.chars().skip(char_count - tail).collect();
    let where_hint = full_path
        .map(|p| format!("; full output: {p}"))
        .unwrap_or_default();
    format!("{head_str}\n…[{removed} chars truncated{where_hint}]…\n{tail_str}")
}

/// Marker error returned when a running bash process group was aborted via `CancellationToken`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BashCancelled;

/// Result of executing one `bash` command.
pub struct BashExecution {
    pub tool_result_text: String,
    pub preview: ToolOutputPreview,
    pub blocked_by_hook: bool,
}

/// Execute a bash command inside an isolated process group, writing full output to `out_file`,
/// enforcing `timeout_s`, and cleaning up the entire process group on timeout or cancellation.
#[allow(clippy::too_many_arguments)]
pub async fn run_bash(
    args: &ParsedBashArgs,
    workdir: &Path,
    out_file: &Path,
    env: &HashMap<String, String>,
    max_chars: usize,
    hook: &dyn BashHook,
    cancel: CancellationToken,
) -> Result<BashExecution, BashCancelled> {
    if let HookDecision::Block(reason) = hook.pre_bash(&args.command).await {
        let msg = format!("bash: blocked by hook: {reason}");
        return Ok(BashExecution {
            tool_result_text: msg.clone(),
            preview: ToolOutputPreview {
                exit_code: Some(126),
                killed: false,
                duration_s: 0.0,
                total_chars: msg.len(),
                full_output_path: None,
                text: msg,
            },
            blocked_by_hook: true,
        });
    }

    let _ = std::fs::create_dir_all(workdir);
    if let Some(parent) = out_file.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let file = match File::create(out_file) {
        Ok(f) => f,
        Err(e) => {
            let msg = format!("bash: failed to open output log: {e}");
            return Ok(BashExecution {
                tool_result_text: msg.clone(),
                preview: ToolOutputPreview {
                    exit_code: Some(1),
                    killed: false,
                    duration_s: 0.0,
                    total_chars: msg.len(),
                    full_output_path: None,
                    text: msg,
                },
                blocked_by_hook: false,
            });
        }
    };
    let stderr_file = match file.try_clone() {
        Ok(f) => f,
        Err(e) => {
            let msg = format!("bash: failed to clone output handle: {e}");
            return Ok(BashExecution {
                tool_result_text: msg.clone(),
                preview: ToolOutputPreview {
                    exit_code: Some(1),
                    killed: false,
                    duration_s: 0.0,
                    total_chars: msg.len(),
                    full_output_path: None,
                    text: msg,
                },
                blocked_by_hook: false,
            });
        }
    };

    // Login shell (`bash -lc`) may reset or reorder `PATH` via `/etc/profile` or macOS `path_helper`.
    // Re-prepend `$BETTER_HARNESS_DIR/scripts` inside the shell before running the user's command.
    let shell_command = if env.contains_key("BETTER_HARNESS_DIR") {
        format!(
            "if [ -n \"${{BETTER_HARNESS_DIR:-}}\" ] && [ -d \"$BETTER_HARNESS_DIR/scripts\" ] && [ ! -L \"$BETTER_HARNESS_DIR/scripts\" ]; then export PATH=\"$BETTER_HARNESS_DIR/scripts:$PATH\"; fi\n{}",
            args.command
        )
    } else {
        args.command.clone()
    };

    let mut cmd = Command::new("bash");
    cmd.args(["-lc", &shell_command])
        .current_dir(workdir)
        .env_clear()
        .envs(env)
        .stdin(Stdio::null())
        .stdout(Stdio::from(file))
        .stderr(Stdio::from(stderr_file));

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }

    let started = Instant::now();
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("bash: failed to spawn shell: {e}");
            return Ok(BashExecution {
                tool_result_text: msg.clone(),
                preview: ToolOutputPreview {
                    exit_code: Some(127),
                    killed: false,
                    duration_s: 0.0,
                    total_chars: msg.len(),
                    full_output_path: None,
                    text: msg,
                },
                blocked_by_hook: false,
            });
        }
    };

    let pid = child.id();
    let timeout = Duration::from_secs(args.timeout_s);
    let mut killed = false;
    let exit_code: Option<i32>;

    tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            kill_process_group(pid, &mut child).await;
            return Err(BashCancelled);
        }
        res = tokio::time::timeout(timeout, child.wait()) => {
            match res {
                Ok(Ok(status)) => {
                    exit_code = status.code();
                }
                Ok(Err(_)) => {
                    exit_code = Some(-1);
                }
                Err(_) => {
                    killed = true;
                    kill_process_group(pid, &mut child).await;
                    exit_code = None;
                }
            }
        }
    }

    let dur = started.elapsed().as_secs_f64();
    hook.post_bash(&args.command, exit_code, dur).await;

    let raw_bytes = read_bounded_file(out_file, 4_000_000);
    let text = String::from_utf8_lossy(&raw_bytes).to_string();
    let total_chars = text.chars().count();
    let path_str = out_file.display().to_string();
    let shown = truncate_middle(&text, max_chars, Some(&path_str));
    let tail = if killed {
        format!("[killed after {}s timeout]", args.timeout_s)
    } else {
        format!("[exit {}, {:.1}s]", exit_code.unwrap_or(-1), dur)
    };
    let tool_result_text = if shown.trim().is_empty() {
        tail
    } else {
        format!("{}\n{}", shown.trim_end_matches('\n'), tail)
    };

    Ok(BashExecution {
        tool_result_text: tool_result_text.clone(),
        preview: ToolOutputPreview {
            exit_code,
            killed,
            duration_s: (dur * 10.0).round() / 10.0,
            total_chars,
            full_output_path: Some(path_str),
            text: tool_result_text,
        },
        blocked_by_hook: false,
    })
}

pub(crate) async fn kill_process_group(pid: Option<u32>, child: &mut tokio::process::Child) {
    #[cfg(unix)]
    if let Some(p) = pid
        && p > 0
    {
        let _ = Command::new("kill")
            .args(["-9", &format!("-{p}")])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await;
    }
    let _ = child.kill().await;
    let _ = child.wait().await;
}

fn read_bounded_file(path: &Path, max_bytes: usize) -> Vec<u8> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = File::open(path) else {
        return Vec::new();
    };
    let Ok(meta) = f.metadata() else {
        return Vec::new();
    };
    let size = meta.len() as usize;
    if size <= max_bytes {
        let mut buf = Vec::with_capacity(size);
        let _ = f.read_to_end(&mut buf);
        return buf;
    }
    let half = max_bytes / 2;
    let mut head = vec![0u8; half];
    let _ = f.read_exact(&mut head);
    let _ = f.seek(SeekFrom::End(-(half as i64)));
    let mut tail = vec![0u8; half];
    let _ = f.read_exact(&mut tail);
    let omitted = size - max_bytes;
    let marker = format!(
        "\n…[{omitted} bytes omitted here; full output: {}]…\n",
        path.display()
    );
    let mut out = Vec::with_capacity(max_bytes + marker.len());
    out.extend_from_slice(&head);
    out.extend_from_slice(marker.as_bytes());
    out.extend_from_slice(&tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::NoopHook;
    use tempfile::tempdir;

    #[test]
    fn truncates_middle_cleanly() {
        let s = "0123456789abcdefghij";
        let out = truncate_middle(s, 10, Some("/tmp/out.txt"));
        assert!(out.starts_with("01234"));
        assert!(out.ends_with("fghij"));
        assert!(out.contains("10 chars truncated; full output: /tmp/out.txt"));
    }

    #[tokio::test]
    async fn executes_bash_and_kills_on_timeout() {
        let dir = tempdir().unwrap();
        let env: HashMap<String, String> = std::env::vars().collect();
        let out_file = dir.path().join("ok.txt");
        let args = ParsedBashArgs {
            command: "echo hello-better".into(),
            description: Some("Echo greeting".into()),
            timeout_s: 10,
        };
        let res = run_bash(
            &args,
            dir.path(),
            &out_file,
            &env,
            40_000,
            &NoopHook,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(res.tool_result_text.contains("hello-better"));
        assert_eq!(res.preview.exit_code, Some(0));

        let slow = ParsedBashArgs {
            command: "sleep 10".into(),
            description: Some("Sleep".into()),
            timeout_s: 1,
        };
        let res_slow = run_bash(
            &slow,
            dir.path(),
            &dir.path().join("slow.txt"),
            &env,
            40_000,
            &NoopHook,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(res_slow.preview.killed);
        assert!(res_slow.tool_result_text.contains("killed after 1s timeout"));
    }
}
