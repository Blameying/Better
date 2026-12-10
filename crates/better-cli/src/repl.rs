use better_core::meter::PricingTable;
use better_protocol::{AgentEvent, ClientCommand, MeterSnapshot, RunStatus};
use better_session::{
    AuthStore, ExportFormat, GoalStatus, LoopCommandOutcome, MAX_GOAL_TURNS, SessionStore,
    detect_recovery_episodes, export_session_to_file_redacted, parse_rename_command,
    resolve_model_switch,
};
use better_team::{IpcClient, IpcServer, ManageAction, SessionHandle};
use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use tokio::process::Command;
use tokio::sync::broadcast::error::RecvError;
use tokio_util::sync::CancellationToken;

use crate::composer::{ComposerCompletionContext, ComposerOutcome, InlineComposer};
use crate::provider_ui::{self, ProviderSetupOutcome};
use crate::ui_parser::{
    UiRenderer, format_ctx_short, sanitize_terminal_multiline, sanitize_terminal_preview,
    shorten_home,
};
use crate::ui_spec::{ReasoningDisplay, ToolDisplay, UiSpec};

/// Live UI status state derived exclusively from `better-protocol` events.
struct StatusState {
    mode: String,
    model: String,
    provider: String,
    workdir: String,
    display_name: String,
    last_context_tokens: u64,
    context_window: Option<u64>,
    cost_usd: Option<f64>,
    turn: u64,
}

impl StatusState {
    fn new(model: String, provider: String, workdir: String, display_name: String) -> Self {
        let context_window = PricingTable::context_window(&model);
        Self {
            mode: "auto".to_string(),
            model,
            provider,
            workdir,
            display_name,
            last_context_tokens: 0,
            context_window,
            cost_usd: None,
            turn: 0,
        }
    }

    fn apply_event(&mut self, ev: &AgentEvent) {
        match ev {
            AgentEvent::SessionReady {
                model,
                provider,
                workdir,
                ..
            } => {
                self.model = model.clone();
                self.provider = provider.clone();
                self.workdir = workdir.clone();
                self.context_window = PricingTable::context_window(model);
            }
            AgentEvent::ModelSwitched {
                to_model,
                to_provider,
                ..
            } => {
                self.model = to_model.clone();
                self.provider = to_provider.clone();
                self.context_window = PricingTable::context_window(to_model);
            }
            AgentEvent::SessionRenamed { name, .. } => {
                self.display_name = name.clone();
            }
            AgentEvent::MeterUpdated { meter } | AgentEvent::StatusSnapshot { meter, .. } => {
                self.apply_meter(meter);
            }
            _ => {}
        }
    }

    fn apply_meter(&mut self, meter: &MeterSnapshot) {
        self.model = meter.model.clone();
        self.provider = meter.provider.clone();
        self.last_context_tokens = meter.last_context_tokens;
        self.context_window = meter
            .context_window
            .or_else(|| PricingTable::context_window(&meter.model));
        self.cost_usd = meter.cost_usd;
        self.turn = meter.turn;
    }

    fn to_vars(&self) -> BTreeMap<String, String> {
        let mut vars = BTreeMap::new();
        vars.insert("mode".into(), self.mode.clone());
        vars.insert("model".into(), self.model.clone());
        vars.insert("provider".into(), self.provider.clone());
        vars.insert("cwd_short".into(), shorten_home(&self.workdir));
        vars.insert(
            "display_name".into(),
            sanitize_terminal_preview(&self.display_name, 48),
        );
        vars.insert("turn".into(), self.turn.to_string());
        let ctx_short = format_ctx_short(self.last_context_tokens, self.context_window);
        if !ctx_short.is_empty() {
            vars.insert("ctx_short".into(), ctx_short);
        }
        if let Some(cost) = self.cost_usd
            && cost > 0.0
        {
            vars.insert("cost_usd".into(), format!("{cost:.4}"));
        }
        vars
    }
}

struct TypingResetGuard<'a>(&'a SessionHandle);

impl Drop for TypingResetGuard<'_> {
    fn drop(&mut self) {
        self.0.set_user_typing(false);
    }
}

fn emit_repl_help(renderer: &UiRenderer) {
    let mut cmd_lines = String::new();
    for (usage, desc) in
        better_ui::commands::format_help_entries(better_ui::commands::FrontendSurface::Repl)
    {
        cmd_lines.push_str(&format!("  {usage:<28} {desc}\n"));
    }
    let mut vars = BTreeMap::new();
    vars.insert("commands".into(), cmd_lines.trim_end().to_string());
    emit_stdout(&renderer.render_element("help", &vars));
    emit_stdout("\n");
}

/// Inline streaming REPL that communicates with the runtime strictly via [`SessionHandle`]
/// (`ClientCommand` / `AgentEvent`) and renders every visual element through `UiRenderer`.
#[allow(clippy::too_many_arguments)]
pub async fn run_repl(
    session: SessionHandle,
    store: &SessionStore,
    auth: &AuthStore,
    session_dir: &Path,
    workdir: &Path,
    initial_model: String,
    initial_provider: String,
    initial_display_name: String,
    ui_spec: UiSpec,
    ui_config_path: PathBuf,
    skip_banner: bool,
    ipc_server: Option<&IpcServer>,
) -> anyhow::Result<i32> {
    let is_tty = std::io::stdout().is_terminal();
    let mut renderer = UiRenderer::new(ui_spec, is_tty);
    let mut rx = session.subscribe();
    let team_runtime = session.team_runtime().clone();
    let skill_catalog = session.skill_catalog().clone();
    // Foreground interactive REPL displays messages directly to the user.
    session.attention().set_viewing_latest(true);

    let mut status = StatusState::new(
        initial_model,
        initial_provider,
        workdir.display().to_string(),
        initial_display_name,
    );

    // Emit and render the standardized SessionReady event through the protocol bus.
    session.announce_ready();
    if skip_banner {
        drain_silent_until(&mut rx, &mut status, |ev| {
            matches!(ev, AgentEvent::SessionReady { .. })
        })
        .await;
    } else {
        drain_until(&mut rx, &mut renderer, &mut status, |ev| {
            matches!(ev, AgentEvent::SessionReady { .. })
        })
        .await;
    }

    let history_path = store.home.join("history.txt");
    let mut composer = InlineComposer::new_with_completion(
        history_path,
        ComposerCompletionContext::new(workdir.to_path_buf(), (*skill_catalog).clone()),
    );
    let mut last_reported_ipc_total: u64 = 0;
    let mut escaped_busy_turn = false;
    let mut last_completed_seq: u64 = session
        .subscribe_turn_completion()
        .borrow()
        .as_ref()
        .map(|c| c.seq)
        .unwrap_or(0);

    if let Some(goal) = session.goal_store().and_then(|g| g.get())
        && goal.status != GoalStatus::Complete
    {
        emit_stdout(&renderer.render_message(
            "system_info",
            format!(
                "Restored goal [{} · {}/{MAX_GOAL_TURNS}]: {}",
                goal.status.label(),
                goal.turns_executed,
                sanitize_terminal_preview(&goal.objective, 160)
            ),
        ));
        emit_stdout("\n");
    }

    let mut exit_code = 0;

    loop {
        if escaped_busy_turn {
            let settled = !session.agent_handle().is_busy_or_has_inbox()
                || session
                    .subscribe_turn_completion()
                    .borrow()
                    .as_ref()
                    .is_some_and(|c| c.seq > last_completed_seq);
            if settled {
                escaped_busy_turn = false;
            }
        }

        // If `SessionSupervisor` (e.g. `/loop` fire) or idle inbox auto-wake started a turn,
        // stream it cleanly before entering raw-mode `InlineComposer` (unless the user explicitly
        // escaped an unresponsive turn via 2nd Ctrl+C or cancel grace timeout).
        if !escaped_busy_turn && session.is_busy() {
            escaped_busy_turn = stream_until_idle(
                &session,
                &mut rx,
                &mut renderer,
                &mut status,
                store,
                session_dir,
                &mut last_completed_seq,
                None,
            )
            .await?;
            if escaped_busy_turn {
                emit_stderr(&renderer.render_message(
                    "system_info",
                    "Previous turn is still winding down in the background. You can type /exit or wait for it to finish.",
                ));
            }
            continue;
        }

        // Safely drain background events (subagent completions, IPC notices) BEFORE entering
        // raw-mode InlineComposer so background activity never corrupts the TTY prompt line.
        let mut drained_any = drain_available_events(&mut rx, &mut renderer, &mut status);
        if let Some(ipc) = ipc_server {
            let (unread_n, total_received) = ipc.unread_stats();
            if unread_n > 0 && total_received != last_reported_ipc_total {
                emit_stdout(&renderer.render_message(
                    "system_info",
                    format!(
                        "{unread_n} unread IPC peer message(s) — run `/peers inbox` to read."
                    ),
                ));
                drained_any = true;
                last_reported_ipc_total = total_received;
            }
        }
        if drained_any && !renderer.is_mid_stream() {
            emit_stdout("\n");
        }

        let prompt_str = renderer.render_prompt(&status.model, &status.provider, &status.workdir);
        let status_vars = status.to_vars();
        let comp_watch = session.subscribe_turn_completion();
        let last_seq_snapshot = last_completed_seq;
        let allow_busy_wake = !escaped_busy_turn;
        let session_busy = session.clone();
        let busy_check = move || {
            (allow_busy_wake && session_busy.is_busy())
                || comp_watch
                    .borrow()
                    .as_ref()
                    .is_some_and(|c| c.seq > last_seq_snapshot)
        };
        let session_typing = session.clone();
        let typing_cb = move |typing: bool| session_typing.set_user_typing(typing);
        let outcome = {
            let _typing_guard = TypingResetGuard(&session);
            match composer
                .read_input_async(
                    renderer,
                    prompt_str,
                    status_vars,
                    Some(busy_check),
                    Some(typing_cb),
                )
                .await
            {
                Ok((returned_composer, returned_renderer, res)) => {
                    composer = returned_composer;
                    renderer = returned_renderer;
                    res
                }
                Err(join_err) => {
                    emit_stderr(&format!("\ninput reader task failed: {join_err}\n"));
                    exit_code = 1;
                    break;
                }
            }
        };

        let input = match outcome {
            Ok(ComposerOutcome::Submit(s)) => s,
            Ok(ComposerOutcome::RuntimeTurnStarted) => {
                escaped_busy_turn = stream_until_idle(
                    &session,
                    &mut rx,
                    &mut renderer,
                    &mut status,
                    store,
                    session_dir,
                    &mut last_completed_seq,
                    None,
                )
                .await?;
                if escaped_busy_turn {
                    emit_stderr(&renderer.render_message(
                        "system_info",
                        "Previous turn is still winding down in the background. You can type /exit or wait for it to finish.",
                    ));
                }
                continue;
            }
            Ok(ComposerOutcome::ShowHelp) => {
                emit_repl_help(&renderer);
                continue;
            }
            Ok(ComposerOutcome::ExpandCollapsed) => {
                match renderer.render_last_collapsed() {
                    Some(block) => emit_stdout(&block),
                    None => emit_stdout(&renderer.render_message(
                        "system_info",
                        "No collapsed thinking or tool calls captured yet in this session.",
                    )),
                }
                emit_stdout("\n");
                continue;
            }
            Ok(ComposerOutcome::ToggleThinking) => {
                let next = match renderer.reasoning_display() {
                    ReasoningDisplay::Collapsed => ReasoningDisplay::Expanded,
                    ReasoningDisplay::Expanded | ReasoningDisplay::Hidden => {
                        ReasoningDisplay::Collapsed
                    }
                };
                renderer.set_reasoning_display(next);
                emit_stdout(&renderer.render_message(
                    "system_info",
                    format!("Thinking display set to: {}", next.as_str()),
                ));
                emit_stdout("\n");
                continue;
            }
            Ok(ComposerOutcome::ToggleTools) => {
                let next = match renderer.tool_display() {
                    ToolDisplay::Collapsed => ToolDisplay::Expanded,
                    ToolDisplay::Expanded | ToolDisplay::Hidden => ToolDisplay::Collapsed,
                };
                renderer.set_tool_display(next);
                emit_stdout(&renderer.render_message(
                    "system_info",
                    format!("Tool call display set to: {}", next.as_str()),
                ));
                emit_stdout("\n");
                continue;
            }
            Ok(ComposerOutcome::Interrupted) => {
                emit_stdout(&renderer.render_element("interrupt_hint", &BTreeMap::new()));
                continue;
            }
            Ok(ComposerOutcome::Eof) => break,
            Err(err) => {
                emit_stderr(&renderer.render_message(
                    "system_error",
                    format!("input error: {err}"),
                ));
                break;
            }
        };

        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Local shell shortcut: `!command` runs asynchronously with Ctrl+C cancellation
        // and appends its output as context.
        if let Some(shell_cmd) = trimmed.strip_prefix('!') {
            composer.push_history(&team_runtime.redact(trimmed));
            let cmd = shell_cmd.trim();
            if !cmd.is_empty() {
                emit_user_message(&renderer, trimmed);
                let mut command = Command::new("bash");
                command
                    .args(["-lc", cmd])
                    .current_dir(workdir)
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped());
                #[cfg(unix)]
                command.process_group(0);
                match command.spawn() {
                    Ok(mut child) => {
                        let out_pipe = child.stdout.take();
                        let err_pipe = child.stderr.take();
                        let mut out_task = tokio::spawn(async move {
                            let mut buf = Vec::new();
                            if let Some(mut r) = out_pipe {
                                let _ = tokio::io::AsyncReadExt::read_to_end(&mut r, &mut buf).await;
                            }
                            buf
                        });
                        let mut err_task = tokio::spawn(async move {
                            let mut buf = Vec::new();
                            if let Some(mut r) = err_pipe {
                                let _ = tokio::io::AsyncReadExt::read_to_end(&mut r, &mut buf).await;
                            }
                            buf
                        });
                        let status_res = tokio::select! {
                            biased;
                            _ = tokio::signal::ctrl_c() => {
                                #[cfg(unix)]
                                if let Some(pid) = child.id()
                                    && pid > 1
                                {
                                    let neg = format!("-{pid}");
                                    let _ = std::process::Command::new("kill")
                                        .args(["-TERM", &neg])
                                        .stdin(std::process::Stdio::null())
                                        .stdout(std::process::Stdio::null())
                                        .stderr(std::process::Stdio::null())
                                        .status();
                                    tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                                    let _ = std::process::Command::new("kill")
                                        .args(["-KILL", &neg])
                                        .stdin(std::process::Stdio::null())
                                        .stdout(std::process::Stdio::null())
                                        .stderr(std::process::Stdio::null())
                                        .status();
                                }
                                let _ = child.kill().await;
                                let _ = child.wait().await;
                                None
                            }
                            res = child.wait() => Some(res),
                        };
                        let drain_limit = std::time::Duration::from_millis(500);
                        let stdout_bytes = match tokio::time::timeout(drain_limit, &mut out_task).await
                        {
                            Ok(Ok(b)) => b,
                            _ => {
                                out_task.abort();
                                Vec::new()
                            }
                        };
                        let stderr_bytes = match tokio::time::timeout(drain_limit, &mut err_task).await
                        {
                            Ok(Ok(b)) => b,
                            _ => {
                                err_task.abort();
                                Vec::new()
                            }
                        };
                        let combined = format!(
                            "{}{}",
                            String::from_utf8_lossy(&stdout_bytes),
                            String::from_utf8_lossy(&stderr_bytes)
                        );
                        emit_stdout(&combined);
                        match status_res {
                            Some(Ok(st)) => {
                                let ctx = format!(
                                    "User ran `!{cmd}` (exit {}):\n{}",
                                    st.code().unwrap_or(-1),
                                    combined
                                );
                                let _ = session.send(ClientCommand::AddContext { text: ctx }).await;
                            }
                            Some(Err(e)) => emit_stderr(&renderer.render_message(
                                "system_error",
                                format!("failed to wait on `{cmd}`: {e}"),
                            )),
                            None => emit_stderr(&renderer.render_message(
                                "system_info",
                                format!("Interrupted `!{cmd}`"),
                            )),
                        }
                    }
                    Err(e) => emit_stderr(&renderer.render_message(
                        "system_error",
                        format!("failed to run `{cmd}`: {e}"),
                    )),
                }
            }
            continue;
        }

        // Classify slash commands via the shared `better_ui::commands` registry so REPL and TUI
        // never drift on command definitions, arity validation, or skill / Unix path pass-through.
        let leading_is_skill = skill_catalog.leading_skill_token(trimmed).is_some();
        match better_ui::commands::parse_slash_input(
            trimmed,
            better_ui::commands::FrontendSurface::Repl,
            true,
            leading_is_skill,
        ) {
            better_ui::commands::ParsedSlashInput::NotSlash => {
                composer.push_history(&team_runtime.redact(trimmed));
            }
            better_ui::commands::ParsedSlashInput::Rejected { reason } => {
                emit_stdout(&renderer.render_message("system_info", reason));
                emit_stdout("\n");
                continue;
            }
            better_ui::commands::ParsedSlashInput::Builtin {
                spec,
                args: _,
                parts,
            } => {
                composer.push_history(&team_runtime.redact(trimmed));
                match spec.cmd {
                "/exit" | "/quit" => break,
                "/help" => {
                    emit_repl_help(&renderer);
                }
                "/goal" => {
                    let rest = trimmed["/goal".len()..].trim();
                    let next_seq = next_expected_seq(&session, &mut last_completed_seq);
                    let outcome = session.execute_goal(rest).await?;
                    let started_turn =
                        matches!(outcome, Ok(ref out) if out.submit_prompt.is_some());
                    if started_turn {
                        escaped_busy_turn = stream_until_idle(
                            &session,
                            &mut rx,
                            &mut renderer,
                            &mut status,
                            store,
                            session_dir,
                            &mut last_completed_seq,
                            Some(next_seq),
                        )
                        .await?;
                        if escaped_busy_turn {
                            emit_stderr(&renderer.render_message(
                                "system_info",
                                "Previous turn is still winding down in the background. You can type /exit or wait for it to finish.",
                            ));
                        }
                    } else if drain_available_events(&mut rx, &mut renderer, &mut status)
                        && !renderer.is_mid_stream()
                    {
                        emit_stdout("\n");
                    }
                }
                "/loop" => {
                    let rest = trimmed["/loop".len()..].trim();
                    let next_seq = next_expected_seq(&session, &mut last_completed_seq);
                    let outcome = session.execute_loop(rest).await?;
                    let started_turn =
                        matches!(outcome, Ok(LoopCommandOutcome::Scheduled { .. }));
                    if started_turn {
                        escaped_busy_turn = stream_until_idle(
                            &session,
                            &mut rx,
                            &mut renderer,
                            &mut status,
                            store,
                            session_dir,
                            &mut last_completed_seq,
                            Some(next_seq),
                        )
                        .await?;
                        if escaped_busy_turn {
                            emit_stderr(&renderer.render_message(
                                "system_info",
                                "Previous turn is still winding down in the background. You can type /exit or wait for it to finish.",
                            ));
                        }
                    } else if drain_available_events(&mut rx, &mut renderer, &mut status)
                        && !renderer.is_mid_stream()
                    {
                        emit_stdout("\n");
                    }
                }
                "/provider" => {
                    session.set_user_typing(true);
                    let setup_res = {
                        let _typing_guard = TypingResetGuard(&session);
                        let store_bg = SessionStore::new(store.home.clone());
                        let auth_bg = auth.clone();
                        match tokio::task::spawn_blocking(move || {
                            let res = provider_ui::run_provider_setup(
                                &store_bg, &auth_bg, &renderer, false, false, None,
                            );
                            (renderer, res)
                        })
                        .await
                        {
                            Ok((returned_renderer, res)) => {
                                renderer = returned_renderer;
                                res
                            }
                            Err(join_err) => {
                                emit_stderr(&format!("\nprovider setup task failed: {join_err}\n"));
                                exit_code = 1;
                                break;
                            }
                        }
                    };
                    match setup_res {
                        Ok(ProviderSetupOutcome::Configured(chosen)) => {
                            drain_available_events(&mut rx, &mut renderer, &mut status);
                            if !chosen.api_key_env.trim().is_empty() {
                                let env_name = chosen.api_key_env.clone();
                                let auth_bg = auth.clone();
                                if let Ok(secrets) = tokio::task::spawn_blocking(move || {
                                    better_team::collect_extra_secrets(
                                        &auth_bg,
                                        &[env_name.as_str()],
                                    )
                                })
                                .await
                                {
                                    for s in secrets {
                                        team_runtime.register_secret(&secrecy::SecretString::from(s));
                                    }
                                }
                            }
                            session
                                .send(ClientCommand::SwitchModel {
                                    model: chosen.model,
                                    provider: Some(chosen.provider.as_str().to_string()),
                                    api_base: Some(chosen.api_base),
                                    api_key_env: Some(chosen.api_key_env),
                                    reasoning_effort: None,
                                })
                                .await?;
                            drain_until_or_cancel(
                                &session,
                                &mut rx,
                                &mut renderer,
                                &mut status,
                                |ev| match ev {
                                    AgentEvent::ModelSwitched { .. } => true,
                                    AgentEvent::Notice { level, message } => {
                                        level == "error"
                                            && (message.starts_with("model switch failed:")
                                                || message.starts_with("unknown provider:"))
                                    }
                                    _ => false,
                                },
                            )
                            .await;
                            if !renderer.is_mid_stream() {
                                emit_stdout("\n");
                            }
                        }
                        Ok(ProviderSetupOutcome::Cancelled) => {}
                        Err(e) => {
                            emit_stderr(&renderer.render_message(
                                "system_error",
                                format!("Provider setup failed: {e}"),
                            ));
                            emit_stdout("\n");
                        }
                    }
                }
                "/status" => {
                    session.send(ClientCommand::QueryStatus).await?;
                    drain_until_or_cancel(&session, &mut rx, &mut renderer, &mut status, |ev| {
                        matches!(ev, AgentEvent::StatusSnapshot { .. })
                    })
                    .await;
                    if !renderer.is_mid_stream() {
                        emit_stdout("\n");
                    }
                }
                "/thinking" => {
                    match parts.get(1).copied() {
                        None | Some("toggle") => {
                            let next = match renderer.reasoning_display() {
                                ReasoningDisplay::Collapsed => ReasoningDisplay::Expanded,
                                ReasoningDisplay::Expanded | ReasoningDisplay::Hidden => {
                                    ReasoningDisplay::Collapsed
                                }
                            };
                            renderer.set_reasoning_display(next);
                            emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Thinking display: {} (use `/thinking show` or Ctrl+O to inspect last thinking)",
                                    next.as_str()
                                ),
                            ));
                        }
                        Some("show") | Some("last") => match renderer.render_last_reasoning() {
                            Some(block) => emit_stdout(&block),
                            None => emit_stdout(&renderer.render_message(
                                "system_info",
                                "No thinking content captured yet in this session.",
                            )),
                        },
                        Some(mode_arg) => match ReasoningDisplay::parse(mode_arg) {
                            Some(mode) => {
                                renderer.set_reasoning_display(mode);
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    format!("Thinking display set to: {}", mode.as_str()),
                                ));
                            }
                            None => emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Current thinking display: {}. Usage: /thinking [collapse|expand|hide|show]",
                                    renderer.reasoning_display().as_str()
                                ),
                            )),
                        },
                    }
                    emit_stdout("\n");
                }
                "/tools" => {
                    match parts.get(1).copied() {
                        None | Some("toggle") => {
                            let next = match renderer.tool_display() {
                                ToolDisplay::Collapsed => ToolDisplay::Expanded,
                                ToolDisplay::Expanded | ToolDisplay::Hidden => {
                                    ToolDisplay::Collapsed
                                }
                            };
                            renderer.set_tool_display(next);
                            emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Tool call display: {} (use `/tools show` or Ctrl+O to inspect last tool calls)",
                                    next.as_str()
                                ),
                            ));
                        }
                        Some("show") | Some("last") => match renderer.render_last_tools() {
                            Some(block) => emit_stdout(&block),
                            None => emit_stdout(&renderer.render_message(
                                "system_info",
                                "No tool calls captured yet in this session.",
                            )),
                        },
                        Some(mode_arg) => match ToolDisplay::parse(mode_arg) {
                            Some(mode) => {
                                renderer.set_tool_display(mode);
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    format!("Tool call display set to: {}", mode.as_str()),
                                ));
                            }
                            None => emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Current tool call display: {}. Usage: /tools [collapse|expand|hide|show]",
                                    renderer.tool_display().as_str()
                                ),
                            )),
                        },
                    }
                    emit_stdout("\n");
                }
                "/context" => {
                    emit_stdout(&renderer.render_message(
                        "system_info",
                        format!(
                            "transcript: {}",
                            session_dir.join("transcript.json").display()
                        ),
                    ));
                    emit_stdout("\n");
                }
                "/undo" => {
                    session.send(ClientCommand::Undo).await?;
                    if drain_available_events(&mut rx, &mut renderer, &mut status) {
                        emit_stdout("\n");
                    }
                }
                "/compact" => {
                    session
                        .send(ClientCommand::Compact { force: true })
                        .await?;
                    drain_until_or_cancel(&session, &mut rx, &mut renderer, &mut status, |ev| {
                        matches!(
                            ev,
                            AgentEvent::CompactionCompleted { .. }
                                | AgentEvent::CompactionFailed { .. }
                        )
                    })
                    .await;
                    emit_stdout("\n");
                }
                "/trust" => {
                    session.send(ClientCommand::TrustWorkdir).await?;
                    if drain_available_events(&mut rx, &mut renderer, &mut status) {
                        emit_stdout("\n");
                    }
                }
                "/ui" => {
                    match parts.get(1).copied() {
                        Some("reload") => {
                            if !ui_config_path.is_file() {
                                renderer = UiRenderer::new(UiSpec::default(), is_tty);
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    format!(
                                        "No custom UI file at {}; reset to built-in defaults (run `better ui init` to create one).",
                                        ui_config_path.display()
                                    ),
                                ));
                            } else {
                                match UiSpec::load_with_override(Some(&ui_config_path)) {
                                    Ok(spec) => {
                                        renderer = UiRenderer::new(spec, is_tty);
                                        emit_stdout(&renderer.render_message(
                                            "system_info",
                                            format!(
                                                "Reloaded UI spec from {}",
                                                ui_config_path.display()
                                            ),
                                        ));
                                    }
                                    Err(e) => emit_stderr(&renderer.render_message(
                                        "system_error",
                                        format!("Failed to parse UI spec: {e}"),
                                    )),
                                }
                            }
                        }
                        None | Some("path") => emit_stdout(&renderer.render_message(
                            "system_info",
                            format!(
                                "UI config path: {} (run `better ui init` to generate an editable template, then `/ui reload`)",
                                ui_config_path.display()
                            ),
                        )),
                        Some(other) => emit_stderr(&renderer.render_message(
                            "system_error",
                            format!("Unknown `/ui` subcommand `{other}`. Usage: /ui reload|path"),
                        )),
                    }
                    emit_stdout("\n");
                }
                "/export" => {
                    let fmt = match better_ui::commands::parse_export_format(&parts) {
                        Ok(f) => f,
                        Err(err) => {
                            emit_stderr(&renderer.render_message("system_error", err));
                            emit_stdout("\n");
                            continue;
                        }
                    };
                    let ext = if fmt == ExportFormat::Html { "html" } else { "md" };
                    let out_path = session_dir.join(format!("export.{ext}"));
                    let sdir = session_dir.to_path_buf();
                    let out_bg = out_path.clone();
                    let rt_for_redact = std::sync::Arc::clone(&team_runtime);
                    let auth_bg = auth.clone();
                    let live_api_key_env = session.agent_handle().metrics().api_key_env;
                    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
                        let redactor = rt_for_redact
                            .merged_redactor(Some(&auth_bg), &[live_api_key_env.as_str()]);
                        export_session_to_file_redacted(&sdir, fmt, &out_bg, &redactor)?;
                        Ok(())
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("export task panicked: {e}"))
                    .and_then(|r| r);
                    match res {
                        Ok(()) => emit_stdout(&renderer.render_message(
                            "system_info",
                            format!("Exported session to {}", out_path.display()),
                        )),
                        Err(e) => emit_stderr(&renderer.render_message(
                            "system_error",
                            format!("Export failed: {e}"),
                        )),
                    }
                    emit_stdout("\n");
                }
                "/model" => {
                    let resolved = match resolve_model_switch(&parts) {
                        Ok(Some(r)) => r,
                        Ok(None) => {
                            emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Current: {} ({}). Usage: /model <model> [provider|preset]",
                                    status.model, status.provider
                                ),
                            ));
                            emit_stdout("\n");
                            continue;
                        }
                        Err(err) => {
                            emit_stderr(&renderer.render_message("system_error", err));
                            emit_stdout("\n");
                            continue;
                        }
                    };

                    drain_available_events(&mut rx, &mut renderer, &mut status);
                    session
                        .send(ClientCommand::SwitchModel {
                            model: resolved.model,
                            provider: resolved.provider,
                            api_base: resolved.api_base,
                            api_key_env: resolved.api_key_env,
                            reasoning_effort: None,
                        })
                        .await?;
                    drain_until_or_cancel(
                        &session,
                        &mut rx,
                        &mut renderer,
                        &mut status,
                        |ev| match ev {
                            AgentEvent::ModelSwitched { .. } => true,
                            AgentEvent::Notice { level, message } => {
                                level == "error"
                                    && (message.starts_with("model switch failed:")
                                        || message.starts_with("unknown provider:"))
                            }
                            _ => false,
                        },
                    )
                    .await;
                    if !renderer.is_mid_stream() {
                        emit_stdout("\n");
                    }
                }
                "/agents" => {
                    match parts.get(1).copied() {
                        Some("stop") => {
                            if let Some(target_id) = parts.get(2).copied() {
                                session
                                    .send(ClientCommand::StopSubagent {
                                        agent_id: target_id.to_string(),
                                        graceful: true,
                                    })
                                    .await?;
                                drain_available_events(&mut rx, &mut renderer, &mut status);
                            } else {
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    "Usage: /agents [stop <agent_id>]",
                                ));
                            }
                        }
                        None | Some("list") => match team_runtime
                            .manage_agent(ManageAction::List, CancellationToken::new())
                            .await
                        {
                            Ok(summary) => {
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    format!(
                                        "Team `{}` · scope `{}`\n{}",
                                        team_runtime.team_name(),
                                        team_runtime.task_scope(),
                                        sanitize_terminal_multiline(&summary),
                                    ),
                                ));
                            }
                            Err(err) => emit_stderr(&renderer.render_message(
                                "system_error",
                                format!("Failed to list agents: {err}"),
                            )),
                        },
                        Some(other) => emit_stderr(&renderer.render_message(
                            "system_error",
                            format!("Unknown `/agents` subcommand `{other}`. Usage: /agents [stop <agent_id>]"),
                        )),
                    }
                    emit_stdout("\n");
                }
                "/tasks" => {
                    match team_runtime.task_board().format_human().await {
                        Ok(board_text) => {
                            let safe = sanitize_terminal_multiline(board_text.trim_end());
                            emit_stdout(&renderer.render_message("system_info", safe));
                        }
                        Err(err) => emit_stderr(&renderer.render_message(
                            "system_error",
                            format!("Failed to read task board: {err}"),
                        )),
                    }
                    emit_stdout("\n");
                }
                "/peers" => {
                    match parts.get(1).copied() {
                        Some("inbox") => {
                            if let Some(ipc) = ipc_server {
                                let msgs = ipc.take_unread_messages();
                                last_reported_ipc_total = ipc.unread_stats().1;
                                if msgs.is_empty() {
                                    emit_stdout(&renderer.render_message(
                                        "system_info",
                                        "No unread IPC peer messages.",
                                    ));
                                } else {
                                    let mut lines = Vec::with_capacity(msgs.len() + 1);
                                    lines.push(format!("Unread IPC peer messages ({}):", msgs.len()));
                                    for m in msgs {
                                        lines.push(format!(
                                            "- [{}] from `{}`: {}",
                                            sanitize_terminal_preview(&m.received_at, 40),
                                            sanitize_terminal_preview(&m.from_session, 64),
                                            sanitize_terminal_preview(&m.preview, 200),
                                        ));
                                    }
                                    emit_stdout(
                                        &renderer.render_message("system_info", lines.join("\n")),
                                    );
                                }
                            } else {
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    "Local IPC server is not active in this session.",
                                ));
                            }
                        }
                        None | Some("list") => {
                            let client = IpcClient::new(store.home.clone());
                            match client.list_live_peers().await {
                                Ok(peers) => {
                                    if peers.is_empty() {
                                        emit_stdout(&renderer.render_message(
                                            "system_info",
                                            "No live local Better peer sessions discovered.",
                                        ));
                                    } else {
                                        let self_sid = ipc_server.map(IpcServer::session_id);
                                        let mut lines = Vec::with_capacity(peers.len() + 1);
                                        lines.push(format!("Live local IPC sessions ({}):", peers.len()));
                                        for p in peers {
                                            let self_tag = if self_sid == Some(p.session_id.as_str()) {
                                                " (this session)"
                                            } else {
                                                ""
                                            };
                                            lines.push(format!(
                                                "- {}{} · pid={} · model={} · workdir={}",
                                                sanitize_terminal_preview(&p.session_id, 64),
                                                self_tag,
                                                p.pid,
                                                sanitize_terminal_preview(&p.model, 80),
                                                sanitize_terminal_preview(&p.workdir, 160),
                                            ));
                                        }
                                        emit_stdout(
                                            &renderer.render_message("system_info", lines.join("\n")),
                                        );
                                    }
                                }
                                Err(err) => emit_stderr(&renderer.render_message(
                                    "system_error",
                                    format!("Failed to list IPC peers: {err}"),
                                )),
                            }
                        }
                        Some(other) => emit_stderr(&renderer.render_message(
                            "system_error",
                            format!("Unknown `/peers` subcommand `{other}`. Usage: /peers [inbox]"),
                        )),
                    }
                    emit_stdout("\n");
                }
                "/fork" => {
                    if session.is_busy() {
                        emit_stderr(&renderer.render_message(
                            "system_error",
                            "Wait for the active turn to finish before running /fork.",
                        ));
                        emit_stdout("\n");
                        continue;
                    }
                    let custom_name = {
                        let rest = trimmed["/fork".len()..].trim();
                        if rest.is_empty() {
                            None
                        } else {
                            Some(rest.to_string())
                        }
                    };
                    let store_bg = SessionStore::new(store.home.clone());
                    let src_dir = session_dir.to_path_buf();
                    let fork_res = session
                        .agent_handle()
                        .run_when_idle_blocking(move || {
                            store_bg.fork_session(
                                &src_dir,
                                better_session::ForkSessionOptions {
                                    target_seq: None,
                                    display_name: custom_name,
                                    ..Default::default()
                                },
                            )
                        })
                        .await;
                    match fork_res {
                        Ok((info, _new_dir)) => {
                            let label = info.display_name.as_deref().unwrap_or(&info.id);
                            let seq = info
                                .forked_from
                                .as_ref()
                                .map_or(0, |f| f.source_event_seq);
                            emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Forked independent session `{}` ({label}) at seq #{seq} · open with `better --session {}` or `better tui --session {}`",
                                    info.id, info.id, info.id
                                ),
                            ));
                        }
                        Err(err) => {
                            emit_stderr(&renderer.render_message(
                                "system_error",
                                format!("Fork failed: {err}"),
                            ));
                        }
                    }
                    emit_stdout("\n");
                }
                "/rename" => {
                    let rest = trimmed["/rename".len()..].trim();
                    match parse_rename_command(rest) {
                        Ok(None) => {
                            emit_stdout(&renderer.render_message(
                                "system_info",
                                format!(
                                    "Current session name: {} (Usage: /rename <name>)",
                                    sanitize_terminal_preview(&status.display_name, 48)
                                ),
                            ));
                        }
                        Ok(Some(clean)) => {
                            // Drain stale buffered events before sending RenameSession so prior
                            // unrelated error notices cannot short-circuit confirmation.
                            while let Ok(env) = rx.try_recv() {
                                status.apply_event(&env.event);
                                let text = renderer.render_event(&env);
                                if !text.is_empty() {
                                    emit_stdout(&text);
                                }
                            }
                            session
                                .send(ClientCommand::RenameSession { name: clean })
                                .await?;
                            let mut renamed_to: Option<String> = None;
                            drain_until_or_cancel(
                                &session,
                                &mut rx,
                                &mut renderer,
                                &mut status,
                                |ev| match ev {
                                    AgentEvent::SessionRenamed { name, explicit } if *explicit => {
                                        renamed_to = Some(name.clone());
                                        true
                                    }
                                    AgentEvent::Notice { level, message } => {
                                        level == "error" && message.starts_with("rename failed:")
                                    }
                                    _ => false,
                                },
                            )
                            .await;
                            if let Some(final_name) = renamed_to {
                                emit_stdout(&renderer.render_message(
                                    "system_info",
                                    format!(
                                        "Renamed session to `{}`.",
                                        sanitize_terminal_preview(&final_name, 48)
                                    ),
                                ));
                            }
                        }
                        Err(err) => {
                            emit_stderr(&renderer.render_message("system_error", err));
                        }
                    }
                    emit_stdout("\n");
                }
                "/learn-skill" => {
                    let sdir = session_dir.to_path_buf();
                    let auth_bg = auth.clone();
                    let home_bg = store.home.clone();
                    let live_api_key_env = session.agent_handle().metrics().api_key_env;
                    let res = tokio::task::spawn_blocking(move || {
                        let st = better_session::SessionStore::new(home_bg);
                        let mut key_envs: Vec<String> = Vec::new();
                        if !live_api_key_env.trim().is_empty() {
                            key_envs.push(live_api_key_env);
                        }
                        if let Ok(s) = st.load_settings()
                            && !s.api_key_env.trim().is_empty()
                        {
                            key_envs.push(s.api_key_env);
                        }
                        let refs: Vec<&str> = key_envs.iter().map(String::as_str).collect();
                        let extra = better_team::collect_extra_secrets(&auth_bg, &refs);
                        detect_recovery_episodes(&sdir, Some(&auth_bg), &extra)
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("learn-skill task panicked: {e}"))
                    .and_then(|r| r);
                    match res {
                        Ok(report) => {
                            let mut msg = report.format_summary();
                            if report.has_episodes() {
                                let sessions_root = store.home.join("sessions");
                                let sess_ref = if session_dir.parent() == Some(sessions_root.as_path())
                                {
                                    session_dir
                                        .file_name()
                                        .and_then(|s| s.to_str())
                                        .map(String::from)
                                        .unwrap_or_else(|| session_dir.display().to_string())
                                } else {
                                    session_dir.display().to_string()
                                };
                                msg.push_str(&format!(
                                    "\nRun `better harness extract {sess_ref}` to generate a validated skill draft (staged only; add `--apply` after reviewing)."
                                ));
                            }
                            emit_stdout(&renderer.render_message("system_info", msg));
                        }
                        Err(err) => {
                            emit_stderr(&renderer.render_message(
                                "system_error",
                                format!("Failed to inspect recovery episodes: {err}"),
                            ));
                        }
                    }
                    emit_stdout("\n");
                }
                other => {
                    emit_stdout(&renderer.render_message(
                        "system_info",
                        format!("Unknown command `{other}`. Type /help for available commands."),
                    ));
                    emit_stdout("\n");
                }
            }
            continue;
            }
        }

        // Echo user's submitted prompt into scrollback before streaming the turn response.
        emit_user_message(&renderer, trimmed);

        let next_seq = next_expected_seq(&session, &mut last_completed_seq);
        session
            .send(ClientCommand::Submit {
                text: trimmed.to_string(),
                images: vec![],
            })
            .await?;
        escaped_busy_turn = stream_until_idle(
            &session,
            &mut rx,
            &mut renderer,
            &mut status,
            store,
            session_dir,
            &mut last_completed_seq,
            Some(next_seq),
        )
        .await?;
        if escaped_busy_turn {
            emit_stderr(&renderer.render_message(
                "system_info",
                "Previous turn is still winding down in the background. You can type /exit or wait for it to finish.",
            ));
        }
    }

    let _ = session.cancel_lead().await;
    let _ = session.send(ClientCommand::Shutdown).await;
    // Cancel once more after `Shutdown` is queued in case a `/loop` or inbox turn slipped in.
    session.agent_handle().cancel_active_turn();
    Ok(exit_code)
}

fn next_expected_seq(session: &SessionHandle, last_completed_seq: &mut u64) -> u64 {
    let observed = session
        .subscribe_turn_completion()
        .borrow()
        .as_ref()
        .map_or(0, |c| c.seq);
    *last_completed_seq = (*last_completed_seq).max(observed);
    *last_completed_seq + 1
}

fn drain_available_events(
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    renderer: &mut UiRenderer,
    status: &mut StatusState,
) -> bool {
    let mut any = false;
    loop {
        match rx.try_recv() {
            Ok(env) => {
                status.apply_event(&env.event);
                let text = renderer.render_event(&env);
                if !text.is_empty() {
                    emit_stdout(&text);
                    any = true;
                }
            }
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => continue,
            Err(_) => break,
        }
    }
    any
}

/// Stream live protocol events from `SessionHandle` until the active turn and any immediately
/// chained `/goal` continuation or idle inbox auto-wake settle back to idle.
/// Returns `Ok(true)` if the user escaped early (2nd Ctrl+C or 3s cancel grace timeout) while the
/// underlying turn is still winding down.
#[allow(clippy::too_many_arguments)]
async fn stream_until_idle(
    session: &SessionHandle,
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    renderer: &mut UiRenderer,
    status: &mut StatusState,
    store: &SessionStore,
    session_dir: &Path,
    last_completed_seq: &mut u64,
    initial_expected_seq: Option<u64>,
) -> anyhow::Result<bool> {
    let mut completion_rx = session.subscribe_turn_completion();
    // Preserve `*last_completed_seq` when `initial_expected_seq` is `None` (background turn) so a
    // fast turn that already published `TurnCompletion` still enters the standard completion path,
    // drains events, touches the session, and evaluates `/goal` continuation.
    let mut expected_seq = initial_expected_seq.unwrap_or_else(|| *last_completed_seq + 1);
    let mut awaiting_optional_inbox = false;
    let mut escaped_while_busy = false;

    loop {
        let mut user_interrupted = false;
        let mut turn_status: Option<RunStatus> = None;
        let mut cancelled_once = false;
        let mut cancel_deadline: Option<tokio::time::Instant> = None;

        // If `initial_expected_seq` was `None` (background turn woke while composer was idle) and
        // no turn is active, queued, or newly completed, drain any stray events and return cleanly.
        if initial_expected_seq.is_none()
            && !session.agent_handle().is_busy_or_has_inbox()
            && completion_rx
                .borrow()
                .as_ref()
                .is_none_or(|c| c.seq < expected_seq)
        {
            if drain_available_events(rx, renderer, status) && !renderer.is_mid_stream() {
                emit_stdout("\n");
            }
            break;
        }

        let mut completed_seq_this_iter: Option<u64> = None;
        let mut idle_escape_tick = tokio::time::interval(std::time::Duration::from_millis(50));
        idle_escape_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        loop {
            if let Some(done) = completion_rx.borrow().clone()
                && done.seq >= expected_seq
            {
                *last_completed_seq = done.seq;
                completed_seq_this_iter = Some(done.seq);
                turn_status = Some(done.status);
                drain_available_events(rx, renderer, status);
                if !renderer.is_mid_stream() {
                    emit_stdout("\n");
                }
                let _ = store.touch_session(session_dir);
                break;
            }
            let grace_sleep = async {
                if let Some(deadline) = cancel_deadline {
                    tokio::time::sleep_until(deadline).await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            tokio::select! {
                biased;
                _ = tokio::signal::ctrl_c() => {
                    user_interrupted = true;
                    if cancelled_once || !session.agent_handle().is_busy_or_has_inbox() {
                        session.agent_handle().cancel_active_turn();
                        escaped_while_busy = session.agent_handle().is_busy_or_has_inbox();
                        break;
                    }
                    cancelled_once = true;
                    cancel_deadline =
                        Some(tokio::time::Instant::now() + std::time::Duration::from_secs(3));
                    let _ = session.send(ClientCommand::Cancel).await;
                    emit_stderr(&renderer.render_message(
                        "system_info",
                        "Cancelling turn... (press Ctrl+C again to return immediately)",
                    ));
                }
                _ = grace_sleep => {
                    escaped_while_busy = session.agent_handle().is_busy_or_has_inbox();
                    break;
                }
                msg = rx.recv() => {
                    match msg {
                        Ok(env) => {
                            status.apply_event(&env.event);
                            let text = renderer.render_event(&env);
                            if !text.is_empty() {
                                emit_stdout(&text);
                            }
                            if let AgentEvent::TurnFinished { status: st, .. } = env.event {
                                turn_status = Some(st);
                            }
                        }
                        Err(RecvError::Lagged(_)) => continue,
                        Err(RecvError::Closed) => break,
                    }
                }
                changed = completion_rx.changed() => {
                    match changed {
                        Ok(()) => continue,
                        Err(_) => break,
                    }
                }
                _ = idle_escape_tick.tick(), if awaiting_optional_inbox => {
                    // Escape cleanly if an empty/whitespace-only inbox item was dropped by
                    // `AgentEngine` without starting a turn or advancing `completion_seq`.
                    if !session.agent_handle().is_busy_or_has_inbox()
                        && completion_rx
                            .borrow()
                            .as_ref()
                            .is_none_or(|c| c.seq < expected_seq)
                    {
                        break;
                    }
                }
            }
        }

        awaiting_optional_inbox = false;

        if user_interrupted || !matches!(turn_status, Some(RunStatus::Done | RunStatus::Replied)) {
            drain_available_events(rx, renderer, status);
            break;
        }

        // Wait deterministically for `SessionSupervisor` to finish evaluating this completed turn
        // (token billing, `/loop` `mark_fired`, and `/goal` continuation decision) while streaming
        // any notices and honoring Ctrl+C — no fixed-ms heuristic needed.
        if let Some(done_seq) = completed_seq_this_iter {
            let eval_fut = session.wait_for_turn_evaluated(done_seq);
            tokio::pin!(eval_fut);
            let mut eval_interrupted = false;
            loop {
                tokio::select! {
                    biased;
                    _ = tokio::signal::ctrl_c() => {
                        eval_interrupted = true;
                        let _ = session.send(ClientCommand::Cancel).await;
                        break;
                    }
                    _ = &mut eval_fut => break,
                    msg = rx.recv() => {
                        match msg {
                            Ok(env) => {
                                status.apply_event(&env.event);
                                let text = renderer.render_event(&env);
                                if !text.is_empty() {
                                    emit_stdout(&text);
                                }
                            }
                            Err(RecvError::Lagged(_)) => continue,
                            Err(RecvError::Closed) => break,
                        }
                    }
                }
            }
            drain_available_events(rx, renderer, status);
            if eval_interrupted {
                if session.is_busy() {
                    expected_seq = *last_completed_seq + 1;
                    continue;
                }
                break;
            }
        }

        if session.is_busy() {
            expected_seq = *last_completed_seq + 1;
            continue;
        }
        if session.has_pending_inbox() {
            expected_seq = *last_completed_seq + 1;
            awaiting_optional_inbox = true;
            continue;
        }

        break;
    }

    Ok(escaped_while_busy)
}

fn emit_user_message(renderer: &UiRenderer, text: &str) {
    let mut vars = BTreeMap::new();
    vars.insert("text".into(), text.to_string());
    emit_stdout(&renderer.render_element("user_message", &vars));
}

fn emit_stdout(s: &str) {
    if !s.is_empty() {
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(s.as_bytes());
        let _ = out.flush();
    }
}

fn emit_stderr(s: &str) {
    if !s.is_empty() {
        let mut err = std::io::stderr().lock();
        let _ = err.write_all(s.as_bytes());
        let _ = err.flush();
    }
}

async fn drain_until_or_cancel<F>(
    session: &SessionHandle,
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    renderer: &mut UiRenderer,
    status: &mut StatusState,
    mut predicate: F,
) where
    F: FnMut(&AgentEvent) -> bool,
{
    let overall_timeout = tokio::time::sleep(std::time::Duration::from_secs(30));
    tokio::pin!(overall_timeout);
    let mut cancelled_once = false;
    let mut cancel_deadline: Option<tokio::time::Instant> = None;
    loop {
        let grace_sleep = async {
            if let Some(deadline) = cancel_deadline {
                tokio::time::sleep_until(deadline).await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {
            biased;
            _ = tokio::signal::ctrl_c() => {
                if cancelled_once {
                    session.agent_handle().cancel_active_turn();
                    break;
                }
                cancelled_once = true;
                cancel_deadline = Some(tokio::time::Instant::now() + std::time::Duration::from_secs(3));
                let _ = session.send(ClientCommand::Cancel).await;
                emit_stderr(&renderer.render_message("system_info", "Cancelling operation... (press Ctrl+C again to return immediately)"));
            }
            _ = grace_sleep => {
                break;
            }
            _ = &mut overall_timeout => {
                break;
            }
            msg = rx.recv() => {
                match msg {
                    Ok(env) => {
                        status.apply_event(&env.event);
                        let rendered = renderer.render_event(&env);
                        emit_stdout(&rendered);
                        if predicate(&env.event) {
                            break;
                        }
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn drain_until<F>(
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    renderer: &mut UiRenderer,
    status: &mut StatusState,
    mut predicate: F,
) where
    F: FnMut(&AgentEvent) -> bool,
{
    let timeout = tokio::time::sleep(std::time::Duration::from_secs(30));
    tokio::pin!(timeout);
    loop {
        tokio::select! {
            _ = &mut timeout => break,
            msg = rx.recv() => {
                match msg {
                    Ok(env) => {
                        status.apply_event(&env.event);
                        let rendered = renderer.render_event(&env);
                        emit_stdout(&rendered);
                        if predicate(&env.event) {
                            break;
                        }
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                }
            }
        }
    }
}

async fn drain_silent_until<F>(
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    status: &mut StatusState,
    mut predicate: F,
) where
    F: FnMut(&AgentEvent) -> bool,
{
    let timeout = tokio::time::sleep(std::time::Duration::from_secs(30));
    tokio::pin!(timeout);
    loop {
        tokio::select! {
            _ = &mut timeout => break,
            msg = rx.recv() => {
                match msg {
                    Ok(env) => {
                        status.apply_event(&env.event);
                        if predicate(&env.event) {
                            break;
                        }
                    }
                    Err(RecvError::Lagged(_)) => continue,
                    Err(RecvError::Closed) => break,
                }
            }
        }
    }
}
