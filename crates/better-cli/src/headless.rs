use better_core::AgentHandle;
use better_protocol::{AgentEvent, ClientCommand, RunStatus, decode_command, encode_event};
use better_team::{SessionHandle, TeamRuntime};
use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::broadcast::error::{RecvError, TryRecvError};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::ui_parser::UiRenderer;
use crate::ui_spec::UiSpec;

/// Maximum follow-up synthesis rounds in headless mode when background subagents complete.
const MAX_HEADLESS_DRAIN_ROUNDS: usize = 3;
/// Maximum wall time to wait for background subagents to settle per drain round.
const HEADLESS_BG_DRAIN_TIMEOUT: Duration = Duration::from_secs(300);

struct AbortOnDrop(JoinHandle<()>);
impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Run a single headless prompt:
/// - In normal mode: activity goes to `stderr` via the declarative UI parser, final summary goes to `stdout`.
///   When both `stdout` and `stderr` share a TTY and `TextDelta` already streamed the answer, we avoid
///   printing the final reply a second time.
/// - In `--json` mode: standardized `EventEnvelope` JSONL frames go to `stdout`.
/// - When `team_runtime` has active background subagents after a completed turn, waits for them
///   to settle (honoring Ctrl-C) and lets the leader synthesize their notifications before exiting.
pub async fn run_headless(
    handle: AgentHandle,
    prompt: String,
    ui_spec: UiSpec,
    json_events: bool,
    team_runtime: Option<Arc<TeamRuntime>>,
) -> anyhow::Result<i32> {
    let mut rx = handle.subscribe();
    let mut completion_rx = handle.subscribe_turn_completion();
    handle.announce_ready();

    let stderr_tty = std::io::stderr().is_terminal();
    let stdout_tty = std::io::stdout().is_terminal();
    let mut renderer = UiRenderer::new(ui_spec, stderr_tty);

    let ctrl_c_token = CancellationToken::new();
    let cancel_handle = handle.clone();
    let cancel_tok = ctrl_c_token.clone();
    let _ctrl_c_guard = AbortOnDrop(tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_tok.cancel();
            cancel_handle.cancel_active_turn();
        }
    }));

    let mut expected_seq = completion_rx.borrow().as_ref().map(|c| c.seq).unwrap_or(0) + 1;
    handle
        .send(ClientCommand::Submit {
            text: prompt,
            images: vec![],
        })
        .await?;

    let mut exit_code = 0;
    let mut drain_rounds = 0usize;

    'outer: loop {
        let mut last_status = RunStatus::Done;
        let mut last_summary = String::new();
        let mut broken_pipe = false;

        loop {
            if let Some(done) = completion_rx.borrow().clone()
                && done.seq >= expected_seq
            {
                if drain_buffered_headless_events(&mut rx, &mut renderer, json_events)? {
                    broken_pipe = true;
                }
                last_status = done.status;
                last_summary = done.summary;
                break;
            }

            tokio::select! {
                biased;
                msg = rx.recv() => {
                    match msg {
                        Ok(env) => {
                            if emit_headless_event(&env, &mut renderer, json_events)? {
                                broken_pipe = true;
                                break;
                            }
                            if let AgentEvent::TurnFinished {
                                status, summary, ..
                            } = env.event
                            {
                                last_status = status;
                                last_summary = summary;
                            }
                        }
                        Err(RecvError::Lagged(skipped)) => {
                            if !json_events {
                                let msg = renderer.render_message(
                                    "system_error",
                                    format!("warning: skipped {skipped} buffered events"),
                                );
                                let mut err = std::io::stderr().lock();
                                let _ = err.write_all(msg.as_bytes());
                            }
                            continue;
                        }
                        Err(RecvError::Closed) => break,
                    }
                }
                changed = completion_rx.changed() => {
                    match changed {
                        Ok(()) => continue,
                        Err(_) => break,
                    }
                }
            }
        }

        if broken_pipe {
            handle.cancel_active_turn();
            break 'outer;
        }

        // Check if background subagents are still active or finished right before we checked.
        let mut should_synthesize = false;
        if matches!(last_status, RunStatus::Done | RunStatus::Replied)
            && !ctrl_c_token.is_cancelled()
            && drain_rounds < MAX_HEADLESS_DRAIN_ROUNDS
            && let Some(ref rt) = team_runtime
        {
            let has_bg = rt
                .list_agents()
                .await
                .iter()
                .any(|a| a.mode == better_team::AgentMode::Background && a.state.is_active());
            if has_bg {
                let wait_fut = rt.wait_for_background_agents(HEADLESS_BG_DRAIN_TIMEOUT);
                tokio::pin!(wait_fut);
                let mut bus_closed = false;
                loop {
                    if bus_closed {
                        let _ = tokio::select! {
                            biased;
                            _ = ctrl_c_token.cancelled() => false,
                            done = &mut wait_fut => done,
                        };
                        break;
                    }
                    tokio::select! {
                        biased;
                        _ = ctrl_c_token.cancelled() => break,
                        _ = &mut wait_fut => break,
                        msg = rx.recv() => {
                            match msg {
                                Ok(env) => {
                                    if emit_headless_event(&env, &mut renderer, json_events)? {
                                        broken_pipe = true;
                                        break;
                                    }
                                }
                                Err(RecvError::Lagged(_)) => continue,
                                Err(RecvError::Closed) => {
                                    bus_closed = true;
                                }
                            }
                        }
                    }
                }
                if broken_pipe {
                    handle.cancel_active_turn();
                    break 'outer;
                }
            }
            // Always drain buffered events (even when has_bg == false) so SubagentFinished events
            // emitted right before `list_agents()` are never dropped.
            if drain_buffered_headless_events(&mut rx, &mut renderer, json_events)? {
                handle.cancel_active_turn();
                break 'outer;
            }
            if ctrl_c_token.is_cancelled() {
                exit_code = 130;
                break 'outer;
            }
            if handle.has_pending_inbox() {
                should_synthesize = true;
            }
        }

        if should_synthesize {
            drain_rounds += 1;
            renderer.emitted_text_delta = false;
            expected_seq = completion_rx.borrow().as_ref().map(|c| c.seq).unwrap_or(0) + 1;
            handle
                .submit_system(
                    "Background subagents finished. Review the notifications above and present your final response.".to_string(),
                )
                .await?;
            continue 'outer;
        }

        if ctrl_c_token.is_cancelled() {
            exit_code = 130;
            break 'outer;
        }

        let duplicate_on_shared_tty = stderr_tty && stdout_tty && renderer.emitted_text_delta;
        if !json_events && !last_summary.trim().is_empty() && !duplicate_on_shared_tty {
            let mut out = std::io::stdout().lock();
            if let Err(err) = writeln!(out, "{last_summary}")
                && err.kind() != std::io::ErrorKind::BrokenPipe
            {
                return Err(err.into());
            }
        }
        exit_code = match last_status {
            RunStatus::Done | RunStatus::Replied => 0,
            RunStatus::Cancelled => 130,
            _ => 1,
        };
        break 'outer;
    }

    let _ = handle.send(ClientCommand::Shutdown).await;
    Ok(exit_code)
}

fn drain_buffered_headless_events(
    rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>,
    renderer: &mut UiRenderer,
    json_events: bool,
) -> anyhow::Result<bool> {
    loop {
        match rx.try_recv() {
            Ok(env) => {
                if emit_headless_event(&env, renderer, json_events)? {
                    return Ok(true);
                }
            }
            Err(TryRecvError::Lagged(_)) => continue,
            Err(TryRecvError::Empty | TryRecvError::Closed) => return Ok(false),
        }
    }
}

/// Render or emit one headless event; returns `Ok(true)` if stdout hit `BrokenPipe`.
fn emit_headless_event(
    env: &better_protocol::EventEnvelope,
    renderer: &mut UiRenderer,
    json_events: bool,
) -> anyhow::Result<bool> {
    if json_events {
        let line = encode_event(env)?;
        let mut out = std::io::stdout().lock();
        if let Err(err) = writeln!(out, "{line}").and_then(|()| out.flush()) {
            if err.kind() == std::io::ErrorKind::BrokenPipe {
                return Ok(true);
            }
            return Err(err.into());
        }
    } else if !matches!(env.event, AgentEvent::SessionReady { .. }) {
        let rendered = renderer.render_event(env);
        if !rendered.is_empty() {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(rendered.as_bytes());
            let _ = err.flush();
        }
    }
    Ok(false)
}

/// Pure transport-agnostic JSONL protocol server over stdin/stdout:
/// reads `CommandEnvelope` lines from stdin, forwards every `ClientCommand` straight to
/// [`SessionHandle`], and writes `EventEnvelope` lines to stdout.
pub async fn run_stdio_protocol(
    session: SessionHandle,
    worker: &mut Option<JoinHandle<()>>,
) -> anyhow::Result<i32> {
    run_stdio_protocol_io(
        session,
        worker,
        tokio::io::stdin(),
        Arc::new(|line: &str| {
            let mut out = std::io::stdout().lock();
            writeln!(out, "{line}")?;
            out.flush()
        }),
    )
    .await
}

type LineWriter = Arc<dyn Fn(&str) -> std::io::Result<()> + Send + Sync>;

async fn run_stdio_protocol_io<R>(
    session: SessionHandle,
    worker: &mut Option<JoinHandle<()>>,
    input: R,
    write_line: LineWriter,
) -> anyhow::Result<i32>
where
    R: AsyncRead + Unpin,
{
    let mut rx = session.subscribe();
    let writer_cancel = CancellationToken::new();
    let wc = writer_cancel.clone();
    let wl = Arc::clone(&write_line);

    let (writer_broken_tx, mut writer_broken_rx) = tokio::sync::oneshot::channel::<bool>();
    let mut writer_opt = Some(tokio::spawn(async move {
        let mut broke = false;
        let flush_remaining =
            |rx: &mut tokio::sync::broadcast::Receiver<better_protocol::EventEnvelope>| loop {
                match rx.try_recv() {
                    Ok(env) => {
                        if let Ok(line) = encode_event(&env)
                            && wl(&line).is_err()
                        {
                            break;
                        }
                    }
                    Err(TryRecvError::Lagged(_)) => continue,
                    Err(TryRecvError::Empty | TryRecvError::Closed) => break,
                }
            };
        loop {
            tokio::select! {
                biased;
                msg = rx.recv() => {
                    match msg {
                        Ok(env) => {
                            if let Ok(line) = encode_event(&env)
                                && wl(&line).is_err()
                            {
                                broke = true;
                                break;
                            }
                        }
                        Err(RecvError::Lagged(_)) => continue,
                        Err(RecvError::Closed) => break,
                    }
                }
                _ = wc.cancelled() => {
                    flush_remaining(&mut rx);
                    break;
                }
            }
        }
        let _ = writer_broken_tx.send(broke);
    }));

    session.announce_ready();

    let mut lines = BufReader::new(input).lines();
    let mut shutdown_sent = false;
    let mut writer_broken = false;
    let mut writer_done = false;
    let read_res: anyhow::Result<()> = async {
        loop {
            tokio::select! {
                biased;
                res = &mut writer_broken_rx => {
                    writer_done = true;
                    if res.unwrap_or(true) {
                        writer_broken = true;
                        break;
                    }
                    // Writer exited cleanly (event bus closed); stop reading.
                    break;
                }
                line_res = lines.next_line() => {
                    let Some(line) = line_res? else {
                        break;
                    };
                    if line.trim().is_empty() {
                        continue;
                    }
                    match decode_command(&line) {
                        Ok(env) => {
                            let is_shutdown = matches!(env.command, ClientCommand::Shutdown);
                            session.send(env.command).await?;
                            if is_shutdown {
                                shutdown_sent = true;
                                break;
                            }
                        }
                        Err(err) => {
                            let mut e = std::io::stderr().lock();
                            let _ = writeln!(e, "protocol decode error: {err}");
                        }
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    let abrupt_abort = read_res.is_err() || writer_broken;
    if abrupt_abort {
        let _ = session.cancel_lead().await;
    }
    if !shutdown_sent {
        let _ = session.send(ClientCommand::Shutdown).await;
    }
    if abrupt_abort {
        session.agent_handle().cancel_active_turn();
    }
    // Wait for the session actor & supervisor to finish emitting all queued events BEFORE stopping
    // `writer`, avoiding deadlock even while `TeamRuntime`/`IpcServer` still hold `EventBus` clones.
    // On broken pipe / read error, bound the wait to 3s and abort so orphaned processes cannot hang.
    if let Some(mut w) = worker.take() {
        if abrupt_abort {
            if tokio::time::timeout(Duration::from_secs(3), &mut w)
                .await
                .is_err()
            {
                w.abort();
            }
        } else if writer_done {
            let _ = w.await;
        } else {
            enum DrainOutcome {
                WorkerDone,
                WriterCleanExit,
                WriterBroken,
            }
            let outcome = tokio::select! {
                _ = &mut w => DrainOutcome::WorkerDone,
                res = &mut writer_broken_rx => match res {
                    Ok(false) => DrainOutcome::WriterCleanExit,
                    Ok(true) | Err(_) => DrainOutcome::WriterBroken,
                },
            };
            match outcome {
                DrainOutcome::WorkerDone => {}
                DrainOutcome::WriterCleanExit => {
                    let _ = w.await;
                }
                DrainOutcome::WriterBroken => {
                    let _ = session.cancel_lead().await;
                    session.agent_handle().cancel_active_turn();
                    if tokio::time::timeout(Duration::from_secs(3), &mut w)
                        .await
                        .is_err()
                    {
                        w.abort();
                    }
                }
            }
        }
    }
    writer_cancel.cancel();
    if let Some(mut writer) = writer_opt.take()
        && tokio::time::timeout(Duration::from_secs(2), &mut writer)
            .await
            .is_err()
    {
        writer.abort();
    }

    read_res?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use better_core::{AgentEngine, EnvCredentialResolver, SessionConfig};
    use better_protocol::{CommandEnvelope, ImageAttachment, encode_command};
    use better_providers::{
        Provider, ProviderError, ProviderKind, ProviderRequest, ProviderResponse, StreamSink, Usage,
    };
    use better_session::SecretRedactor;
    use better_team::{DEFAULT_MAX_DEPTH, SpawnRequest, TeamRuntimeConfig};
    use serde_json::{Value, json};
    use std::sync::Mutex;
    use tempfile::tempdir;

    struct StaticProvider;
    #[async_trait]
    impl Provider for StaticProvider {
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiChat
        }
        fn image_part_hint(&self) -> &'static str {
            "image_url"
        }
        fn make_user_message(&self, text: &str, _images: &[ImageAttachment]) -> Value {
            json!({ "role": "user", "content": text })
        }
        fn make_note_message(&self, text: &str) -> Value {
            json!({ "role": "user", "content": text })
        }
        fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
            json!({ "role": "tool", "tool_call_id": call_id, "content": output })
        }
        fn open_tool_calls(&self, _items: &[Value]) -> Vec<String> {
            Vec::new()
        }
        fn pair_missing_tool_calls(&self, _items: &mut Vec<Value>, _error_text: &str) -> usize {
            0
        }
        fn strip_images(&self, _items: &mut [Value]) -> usize {
            0
        }
        fn strip_reasoning(&self, _items: &mut Vec<Value>) -> usize {
            0
        }
        async fn send(
            &self,
            _req: ProviderRequest<'_>,
            _sink: &dyn StreamSink,
            _cancel: CancellationToken,
        ) -> Result<ProviderResponse, ProviderError> {
            Ok(ProviderResponse {
                model: "deepseek-chat".into(),
                status: "completed".into(),
                new_items: vec![json!({"role":"assistant","content":"hello"})],
                tool_calls: vec![],
                reply_text: "hello".into(),
                usage: Usage::default(),
                refusal: None,
                incomplete_reason: None,
                cache_points: vec![],
                sent_item_count: 1,
                raw_request_body: json!({}),
                raw_request_key: "messages",
            })
        }
    }

    #[tokio::test]
    async fn stdio_protocol_exits_cleanly_even_while_team_runtime_holds_bus_and_forwards_stop_subagent()
    {
        let dir = tempdir().unwrap();
        let workdir = dir.path().join("work");
        let better_home = dir.path().join("home");
        let sess_dir = dir.path().join("sess");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::create_dir_all(&better_home).unwrap();

        let cfg = SessionConfig {
            workdir: workdir.clone(),
            better_home_override: Some(better_home.clone()),
            ..SessionConfig::default()
        };
        let provider: Arc<dyn Provider> = Arc::new(StaticProvider);
        let engine = AgentEngine::open_with_shared_provider(
            sess_dir.clone(),
            cfg.clone(),
            None,
            None,
            Some(Arc::clone(&provider)),
        )
        .unwrap();
        let bus = engine.bus.clone();
        let factory_p = Arc::clone(&provider);
        let rt = TeamRuntime::new(TeamRuntimeConfig {
            session_id: engine.meta.session_id.clone(),
            team_name: "stdio-test".into(),
            task_scope: "stdio-test".into(),
            better_home: better_home.clone(),
            parent_workdir: workdir.clone(),
            parent_session_dir: sess_dir.clone(),
            parent_cfg: cfg,
            parent_harness_tree: None,
            parent_harness_snapshot_dir: None,
            provider_factory: Arc::new(move |_| Arc::clone(&factory_p)),
            credentials: Arc::new(EnvCredentialResolver),
            parent_bus: bus,
            shared_budget: None,
            redactor: SecretRedactor::default(),
            max_depth: DEFAULT_MAX_DEPTH,
            ipc_delivery: None,
        })
        .unwrap();

        // Spawn a persistent teammate so StopSubagent has a real target to stop.
        let lead = better_core::AgentIdentity::root(rt.session_id());
        rt.spawn_agent(
            SpawnRequest {
                name: Some("mate-1".into()),
                prompt: "stand by".into(),
                persistent: true,
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();

        let (handle, worker_join) = engine.spawn();
        rt.attach_parent_handle(handle.clone());
        let attention = better_team::SessionAttentionCoordinator::new(
            rt.session_id().to_string(),
            handle.bus().clone(),
        );
        let session = SessionHandle::new(better_team::SessionHandleConfig {
            agent: handle,
            team_runtime: Arc::clone(&rt),
            attention,
            goal_store: None,
            cron_store: None,
            snapshots: Arc::new(better_session::Snapshots::new(
                &better_home,
                &sess_dir,
                &workdir,
            )),
            skill_catalog: Arc::new(better_session::SkillCatalog::default()),
            store_home: better_home.clone(),
            session_dir: sess_dir.clone(),
            workdir: workdir.clone(),
            ipc_client: Arc::new(better_team::IpcClient::new(better_home.clone())),
            redactor: SecretRedactor::default(),
        });
        let mut worker = Some(worker_join);

        let stop_line = encode_command(&CommandEnvelope::new(ClientCommand::StopSubagent {
            agent_id: "mate-1".into(),
            graceful: true,
        }))
        .unwrap();
        let shutdown_line =
            encode_command(&CommandEnvelope::new(ClientCommand::Shutdown)).unwrap();
        let stdin_payload = format!("{stop_line}\n{shutdown_line}\n");

        let emitted = Arc::new(Mutex::new(Vec::<String>::new()));
        let emitted_ref = Arc::clone(&emitted);
        let code = tokio::time::timeout(
            Duration::from_secs(5),
            run_stdio_protocol_io(
                session,
                &mut worker,
                std::io::Cursor::new(stdin_payload.into_bytes()),
                Arc::new(move |line: &str| {
                    emitted_ref.lock().unwrap().push(line.to_string());
                    Ok(())
                }),
            ),
        )
        .await
        .expect("run_stdio_protocol must never deadlock on Shutdown while TeamRuntime is alive")
        .unwrap();
        assert_eq!(code, 0);
        assert!(worker.is_none());

        // Give the spawned StopSubagent task a brief moment to complete graceful shutdown.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while tokio::time::Instant::now() < deadline {
            if rt.agent_status("mate-1").await.unwrap().state == better_team::AgentState::Stopped {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        assert_eq!(
            rt.agent_status("mate-1").await.unwrap().state,
            better_team::AgentState::Stopped
        );
        rt.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn headless_drains_background_subagents_and_synthesizes_final_reply() {
        struct BgDrainProvider {
            parent_sid: Mutex<Option<String>>,
            parent_call_count: Mutex<usize>,
            synthesis_saw_both_notifications: Mutex<bool>,
        }

        #[async_trait]
        impl Provider for BgDrainProvider {
            fn kind(&self) -> ProviderKind {
                ProviderKind::OpenAiChat
            }
            fn image_part_hint(&self) -> &'static str {
                "image_url"
            }
            fn make_user_message(&self, text: &str, _images: &[ImageAttachment]) -> Value {
                json!({ "role": "user", "content": text })
            }
            fn make_note_message(&self, text: &str) -> Value {
                json!({ "role": "user", "content": text })
            }
            fn make_tool_result(&self, call_id: &str, output: &str) -> Value {
                json!({ "role": "tool", "tool_call_id": call_id, "content": output })
            }
            fn open_tool_calls(&self, _items: &[Value]) -> Vec<String> {
                Vec::new()
            }
            fn pair_missing_tool_calls(&self, _items: &mut Vec<Value>, _error_text: &str) -> usize {
                0
            }
            fn strip_images(&self, _items: &mut [Value]) -> usize {
                0
            }
            fn strip_reasoning(&self, _items: &mut Vec<Value>) -> usize {
                0
            }
            async fn send(
                &self,
                req: ProviderRequest<'_>,
                _sink: &dyn StreamSink,
                _cancel: CancellationToken,
            ) -> Result<ProviderResponse, ProviderError> {
                let is_parent = self.parent_sid.lock().unwrap().as_deref() == Some(req.session_id);
                if !is_parent {
                    // Delay background workers so they finish AFTER Turn 1 completes.
                    tokio::time::sleep(Duration::from_millis(80)).await;
                    let reply = if req.system_prompt.contains("agent_id: `bg-1`") {
                        "bg-1 report: alpha=42"
                    } else {
                        "bg-2 report: beta=99"
                    };
                    return Ok(ProviderResponse {
                        model: "deepseek-chat".into(),
                        status: "completed".into(),
                        new_items: vec![json!({"role":"assistant","content":reply})],
                        tool_calls: vec![],
                        reply_text: reply.into(),
                        usage: Usage::default(),
                        refusal: None,
                        incomplete_reason: None,
                        cache_points: vec![],
                        sent_item_count: 1,
                        raw_request_body: json!({}),
                        raw_request_key: "messages",
                    });
                }

                let call_idx = {
                    let mut n = self.parent_call_count.lock().unwrap();
                    *n += 1;
                    *n
                };
                match call_idx {
                    // Turn 1, call 1: spawn two background subagents in parallel.
                    1 => Ok(ProviderResponse {
                        model: "deepseek-chat".into(),
                        status: "completed".into(),
                        new_items: vec![json!({
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {"id":"c1","type":"function","function":{"name":"spawn_agent","arguments":"{\"name\":\"bg-1\",\"prompt\":\"compute alpha\",\"background\":true}"}},
                                {"id":"c2","type":"function","function":{"name":"spawn_agent","arguments":"{\"name\":\"bg-2\",\"prompt\":\"compute beta\",\"background\":true}"}}
                            ]
                        })],
                        tool_calls: vec![
                            better_providers::ToolCallRequest {
                                call_id: "c1".into(),
                                name: "spawn_agent".into(),
                                arguments_json: json!({"name":"bg-1","prompt":"compute alpha","background":true}).to_string(),
                                invalid_reason: None,
                            },
                            better_providers::ToolCallRequest {
                                call_id: "c2".into(),
                                name: "spawn_agent".into(),
                                arguments_json: json!({"name":"bg-2","prompt":"compute beta","background":true}).to_string(),
                                invalid_reason: None,
                            },
                        ],
                        reply_text: String::new(),
                        usage: Usage::default(),
                        refusal: None,
                        incomplete_reason: None,
                        cache_points: vec![],
                        sent_item_count: 1,
                        raw_request_body: json!({}),
                        raw_request_key: "messages",
                    }),
                    // Turn 1, call 2: finish initial turn while bg-1 & bg-2 are still running.
                    2 => Ok(ProviderResponse {
                        model: "deepseek-chat".into(),
                        status: "completed".into(),
                        new_items: vec![json!({"role":"assistant","content":"spawned bg-1 and bg-2"})],
                        tool_calls: vec![],
                        reply_text: "spawned bg-1 and bg-2".into(),
                        usage: Usage::default(),
                        refusal: None,
                        incomplete_reason: None,
                        cache_points: vec![],
                        sent_item_count: 3,
                        raw_request_body: json!({}),
                        raw_request_key: "messages",
                    }),
                    // Turn 2 (auto-synthesis triggered by run_headless after background drain):
                    _ => {
                        let joined = req
                            .items
                            .iter()
                            .filter_map(|v| v.get("content").and_then(Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n");
                        if joined.contains("bg-1 report: alpha=42")
                            && joined.contains("bg-2 report: beta=99")
                        {
                            *self.synthesis_saw_both_notifications.lock().unwrap() = true;
                        }
                        Ok(ProviderResponse {
                            model: "deepseek-chat".into(),
                            status: "completed".into(),
                            new_items: vec![json!({"role":"assistant","content":"final synthesis: alpha=42, beta=99"})],
                            tool_calls: vec![],
                            reply_text: "final synthesis: alpha=42, beta=99".into(),
                            usage: Usage::default(),
                            refusal: None,
                            incomplete_reason: None,
                            cache_points: vec![],
                            sent_item_count: 5,
                            raw_request_body: json!({}),
                            raw_request_key: "messages",
                        })
                    }
                }
            }
        }

        let dir = tempdir().unwrap();
        let workdir = dir.path().join("work");
        let better_home = dir.path().join("home");
        let sess_dir = dir.path().join("sess");
        std::fs::create_dir_all(&workdir).unwrap();
        std::fs::create_dir_all(&better_home).unwrap();

        let cfg = SessionConfig {
            workdir: workdir.clone(),
            better_home_override: Some(better_home.clone()),
            ..SessionConfig::default()
        };
        let provider = Arc::new(BgDrainProvider {
            parent_sid: Mutex::new(None),
            parent_call_count: Mutex::new(0),
            synthesis_saw_both_notifications: Mutex::new(false),
        });
        let p_dyn: Arc<dyn Provider> = provider.clone();
        let mut engine = AgentEngine::open_with_shared_provider(
            sess_dir.clone(),
            cfg.clone(),
            None,
            None,
            Some(Arc::clone(&p_dyn)),
        )
        .unwrap();
        *provider.parent_sid.lock().unwrap() = Some(engine.meta.session_id.clone());

        let bus = engine.bus.clone();
        let factory_p = Arc::clone(&p_dyn);
        let rt = TeamRuntime::new(TeamRuntimeConfig {
            session_id: engine.meta.session_id.clone(),
            team_name: "bg-drain-test".into(),
            task_scope: "bg-drain-test".into(),
            better_home: better_home.clone(),
            parent_workdir: workdir.clone(),
            parent_session_dir: sess_dir.clone(),
            parent_cfg: cfg,
            parent_harness_tree: None,
            parent_harness_snapshot_dir: None,
            provider_factory: Arc::new(move |_| Arc::clone(&factory_p)),
            credentials: Arc::new(EnvCredentialResolver),
            parent_bus: bus,
            shared_budget: None,
            redactor: SecretRedactor::default(),
            max_depth: DEFAULT_MAX_DEPTH,
            ipc_delivery: None,
        })
        .unwrap();
        engine = engine.with_tools(better_team::build_team_tools(
            Arc::clone(&rt),
            0,
            DEFAULT_MAX_DEPTH,
        ));

        let (handle, worker) = engine.spawn();
        rt.attach_parent_handle(handle.clone());

        let exit_code = tokio::time::timeout(
            Duration::from_secs(10),
            run_headless(
                handle,
                "launch background workers".into(),
                UiSpec::default(),
                false,
                Some(Arc::clone(&rt)),
            ),
        )
        .await
        .expect("run_headless must drain background workers and finish cleanly")
        .unwrap();
        assert_eq!(exit_code, 0);
        assert!(
            *provider.synthesis_saw_both_notifications.lock().unwrap(),
            "headless synthesis turn must receive completion notifications from both bg-1 and bg-2"
        );
        assert_eq!(*provider.parent_call_count.lock().unwrap(), 3);

        rt.shutdown(Duration::from_secs(2)).await;
        let _ = worker.await;
    }

    #[tokio::test]
    async fn stdio_protocol_supports_goal_loop_query_state_and_attention_over_jsonl() {
        let dir = tempdir().unwrap();
        let home = dir.path().join("home");
        let workdir = dir.path().join("work");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&workdir).unwrap();

        let store = better_session::SessionStore::new(home.clone());
        let auth = better_session::AuthStore::new(&home);
        let settings = better_session::UserSettings::default();
        let cfg = SessionConfig {
            workdir: workdir.clone(),
            better_home_override: Some(home.clone()),
            auto_title: false,
            ..SessionConfig::default()
        };
        let provider: Arc<dyn Provider> = Arc::new(StaticProvider);
        let factory: better_providers::SharedProviderFactory =
            Arc::new(move |_| Arc::clone(&provider));

        let booted = better_team::boot_session_runtime(better_team::SessionBootRequest {
            store: &store,
            auth: &auth,
            settings: &settings,
            base_cfg: cfg,
            workdir: workdir.clone(),
            interactive: false,
            enable_autonomy: true,
            open_mode: better_team::SessionOpenMode::Resolve {
                continue_last: false,
                session_id: None,
                session_dir: None,
            },
            explicit_team: None,
            ipc_auto_wake: false,
            inherited_depth: 0,
            resume_overrides: better_team::ResumeOverrides::default(),
            provider_factory: Some(factory),
            ipc_client: None,
            initial_display_name: None,
            start_ipc: false,
        })
        .await
        .unwrap();
        let spawned = booted.spawn();
        let mut worker = Some(spawned.worker);

        let cmds = [
            ClientCommand::SetViewingLatest { viewing: false },
            ClientCommand::Goal {
                args: "status".into(),
            },
            ClientCommand::Loop {
                args: "list".into(),
            },
            ClientCommand::Submit {
                text: "say hello".into(),
                images: vec![],
            },
            ClientCommand::QuerySessionState,
            ClientCommand::Shutdown,
        ];
        let payload = cmds
            .into_iter()
            .map(|c| encode_command(&CommandEnvelope::new(c)).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";

        let emitted = Arc::new(Mutex::new(Vec::<String>::new()));
        let emitted_ref = Arc::clone(&emitted);
        let code = tokio::time::timeout(
            Duration::from_secs(10),
            run_stdio_protocol_io(
                spawned.session,
                &mut worker,
                std::io::Cursor::new(payload.into_bytes()),
                Arc::new(move |line: &str| {
                    emitted_ref.lock().unwrap().push(line.to_string());
                    Ok(())
                }),
            ),
        )
        .await
        .expect("stdio-protocol JSONL session must complete without hanging")
        .unwrap();
        assert_eq!(code, 0);

        let events: Vec<AgentEvent> = emitted
            .lock()
            .unwrap()
            .iter()
            .filter_map(|line| better_protocol::decode_event(line).ok().map(|e| e.event))
            .collect();
        assert!(
            events.iter().any(|e| matches!(e, AgentEvent::SessionReady { .. })),
            "must emit SessionReady"
        );
        assert!(
            events.iter().any(|e| matches!(e, AgentEvent::GoalUpdated { .. })),
            "ClientCommand::Goal must emit GoalUpdated over stdio-protocol"
        );
        assert!(
            events.iter().any(|e| matches!(e, AgentEvent::Notice { level, .. } if level == "loop")),
            "ClientCommand::Loop list must emit loop Notice over stdio-protocol"
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::SessionStateSnapshot { .. })),
            "ClientCommand::QuerySessionState must emit SessionStateSnapshot over stdio-protocol"
        );

        spawned.team_runtime.shutdown(Duration::from_secs(2)).await;
    }
}
