use anyhow::Result;
use async_trait::async_trait;
use better_core::tools::{AgentIdentity, CostBudget, ToolExecContext, usd_to_micro};
use better_core::{AgentEngine, EnvCredentialResolver, EventBus, SessionConfig};
use better_harness::{HarnessTree, SurfaceSpec};
use better_protocol::{AgentEvent, ImageAttachment, RunStatus};
use better_providers::{
    Provider, ProviderError, ProviderKind, ProviderRequest, ProviderResponse, StreamSink,
    ToolCallRequest, Usage,
};
use better_session::SecretRedactor;
use better_team::{
    AgentMode, AgentState, DEFAULT_MAX_DEPTH, IpcDelivery, IsolationMode, LEADER_AGENT_NAME,
    MailboxKind, ManageAction, SpawnRequest, TaskStatus, TeamRuntime, TeamRuntimeConfig,
    build_team_tools,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::tempdir;
use tokio::sync::Barrier;
use tokio_util::sync::CancellationToken;

type HandlerFn = Box<
    dyn Fn(&ProviderRequest<'_>) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<ProviderResponse, ProviderError>> + Send>>
        + Send
        + Sync,
>;

struct RoutingProvider {
    handler: HandlerFn,
}

impl RoutingProvider {
    fn new<F, Fut>(f: F) -> Arc<Self>
    where
        F: Fn(String, Vec<String>, usize) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<ProviderResponse, ProviderError>> + Send + 'static,
    {
        let f = Arc::new(f);
        Arc::new(Self {
            handler: Box::new(move |req: &ProviderRequest<'_>| {
                let f = Arc::clone(&f);
                let sid = req.session_id.to_string();
                let tool_names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
                let item_count = req.items.len();
                Box::pin(async move { f(sid, tool_names, item_count).await })
            }),
        })
    }
}

#[async_trait]
impl Provider for RoutingProvider {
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
        (self.handler)(&req).await
    }
}

fn text_response(text: &str) -> Result<ProviderResponse, ProviderError> {
    Ok(ProviderResponse {
        model: "deepseek-chat".into(),
        status: "completed".into(),
        new_items: vec![json!({ "role": "assistant", "content": text })],
        tool_calls: vec![],
        reply_text: text.into(),
        usage: Usage {
            input_tokens: 10,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 5,
            reasoning_tokens: 0,
        },
        refusal: None,
        incomplete_reason: None,
        cache_points: vec![],
        sent_item_count: 1,
        raw_request_body: json!({}),
        raw_request_key: "messages",
    })
}

fn tool_response(calls: Vec<(&str, &str, Value)>) -> Result<ProviderResponse, ProviderError> {
    let tc_json: Vec<Value> = calls
        .iter()
        .map(|(id, name, args)| {
            json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args.to_string(),
                }
            })
        })
        .collect();
    let tool_calls: Vec<ToolCallRequest> = calls
        .into_iter()
        .map(|(id, name, args)| ToolCallRequest {
            call_id: id.into(),
            name: name.into(),
            arguments_json: args.to_string(),
            invalid_reason: None,
        })
        .collect();
    Ok(ProviderResponse {
        model: "deepseek-chat".into(),
        status: "completed".into(),
        new_items: vec![json!({
            "role": "assistant",
            "content": null,
            "tool_calls": tc_json,
        })],
        tool_calls,
        reply_text: String::new(),
        usage: Usage {
            input_tokens: 10,
            cached_tokens: 0,
            cache_write_tokens: 0,
            output_tokens: 5,
            reasoning_tokens: 0,
        },
        refusal: None,
        incomplete_reason: None,
        cache_points: vec![],
        sent_item_count: 1,
        raw_request_body: json!({}),
        raw_request_key: "messages",
    })
}

fn init_git_repo(dir: &Path) {
    let run = |args: &[&str]| {
        let out = Command::new("git")
            .args(args)
            .current_dir(dir)
            .output()
            .expect("git must be installed");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&["init", "-b", "main"]);
    run(&["config", "user.name", "Better Test"]);
    run(&["config", "user.email", "test@better.local"]);
    fs::write(dir.join("README.md"), "hello\n").unwrap();
    run(&["add", "README.md"]);
    run(&["commit", "-m", "initial"]);
}

fn make_runtime(
    dir: &Path,
    workdir: &Path,
    provider: Arc<dyn Provider>,
    harness_tree: Option<HarnessTree>,
    shared_budget: Option<Arc<CostBudget>>,
    redactor: SecretRedactor,
) -> (Arc<TeamRuntime>, SessionConfig, PathBuf, EventBus) {
    let better_home = dir.join("better-home");
    let parent_sess = dir.join("parent-session");
    fs::create_dir_all(&better_home).unwrap();
    fs::create_dir_all(&parent_sess).unwrap();

    let cfg = SessionConfig {
        workdir: workdir.to_path_buf(),
        better_home_override: Some(better_home.clone()),
        ..SessionConfig::default()
    };
    let bus = EventBus::new("sess-lead", 128);
    let factory_provider = Arc::clone(&provider);
    let rt = TeamRuntime::new(TeamRuntimeConfig {
        session_id: "sess-lead".into(),
        team_name: "alpha".into(),
        task_scope: "alpha".into(),
        better_home,
        parent_workdir: workdir.to_path_buf(),
        parent_session_dir: parent_sess.clone(),
        parent_cfg: cfg.clone(),
        parent_harness_tree: harness_tree,
        parent_harness_snapshot_dir: None,
        provider_factory: Arc::new(move |_| Arc::clone(&factory_provider)),
        credentials: Arc::new(EnvCredentialResolver),
        parent_bus: bus.clone(),
        shared_budget,
        redactor,
        max_depth: DEFAULT_MAX_DEPTH,
        ipc_delivery: None,
    })
    .unwrap();
    (rt, cfg, parent_sess, bus)
}

#[tokio::test]
async fn parallel_sync_subagents_execute_concurrently_and_emit_events() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let barrier = Arc::new(Barrier::new(2));
    let parent_turns = Arc::new(Mutex::new(VecDeque::from(vec![
        tool_response(vec![
            (
                "c1",
                "spawn_agent",
                json!({ "name": "worker-a", "prompt": "check A" }),
            ),
            (
                "c2",
                "spawn_agent",
                json!({ "name": "worker-b", "prompt": "check B" }),
            ),
        ]),
        text_response("synthesized both workers"),
    ])));

    let parent_sid_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let b = Arc::clone(&barrier);
    let pt = Arc::clone(&parent_turns);
    let ps = Arc::clone(&parent_sid_slot);
    let provider = RoutingProvider::new(move |sid, tools, _items| {
        let b = Arc::clone(&b);
        let pt = Arc::clone(&pt);
        let ps = Arc::clone(&ps);
        async move {
            let is_parent = ps.lock().unwrap().as_deref() == Some(sid.as_str());
            if is_parent {
                assert!(tools.contains(&"spawn_agent".to_string()));
                assert!(tools.contains(&"manage_agent".to_string()));
                assert!(tools.contains(&"send_message".to_string()));
                assert!(tools.contains(&"task_board".to_string()));
                pt.lock().unwrap().pop_front().unwrap()
            } else {
                // Subagents at depth 1 must NOT see spawn_agent or manage_agent.
                assert!(!tools.contains(&"spawn_agent".to_string()));
                assert!(!tools.contains(&"manage_agent".to_string()));
                assert!(tools.contains(&"send_message".to_string()));
                assert!(tools.contains(&"task_board".to_string()));
                // Both subagents must reach the barrier concurrently!
                tokio::time::timeout(Duration::from_secs(3), b.wait())
                    .await
                    .expect("parallel subagent barrier timed out");
                text_response(&format!("result from {sid}"))
            }
        }
    });

    let (rt, cfg, parent_sess, bus) = make_runtime(
        dir.path(),
        &workdir,
        provider.clone(),
        None,
        None,
        SecretRedactor::default(),
    );
    let mut rx = bus.subscribe();

    let mut engine =
        AgentEngine::open_with_shared_provider(parent_sess, cfg, None, None, Some(provider))
            .unwrap()
            .with_tools(build_team_tools(Arc::clone(&rt), 0, DEFAULT_MAX_DEPTH));
    *parent_sid_slot.lock().unwrap() = Some(engine.meta.session_id.clone());

    let (status, summary) = engine
        .submit("fan out".into(), vec![], CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(status, RunStatus::Done);
    assert_eq!(summary, "synthesized both workers");

    let list = rt.list_agents().await;
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].agent_id, "worker-a");
    assert_eq!(list[0].state, AgentState::Finished);
    assert_eq!(list[1].agent_id, "worker-b");
    assert_eq!(list[1].state, AgentState::Finished);

    // Confirm SubagentSpawned and SubagentFinished events fired for both workers.
    let mut spawned = 0;
    let mut finished = 0;
    while let Ok(env) = rx.try_recv() {
        match env.event {
            AgentEvent::SubagentSpawned { .. } => spawned += 1,
            AgentEvent::SubagentFinished { .. } => finished += 1,
            _ => {}
        }
    }
    assert_eq!(spawned, 2);
    assert_eq!(finished, 2);

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn background_subagent_wait_secret_redaction_and_auto_resume() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let calls = Arc::new(Mutex::new(VecDeque::from(vec![
        text_response("first pass found token sk-secret-1234567890abcdef"),
        text_response("resumed pass confirmed fix"),
    ])));
    let calls_ref = Arc::clone(&calls);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let c = Arc::clone(&calls_ref);
        async move { c.lock().unwrap().pop_front().unwrap() }
    });

    let redactor =
        SecretRedactor::from_auth_and_env(None, &["sk-secret-1234567890abcdef".to_string()]);
    let (rt, _cfg, _parent_sess, _bus) =
        make_runtime(dir.path(), &workdir, provider, None, None, redactor);
    let lead = AgentIdentity::root("sess-lead");

    let outcome = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("bg-worker".into()),
                prompt: "initial work".into(),
                background: Some(true),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(outcome.mode, AgentMode::Background);
    assert_eq!(outcome.agent_id, "bg-worker");

    let waited_json = rt
        .manage_agent(
            ManageAction::Wait {
                agent_id: "bg-worker".into(),
                timeout_s: 10,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(waited_json.contains("\"finished\""));
    assert!(
        !waited_json.contains("sk-secret-1234567890abcdef"),
        "secret must be redacted from subagent summary: {waited_json}"
    );

    // Leader mailbox should have received the redacted completion notification.
    let lead_msgs = rt.mailbox().take_unread(LEADER_AGENT_NAME).await.unwrap();
    assert_eq!(lead_msgs.len(), 1);
    assert_eq!(lead_msgs[0].from, "bg-worker");

    // Auto-resume finished one-shot agent via send_message!
    let msg_out = rt
        .send_message(
            LEADER_AGENT_NAME,
            "bg-worker",
            MailboxKind::Text {
                text: "please verify edge case".into(),
                summary: None,
            },
        )
        .await
        .unwrap();
    assert!(msg_out.contains("resumed finished agent `bg-worker`"));

    let resumed_json = rt
        .manage_agent(
            ManageAction::Wait {
                agent_id: "bg-worker".into(),
                timeout_s: 10,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(resumed_json.contains("resumed pass confirmed fix"));

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn persistent_teammate_auto_claims_dag_tasks_and_honors_graceful_shutdown() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let responses = Arc::new(Mutex::new(VecDeque::from(vec![
        // Initial prompt turn: teammate finishes setup.
        text_response("ready for tasks"),
        // Task #1 claimed automatically: teammate marks task #1 completed.
        tool_response(vec![(
            "t1_done",
            "task_board",
            json!({ "action": "update", "task_id": 1, "status": "completed", "result": "step 1 ok" }),
        )]),
        text_response("completed task 1"),
        // Task #2 unblocked and claimed automatically: teammate marks task #2 completed.
        tool_response(vec![(
            "t2_done",
            "task_board",
            json!({ "action": "update", "task_id": 2, "status": "completed", "result": "step 2 ok" }),
        )]),
        text_response("completed task 2"),
    ])));

    let resp_ref = Arc::clone(&responses);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let r = Arc::clone(&resp_ref);
        async move {
            r.lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| text_response("idle ack"))
        }
    });

    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider,
        None,
        None,
        SecretRedactor::default(),
    );

    // Create a 2-step DAG: task #2 blocked by task #1.
    let t1 = rt.task_board().create_task("Step 1", "do first", &[]).await.unwrap();
    let t2 = rt
        .task_board()
        .create_task("Step 2", "do second", &[t1.id])
        .await
        .unwrap();
    assert_eq!(t1.id, 1);
    assert_eq!(t2.id, 2);

    let lead = AgentIdentity::root("sess-lead");
    let out = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("builder".into()),
                prompt: "initialize".into(),
                persistent: true,
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out.mode, AgentMode::Persistent);

    // Wait for teammate to drain both DAG tasks and settle into Idle.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let tasks = rt.task_board().list_tasks().await.unwrap();
        let all_done = tasks.iter().all(|t| t.status == TaskStatus::Completed);
        let snap = rt.agent_status("builder").await.unwrap();
        if all_done && snap.state == AgentState::Idle {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for persistent teammate to complete DAG tasks: tasks={tasks:?} state={:?}",
            snap.state
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Request graceful shutdown -> teammate must send ShutdownResponse(approve=true) to lead.
    let stop_msg = rt
        .manage_agent(
            ManageAction::Stop {
                agent_id: "builder".into(),
                graceful: true,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(stop_msg.contains("shut down gracefully"), "msg={stop_msg}");

    let snap = rt.agent_status("builder").await.unwrap();
    assert_eq!(snap.state, AgentState::Stopped);

    let lead_inbox = rt.mailbox().list_all(LEADER_AGENT_NAME).await.unwrap();
    assert!(
        lead_inbox.iter().any(|m| matches!(
            m.kind,
            MailboxKind::ShutdownResponse { approve: true, .. }
        )),
        "expected ShutdownResponse(approve=true) in leader inbox, got {lead_inbox:?}"
    );

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn worktree_isolation_persists_dirty_branch_and_cleans_unchanged_worktree() {
    let dir = tempdir().unwrap();
    let repo_dir = dir.path().join("repo");
    fs::create_dir_all(&repo_dir).unwrap();
    init_git_repo(&repo_dir);

    let responses = Arc::new(Mutex::new(VecDeque::from(vec![
        // Clean worker: makes no edits.
        text_response("inspected repo, no changes"),
        // Dirty worker: writes a new file via bash.
        tool_response(vec![(
            "b1",
            "bash",
            json!({ "command": "printf 'patch\\n' > feature.txt", "description": "write feature" }),
        )]),
        text_response("created feature.txt"),
    ])));
    let resp_ref = Arc::clone(&responses);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let r = Arc::clone(&resp_ref);
        async move { r.lock().unwrap().pop_front().unwrap() }
    });

    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &repo_dir,
        provider,
        None,
        None,
        SecretRedactor::default(),
    );
    let lead = AgentIdentity::root("sess-lead");

    // 1. Clean worktree subagent: auto-cleaned.
    let clean = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("clean-wt".into()),
                prompt: "just read".into(),
                isolation: Some(IsolationMode::Worktree),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(clean.status, Some(RunStatus::Done));
    assert!(clean.worktree_branch.is_none());
    assert!(clean.worktree_path.is_none());
    assert!(clean.changed_files.is_empty());

    // 2. Dirty worktree subagent: persisted on a real branch with changed_files reported.
    let dirty = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("dirty-wt".into()),
                prompt: "write feature.txt".into(),
                isolation: Some(IsolationMode::Worktree),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(dirty.status, Some(RunStatus::Done));
    let branch = dirty
        .worktree_branch
        .as_deref()
        .expect("dirty worktree must persist on a git branch");
    assert!(branch.starts_with("better-agent/dirty-wt-"));
    let wt_path = dirty
        .worktree_path
        .as_ref()
        .expect("dirty worktree path must be returned");
    assert!(wt_path.join("feature.txt").is_file());
    assert!(dirty.changed_files.iter().any(|f| f == "feature.txt"));
    // Main repo workdir must remain completely untouched!
    assert!(!repo_dir.join("feature.txt").exists());

    // Clean up persisted worktree directory after test assertions.
    let _ = Command::new("git")
        .args(["worktree", "remove", "--force"])
        .arg(wt_path)
        .current_dir(&repo_dir)
        .output();
    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn enforces_depth_guard_profile_disallowed_tools_shared_budget_and_ipc_hook() {
    struct MockIpc;
    #[async_trait]
    impl IpcDelivery for MockIpc {
        async fn send_to_session(
            &self,
            target_session: &str,
            from_session: &str,
            text: &str,
        ) -> Result<String> {
            Ok(format!("ipc_ok:{from_session}->{target_session}:{text}"))
        }
    }

    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let mut tree = HarnessTree::default_builtin();
    tree.insert(
        "sub_agents/readonly/AGENT.md",
        "---\nname: readonly\ndescription: Read-only auditor\ndisallowed_tools:\n  - bash\n---\nNever execute shell commands.\n",
    )
    .unwrap();
    let _ = SurfaceSpec::default();

    let saw_bash = Arc::new(Mutex::new(false));
    let saw_bash_ref = Arc::clone(&saw_bash);
    let provider = RoutingProvider::new(move |_sid, tools, _items| {
        let sb = Arc::clone(&saw_bash_ref);
        async move {
            if tools.iter().any(|t| t == "bash") {
                *sb.lock().unwrap() = true;
            }
            text_response("audited without bash")
        }
    });

    let root_cancel = CancellationToken::new();
    let budget = CostBudget::new(0.01, &root_cancel);
    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider,
        Some(tree),
        Some(Arc::clone(&budget)),
        SecretRedactor::default(),
    );
    rt.set_ipc_delivery(Arc::new(MockIpc));

    // 1. Profile with `disallowed_tools: [bash]` must hide `bash` from child's tool specs.
    let lead = AgentIdentity::root("sess-lead");
    let res = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("auditor".into()),
                prompt: "audit".into(),
                profile: Some("readonly".into()),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(res.status, Some(RunStatus::Done));
    assert!(!*saw_bash.lock().unwrap(), "bash must be excluded for readonly profile");

    // 2. Depth guard blocks recursive spawn from depth >= max_depth.
    let child_id = AgentIdentity {
        agent_id: "auditor".into(),
        name: "auditor".into(),
        team: Some("alpha".into()),
        parent_session_id: Some("sess-lead".into()),
        depth: 1,
        is_teammate: false,
    };
    let err = rt
        .spawn_agent(
            SpawnRequest {
                prompt: "nested spawn".into(),
                ..SpawnRequest::default()
            },
            &child_id,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("recursion depth limit"));

    // 3. Shared budget exceeded stops subsequent subagents immediately with StoppedMaxCost.
    budget.record_actual(usd_to_micro(0.02));
    let over = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("over-budget".into()),
                prompt: "should stop".into(),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(over.status, Some(RunStatus::StoppedMaxCost));

    // 4. `send_message` with `ipc:<session_id>` routes through `IpcDelivery` trait.
    let ipc_reply = rt
        .send_message(
            LEADER_AGENT_NAME,
            "ipc:peer-42",
            MailboxKind::Text {
                text: "hello peer".into(),
                summary: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(ipc_reply, "ipc_ok:sess-lead->peer-42:hello peer");

    // 5. Verify ToolExecContext compiles cleanly when calling tools directly.
    let tools = build_team_tools(Arc::clone(&rt), 0, DEFAULT_MAX_DEPTH);
    let list_out = tools
        .iter()
        .find(|t| t.name() == "manage_agent")
        .unwrap()
        .execute(
            &ToolExecContext {
                turn: 1,
                call_id: "c99".into(),
                workdir: workdir.clone(),
                session_dir: dir.path().join("parent-session"),
                identity: Arc::new(lead),
            },
            json!({ "action": "list" }),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!list_out.is_error);
    assert!(list_out.output.contains("auditor"));

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn idle_teammate_wakes_on_post_idle_cross_process_task_board_write() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let responses = Arc::new(Mutex::new(VecDeque::from(vec![
        text_response("initial ready"),
        tool_response(vec![(
            "done1",
            "task_board",
            json!({ "action": "update", "task_id": 1, "status": "completed", "result": "handled external task" }),
        )]),
        text_response("finished external task"),
    ])));
    let resp_ref = Arc::clone(&responses);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let r = Arc::clone(&resp_ref);
        async move {
            r.lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| text_response("ack"))
        }
    });

    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider,
        None,
        None,
        SecretRedactor::default(),
    );
    let lead = AgentIdentity::root("sess-lead");
    rt.spawn_agent(
        SpawnRequest {
            name: Some("sleeper".into()),
            prompt: "start".into(),
            persistent: true,
            ..SpawnRequest::default()
        },
        &lead,
        CancellationToken::new(),
    )
    .await
    .unwrap();

    // Wait until teammate settles into Idle with an empty task board.
    let idle_snap = rt
        .manage_agent(
            ManageAction::Wait {
                agent_id: "sleeper".into(),
                timeout_s: 5,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(idle_snap.contains("\"idle\""), "snap={idle_snap}");

    // Simulate a separate OS process writing directly to `board.json` WITHOUT firing in-process `Notify`.
    let external_board =
        better_team::TaskBoard::open(&dir.path().join("better-home"), "alpha").unwrap();
    external_board
        .create_task("Cross-process task", "do it", &[])
        .await
        .unwrap();

    // Teammate must wake on fallback poll and complete Task #1.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(6);
    loop {
        if let Some(t) = rt.task_board().get_task(1).await.unwrap()
            && t.status == TaskStatus::Completed
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "idle persistent teammate never woke for cross-process task board write"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn concurrent_same_name_spawn_preserves_winner_task_and_enforces_profile_max_turns() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let mut tree = HarnessTree::default_builtin();
    tree.insert(
        "sub_agents/one-turn/AGENT.md",
        "---\nname: one-turn\ndescription: Single turn profile\nmax_turns: 1\n---\nStop after 1 turn.\n",
    )
    .unwrap();

    let provider = RoutingProvider::new(move |_sid, _tools, _items| async move {
        // Always emit a tool call so Turn 2 would be needed if max_turns were not enforced.
        tool_response(vec![(
            "l1",
            "task_board",
            json!({ "action": "list" }),
        )])
    });

    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider,
        Some(tree),
        None,
        SecretRedactor::default(),
    );
    let task = rt
        .task_board()
        .create_task("Exclusive work", "only one winner", &[])
        .await
        .unwrap();
    let lead = AgentIdentity::root("sess-lead");

    // Race two concurrent spawns requesting the same name and claiming task #1.
    let (r1, r2) = tokio::join!(
        rt.spawn_agent(
            SpawnRequest {
                name: Some("dup-worker".into()),
                prompt: "work".into(),
                profile: Some("one-turn".into()),
                background: Some(true),
                task_id: Some(task.id),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        ),
        rt.spawn_agent(
            SpawnRequest {
                name: Some("dup-worker".into()),
                prompt: "work".into(),
                profile: Some("one-turn".into()),
                background: Some(true),
                task_id: Some(task.id),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        ),
    );
    assert!(
        r1.is_ok() ^ r2.is_ok(),
        "exactly one concurrent duplicate-name spawn must win: r1={r1:?} r2={r2:?}"
    );

    let waited = rt
        .manage_agent(
            ManageAction::Wait {
                agent_id: "dup-worker".into(),
                timeout_s: 10,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(
        waited.contains("stopped_max_turns") || waited.contains("StoppedMaxTurns"),
        "profile max_turns: 1 must stop worker at turn 1: {waited}"
    );

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn worktree_auto_resume_recreates_cleaned_workspace_and_persists_resumed_edits() {
    let dir = tempdir().unwrap();
    let repo_dir = dir.path().join("repo");
    fs::create_dir_all(&repo_dir).unwrap();
    init_git_repo(&repo_dir);

    let responses = Arc::new(Mutex::new(VecDeque::from(vec![
        // Initial sync run: clean (no edits) -> worktree is auto-cleaned.
        text_response("clean inspection"),
        // Resumed background run: writes resumed.txt -> fresh worktree created and persisted!
        tool_response(vec![(
            "b2",
            "bash",
            json!({ "command": "printf 'resumed\\n' > resumed.txt", "description": "create resumed.txt" }),
        )]),
        text_response("wrote resumed.txt"),
    ])));
    let resp_ref = Arc::clone(&responses);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let r = Arc::clone(&resp_ref);
        async move { r.lock().unwrap().pop_front().unwrap() }
    });

    let (rt, _cfg, _parent_sess, _bus) = make_runtime(
        dir.path(),
        &repo_dir,
        provider,
        None,
        None,
        SecretRedactor::default(),
    );
    let lead = AgentIdentity::root("sess-lead");

    let first = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("wt-resume".into()),
                prompt: "inspect only".into(),
                isolation: Some(IsolationMode::Worktree),
                ..SpawnRequest::default()
            },
            &lead,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(first.worktree_branch.is_none());

    rt.send_message(
        LEADER_AGENT_NAME,
        "wt-resume",
        MailboxKind::Text {
            text: "now create resumed.txt".into(),
            summary: None,
        },
    )
    .await
    .unwrap();

    let waited = rt
        .manage_agent(
            ManageAction::Wait {
                agent_id: "wt-resume".into(),
                timeout_s: 10,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(waited.contains("wrote resumed.txt"), "waited={waited}");
    let snap = rt.agent_status("wt-resume").await.unwrap();
    assert!(
        snap.worktree_branch
            .as_deref()
            .is_some_and(|b| b.starts_with("better-agent/wt-resume-")),
        "resumed dirty worktree must persist on branch: {snap:?}"
    );
    assert!(snap.changed_files.iter().any(|f| f == "resumed.txt"));
    if let Some(wt_path) = snap.worktree_path {
        assert!(wt_path.join("resumed.txt").is_file());
        let _ = Command::new("git")
            .args(["worktree", "remove", "--force"])
            .arg(&wt_path)
            .current_dir(&repo_dir)
            .output();
    }
    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn security_blocks_peer_shutdown_owner_spoofing_and_supports_single_turn_dag_creation() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    // 1. Single-turn dependent DAG creation must run serially in order without racing.
    let parent_responses = Arc::new(Mutex::new(VecDeque::from(vec![
        tool_response(vec![
            (
                "d1",
                "task_board",
                json!({ "action": "create", "subject": "Base task" }),
            ),
            (
                "d2",
                "task_board",
                json!({ "action": "create", "subject": "Dependent task", "blocked_by": [1] }),
            ),
        ]),
        text_response("dag created"),
    ])));
    let pr = Arc::clone(&parent_responses);
    let provider = RoutingProvider::new(move |_sid, _tools, _items| {
        let pr = Arc::clone(&pr);
        async move { pr.lock().unwrap().pop_front().unwrap() }
    });

    let (rt, cfg, parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider.clone(),
        None,
        None,
        SecretRedactor::default(),
    );

    let mut engine =
        AgentEngine::open_with_shared_provider(parent_sess.clone(), cfg, None, None, Some(provider))
            .unwrap()
            .with_tools(build_team_tools(Arc::clone(&rt), 0, DEFAULT_MAX_DEPTH));
    let (status, summary) = engine
        .submit("create dag".into(), vec![], CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(status, RunStatus::Done);
    assert_eq!(summary, "dag created");
    let t2 = rt.task_board().get_task(2).await.unwrap().unwrap();
    assert!(t2.blocked_by.contains(&1));

    // 2. Depth-1 worker cannot send `shutdown_request` or spoof `owner` on `task_board`.
    let worker_tools = build_team_tools(Arc::clone(&rt), 1, DEFAULT_MAX_DEPTH);
    let worker_ctx = ToolExecContext {
        turn: 1,
        call_id: "w-call".into(),
        workdir: workdir.clone(),
        session_dir: parent_sess,
        identity: Arc::new(AgentIdentity {
            agent_id: "worker-1".into(),
            name: "worker-1".into(),
            team: Some("alpha".into()),
            parent_session_id: Some("sess-lead".into()),
            depth: 1,
            is_teammate: false,
        }),
    };

    let send_tool = worker_tools
        .iter()
        .find(|t| t.name() == "send_message")
        .unwrap();
    let shutdown_err = send_tool
        .execute(
            &worker_ctx,
            json!({ "to": "builder", "kind": "shutdown_request", "content": "die" }),
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(shutdown_err.to_string().contains("root leader"));

    let board_tool = worker_tools
        .iter()
        .find(|t| t.name() == "task_board")
        .unwrap();
    let spoof_err = board_tool
        .execute(
            &worker_ctx,
            json!({ "action": "claim", "task_id": 1, "owner": "lead" }),
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(spoof_err.to_string().contains("cannot claim task #1"));

    // 3. CostBudget parent_cancel must NOT set is_exceeded() and unpriced Turn-1 max_cost_usd fails closed.
    let parent_cancel = CancellationToken::new();
    let budget = CostBudget::new(1.0, &parent_cancel);
    parent_cancel.cancel();
    assert!(
        !budget.is_exceeded(),
        "parent cancellation must never be conflated with cost exhaustion"
    );

    let unpriced_cfg = SessionConfig {
        workdir: workdir.clone(),
        model: "custom-unpriced-model-xyz".into(),
        max_cost_usd: Some(0.25),
        better_home_override: Some(dir.path().join("better-home")),
        ..SessionConfig::default()
    };
    let mut unpriced_engine = AgentEngine::open_with_shared_provider(
        dir.path().join("unpriced-solo"),
        unpriced_cfg,
        None,
        None,
        Some(RoutingProvider::new(|_, _, _| async {
            panic!("unpriced model with max_cost_usd must fail closed before Turn 1 HTTP call");
        })),
    )
    .unwrap();
    let (st_unpriced, msg_unpriced) = unpriced_engine
        .submit("hello".into(), vec![], CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(st_unpriced, RunStatus::StoppedMaxCost);
    assert!(msg_unpriced.contains("unpriced model"), "msg={msg_unpriced}");

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn main_agent_coordinates_multiple_teammates_over_shared_dag_and_peer_mailbox() {
    struct SquadProvider {
        parent_sid: Mutex<Option<String>>,
        parent_turns: Mutex<VecDeque<Result<ProviderResponse, ProviderError>>>,
        peer_messages_seen: Mutex<Vec<(String, String)>>,
    }

    #[async_trait]
    impl Provider for SquadProvider {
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
            if is_parent {
                return self
                    .parent_turns
                    .lock()
                    .unwrap()
                    .pop_front()
                    .unwrap_or_else(|| text_response("lead done"));
            }

            // Identify teammate from its injected Agent Identity system prompt.
            let me = if req.system_prompt.contains("agent_id: `alice`") {
                "alice"
            } else {
                "bob"
            };
            let peer = if me == "alice" { "bob" } else { "alice" };

            let last_role = req
                .items
                .last()
                .and_then(|v| v.get("role"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if last_role == "tool" {
                return text_response(&format!("{me} finished tool step"));
            }

            let last_user = req
                .items
                .iter()
                .rev()
                .find(|v| v.get("role").and_then(Value::as_str) == Some("user"))
                .and_then(|v| v.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");

            if last_user.contains("<teammate-message") {
                self.peer_messages_seen
                    .lock()
                    .unwrap()
                    .push((me.to_string(), last_user.to_string()));
                return text_response(&format!("{me} acknowledged peer message"));
            }

            if last_user.contains("claimed Task #1") {
                // Brief pause so both teammates hold Tasks #1 and #2 simultaneously.
                tokio::time::sleep(Duration::from_millis(40)).await;
                return tool_response(vec![
                    (
                        "s1",
                        "send_message",
                        json!({ "to": peer, "content": format!("{me} completed task 1 findings") }),
                    ),
                    (
                        "u1",
                        "task_board",
                        json!({ "action": "update", "task_id": 1, "status": "completed", "result": format!("done by {me}") }),
                    ),
                ]);
            }
            if last_user.contains("claimed Task #2") {
                tokio::time::sleep(Duration::from_millis(40)).await;
                return tool_response(vec![
                    (
                        "s2",
                        "send_message",
                        json!({ "to": peer, "content": format!("{me} completed task 2 findings") }),
                    ),
                    (
                        "u2",
                        "task_board",
                        json!({ "action": "update", "task_id": 2, "status": "completed", "result": format!("done by {me}") }),
                    ),
                ]);
            }
            if last_user.contains("claimed Task #3") {
                return tool_response(vec![
                    (
                        "u3",
                        "task_board",
                        json!({ "action": "update", "task_id": 3, "status": "completed", "result": format!("integrated by {me}") }),
                    ),
                    (
                        "s3",
                        "send_message",
                        json!({ "to": "lead", "content": format!("Task #3 integrated by {me}") }),
                    ),
                ]);
            }

            text_response(&format!("{me} standing by"))
        }
    }

    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let provider = Arc::new(SquadProvider {
        parent_sid: Mutex::new(None),
        parent_turns: Mutex::new(VecDeque::from(vec![
            // Turn 1: main agent creates a 3-task diamond DAG (Task #3 blocked by #1 and #2).
            tool_response(vec![
                (
                    "c1",
                    "task_board",
                    json!({ "action": "create", "subject": "Analyze API" }),
                ),
                (
                    "c2",
                    "task_board",
                    json!({ "action": "create", "subject": "Analyze DB" }),
                ),
                (
                    "c3",
                    "task_board",
                    json!({ "action": "create", "subject": "Integrate findings", "blocked_by": [1, 2] }),
                ),
            ]),
            // Turn 2: main agent spawns 2 persistent teammates in parallel in the same turn.
            tool_response(vec![
                (
                    "sp1",
                    "spawn_agent",
                    json!({ "name": "alice", "prompt": "join squad", "persistent": true }),
                ),
                (
                    "sp2",
                    "spawn_agent",
                    json!({ "name": "bob", "prompt": "join squad", "persistent": true }),
                ),
            ]),
            text_response("squad deployed"),
        ])),
        peer_messages_seen: Mutex::new(Vec::new()),
    });

    let (rt, cfg, parent_sess, _bus) = make_runtime(
        dir.path(),
        &workdir,
        provider.clone(),
        None,
        None,
        SecretRedactor::default(),
    );

    let mut engine = AgentEngine::open_with_shared_provider(
        parent_sess,
        cfg,
        None,
        None,
        Some(provider.clone()),
    )
    .unwrap()
    .with_tools(build_team_tools(Arc::clone(&rt), 0, DEFAULT_MAX_DEPTH));
    *provider.parent_sid.lock().unwrap() = Some(engine.meta.session_id.clone());

    let (status, summary) = engine
        .submit("coordinate squad".into(), vec![], CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(status, RunStatus::Done);
    assert_eq!(summary, "squad deployed");

    // Wait for both teammates to finish all 3 DAG tasks and process peer messages.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let tasks = rt.task_board().list_tasks().await.unwrap();
        let all_done = tasks.len() == 3 && tasks.iter().all(|t| t.status == TaskStatus::Completed);
        let peer_cnt = provider.peer_messages_seen.lock().unwrap().len();
        let lead_msgs = rt.mailbox().list_all(LEADER_AGENT_NAME).await.unwrap();
        let lead_got_t3 = lead_msgs.iter().any(|m| match &m.kind {
            MailboxKind::Text { text, .. } => text.contains("Task #3 integrated by"),
            _ => false,
        });
        if all_done && peer_cnt >= 2 && lead_got_t3 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for multi-teammate DAG + peer collaboration: tasks={tasks:?}, peer_cnt={peer_cnt}, lead_got_t3={lead_got_t3}"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // Verify Tasks #1 and #2 were claimed by distinct teammates (no double-claim).
    let t1 = rt.task_board().get_task(1).await.unwrap().unwrap();
    let t2 = rt.task_board().get_task(2).await.unwrap().unwrap();
    let t3 = rt.task_board().get_task(3).await.unwrap().unwrap();
    assert_eq!(t1.status, TaskStatus::Completed);
    assert_eq!(t2.status, TaskStatus::Completed);
    assert_eq!(t3.status, TaskStatus::Completed);
    assert_ne!(
        t1.owner, t2.owner,
        "alice and bob should claim distinct parallel tasks: t1={t1:?} t2={t2:?}"
    );

    // Gracefully stop both teammates and confirm ShutdownResponse(approve=true) from each.
    for mate in ["alice", "bob"] {
        let stop_out = rt
            .manage_agent(
                ManageAction::Stop {
                    agent_id: mate.into(),
                    graceful: true,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(stop_out.contains("shut down gracefully"), "mate={mate} out={stop_out}");
    }

    let lead_inbox = rt.mailbox().list_all(LEADER_AGENT_NAME).await.unwrap();
    let approvals = lead_inbox
        .iter()
        .filter(|m| matches!(m.kind, MailboxKind::ShutdownResponse { approve: true, .. }))
        .count();
    assert_eq!(approvals, 2, "both teammates must approve graceful shutdown");

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn cross_provider_subagent_mixing_credentials_and_parent_sync() {
    use better_core::CredentialResolver;
    use secrecy::{ExposeSecret, SecretString};
    use std::collections::HashMap;

    struct MapCreds(HashMap<String, String>);
    impl CredentialResolver for MapCreds {
        fn resolve(&self, env_name: &str) -> Option<SecretString> {
            self.0
                .get(env_name)
                .map(|v| SecretString::from(v.clone()))
        }
    }

    type SeenCalls = Arc<Mutex<Vec<(ProviderKind, String, String, Option<String>)>>>;

    struct InspectProvider {
        kind: ProviderKind,
        seen: SeenCalls,
    }

    #[async_trait]
    impl Provider for InspectProvider {
        fn kind(&self) -> ProviderKind {
            self.kind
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
            self.seen.lock().unwrap().push((
                self.kind,
                req.api_base.to_string(),
                req.model.to_string(),
                req.api_key.map(|k| k.expose_secret().to_string()),
            ));
            text_response(&format!("ok:{}:{}", self.kind.as_str(), req.model))
        }
    }

    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let workdir = tmp.path().join("work");
    let parent_sess = tmp.path().join("sess-lead");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&parent_sess).unwrap();

    let mut harness_tree = HarnessTree::default_builtin();
    harness_tree
        .insert(
            "sub_agents/claude-reviewer/AGENT.md",
            "---\nname: claude-reviewer\ndescription: Cross-provider reviewer\nprovider: anthropic\nmodel: claude-opus-4-6\n---\nReview strictly.\n",
        )
        .unwrap();

    let mut cred_map = HashMap::new();
    cred_map.insert("DEEPSEEK_API_KEY".into(), "sk-ds-parent-11111111".into());
    cred_map.insert("ANTHROPIC_API_KEY".into(), "sk-ant-child-22222222".into());
    cred_map.insert("OPENAI_API_KEY".into(), "sk-oai-child-33333333".into());
    let creds = Arc::new(MapCreds(cred_map));

    let seen: SeenCalls = Arc::new(Mutex::new(Vec::new()));
    let seen_factory = Arc::clone(&seen);
    let factory: better_providers::SharedProviderFactory = Arc::new(move |kind: ProviderKind| {
        Arc::new(InspectProvider {
            kind,
            seen: Arc::clone(&seen_factory),
        })
    });

    let parent_cfg = SessionConfig {
        model: "deepseek-flash".into(),
        provider: ProviderKind::OpenAiChat,
        api_base: "https://api.deepseek.com/v1".into(),
        api_key_env: "DEEPSEEK_API_KEY".into(),
        workdir: workdir.clone(),
        better_home_override: Some(home.clone()),
        ..SessionConfig::default()
    };

    let rt = TeamRuntime::new(TeamRuntimeConfig {
        session_id: "lead-cross".into(),
        team_name: "cross-team".into(),
        task_scope: "cross-team".into(),
        better_home: home,
        parent_workdir: workdir,
        parent_session_dir: parent_sess,
        parent_cfg,
        parent_harness_tree: Some(harness_tree),
        parent_harness_snapshot_dir: None,
        provider_factory: factory,
        credentials: creds,
        parent_bus: EventBus::new("lead-cross", 64),
        shared_budget: None,
        redactor: SecretRedactor::default(),
        max_depth: DEFAULT_MAX_DEPTH,
        ipc_delivery: None,
    })
    .unwrap();

    // Configured preset detection exposes only preset IDs whose keys are present.
    let presets = rt.configured_provider_presets();
    assert!(presets.contains(&"deepseek"));
    assert!(presets.contains(&"anthropic"));
    assert!(presets.contains(&"openai"));
    assert!(!presets.contains(&"gemini"));

    let root = AgentIdentity::root("lead-cross");

    // 1. Explicit cross-provider override: parent DeepSeek -> child Anthropic claude-sonnet-4-6.
    let out_ant = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("ant-worker".into()),
                prompt: "review auth".into(),
                provider: Some("anthropic".into()),
                model: Some("claude-sonnet-4-6".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_ant.provider, "anthropic");
    assert_eq!(out_ant.model, "claude-sonnet-4-6");
    assert_eq!(out_ant.status, Some(RunStatus::Done));

    // 2. Provider preset without explicit model uses preset default (`gpt-4.1-mini`).
    let out_oai = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("oai-worker".into()),
                prompt: "check tests".into(),
                provider: Some("openai".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_oai.provider, "openai-responses");
    assert_eq!(out_oai.model, "gpt-4.1-mini");

    // 3. Profile AGENT.md pinning `provider: anthropic` + `model: claude-opus-4-6`.
    let out_prof = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("prof-worker".into()),
                prompt: "audit".into(),
                profile: Some("claude-reviewer".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_prof.provider, "anthropic");
    assert_eq!(out_prof.model, "claude-opus-4-6");

    // 4. Missing API key fails closed with actionable hint.
    let err_missing = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("gem-worker".into()),
                prompt: "test".into(),
                provider: Some("gemini".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(
        err_missing.to_string().contains("better login gemini"),
        "err={err_missing}"
    );

    // 5. Unknown provider fails closed (prevents arbitrary SSRF/api_base injection).
    let err_unknown = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("bad-worker".into()),
                prompt: "test".into(),
                provider: Some("https://evil.example".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap_err();
    assert!(
        err_unknown.to_string().contains("unknown subagent provider"),
        "err={err_unknown}"
    );

    // 6. Parent model switch syncs into TeamRuntime so subsequent default subagents inherit it.
    rt.sync_parent_model("deepseek-reasoner", None, None, None);
    let out_def = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("def-worker".into()),
                prompt: "default model check".into(),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_def.provider, "openai-chat");
    assert_eq!(out_def.model, "deepseek-reasoner");

    // Verify wire-level provider kinds, official endpoints, models, and isolated per-provider keys!
    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 4);
    assert_eq!(
        recorded[0],
        (
            ProviderKind::Anthropic,
            "https://api.anthropic.com".into(),
            "claude-sonnet-4-6".into(),
            Some("sk-ant-child-22222222".into()),
        )
    );
    assert_eq!(
        recorded[1],
        (
            ProviderKind::OpenAiResponses,
            "https://api.openai.com/v1".into(),
            "gpt-4.1-mini".into(),
            Some("sk-oai-child-33333333".into()),
        )
    );
    assert_eq!(
        recorded[2],
        (
            ProviderKind::Anthropic,
            "https://api.anthropic.com".into(),
            "claude-opus-4-6".into(),
            Some("sk-ant-child-22222222".into()),
        )
    );
    assert_eq!(
        recorded[3],
        (
            ProviderKind::OpenAiChat,
            "https://api.deepseek.com/v1".into(),
            "deepseek-reasoner".into(),
            Some("sk-ds-parent-11111111".into()),
        )
    );

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn cross_provider_edge_cases_and_dynamic_secret_redaction() {
    use better_core::CredentialResolver;
    use secrecy::{ExposeSecret, SecretString};
    use std::collections::HashMap;

    struct MapCreds(HashMap<String, String>);
    impl CredentialResolver for MapCreds {
        fn resolve(&self, env_name: &str) -> Option<SecretString> {
            self.0
                .get(env_name)
                .map(|v| SecretString::from(v.clone()))
        }
    }

    type SeenExtra = Arc<
        Mutex<
            Vec<(
                ProviderKind,
                String,
                String,
                Option<String>,
                Option<String>,
                Option<HashMap<String, Value>>,
            )>,
        >,
    >;

    struct EchoSecretProvider {
        kind: ProviderKind,
        seen: SeenExtra,
        echo_key: bool,
    }

    #[async_trait]
    impl Provider for EchoSecretProvider {
        fn kind(&self) -> ProviderKind {
            self.kind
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
            let key_str = req.api_key.map(|k| k.expose_secret().to_string());
            self.seen.lock().unwrap().push((
                self.kind,
                req.api_base.to_string(),
                req.model.to_string(),
                key_str.clone(),
                req.reasoning_effort.map(str::to_string),
                req.request_extra.cloned(),
            ));
            let body = if self.echo_key {
                format!("done key={}", key_str.unwrap_or_default())
            } else {
                format!("ok:{}", req.model)
            };
            text_response(&body)
        }
    }

    let tmp = tempdir().unwrap();
    let home = tmp.path().join("home");
    let workdir = tmp.path().join("work");
    let parent_sess = tmp.path().join("sess-lead");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&workdir).unwrap();
    fs::create_dir_all(&parent_sess).unwrap();

    let mut harness_tree = HarnessTree::default_builtin();
    harness_tree
        .insert(
            "sub_agents/claude-reviewer/AGENT.md",
            "---\nname: claude-reviewer\ndescription: Reviewer\nmax_turns: 5\nprovider: anthropic\nmodel: claude-opus-4-6\n---\nReview strictly.\n",
        )
        .unwrap();

    // Non-`sk-` custom format key that regex patterns alone would NOT catch.
    let non_sk_zhipu_secret = "zhipu_custom_opaque_998877665544";
    let mut cred_map = HashMap::new();
    cred_map.insert("DEEPSEEK_API_KEY".into(), "ds_parent_opaque_11223344".into());
    cred_map.insert("ANTHROPIC_API_KEY".into(), "ant_opaque_22334455".into());
    cred_map.insert("OPENAI_API_KEY".into(), "oai_opaque_33445566".into());
    cred_map.insert("ZHIPU_API_KEY".into(), non_sk_zhipu_secret.into());
    cred_map.insert("GEMINI_API_KEY".into(), "gem_opaque_44556677".into());

    let seen: SeenExtra = Arc::new(Mutex::new(Vec::new()));
    let seen_factory = Arc::clone(&seen);
    let factory: better_providers::SharedProviderFactory = Arc::new(move |kind: ProviderKind| {
        Arc::new(EchoSecretProvider {
            kind,
            seen: Arc::clone(&seen_factory),
            echo_key: true,
        })
    });

    let parent_cfg = SessionConfig {
        model: "deepseek-flash".into(),
        provider: ProviderKind::OpenAiChat,
        api_base: "https://api.deepseek.com/v1".into(),
        api_key_env: "DEEPSEEK_API_KEY".into(),
        reasoning_effort: Some("high".into()),
        request_extra: Some(HashMap::from([(
            "thinking".to_string(),
            json!({"type": "enabled"}),
        )])),
        workdir: workdir.clone(),
        better_home_override: Some(home.clone()),
        ..SessionConfig::default()
    };

    let rt = TeamRuntime::new(TeamRuntimeConfig {
        session_id: "lead-edge".into(),
        team_name: "edge-team".into(),
        task_scope: "edge-team".into(),
        better_home: home,
        parent_workdir: workdir,
        parent_session_dir: parent_sess,
        parent_cfg,
        parent_harness_tree: Some(harness_tree),
        parent_harness_snapshot_dir: None,
        provider_factory: factory,
        credentials: Arc::new(MapCreds(cred_map)),
        parent_bus: EventBus::new("lead-edge", 64),
        shared_budget: None,
        // Empty initial redactor to verify dynamic runtime key registration!
        redactor: SecretRedactor::default(),
        max_depth: DEFAULT_MAX_DEPTH,
        ipc_delivery: None,
    })
    .unwrap();

    let root = AgentIdentity::root("lead-edge");

    // 1. Empty `provider: Some("")` & `model: Some("")` must NOT shadow profile's provider/model.
    let out_empty = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("empty-override".into()),
                prompt: "check".into(),
                profile: Some("claude-reviewer".into()),
                provider: Some("  ".into()),
                model: Some("".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_empty.provider, "anthropic");
    assert_eq!(out_empty.model, "claude-opus-4-6");

    // 2. Overriding `provider: "openai"` on an `anthropic` profile must NOT inherit `claude-opus-4-6`
    //    and MUST clear parent's `reasoning_effort` and `request_extra`.
    let out_override = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("override-prof".into()),
                prompt: "check".into(),
                profile: Some("claude-reviewer".into()),
                provider: Some("openai".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_override.provider, "openai-responses");
    assert_eq!(out_override.model, "gpt-4.1-mini");

    // 3. Dynamic secret redaction: Zhipu's opaque non-`sk-` key echoed in output must be redacted!
    let out_zhipu = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("zhipu-worker".into()),
                prompt: "echo".into(),
                provider: Some("zhipu".into()),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(
        !out_zhipu.summary.contains(non_sk_zhipu_secret),
        "dynamic cross-provider secret leaked in summary: {}",
        out_zhipu.summary
    );
    assert!(out_zhipu.summary.contains("[REDACTED]"));

    // 4. Syncing parent across same-protocol providers (DeepSeek -> Gemini) updates api_base & env.
    rt.sync_parent_model(
        "gemini-2.5-flash",
        Some(ProviderKind::OpenAiChat),
        Some("https://generativelanguage.googleapis.com/v1beta/openai"),
        Some("GEMINI_API_KEY"),
    );
    let out_gem = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("gem-inherit".into()),
                prompt: "inherit".into(),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out_gem.model, "gemini-2.5-flash");

    let recorded = seen.lock().unwrap().clone();
    assert_eq!(recorded.len(), 4);
    // Call 1 (openai override) cleared reasoning_effort and request_extra
    assert_eq!(recorded[1].4, None);
    assert_eq!(recorded[1].5, None);
    // Call 3 (inherited Gemini after same-protocol parent sync) hit Gemini base & key
    assert_eq!(
        recorded[3].1,
        "https://generativelanguage.googleapis.com/v1beta/openai"
    );
    assert_eq!(recorded[3].3.as_deref(), Some("gem_opaque_44556677"));

    rt.shutdown(Duration::from_secs(2)).await;
}

#[tokio::test]
async fn subagent_event_ordering_task_auto_complete_project_instructions_and_schema_depth() {
    let dir = tempdir().unwrap();
    let workdir = dir.path().join("work");
    fs::create_dir_all(&workdir).unwrap();

    let captured_sys = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_clone = Arc::clone(&captured_sys);

    struct CaptureSysProvider {
        captured: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait]
    impl Provider for CaptureSysProvider {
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
            self.captured.lock().unwrap().push(req.system_prompt.to_string());
            text_response("completed assigned work")
        }
    }

    let mut tree = HarnessTree::default_builtin();
    tree.insert(
        "sub_agents/no-board/AGENT.md",
        "---\nname: no-board\ndescription: Worker without task_board\ndisallowed_tools: [task_board, bash]\n---\nWork concisely.\n",
    )
    .unwrap();

    let provider: Arc<dyn Provider> = Arc::new(CaptureSysProvider {
        captured: captured_clone,
    });
    let (rt, _cfg, _parent_sess, bus) = make_runtime(
        dir.path(),
        &workdir,
        provider,
        Some(tree),
        None,
        SecretRedactor::default(),
    );
    rt.set_project_instructions(Some(
        "[project instructions: AGENTS.md]\nAlways run clippy before merge.".to_string(),
    ));

    // Subagent depth=1 schema must NOT expose `shutdown_request` in `send_message`.
    let sub_tools = build_team_tools(Arc::clone(&rt), 1, DEFAULT_MAX_DEPTH);
    let send_spec = sub_tools
        .iter()
        .find(|t| t.name() == "send_message")
        .unwrap()
        .spec();
    let kind_enum = send_spec.parameters["properties"]["kind"]["enum"]
        .as_array()
        .unwrap();
    assert!(
        !kind_enum.iter().any(|v| v.as_str() == Some("shutdown_request")),
        "subagent send_message schema must omit shutdown_request: {kind_enum:?}"
    );

    let task = rt
        .task_board()
        .create_task("Write summary", "Summarize module", &[])
        .await
        .unwrap();

    let mut bus_rx = bus.subscribe();
    let root = AgentIdentity::root("lead");
    let out = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("fast-worker".into()),
                prompt: "do task".into(),
                profile: Some("no-board".into()),
                task_id: Some(task.id),
                ..Default::default()
            },
            &root,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(out.status, Some(RunStatus::Done));
    assert!(!rt.agent_has_bash("fast-worker").await);

    // SubagentSpawned MUST strictly precede SubagentFinished on parent_bus.
    let mut saw_spawned = false;
    let mut saw_finished_after_spawned = false;
    while let Ok(env) = bus_rx.try_recv() {
        match env.event {
            AgentEvent::SubagentSpawned { ref agent_id, .. } if agent_id == "fast-worker" => {
                saw_spawned = true;
            }
            AgentEvent::SubagentFinished { ref agent_id, .. } if agent_id == "fast-worker" => {
                assert!(saw_spawned, "SubagentFinished arrived before SubagentSpawned");
                saw_finished_after_spawned = true;
            }
            _ => {}
        }
    }
    assert!(saw_finished_after_spawned);

    // One-shot worker with `task_board` disabled must auto-complete its assigned task!
    let updated_task = rt.task_board().get_task(task.id).await.unwrap().unwrap();
    assert_eq!(updated_task.status, TaskStatus::Completed);
    assert!(
        updated_task
            .result
            .as_deref()
            .is_some_and(|r| r.contains("completed assigned work"))
    );

    // Project instructions + workdir + isolation must appear in child system prompt.
    {
        let sys_prompts = captured_sys.lock().unwrap();
        assert!(sys_prompts[0].contains("Always run clippy before merge."));
        assert!(sys_prompts[0].contains("isolation: `inherit`"));
    }

    // Stopped one-shot agent must NOT claim auto-resume on `send_message`.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let stopped = rt
        .spawn_agent(
            SpawnRequest {
                name: Some("cancelled-worker".into()),
                prompt: "never runs".into(),
                ..Default::default()
            },
            &root,
            cancel,
        )
        .await
        .unwrap();
    assert_eq!(stopped.status, Some(RunStatus::Cancelled));
    let msg_out = rt
        .send_message(
            LEADER_AGENT_NAME,
            "cancelled-worker",
            MailboxKind::Text {
                text: "ping".into(),
                summary: None,
            },
        )
        .await
        .unwrap();
    assert!(
        msg_out.contains("only `finished` one-shot agents auto-resume"),
        "unexpected send_message reply for stopped agent: {msg_out}"
    );

    rt.shutdown(Duration::from_secs(2)).await;
}
