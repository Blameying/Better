use better_core::{AgentEngine, SessionConfig};
use better_protocol::RunStatus;
use better_providers::ProviderKind;
use secrecy::SecretString;
use std::fs;
use tempfile::tempdir;
use tokio_util::sync::CancellationToken;

fn deepseek_key() -> SecretString {
    let raw = std::env::var("DEEPSEEK_API_KEY")
        .expect("Set DEEPSEEK_API_KEY in environment to run live DeepSeek regression tests");
    assert!(!raw.trim().is_empty(), "DEEPSEEK_API_KEY must not be empty");
    SecretString::from(raw)
}

#[tokio::test]
#[ignore = "calls live DeepSeek API (deepseek-flash); run with --ignored"]
async fn live_deepseek_bash_tool_and_meter() {
    let dir = tempdir().unwrap();
    let sess_dir = dir.path().join("sess-live-1");
    let work_dir = dir.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();
    fs::write(work_dir.join("numbers.txt"), "17\n25\n").unwrap();

    let cfg = SessionConfig {
        model: "deepseek-flash".into(),
        provider: ProviderKind::OpenAiChat,
        api_base: "https://api.deepseek.com/v1".into(),
        api_key_env: "DEEPSEEK_API_KEY".into(),
        workdir: work_dir.clone(),
        max_turns: Some(6),
        max_output_tokens: Some(512),
        ..SessionConfig::default()
    };

    let mut engine =
        AgentEngine::open(sess_dir.clone(), cfg, Some(deepseek_key()), None, None).unwrap();
    let (status, summary) = engine
        .submit(
            "Use bash to read numbers.txt, compute the sum, write the single integer to sum.txt, and reply with that integer."
                .into(),
            vec![],
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(status, RunStatus::Done, "summary={summary}");
    assert!(engine.meta.bash_calls >= 1);
    assert!(engine.meta.input_tokens > 0);
    assert!(engine.meta.cost_usd > 0.0);
    let written = fs::read_to_string(work_dir.join("sum.txt")).unwrap();
    assert!(written.contains("42"), "sum.txt was: {written}");
    assert!(engine.trace.dir().join("trace.jsonl").is_file());
    assert!(!engine.trace.dir().starts_with(&sess_dir));
}

#[tokio::test]
#[ignore = "calls live DeepSeek API (deepseek-flash); run with --ignored"]
async fn live_deepseek_self_edit_transcript() {
    let dir = tempdir().unwrap();
    let sess_dir = dir.path().join("sess-live-2");
    let work_dir = dir.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();

    let cfg = SessionConfig {
        model: "deepseek-flash".into(),
        provider: ProviderKind::OpenAiChat,
        api_base: "https://api.deepseek.com/v1".into(),
        api_key_env: "DEEPSEEK_API_KEY".into(),
        workdir: work_dir,
        max_turns: Some(6),
        max_output_tokens: Some(512),
        ..SessionConfig::default()
    };

    let mut engine =
        AgentEngine::open(sess_dir.clone(), cfg, Some(deepseek_key()), None, None).unwrap();
    let tx_path = sess_dir.join("transcript.json");

    let prompt = format!(
        "Run a single bash command that edits {} using python3 to replace the first user message's content with the short text \"PRUNED_OK\" while keeping valid JSON {{\"items\": [...]}}. After that succeeds, reply with \"EDITED\".",
        tx_path.display()
    );
    let (status, summary) = engine
        .submit(prompt, vec![], CancellationToken::new())
        .await
        .unwrap();

    assert_eq!(status, RunStatus::Done, "summary={summary}");
    assert!(
        engine.meta.transcript_edits >= 1,
        "expected model to edit transcript.json; summary={summary}"
    );
    assert!(
        engine
            .transcript
            .items
            .first()
            .and_then(|v| v.get("content"))
            .and_then(|v| v.as_str())
            .is_some_and(|s| s.contains("PRUNED_OK")),
        "first item was: {:?}",
        engine.transcript.items.first()
    );
}
