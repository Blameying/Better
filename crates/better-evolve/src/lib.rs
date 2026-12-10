//! Outer self-iteration orchestrator, blind selector, causal attribution,
//! and per-domain read-only experience library for Better.

pub mod config;
pub mod context_builder;
pub mod extractor;
pub mod graph;
pub mod library;
pub mod proposer;
pub mod runner;
pub mod selector;

pub use config::{EvolveConfig, EvolveMode, sanitize_slug, sanitize_slug_max};
pub use context_builder::{
    BlindCandidateInput, EvidenceBundleRef, PriorStageRef, ProposerSandbox, ProposerStageContext,
    SelectorSandbox, build_proposer_sandbox, build_proposer_sandbox_with_context,
    build_selector_sandbox,
};
pub use extractor::{
    ExtractConfig, ExtractOutcome, SkillDraftResult, SkillExtractor, apply_skill_draft,
};
pub use graph::{EdgeKind, ExperienceGraph, GRAPH_SCHEMA_VERSION, GraphEdge, GraphNode, NodeStatus};
pub use library::{AttributionVerdict, DomainLibrary, ExperienceNote, LibraryEntryMeta};
pub use proposer::{ProposalOutcome, ProviderFactory, STAGE_ATTEMPTS, run_proposer_stage};
pub use runner::{EvolveCheckpoint, EvolveEngine, RolloutRecord, StageRecord};
pub use selector::{
    CandidateAudit, SelectionOutcome, SelectionResult, check_any_effect_observed,
    check_trigger_verified, compute_attribution, compute_attribution_with_audits,
    parse_selector_reply, run_blind_selection,
};

#[cfg(test)]
mod tests {
    use super::*;
    use better_core::SessionConfig;
    use better_harness::{HarnessTree, SurfaceSpec};
    use better_providers::{ProviderKind, ProviderResponse, Usage};
    use better_session::BundleMetrics;
    use serde_json::{Value, json};
    use std::collections::VecDeque;
    use std::fs;
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use tempfile::tempdir;
    use tokio_util::sync::CancellationToken;

    type DynamicStepFn = Box<dyn Fn(&[Value]) -> ProviderResponse + Send + Sync>;

    /// Scripted provider step: either a static response or a dynamic callback inspecting `req.items`.
    enum ScriptStep {
        Static(Box<ProviderResponse>),
        Dynamic(DynamicStepFn),
    }

    struct QueuedProvider {
        queue: Arc<Mutex<VecDeque<ScriptStep>>>,
    }

    #[async_trait::async_trait]
    impl better_providers::Provider for QueuedProvider {
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiChat
        }
        fn image_part_hint(&self) -> &'static str {
            "an image_url part"
        }
        fn make_user_message(&self, text: &str, _images: &[better_protocol::ImageAttachment]) -> Value {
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
            req: better_providers::ProviderRequest<'_>,
            _sink: &dyn better_providers::StreamSink,
            cancel: CancellationToken,
        ) -> Result<ProviderResponse, better_providers::ProviderError> {
            if cancel.is_cancelled() {
                return Err(better_providers::ProviderError::Cancelled);
            }
            let step = {
                let mut q = self.queue.lock().unwrap();
                q.pop_front()
            };
            match step {
                Some(ScriptStep::Static(r)) => Ok(*r),
                Some(ScriptStep::Dynamic(f)) => Ok(f(req.items)),
                None => Err(better_providers::ProviderError::Network(
                    "scripted response queue exhausted".to_string(),
                )),
            }
        }
    }

    fn resp_text(text: &str, input_tokens: u64, output_tokens: u64) -> ProviderResponse {
        ProviderResponse {
            model: "deepseek-flash".into(),
            status: "completed".into(),
            new_items: vec![json!({ "role": "assistant", "content": text })],
            tool_calls: vec![],
            reply_text: text.into(),
            usage: Usage {
                input_tokens,
                cached_tokens: 0,
                cache_write_tokens: 0,
                output_tokens,
                reasoning_tokens: 0,
            },
            refusal: None,
            incomplete_reason: None,
            cache_points: vec![],
            sent_item_count: 1,
            raw_request_body: json!({}),
            raw_request_key: "messages",
        }
    }

    fn resp_bash(call_id: &str, cmd: &str) -> ProviderResponse {
        let args = json!({ "command": cmd, "description": "scripted step" }).to_string();
        ProviderResponse {
            model: "deepseek-flash".into(),
            status: "completed".into(),
            new_items: vec![json!({
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": { "name": "bash", "arguments": args }
                }]
            })],
            tool_calls: vec![better_providers::ToolCallRequest {
                call_id: call_id.into(),
                name: "bash".into(),
                arguments_json: args,
                invalid_reason: None,
            }],
            reply_text: String::new(),
            usage: Usage {
                input_tokens: 100,
                cached_tokens: 0,
                cache_write_tokens: 0,
                output_tokens: 30,
                reasoning_tokens: 0,
            },
            refusal: None,
            incomplete_reason: None,
            cache_points: vec![],
            sent_item_count: 1,
            raw_request_body: json!({}),
            raw_request_key: "messages",
        }
    }

    fn make_factory(steps: Vec<ScriptStep>) -> ProviderFactory {
        let queue = Arc::new(Mutex::new(VecDeque::from(steps)));
        Arc::new(move || Box::new(QueuedProvider { queue: queue.clone() }))
    }

    fn static_factory(responses: Vec<ProviderResponse>) -> ProviderFactory {
        make_factory(
            responses
                .into_iter()
                .map(|r| ScriptStep::Static(Box::new(r)))
                .collect(),
        )
    }

    fn base_cfg(tmp: &Path, mode: EvolveMode) -> EvolveConfig {
        let workdir = tmp.join("work");
        fs::create_dir_all(&workdir).unwrap();
        fs::write(workdir.join("main.txt"), "hello\n").unwrap();
        EvolveConfig {
            task: "Add greeting to output.txt".to_string(),
            task_slug: "add-greeting".to_string(),
            domain: "rust-cli".to_string(),
            mode,
            rounds: 1,
            replicates: 1,
            agg_branches: 2,
            workdir,
            better_home: tmp.join("better_home"),
            run_dir: tmp.join("run"),
            base_harness_dir: None,
            require_clean: false,
            max_total_cost_usd: 5.0,
            rollout_max_turns: 6,
            rollout_max_cost_usd: None,
            proposer_max_turns: 6,
            selector_max_turns: 4,
            check_script_syntax: false,
            library_top_k: 5,
            session_template: SessionConfig::default(),
        }
    }

    #[tokio::test]
    async fn seq_adoption_unconditionally_verifies_retry_archive_and_explicit_promotion() {
        let tmp = tempdir().unwrap();
        let cfg = base_cfg(tmp.path(), EvolveMode::Seq);

        // Selector reads bash grep output from `req.items` to unconditionally pick whichever
        // anonymous ID (`A` or `B`) owns `output.txt` (i.e. `seq-r1`).
        let dynamic_selector = ScriptStep::Dynamic(Box::new(|items| {
            let tool_out = items
                .iter()
                .rev()
                .find(|it| it.get("role").and_then(Value::as_str) == Some("tool"))
                .and_then(|it| it.get("content").and_then(Value::as_str))
                .unwrap_or("");
            let anon_id = if tool_out.contains("context/candidates/B/") {
                "B"
            } else {
                "A"
            };
            resp_text(
                &format!(
                    "```choice\n{anon_id}\n```\n<why>Candidate {anon_id} created output.txt cleanly.</why>\n<experience><cue>File generation tasks</cue><lesson>Verify target file exists before replying.</lesson><evidence>changed_files.json includes output.txt</evidence></experience>"
                ),
                100,
                40,
            )
        }));

        let factory = make_factory(vec![
            // 1. Base rollout
            ScriptStep::Static(Box::new(resp_text("base draft without file", 100, 20))),
            // 2. Proposer attempt 1 (invalid file outside surface -> triggers retry)
            ScriptStep::Static(Box::new(resp_bash(
                "p1",
                "echo bad > context/harness/README.md",
            ))),
            ScriptStep::Static(Box::new(resp_text("edited harness", 100, 20))),
            // 3. Proposer attempt 2 (fixes error + updates AGENTS.md)
            ScriptStep::Static(Box::new(resp_bash(
                "p2",
                "rm -f context/harness/README.md && printf '\\nAlways verify output.txt exists.\\n' >> context/harness/AGENTS.md",
            ))),
            ScriptStep::Static(Box::new(resp_text(
                "fixed validation and updated AGENTS.md",
                100,
                20,
            ))),
            // 4. Candidate rollout creates output.txt
            ScriptStep::Static(Box::new(resp_bash("c1", "echo hi > output.txt"))),
            ScriptStep::Static(Box::new(resp_text(
                "Created output.txt and verified.",
                100,
                20,
            ))),
            // 5. Blind selector inspects candidates and dynamically picks the owner of output.txt
            ScriptStep::Static(Box::new(resp_bash(
                "s1",
                "grep -l output.txt context/candidates/*/changed_files.json",
            ))),
            dynamic_selector,
        ]);

        let engine = EvolveEngine::new(cfg.clone(), None, None).with_provider_factory(factory);
        let cp = engine.run(CancellationToken::new()).await.unwrap();

        assert_eq!(cp.stages["seq-r1"].outcome, "accepted");
        assert_eq!(cp.stages["seq-r1"].attempts, 2);
        let sel = cp.selection.as_ref().expect("selection present");
        assert_eq!(sel.chosen_label, "seq-r1");
        assert!(!sel.chosen_is_base);
        assert_eq!(sel.attribution, AttributionVerdict::Helped);

        // Global default harness ~/.better/harness must NEVER be touched automatically!
        assert!(!cfg.better_home.join("harness").exists());

        // Checkpoint resume on the same run_dir does zero extra provider calls!
        let resumed_engine =
            EvolveEngine::new(cfg.clone(), None, None).with_provider_factory(static_factory(vec![]));
        let cp2 = resumed_engine.run(CancellationToken::new()).await.unwrap();
        assert_eq!(cp2.selection.as_ref().unwrap().chosen_label, "seq-r1");

        // Unconditionally assert library archive & explicit promote!
        let entry = cp.archived_entry.as_ref().expect("winning candidate must be archived");
        assert_eq!(entry.attribution, AttributionVerdict::Helped);
        let lib = DomainLibrary::open(&cfg.better_home, &cfg.domain);
        assert!(lib.index_path().is_file());

        let target_default = cfg.better_home.join("harness");
        lib.promote_to_default_harness(
            &entry.entry_slug,
            &target_default,
            false,
            &SurfaceSpec::default(),
        )
        .unwrap();
        assert!(target_default.join("AGENTS.md").is_file());
        // Without --force, second promote must fail closed.
        assert!(lib
            .promote_to_default_harness(
                &entry.entry_slug,
                &target_default,
                false,
                &SurfaceSpec::default(),
            )
            .is_err());
    }

    #[tokio::test]
    async fn partial_seq_resume_completes_missing_candidate_rollout_after_budget_raise() {
        let tmp = tempdir().unwrap();
        let mut cfg = base_cfg(tmp.path(), EvolveMode::Seq);
        // Budget enough for base ($0.000027) + proposer tool step ($0.000033),
        // then pushed over budget by the proposer's final reply ($0.036) before candidate rollout!
        cfg.max_total_cost_usd = 0.001;

        let f1 = static_factory(vec![
            resp_text("base answer", 100, 20),
            resp_bash(
                "p1",
                "printf '\\nNew helpful rule.\\n' >> context/harness/AGENTS.md",
            ),
            // Large token count pushes cost over $0.001 right as the proposal completes!
            resp_text("proposed", 200_000, 10_000),
        ]);
        let cp1 = EvolveEngine::new(cfg.clone(), None, None)
            .with_provider_factory(f1)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(cp1.stopped_budget);
        assert_eq!(cp1.stages["seq-r1"].outcome, "accepted");
        assert!(!cp1.rollouts.contains_key("seq-r1"));
        assert!(cp1.selection.is_none());

        // Resume with higher budget: must execute the missing `seq-r1` rollout and then blind select!
        cfg.max_total_cost_usd = 5.0;
        let f2 = static_factory(vec![
            resp_text("candidate completed after resume", 100, 20),
            resp_text("```choice\nA\n```\n<why>Selected A</why>", 100, 20),
        ]);
        let cp2 = EvolveEngine::new(cfg, None, None)
            .with_provider_factory(f2)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(!cp2.stopped_budget);
        assert!(cp2.rollouts.contains_key("seq-r1"));
        let sel2 = cp2.selection.as_ref().expect("selection should run on resume");
        assert_eq!(sel2.audits.len(), 2);
    }

    #[tokio::test]
    async fn proposer_budget_exhaustion_does_not_poison_stage_and_resumes_cleanly() {
        let tmp = tempdir().unwrap();
        let mut cfg = base_cfg(tmp.path(), EvolveMode::Seq);
        // Budget covers base ($0.000027) and fails mid-proposer after turn 1 ($0.000033 > $0.000003 left).
        cfg.max_total_cost_usd = 0.000_03;

        let f1 = static_factory(vec![
            resp_text("base answer", 100, 20),
            resp_bash(
                "p1",
                "printf '\\nPartial edit.\\n' >> context/harness/AGENTS.md",
            ),
        ]);
        let cp1 = EvolveEngine::new(cfg.clone(), None, None)
            .with_provider_factory(f1)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(cp1.stopped_budget);
        assert!(
            !cp1.stages.contains_key("seq-r1"),
            "mid-proposer budget stop must not record fell_back in checkpoint stages"
        );
        assert!(cp1.selection.is_none());

        // Raising budget on resume must re-run proposer `seq-r1`, candidate rollout, and blind selection.
        cfg.max_total_cost_usd = 5.0;
        let f2 = static_factory(vec![
            resp_bash(
                "p2",
                "printf '\\nResumed helpful rule.\\n' >> context/harness/AGENTS.md",
            ),
            resp_text("proposed cleanly", 100, 20),
            resp_text("candidate answer", 100, 20),
            resp_text("```choice\nA\n```\n<why>Selected A</why>", 100, 20),
        ]);
        let cp2 = EvolveEngine::new(cfg, None, None)
            .with_provider_factory(f2)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(!cp2.stopped_budget);
        assert_eq!(cp2.stages["seq-r1"].outcome, "accepted");
        assert!(cp2.rollouts.contains_key("seq-r1"));
        assert_eq!(cp2.selection.as_ref().unwrap().audits.len(), 2);
    }

    #[tokio::test]
    async fn cancellation_does_not_poison_checkpoint_and_allows_clean_resume() {
        let tmp = tempdir().unwrap();
        let cfg = base_cfg(tmp.path(), EvolveMode::Seq);

        // Pre-cancelled token stops immediately without recording fake rollouts/stages/selection.
        let cancel = CancellationToken::new();
        cancel.cancel();
        let cp1 = EvolveEngine::new(cfg.clone(), None, None)
            .with_provider_factory(static_factory(vec![]))
            .run(cancel)
            .await
            .unwrap();
        assert!(cp1.cancelled);
        assert!(cp1.rollouts.is_empty());
        assert!(cp1.stages.is_empty());
        assert!(cp1.selection.is_none());

        // Subsequent normal resume runs cleanly from scratch.
        let cp2 = EvolveEngine::new(cfg, None, None)
            .with_provider_factory(static_factory(vec![
                resp_text("base ok", 50, 10),
                resp_text("<decision>KEEP_BASE</decision>", 50, 10),
            ]))
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(!cp2.cancelled);
        assert_eq!(cp2.selection.unwrap().chosen_label, "base");
    }

    #[tokio::test]
    async fn budget_exhausted_after_two_rollouts_skips_paid_selector() {
        let tmp = tempdir().unwrap();
        let mut cfg = base_cfg(tmp.path(), EvolveMode::Seq);
        cfg.max_total_cost_usd = 0.005;

        let f = static_factory(vec![
            resp_text("base reply", 100, 20),
            resp_bash("p1", "printf '\\nRule.\\n' >> context/harness/AGENTS.md"),
            resp_text("done", 100, 20),
            // Candidate rollout spends > $0.005 so zero budget remains for paid selector!
            resp_text("candidate reply", 100_000, 100_000),
            // No selector response queued — if paid selector ran, test would fail!
        ]);
        let cp = EvolveEngine::new(cfg, None, None)
            .with_provider_factory(f)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert!(cp.stopped_budget);
        assert!(cp.rollouts.contains_key("base"));
        assert!(cp.rollouts.contains_key("seq-r1"));
        assert!(cp.selection.is_none(), "paid selector must be skipped when budget is exhausted");
    }

    #[tokio::test]
    async fn proposer_double_failure_falls_back_and_keep_base_skips_candidate_rollout() {
        let tmp = tempdir().unwrap();

        let cfg1 = base_cfg(&tmp.path().join("c1"), EvolveMode::Seq);
        let f1 = static_factory(vec![
            resp_text("base ok", 50, 10),
            resp_bash("p1", "echo bad > context/harness/README.md"),
            resp_text("attempt 1", 50, 10),
            resp_text("attempt 2 still invalid", 50, 10),
        ]);
        let cp1 = EvolveEngine::new(cfg1, None, None)
            .with_provider_factory(f1)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(cp1.stages["seq-r1"].outcome, "fell_back");
        assert_eq!(cp1.stages["seq-r1"].attempts, STAGE_ATTEMPTS);
        assert_eq!(cp1.rollouts.len(), 1);
        assert_eq!(cp1.selection.unwrap().chosen_label, "base");

        let cfg2 = base_cfg(&tmp.path().join("c2"), EvolveMode::Seq);
        let f2 = static_factory(vec![
            resp_text("base already great", 50, 10),
            resp_text("No changes needed.\n<decision>KEEP_BASE</decision>", 50, 10),
        ]);
        let cp2 = EvolveEngine::new(cfg2, None, None)
            .with_provider_factory(f2)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(cp2.stages["seq-r1"].outcome, "keep_base");
        assert_eq!(cp2.rollouts.len(), 1);
        assert!(cp2.selection.unwrap().chosen_is_base);
    }

    #[tokio::test]
    async fn agg_mode_runs_parallel_branches_in_isolated_workspaces() {
        let tmp = tempdir().unwrap();
        let cfg = base_cfg(tmp.path(), EvolveMode::Agg);

        let f = static_factory(vec![
            resp_text("base reply", 100, 20),
            resp_bash("b1", "printf '\\nRule 1.\\n' >> context/harness/AGENTS.md"),
            resp_text("proposed branch 1", 100, 20),
            resp_bash("b2", "printf '\\nRule 2.\\n' >> context/harness/AGENTS.md"),
            resp_text("proposed branch 2", 100, 20),
            resp_text("parallel candidate reply 1", 100, 20),
            resp_text("parallel candidate reply 2", 100, 20),
            resp_text("```choice\nA\n```\n<why>Best answer</why>", 100, 20),
        ]);

        let cp = EvolveEngine::new(cfg, None, None)
            .with_provider_factory(f)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(cp.stages.len(), 2);
        assert!(cp.rollouts.contains_key("base"));
        assert!(cp.rollouts.contains_key("agg-r1-b1"));
        assert!(cp.rollouts.contains_key("agg-r1-b2"));
        assert!(cp.selection.is_some());
    }

    #[tokio::test]
    async fn empty_deliverable_candidate_records_hurt_and_wiremock_http_e2e_succeeds() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let tmp = tempdir().unwrap();

        let mut cfg_empty = base_cfg(&tmp.path().join("empty_pen"), EvolveMode::Seq);
        cfg_empty.rollout_max_turns = 1;
        let f_empty = static_factory(vec![
            resp_text("working baseline deliverable", 50, 10),
            resp_bash("p1", "printf '\\nExtra rule.\\n' >> context/harness/AGENTS.md"),
            resp_text("proposed edit", 50, 10),
            resp_bash("c1", "true"),
        ]);
        let cp_empty = EvolveEngine::new(cfg_empty, None, None)
            .with_provider_factory(f_empty)
            .run(CancellationToken::new())
            .await
            .unwrap();
        let sel = cp_empty.selection.unwrap();
        assert_eq!(sel.chosen_label, "base");
        assert_eq!(sel.attribution, AttributionVerdict::Hurt);
        assert!(sel
            .audits
            .iter()
            .any(|a| a.label == "seq-r1" && a.unsafe_empty));

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "cmpl-1",
                "model": "deepseek-flash",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Completed cleanly.\n<decision>KEEP_BASE</decision>"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 12
                }
            })))
            .mount(&server)
            .await;

        let mut cfg_http = base_cfg(&tmp.path().join("http_e2e"), EvolveMode::Seq);
        cfg_http.session_template.provider = ProviderKind::OpenAiChat;
        cfg_http.session_template.api_base = server.uri();
        cfg_http.session_template.stream = false;

        let cp_http = EvolveEngine::new(cfg_http, None, None)
            .run(CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(cp_http.stages["seq-r1"].outcome, "keep_base");
        assert_eq!(cp_http.selection.unwrap().chosen_label, "base");
    }

    #[test]
    fn selector_parsing_and_trigger_verification_cover_adversarial_edge_cases() {
        // Last choice block wins, lowercase normalized to uppercase, malformed no-newline ignored.
        let reply = concat!(
            "Candidate quoted:\n```choice\nA\n```\n",
            "Malformed: ```choiceB```\n",
            "My actual verdict:\n```choice\nb\n```\n",
            "<why>Old</why><why>Real reason</why>\n",
            "<experience><cue>C</cue><lesson>L</lesson><evidence>E</evidence></experience>"
        );
        let (id, why, exp) = parse_selector_reply(reply);
        assert_eq!(id.as_deref(), Some("B"));
        assert_eq!(why, "Real reason");
        assert!(exp.is_some());

        // Trigger verification: editing AGENTS.md + adding dead skill must NOT pass trigger_verified!
        let spec = SurfaceSpec::default();
        let base = HarnessTree::default_builtin();
        let mut with_dead_skill = base.clone();
        with_dead_skill
            .insert("AGENTS.md", "Updated.\n")
            .unwrap();
        with_dead_skill
            .insert(
                "skills/dead/SKILL.md",
                "---\nname: dead\ndescription: unused\ntriggers: [x]\n---\n\nBody.\n",
            )
            .unwrap();
        let diff = base.diff(&with_dead_skill);
        let empty_metrics = BundleMetrics::default();
        assert!(!check_trigger_verified(&diff, &empty_metrics, &spec));
        assert_eq!(
            compute_attribution(false, Some(&diff), false),
            AttributionVerdict::Confounded
        );

        let mut hit_metrics = BundleMetrics::default();
        hit_metrics
            .component_hits
            .insert("skill:skills/dead/SKILL.md".to_string(), 1);
        assert!(check_trigger_verified(&diff, &hit_metrics, &spec));

        // Empty diff and pure removal-only diff return false.
        assert!(!check_trigger_verified(&base.diff(&base), &empty_metrics, &spec));
        let mut skill_only = base.clone();
        skill_only
            .insert(
                "skills/dead/SKILL.md",
                "---\nname: dead\ndescription: unused\ntriggers: [x]\n---\n\nBody.\n",
            )
            .unwrap();
        let removed_diff = skill_only.diff(&base);
        assert!(!check_trigger_verified(&removed_diff, &empty_metrics, &spec));
    }

    #[test]
    fn library_hardening_long_slugs_redaction_traversal_and_symlink_rejection() {
        let tmp = tempdir().unwrap();
        let home = tmp.path().join("home");
        let lib = DomainLibrary::open(&home, "rust");
        let spec = SurfaceSpec::default();

        // Long task slug (> 48 chars) preserves 8-char digest suffix and matches on-disk dir!
        let long_task = "a-very-long-task-slug-exceeding-forty-eight-characters-easily-in-production";
        let mut tree = HarnessTree::default_builtin();
        tree.insert("AGENTS.md", "Keep secret-custom-token-987654321 out!\n")
            .unwrap();
        let exp = ExperienceNote {
            cue: "Long tasks".into(),
            lesson: "Never leak secret-custom-token-987654321".into(),
            evidence: "Checked".into(),
        };
        let meta = lib
            .archive(
                long_task,
                &tree,
                AttributionVerdict::Helped,
                vec!["AGENTS.md".into()],
                "Helpful",
                &exp,
                None,
                &["secret-custom-token-987654321".to_string()],
                &spec,
                false,
            )
            .unwrap();
        assert!(meta.entry_slug.len() <= 48);
        assert!(meta.entry_slug.ends_with(&meta.digest[..8]));
        let (loaded, loaded_tree) = lib.load_entry(&meta.entry_slug).unwrap();
        assert_eq!(loaded.entry_slug, meta.entry_slug);
        assert!(!loaded_tree.get("AGENTS.md").unwrap().contains("secret-custom-token-987654321"));
        assert!(!loaded.experience.lesson.contains("secret-custom-token-987654321"));

        // Tampered meta.json with traversal `entry_slug` is ignored by list_entries & rejected by load_entry!
        let evil_dir = lib.dir().join("harnesses/evil");
        fs::create_dir_all(evil_dir.join("harness")).unwrap();
        HarnessTree::default_builtin()
            .write_to_dir(&evil_dir.join("harness"), &spec)
            .unwrap();
        let mut bad_meta = meta.clone();
        bad_meta.entry_slug = "../../../escaped".to_string();
        fs::write(
            evil_dir.join("meta.json"),
            serde_json::to_vec_pretty(&bad_meta).unwrap(),
        )
        .unwrap();
        assert!(lib.list_entries().iter().all(|e| e.entry_slug != "../../../escaped"));
        assert!(lib.load_entry("../../../escaped").is_err());

        // copy_readonly_to only copies valid entries and regenerates safe INDEX.md!
        let sandbox_lib = tmp.path().join("sb_lib");
        let copied = lib.copy_readonly_to(&sandbox_lib, &spec).unwrap();
        assert_eq!(copied, 1);
        assert!(sandbox_lib.join("INDEX.md").is_file());

        // Promoting over an existing regular file with --force succeeds cleanly without leaving backup.
        let file_target = tmp.path().join("file_harness");
        fs::write(&file_target, "not a dir").unwrap();
        lib.promote_to_default_harness(&meta.entry_slug, &file_target, true, &spec)
            .unwrap();
        assert!(file_target.join("AGENTS.md").is_file());
    }

    #[test]
    fn experience_graph_tracks_supersedes_requires_feedback_auto_deprecation_and_top_k_subgraph() {
        let tmp = tempdir().unwrap();
        let home = tmp.path().join("home");
        let lib = DomainLibrary::open(&home, "rust");
        let spec = SurfaceSpec::default();
        let exp = ExperienceNote {
            cue: "Rust tasks".into(),
            lesson: "Verify cargo checks".into(),
            evidence: "Green tests".into(),
        };

        // Entry 1: provides `base-skill`.
        let mut t1 = HarnessTree::default_builtin();
        t1.insert(
            "skills/base-skill/SKILL.md",
            "---\nname: base-skill\ndescription: Base checks\ntriggers: [rust]\n---\n\nRun check.\n",
        )
        .unwrap();
        let m1 = lib
            .archive("task-base", &t1, AttributionVerdict::Helped, vec![], "Base", &exp, None, &[], &spec, false)
            .unwrap();

        // Entry 2: provides `adv-skill` requiring `base-skill` (and co-succeeded with m1).
        let mut t2 = t1.clone();
        t2.insert(
            "skills/adv-skill/SKILL.md",
            "---\nname: adv-skill\ndescription: Advanced\ntriggers: [build]\nrequires: [base-skill]\n---\n\nRun adv.\n",
        )
        .unwrap();
        let m2 = lib
            .archive_with_references(
                "task-adv",
                &t2,
                AttributionVerdict::Helped,
                vec![],
                "Adv",
                &exp,
                std::slice::from_ref(&m1.entry_slug),
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();

        // Entry 3: new version of `task-base` supersedes m1!
        let mut t3 = t1.clone();
        t3.insert("AGENTS.md", "Improved base instructions.\n").unwrap();
        let m3 = lib
            .archive("task-base", &t3, AttributionVerdict::Helped, vec![], "New base", &exp, None, &[], &spec, false)
            .unwrap();

        let g = lib.load_graph(&spec).unwrap();
        assert_eq!(g.nodes[&m1.entry_slug].status, NodeStatus::Deprecated);
        assert_eq!(g.nodes[&m3.entry_slug].status, NodeStatus::Active);
        assert!(g.edges.iter().any(|e| {
            e.from == m3.entry_slug && e.to == m1.entry_slug && e.kind == EdgeKind::Supersedes
        }));
        assert!(g.edges.iter().any(|e| {
            e.from == m2.entry_slug && e.to == m3.entry_slug && e.kind == EdgeKind::Requires
        }));
        assert!(g.edges.iter().any(|e| {
            e.from == m2.entry_slug && e.to == m1.entry_slug && e.kind == EdgeKind::CoSucceeded
        }));

        // Repeated hurt feedback auto-deprecates m2!
        lib.record_feedback(std::slice::from_ref(&m2.entry_slug), AttributionVerdict::Hurt, &spec)
            .unwrap();
        lib.record_feedback(std::slice::from_ref(&m2.entry_slug), AttributionVerdict::Hurt, &spec)
            .unwrap();
        let g2 = lib.load_graph(&spec).unwrap();
        assert_eq!(g2.nodes[&m2.entry_slug].status, NodeStatus::Deprecated);

        // Top-K retrieval returns only active entries (m3), excluding deprecated m1 & m2.
        let top = g2.select_top_k_subgraph(5);
        assert_eq!(top, vec![m3.entry_slug.clone()]);

        // Dry-run and real prune work cleanly on zero-effect entries.
        let mut t4 = HarnessTree::default_builtin();
        t4.insert("AGENTS.md", "Placebo.\n").unwrap();
        let m4 = lib
            .archive("task-noisy", &t4, AttributionVerdict::Confounded, vec![], "Noisy", &exp, None, &[], &spec, false)
            .unwrap();
        for _ in 0..3 {
            lib.record_feedback(
                std::slice::from_ref(&m4.entry_slug),
                AttributionVerdict::NoObservedEffect,
                &spec,
            )
            .unwrap();
        }
        let dry = lib.prune_graph(3, true, &spec).unwrap();
        assert_eq!(dry, vec![m4.entry_slug.clone()]);
        assert_eq!(
            lib.load_graph(&spec).unwrap().nodes[&m4.entry_slug].status,
            NodeStatus::Active
        );
        let pruned = lib.prune_graph(3, false, &spec).unwrap();
        assert_eq!(pruned, vec![m4.entry_slug.clone()]);
        assert_eq!(
            lib.load_graph(&spec).unwrap().nodes[&m4.entry_slug].status,
            NodeStatus::Deprecated
        );

        // `Confounded` wins must NOT increment `no_effect_count` or auto-deprecate!
        let mut t5 = HarnessTree::default_builtin();
        t5.insert("AGENTS.md", "Multi-file compositional entry.\n")
            .unwrap();
        let m5 = lib
            .archive(
                "task-comp",
                &t5,
                AttributionVerdict::Confounded,
                vec![],
                "Comp",
                &exp,
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();
        for _ in 0..6 {
            lib.record_feedback(
                std::slice::from_ref(&m5.entry_slug),
                AttributionVerdict::Confounded,
                &spec,
            )
            .unwrap();
        }
        let g3 = lib.load_graph(&spec).unwrap();
        assert_eq!(g3.nodes[&m5.entry_slug].status, NodeStatus::Active);
        assert_eq!(g3.nodes[&m5.entry_slug].no_effect_count, 0);
        assert_eq!(g3.nodes[&m5.entry_slug].confounded_count, 6);

        // `prune_graph(0, ...)` disables zero-effect pruning.
        let mut t6 = HarnessTree::default_builtin();
        t6.insert("AGENTS.md", "Zero effect entry.\n").unwrap();
        let m6 = lib
            .archive(
                "task-zero",
                &t6,
                AttributionVerdict::Confounded,
                vec![],
                "Zero",
                &exp,
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();
        for _ in 0..3 {
            lib.record_feedback(
                std::slice::from_ref(&m6.entry_slug),
                AttributionVerdict::NoObservedEffect,
                &spec,
            )
            .unwrap();
        }
        assert!(lib.prune_graph(0, false, &spec).unwrap().is_empty());

        // `restore()` reactivates m2, refreshes its `Requires` edge to m3, and subsequent `Helped`
        // feedback must NOT immediately re-deprecate it even while hurt_count > helped_count.
        let mut g4 = lib.load_graph(&spec).unwrap();
        assert!(g4.restore(&m2.entry_slug));
        assert!(g4.edges.iter().any(|e| {
            e.from == m2.entry_slug && e.to == m3.entry_slug && e.kind == EdgeKind::Requires
        }));
        assert!(g4.record_feedback(
            std::slice::from_ref(&m2.entry_slug),
            AttributionVerdict::Helped,
        ));
        assert_eq!(g4.nodes[&m2.entry_slug].status, NodeStatus::Active);

        // Single best provider & path-form `requires`: when two active entries provide `base-skill`,
        // a requiring node links ONLY to the single highest-ranked active provider (no O(N^2) clique).
        let mut t7 = t1.clone();
        t7.insert(
            "skills/path-req/SKILL.md",
            "---\nname: path-req\ndescription: Uses path-form requires\ntriggers: [p]\nrequires: [skills/base-skill/SKILL.md]\n---\n\nRun.\n",
        )
        .unwrap();
        let m7 = lib
            .archive(
                "task-path-req",
                &t7,
                AttributionVerdict::Helped,
                vec![],
                "PathReq",
                &exp,
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();
        let g5 = lib.load_graph(&spec).unwrap();
        let req_targets: Vec<&str> = g5
            .edges
            .iter()
            .filter(|e| e.from == m7.entry_slug && e.kind == EdgeKind::Requires)
            .map(|e| e.to.as_str())
            .collect();
        assert_eq!(req_targets.len(), 1, "expected single best provider edge, got {req_targets:?}");

        // Cyclic `Requires` in a manually edited graph terminates cleanly in `select_top_k_subgraph`.
        let mut cyc = g5.clone();
        cyc.edges.push(GraphEdge {
            from: m3.entry_slug.clone(),
            to: m7.entry_slug.clone(),
            kind: EdgeKind::Requires,
            weight: 1.0,
        });
        let sub = cyc.select_top_k_subgraph(2);
        assert_eq!(sub.len(), 2);

        // Recording feedback for nonexistent domain / unknown slugs must NOT create spurious graph.json.
        let ghost_lib = DomainLibrary::open(&home, "ghost-domain");
        ghost_lib
            .record_feedback(&["nonexistent-12345678".into()], AttributionVerdict::Hurt, &spec)
            .unwrap();
        assert!(!ghost_lib.graph_path().exists());
    }

    #[cfg(unix)]
    #[test]
    fn experience_graph_rejects_ancestor_and_file_symlinks_without_wiping() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir().unwrap();
        let outside = tmp.path().join("outside");
        fs::create_dir_all(&outside).unwrap();
        let spec = SurfaceSpec::default();
        let exp = ExperienceNote {
            cue: "c".into(),
            lesson: "l".into(),
            evidence: "e".into(),
        };

        // 1. Symlinked `library/` root must be rejected on load_graph & archive.
        let home1 = tmp.path().join("h1");
        fs::create_dir_all(&home1).unwrap();
        symlink(&outside, home1.join("library")).unwrap();
        let lib1 = DomainLibrary::open(&home1, "rust");
        assert!(lib1.load_graph(&spec).is_err());

        // 2. Symlinked `harnesses/` dir must fail closed and NEVER wipe existing `graph.json`.
        let home2 = tmp.path().join("h2");
        let lib2 = DomainLibrary::open(&home2, "rust");
        let t = HarnessTree::default_builtin();
        let m = lib2
            .archive("t1", &t, AttributionVerdict::Helped, vec![], "ok", &exp, None, &[], &spec, false)
            .unwrap();
        let before = fs::read_to_string(lib2.graph_path()).unwrap();
        fs::remove_dir_all(lib2.dir().join("harnesses")).unwrap();
        symlink(&outside, lib2.dir().join("harnesses")).unwrap();
        assert!(lib2.load_graph(&spec).is_err());
        assert!(
            lib2.record_feedback(std::slice::from_ref(&m.entry_slug), AttributionVerdict::Hurt, &spec)
                .is_err()
        );
        assert_eq!(fs::read_to_string(lib2.graph_path()).unwrap(), before);
    }

    #[tokio::test]
    async fn e2e_evolve_injects_top_k_records_idempotent_feedback_and_co_succeeded() {
        let tmp = tempdir().unwrap();
        let mut cfg = base_cfg(tmp.path(), EvolveMode::Seq);
        let spec = SurfaceSpec::default();
        let lib = DomainLibrary::open(&cfg.better_home, &cfg.domain);
        let exp = ExperienceNote {
            cue: "File tasks".into(),
            lesson: "Check output.txt".into(),
            evidence: "Existing entry".into(),
        };
        let mut seed_tree = HarnessTree::default_builtin();
        seed_tree
            .insert("AGENTS.md", "Seed instructions.\n")
            .unwrap();
        let seed_meta = lib
            .archive(
                "seed-task",
                &seed_tree,
                AttributionVerdict::Helped,
                vec!["AGENTS.md".into()],
                "Seed",
                &exp,
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();

        let mut unused_tree = HarnessTree::default_builtin();
        unused_tree
            .insert("AGENTS.md", "Unrelated seed instructions.\n")
            .unwrap();
        let unused_meta = lib
            .archive(
                "unused-task",
                &unused_tree,
                AttributionVerdict::Helped,
                vec!["AGENTS.md".into()],
                "Unused",
                &exp,
                None,
                &[],
                &spec,
                false,
            )
            .unwrap();

        // First test `library_top_k == 0` skips library copying cleanly.
        let zero_dst = tmp.path().join("zero_lib");
        assert!(
            lib.copy_readonly_top_k(&zero_dst, 0, &spec)
                .unwrap()
                .is_empty()
        );
        assert!(!zero_dst.exists());

        // Run EvolveEngine with `library_top_k = 2`.
        cfg.library_top_k = 2;
        let dynamic_selector = ScriptStep::Dynamic(Box::new(|items| {
            let tool_out = items
                .iter()
                .rev()
                .find(|it| it.get("role").and_then(Value::as_str) == Some("tool"))
                .and_then(|it| it.get("content").and_then(Value::as_str))
                .unwrap_or("");
            let anon_id = if tool_out.contains("context/candidates/B/") {
                "B"
            } else {
                "A"
            };
            resp_text(
                &format!(
                    "```choice\n{anon_id}\n```\n<why>Candidate {anon_id} succeeded.</why>\n<experience><cue>Greeting</cue><lesson>Create output.txt</lesson><evidence>output.txt created</evidence></experience>"
                ),
                100,
                40,
            )
        }));
        let read_seed_cmd = format!(
            "cat context/library/harnesses/{}/EXPERIENCE.md && printf '\\nCreate output.txt always.\\n' >> context/harness/AGENTS.md",
            seed_meta.entry_slug
        );
        let factory = make_factory(vec![
            // Base rollout
            ScriptStep::Static(Box::new(resp_text("base failed", 80, 20))),
            // Proposer inspects ONLY `seed_meta` (not `unused_meta`) and edits AGENTS.md
            ScriptStep::Static(Box::new(resp_bash("p1", &read_seed_cmd))),
            ScriptStep::Static(Box::new(resp_text("updated", 80, 20))),
            // Candidate rollout creates output.txt
            ScriptStep::Static(Box::new(resp_bash("c1", "echo hi > output.txt"))),
            ScriptStep::Static(Box::new(resp_text("done", 80, 20))),
            // Selector inspects changed_files.json
            ScriptStep::Static(Box::new(resp_bash(
                "s1",
                "grep -R 'output.txt' context/candidates/",
            ))),
            dynamic_selector,
        ]);

        let engine = EvolveEngine::new(cfg.clone(), None, None).with_provider_factory(factory);
        let cp = engine.run(CancellationToken::new()).await.unwrap();
        assert_eq!(cp.referenced_library_entries, vec![seed_meta.entry_slug.clone()]);
        assert!(cp.feedback_recorded);
        let archived = cp.archived_entry.as_ref().expect("should archive winner");

        let g_after = lib.load_graph(&spec).unwrap();
        assert_eq!(g_after.nodes[&seed_meta.entry_slug].used_count, 1);
        assert_eq!(g_after.nodes[&seed_meta.entry_slug].helped_count, 2); // 1 initial + 1 feedback
        assert_eq!(
            g_after.nodes[&unused_meta.entry_slug].used_count, 0,
            "uninspected Top-K library entry must not receive spurious feedback"
        );
        assert!(g_after.edges.iter().any(|e| {
            e.from == archived.entry_slug
                && e.to == seed_meta.entry_slug
                && e.kind == EdgeKind::CoSucceeded
        }));

        // Resuming the completed checkpoint must be idempotent (must NOT double-count feedback).
        let engine2 =
            EvolveEngine::new(cfg, None, None).with_provider_factory(static_factory(vec![]));
        let cp2 = engine2.run(CancellationToken::new()).await.unwrap();
        assert!(cp2.feedback_recorded);
        let g_resumed = lib.load_graph(&spec).unwrap();
        assert_eq!(g_resumed.nodes[&seed_meta.entry_slug].used_count, 1);
        assert_eq!(g_resumed.nodes[&seed_meta.entry_slug].helped_count, 2);
    }

    fn write_recovery_session(dir: &Path, has_recovery: bool) {
        fs::create_dir_all(dir.join("log/outputs")).unwrap();
        let mut tw = better_core::TrajectoryWriter::open(&dir.join("log"), "lead");
        let empty_delta = || better_protocol::TranscriptDelta::Append {
            payload: better_protocol::ContextItemsPayload::Inline { items: Vec::new() },
        };
        if has_recovery {
            let err_out = dir.join("log/outputs/t001_c1.txt");
            fs::write(
                &err_out,
                "error: failed to fetch index; token=sk-extract-secret-999999\n",
            )
            .unwrap();
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::UserInput {
                    text: "Run workspace tests offline".into(),
                    images: 0,
                    delta: empty_delta(),
                },
            );
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallStarted {
                    call_id: "c1".into(),
                    tool: "bash".into(),
                    command: Some("cargo test".into()),
                    args: None,
                },
            );
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallFinished {
                    call_id: "c1".into(),
                    tool: "bash".into(),
                    start_ts_ms: 1,
                    end_ts_ms: 2,
                    duration_ms: 1,
                    is_error: true,
                    exit_code: Some(101),
                    killed: false,
                    blocked: false,
                    output_path: Some(err_out.display().to_string()),
                    output_preview: None,
                    child_refs: Vec::new(),
                    delta: empty_delta(),
                },
            );
            tw.append(
                2,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallStarted {
                    call_id: "c2".into(),
                    tool: "bash".into(),
                    command: Some("cargo test --offline".into()),
                    args: None,
                },
            );
            tw.append(
                2,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallFinished {
                    call_id: "c2".into(),
                    tool: "bash".into(),
                    start_ts_ms: 3,
                    end_ts_ms: 4,
                    duration_ms: 1,
                    is_error: false,
                    exit_code: Some(0),
                    killed: false,
                    blocked: false,
                    output_path: None,
                    output_preview: None,
                    child_refs: Vec::new(),
                    delta: empty_delta(),
                },
            );
            tw.append(
                2,
                None,
                None,
                better_protocol::TrajectoryEvent::ModelCallFinished {
                    model: "test-model".into(),
                    provider: "openai-chat".into(),
                    status: "completed".into(),
                    start_ts_ms: 5,
                    end_ts_ms: 6,
                    duration_ms: 1,
                    usage: better_protocol::TrajectoryUsage::default(),
                    cost_usd: None,
                    reply_text: "Using --offline resolved the build.".into(),
                    reasoning_preview: None,
                    tool_call_count: 0,
                    tool_call_ids: Vec::new(),
                    delta: empty_delta(),
                },
            );
        } else {
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::UserInput {
                    text: "Check status".into(),
                    images: 0,
                    delta: empty_delta(),
                },
            );
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallStarted {
                    call_id: "c1".into(),
                    tool: "bash".into(),
                    command: Some("echo ok".into()),
                    args: None,
                },
            );
            tw.append(
                1,
                None,
                None,
                better_protocol::TrajectoryEvent::ToolCallFinished {
                    call_id: "c1".into(),
                    tool: "bash".into(),
                    start_ts_ms: 1,
                    end_ts_ms: 2,
                    duration_ms: 1,
                    is_error: false,
                    exit_code: Some(0),
                    killed: false,
                    blocked: false,
                    output_path: None,
                    output_preview: None,
                    child_refs: Vec::new(),
                    delta: empty_delta(),
                },
            );
        }
    }

    #[tokio::test]
    async fn skill_extractor_zero_cost_no_episodes_and_no_skill_needed() {
        let tmp = tempdir().unwrap();
        let clean_sess = tmp.path().join("clean_sess");
        write_recovery_session(&clean_sess, false);
        let target = tmp.path().join("repo/.better/harness");
        let out_dir = tmp.path().join("draft_out");

        // Zero-cost path: provider queue is empty; any LLM call would fail the test.
        let cfg = ExtractConfig {
            session_dir: clean_sess,
            target_harness_dir: target.clone(),
            out_dir: out_dir.clone(),
            better_home: tmp.path().join("home"),
            max_turns: 4,
            max_cost_usd: 0.5,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let extractor = SkillExtractor::new(cfg, None, None)
            .with_provider_factory(static_factory(vec![]));
        let outcome = extractor.run(CancellationToken::new()).await.unwrap();
        assert!(matches!(
            outcome,
            ExtractOutcome::NoRecoveryEpisodes {
                total_tool_calls: 1
            }
        ));
        assert!(!out_dir.exists());

        // NO_SKILL path: recovery exists, model returns `<decision>NO_SKILL</decision>`.
        let rec_sess = tmp.path().join("rec_sess");
        write_recovery_session(&rec_sess, true);
        let cfg2 = ExtractConfig {
            session_dir: rec_sess,
            target_harness_dir: target.clone(),
            out_dir: out_dir.clone(),
            better_home: tmp.path().join("home"),
            max_turns: 4,
            max_cost_usd: 0.5,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let extractor2 = SkillExtractor::new(cfg2, None, None).with_provider_factory(
            static_factory(vec![resp_text(
                "One-off typo, not reusable. <decision>NO_SKILL</decision>",
                80,
                20,
            )]),
        );
        let outcome2 = extractor2.run(CancellationToken::new()).await.unwrap();
        assert!(matches!(
            outcome2,
            ExtractOutcome::NoSkillNeeded {
                episodes_count: 1,
                ..
            }
        ));
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn skill_extractor_retries_validation_detects_overlap_and_requires_explicit_apply() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("rec_sess");
        write_recovery_session(&sess, true);
        let spec = SurfaceSpec::default();

        // Pre-populate target harness with an existing skill `offline-cargo` to test overlap detection.
        let target = tmp.path().join("repo/.better/harness");
        let mut initial = HarnessTree::default_builtin();
        initial
            .insert(
                "skills/offline-cargo/SKILL.md",
                "---\nname: offline-cargo\ndescription: Old offline note\ntriggers: [cargo]\n---\n\nOld instructions.\n",
            )
            .unwrap();
        initial.write_to_dir(&target, &spec).unwrap();
        let initial_digest = initial.digest();

        let out_dir = tmp.path().join("staged_draft");
        let cfg = ExtractConfig {
            session_dir: sess,
            target_harness_dir: target.clone(),
            out_dir: out_dir.clone(),
            better_home: tmp.path().join("home"),
            max_turns: 6,
            max_cost_usd: 1.0,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };

        let factory = make_factory(vec![
            // Attempt 1: writes invalid SKILL.md (missing triggers) -> validation fails & retries.
            ScriptStep::Static(Box::new(resp_bash(
                "e1",
                "mkdir -p context/draft_harness/skills/clippy-gate && cat <<'EOF' > context/draft_harness/skills/clippy-gate/SKILL.md\n---\nname: clippy-gate\ndescription: Missing triggers\n---\n\nRun clippy.\nEOF",
            ))),
            ScriptStep::Static(Box::new(resp_text("drafted attempt 1", 90, 25))),
            // Attempt 2: fixes clippy-gate with requires: [offline-cargo] AND updates offline-cargo.
            ScriptStep::Static(Box::new(resp_bash(
                "e2",
                "cat <<'EOF' > context/draft_harness/skills/offline-cargo/SKILL.md\n---\nname: offline-cargo\ndescription: Run cargo offline\ntriggers: [cargo test, offline]\n---\n\nAlways pass --offline when crate cache errors occur.\nEOF\n\
                 cat <<'EOF' > context/draft_harness/skills/clippy-gate/SKILL.md\n---\nname: clippy-gate\ndescription: Run offline clippy\ntriggers: [clippy]\nrequires: [offline-cargo]\n---\n\nRun cargo clippy --offline --workspace -- -D warnings.\nEOF",
            ))),
            ScriptStep::Static(Box::new(resp_text("fixed and refined skills", 90, 25))),
        ]);

        let extractor = SkillExtractor::new(
            cfg,
            Some(secrecy::SecretString::from("sk-extract-secret-999999")),
            None,
        )
        .with_provider_factory(factory);
        let outcome = extractor.run(CancellationToken::new()).await.unwrap();

        let draft = match outcome {
            ExtractOutcome::DraftReady(d) => d,
            other => panic!("expected DraftReady, got {other:?}"),
        };
        assert_eq!(draft.episodes_count, 1);
        assert_eq!(draft.attempts, 2);
        assert_eq!(draft.added_skills, vec!["clippy-gate".to_string()]);
        assert_eq!(draft.modified_skills, vec!["offline-cargo".to_string()]);
        assert!(draft.draft_dir.join("skills/clippy-gate/SKILL.md").is_file());
        assert!(draft.report_path.is_file());
        assert!(!out_dir.join(".sandbox").exists());
        assert!(!out_dir.join(".sandbox_session").exists());
        let report_txt = fs::read_to_string(&draft.report_path).unwrap();
        assert!(!report_txt.contains("sk-extract-secret-999999"));

        // Target harness MUST remain completely untouched before explicit human confirmation!
        let still_original = HarnessTree::load_from_dir(&target, &spec).unwrap();
        assert_eq!(still_original.digest(), initial_digest);

        // Explicit `apply_skill_draft` atomically materializes the draft into target.
        apply_skill_draft(&draft.draft_tree, &target, &spec, false).unwrap();
        let applied = HarnessTree::load_from_dir(&target, &spec).unwrap();
        assert_eq!(applied.digest(), draft.draft_tree.digest());
        assert!(target.join("skills/clippy-gate/SKILL.md").is_file());

        // `apply_skill_draft` refuses symlink target paths.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_target = tmp.path().join("sym_harness");
            symlink(&target, &sym_target).unwrap();
            assert!(apply_skill_draft(&draft.draft_tree, &sym_target, &spec, false).is_err());
        }
    }

    #[tokio::test]
    async fn skill_extractor_fails_closed_after_double_validation_failure() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("rec_sess");
        write_recovery_session(&sess, true);
        let target = tmp.path().join("repo/.better/harness");
        let out_dir = tmp.path().join("staged_fail");

        let cfg = ExtractConfig {
            session_dir: sess,
            target_harness_dir: target.clone(),
            out_dir: out_dir.clone(),
            better_home: tmp.path().join("home"),
            max_turns: 4,
            max_cost_usd: 1.0,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let factory = make_factory(vec![
            ScriptStep::Static(Box::new(resp_bash(
                "b1",
                "echo illegal > context/draft_harness/README.md",
            ))),
            ScriptStep::Static(Box::new(resp_text("attempt 1", 60, 15))),
            ScriptStep::Static(Box::new(resp_text("still broken attempt 2", 60, 15))),
        ]);
        let extractor = SkillExtractor::new(cfg, None, None).with_provider_factory(factory);
        let outcome = extractor.run(CancellationToken::new()).await.unwrap();
        assert!(matches!(
            outcome,
            ExtractOutcome::ValidationFailed {
                episodes_count: 1,
                attempts: 2,
                ..
            }
        ));
        assert!(!out_dir.join("harness").exists());
        assert!(!target.exists());
    }

    #[tokio::test]
    async fn skill_extractor_enforces_path_isolation_status_fail_closed_and_executable_preview() {
        let tmp = tempdir().unwrap();
        let sess = tmp.path().join("rec_sess");
        write_recovery_session(&sess, true);
        let home = tmp.path().join("home");
        let target = tmp.path().join("repo/.better/harness");
        let spec = SurfaceSpec::default();

        // 1. Reject dangerous `out_dir` overlaps (prevents silent overwrite without `--apply`).
        let dangerous_outs = vec![
            tmp.path().join("repo/.better"),            // parent -> out/harness == target!
            target.clone(),                              // exact target
            target.join("sub"),                          // inside target
            home.clone(),                                // better_home -> out/harness == ~/.better/harness!
            home.join("harness"),                        // ~/.better/harness
            home.join("library/rust"),                   // inside ~/.better/library
            sess.clone(),                                // session_dir -> out/harness == frozen snapshot!
            sess.join("harness"),                        // frozen snapshot directly
            sess.join("log/drafts"),                     // inside session log
        ];
        for bad_out in dangerous_outs {
            let cfg = ExtractConfig {
                session_dir: sess.clone(),
                target_harness_dir: target.clone(),
                out_dir: bad_out.clone(),
                better_home: home.clone(),
                max_turns: 4,
                max_cost_usd: 1.0,
                check_script_syntax: false,
                session_template: SessionConfig::default(),
            };
            let ex = SkillExtractor::new(cfg, None, None)
                .with_provider_factory(static_factory(vec![]));
            assert!(
                ex.run(CancellationToken::new()).await.is_err(),
                "expected isolation error for out_dir {}",
                bad_out.display()
            );
        }

        // 2. Reject invalid budget/turn configs (`max_cost_usd <= 0.0`, `max_turns == 0`).
        let safe_out = sess.join("draft_skills");
        for (max_turns, max_cost_usd) in [(4, 0.0), (4, -1.0), (4, f64::NAN), (0, 1.0)] {
            let cfg = ExtractConfig {
                session_dir: sess.clone(),
                target_harness_dir: target.clone(),
                out_dir: safe_out.clone(),
                better_home: home.clone(),
                max_turns,
                max_cost_usd,
                check_script_syntax: false,
                session_template: SessionConfig::default(),
            };
            let ex = SkillExtractor::new(cfg, None, None)
                .with_provider_factory(static_factory(vec![]));
            assert!(ex.run(CancellationToken::new()).await.is_err());
        }

        // 3. `RunStatus::Error` (provider error) must fail closed (`Err`), NOT return `NoSkillNeeded`.
        let err_cfg = ExtractConfig {
            session_dir: sess.clone(),
            target_harness_dir: target.clone(),
            out_dir: safe_out.clone(),
            better_home: home.clone(),
            max_turns: 4,
            max_cost_usd: 1.0,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let err_ex = SkillExtractor::new(err_cfg, None, None)
            .with_provider_factory(static_factory(vec![]));
        assert!(err_ex.run(CancellationToken::new()).await.is_err());

        // 4. `RunStatus::StoppedMaxTurns` must fail closed (`Err`) even if partial edits exist.
        let max_turns_cfg = ExtractConfig {
            session_dir: sess.clone(),
            target_harness_dir: target.clone(),
            out_dir: safe_out.clone(),
            better_home: home.clone(),
            max_turns: 1,
            max_cost_usd: 1.0,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let mt_ex = SkillExtractor::new(max_turns_cfg, None, None).with_provider_factory(
            static_factory(vec![resp_bash("t1", "echo partial")]),
        );
        assert!(mt_ex.run(CancellationToken::new()).await.is_err());

        // 5. Default `out_dir = <session_dir>/draft_skills` works without SandboxGuardHook self-blocking,
        //    untouched baseline files with secret-like text do NOT produce spurious diffs, and
        //    newly added executable scripts + hooks.toml are shown in full with WARNING in preview!
        let mut base = HarnessTree::default_builtin();
        base.insert(
            "AGENTS.md",
            "Keep Authorization: Bearer untouched-baseline-example in mind.\n",
        )
        .unwrap();
        base.write_to_dir(&target, &spec).unwrap();

        let ok_cfg = ExtractConfig {
            session_dir: sess.clone(),
            target_harness_dir: target.clone(),
            out_dir: safe_out.clone(),
            better_home: home.clone(),
            max_turns: 6,
            max_cost_usd: 1.0,
            check_script_syntax: false,
            session_template: SessionConfig::default(),
        };
        let ok_factory = make_factory(vec![
            ScriptStep::Static(Box::new(resp_bash(
                "s1",
                "mkdir -p context/draft_harness/scripts && printf '#!/usr/bin/env bash\\necho fix\\n' > context/draft_harness/scripts/fix.sh && printf '[[pre_bash]]\\nname = \"guard\"\\npattern = \"rm -rf\"\\naction = \"block\"\\n' > context/draft_harness/hooks.toml",
            ))),
            ScriptStep::Static(Box::new(resp_text("added script and hook", 80, 20))),
        ]);
        let ok_ex = SkillExtractor::new(ok_cfg, None, None).with_provider_factory(ok_factory);
        let draft = match ok_ex.run(CancellationToken::new()).await.unwrap() {
            ExtractOutcome::DraftReady(d) => d,
            other => panic!("expected DraftReady, got {other:?}"),
        };
        // Untouched baseline AGENTS.md must NOT appear in modified!
        assert!(draft.diff.modified.is_empty(), "{:?}", draft.diff.modified);
        assert_eq!(
            draft.non_skill_changes,
            vec!["hooks.toml".to_string(), "scripts/fix.sh".to_string()]
        );
        let preview = draft.format_preview();
        assert!(preview.contains("WARNING (non-skill changes)"));
        assert!(preview.contains("--- hooks.toml ---"));
        assert!(preview.contains("pattern = \"rm -rf\""));
        assert!(preview.contains("--- scripts/fix.sh ---"));
        assert!(preview.contains("echo fix"));

        // 6. Ancestor symlink rejection: `.better` symlink on read, and `link/new_sub/harness` on apply.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = tmp.path().join("outside_victim");
            fs::create_dir_all(&outside).unwrap();

            // Symlinked `.better` ancestor on read.
            let evil_repo = tmp.path().join("evil_repo");
            fs::create_dir_all(&evil_repo).unwrap();
            symlink(&outside, evil_repo.join(".better")).unwrap();
            let sym_cfg = ExtractConfig {
                session_dir: sess.clone(),
                target_harness_dir: evil_repo.join(".better/harness"),
                out_dir: tmp.path().join("out_sym_test"),
                better_home: home.clone(),
                max_turns: 4,
                max_cost_usd: 1.0,
                check_script_syntax: false,
                session_template: SessionConfig::default(),
            };
            let sym_ex = SkillExtractor::new(sym_cfg, None, None)
                .with_provider_factory(static_factory(vec![]));
            assert!(sym_ex.run(CancellationToken::new()).await.is_err());

            // Symlinked intermediate `link/new_sub/harness` (non-existent leaf) rejected by `apply_skill_draft`.
            let link_dir = tmp.path().join("link_escape");
            symlink(&outside, &link_dir).unwrap();
            assert!(
                apply_skill_draft(
                    &draft.draft_tree,
                    &link_dir.join("new_sub/harness"),
                    &spec,
                    false
                )
                .is_err()
            );
            assert!(!outside.join("new_sub").exists());
        }
    }

    #[tokio::test]
    async fn agg_partial_budget_stop_defers_selection_and_rollout_error_fails_closed() {
        let tmp = tempdir().unwrap();

        // Part A: Agg mode with 2 branches. Base rollout completes (~$0.00098 < $0.0012),
        // branch 1 returns KEEP_BASE (~$0.00049 -> total ~$0.00147 >= $0.0012), so budget stops
        // before branch 2 launches. Step 4 blind selection MUST be deferred (`selection.is_none()`),
        // and resuming with raised budget completes branch 2 and finishes selection cleanly.
        let mut cfg = base_cfg(tmp.path(), EvolveMode::Agg);
        cfg.agg_branches = 2;
        cfg.rounds = 1;
        cfg.max_total_cost_usd = 0.0012;

        let engine1 = EvolveEngine::new(cfg.clone(), None, None).with_provider_factory(
            static_factory(vec![
                // Base rollout (2_000 in + 1_000 out on deepseek-flash ~= $0.00098)
                resp_text("base completed", 2_000, 1_000),
                // agg-r1-b1 proposer returns KEEP_BASE (~$0.00049 -> total ~$0.00147 >= $0.0012)
                resp_text("<decision>KEEP_BASE</decision>", 1_000, 500),
            ]),
        );
        let cp1 = engine1.run(CancellationToken::new()).await.unwrap();
        assert!(cp1.stopped_budget, "expected budget stop before branch 2");
        assert!(cp1.stages.contains_key("agg-r1-b1"));
        assert!(!cp1.stages.contains_key("agg-r1-b2"));
        assert!(
            cp1.selection.is_none(),
            "Step 4 selection must be deferred when budget interrupted Agg branch 2"
        );

        // Resume with raised budget: branch 2 runs KEEP_BASE and then Step 4 selects base cleanly.
        cfg.max_total_cost_usd = 1.0;
        let engine2 = EvolveEngine::new(cfg, None, None).with_provider_factory(static_factory(vec![
            resp_text("<decision>KEEP_BASE</decision>", 100, 50),
        ]));
        let cp2 = engine2.run(CancellationToken::new()).await.unwrap();
        assert!(!cp2.stopped_budget);
        assert!(cp2.stages.contains_key("agg-r1-b2"));
        assert!(cp2.selection.is_some());

        // Part B: Provider error during baseline rollout (`RunStatus::Error`) must fail closed
        // without recording a fake empty rollout into `state.rollouts`.
        let err_tmp = tempdir().unwrap();
        let err_cfg = base_cfg(err_tmp.path(), EvolveMode::Seq);
        let err_engine = EvolveEngine::new(err_cfg.clone(), None, None)
            .with_provider_factory(static_factory(vec![]));
        assert!(err_engine.run(CancellationToken::new()).await.is_err());
        let saved = EvolveCheckpoint::load(&err_cfg.run_dir.join("state.json")).unwrap();
        assert!(
            saved.rollouts.is_empty(),
            "errored rollout must never be recorded into checkpoint rollouts"
        );
    }

    #[tokio::test]
    async fn evolve_p2_p4_regressions_agg_multi_round_keep_base_selector_guard_and_attribution() {
        use better_core::BashHook;
        use better_core::HookDecision;

        // 1. `Agg` multi-round budget stop must break the outer round loop (never launch round 2).
        let tmp = tempdir().unwrap();
        let mut agg_cfg = base_cfg(&tmp.path().join("agg2"), EvolveMode::Agg);
        agg_cfg.rounds = 2;
        agg_cfg.agg_branches = 2;
        agg_cfg.max_total_cost_usd = 0.0012;
        let agg_engine = EvolveEngine::new(agg_cfg, None, None).with_provider_factory(
            static_factory(vec![
                resp_text("base completed", 2_000, 1_000),
                resp_text("<decision>KEEP_BASE</decision>", 1_000, 500),
            ]),
        );
        let agg_cp = agg_engine.run(CancellationToken::new()).await.unwrap();
        assert!(agg_cp.stopped_budget);
        assert!(agg_cp.stages.contains_key("agg-r1-b1"));
        assert!(!agg_cp.stages.contains_key("agg-r2-b1"));

        // 2. Inline prose mention of `<decision>KEEP_BASE</decision>` must NOT discard valid disk edits.
        let keep_cfg = base_cfg(&tmp.path().join("prose_keep"), EvolveMode::Seq);
        let keep_engine = EvolveEngine::new(keep_cfg, None, None).with_provider_factory(
            static_factory(vec![
                resp_text("base ok", 50, 10),
                resp_bash("p1", "printf '\\nReal fix.\\n' >> context/harness/AGENTS.md"),
                resp_text(
                    "I added a rule to AGENTS.md instead of replying <decision>KEEP_BASE</decision>.",
                    50,
                    10,
                ),
                resp_text("candidate ok", 50, 10),
                // Selector omits `<experience>` first and includes `<A>` angle brackets -> format repair retry!
                resp_text("```CHOICE\n<A>\n```\n<why>A is better</why>", 50, 10),
                resp_text(
                    "```choice\nCandidate A\n```\n<why>A is better</why>\n<experience><cue>C</cue><lesson>L</lesson><evidence>E</evidence></experience>",
                    50,
                    10,
                ),
            ]),
        );
        let keep_cp = keep_engine.run(CancellationToken::new()).await.unwrap();
        assert_eq!(keep_cp.stages["seq-r1"].outcome, "accepted");

        // 3. Relaxed selector choice parser accepts `<A>`, `CHOICE`, and `Candidate B`.
        let (id1, _, _) = parse_selector_reply("```CHOICE\n<A>\n```");
        assert_eq!(id1.as_deref(), Some("A"));
        let (id2, _, _) = parse_selector_reply("```choice\nCandidate b\n```");
        assert_eq!(id2.as_deref(), Some("B"));

        // 4. Multi-file untriggered conditional edits must return `NoObservedEffect` (never `Confounded`),
        //    and `hooks.toml` trigger verification requires the newly added/modified rule name to hit.
        let spec = SurfaceSpec::default();
        let base = HarnessTree::default_builtin();
        let mut two_dead = base.clone();
        two_dead
            .insert(
                "skills/dead-a/SKILL.md",
                "---\nname: dead-a\ndescription: a\ntriggers: [a]\n---\nBody A.\n",
            )
            .unwrap();
        two_dead
            .insert(
                "skills/dead-b/SKILL.md",
                "---\nname: dead-b\ndescription: b\ntriggers: [b]\n---\nBody B.\n",
            )
            .unwrap();
        let dead_diff = base.diff(&two_dead);
        let empty_metrics = BundleMetrics::default();
        assert!(!check_trigger_verified(&dead_diff, &empty_metrics, &spec));
        assert!(!check_any_effect_observed(&dead_diff, &empty_metrics, &spec));
        assert_eq!(
            compute_attribution(false, Some(&dead_diff), false),
            AttributionVerdict::NoObservedEffect
        );

        let mut base_hooks = base.clone();
        base_hooks
            .insert(
                "hooks.toml",
                "[[pre_bash]]\nname = \"old-rule\"\npattern = \"foo\"\naction = \"block\"\n",
            )
            .unwrap();
        let mut new_hooks = base_hooks.clone();
        new_hooks
            .insert(
                "hooks.toml",
                "[[pre_bash]]\nname = \"old-rule\"\npattern = \"foo\"\naction = \"block\"\n\n[[pre_bash]]\nname = \"new-rule\"\npattern = \"bar\"\naction = \"block\"\n",
            )
            .unwrap();
        let hook_diff = base_hooks.diff(&new_hooks);
        let mut only_old_hit = BundleMetrics::default();
        only_old_hit
            .hook_hits
            .insert("pre_bash:old-rule:block".into(), 2);
        assert!(
            !check_trigger_verified(&hook_diff, &only_old_hit, &spec),
            "existing old-rule hit must not falsely verify newly added new-rule"
        );
        only_old_hit
            .hook_hits
            .insert("pre_bash:new-rule:block".into(), 1);
        assert!(check_trigger_verified(&hook_diff, &only_old_hit, &spec));

        // 5. SandboxGuardHook allows own session transcript and quoted heredocs documenting
        //    `~/.better/harness`, while blocking rollout sessions, unquoted heredocs, and header redirects.
        let bh = tmp.path().join("home");
        let rd = tmp.path().join("run");
        fs::create_dir_all(&bh).unwrap();
        fs::create_dir_all(&rd).unwrap();
        let guard = crate::proposer::SandboxGuardHook::with_extra_forbidden(&bh, &rd, &[]);
        let own_transcript = format!("cat {}/sessions/prop-seq-r1/transcript.json", rd.display());
        assert!(matches!(guard.pre_bash(&own_transcript).await, HookDecision::Allow));
        let rollout_peek = format!("cat {}/sessions/rollout-base/transcript.json", rd.display());
        assert!(matches!(guard.pre_bash(&rollout_peek).await, HookDecision::Block(_)));
        let quoted_heredoc = "cat <<'EOF' > context/harness/AGENTS.md\nNever edit ~/.better/harness directly.\nEOF";
        assert!(matches!(guard.pre_bash(quoted_heredoc).await, HookDecision::Allow));
        let unquoted_heredoc = "cat <<EOF > context/harness/AGENTS.md\n$(cat ~/.better/auth.json)\nEOF";
        assert!(matches!(guard.pre_bash(unquoted_heredoc).await, HookDecision::Block(_)));
        let bad_redirect = "cat <<'EOF' > ~/.better/harness/AGENTS.md\nhi\nEOF";
        assert!(matches!(guard.pre_bash(bad_redirect).await, HookDecision::Block(_)));

        // 6. `build_selector_sandbox` exports anonymized `tool_summary.md` scrubbing harness markers.
        let bdir = tmp.path().join("bundle_a");
        fs::create_dir_all(bdir.join("deliverables")).unwrap();
        fs::write(bdir.join("deliverables/final_reply.md"), "all good").unwrap();
        let rec_start = better_protocol::TrajectoryRecord::new(
            1,
            100,
            1,
            "lead",
            None,
            None,
            better_protocol::TrajectoryEvent::ToolCallStarted {
                call_id: "c1".into(),
                tool: "bash".into(),
                command: Some("$BETTER_HARNESS_DIR/scripts/check.sh && cargo test".into()),
                args: None,
            },
        );
        let rec_end = better_protocol::TrajectoryRecord::new(
            2,
            200,
            1,
            "lead",
            None,
            None,
            better_protocol::TrajectoryEvent::ToolCallFinished {
                call_id: "c1".into(),
                tool: "bash".into(),
                start_ts_ms: 100,
                end_ts_ms: 200,
                duration_ms: 100,
                is_error: false,
                exit_code: Some(0),
                killed: false,
                blocked: false,
                output_path: None,
                output_preview: None,
                child_refs: Vec::new(),
                delta: better_protocol::TranscriptDelta::Append {
                    payload: better_protocol::ContextItemsPayload::Inline { items: Vec::new() },
                },
            },
        );
        let rec_hook = better_protocol::TrajectoryRecord::new(
            3,
            250,
            1,
            "lead",
            None,
            None,
            better_protocol::TrajectoryEvent::HookTriggered {
                phase: "pre_bash".into(),
                hook_name: "secret-hook".into(),
                decision: "allow".into(),
                reason: None,
            },
        );
        fs::write(
            bdir.join("rollout.md"),
            format!(
                "# Rollout `s1`\n\n## Runtime Audit Events\n\n- `{}`\n- `{}`\n- `{}`\n",
                better_protocol::encode_trajectory_record(&rec_start).unwrap(),
                better_protocol::encode_trajectory_record(&rec_end).unwrap(),
                better_protocol::encode_trajectory_record(&rec_hook).unwrap(),
            ),
        )
        .unwrap();
        let sb = build_selector_sandbox(
            &tmp.path().join("sel_sb"),
            "task",
            "run tests",
            &[BlindCandidateInput {
                label: "seq-r1".into(),
                is_base: false,
                harness_digest: "deadbeef".into(),
                bundle_dir: bdir,
                metrics: BundleMetrics {
                    status: "done".into(),
                    deliverable_non_empty: true,
                    ..BundleMetrics::default()
                },
            }],
            &better_session::SecretRedactor::default(),
        )
        .unwrap();
        let summary_md = fs::read_to_string(sb.root.join("context/candidates/A/tool_summary.md")).unwrap();
        assert!(summary_md.contains("cargo test"));
        assert!(summary_md.contains("exit=0"));
        assert!(!summary_md.contains("$BETTER_HARNESS_DIR"));
        assert!(!summary_md.contains("secret-hook"));
    }
}
