//! Shared TTY-free core execution logic for slash commands common to both `better-cli` (REPL)
//! and `better-tui`: `/model`, `/goal`, `/loop`, and `/trust`.
//!
//! Keeping parsing, validation, state transitions, and context updates in one place prevents
//! subtle behavioral drift between interactive REPL and full-screen TUI sessions and enables
//! direct headless contract testing.

use better_providers::ProviderKind;

use crate::auth::{service_preset, service_presets};
use crate::completion::SkillCatalog;
use crate::goal::{
    GoalCommand, GoalStatus, GoalSteeringAction, GoalStore, MAX_GOAL_TURNS,
    build_objective_updated_prompt, parse_goal_command,
};
use crate::schedule::{CronStore, CronTask, DEFAULT_MAX_AGE_DAYS, LoopCommand, parse_loop_command};
use crate::text::{sanitize_terminal_compact, truncate_display_width};

fn compact_preview(raw: &str, max_width: usize) -> String {
    truncate_display_width(&sanitize_terminal_compact(raw), max_width)
}

/// Resolved `/model` switch payload ready to be wrapped in `ClientCommand::SwitchModel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModelSwitch {
    pub model: String,
    pub provider: Option<String>,
    pub api_base: Option<String>,
    pub api_key_env: Option<String>,
}

/// Parse `/model <model|preset> [provider|preset]` consistently across REPL and TUI.
///
/// - Returns `Ok(None)` when no target argument was supplied (`parts.len() < 2`).
/// - Rejects unknown explicit provider arguments rather than forwarding invalid provider names.
pub fn resolve_model_switch(parts: &[&str]) -> std::result::Result<Option<ResolvedModelSwitch>, String> {
    if parts.len() < 2 {
        return Ok(None);
    }
    let target = parts[1].trim();
    if target.is_empty() {
        return Ok(None);
    }
    if let Some(preset) = service_preset(target) {
        return Ok(Some(ResolvedModelSwitch {
            model: preset.default_model.to_string(),
            provider: Some(preset.provider.as_str().to_string()),
            api_base: Some(preset.api_base.to_string()),
            api_key_env: Some(preset.api_key_env.to_string()),
        }));
    }
    if let Some(p_arg) = parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        if let Some(preset) = service_preset(p_arg) {
            return Ok(Some(ResolvedModelSwitch {
                model: target.to_string(),
                provider: Some(preset.provider.as_str().to_string()),
                api_base: Some(preset.api_base.to_string()),
                api_key_env: Some(preset.api_key_env.to_string()),
            }));
        }
        if let Some(kind) = ProviderKind::parse(p_arg) {
            return Ok(Some(ResolvedModelSwitch {
                model: target.to_string(),
                provider: Some(kind.as_str().to_string()),
                api_base: Some(kind.default_api_base().to_string()),
                api_key_env: Some(kind.default_api_key_env().to_string()),
            }));
        }
        let available = service_presets()
            .iter()
            .map(|p| p.id)
            .collect::<Vec<_>>()
            .join("/");
        return Err(format!(
            "Unknown provider `{p_arg}` (supported: {available}; protocols: openai-chat/openai-responses/anthropic)"
        ));
    }
    Ok(Some(ResolvedModelSwitch {
        model: target.to_string(),
        provider: None,
        api_base: None,
        api_key_env: None,
    }))
}

/// Structured outcome of executing `/goal <args>` against a session's [`GoalStore`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalCommandOutcome {
    /// Human-readable message for terminal output or TUI transcript notice.
    pub message: String,
    /// Short summary suitable for a TUI status toast.
    pub toast: String,
    /// Whether this notice indicates a warning/limit rather than a routine info update.
    pub is_warning: bool,
    /// Whether the caller should re-baseline its tracked goal token counter from live meter tokens.
    pub rebaseline_tokens: bool,
    /// Optional steering prompt that the caller should submit immediately to the lead agent.
    pub submit_prompt: Option<String>,
}

/// Execute `/goal <rest_args>` against `goal_store` using a single authoritative state machine
/// shared by REPL and TUI. When `skill_catalog` is provided, `/skill-name` references in the
/// active objective (never abandoned previous objectives) are expanded cleanly inside the
/// steering block.
pub fn execute_goal_command(
    goal_store: &GoalStore,
    rest_args: &str,
    lead_busy: bool,
    skill_catalog: Option<&SkillCatalog>,
) -> std::result::Result<GoalCommandOutcome, String> {
    let cmd = parse_goal_command(rest_args).map_err(|e| e.to_string())?;
    match cmd {
        GoalCommand::Status => Ok(GoalCommandOutcome {
            message: goal_store.format_status(),
            toast: "Printed Goal status to transcript".to_string(),
            is_warning: false,
            rebaseline_tokens: false,
            submit_prompt: None,
        }),
        GoalCommand::Clear => {
            let msg = if goal_store.clear() {
                "Goal cleared."
            } else {
                "No active goal to clear."
            };
            Ok(GoalCommandOutcome {
                message: msg.to_string(),
                toast: msg.to_string(),
                is_warning: false,
                rebaseline_tokens: false,
                submit_prompt: None,
            })
        }
        GoalCommand::Pause => {
            let msg = if goal_store.pause().is_some() {
                "Goal paused. Run `/goal resume` to continue."
            } else {
                "No running goal to pause."
            };
            Ok(GoalCommandOutcome {
                message: msg.to_string(),
                toast: msg.to_string(),
                is_warning: false,
                rebaseline_tokens: false,
                submit_prompt: None,
            })
        }
        GoalCommand::Complete => {
            let msg = if goal_store.complete().is_some() {
                "Goal marked complete."
            } else {
                "No active goal to complete."
            };
            Ok(GoalCommandOutcome {
                message: msg.to_string(),
                toast: msg.to_string(),
                is_warning: false,
                rebaseline_tokens: false,
                submit_prompt: None,
            })
        }
        GoalCommand::Resume => {
            if goal_store
                .get()
                .is_some_and(|g| g.status == GoalStatus::MaxTurns)
            {
                let msg = format!(
                    "Goal reached max continuation turns ({MAX_GOAL_TURNS}). Run `/goal continue` to reset and continue."
                );
                return Ok(GoalCommandOutcome {
                    toast: msg.clone(),
                    message: msg,
                    is_warning: true,
                    rebaseline_tokens: false,
                    submit_prompt: None,
                });
            }
            let Some(goal) = goal_store.resume() else {
                let msg = "No paused or blocked goal to resume.".to_string();
                return Ok(GoalCommandOutcome {
                    toast: msg.clone(),
                    message: msg,
                    is_warning: false,
                    rebaseline_tokens: false,
                    submit_prompt: None,
                });
            };
            let resumed_msg = format!(
                "Goal resumed: {}",
                compact_preview(&goal.objective, 160)
            );
            Ok(steer_after_goal_activation(
                goal_store,
                lead_busy,
                skill_catalog,
                resumed_msg,
                "Resumed Goal execution".to_string(),
            ))
        }
        GoalCommand::Continue => {
            let Some(goal) = goal_store.continue_from_max_turns() else {
                let msg = "Current goal is not in max-turns state.".to_string();
                return Ok(GoalCommandOutcome {
                    toast: msg.clone(),
                    message: msg,
                    is_warning: false,
                    rebaseline_tokens: false,
                    submit_prompt: None,
                });
            };
            let reset_msg = format!(
                "Goal continuation counter reset (0/{MAX_GOAL_TURNS}). Continuing: {}",
                compact_preview(&goal.objective, 160)
            );
            Ok(steer_after_goal_activation(
                goal_store,
                lead_busy,
                skill_catalog,
                reset_msg,
                "Goal turn counter reset and resumed".to_string(),
            ))
        }
        GoalCommand::Set {
            objective,
            token_budget,
        } => {
            let (prev, goal) = goal_store
                .set(objective, token_budget)
                .map_err(|e| e.to_string())?;
            let budget_note = goal
                .token_budget
                .map(|b| format!(" (budget: {b} tokens)"))
                .unwrap_or_default();
            let expanded_obj = skill_catalog
                .map(|cat| cat.expand_skill_references(&goal.objective))
                .unwrap_or_else(|| goal.objective.clone());
            let steering = build_objective_updated_prompt(&expanded_obj, prev.as_deref());
            Ok(GoalCommandOutcome {
                message: format!(
                    "Goal set{budget_note}: {} (run `/goal status|pause|clear` or press Ctrl+C to pause)",
                    compact_preview(&goal.objective, 160)
                ),
                toast: "Goal started (/goal pause to pause)".to_string(),
                is_warning: false,
                rebaseline_tokens: true,
                submit_prompt: Some(steering),
            })
        }
    }
}

fn steer_after_goal_activation(
    goal_store: &GoalStore,
    _lead_busy: bool,
    skill_catalog: Option<&SkillCatalog>,
    default_message: String,
    default_toast: String,
) -> GoalCommandOutcome {
    match goal_store.next_steering_action() {
        Some(GoalSteeringAction::Continue {
            objective, prompt, ..
        }) => {
            let final_prompt = if let Some(cat) = skill_catalog {
                let expanded = cat.expand_skill_references(&objective);
                if let Some(skill_block) = expanded.strip_prefix(&objective)
                    && !skill_block.trim().is_empty()
                    && let Some(pos) = prompt.rfind("</goal-steering>")
                {
                    let mut p = String::with_capacity(prompt.len() + skill_block.len() + 2);
                    p.push_str(prompt[..pos].trim_end());
                    p.push_str(skill_block);
                    if !p.ends_with('\n') {
                        p.push('\n');
                    }
                    p.push_str("</goal-steering>");
                    p
                } else {
                    prompt
                }
            } else {
                prompt
            };
            GoalCommandOutcome {
                message: default_message,
                toast: default_toast,
                is_warning: false,
                rebaseline_tokens: true,
                submit_prompt: Some(final_prompt),
            }
        }
        Some(GoalSteeringAction::BudgetLimitWrapUp { prompt }) => GoalCommandOutcome {
            message: "Goal token budget reached — requesting final summary...".to_string(),
            toast: "Goal reached token budget; summarizing".to_string(),
            is_warning: false,
            rebaseline_tokens: true,
            submit_prompt: Some(prompt),
        },
        Some(GoalSteeringAction::MaxTurnsReached { max_turns }) => {
            let warn = format!(
                "Goal reached max continuation turns ({max_turns}). Run `/goal continue` to reset and continue."
            );
            GoalCommandOutcome {
                toast: warn.clone(),
                message: warn,
                is_warning: true,
                rebaseline_tokens: true,
                submit_prompt: None,
            }
        }
        None => {
            if goal_store
                .get()
                .is_some_and(|g| g.status == GoalStatus::BudgetLimited)
            {
                let warn = "Goal token budget is already exhausted. Run `/goal --budget <N> <objective>` to raise the budget or `/goal complete`.".to_string();
                GoalCommandOutcome {
                    toast: "Goal token budget already exhausted".to_string(),
                    message: warn,
                    is_warning: true,
                    rebaseline_tokens: true,
                    submit_prompt: None,
                }
            } else {
                GoalCommandOutcome {
                    message: default_message,
                    toast: default_toast,
                    is_warning: false,
                    rebaseline_tokens: true,
                    submit_prompt: None,
                }
            }
        }
    }
}

/// Structured outcome of executing `/loop <args>` against a session's [`CronStore`].
#[derive(Debug, Clone)]
pub enum LoopCommandOutcome {
    List {
        report: String,
    },
    Cleared {
        count: usize,
        message: String,
    },
    Deleted {
        id: String,
        found: bool,
        message: String,
    },
    Scheduled {
        task: CronTask,
        human_schedule: String,
        prompt: String,
        confirm_message: String,
    },
}

/// Execute `/loop <rest_args>` against `cron_store` consistently across REPL and TUI.
pub fn execute_loop_command(
    cron_store: &CronStore,
    rest_args: &str,
) -> std::result::Result<LoopCommandOutcome, String> {
    let cmd = parse_loop_command(rest_args).map_err(|e| e.to_string())?;
    match cmd {
        LoopCommand::List => Ok(LoopCommandOutcome::List {
            report: cron_store.format_list(),
        }),
        LoopCommand::Clear => {
            let count = cron_store.clear_all_checked().map_err(|e| e.to_string())?;
            Ok(LoopCommandOutcome::Cleared {
                count,
                message: format!("Cleared {count} scheduled loop(s)."),
            })
        }
        LoopCommand::Delete { id } => {
            let found = cron_store
                .delete_task_checked(&id)
                .map_err(|e| e.to_string())?;
            let safe_id = compact_preview(&id, 32);
            let message = if found {
                format!("Deleted scheduled loop `{safe_id}`.")
            } else {
                format!("Scheduled loop `{safe_id}` not found.")
            };
            Ok(LoopCommandOutcome::Deleted { id, found, message })
        }
        LoopCommand::Schedule {
            cron,
            human_schedule,
            prompt,
            durable,
            rounded_note,
        } => {
            let task = cron_store
                .add_task(&cron, &prompt, true, durable)
                .map_err(|e| e.to_string())?;
            let scope = if task.durable {
                "durable"
            } else {
                "session-only"
            };
            let extra = rounded_note
                .map(|n| format!(" ({n})"))
                .unwrap_or_default();
            let safe_id = compact_preview(&task.id, 24);
            let safe_cron = compact_preview(&task.cron, 40);
            let confirm_message = format!(
                "Scheduled loop `{safe_id}`: {human_schedule} (`{safe_cron}` · {scope} · expires after {DEFAULT_MAX_AGE_DAYS}d{extra}). Running first execution now (cancel: `/loop delete {safe_id}`)."
            );
            Ok(LoopCommandOutcome::Scheduled {
                task,
                human_schedule,
                prompt,
                confirm_message,
            })
        }
    }
}

/// Parse and sanitize `/rename <new name>` consistently across REPL and TUI.
///
/// - Returns `Ok(None)` when no name argument was supplied (caller should display current name & usage).
/// - Returns `Err(msg)` if the supplied argument becomes empty after control-character stripping.
pub fn parse_rename_command(rest_args: &str) -> std::result::Result<Option<String>, String> {
    let trimmed = rest_args.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let clean = better_core::title::sanitize_session_name(trimmed)
        .ok_or_else(|| "Session name must contain visible non-control characters.".to_string())?;
    Ok(Some(clean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::SecretRedactor;
    use crate::goal::GoalStatus;
    use tempfile::tempdir;

    #[test]
    fn resolve_model_switch_handles_presets_protocols_and_rejects_unknown_provider() {
        assert_eq!(resolve_model_switch(&["/model"]).unwrap(), None);

        let preset = resolve_model_switch(&["/model", "deepseek"])
            .unwrap()
            .unwrap();
        assert_eq!(preset.provider.as_deref(), Some("openai-chat"));
        assert!(preset.api_base.as_deref().unwrap().contains("deepseek.com"));

        let custom = resolve_model_switch(&["/model", "gpt-5.4", "openai"])
            .unwrap()
            .unwrap();
        assert_eq!(custom.model, "gpt-5.4");
        assert_eq!(custom.provider.as_deref(), Some("openai-responses"));
        assert_eq!(custom.api_key_env.as_deref(), Some("OPENAI_API_KEY"));

        let proto = resolve_model_switch(&["/model", "claude-opus-4-6", "anthropic"])
            .unwrap()
            .unwrap();
        assert_eq!(proto.model, "claude-opus-4-6");
        assert_eq!(proto.provider.as_deref(), Some("anthropic"));

        let model_only = resolve_model_switch(&["/model", "my-custom-model"])
            .unwrap()
            .unwrap();
        assert_eq!(model_only.model, "my-custom-model");
        assert!(model_only.provider.is_none());

        let err = resolve_model_switch(&["/model", "gpt-5.4", "bogus-provider"]).unwrap_err();
        assert!(err.contains("Unknown provider `bogus-provider`"));
    }

    #[test]
    fn execute_goal_command_handles_resume_max_turns_and_continue_budget_wrap_up() {
        let tmp = tempdir().unwrap();
        let goal_store = GoalStore::open_with_redactor(tmp.path(), SecretRedactor::default());

        let set_out =
            execute_goal_command(&goal_store, "--budget 100 Ship tests", false, None).unwrap();
        assert!(set_out.rebaseline_tokens);
        assert!(set_out.submit_prompt.is_some());

        let pause_out = execute_goal_command(&goal_store, "pause", false, None).unwrap();
        assert!(pause_out.message.contains("paused"));
        assert_eq!(goal_store.get().unwrap().status, GoalStatus::Paused);

        // Resume while idle generates a continuation steering prompt.
        let res_out = execute_goal_command(&goal_store, "resume", false, None).unwrap();
        assert!(res_out.submit_prompt.is_some());
        assert_eq!(goal_store.get().unwrap().status, GoalStatus::Active);

        // Drive turns to MAX_GOAL_TURNS so the goal enters MaxTurns.
        for _ in 0..=MAX_GOAL_TURNS {
            let _ = goal_store.next_steering_action();
        }
        assert_eq!(goal_store.get().unwrap().status, GoalStatus::MaxTurns);

        // `/goal resume` while in MaxTurns must warn and instruct `/goal continue`.
        let max_warn = execute_goal_command(&goal_store, "resume", false, None).unwrap();
        assert!(max_warn.is_warning);
        assert!(max_warn.submit_prompt.is_none());
        assert!(max_warn.message.contains("/goal continue"));

        // `/goal continue` resets turn counter and produces a continuation prompt.
        let cont_out = execute_goal_command(&goal_store, "continue", false, None).unwrap();
        assert!(cont_out.rebaseline_tokens);
        assert!(cont_out.submit_prompt.is_some());
        assert_eq!(goal_store.get().unwrap().status, GoalStatus::Active);

        // Exhaust the 100-token budget -> BudgetLimited. `/goal resume` must NOT bypass budget.
        goal_store.record_tokens(150);
        assert_eq!(goal_store.get().unwrap().status, GoalStatus::BudgetLimited);
        let blocked_resume = execute_goal_command(&goal_store, "resume", false, None).unwrap();
        assert!(blocked_resume.submit_prompt.is_none());
        assert!(blocked_resume.message.contains("No paused or blocked goal"));

        // Persisted Paused goal that already exhausted its budget must trigger BudgetLimitWrapUp
        // on `/goal resume` rather than continuing past its token cap.
        let mut persisted = goal_store.get().unwrap();
        persisted.status = GoalStatus::Paused;
        persisted.budget_limit_prompted = false;
        std::fs::write(
            tmp.path().join(".state").join("goal.json"),
            serde_json::to_vec_pretty(&persisted).unwrap(),
        )
        .unwrap();
        let reloaded_store = GoalStore::open_with_redactor(tmp.path(), SecretRedactor::default());
        let budget_out = execute_goal_command(&reloaded_store, "resume", false, None).unwrap();
        assert!(budget_out.message.contains("budget"));
        assert!(
            budget_out
                .submit_prompt
                .as_deref()
                .unwrap()
                .contains("token budget"),
            "expected budget wrap-up steering prompt"
        );
    }

    #[test]
    fn execute_loop_command_schedules_lists_deletes_and_clears() {
        let tmp = tempdir().unwrap();
        let cron_store = CronStore::open(tmp.path(), false, SecretRedactor::default());

        let sched = execute_loop_command(&cron_store, "5m check status").unwrap();
        let task_id = match sched {
            LoopCommandOutcome::Scheduled {
                task,
                prompt,
                confirm_message,
                ..
            } => {
                assert_eq!(prompt, "check status");
                assert!(confirm_message.contains(&task.id));
                task.id
            }
            other => panic!("expected Scheduled, got {other:?}"),
        };

        match execute_loop_command(&cron_store, "list").unwrap() {
            LoopCommandOutcome::List { report } => assert!(report.contains(&task_id)),
            other => panic!("expected List, got {other:?}"),
        }

        match execute_loop_command(&cron_store, &format!("delete {task_id}")).unwrap() {
            LoopCommandOutcome::Deleted { found, .. } => assert!(found),
            other => panic!("expected Deleted, got {other:?}"),
        }

        let _ = execute_loop_command(&cron_store, "10m ping").unwrap();
        match execute_loop_command(&cron_store, "clear").unwrap() {
            LoopCommandOutcome::Cleared { count, .. } => assert_eq!(count, 1),
            other => panic!("expected Cleared, got {other:?}"),
        }

        assert!(execute_loop_command(&cron_store, "invalid-cron-only").is_ok()); // default interval
        assert!(execute_loop_command(&cron_store, "delete").is_err());
    }

    #[test]
    fn goal_resume_steers_when_busy_and_expands_only_active_objective_skills() {
        let tmp = tempdir().unwrap();

        // `/goal resume` while `lead_busy == true` must still emit a queued continuation prompt,
        // and skill expansion must expand ONLY the active objective (never `Previous objective:`).
        let goal_store = GoalStore::open_with_redactor(tmp.path(), SecretRedactor::default());
        let mut tree = better_harness::HarnessTree::default_builtin();
        tree.insert(
            "skills/deploy/SKILL.md",
            "---\nname: deploy\ndescription: Deploy app\ntriggers: [deploy]\n---\nRun deploy.\n",
        )
        .unwrap();
        let catalog = SkillCatalog::from_harness_tree(Some(&tree));

        let first = execute_goal_command(&goal_store, "run /deploy now", false, Some(&catalog))
            .unwrap();
        assert!(
            first
                .submit_prompt
                .as_deref()
                .unwrap()
                .contains("skills/deploy/SKILL.md")
        );

        let replaced = execute_goal_command(
            &goal_store,
            "check `README.md` only",
            false,
            Some(&catalog),
        )
        .unwrap();
        let replaced_prompt = replaced.submit_prompt.unwrap();
        assert!(replaced_prompt.contains("Previous objective: run /deploy now"));
        assert!(
            !replaced_prompt.contains("skills/deploy/SKILL.md"),
            "Previous objective must NOT trigger skill expansion"
        );

        let _ = execute_goal_command(&goal_store, "pause", false, Some(&catalog)).unwrap();
        let busy_resume =
            execute_goal_command(&goal_store, "resume", true, Some(&catalog)).unwrap();
        assert!(
            busy_resume.submit_prompt.is_some(),
            "`/goal resume` while lead is busy must queue continuation prompt"
        );
    }
}
