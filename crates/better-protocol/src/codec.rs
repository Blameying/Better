use thiserror::Error;

use crate::{CommandEnvelope, EventEnvelope, PROTOCOL_VERSION};

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("json codec error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported protocol version {got} (expected {expected})")]
    UnsupportedVersion { got: u32, expected: u32 },
}

pub fn encode_command(env: &CommandEnvelope) -> Result<String, ProtocolError> {
    Ok(serde_json::to_string(env)?)
}

pub fn decode_command(line: &str) -> Result<CommandEnvelope, ProtocolError> {
    let env: CommandEnvelope = serde_json::from_str(line.trim())?;
    if env.v != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion {
            got: env.v,
            expected: PROTOCOL_VERSION,
        });
    }
    Ok(env)
}

pub fn encode_event(env: &EventEnvelope) -> Result<String, ProtocolError> {
    Ok(serde_json::to_string(env)?)
}

pub fn decode_event(line: &str) -> Result<EventEnvelope, ProtocolError> {
    let env: EventEnvelope = serde_json::from_str(line.trim())?;
    if env.v != PROTOCOL_VERSION {
        return Err(ProtocolError::UnsupportedVersion {
            got: env.v,
            expected: PROTOCOL_VERSION,
        });
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AgentEvent, ClientCommand, RunStatus};

    #[test]
    fn command_roundtrip() {
        let env = CommandEnvelope::new(ClientCommand::Submit {
            text: "hello".into(),
            images: vec![],
        })
        .with_id("req-1");
        let wire = encode_command(&env).unwrap();
        let parsed = decode_command(&wire).unwrap();
        assert_eq!(env, parsed);
    }

    #[test]
    fn event_roundtrip_and_version_check() {
        let env = EventEnvelope::new(
            7,
            1_700_000_000_000,
            "sess-1",
            AgentEvent::TurnFinished {
                turn: 2,
                status: RunStatus::Done,
                summary: "all tests pass".into(),
            },
        );
        let wire = encode_event(&env).unwrap();
        assert!(wire.contains("\"type\":\"turn_finished\""));
        let parsed = decode_event(&wire).unwrap();
        assert_eq!(env, parsed);

        let bad = wire.replace("\"v\":1", "\"v\":99");
        assert!(matches!(
            decode_event(&bad),
            Err(ProtocolError::UnsupportedVersion { got: 99, expected: 1 })
        ));
    }

    #[test]
    fn hook_and_component_events_roundtrip() {
        let hook_env = EventEnvelope::new(
            8,
            1_700_000_000_100,
            "sess-1",
            AgentEvent::HookTriggered {
                turn: 1,
                phase: "pre_bash".into(),
                hook_name: "block-rm".into(),
                decision: "block".into(),
                detail: Some("no root rm".into()),
                duration_ms: 3,
            },
        );
        let wire = encode_event(&hook_env).unwrap();
        assert!(wire.contains("\"type\":\"hook_triggered\""));
        assert_eq!(decode_event(&wire).unwrap(), hook_env);

        let comp_env = EventEnvelope::new(
            9,
            1_700_000_000_200,
            "sess-1",
            AgentEvent::HarnessComponentUsed {
                turn: 1,
                kind: "skill".into(),
                path: "skills/code-check/SKILL.md".into(),
            },
        );
        let wire2 = encode_event(&comp_env).unwrap();
        assert!(wire2.contains("\"type\":\"harness_component_used\""));
        assert_eq!(decode_event(&wire2).unwrap(), comp_env);
    }

    #[test]
    fn team_and_ipc_protocol_roundtrip() {
        let events = vec![
            AgentEvent::SubagentSpawned {
                agent_id: "ag-1".into(),
                name: "researcher".into(),
                role: "explorer".into(),
                mode: "background".into(),
                parent_call_id: Some("call-1".into()),
                workdir: "/tmp/repo".into(),
            },
            AgentEvent::SubagentProgress {
                agent_id: "ag-1".into(),
                turn: 2,
                tool_calls: 4,
                cost_usd: 0.012,
                status_line: "reading src".into(),
            },
            AgentEvent::SubagentFinished {
                agent_id: "ag-1".into(),
                status: RunStatus::Done,
                summary: "finished audit".into(),
                cost_usd: 0.025,
                worktree_branch: Some("better-agent/ag-1".into()),
            },
            AgentEvent::TeamMessage {
                team: "alpha".into(),
                from: "lead".into(),
                to: "researcher".into(),
                kind: "text".into(),
                summary: "check tests".into(),
            },
            AgentEvent::TaskBoardChanged {
                scope: "alpha".into(),
                task_id: 3,
                status: "in_progress".into(),
                owner: Some("researcher".into()),
            },
            AgentEvent::IpcMessageReceived {
                from_session: "sess-2".into(),
                msg_id: "m-9".into(),
                preview: "build done".into(),
            },
        ];
        for (idx, ev) in events.into_iter().enumerate() {
            let env = EventEnvelope::new(idx as u64 + 1, 1_700_000_000_000, "sess-1", ev);
            let wire = encode_event(&env).unwrap();
            assert_eq!(decode_event(&wire).unwrap(), env);
        }

        let cmds = vec![
            ClientCommand::InjectNotification {
                source: "subagent:ag-1".into(),
                text: "<task-notification>done</task-notification>".into(),
            },
            ClientCommand::StopSubagent {
                agent_id: "ag-1".into(),
                graceful: true,
            },
        ];
        for cmd in cmds {
            let env = CommandEnvelope::new(cmd);
            let wire = encode_command(&env).unwrap();
            assert_eq!(decode_command(&wire).unwrap(), env);
        }
    }

    #[test]
    fn session_control_commands_and_snapshot_events_roundtrip() {
        let cmds = vec![
            ClientCommand::Goal {
                args: "--budget 10k finish tests".into(),
            },
            ClientCommand::Loop {
                args: "5m check ci".into(),
            },
            ClientCommand::Undo,
            ClientCommand::TrustWorkdir,
            ClientCommand::MessageSubagent {
                agent_id: "worker-1".into(),
                text: "focus on edge cases".into(),
            },
            ClientCommand::SendPeerMessage {
                peer_session_id: "20261209-100000-abcd1234".into(),
                text: "deployment ready".into(),
            },
            ClientCommand::SetUserTyping { typing: true },
            ClientCommand::QuerySessionState,
        ];
        for cmd in cmds {
            let env = CommandEnvelope::new(cmd);
            let wire = encode_command(&env).unwrap();
            assert_eq!(decode_command(&wire).unwrap(), env);
        }

        let events = vec![
            AgentEvent::GoalUpdated {
                active: true,
                status: Some("active".into()),
                objective: Some("finish tests".into()),
                badge: Some("* goal 1/150".into()),
            },
            AgentEvent::LoopsUpdated {
                active_count: 2,
                badge: Some("2 loops".into()),
            },
            AgentEvent::SessionStateSnapshot {
                display_name: "refactor-runtime".into(),
                model: "deepseek-chat".into(),
                provider: "openai-chat".into(),
                workdir: "/tmp/repo".into(),
                busy: false,
                goal_badge: Some("* goal 1/150".into()),
                active_loops: 1,
                attention_id: Some(42),
                attention_summary: Some("All work completed".into()),
                replay_messages: vec![
                    crate::ReplayMessage {
                        role: "user".into(),
                        text: "hello".into(),
                        images: vec![crate::ImageAttachment {
                            media_type: "image/png".into(),
                            base64_data: "iVBORw0KGgo=".into(),
                            label: Some("image-1.png".into()),
                        }],
                    },
                    crate::ReplayMessage {
                        role: "assistant".into(),
                        text: "hi there".into(),
                        images: vec![],
                    },
                ],
            },
        ];
        for (idx, ev) in events.into_iter().enumerate() {
            let env = EventEnvelope::new(idx as u64 + 1, 1_700_000_000_000, "sess-1", ev);
            let wire = encode_event(&env).unwrap();
            assert_eq!(decode_event(&wire).unwrap(), env);
        }
    }
}
