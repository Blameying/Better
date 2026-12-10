//! Per-agent transcript ring buffer driven by `better-protocol::AgentEvent`.
//! Sanitizes raw terminal escape codes so untrusted tool/model output cannot corrupt the TUI.

use better_protocol::{AgentEvent, EventEnvelope, MeterSnapshot, RunStatus};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_BLOCK_ID: AtomicU64 = AtomicU64::new(1);

use crate::media::{AttachedImage, GalleryImage, InlineImageMeta, MAX_GALLERY_IMAGES};

/// Maximum logical blocks retained per stream pane to bound memory in long sessions.
pub const MAX_TRANSCRIPT_BLOCKS: usize = 600;
/// Maximum preview lines shown per tool output block inside a pane.
const MAX_TOOL_OUTPUT_LINES: usize = 18;
/// Maximum bytes retained in streaming reasoning preview.
const MAX_REASONING_BYTES: usize = 4_096;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolRunState {
    Running,
    Succeeded,
    Failed(Option<i32>),
}

#[derive(Debug, Clone)]
pub enum TranscriptBlock {
    UserPrompt {
        text: String,
        images: Vec<InlineImageMeta>,
    },
    Reasoning {
        text: String,
    },
    Assistant {
        text: String,
        streaming: bool,
    },
    ToolCall {
        call_id: String,
        tool: String,
        command: String,
        state: ToolRunState,
        duration_s: Option<f64>,
        output_lines: Vec<String>,
    },
    Notice {
        badge: String,
        text: String,
        is_error: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct TranscriptBuffer {
    pub blocks: VecDeque<TranscriptBlock>,
    /// Monotonic `(block_id, revision)` aligned 1-to-1 with `blocks` for zero-clone render caching.
    block_meta: VecDeque<(u64, u64)>,
    pub gallery: VecDeque<GalleryImage>,
    pub meter: Option<MeterSnapshot>,
    pub busy: bool,
    pub last_status: Option<RunStatus>,
    pub active_turn: u64,
    pub total_cost_usd: f64,
}

impl TranscriptBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn block_id_rev(&self, idx: usize) -> (u64, u64) {
        self.block_meta
            .get(idx)
            .copied()
            .unwrap_or((u64::MAX - idx as u64, 0))
    }

    fn bump_back_rev(&mut self) {
        if let Some(meta) = self.block_meta.back_mut() {
            meta.1 = meta.1.wrapping_add(1);
        }
    }

    pub fn push_user_prompt(&mut self, text: &str) {
        self.push_user_prompt_with_gallery(text, Vec::new());
    }

    pub fn push_user_prompt_with_images(&mut self, text: &str, images: Vec<AttachedImage>) {
        let gallery_imgs: Vec<GalleryImage> =
            images.into_iter().map(AttachedImage::into_gallery).collect();
        self.push_user_prompt_with_gallery(text, gallery_imgs);
    }

    pub fn push_user_prompt_with_gallery(&mut self, text: &str, images: Vec<GalleryImage>) {
        let mut metas = Vec::with_capacity(images.len());
        for img in images {
            metas.push(img.meta.clone());
            if self.gallery.len() >= MAX_GALLERY_IMAGES {
                self.gallery.pop_front();
            }
            self.gallery.push_back(img);
        }
        self.push_block(TranscriptBlock::UserPrompt {
            text: sanitize_multiline(text),
            images: metas,
        });
    }

    pub fn push_notice(&mut self, badge: impl Into<String>, text: &str, is_error: bool) {
        self.push_block(TranscriptBlock::Notice {
            badge: sanitize_single_line(&badge.into()),
            text: sanitize_multiline(text),
            is_error,
        });
    }

    pub fn apply_envelope(&mut self, env: &EventEnvelope) {
        self.apply_event(&env.event);
    }

    pub fn apply_event(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::SessionReady {
                model,
                provider,
                resumed,
                workdir,
                ..
            } => {
                let tag = if *resumed { "resumed" } else { "ready" };
                self.push_notice(
                    tag,
                    &format!("{provider}/{model} · {}", sanitize_single_line(workdir)),
                    false,
                );
            }
            AgentEvent::TurnStarted { turn } => {
                self.busy = true;
                self.active_turn = *turn;
            }
            AgentEvent::ModelCallStarted { turn, .. } => {
                self.busy = true;
                self.active_turn = *turn;
            }
            AgentEvent::ReasoningDelta { delta, .. } => {
                let clean = sanitize_multiline(delta);
                if clean.is_empty() {
                    return;
                }
                if let Some(TranscriptBlock::Reasoning { text }) = self.blocks.back_mut() {
                    if text.len() < MAX_REASONING_BYTES {
                        text.push_str(&clean);
                        self.bump_back_rev();
                    }
                } else {
                    self.push_block(TranscriptBlock::Reasoning { text: clean });
                }
            }
            AgentEvent::TextDelta { delta, .. } => {
                let clean = sanitize_multiline(delta);
                if clean.is_empty() {
                    return;
                }
                if let Some(TranscriptBlock::Assistant { text, streaming }) = self.blocks.back_mut()
                    && *streaming
                {
                    text.push_str(&clean);
                    self.bump_back_rev();
                    return;
                }
                self.push_block(TranscriptBlock::Assistant {
                    text: clean,
                    streaming: true,
                });
            }
            AgentEvent::AssistantMessage { text, .. } => {
                let clean = sanitize_multiline(text);
                if let Some(TranscriptBlock::Assistant {
                    text: existing,
                    streaming,
                }) = self.blocks.back_mut()
                    && *streaming
                {
                    if !clean.is_empty() {
                        *existing = clean;
                    }
                    *streaming = false;
                    self.bump_back_rev();
                    return;
                }
                if !clean.is_empty() {
                    self.push_block(TranscriptBlock::Assistant {
                        text: clean,
                        streaming: false,
                    });
                }
            }
            AgentEvent::ToolCallStarted {
                call_id,
                tool,
                command,
                description,
                ..
            } => {
                self.finalize_streaming_assistant();
                let label = description
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(command.as_str());
                self.push_block(TranscriptBlock::ToolCall {
                    call_id: call_id.clone(),
                    tool: sanitize_single_line(tool),
                    command: truncate_display_width(label, 160),
                    state: ToolRunState::Running,
                    duration_s: None,
                    output_lines: Vec::new(),
                });
            }
            AgentEvent::ToolCallFinished {
                call_id,
                tool,
                output,
                ..
            } => {
                let state = if output.killed || output.exit_code.is_some_and(|c| c != 0) {
                    ToolRunState::Failed(output.exit_code)
                } else {
                    ToolRunState::Succeeded
                };
                let sanitized = sanitize_multiline(&output.text);
                let mut lines: Vec<String> = sanitized
                    .lines()
                    .take(MAX_TOOL_OUTPUT_LINES)
                    .map(|l| truncate_chars(l, 220))
                    .collect();
                let total_lines = sanitized.lines().count();
                if total_lines > MAX_TOOL_OUTPUT_LINES {
                    lines.push(format!(
                        "... ({} more lines, {} chars total)",
                        total_lines - MAX_TOOL_OUTPUT_LINES,
                        output.total_chars
                    ));
                }
                if let Some((idx, TranscriptBlock::ToolCall {
                    state: st,
                    duration_s,
                    output_lines,
                    ..
                })) = self.blocks.iter_mut().enumerate().rev().find(|(_, b)| {
                    matches!(b, TranscriptBlock::ToolCall { call_id: id, .. } if id == call_id)
                }) {
                    *st = state;
                    *duration_s = Some(output.duration_s);
                    *output_lines = lines;
                    if let Some(meta) = self.block_meta.get_mut(idx) {
                        meta.1 = meta.1.wrapping_add(1);
                    }
                } else {
                    self.push_block(TranscriptBlock::ToolCall {
                        call_id: call_id.clone(),
                        tool: sanitize_single_line(tool),
                        command: String::new(),
                        state,
                        duration_s: Some(output.duration_s),
                        output_lines: lines,
                    });
                }
            }
            AgentEvent::SubagentSpawned {
                agent_id,
                role,
                mode,
                workdir,
                ..
            } => {
                self.push_notice(
                    "spawn",
                    &format!(
                        "{agent_id} ({mode}, {role}) @ {}",
                        sanitize_single_line(workdir)
                    ),
                    false,
                );
            }
            AgentEvent::SubagentProgress {
                agent_id,
                turn,
                tool_calls,
                status_line,
                ..
            } => {
                self.push_notice(
                    format!("sub:{agent_id}"),
                    &format!("turn {turn} · {tool_calls} tools · {status_line}"),
                    false,
                );
            }
            AgentEvent::SubagentFinished {
                agent_id,
                status,
                summary,
                cost_usd,
                worktree_branch,
            } => {
                let wt = worktree_branch
                    .as_deref()
                    .map(|b| format!(" · branch {b}"))
                    .unwrap_or_default();
                self.push_notice(
                    format!("done:{agent_id}"),
                    &format!(
                        "{status:?} (${cost_usd:.4}{wt}): {}",
                        truncate_chars(summary, 160)
                    ),
                    matches!(status, RunStatus::Error | RunStatus::Cancelled),
                );
            }
            AgentEvent::TeamMessage {
                from,
                to,
                kind,
                summary,
                ..
            } => {
                self.push_notice(
                    format!("mail:{from}->{to}"),
                    &format!("[{kind}] {}", truncate_chars(summary, 180)),
                    false,
                );
            }
            AgentEvent::TaskBoardChanged {
                task_id,
                status,
                owner,
                ..
            } => {
                let who = owner.as_deref().unwrap_or("-");
                self.push_notice(
                    "task",
                    &format!("#{task_id} -> {status} (owner: {who})"),
                    false,
                );
            }
            AgentEvent::IpcMessageReceived {
                from_session,
                preview,
                ..
            } => {
                self.push_notice(
                    format!("ipc:{from_session}"),
                    &truncate_chars(preview, 180),
                    false,
                );
            }
            AgentEvent::ModelSwitched {
                from_model,
                to_model,
                ..
            } => {
                self.push_notice("model", &format!("{from_model} -> {to_model}"), false);
            }
            AgentEvent::RetryScheduled {
                layer,
                reason,
                attempt,
                wait_s,
                ..
            } => {
                self.push_notice(
                    "retry",
                    &format!("{layer} attempt #{attempt} in {wait_s:.1}s: {reason}"),
                    true,
                );
            }
            AgentEvent::CompactionCompleted {
                tokens_before,
                estimated_tokens_after,
                ..
            } => {
                self.push_notice(
                    "compact",
                    &format!("{tokens_before} -> {estimated_tokens_after} tokens"),
                    false,
                );
            }
            AgentEvent::CompactionFailed { error, .. } => {
                self.push_notice("compact", error, true);
            }
            AgentEvent::MeterUpdated { meter } => {
                if let Some(cost) = meter.cost_usd
                    && cost.is_finite()
                    && cost >= 0.0
                {
                    self.total_cost_usd = cost;
                }
                self.active_turn = meter.turn;
                self.meter = Some(meter.clone());
            }
            AgentEvent::Notice { level, message } => {
                let is_err = matches!(level.as_str(), "error" | "warn" | "warning");
                self.push_notice(level.clone(), message, is_err);
            }
            AgentEvent::TurnFinished {
                turn,
                status,
                summary,
            } => {
                self.finalize_streaming_assistant();
                self.busy = false;
                self.active_turn = *turn;
                self.last_status = Some(*status);
                if matches!(
                    status,
                    RunStatus::Error
                        | RunStatus::Cancelled
                        | RunStatus::ContextFull
                        | RunStatus::StoppedMaxTurns
                        | RunStatus::StoppedMaxCost
                ) && !summary.trim().is_empty()
                {
                    self.push_notice(format!("{status:?}"), summary, true);
                }
            }
            AgentEvent::StatusSnapshot { meter, .. } => {
                if let Some(cost) = meter.cost_usd
                    && cost.is_finite()
                    && cost >= 0.0
                {
                    self.total_cost_usd = cost;
                }
                self.meter = Some(meter.clone());
            }
            AgentEvent::HookTriggered {
                phase,
                hook_name,
                decision,
                ..
            } => {
                if decision != "allow" {
                    self.push_notice(
                        format!("hook:{phase}"),
                        &format!("{hook_name}: {decision}"),
                        decision == "deny",
                    );
                }
            }
            AgentEvent::CompactionStarted { .. }
            | AgentEvent::HarnessComponentUsed { .. }
            | AgentEvent::TranscriptEdited { .. }
            | AgentEvent::TranscriptReverted { .. }
            | AgentEvent::SessionRenamed { .. }
            | AgentEvent::SessionAttentionRaised { .. }
            | AgentEvent::SessionAttentionCleared { .. }
            | AgentEvent::GoalUpdated { .. }
            | AgentEvent::LoopsUpdated { .. }
            | AgentEvent::SessionStateSnapshot { .. } => {}
        }
    }

    pub(crate) fn finalize_streaming_assistant(&mut self) {
        // Scan all blocks rather than only `back_mut()`, because `TryRecvError::Lagged` or
        // mid-stream notices (e.g. `SubagentProgress`, `TeamMessage`) can append a `Notice`
        // after an active streaming `Assistant` block before `TurnFinished` reconciles `busy`.
        for idx in 0..self.blocks.len() {
            if let Some(TranscriptBlock::Assistant { streaming, .. }) = self.blocks.get_mut(idx)
                && *streaming
            {
                *streaming = false;
                if let Some((_, rev)) = self.block_meta.get_mut(idx) {
                    *rev = rev.wrapping_add(1);
                }
            }
        }
    }

    fn push_block(&mut self, block: TranscriptBlock) {
        if self.blocks.len() >= MAX_TRANSCRIPT_BLOCKS {
            self.blocks.pop_front();
            self.block_meta.pop_front();
        }
        self.blocks.push_back(block);
        self.block_meta
            .push_back((NEXT_BLOCK_ID.fetch_add(1, Ordering::Relaxed), 0));
    }
}

/// Strip ANSI CSI/OSC/DCS escape sequences and C0/C1 control chars while preserving `\n` and expanding `\t`.
pub fn sanitize_multiline(raw: &str) -> String {
    better_session::sanitize_terminal_multiline(raw, "  ")
}

pub fn sanitize_single_line(raw: &str) -> String {
    better_session::sanitize_terminal_single_line(raw)
}

pub fn truncate_chars(raw: &str, max_chars: usize) -> String {
    better_session::truncate_display_width(raw, max_chars)
}

/// Sanitize a single-line string (stripping escape sequences & control chars) and truncate
/// strictly by Unicode display column width so CJK characters never overflow narrow UI columns.
pub fn truncate_display_width(raw: &str, max_cols: usize) -> String {
    better_session::truncate_display_width(raw, max_cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_strips_csi_osc_and_c0_controls() {
        let dirty = "\x1b[31mred\x1b[0m \x1b]0;evil title\x07ok\r\nnext\x00line";
        assert_eq!(sanitize_multiline(dirty), "red ok\nnextline");
    }

    #[test]
    fn streaming_deltas_coalesce_and_finalize_on_assistant_message() {
        let mut buf = TranscriptBuffer::new();
        buf.apply_event(&AgentEvent::TurnStarted { turn: 1 });
        buf.apply_event(&AgentEvent::TextDelta {
            turn: 1,
            delta: "hello ".into(),
        });
        buf.apply_event(&AgentEvent::TextDelta {
            turn: 1,
            delta: "world".into(),
        });
        assert_eq!(buf.blocks.len(), 1);
        buf.apply_event(&AgentEvent::AssistantMessage {
            turn: 1,
            text: "hello world!".into(),
        });
        assert_eq!(buf.blocks.len(), 1);
        match buf.blocks.front() {
            Some(TranscriptBlock::Assistant { text, streaming }) => {
                assert_eq!(text, "hello world!");
                assert!(!streaming);
            }
            other => panic!("unexpected block: {other:?}"),
        }
    }

    #[test]
    fn finalize_streaming_assistant_clears_cursor_even_after_lag_notice() {
        let mut buf = TranscriptBuffer::new();
        buf.apply_event(&AgentEvent::TurnStarted { turn: 1 });
        buf.apply_event(&AgentEvent::TextDelta {
            turn: 1,
            delta: "partial stream".into(),
        });
        // Broadcast lag appends a Notice after the streaming Assistant block.
        buf.push_notice("lag", "dropped 5 events", true);
        assert_eq!(buf.blocks.len(), 2);

        buf.finalize_streaming_assistant();
        match buf.blocks.front() {
            Some(TranscriptBlock::Assistant { streaming, .. }) => {
                assert!(!streaming, "streaming flag must be cleared even behind a Notice");
            }
            other => panic!("unexpected front block: {other:?}"),
        }
    }
}
