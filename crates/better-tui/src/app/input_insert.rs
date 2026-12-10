//! Insert-mode composer editing, bracketed paste, `@`/`/` completion acceptance, and local
//! TUI slash-command dispatch.

use anyhow::{Context, Result};
use better_protocol::ClientCommand;
use better_session::{
    CompletionItemKind, ExportFormat, LoopCommandOutcome, apply_completion, parse_rename_command,
    resolve_model_switch,
};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use std::sync::Arc;

use crate::media::{MAX_IMAGES_PER_PROMPT, load_image_from_path, parse_candidate_image_paths};
use crate::pty::FloatingPtyManager;
use crate::sessions::SessionRegistry;
use crate::state::{AppState, BaseMode, NewSessionField, OverlayKind, PaneTarget};

use super::actions::{open_image_preview, request_quit, selected_workdir, stop_current_target};
use super::effects::{EffectChannel, UiEffect, dispatch_effect};
use super::input_modals::{is_modal_altgr_char, open_provider_picker, trigger_dir_completion};

pub(super) async fn handle_paste(
    text: &str,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &mut FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    if !state.active_layer_policy().accepts_paste {
        return Ok(());
    }
    match state.active_overlay() {
        None => {
            let candidates = parse_candidate_image_paths(text);
            if !candidates.is_empty() {
                let remaining = MAX_IMAGES_PER_PROMPT.saturating_sub(state.pending_images.len());
                let total_found = candidates.len();
                let check_and_load = tokio::task::spawn_blocking(
                    move || -> Result<Option<Vec<crate::media::AttachedImage>>> {
                        if !candidates.iter().all(|p| p.is_file()) {
                            return Ok(None);
                        }
                        if remaining == 0 {
                            return Ok(Some(Vec::new()));
                        }
                        let loaded = candidates
                            .into_iter()
                            .take(remaining)
                            .map(|p| load_image_from_path(&p))
                            .collect::<Result<Vec<_>>>()?;
                        Ok(Some(loaded))
                    },
                )
                .await
                .context("image loader task panicked")??;

                if let Some(loaded) = check_and_load {
                    if loaded.is_empty() {
                        state.toast_warn(format!(
                            "Max {MAX_IMAGES_PER_PROMPT} images per message"
                        ));
                        return Ok(());
                    }
                    let count = loaded.len();
                    let first_lbl = loaded
                        .first()
                        .map(|i| i.meta.label.clone())
                        .unwrap_or_else(|| "image".to_string());
                    state.pending_images.extend(loaded);
                    state.bump_preview_gen();
                    state.set_base_mode(BaseMode::Insert);
                    if total_found > count {
                        state.toast_warn(format!(
                            "Attached first {count} image(s) ({first_lbl}, limit {MAX_IMAGES_PER_PROMPT}) · Alt+P preview"
                        ));
                    } else {
                        state.toast_info(format!(
                            "Attached {count} image(s) ({first_lbl}) · Alt+P to preview"
                        ));
                    }
                    return Ok(());
                }
            }
            if state.is_insert_workspace() {
                state.composer.insert_pasted_multiline(text);
                state.input_history.reset_cursor();
                state.completion.reset_dismissal();
                state.refresh_completion(registry);
            }
        }
        Some(OverlayKind::NewSession) => {
            state.invalidate_new_session_submit();
            state.new_session_dir_pending_tab_gen = None;
            match state.new_session_field {
                NewSessionField::Workdir => {
                    let clean = text.trim_matches(['\r', '\n']);
                    state.new_session_workdir.insert_pasted(clean);
                    state.new_session_dir_user_navigated = false;
                    state.new_session_error = None;
                    let base = if state.new_session_base_dir.as_os_str().is_empty() {
                        selected_workdir(state, registry)
                    } else {
                        state.new_session_base_dir.clone()
                    };
                    trigger_dir_completion(full_rect, state, registry, base, effects).await;
                }
                NewSessionField::Name => state.new_session_input.insert_pasted(text),
            }
        }
        Some(OverlayKind::OpenSession) => {
            state.open_session_filter.insert_pasted(text);
            state.open_session_selected = 0;
            state.open_session_error = None;
        }
        Some(OverlayKind::RenameSession) => {
            state.rename_session_input.insert_pasted(text);
            state.rename_session_error = None;
        }
        Some(OverlayKind::FloatingPty) => {
            if let Some(tab) = pty.active_tab_mut() {
                tab.write_paste(text)?;
            }
        }
        Some(_) => {}
    }
    Ok(())
}

pub(super) fn accept_tui_completion(state: &mut AppState, registry: &SessionRegistry) -> bool {
    let Some(trigger) = state.completion.trigger.clone() else {
        return false;
    };
    let Some(item) = state.completion.selected_item().cloned() else {
        return false;
    };
    let (new_text, new_cursor_byte) = apply_completion(&state.composer.text, &trigger, &item);
    state
        .composer
        .replace_with_byte_cursor(new_text, new_cursor_byte);
    state.input_history.reset_cursor();
    if item.continue_completion {
        state.completion.reset_dismissal();
        state.refresh_completion(registry);
    } else {
        state.completion.clear();
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlashOutcome {
    /// Not a built-in command (normal prompt, registered `/skill`, or filesystem path).
    NotSlash,
    /// Built-in command executed locally; clear composer draft.
    HandledClear,
    /// Slash command rejected or blocked locally (unknown command, bad arity, or Lead-only
    /// command invoked on a non-Lead pane); keep draft and do NOT send to the model.
    BlockedKeepDraft,
}

async fn try_handle_tui_slash_command(
    text: &str,
    target: &PaneTarget,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<SlashOutcome> {
    let trimmed = text.trim();
    let is_registered_skill = match target {
        PaneTarget::Lead { session_idx } | PaneTarget::Subagent { session_idx, .. } => registry
            .sessions
            .get(*session_idx)
            .is_some_and(|s| s.skill_catalog.leading_skill_token(trimmed).is_some()),
        PaneTarget::ExternalPeer { .. } => false,
    };
    let is_lead = matches!(target, PaneTarget::Lead { .. });
    let (spec, rest_args, parts) = match better_ui::commands::parse_slash_input(
        trimmed,
        better_ui::commands::FrontendSurface::Tui,
        is_lead,
        is_registered_skill,
    ) {
        better_ui::commands::ParsedSlashInput::NotSlash => return Ok(SlashOutcome::NotSlash),
        better_ui::commands::ParsedSlashInput::Rejected { reason } => {
            state.toast_warn(reason);
            return Ok(SlashOutcome::BlockedKeepDraft);
        }
        better_ui::commands::ParsedSlashInput::Builtin { spec, args, parts } => {
            (spec, args, parts)
        }
    };

    // 1. Global TUI commands work from ANY focused PaneTarget (Lead, Subagent, ExternalPeer).
    match spec.cmd {
        "/help" => {
            state.help_scroll.jump_top();
            state.push_overlay(OverlayKind::Help);
            return Ok(SlashOutcome::HandledClear);
        }
        "/quit" | "/exit" => {
            request_quit(state, registry, pty);
            return Ok(SlashOutcome::HandledClear);
        }
        "/refresh" => {
            registry.refresh_all_artifacts().await;
            state.rebuild_tree(registry);
            state.toast_info("Refreshed tasks, inbox, and external IPC peers");
            return Ok(SlashOutcome::HandledClear);
        }
        _ => {}
    }

    // 2. Session-scoped built-in commands (guaranteed Lead target by `parse_slash_input`).
    let PaneTarget::Lead { session_idx } = *target else {
        return Ok(SlashOutcome::BlockedKeepDraft);
    };
    match spec.cmd {
        "/goal" => {
            let Some(sess) = registry.sessions.get_mut(session_idx) else {
                return Ok(SlashOutcome::HandledClear);
            };
            match sess.session.execute_goal(rest_args).await? {
                Err(err) => {
                    state.toast_warn(format!("Invalid /goal argument: {err}"));
                }
                Ok(outcome) => {
                    if outcome.submit_prompt.is_some() {
                        sess.lead_transcript.busy = true;
                    }
                    state.toast_info(outcome.toast);
                }
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/loop" => {
            let Some(sess) = registry.sessions.get_mut(session_idx) else {
                return Ok(SlashOutcome::HandledClear);
            };
            match sess.session.execute_loop(rest_args).await? {
                Err(err) => {
                    state.toast_warn(format!("Invalid /loop argument: {err}"));
                }
                Ok(LoopCommandOutcome::List { .. }) => {
                    state.toast_info("Printed scheduled tasks to transcript");
                }
                Ok(LoopCommandOutcome::Cleared { message, .. })
                | Ok(LoopCommandOutcome::Deleted { message, .. }) => {
                    state.toast_info(message);
                }
                Ok(LoopCommandOutcome::Scheduled {
                    task,
                    human_schedule,
                    ..
                }) => {
                    sess.lead_transcript.busy = true;
                    state.toast_info(format!(
                        "Started scheduled task `{}` ({human_schedule})",
                        task.id
                    ));
                }
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/rename" => {
            let Some(sess) = registry.sessions.get_mut(session_idx) else {
                return Ok(SlashOutcome::HandledClear);
            };
            match parse_rename_command(rest_args) {
                Ok(None) => {
                    state.toast_info(format!(
                        "Session name: {} · Usage: /rename <name>",
                        sess.display_name
                    ));
                }
                Ok(Some(clean)) => {
                    sess.rename(clean.clone()).await?;
                    state.toast_info(format!("Renaming session to `{clean}`..."));
                }
                Err(err) => {
                    state.toast_warn(err);
                }
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/context" => {
            if let Some(sess) = registry.sessions.get_mut(session_idx) {
                let transcript_path = sess.session_dir.join("transcript.json");
                let m = sess.handle.metrics();
                let ctx_info = if let Some(win) = m.context_window {
                    format!("{} / {} tokens", m.last_context_tokens, win)
                } else {
                    format!("{} tokens", m.last_context_tokens)
                };
                sess.lead_transcript.push_notice(
                    "context",
                    &format!(
                        "transcript: {} | workdir: {} | ctx: {ctx_info}",
                        transcript_path.display(),
                        sess.workdir.display()
                    ),
                    false,
                );
                state.toast_info(format!("Transcript: {}", transcript_path.display()));
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/export" => {
            if let Some(sess) = registry.sessions.get(session_idx) {
                let fmt = match better_ui::commands::parse_export_format(&parts) {
                    Ok(f) => f,
                    Err(err) => {
                        state.toast_warn(err);
                        return Ok(SlashOutcome::BlockedKeepDraft);
                    }
                };
                let ext = if fmt == ExportFormat::Html { "html" } else { "md" };
                let session_id = sess.session_id.clone();
                let session_dir = sess.session_dir.clone();
                let auth = registry.launch.auth.clone();
                let api_key_env = sess.api_key_env.clone();
                let team_runtime = Arc::clone(&sess.team_runtime);
                let out_path = session_dir.join(format!("export.{ext}"));
                dispatch_effect(
                    UiEffect::ExportSession {
                        session_id,
                        session_dir,
                        auth,
                        api_key_env,
                        team_runtime,
                        fmt,
                        out_path,
                    },
                    effects,
                    full_rect,
                    state,
                    registry,
                )
                .await;
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/fork" => {
            let Some(sess) = registry.sessions.get(session_idx) else {
                return Ok(SlashOutcome::HandledClear);
            };
            if sess.lead_transcript.busy || sess.handle.is_busy() {
                state.toast_warn("Wait for the active turn to finish before /fork");
                return Ok(SlashOutcome::BlockedKeepDraft);
            }
            let display_name = {
                let name = rest_args.trim();
                if name.is_empty() {
                    None
                } else {
                    Some(name.to_string())
                }
            };
            let source_session_id = sess.session_id.clone();
            let source_session_dir = sess.session_dir.clone();
            let source_handle = Box::new(sess.handle.clone());
            let home = registry.launch.better_home.clone();
            dispatch_effect(
                UiEffect::ForkSession {
                    source_session_id,
                    source_session_dir,
                    source_handle,
                    home,
                    display_name,
                },
                effects,
                full_rect,
                state,
                registry,
            )
            .await;
            Ok(SlashOutcome::HandledClear)
        }
        "/learn-skill" => {
            if let Some(sess) = registry.sessions.get(session_idx) {
                let session_id = sess.session_id.clone();
                let session_dir = sess.session_dir.clone();
                let auth = registry.launch.auth.clone();
                let api_key_env = sess.api_key_env.clone();
                let home = registry.store.home.clone();
                dispatch_effect(
                    UiEffect::LearnSkill {
                        session_id,
                        session_dir,
                        auth,
                        api_key_env,
                        home,
                    },
                    effects,
                    full_rect,
                    state,
                    registry,
                )
                .await;
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/provider" => {
            open_provider_picker(full_rect, state, registry, effects).await;
            Ok(SlashOutcome::HandledClear)
        }
        "/compact" => {
            if let Some(sess) = registry.sessions.get(session_idx) {
                sess.session
                    .send(ClientCommand::Compact { force: true })
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to send /compact: {e}"))?;
                state.toast_info("Requested context compaction");
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/status" => {
            if let Some(sess) = registry.sessions.get(session_idx) {
                sess.session
                    .send(ClientCommand::QueryStatus)
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to send /status: {e}"))?;
                state.toast_info(format!(
                    "{}/{} · ${:.4}",
                    sess.provider,
                    sess.model,
                    sess.total_cost_usd()
                ));
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/undo" => {
            if let Some(sess) = registry.sessions.get(session_idx) {
                match sess.session.undo_last().await {
                    Ok(Some(rec)) => {
                        state.toast_info(format!(
                            "Restored workspace to turn {} snapshot",
                            rec.turn
                        ));
                    }
                    Ok(None) => {
                        state.toast_warn("No snapshots available to undo");
                    }
                    Err(err) => {
                        state.toast_error(format!("Undo failed: {err}"));
                    }
                }
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/trust" => {
            if let Some(wd) = registry.sessions.get(session_idx).map(|s| s.workdir.clone()) {
                match registry.trust_workdir(&wd).await {
                    Ok(()) => {
                        let msg = format!(
                            "Trusted directory {} (durable /loop --durable enabled)",
                            wd.display()
                        );
                        if let Some(sess) = registry.sessions.get(session_idx) {
                            sess.session.agent_handle().bus().emit(
                                better_protocol::AgentEvent::Notice {
                                    level: "trust".into(),
                                    message: msg,
                                },
                            );
                        }
                        state.toast_info("Trusted current workspace");
                    }
                    Err(err) => {
                        state.toast_error(format!("Failed to trust directory: {err}"));
                    }
                }
            }
            Ok(SlashOutcome::HandledClear)
        }
        "/model" => {
            let resolved = match resolve_model_switch(&parts) {
                Ok(Some(r)) => r,
                Ok(None) => {
                    if let Some(sess) = registry.sessions.get(session_idx) {
                        state.toast_info(format!(
                            "Current model: {} ({}) · Usage: /model <model> [provider]",
                            sess.model, sess.provider
                        ));
                    }
                    return Ok(SlashOutcome::HandledClear);
                }
                Err(err) => {
                    state.toast_warn(err);
                    return Ok(SlashOutcome::HandledClear);
                }
            };
            if let Some(sess) = registry.sessions.get(session_idx) {
                let target_lbl = resolved.model.clone();
                sess.session
                    .send(ClientCommand::SwitchModel {
                        model: resolved.model,
                        provider: resolved.provider,
                        api_base: resolved.api_base,
                        api_key_env: resolved.api_key_env,
                        reasoning_effort: None,
                    })
                    .await
                    .map_err(|e| anyhow::anyhow!("failed to switch model: {e}"))?;
                state.toast_info(format!("Switching model to {target_lbl}"));
            }
            Ok(SlashOutcome::HandledClear)
        }
        _ => Ok(SlashOutcome::NotSlash),
    }
}

pub(super) async fn handle_insert_key(
    key: KeyEvent,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    pty: &FloatingPtyManager,
    effects: Option<&EffectChannel>,
) -> Result<()> {
    // Multiline newline shortcuts: Ctrl+J, Option/Alt+Enter, Shift+Enter, Ctrl+Enter.
    if matches!(key.code, KeyCode::Char('j' | 'J'))
        && key.modifiers.contains(KeyModifiers::CONTROL)
        && !key.modifiers.contains(KeyModifiers::ALT)
    {
        state.composer.insert_newline();
        state.input_history.reset_cursor();
        state.completion.clear();
        return Ok(());
    }
    if key.code == KeyCode::Enter
        && key
            .modifiers
            .intersects(KeyModifiers::ALT | KeyModifiers::SHIFT | KeyModifiers::CONTROL)
    {
        state.composer.insert_newline();
        state.input_history.reset_cursor();
        state.completion.clear();
        return Ok(());
    }

    let popup_open = state.completion.is_open();
    if popup_open {
        match key.code {
            KeyCode::Down => {
                state.completion.select_next();
                return Ok(());
            }
            KeyCode::Up => {
                state.completion.select_prev();
                return Ok(());
            }
            KeyCode::Char('n' | 'N')
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                state.completion.select_next();
                return Ok(());
            }
            KeyCode::Char('p' | 'P')
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && !key.modifiers.contains(KeyModifiers::ALT) =>
            {
                state.completion.select_prev();
                return Ok(());
            }
            KeyCode::Tab => {
                accept_tui_completion(state, registry);
                return Ok(());
            }
            KeyCode::Enter => {
                // Bare `/` with unmoved selection must never accidentally execute `/compact` or
                // `/exit`; dismiss popup and show the bare-slash hint instead.
                if let Some(ref trig) = state.completion.trigger
                    && trig.kind == better_session::CompletionTriggerKind::Slash
                    && trig.at_line_start
                    && trig.query.is_empty()
                    && state.composer.text.trim() == "/"
                    && state.completion.selected == 0
                {
                    state.completion.clear();
                    state.toast_info("Type a slash command (e.g. /help) or Tab to complete skills");
                    return Ok(());
                }
                // Pure line-start zero-arg built-in command executes immediately on Enter ONLY
                // when the user typed the exact command (so partial prefixes like `/e` or bare `/`
                // complete safely instead of triggering `/exit` or `/compact`).
                if let (Some(trig), Some(item)) = (
                    state.completion.trigger.clone(),
                    state.completion.selected_item().cloned(),
                ) && item.kind == CompletionItemKind::Command
                    && !item.append_space
                    && trig.at_line_start
                    && !trig.query.is_empty()
                    && state.composer.text.trim() == item.insert_text
                {
                    let target = state.composer_target();
                    match try_handle_tui_slash_command(
                        &item.insert_text,
                        &target,
                        full_rect,
                        state,
                        registry,
                        pty,
                        effects,
                    )
                    .await?
                    {
                        SlashOutcome::HandledClear => {
                            let safe_hist = registry.redact_text(&item.insert_text);
                            state.input_history.push_async(&safe_hist);
                            state.composer.clear();
                            state.composer_scroll_top.set(0);
                            state.completion.clear();
                            return Ok(());
                        }
                        SlashOutcome::BlockedKeepDraft => {
                            state.completion.clear();
                            return Ok(());
                        }
                        SlashOutcome::NotSlash => {}
                    }
                }
                accept_tui_completion(state, registry);
                return Ok(());
            }
            KeyCode::Esc => {
                state.completion.dismiss();
                return Ok(());
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::Esc => {
            state.set_base_mode(BaseMode::Normal);
        }
        KeyCode::Enter => {
            let has_text = !state.composer.text.trim().is_empty();
            let has_imgs = !state.pending_images.is_empty();
            if !has_text && !has_imgs {
                return Ok(());
            }
            let target = state.composer_target();
            let text = state.composer.text.clone();
            if has_text {
                match try_handle_tui_slash_command(
                    &text, &target, full_rect, state, registry, pty, effects,
                )
                .await?
                {
                    SlashOutcome::HandledClear => {
                        let safe_hist = registry.redact_text(&text);
                        state.input_history.push_async(&safe_hist);
                        state.composer.clear();
                        state.composer_scroll_top.set(0);
                        state.completion.clear();
                        return Ok(());
                    }
                    SlashOutcome::BlockedKeepDraft => {
                        state.completion.clear();
                        return Ok(());
                    }
                    SlashOutcome::NotSlash => {}
                }
            }
            if has_imgs && !matches!(target, PaneTarget::Lead { .. }) {
                state.toast_warn(
                    "Image attachments are only supported for Lead agents (switch to Lead or press Alt+X to clear)",
                );
                return Ok(());
            }
            if let PaneTarget::ExternalPeer { ref session_id } = target
                && !registry.is_external_peer_online(session_id)
            {
                let label = registry.external_peer_label(session_id).to_string();
                state.toast_warn(format!(
                    "External peer `{label}` is offline (press r to refresh)"
                ));
                return Ok(());
            }
            let send_res: Result<Option<String>> = match target.clone() {
                PaneTarget::Lead { session_idx } => {
                    let sess = registry
                        .sessions
                        .get_mut(session_idx)
                        .ok_or_else(|| anyhow::anyhow!("session index {session_idx} not found"))?;
                    sess.submit_to_lead(text.clone(), &mut state.pending_images)
                        .await
                }
                PaneTarget::Subagent {
                    session_idx,
                    agent_id,
                } => {
                    let sess = registry
                        .sessions
                        .get_mut(session_idx)
                        .ok_or_else(|| anyhow::anyhow!("session index {session_idx} not found"))?;
                    sess.send_to_subagent(&agent_id, text.clone())
                        .await
                        .map(Some)
                }
                PaneTarget::ExternalPeer { session_id } => {
                    let peer_label = registry.external_peer_label(&session_id).to_string();
                    let (from_id, from_name) = registry
                        .sessions
                        .get(state.active_session_idx)
                        .map(|s| (s.session_id.clone(), s.display_name.clone()))
                        .unwrap_or_else(|| ("tui".to_string(), "You".to_string()));
                    let res = if let Some(sess) = registry.sessions.get(state.active_session_idx) {
                        sess.session
                            .send_peer_message(&session_id, &text)
                            .await
                            .map(|r| Some(format!("IPC -> {peer_label}: {r}")))
                    } else {
                        registry
                            .send_to_external_peer(&session_id, &from_id, &text)
                            .await
                            .map(|r| Some(format!("IPC -> {peer_label}: {r}")))
                    };
                    if res.is_ok() {
                        registry.record_outgoing_peer_message(
                            &session_id,
                            &from_id,
                            &from_name,
                            &text,
                        );
                    }
                    res
                }
            };
            // Preserve the user's draft and attached images if delivery failed.
            let toast = send_res?;
            if has_text {
                let safe_hist = registry.redact_text(&text);
                state.input_history.push_async(&safe_hist);
            }
            state.composer.clear();
            state.composer_scroll_top.set(0);
            state.completion.clear();
            if has_imgs {
                state.bump_preview_gen();
            }
            if let Some(msg) = toast {
                state.toast_info(msg);
            }
            if state.left_pane == target {
                state.left_scroll.jump_bottom();
            }
            if state.right_pane.as_ref() == Some(&target) {
                state.right_scroll.jump_bottom();
            }
        }
        KeyCode::Char('p' | 'P')
            if key.modifiers.contains(KeyModifiers::ALT)
                && !key.modifiers.contains(KeyModifiers::CONTROL) =>
        {
            state.completion.clear();
            open_image_preview(state, registry);
        }
        KeyCode::Char('x' | 'X')
            if key.modifiers.contains(KeyModifiers::ALT)
                && !key.modifiers.contains(KeyModifiers::CONTROL) =>
        {
            if !state.pending_images.is_empty() {
                state.pending_images.clear();
                state.bump_preview_gen();
                state.toast_info("Cleared pending image attachments");
            }
        }
        KeyCode::Char('k' | 'K')
            if key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            state.set_base_mode(BaseMode::Normal);
        }
        KeyCode::Char('u' | 'U')
            if key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            state.composer.clear();
            state.input_history.reset_cursor();
            state.completion.clear();
        }
        KeyCode::Char('c' | 'C')
            if key.modifiers.contains(KeyModifiers::CONTROL)
                && !key.modifiers.contains(KeyModifiers::ALT) =>
        {
            if !state.composer.text.is_empty() {
                state.composer.clear();
                state.input_history.reset_cursor();
                state.completion.clear();
            } else {
                stop_current_target(state, registry).await?;
            }
        }
        KeyCode::Backspace => {
            if state.composer.text.is_empty() && !state.pending_images.is_empty() {
                state.pending_images.pop();
                state.bump_preview_gen();
            } else {
                state.composer.backspace();
                state.input_history.reset_cursor();
                state.completion.reset_dismissal();
                state.refresh_completion(registry);
            }
        }
        KeyCode::Delete => {
            state.composer.delete();
            state.input_history.reset_cursor();
            state.completion.reset_dismissal();
            state.refresh_completion(registry);
        }
        KeyCode::Left => {
            state.composer.move_left();
            state.refresh_completion(registry);
        }
        KeyCode::Right => {
            state.composer.move_right();
            state.refresh_completion(registry);
        }
        KeyCode::Up => {
            if state.composer.is_on_first_line()
                && let Some(prev) = state.input_history.navigate_prev(&state.composer.text)
            {
                state.composer.set_text_end(prev);
                state.completion.clear();
            } else {
                state.composer.move_up();
                state.refresh_completion(registry);
            }
        }
        KeyCode::Down => {
            if state.composer.is_on_last_line()
                && let Some(next) = state.input_history.navigate_next()
            {
                state.composer.set_text_end(next);
                state.completion.clear();
            } else {
                state.composer.move_down();
                state.refresh_completion(registry);
            }
        }
        KeyCode::Home => {
            state.composer.move_home();
            state.refresh_completion(registry);
        }
        KeyCode::End => {
            state.composer.move_end();
            state.refresh_completion(registry);
        }
        KeyCode::Char(c)
            if !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
                || is_modal_altgr_char(key) =>
        {
            state.composer.insert_char(c);
            state.input_history.reset_cursor();
            state.completion.reset_dismissal();
            state.refresh_completion(registry);
        }
        _ => {}
    }
    Ok(())
}
