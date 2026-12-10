//! Unified non-blocking async UI effects (`UiEffect`) and stale-safe result application
//! (`EffectResult`), preventing slow disk, clipboard, and export work from blocking `run_tui`.

use better_core::AgentHandle;
use better_session::{
    AuthStore, CronStore, ExportFormat, ForkSessionOptions, SessionInfo, SessionStore,
    detect_recovery_episodes, export_session_to_file_redacted, service_presets,
};
use better_team::TeamRuntime;
use ratatui::layout::Rect;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;

use crate::media::{AttachedImage, MAX_IMAGES_PER_PROMPT, format_bytes_human, read_clipboard_image};
use crate::render::layout_visibility;
use crate::sessions::SessionRegistry;
use crate::state::{
    ActiveTab, AppState, BaseMode, FocusArea, NewSessionField, OverlayKind, PaneTarget, TreeEntry,
    complete_directory_paths, resolve_workdir_path,
};

use super::actions::selected_workdir;

pub(crate) type EffectChannel = mpsc::UnboundedSender<EffectResult>;

/// Asynchronous background I/O work triggered by UI actions or modals.
pub(crate) enum UiEffect {
    CompleteNewSessionDir {
        generation: u64,
        raw: String,
        base_dir: PathBuf,
    },
    ValidateNewSessionWorkdir {
        generation: u64,
        raw_workdir: String,
        base_dir: PathBuf,
        label: Option<String>,
    },
    LoadHistoricalSessions {
        generation: u64,
        home: PathBuf,
        open_ids: HashSet<String>,
    },
    LoadProviderPicker {
        generation: u64,
        auth: AuthStore,
    },
    RefreshAutonomyLoops {
        generation: u64,
        cron_store: Arc<CronStore>,
    },
    AttachClipboardImage,
    ExportSession {
        session_id: String,
        session_dir: PathBuf,
        auth: AuthStore,
        api_key_env: String,
        team_runtime: Arc<TeamRuntime>,
        fmt: ExportFormat,
        out_path: PathBuf,
    },
    LearnSkill {
        session_id: String,
        session_dir: PathBuf,
        auth: AuthStore,
        api_key_env: String,
        home: PathBuf,
    },
    ForkSession {
        source_session_id: String,
        source_session_dir: PathBuf,
        source_handle: Box<AgentHandle>,
        home: PathBuf,
        display_name: Option<String>,
    },
}

/// Completion payload returned from a background `UiEffect` onto the main loop.
pub(crate) enum EffectResult {
    NewSessionDirCandidates {
        generation: u64,
        candidates: Vec<String>,
    },
    NewSessionWorkdirValidated {
        generation: u64,
        result: Result<PathBuf, String>,
        label: Option<String>,
    },
    HistoricalSessionsLoaded {
        generation: u64,
        entries: Vec<SessionInfo>,
    },
    ProviderPickerLoaded {
        generation: u64,
        configured_envs: HashSet<String>,
    },
    AutonomyLoopsRefreshed {
        generation: u64,
    },
    ClipboardImageAttached {
        result: Result<AttachedImage, String>,
    },
    SessionExported {
        session_id: String,
        out_path: PathBuf,
        result: Result<(), String>,
    },
    LearnSkillFinished {
        session_id: String,
        result: Result<(String, usize), String>,
    },
    SessionForked {
        source_session_id: String,
        result: Result<SessionInfo, String>,
    },
}

/// Dispatch `effect` onto the non-blocking background channel when `effects` is `Some` (live TUI),
/// or execute and apply it inline when `None` (deterministic unit/integration tests).
pub(crate) async fn dispatch_effect(
    effect: UiEffect,
    effects: Option<&EffectChannel>,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
) {
    if let Some(tx) = effects {
        let tx = tx.clone();
        tokio::spawn(async move {
            let res = execute_effect(effect).await;
            let _ = tx.send(res);
        });
    } else {
        let res = execute_effect(effect).await;
        apply_effect_result(res, full_rect, state, registry, None).await;
    }
}

/// Execute `effect` off the UI loop using `spawn_blocking` for filesystem/clipboard I/O.
pub(crate) async fn execute_effect(effect: UiEffect) -> EffectResult {
    match effect {
        UiEffect::CompleteNewSessionDir {
            generation,
            raw,
            base_dir,
        } => {
            let candidates =
                tokio::task::spawn_blocking(move || complete_directory_paths(&raw, &base_dir))
                    .await
                    .unwrap_or_default();
            EffectResult::NewSessionDirCandidates {
                generation,
                candidates,
            }
        }
        UiEffect::ValidateNewSessionWorkdir {
            generation,
            raw_workdir,
            base_dir,
            label,
        } => {
            let resolved = resolve_workdir_path(&raw_workdir, &base_dir);
            let result = tokio::task::spawn_blocking(move || {
                if !resolved.is_dir() {
                    return Err(format!("Directory not found: {}", resolved.display()));
                }
                Ok(std::fs::canonicalize(&resolved).unwrap_or(resolved))
            })
            .await
            .unwrap_or_else(|e| Err(format!("Failed to validate directory: {e}")));
            EffectResult::NewSessionWorkdirValidated {
                generation,
                result,
                label,
            }
        }
        UiEffect::LoadHistoricalSessions {
            generation,
            home,
            open_ids,
        } => {
            let entries = tokio::task::spawn_blocking(move || {
                let store = SessionStore::new(home);
                store
                    .list_sessions()
                    .into_iter()
                    .map(|(info, _)| info)
                    .filter(|info| !open_ids.contains(&info.id))
                    .collect::<Vec<_>>()
            })
            .await
            .unwrap_or_default();
            EffectResult::HistoricalSessionsLoaded {
                generation,
                entries,
            }
        }
        UiEffect::LoadProviderPicker { generation, auth } => {
            let configured_envs = tokio::task::spawn_blocking(move || {
                auth.configured_env_names(service_presets().iter().map(|p| p.api_key_env))
            })
            .await
            .unwrap_or_default();
            EffectResult::ProviderPickerLoaded {
                generation,
                configured_envs,
            }
        }
        UiEffect::RefreshAutonomyLoops {
            generation,
            cron_store,
        } => {
            let _ = tokio::task::spawn_blocking(move || cron_store.list_tasks()).await;
            EffectResult::AutonomyLoopsRefreshed { generation }
        }
        UiEffect::AttachClipboardImage => {
            let result = tokio::task::spawn_blocking(read_clipboard_image)
                .await
                .map_err(|e| format!("clipboard image task panicked: {e}"))
                .and_then(|inner| inner.map_err(|e| format!("{e}")));
            EffectResult::ClipboardImageAttached { result }
        }
        UiEffect::ExportSession {
            session_id,
            session_dir,
            auth,
            api_key_env,
            team_runtime,
            fmt,
            out_path,
        } => {
            let out_path_bg = out_path.clone();
            let result = tokio::task::spawn_blocking(move || -> Result<(), String> {
                let redactor =
                    team_runtime.merged_redactor(Some(&auth), &[api_key_env.as_str()]);
                export_session_to_file_redacted(&session_dir, fmt, &out_path_bg, &redactor)
                    .map_err(|e| format!("{e}"))
            })
            .await
            .unwrap_or_else(|e| Err(format!("export task panicked: {e}")));
            EffectResult::SessionExported {
                session_id,
                out_path,
                result,
            }
        }
        UiEffect::LearnSkill {
            session_id,
            session_dir,
            auth,
            api_key_env,
            home,
        } => {
            let sdir_for_ref = session_dir.clone();
            let result = tokio::task::spawn_blocking(move || -> Result<(String, usize), String> {
                let extra = better_team::collect_extra_secrets(&auth, &[api_key_env.as_str()]);
                let report = detect_recovery_episodes(&session_dir, Some(&auth), &extra)
                    .map_err(|e| format!("{e}"))?;
                let mut msg = report.format_summary();
                if report.has_episodes() {
                    let sessions_root = home.join("sessions");
                    let sess_ref = if sdir_for_ref.parent() == Some(sessions_root.as_path()) {
                        sdir_for_ref
                            .file_name()
                            .and_then(|s| s.to_str())
                            .map(String::from)
                            .unwrap_or_else(|| sdir_for_ref.display().to_string())
                    } else {
                        sdir_for_ref.display().to_string()
                    };
                    msg.push_str(&format!(
                        " · Run `better harness extract {sess_ref}` to generate a skill draft."
                    ));
                }
                Ok((msg, report.episodes.len()))
            })
            .await
            .unwrap_or_else(|e| Err(format!("learn-skill task panicked: {e}")));
            EffectResult::LearnSkillFinished { session_id, result }
        }
        UiEffect::ForkSession {
            source_session_id,
            source_session_dir,
            source_handle,
            home,
            display_name,
        } => {
            let result = source_handle
                .run_when_idle_blocking(move || {
                    let store = SessionStore::new(home);
                    store
                        .fork_session(
                            &source_session_dir,
                            ForkSessionOptions {
                                target_seq: None,
                                display_name,
                                ..Default::default()
                            },
                        )
                        .map(|(info, _)| info)
                })
                .await
                .map_err(|e| format!("{e}"));
            EffectResult::SessionForked {
                source_session_id,
                result,
            }
        }
    }
}

/// Apply an `EffectResult` back onto `AppState` / `SessionRegistry`, guarding against stale
/// modal generations and closed/reordered sessions (via stable `session_id`).
/// Returns `true` if UI state changed and requires a redraw.
pub(crate) async fn apply_effect_result(
    res: EffectResult,
    full_rect: Rect,
    state: &mut AppState,
    registry: &mut SessionRegistry,
    effects: Option<&EffectChannel>,
) -> bool {
    match res {
        EffectResult::NewSessionDirCandidates {
            generation,
            candidates,
        } => {
            let applied = state.apply_async_dir_completions(generation, candidates);
            if applied && state.new_session_dir_pending_tab_gen == Some(generation) {
                state.new_session_dir_pending_tab_gen = None;
                if state.active_overlay() == Some(OverlayKind::NewSession)
                    && state.new_session_field == NewSessionField::Workdir
                {
                    if state.accept_new_session_dir_candidate_only() {
                        state.invalidate_new_session_submit();
                        let base_dir = if state.new_session_base_dir.as_os_str().is_empty() {
                            selected_workdir(state, registry)
                        } else {
                            state.new_session_base_dir.clone()
                        };
                        state.new_session_dir_gen = state.new_session_dir_gen.wrapping_add(1);
                        let next_gen = state.new_session_dir_gen;
                        let next_raw = state.new_session_workdir.text.clone();
                        if let Some(tx) = effects {
                            let tx = tx.clone();
                            tokio::spawn(async move {
                                let next_res = execute_effect(UiEffect::CompleteNewSessionDir {
                                    generation: next_gen,
                                    raw: next_raw,
                                    base_dir,
                                })
                                .await;
                                let _ = tx.send(next_res);
                            });
                        }
                    } else {
                        state.new_session_dir_user_navigated = false;
                        state.new_session_field = NewSessionField::Name;
                    }
                }
            }
            applied
        }
        EffectResult::NewSessionWorkdirValidated {
            generation,
            result,
            label,
        } => {
            if state.should_quit
                || generation != state.new_session_submit_gen
                || state.active_overlay() != Some(OverlayKind::NewSession)
            {
                return false;
            }
            let workdir = match result {
                Ok(w) => w,
                Err(msg) => {
                    state.new_session_error = Some(msg);
                    state.new_session_field = NewSessionField::Workdir;
                    return true;
                }
            };
            let idx = match registry.spawn_new_session(label, Some(workdir)).await {
                Ok(idx) => idx,
                Err(err) => {
                    state.new_session_error = Some(format!("Failed to create session: {err}"));
                    return true;
                }
            };
            state.reset_to_base_mode(BaseMode::Normal);
            state.left_pane = PaneTarget::Lead { session_idx: idx };
            state.left_scroll.jump_bottom();
            // Preserve the user's existing `right_pane` split layout instead of wiping it.
            state.focus = FocusArea::LeftPane;
            state.last_stage_focus = FocusArea::LeftPane;
            state.tab = ActiveTab::Workspace;
            state.rebuild_tree(registry);
            state.coerce_focus(layout_visibility(full_rect, state));
            state.toast_info(format!(
                "Created session: {} ({})",
                registry.sessions[idx].display_name,
                registry.sessions[idx].workdir.display()
            ));
            true
        }
        EffectResult::HistoricalSessionsLoaded {
            generation,
            entries,
        } => {
            if generation != state.open_session_gen
                || !state.has_overlay_kind(OverlayKind::OpenSession)
            {
                return false;
            }
            state.open_session_entries = entries;
            state.open_session_applied_gen = generation;
            state.open_session_error = None;
            let len = state.filtered_open_sessions().len();
            if len == 0 {
                state.open_session_selected = 0;
            } else {
                state.open_session_selected = state.open_session_selected.min(len - 1);
            }
            true
        }
        EffectResult::ProviderPickerLoaded {
            generation,
            configured_envs,
        } => {
            if generation != state.provider_picker_gen
                || !state.has_overlay_kind(OverlayKind::ProviderPicker)
            {
                return false;
            }
            state.provider_picker_configured_envs = configured_envs;
            state.provider_picker_applied_gen = generation;
            true
        }
        EffectResult::AutonomyLoopsRefreshed { generation } => {
            generation == state.autonomy_gen
                && state.has_overlay_kind(OverlayKind::AutonomyManager)
        }
        EffectResult::ClipboardImageAttached { result } => match result {
            Ok(img) => {
                if state.pending_images.len() >= MAX_IMAGES_PER_PROMPT {
                    state.toast_warn(format!("Max {MAX_IMAGES_PER_PROMPT} images per message"));
                    return true;
                }
                let toast = format!(
                    "Pasted image: {} ({}x{}, {}) · Alt+P preview",
                    img.meta.label,
                    img.meta.width,
                    img.meta.height,
                    format_bytes_human(img.meta.raw_bytes_len)
                );
                state.pending_images.push(img);
                state.bump_preview_gen();
                if !state.has_overlay() {
                    state.set_base_mode(BaseMode::Insert);
                }
                state.toast_info(toast);
                true
            }
            Err(err) => {
                state.toast_error(format!("err: {err}"));
                true
            }
        },
        EffectResult::SessionExported {
            session_id,
            out_path,
            result,
        } => {
            let sess_mut = registry
                .sessions
                .iter_mut()
                .find(|s| s.session_id == session_id);
            match result {
                Ok(()) => {
                    let msg = format!("Exported session to {}", out_path.display());
                    if let Some(sess) = sess_mut {
                        sess.lead_transcript.push_notice("export", &msg, false);
                    }
                    state.toast_info(msg);
                }
                Err(err) => {
                    let msg = format!("Export failed: {err}");
                    if let Some(sess) = sess_mut {
                        sess.lead_transcript.push_notice("export", &msg, true);
                    }
                    state.toast_error(msg);
                }
            }
            true
        }
        EffectResult::LearnSkillFinished { session_id, result } => {
            let sess_mut = registry
                .sessions
                .iter_mut()
                .find(|s| s.session_id == session_id);
            match result {
                Ok((msg, count)) => {
                    if let Some(sess) = sess_mut {
                        sess.lead_transcript.push_notice("learn-skill", &msg, false);
                    }
                    state.toast_info(if count > 0 {
                        format!("Found {count} recovery episode(s) (see transcript)")
                    } else {
                        "No recovery episodes found in this session".to_string()
                    });
                }
                Err(err) => {
                    let msg = format!("Failed to inspect recovery episodes: {err}");
                    if let Some(sess) = sess_mut {
                        sess.lead_transcript.push_notice("learn-skill", &msg, true);
                    }
                    state.toast_error(msg);
                }
            }
            true
        }
        EffectResult::SessionForked {
            source_session_id,
            result,
        } => {
            if state.should_quit {
                return false;
            }
            let info = match result {
                Ok(info) => info,
                Err(err) => {
                    let msg = format!("Fork failed: {err}");
                    if let Some(sess) = registry
                        .sessions
                        .iter_mut()
                        .find(|s| s.session_id == source_session_id)
                    {
                        sess.lead_transcript.push_notice("fork", &msg, true);
                    }
                    state.toast_error(msg);
                    return true;
                }
            };
            let src_seq = info
                .forked_from
                .as_ref()
                .map_or(0, |f| f.source_event_seq);
            match registry
                .resume_existing_session(info.id.clone(), info.workdir.clone())
                .await
            {
                Ok(idx) => {
                    let forked_name = registry.sessions[idx].display_name.clone();
                    if !state.has_overlay() {
                        let switched = state.active_session_idx != idx;
                        state.active_session_idx = idx;
                        state.left_pane = PaneTarget::Lead { session_idx: idx };
                        state.left_scroll.jump_bottom();
                        state.focus = FocusArea::LeftPane;
                        state.last_stage_focus = FocusArea::LeftPane;
                        state.tab = ActiveTab::Workspace;
                        state.completion.clear();
                        if switched {
                            state.board_scroll.jump_top();
                            state.inbox_scroll.jump_top();
                            state.board_selected = 0;
                            state.inbox_selected = 0;
                            state.inbox_expanded = false;
                            state.board_follow_selection.set(true);
                            state.inbox_follow_selection.set(true);
                        }
                        state.rebuild_tree(registry);
                        if let Some(pos) = state.tree_entries.iter().position(|e| {
                            matches!(e, TreeEntry::SessionHeader { session_idx } if *session_idx == idx)
                        }) {
                            state.tree_selected = pos;
                        }
                        state.coerce_focus(layout_visibility(full_rect, state));
                    } else {
                        state.rebuild_tree(registry);
                    }
                    state.toast_info(format!("Forked session: {forked_name} (#{src_seq})"));
                }
                Err(err) => {
                    state.toast_error(format!(
                        "Fork created `{}` but failed to open in TUI: {err}",
                        info.id
                    ));
                }
            }
            true
        }
    }
}
