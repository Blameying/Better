use better_core::SessionConfig;
use better_providers::{ModelEntry, ModelsFetchError, ProviderKind, fetch_models};
use better_session::{AuthStore, ServicePreset, SessionStore, service_presets};
use crossterm::cursor::{Hide, MoveToColumn, MoveUp, Show};
use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::queue;
use crossterm::terminal::{self, Clear, ClearType};
use secrecy::SecretString;
use secrecy::zeroize::{Zeroize, Zeroizing};
use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};

use crate::ui_parser::{UiRenderer, display_width, truncate_ansi_to_width};

/// Result returned after the user completes the interactive Provider setup screen.
#[derive(Debug, Clone)]
pub struct ConfiguredProvider {
    pub label: String,
    pub provider: ProviderKind,
    pub api_base: String,
    pub api_key_env: String,
    pub model: String,
    pub context_window: Option<u64>,
}

#[derive(Debug, Clone)]
pub enum ProviderSetupOutcome {
    Configured(ConfiguredProvider),
    Cancelled,
}

/// Returns true when `api_base` targets a local loopback service (Ollama, vLLM, LM Studio, etc.)
/// where an API key is optional.
pub fn is_loopback_base(api_base: &str) -> bool {
    better_providers::sse::is_loopback(api_base)
}

/// Determine whether interactive startup must force the Provider configuration screen:
/// 1. Neither `~/.better/config.json` exists nor `--provider` / `--api-base` was explicitly passed;
/// 2. Or no API key is available for the active provider (unless `api_base` is a local loopback URL).
pub fn needs_provider_setup(
    store: &SessionStore,
    auth: &AuthStore,
    cfg: &SessionConfig,
    cli_provider_explicit: bool,
) -> bool {
    let has_saved_config = store.settings_path().is_file();
    if !has_saved_config && !cli_provider_explicit {
        return true;
    }
    if is_loopback_base(&cfg.api_base) {
        return false;
    }
    auth.resolve_key(&cfg.api_key_env).is_none()
}

/// Read a secret (such as an API key) from stdin with `*` masking on interactive TTYs,
/// falling back to silent line reading when stdin is piped.
pub fn read_masked_secret(prompt: &str) -> anyhow::Result<SecretString> {
    if !io::stdin().is_terminal() {
        let mut line = Zeroizing::new(String::new());
        io::stdin().read_line(&mut line)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            anyhow::bail!("empty API key; aborted");
        }
        return Ok(SecretString::from(trimmed.to_string()));
    }

    let mut err = io::stderr();
    let stderr_tty = err.is_terminal();
    let prompt_w = display_width(prompt);
    let compute_layout = |cols_raw: u16| -> (bool, usize, usize) {
        let cols = (cols_raw as usize).max(1);
        if prompt_w + 16 < cols {
            (false, cols - prompt_w - 1, cols)
        } else {
            (true, cols.saturating_sub(3), cols)
        }
    };
    let (mut wrapped_prompt, mut max_stars, mut cur_cols) =
        compute_layout(terminal::size().map(|(c, _)| c).unwrap_or(80));
    if stderr_tty && wrapped_prompt {
        err.write_all(prompt.as_bytes())?;
        err.write_all(b"\r\n")?;
    }

    let render_line = |out: &mut io::Stderr,
                       count: usize,
                       use_short_prefix: bool,
                       max_visible: usize,
                       cols: usize|
     -> io::Result<()> {
        if !stderr_tty {
            return Ok(());
        }
        let prefix = if use_short_prefix {
            if cols <= 1 {
                ""
            } else if cols == 2 {
                ">"
            } else {
                "> "
            }
        } else {
            prompt
        };
        queue!(out, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
        out.write_all(prefix.as_bytes())?;
        if max_visible == 0 {
            // Terminal too narrow to display masked stars without wrapping.
        } else if count <= max_visible {
            out.write_all("*".repeat(count).as_bytes())?;
        } else if max_visible >= 4 {
            out.write_all("*".repeat(max_visible - 1).as_bytes())?;
            out.write_all("…".as_bytes())?;
        } else {
            out.write_all("*".repeat(max_visible).as_bytes())?;
        }
        out.flush()
    };

    let _guard = RawModeGuard::enter_stderr()?;
    render_line(&mut err, 0, wrapped_prompt, max_stars, cur_cols)?;

    let mut buf = Zeroizing::new(String::new());
    let mut char_count: usize = 0;

    loop {
        match event::read()? {
            Event::Resize(new_cols, _) => {
                let (next_wrap, next_max, cols) = compute_layout(new_cols);
                cur_cols = cols;
                if next_wrap && !wrapped_prompt && stderr_tty {
                    queue!(err, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
                    err.write_all(prompt.as_bytes())?;
                    err.write_all(b"\r\n")?;
                    wrapped_prompt = true;
                }
                max_stars = if wrapped_prompt {
                    cur_cols.saturating_sub(3)
                } else {
                    next_max
                };
                render_line(&mut err, char_count, wrapped_prompt, max_stars, cur_cols)?;
            }
            Event::Paste(text) => {
                let clean = Zeroizing::new(
                    text.chars()
                        .filter(|c| !c.is_control() && !c.is_whitespace())
                        .collect::<String>(),
                );
                if !clean.is_empty() {
                    let count = clean.chars().count();
                    buf.push_str(&clean);
                    char_count += count;
                    render_line(&mut err, char_count, wrapped_prompt, max_stars, cur_cols)?;
                }
            }
            Event::Key(key) if key.kind != KeyEventKind::Release => {
                let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                let alt = key.modifiers.contains(KeyModifiers::ALT);
                if ctrl && matches!(key.code, KeyCode::Char('c' | 'C' | 'd' | 'D')) {
                    if stderr_tty {
                        err.write_all(b"\r\n")?;
                        err.flush()?;
                    }
                    anyhow::bail!("aborted");
                }
                match key.code {
                    KeyCode::Esc => {
                        if stderr_tty {
                            err.write_all(b"\r\n")?;
                            err.flush()?;
                        }
                        anyhow::bail!("aborted");
                    }
                    KeyCode::Enter => {
                        if stderr_tty {
                            err.write_all(b"\r\n")?;
                            err.flush()?;
                        }
                        break;
                    }
                    KeyCode::Backspace => {
                        if buf.pop().is_some() {
                            char_count = char_count.saturating_sub(1);
                            render_line(&mut err, char_count, wrapped_prompt, max_stars, cur_cols)?;
                        }
                    }
                    KeyCode::Char('u' | 'U') if ctrl => {
                        buf.zeroize();
                        if char_count > 0 {
                            char_count = 0;
                            render_line(&mut err, 0, wrapped_prompt, max_stars, cur_cols)?;
                        }
                    }
                    KeyCode::Char(c) if !ctrl && !alt && !c.is_control() && !c.is_whitespace() => {
                        buf.push(c);
                        char_count += 1;
                        render_line(&mut err, char_count, wrapped_prompt, max_stars, cur_cols)?;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    if buf.is_empty() {
        anyhow::bail!("empty API key; aborted");
    }
    let secret_str = std::mem::take(&mut *buf);
    Ok(SecretString::from(secret_str))
}

/// Launch the inline primary-screen Provider configuration screen.
/// Before connecting to a provider, no hardcoded model names are displayed; once credentials
/// are provided, Better connects to the provider's `/models` endpoint and lists the real
/// models returned by that service.
pub fn run_provider_setup(
    store: &SessionStore,
    auth: &AuthStore,
    renderer: &UiRenderer,
    forced: bool,
    show_banner: bool,
    initial_preset_id: Option<&str>,
) -> anyhow::Result<ProviderSetupOutcome> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        if forced {
            anyhow::bail!(
                "No provider configured. Run `better` in an interactive terminal or `better login <service>` (e.g. `better login deepseek`)."
            );
        }
        anyhow::bail!(
            "`better provider` requires an interactive terminal (TTY). Use `better login <service>` or `better provider list`."
        );
    }

    if show_banner {
        let mut vars = BTreeMap::new();
        vars.insert("version".into(), env!("CARGO_PKG_VERSION").to_string());
        vars.insert("model".into(), "Provider Setup".into());
        vars.insert("provider".into(), "connect a service".into());
        let cwd = std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| ".".into());
        vars.insert("cwd_short".into(), crate::ui_parser::shorten_home(&cwd));
        let banner = renderer.render_banner(&vars);
        let mut out = io::stdout().lock();
        let _ = out.write_all(banner.as_bytes());
        let _ = out.flush();
    }

    let presets = service_presets();
    let initial_idx = initial_preset_id
        .and_then(|id| {
            let low = id.trim().to_ascii_lowercase();
            presets.iter().position(|p| p.id == low)
        })
        .unwrap_or(0);

    let _guard = RawModeGuard::enter()?;
    let mut stdout = io::stdout();
    let mut draw = PanelDraw::default();
    let mut step = Step::SelectProvider {
        selected: initial_idx,
        notice: None,
    };

    draw.render(&mut stdout, renderer, auth, forced, &mut step)?;

    loop {
        match event::read()? {
            Event::Resize(_, _) => {
                draw.render(&mut stdout, renderer, auth, forced, &mut step)?;
            }
            Event::Paste(text) => {
                let cleaned =
                    Zeroizing::new(text.chars().filter(|c| !c.is_control()).collect::<String>());
                if step.insert_paste(&cleaned) {
                    draw.render(&mut stdout, renderer, auth, forced, &mut step)?;
                }
            }
            Event::Key(key) if key.kind != KeyEventKind::Release => {
                match handle_key(key, &mut step, store, auth, renderer, &mut draw, &mut stdout, forced)? {
                    Action::Redraw => {
                        draw.render(&mut stdout, renderer, auth, forced, &mut step)?;
                    }
                    Action::Noop => {}
                    Action::Done(outcome) => {
                        draw.clear(&mut stdout)?;
                        return Ok(outcome);
                    }
                }
            }
            _ => {}
        }
    }
}

const CUSTOM_PROTOCOLS: &[(&str, ProviderKind)] = &[
    ("OpenAI Chat Completions", ProviderKind::OpenAiChat),
    ("OpenAI Responses", ProviderKind::OpenAiResponses),
    ("Anthropic Messages", ProviderKind::Anthropic),
];

/// Connection context carried into the post-connect model selection step.
#[derive(Clone)]
struct PendingTarget {
    label: String,
    provider: ProviderKind,
    api_base: String,
    api_key_env: String,
    new_key: Option<SecretString>,
    origin: TargetOrigin,
}

#[derive(Clone)]
enum TargetOrigin {
    Preset {
        preset_idx: usize,
        preset: &'static ServicePreset,
        has_existing: bool,
    },
    Custom {
        protocol_idx: usize,
        has_existing: bool,
    },
}

enum Step {
    SelectProvider {
        selected: usize,
        notice: Option<String>,
    },
    PresetApiKey {
        preset_idx: usize,
        preset: &'static ServicePreset,
        key_buf: Zeroizing<String>,
        has_existing: bool,
        error: Option<String>,
    },
    CustomProtocol {
        selected: usize,
    },
    CustomBaseUrl {
        protocol_idx: usize,
        protocol: ProviderKind,
        base_buf: String,
        error: Option<String>,
    },
    CustomApiKey {
        protocol_idx: usize,
        protocol: ProviderKind,
        api_base: String,
        key_buf: Zeroizing<String>,
        has_existing: bool,
        error: Option<String>,
    },
    Connecting {
        label: String,
        api_base: String,
    },
    SelectModel {
        target: PendingTarget,
        models: Vec<ModelEntry>,
        filter: String,
        selected: usize,
        scroll: usize,
    },
    ManualModel {
        target: PendingTarget,
        model_buf: String,
        note: Option<String>,
        error: Option<String>,
        back_models: Option<Vec<ModelEntry>>,
    },
}

impl Step {
    fn insert_paste(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        match self {
            Step::PresetApiKey { key_buf, error, .. }
            | Step::CustomApiKey { key_buf, error, .. } => {
                let compact = Zeroizing::new(
                    text.chars()
                        .filter(|c| !c.is_whitespace())
                        .collect::<String>(),
                );
                if compact.is_empty() {
                    return false;
                }
                key_buf.push_str(&compact);
                *error = None;
                true
            }
            Step::CustomBaseUrl {
                base_buf, error, ..
            } => {
                base_buf.push_str(text.trim());
                *error = None;
                true
            }
            Step::ManualModel {
                model_buf, error, ..
            } => {
                model_buf.push_str(text.trim());
                *error = None;
                true
            }
            Step::SelectModel {
                filter,
                selected,
                scroll,
                ..
            } => {
                filter.push_str(text.trim());
                *selected = 0;
                *scroll = 0;
                true
            }
            Step::SelectProvider { .. }
            | Step::CustomProtocol { .. }
            | Step::Connecting { .. } => false,
        }
    }
}

enum Action {
    Redraw,
    Noop,
    Done(ProviderSetupOutcome),
}

#[allow(clippy::too_many_arguments)]
fn handle_key(
    key: KeyEvent,
    step: &mut Step,
    store: &SessionStore,
    auth: &AuthStore,
    renderer: &UiRenderer,
    draw: &mut PanelDraw,
    stdout: &mut io::Stdout,
    forced: bool,
) -> anyhow::Result<Action> {
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);

    if ctrl && matches!(key.code, KeyCode::Char('c' | 'C' | 'd' | 'D')) {
        return Ok(Action::Done(ProviderSetupOutcome::Cancelled));
    }

    match step {
        Step::SelectProvider { selected, notice } => {
            let total = service_presets().len() + 1;
            match key.code {
                KeyCode::Up | KeyCode::Char('k') if !ctrl => {
                    *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                    *notice = None;
                    Ok(Action::Redraw)
                }
                KeyCode::Down | KeyCode::Char('j') if !ctrl => {
                    *selected = (*selected + 1) % total;
                    *notice = None;
                    Ok(Action::Redraw)
                }
                KeyCode::Char('p') if ctrl => {
                    *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                    *notice = None;
                    Ok(Action::Redraw)
                }
                KeyCode::Char('n') if ctrl => {
                    *selected = (*selected + 1) % total;
                    *notice = None;
                    Ok(Action::Redraw)
                }
                KeyCode::Esc => {
                    if forced {
                        *notice = Some(
                            "Please select and configure a provider to continue (Ctrl+C to exit)."
                                .into(),
                        );
                        Ok(Action::Redraw)
                    } else {
                        Ok(Action::Done(ProviderSetupOutcome::Cancelled))
                    }
                }
                KeyCode::Enter => {
                    let presets = service_presets();
                    let idx = *selected;
                    if idx < presets.len() {
                        let preset = &presets[idx];
                        let has_existing = auth.resolve_key(preset.api_key_env).is_some();
                        *step = Step::PresetApiKey {
                            preset_idx: idx,
                            preset,
                            key_buf: Zeroizing::new(String::new()),
                            has_existing,
                            error: None,
                        };
                    } else {
                        *step = Step::CustomProtocol { selected: 0 };
                    }
                    Ok(Action::Redraw)
                }
                _ => Ok(Action::Noop),
            }
        }
        Step::PresetApiKey {
            preset_idx,
            preset,
            key_buf,
            has_existing,
            error,
        } => match key.code {
            KeyCode::Esc => {
                let idx = *preset_idx;
                *step = Step::SelectProvider {
                    selected: idx,
                    notice: None,
                };
                Ok(Action::Redraw)
            }
            KeyCode::Enter => {
                let trimmed = key_buf.trim().to_string();
                if trimmed.is_empty() && !*has_existing {
                    *error = Some(format!(
                        "API key ({}) is required. Paste your key or press Esc to go back.",
                        preset.api_key_env
                    ));
                    return Ok(Action::Redraw);
                }
                let new_key = (!trimmed.is_empty()).then(|| SecretString::from(trimmed));
                let target = PendingTarget {
                    label: preset.label.to_string(),
                    provider: preset.provider,
                    api_base: preset.api_base.to_string(),
                    api_key_env: preset.api_key_env.to_string(),
                    new_key,
                    origin: TargetOrigin::Preset {
                        preset_idx: *preset_idx,
                        preset,
                        has_existing: *has_existing,
                    },
                };
                connect_and_discover(step, target, auth, renderer, draw, stdout, forced)?;
                Ok(Action::Redraw)
            }
            KeyCode::Backspace => {
                if key_buf.pop().is_some() {
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char('u' | 'U') if ctrl => {
                if !key_buf.is_empty() {
                    key_buf.zeroize();
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                if !c.is_control() && !c.is_whitespace() {
                    key_buf.push(c);
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            _ => Ok(Action::Noop),
        },
        Step::CustomProtocol { selected } => {
            let total = CUSTOM_PROTOCOLS.len();
            match key.code {
                KeyCode::Up | KeyCode::Char('k') if !ctrl => {
                    *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                    Ok(Action::Redraw)
                }
                KeyCode::Down | KeyCode::Char('j') if !ctrl => {
                    *selected = (*selected + 1) % total;
                    Ok(Action::Redraw)
                }
                KeyCode::Esc => {
                    *step = Step::SelectProvider {
                        selected: service_presets().len(),
                        notice: None,
                    };
                    Ok(Action::Redraw)
                }
                KeyCode::Enter => {
                    let idx = *selected;
                    let protocol = CUSTOM_PROTOCOLS[idx].1;
                    *step = Step::CustomBaseUrl {
                        protocol_idx: idx,
                        protocol,
                        base_buf: String::new(),
                        error: None,
                    };
                    Ok(Action::Redraw)
                }
                _ => Ok(Action::Noop),
            }
        }
        Step::CustomBaseUrl {
            protocol_idx,
            protocol,
            base_buf,
            error,
        } => match key.code {
            KeyCode::Esc => {
                let idx = *protocol_idx;
                *step = Step::CustomProtocol { selected: idx };
                Ok(Action::Redraw)
            }
            KeyCode::Enter => {
                let base = base_buf.trim().trim_end_matches('/').to_string();
                let valid = url::Url::parse(&base)
                    .ok()
                    .is_some_and(|u| matches!(u.scheme(), "http" | "https"));
                if !valid {
                    *error = Some("Enter a valid http:// or https:// base URL.".into());
                    return Ok(Action::Redraw);
                }
                let idx = *protocol_idx;
                let proto = *protocol;
                let has_existing = auth.resolve_key("CUSTOM_API_KEY").is_some();
                *step = Step::CustomApiKey {
                    protocol_idx: idx,
                    protocol: proto,
                    api_base: base,
                    key_buf: Zeroizing::new(String::new()),
                    has_existing,
                    error: None,
                };
                Ok(Action::Redraw)
            }
            KeyCode::Backspace => {
                if base_buf.pop().is_some() {
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char('u' | 'U') if ctrl => {
                if !base_buf.is_empty() {
                    base_buf.clear();
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                if !c.is_control() && !c.is_whitespace() {
                    base_buf.push(c);
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            _ => Ok(Action::Noop),
        },
        Step::CustomApiKey {
            protocol_idx,
            protocol,
            api_base,
            key_buf,
            has_existing,
            error,
        } => match key.code {
            KeyCode::Esc => {
                let idx = *protocol_idx;
                let proto = *protocol;
                let base = api_base.clone();
                *step = Step::CustomBaseUrl {
                    protocol_idx: idx,
                    protocol: proto,
                    base_buf: base,
                    error: None,
                };
                Ok(Action::Redraw)
            }
            KeyCode::Enter => {
                let trimmed = key_buf.trim().to_string();
                let loopback = is_loopback_base(api_base);
                if trimmed.is_empty() && !*has_existing && !loopback {
                    *error = Some(
                        "API key is required for non-local endpoints (or press Esc to go back)."
                            .into(),
                    );
                    return Ok(Action::Redraw);
                }
                let new_key = (!trimmed.is_empty()).then(|| SecretString::from(trimmed));
                // Do not bind stored `CUSTOM_API_KEY` to a keyless local loopback endpoint.
                let api_key_env = if loopback && new_key.is_none() {
                    String::new()
                } else {
                    "CUSTOM_API_KEY".to_string()
                };
                let target = PendingTarget {
                    label: format!("Custom ({})", protocol.as_str()),
                    provider: *protocol,
                    api_base: api_base.clone(),
                    api_key_env,
                    new_key,
                    origin: TargetOrigin::Custom {
                        protocol_idx: *protocol_idx,
                        has_existing: *has_existing,
                    },
                };
                connect_and_discover(step, target, auth, renderer, draw, stdout, forced)?;
                Ok(Action::Redraw)
            }
            KeyCode::Backspace => {
                if key_buf.pop().is_some() {
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char('u' | 'U') if ctrl => {
                if !key_buf.is_empty() {
                    key_buf.zeroize();
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                if !c.is_control() && !c.is_whitespace() {
                    key_buf.push(c);
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            _ => Ok(Action::Noop),
        },
        Step::SelectModel {
            target,
            models,
            filter,
            selected,
            scroll,
        } => {
            let filtered = filter_models(models, filter);
            // Last option is always "Enter custom model ID..."
            let total = filtered.len() + 1;
            match key.code {
                KeyCode::Up => {
                    *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                    Ok(Action::Redraw)
                }
                KeyCode::Down => {
                    *selected = (*selected + 1) % total;
                    Ok(Action::Redraw)
                }
                KeyCode::Char('p') if ctrl => {
                    *selected = if *selected == 0 { total - 1 } else { *selected - 1 };
                    Ok(Action::Redraw)
                }
                KeyCode::Char('n') if ctrl => {
                    *selected = (*selected + 1) % total;
                    Ok(Action::Redraw)
                }
                KeyCode::Esc => {
                    if !filter.is_empty() {
                        filter.clear();
                        *selected = 0;
                        *scroll = 0;
                    } else {
                        let back = back_to_key_step(target, None);
                        *step = back;
                    }
                    Ok(Action::Redraw)
                }
                KeyCode::Backspace => {
                    if filter.pop().is_some() {
                        *selected = 0;
                        *scroll = 0;
                        Ok(Action::Redraw)
                    } else {
                        Ok(Action::Noop)
                    }
                }
                KeyCode::Char('u' | 'U') if ctrl => {
                    if !filter.is_empty() {
                        filter.clear();
                        *selected = 0;
                        *scroll = 0;
                        Ok(Action::Redraw)
                    } else {
                        Ok(Action::Noop)
                    }
                }
                KeyCode::Enter => {
                    let idx = (*selected).min(total - 1);
                    if idx < filtered.len() {
                        let chosen = filtered[idx];
                        let configured = save_configuration(
                            store,
                            auth,
                            target,
                            chosen.id.clone(),
                            chosen.context_window,
                        )?;
                        Ok(Action::Done(ProviderSetupOutcome::Configured(configured)))
                    } else {
                        let t = target.clone();
                        let back_list = models.clone();
                        let seed = filter.clone();
                        *step = Step::ManualModel {
                            target: t,
                            model_buf: seed,
                            note: Some("Enter a custom model ID supported by this provider:".into()),
                            error: None,
                            back_models: Some(back_list),
                        };
                        Ok(Action::Redraw)
                    }
                }
                KeyCode::Char(c) if !ctrl && !alt => {
                    if !c.is_control() && !c.is_whitespace() {
                        filter.push(c);
                        *selected = 0;
                        *scroll = 0;
                        Ok(Action::Redraw)
                    } else {
                        Ok(Action::Noop)
                    }
                }
                _ => Ok(Action::Noop),
            }
        }
        Step::ManualModel {
            target,
            model_buf,
            error,
            back_models,
            ..
        } => match key.code {
            KeyCode::Esc => {
                if let Some(models) = back_models.take() {
                    let t = target.clone();
                    *step = Step::SelectModel {
                        target: t,
                        models,
                        filter: String::new(),
                        selected: 0,
                        scroll: 0,
                    };
                } else {
                    *step = back_to_key_step(target, None);
                }
                Ok(Action::Redraw)
            }
            KeyCode::Enter => {
                let model = model_buf.trim().to_string();
                if model.is_empty() {
                    *error = Some("Model ID cannot be empty.".into());
                    return Ok(Action::Redraw);
                }
                let configured = save_configuration(store, auth, target, model, None)?;
                Ok(Action::Done(ProviderSetupOutcome::Configured(configured)))
            }
            KeyCode::Backspace => {
                if model_buf.pop().is_some() {
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char('u' | 'U') if ctrl => {
                if !model_buf.is_empty() {
                    model_buf.clear();
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            KeyCode::Char(c) if !ctrl && !alt => {
                if !c.is_control() {
                    model_buf.push(c);
                    *error = None;
                    Ok(Action::Redraw)
                } else {
                    Ok(Action::Noop)
                }
            }
            _ => Ok(Action::Noop),
        },
        Step::Connecting { .. } => Ok(Action::Noop),
    }
}

fn connect_and_discover(
    step: &mut Step,
    target: PendingTarget,
    auth: &AuthStore,
    renderer: &UiRenderer,
    draw: &mut PanelDraw,
    stdout: &mut io::Stdout,
    forced: bool,
) -> anyhow::Result<()> {
    *step = Step::Connecting {
        label: target.label.clone(),
        api_base: target.api_base.clone(),
    };
    draw.render(stdout, renderer, auth, forced, step)?;

    let effective_key = target
        .new_key
        .clone()
        .or_else(|| auth.resolve_key(&target.api_key_env));

    let fetched = tokio::runtime::Handle::current().block_on(fetch_models(
        target.provider,
        &target.api_base,
        effective_key.as_ref(),
    ));

    match fetched {
        Ok(models) if !models.is_empty() => {
            let safe_models: Vec<ModelEntry> = models
                .into_iter()
                .map(|mut m| {
                    m.id = better_session::sanitize_terminal_compact(&m.id);
                    m.display_name = m
                        .display_name
                        .as_deref()
                        .map(better_session::sanitize_terminal_compact)
                        .filter(|s| !s.is_empty());
                    m
                })
                .filter(|m| !m.id.is_empty())
                .collect();
            if safe_models.is_empty() {
                *step = Step::ManualModel {
                    target,
                    model_buf: String::new(),
                    note: Some(
                        "Connected, but the provider returned an empty /models list. Enter a model ID:"
                            .into(),
                    ),
                    error: None,
                    back_models: None,
                };
            } else {
                *step = Step::SelectModel {
                    target,
                    models: safe_models,
                    filter: String::new(),
                    selected: 0,
                    scroll: 0,
                };
            }
        }
        Ok(_) => {
            *step = Step::ManualModel {
                target,
                model_buf: String::new(),
                note: Some(
                    "Connected, but the provider returned an empty /models list. Enter a model ID:"
                        .into(),
                ),
                error: None,
                back_models: None,
            };
        }
        Err(ModelsFetchError::AuthFailed { status, message }) => {
            let safe_msg = better_session::sanitize_terminal_compact(&message);
            let err_msg = if safe_msg.is_empty() {
                format!("Authentication failed (HTTP {status}). Check your API key and try again.")
            } else {
                format!("Authentication failed (HTTP {status}): {safe_msg}")
            };
            *step = back_to_key_step(&target, Some(err_msg));
        }
        Err(ModelsFetchError::Unavailable(reason)) => {
            let safe_reason = better_session::sanitize_terminal_compact(&reason);
            *step = Step::ManualModel {
                target,
                model_buf: String::new(),
                note: Some(format!(
                    "Could not fetch /models ({safe_reason}). Enter the model ID manually:"
                )),
                error: None,
                back_models: None,
            };
        }
    }
    Ok(())
}

fn back_to_key_step(target: &PendingTarget, error: Option<String>) -> Step {
    match &target.origin {
        TargetOrigin::Preset {
            preset_idx,
            preset,
            has_existing,
        } => Step::PresetApiKey {
            preset_idx: *preset_idx,
            preset,
            key_buf: Zeroizing::new(String::new()),
            has_existing: *has_existing,
            error,
        },
        TargetOrigin::Custom {
            protocol_idx,
            has_existing,
        } => Step::CustomApiKey {
            protocol_idx: *protocol_idx,
            protocol: target.provider,
            api_base: target.api_base.clone(),
            key_buf: Zeroizing::new(String::new()),
            has_existing: *has_existing,
            error,
        },
    }
}

fn save_configuration(
    store: &SessionStore,
    auth: &AuthStore,
    target: &PendingTarget,
    model: String,
    context_window: Option<u64>,
) -> anyhow::Result<ConfiguredProvider> {
    if let Some(key) = target.new_key.as_ref() {
        auth.save_key(&target.api_key_env, key)?;
    }
    store.update_settings(|settings| {
        settings.provider = target.provider;
        settings.api_base = target.api_base.clone();
        settings.api_key_env = target.api_key_env.clone();
        settings.model = model.clone();
    })?;

    Ok(ConfiguredProvider {
        label: target.label.clone(),
        provider: target.provider,
        api_base: target.api_base.clone(),
        api_key_env: target.api_key_env.clone(),
        model,
        context_window,
    })
}

fn filter_models<'a>(models: &'a [ModelEntry], query: &str) -> Vec<&'a ModelEntry> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return models.iter().collect();
    }
    let mut out: Vec<&ModelEntry> = models
        .iter()
        .filter(|m| m.id.to_ascii_lowercase().starts_with(&q))
        .collect();
    for m in models {
        let low_id = m.id.to_ascii_lowercase();
        let low_name = m
            .display_name
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        if !low_id.starts_with(&q) && (low_id.contains(&q) || low_name.contains(&q)) {
            out.push(m);
        }
    }
    out
}

fn format_model_meta(m: &ModelEntry) -> String {
    let win = m.context_window.map(format_window);
    match (&m.display_name, win) {
        (Some(name), Some(w)) => format!("{name} · {w}"),
        (Some(name), None) => name.clone(),
        (None, Some(w)) => w,
        (None, None) => String::new(),
    }
}

fn format_window(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{:.1}M ctx", tokens as f64 / 1_000_000.0)
    } else if tokens >= 1_000 {
        format!("{}k ctx", tokens / 1_000)
    } else {
        format!("{tokens} ctx")
    }
}

enum RawModeStream {
    Stdout,
    Stderr,
}

struct RawModeGuard {
    stream: RawModeStream,
}

impl RawModeGuard {
    fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let mut out = io::stdout();
        let _ = queue!(out, EnableBracketedPaste);
        let _ = out.flush();
        Ok(Self {
            stream: RawModeStream::Stdout,
        })
    }

    fn enter_stderr() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        if io::stderr().is_terminal() {
            let mut err = io::stderr();
            let _ = queue!(err, EnableBracketedPaste);
            let _ = err.flush();
        }
        Ok(Self {
            stream: RawModeStream::Stderr,
        })
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        match self.stream {
            RawModeStream::Stdout => {
                let mut out = io::stdout();
                let _ = queue!(out, DisableBracketedPaste, Show);
                let _ = out.flush();
            }
            RawModeStream::Stderr => {
                if io::stderr().is_terminal() {
                    let mut err = io::stderr();
                    let _ = queue!(err, DisableBracketedPaste);
                    let _ = err.flush();
                }
            }
        }
        let _ = terminal::disable_raw_mode();
    }
}

#[derive(Default)]
struct PanelDraw {
    has_drawn: bool,
    cursor_row_offset: u16,
}

impl PanelDraw {
    fn render(
        &mut self,
        stdout: &mut io::Stdout,
        renderer: &UiRenderer,
        auth: &AuthStore,
        forced: bool,
        step: &mut Step,
    ) -> io::Result<()> {
        let (term_cols, term_rows) = terminal::size().unwrap_or((80, 24));
        let cols = (term_cols as usize).max(1);
        let rows = (term_rows as usize).max(12);

        let top_rule = renderer.render_rule(cols);
        let bottom_rule = renderer.render_rule(cols);
        let prompt = renderer.render_element("prompt", &BTreeMap::new());
        let prompt_w = display_width(&prompt);

        let mut lines: Vec<String> = Vec::new();
        lines.push(top_rule);

        let mut cursor_pos: Option<(usize, usize)> = None;

        match step {
            Step::SelectProvider { selected, notice } => {
                let subtitle = if forced {
                    "No provider configured yet. Select a service to connect:"
                } else {
                    "Select a provider to connect or switch to:"
                };
                push_header(&mut lines, renderer, "Select Provider", subtitle, cols);
                lines.push(String::new());

                let presets = service_presets();
                for (i, p) in presets.iter().enumerate() {
                    let badge = if auth.resolve_key(p.api_key_env).is_some() {
                        "provider_badge_ok"
                    } else {
                        "provider_badge_unset"
                    };
                    lines.push(renderer.render_provider_item(
                        p.label,
                        p.provider.as_str(),
                        badge,
                        i == *selected,
                        cols,
                    ));
                }
                lines.push(renderer.render_provider_item(
                    "Custom (OpenAI / Anthropic)",
                    "custom endpoint",
                    "provider_badge_custom",
                    *selected == presets.len(),
                    cols,
                ));

                if let Some(msg) = notice {
                    lines.push(String::new());
                    let err_line = renderer
                        .render_message("system_error", msg.as_str())
                        .replace(['\r', '\n'], "");
                    lines.push(truncate_ansi_to_width(&format!("  {err_line}"), cols));
                }

                lines.push(bottom_rule);
                let hint = if forced {
                    "↑/↓ navigate · Enter connect · Ctrl+C exit"
                } else {
                    "↑/↓ navigate · Enter connect · Esc cancel"
                };
                lines.push(render_footer(renderer, hint, "provider setup", cols));
            }
            Step::PresetApiKey {
                preset,
                key_buf,
                has_existing,
                error,
                ..
            } => {
                let subtitle = if *has_existing {
                    format!(
                        "{} is already configured — press Enter to connect with it, or paste a new key:",
                        preset.api_key_env
                    )
                } else {
                    format!(
                        "Paste your {} API key ({}) to connect and load available models:",
                        preset.label, preset.api_key_env
                    )
                };
                push_header(
                    &mut lines,
                    renderer,
                    &format!("Connect {} · Step 1/2", preset.label),
                    &subtitle,
                    cols,
                );
                lines.push(String::new());

                let masked = mask_secret(key_buf, cols.saturating_sub(prompt_w + 2));
                let input_row = lines.len();
                lines.push(format!("{prompt}{masked}"));
                cursor_pos = Some((
                    input_row,
                    (prompt_w + display_width(&masked)).min(cols.saturating_sub(1)),
                ));

                if let Some(err) = error {
                    let err_line = renderer
                        .render_message("system_error", err.as_str())
                        .replace(['\r', '\n'], "");
                    lines.push(truncate_ansi_to_width(&format!("  {err_line}"), cols));
                }

                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "Enter connect · Esc back · Ctrl+U clear",
                    preset.api_base,
                    cols,
                ));
            }
            Step::CustomProtocol { selected } => {
                push_header(
                    &mut lines,
                    renderer,
                    "Custom Provider · Step 1/3",
                    "Select API protocol:",
                    cols,
                );
                lines.push(String::new());
                for (i, (label, kind)) in CUSTOM_PROTOCOLS.iter().enumerate() {
                    lines.push(renderer.render_provider_item(
                        label,
                        kind.as_str(),
                        "provider_badge_custom",
                        i == *selected,
                        cols,
                    ));
                }
                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "↑/↓ navigate · Enter next · Esc back",
                    "custom provider",
                    cols,
                ));
            }
            Step::CustomBaseUrl {
                protocol,
                base_buf,
                error,
                ..
            } => {
                push_header(
                    &mut lines,
                    renderer,
                    "Custom Provider · Step 2/3",
                    "Enter API Base URL (e.g. https://api.example.com/v1 or http://127.0.0.1:11434/v1):",
                    cols,
                );
                lines.push(String::new());
                let visible = tail_to_width(base_buf, cols.saturating_sub(prompt_w + 2));
                let input_row = lines.len();
                lines.push(format!("{prompt}{visible}"));
                cursor_pos = Some((
                    input_row,
                    (prompt_w + display_width(visible)).min(cols.saturating_sub(1)),
                ));
                if let Some(err) = error {
                    let err_line = renderer
                        .render_message("system_error", err.as_str())
                        .replace(['\r', '\n'], "");
                    lines.push(truncate_ansi_to_width(&format!("  {err_line}"), cols));
                }
                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "Enter next · Esc back · Ctrl+U clear",
                    protocol.as_str(),
                    cols,
                ));
            }
            Step::CustomApiKey {
                protocol,
                api_base,
                key_buf,
                has_existing,
                error,
                ..
            } => {
                let subtitle = if is_loopback_base(api_base) {
                    "API key is optional for local loopback endpoints — press Enter to connect:"
                } else if *has_existing {
                    "CUSTOM_API_KEY already configured — press Enter to connect, or paste a new key:"
                } else {
                    "Paste your API key to connect and load available models:"
                };
                push_header(
                    &mut lines,
                    renderer,
                    "Custom Provider · Step 3/3",
                    subtitle,
                    cols,
                );
                lines.push(String::new());
                let masked = mask_secret(key_buf, cols.saturating_sub(prompt_w + 2));
                let input_row = lines.len();
                lines.push(format!("{prompt}{masked}"));
                cursor_pos = Some((
                    input_row,
                    (prompt_w + display_width(&masked)).min(cols.saturating_sub(1)),
                ));
                if let Some(err) = error {
                    let err_line = renderer
                        .render_message("system_error", err.as_str())
                        .replace(['\r', '\n'], "");
                    lines.push(truncate_ansi_to_width(&format!("  {err_line}"), cols));
                }
                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "Enter connect · Esc back · Ctrl+U clear",
                    protocol.as_str(),
                    cols,
                ));
            }
            Step::Connecting { label, api_base } => {
                push_header(
                    &mut lines,
                    renderer,
                    &format!("Connecting to {label}..."),
                    &format!("Querying available models from {api_base}/models"),
                    cols,
                );
                lines.push(bottom_rule);
                lines.push(render_footer(renderer, "please wait...", api_base, cols));
            }
            Step::SelectModel {
                target,
                models,
                filter,
                selected,
                scroll,
            } => {
                let filtered = filter_models(models, filter);
                let total = filtered.len() + 1;
                let max_visible = rows.saturating_sub(10).clamp(4, 8);
                if *selected >= total {
                    *selected = total.saturating_sub(1);
                }
                if *selected < *scroll {
                    *scroll = *selected;
                } else if *selected >= *scroll + max_visible {
                    *scroll = *selected + 1 - max_visible;
                }
                let max_scroll = total.saturating_sub(max_visible);
                if *scroll > max_scroll {
                    *scroll = max_scroll;
                }

                let subtitle = if filter.is_empty() {
                    format!(
                        "Connected ({} models available). Select a model or type to filter:",
                        models.len()
                    )
                } else {
                    format!("Filter: {filter} ({} matches)", filtered.len())
                };
                push_header(
                    &mut lines,
                    renderer,
                    &format!("Select Model · {}", target.label),
                    &subtitle,
                    cols,
                );
                lines.push(String::new());

                let start = *scroll;
                let end = (start + max_visible).min(total);
                for idx in start..end {
                    let is_sel = idx == *selected;
                    if idx < filtered.len() {
                        let m = filtered[idx];
                        let meta = format_model_meta(m);
                        lines.push(renderer.render_model_item(&m.id, &meta, is_sel, cols));
                    } else {
                        lines.push(renderer.render_model_item(
                            "Custom model ID...",
                            "enter model name manually",
                            is_sel,
                            cols,
                        ));
                    }
                }
                let above = start;
                let below = total.saturating_sub(end);
                if above > 0 || below > 0 {
                    let more = renderer.render_completion_more(above, below, cols);
                    if !more.is_empty() {
                        lines.push(more);
                    }
                }

                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "↑/↓ navigate · type to filter · Enter select · Esc back",
                    &target.api_base,
                    cols,
                ));
            }
            Step::ManualModel {
                target,
                model_buf,
                note,
                error,
                ..
            } => {
                let subtitle = note
                    .as_deref()
                    .unwrap_or("Enter a model ID supported by this provider:");
                push_header(
                    &mut lines,
                    renderer,
                    &format!("Model ID · {}", target.label),
                    subtitle,
                    cols,
                );
                lines.push(String::new());

                let visible = tail_to_width(model_buf, cols.saturating_sub(prompt_w + 2));
                let input_row = lines.len();
                lines.push(format!("{prompt}{visible}"));
                cursor_pos = Some((
                    input_row,
                    (prompt_w + display_width(visible)).min(cols.saturating_sub(1)),
                ));

                if let Some(err) = error {
                    let err_line = renderer
                        .render_message("system_error", err.as_str())
                        .replace(['\r', '\n'], "");
                    lines.push(truncate_ansi_to_width(&format!("  {err_line}"), cols));
                }

                lines.push(bottom_rule);
                lines.push(render_footer(
                    renderer,
                    "Enter save & start · Esc back · Ctrl+U clear",
                    target.provider.as_str(),
                    cols,
                ));
            }
        }

        let mut frame: Vec<u8> = Vec::with_capacity(2048);
        queue!(frame, Hide)?;
        if self.has_drawn && self.cursor_row_offset > 0 {
            queue!(frame, MoveUp(self.cursor_row_offset))?;
        }
        queue!(frame, MoveToColumn(0), Clear(ClearType::FromCursorDown))?;

        for (i, line) in lines.iter().enumerate() {
            if i > 0 {
                frame.extend_from_slice(b"\r\n");
            }
            frame.extend_from_slice(line.as_bytes());
        }

        let last_row = lines.len().saturating_sub(1) as u16;
        if let Some((target_row, target_col)) = cursor_pos {
            let target_row_u16 = target_row as u16;
            let up = last_row.saturating_sub(target_row_u16);
            if up > 0 {
                queue!(frame, MoveUp(up))?;
            }
            queue!(frame, MoveToColumn(target_col as u16), Show)?;
            self.cursor_row_offset = target_row_u16;
        } else {
            self.cursor_row_offset = last_row;
        }

        stdout.write_all(&frame)?;
        stdout.flush()?;
        self.has_drawn = true;
        Ok(())
    }

    fn clear(&mut self, stdout: &mut io::Stdout) -> io::Result<()> {
        if !self.has_drawn {
            return Ok(());
        }
        let mut frame: Vec<u8> = Vec::with_capacity(64);
        if self.cursor_row_offset > 0 {
            queue!(frame, MoveUp(self.cursor_row_offset))?;
        }
        queue!(
            frame,
            MoveToColumn(0),
            Clear(ClearType::FromCursorDown),
            Show
        )?;
        stdout.write_all(&frame)?;
        stdout.flush()?;
        self.has_drawn = false;
        self.cursor_row_offset = 0;
        Ok(())
    }
}

fn push_header(
    lines: &mut Vec<String>,
    renderer: &UiRenderer,
    title: &str,
    subtitle: &str,
    cols: usize,
) {
    let mut vars = BTreeMap::new();
    vars.insert("title".into(), title.to_string());
    vars.insert("subtitle".into(), subtitle.to_string());
    let rendered = renderer.render_element("provider_header", &vars);
    for l in rendered.lines() {
        lines.push(truncate_ansi_to_width(l, cols));
    }
}

fn render_footer(renderer: &UiRenderer, left: &str, right: &str, cols: usize) -> String {
    let mut lv = BTreeMap::new();
    lv.insert("left".into(), left.to_string());
    let left_s = renderer
        .render_element("provider_footer", &lv)
        .replace(['\r', '\n'], " ");
    let mut rv = BTreeMap::new();
    rv.insert("left".into(), right.to_string());
    let right_s = renderer
        .render_element("provider_footer", &rv)
        .replace(['\r', '\n'], " ");

    let lw = display_width(&left_s);
    let rw = display_width(&right_s);
    if lw + rw < cols {
        format!("{left_s}{}{right_s}", " ".repeat(cols - lw - rw))
    } else {
        truncate_ansi_to_width(&left_s, cols)
    }
}

fn mask_secret(s: &str, max_cols: usize) -> String {
    let count = s.chars().count().min(max_cols);
    "•".repeat(count)
}

fn tail_to_width(s: &str, max_cols: usize) -> &str {
    if display_width(s) <= max_cols {
        return s;
    }
    let mut start = s.len();
    let mut acc = 0usize;
    for (idx, ch) in s.char_indices().rev() {
        let w = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if acc + w > max_cols {
            break;
        }
        acc += w;
        start = idx;
    }
    &s[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_setup_when_no_config_or_missing_key() {
        let dir = tempfile::tempdir().unwrap();
        let store = SessionStore::new(dir.path().to_path_buf());
        let auth = AuthStore::new(dir.path());
        let cfg = SessionConfig {
            api_key_env: "BETTER_TEST_UNSET_KEY_XYZ".into(),
            ..SessionConfig::default()
        };

        assert!(needs_provider_setup(&store, &auth, &cfg, false));
        assert!(needs_provider_setup(&store, &auth, &cfg, true));

        let settings = better_session::UserSettings {
            api_key_env: cfg.api_key_env.clone(),
            ..better_session::UserSettings::default()
        };
        store.save_settings(&settings).unwrap();
        auth.save_key(&cfg.api_key_env, &SecretString::from("sk-test".to_string()))
            .unwrap();
        assert!(!needs_provider_setup(&store, &auth, &cfg, false));

        let mut local_cfg = cfg.clone();
        local_cfg.api_base = "http://127.0.0.1:11434/v1".into();
        local_cfg.api_key_env = "BETTER_OTHER_UNSET_KEY".into();
        assert!(!needs_provider_setup(&store, &auth, &local_cfg, false));
    }

    #[test]
    fn detects_loopback_urls() {
        assert!(is_loopback_base("http://127.0.0.1:11434/v1"));
        assert!(is_loopback_base("http://localhost:8000/v1"));
        assert!(is_loopback_base("http://[::1]:8080/v1"));
        assert!(!is_loopback_base("https://api.deepseek.com/v1"));
        assert!(!is_loopback_base("http://127.0.0.1.evil.com/v1"));
        assert!(!is_loopback_base("http://localhost.evil.com/v1"));
    }

    #[test]
    fn filters_live_models_by_prefix_then_substring() {
        let models = vec![
            ModelEntry {
                id: "deepseek-v4-pro".into(),
                display_name: Some("DeepSeek-V4-Pro".into()),
                context_window: Some(1_048_576),
            },
            ModelEntry {
                id: "deepseek-flash".into(),
                display_name: Some("DeepSeek-V4.1-Flash".into()),
                context_window: Some(1_048_576),
            },
        ];
        let hits = filter_models(&models, "flash");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "deepseek-flash");
    }
}
