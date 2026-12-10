//! Unified Slash command registry, parser, arity/scope validator, and `/help` formatter shared
//! by both `better-cli` (inline REPL) and `better-tui` (full-screen TUI).

use better_session::{ExportFormat, SlashCommandEntry};

/// Interactive frontend surface consuming the shared Slash command table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontendSurface {
    Repl,
    Tui,
}

/// Execution scope of a Slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlashScope {
    /// Available regardless of focused pane (`Lead`, `Subagent`, `ExternalPeer`).
    Global,
    /// Requires a `Lead` session target (rejected locally on non-Lead panes).
    LeadSession,
}

/// Argument arity expectation for local validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlashArity {
    /// Rejects any trailing arguments or multiline input.
    None,
    /// Accepts zero or more arguments.
    Optional,
}

/// Canonical specification for a built-in Slash command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlashCommandSpec {
    pub cmd: &'static str,
    pub usage: &'static str,
    pub desc: &'static str,
    pub takes_arg: bool,
    pub arity: SlashArity,
    pub scope: SlashScope,
    pub surfaces: &'static [FrontendSurface],
}

impl SlashCommandSpec {
    pub const fn supports(&self, surface: FrontendSurface) -> bool {
        let mut i = 0;
        while i < self.surfaces.len() {
            if matches!(
                (self.surfaces[i], surface),
                (FrontendSurface::Repl, FrontendSurface::Repl)
                    | (FrontendSurface::Tui, FrontendSurface::Tui)
            ) {
                return true;
            }
            i += 1;
        }
        false
    }

    pub const fn to_completion_entry(&self) -> SlashCommandEntry {
        SlashCommandEntry {
            cmd: self.cmd,
            desc: self.desc,
            takes_arg: self.takes_arg,
        }
    }
}

const BOTH: &[FrontendSurface] = &[FrontendSurface::Repl, FrontendSurface::Tui];
const REPL_ONLY: &[FrontendSurface] = &[FrontendSurface::Repl];
const TUI_ONLY: &[FrontendSurface] = &[FrontendSurface::Tui];

/// Single authoritative table of all built-in Slash commands across REPL and TUI (alphabetically
/// sorted by `cmd` for stable completion ordering).
pub const ALL_SLASH_COMMANDS: &[SlashCommandSpec] = &[
    SlashCommandSpec {
        cmd: "/agents",
        usage: "/agents [stop <id>]",
        desc: "List or stop active subagents and teammates",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/compact",
        usage: "/compact",
        desc: "Compact earlier context to free window space",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/context",
        usage: "/context",
        desc: "Show current transcript.json path",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/exit",
        usage: "/exit",
        desc: "Exit Better cleanly",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::Global,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/export",
        usage: "/export [md|html]",
        desc: "Export session transcript [md|html]",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/fork",
        usage: "/fork [name]",
        desc: "Fork current session into an independent session",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/goal",
        usage: "/goal [--budget N] <obj>",
        desc: "Set or control autonomous goal [objective|pause|resume|clear|status]",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/help",
        usage: "/help",
        desc: "Show shortcuts and available commands",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::Global,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/learn-skill",
        usage: "/learn-skill",
        desc: "Inspect recovery episodes in this session for skill extraction",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/loop",
        usage: "/loop [interval] <prompt>",
        desc: "Schedule recurring prompt [interval] <prompt> | list | delete <id>",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/model",
        usage: "/model <name> [provider]",
        desc: "Switch active model [provider|preset]",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/peers",
        usage: "/peers [inbox]",
        desc: "List live local IPC sessions or read peer inbox",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/provider",
        usage: "/provider",
        desc: "Configure or switch API provider and key",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/quit",
        usage: "/quit",
        desc: "Exit Better cleanly",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::Global,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/refresh",
        usage: "/refresh",
        desc: "Refresh task board, inbox, and external IPC peers",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::Global,
        surfaces: TUI_ONLY,
    },
    SlashCommandSpec {
        cmd: "/rename",
        usage: "/rename <name>",
        desc: "Rename current session <name>",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/status",
        usage: "/status",
        desc: "Show current context usage, tokens, and cost",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/tasks",
        usage: "/tasks",
        desc: "Show shared DAG task board for this session",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/thinking",
        usage: "/thinking [mode|show]",
        desc: "Collapse, expand, hide, or show last thinking",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/tools",
        usage: "/tools [mode|show]",
        desc: "Collapse, expand, hide, or show last tool calls",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/trust",
        usage: "/trust",
        desc: "Trust current workspace (enables AGENTS.md & durable /loop)",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
    SlashCommandSpec {
        cmd: "/ui",
        usage: "/ui reload|path",
        desc: "Reload ~/.better/ui.toml or show config path",
        takes_arg: true,
        arity: SlashArity::Optional,
        scope: SlashScope::LeadSession,
        surfaces: REPL_ONLY,
    },
    SlashCommandSpec {
        cmd: "/undo",
        usage: "/undo",
        desc: "Restore working directory to latest pre-turn snapshot",
        takes_arg: false,
        arity: SlashArity::None,
        scope: SlashScope::LeadSession,
        surfaces: BOTH,
    },
];

/// Return completion entries for all built-in commands supported on `surface`.
pub fn commands_for_surface(surface: FrontendSurface) -> Vec<SlashCommandEntry> {
    ALL_SLASH_COMMANDS
        .iter()
        .filter(|s| s.supports(surface))
        .map(SlashCommandSpec::to_completion_entry)
        .collect()
}

/// Return completion entries for global commands supported on `surface` (available on any pane).
pub fn global_commands_for_surface(surface: FrontendSurface) -> Vec<SlashCommandEntry> {
    ALL_SLASH_COMMANDS
        .iter()
        .filter(|s| s.supports(surface) && s.scope == SlashScope::Global)
        .map(SlashCommandSpec::to_completion_entry)
        .collect()
}

/// Look up a built-in command supported on `surface`.
pub fn lookup_command(cmd: &str, surface: FrontendSurface) -> Option<&'static SlashCommandSpec> {
    ALL_SLASH_COMMANDS
        .iter()
        .find(|s| s.cmd == cmd && s.supports(surface))
}

/// Return `true` if `cmd` is a built-in command supported on `surface`.
pub fn is_builtin_command(cmd: &str, surface: FrontendSurface) -> bool {
    lookup_command(cmd, surface).is_some()
}

/// Return `(usage, desc)` pairs for rendering `/help` from the single authoritative command table
/// (deduplicating `/quit` when `/exit` is already listed to keep help concise).
pub fn format_help_entries(surface: FrontendSurface) -> Vec<(&'static str, &'static str)> {
    ALL_SLASH_COMMANDS
        .iter()
        .filter(|s| s.supports(surface) && s.cmd != "/quit")
        .map(|s| (s.usage, s.desc))
        .collect()
}

/// Outcome of classifying user input against the unified Slash command registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedSlashInput<'a> {
    /// Normal prompt, registered `/skill`, or Unix path containing a second `/`.
    NotSlash,
    /// Validated built-in command ready for frontend execution.
    Builtin {
        spec: &'static SlashCommandSpec,
        args: &'a str,
        parts: Vec<&'a str>,
    },
    /// Rejected locally (bare `/`, bad arity, Lead-only command on non-Lead pane, or unknown command).
    Rejected { reason: String },
}

/// Classify and validate a user-entered composer/REPL line against `ALL_SLASH_COMMANDS`.
pub fn parse_slash_input<'a>(
    raw: &'a str,
    surface: FrontendSurface,
    is_lead_target: bool,
    is_registered_skill: bool,
) -> ParsedSlashInput<'a> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('/') {
        return ParsedSlashInput::NotSlash;
    }
    let parts: Vec<&'a str> = trimmed.split_whitespace().collect();
    let cmd = parts[0];
    let args = trimmed[cmd.len()..].trim();
    let is_single_token = parts.len() == 1 && !trimmed.contains('\n');

    if let Some(spec) = lookup_command(cmd, surface) {
        if spec.scope == SlashScope::LeadSession && !is_lead_target {
            return ParsedSlashInput::Rejected {
                reason: format!(
                    "Command `{cmd}` is only available when focused on a Lead session pane"
                ),
            };
        }
        if spec.arity == SlashArity::None && !is_single_token {
            return ParsedSlashInput::Rejected {
                reason: format!("Usage: {} (takes no arguments)", spec.cmd),
            };
        }
        return ParsedSlashInput::Builtin { spec, args, parts };
    }

    if is_registered_skill {
        return ParsedSlashInput::NotSlash;
    }

    if cmd == "/" {
        return ParsedSlashInput::Rejected {
            reason: "Type a slash command (e.g. /help) or Tab to complete skills".to_string(),
        };
    }

    // Absolute filesystem paths like `/Users/foo/bar.rs` or `/tmp/test.log` contain a second `/`
    // and should pass through as normal prompt text rather than being blocked as unknown commands.
    if !cmd[1..].contains('/') {
        let reason = if ALL_SLASH_COMMANDS.iter().any(|s| s.cmd == cmd) {
            match surface {
                FrontendSurface::Tui => format!(
                    "Command `{cmd}` is currently only available in inline REPL (type /help for TUI commands)"
                ),
                FrontendSurface::Repl => format!(
                    "Command `{cmd}` is only available in TUI (type /help for REPL commands)"
                ),
            }
        } else {
            format!("Unknown command `{cmd}` (type /help for supported commands)")
        };
        return ParsedSlashInput::Rejected { reason };
    }

    ParsedSlashInput::NotSlash
}

/// Parse `/export [md|html]` arguments consistently across REPL and TUI.
pub fn parse_export_format(parts: &[&str]) -> Result<ExportFormat, String> {
    if parts.len() > 2 {
        return Err("Usage: /export [md|html]".to_string());
    }
    match parts.get(1).map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("md" | "markdown") => Ok(ExportFormat::Markdown),
        Some("html") => Ok(ExportFormat::Html),
        Some(_) => Err(format!(
            "Unsupported export format `{}` (use `/export md` or `/export html`)",
            parts[1]
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_table_is_sorted_unique_and_validates_scopes_and_arities() {
        for pair in ALL_SLASH_COMMANDS.windows(2) {
            assert!(
                pair[0].cmd < pair[1].cmd,
                "ALL_SLASH_COMMANDS must stay strictly sorted: {} vs {}",
                pair[0].cmd,
                pair[1].cmd
            );
        }

        // Global command works on non-Lead TUI pane.
        assert!(matches!(
            parse_slash_input("/help", FrontendSurface::Tui, false, false),
            ParsedSlashInput::Builtin { spec, .. } if spec.cmd == "/help"
        ));

        // Lead-only command rejected on non-Lead TUI pane.
        assert!(matches!(
            parse_slash_input("/compact", FrontendSurface::Tui, false, false),
            ParsedSlashInput::Rejected { reason } if reason.contains("Lead session pane")
        ));

        // Zero-arg command rejects stray arguments.
        assert!(matches!(
            parse_slash_input("/undo now", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Rejected { reason } if reason.contains("takes no arguments")
        ));

        // Newly shared TUI commands parse as Builtin on TUI.
        assert!(matches!(
            parse_slash_input("/export md", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Builtin { spec, args, .. } if spec.cmd == "/export" && args == "md"
        ));
        assert!(matches!(
            parse_slash_input("/context", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Builtin { spec, .. } if spec.cmd == "/context"
        ));
        assert!(matches!(
            parse_slash_input("/learn-skill", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Builtin { spec, .. } if spec.cmd == "/learn-skill"
        ));
        assert!(matches!(
            parse_slash_input("/provider", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Builtin { spec, .. } if spec.cmd == "/provider"
        ));

        // REPL-only command gives an informative message on TUI.
        assert!(matches!(
            parse_slash_input("/ui", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Rejected { reason } if reason.contains("inline REPL")
        ));

        // Unknown command rejected; registered skill & Unix paths pass through.
        assert!(matches!(
            parse_slash_input("/bogus", FrontendSurface::Tui, true, false),
            ParsedSlashInput::Rejected { reason } if reason.contains("Unknown command `/bogus`")
        ));
        assert_eq!(
            parse_slash_input("/code-check fix", FrontendSurface::Tui, true, true),
            ParsedSlashInput::NotSlash
        );
        assert_eq!(
            parse_slash_input("/tmp/foo.txt review", FrontendSurface::Tui, true, false),
            ParsedSlashInput::NotSlash
        );

        // Shared `/export` argument parser validates formats and rejects extra args identically.
        assert_eq!(parse_export_format(&["/export"]), Ok(ExportFormat::Markdown));
        assert_eq!(
            parse_export_format(&["/export", "md"]),
            Ok(ExportFormat::Markdown)
        );
        assert_eq!(
            parse_export_format(&["/export", "MD"]),
            Ok(ExportFormat::Markdown)
        );
        assert_eq!(
            parse_export_format(&["/export", "HTML"]),
            Ok(ExportFormat::Html)
        );
        assert_eq!(
            parse_export_format(&["/export", "html"]),
            Ok(ExportFormat::Html)
        );
        assert!(parse_export_format(&["/export", "json"]).is_err());
        assert!(parse_export_format(&["/export", "html", "extra"]).is_err());
    }
}
