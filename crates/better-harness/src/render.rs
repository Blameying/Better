use crate::frontmatter::{parse_skill_doc, parse_sub_agent_doc};
use crate::spec::{PathKind, SurfaceSpec};
use crate::tree::HarnessTree;

/// Runtime placeholders substituted when rendering a HarnessTree into the system prompt.
#[derive(Debug, Clone)]
pub struct RenderContext<'a> {
    pub harness_dir: &'a str,
    pub transcript_path: &'a str,
    pub image_part_hint: &'a str,
    pub interactive_note: Option<&'a str>,
    /// Whether the `bash` tool is enabled in this session (`false` omits bash-dependent context
    /// editing, skills, and scripts sections).
    pub has_bash: bool,
    /// Whether `spawn_agent` is available in this session (`false` omits `## Harness Sub-Agents`).
    pub can_spawn_subagents: bool,
}

/// Render a validated `HarnessTree` into the final system prompt string.
///
/// When the tree contains only `AGENTS.md` (with `has_bash = true`), the output matches
/// `AGENTS.md` with placeholder substitution (plus `interactive_note` when interactive).
pub fn render_system_prompt(
    tree: &HarnessTree,
    spec: &SurfaceSpec,
    ctx: &RenderContext<'_>,
) -> String {
    let raw_agents = tree
        .files
        .get(&spec.always_on_file)
        .map(String::as_str)
        .unwrap_or("");

    let filtered_agents = if ctx.has_bash {
        raw_agents.to_string()
    } else {
        raw_agents
            .split("\n\n")
            .filter(|para| !para.contains("{transcript_path}"))
            .collect::<Vec<_>>()
            .join("\n\n")
    };

    let mut out = filtered_agents
        .replace("{transcript_path}", ctx.transcript_path)
        .replace("{image_part}", ctx.image_part_hint)
        .replace("{harness_dir}", ctx.harness_dir);

    let mut skills = Vec::new();
    let mut scripts = Vec::new();
    let mut sub_agents = Vec::new();

    for (rel, content) in &tree.files {
        let Ok((_, kind)) = spec.classify(rel) else {
            continue;
        };
        match kind {
            PathKind::SkillDoc { name } => {
                if let Ok((meta, _)) = parse_skill_doc(content) {
                    skills.push((rel.as_str(), meta));
                } else {
                    skills.push((
                        rel.as_str(),
                        crate::frontmatter::SkillMeta {
                            name,
                            description: String::new(),
                            triggers: Vec::new(),
                            requires: Vec::new(),
                        },
                    ));
                }
            }
            PathKind::Script { file } => {
                scripts.push(file);
            }
            PathKind::SubAgent { name } => {
                if let Ok((meta, _)) = parse_sub_agent_doc(content) {
                    sub_agents.push((rel.as_str(), meta));
                } else {
                    sub_agents.push((
                        rel.as_str(),
                        crate::frontmatter::SubAgentMeta {
                            name,
                            ..Default::default()
                        },
                    ));
                }
            }
            _ => {}
        }
    }

    if ctx.has_bash && !skills.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("\n## Harness Skills (On-Demand)\n");
        out.push_str("Read the full `SKILL.md` via bash only when the task matches its triggers:\n");
        for (rel, meta) in &skills {
            let triggers = if meta.triggers.is_empty() {
                String::new()
            } else {
                format!(" Triggers: {}.", meta.triggers.join("; "))
            };
            let requires = {
                let mut seen = std::collections::BTreeSet::new();
                let clean: Vec<&str> = meta
                    .requires
                    .iter()
                    .map(|r| r.trim())
                    .filter(|r| !r.is_empty() && seen.insert(*r))
                    .collect();
                if clean.is_empty() {
                    String::new()
                } else {
                    format!(" Requires: {}.", clean.join(", "))
                }
            };
            out.push_str(&format!(
                "- `{}`: {}{}{} File: `{}/{}`\n",
                meta.name,
                meta.description.trim(),
                triggers,
                requires,
                ctx.harness_dir,
                rel
            ));
        }
    }

    if ctx.has_bash && !scripts.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("\n## Harness Scripts\n");
        out.push_str(&format!(
            "Available in `$BETTER_HARNESS_DIR/scripts` (`{}/scripts`, also prepended to `PATH`):\n",
            ctx.harness_dir
        ));
        for file in &scripts {
            out.push_str(&format!("- `{file}`\n"));
        }
    }

    if ctx.can_spawn_subagents && !sub_agents.is_empty() {
        if !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("\n## Harness Sub-Agents\n");
        out.push_str("Invoke a profile via `spawn_agent(profile=\"<name>\", prompt=\"...\")`:\n");
        for (rel, meta) in &sub_agents {
            out.push_str(&format!(
                "- `{}`: {} File: `{}/{}`\n",
                meta.name,
                meta.description.trim(),
                ctx.harness_dir,
                rel
            ));
        }
    }

    if let Some(note) = ctx.interactive_note {
        out.push_str(note);
    }

    out
}
