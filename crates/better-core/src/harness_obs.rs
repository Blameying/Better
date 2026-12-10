use better_harness::{HarnessTree, PathKind, SurfaceSpec};
use std::collections::BTreeSet;
use std::path::Path;

/// Tokenize a bash command into shell words, joining adjacent quoted/unquoted pieces
/// (e.g. `"$BETTER_HARNESS_DIR"/skills/foo/SKILL.md` -> `$BETTER_HARNESS_DIR/skills/foo/SKILL.md`).
fn extract_shell_words(command: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut has_word = false;
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for ch in command.chars() {
        if let Some(q) = quote {
            if q == '"' && escaped {
                escaped = false;
                cur.push(ch);
            } else if q == '"' && ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            } else {
                cur.push(ch);
            }
            continue;
        }

        if escaped {
            escaped = false;
            cur.push(ch);
            has_word = true;
            continue;
        }

        match ch {
            '\\' => {
                escaped = true;
            }
            '"' | '\'' => {
                quote = Some(ch);
                has_word = true;
            }
            c if c.is_whitespace() || matches!(c, ';' | '|' | '&' | '(' | ')' | '<' | '>' | '`') => {
                if has_word {
                    words.push(std::mem::take(&mut cur));
                    has_word = false;
                }
            }
            _ => {
                cur.push(ch);
                has_word = true;
            }
        }
    }
    if has_word {
        words.push(cur);
    }
    words
}

/// Detect references to Harness components (`skill`, `script`, `sub_agent`) in a bash command.
/// Returns a deterministically ordered, deduplicated list of `(kind, normalized_rel_path)`.
pub fn detect_harness_components(
    command: &str,
    tree: &HarnessTree,
    snapshot_dir: &Path,
    spec: &SurfaceSpec,
) -> Vec<(String, String)> {
    let mut hits: BTreeSet<(String, String)> = BTreeSet::new();
    let snap_str = snapshot_dir.display().to_string();
    let snap_prefix = snap_str.trim_end_matches('/');

    let words = extract_shell_words(command);

    for rel in tree.files.keys() {
        let Ok((_, kind)) = spec.classify(rel) else {
            continue;
        };
        let kind_label = match &kind {
            PathKind::SkillDoc { .. } => "skill",
            PathKind::Script { .. } | PathKind::SkillScript { .. } => "script",
            PathKind::SubAgent { .. } => "sub_agent",
            PathKind::AlwaysOn | PathKind::HooksConfig => continue,
        };

        let env_ref = format!("$BETTER_HARNESS_DIR/{rel}");
        let braced_env_ref = format!("${{BETTER_HARNESS_DIR}}/{rel}");
        let abs_ref = if snap_prefix.is_empty() {
            String::new()
        } else {
            format!("{snap_prefix}/{rel}")
        };

        let mut matched = false;
        for word in &words {
            // Also check the RHS of `KEY=VALUE` assignments (e.g. `FILE=$BETTER_HARNESS_DIR/skills/...`).
            let candidates = match word.split_once('=') {
                Some((_, rhs)) if !rhs.is_empty() => [word.as_str(), rhs],
                _ => [word.as_str(), ""],
            };

            for cand in candidates {
                if cand.is_empty() {
                    continue;
                }
                if cand == env_ref
                    || cand == braced_env_ref
                    || (!abs_ref.is_empty() && cand == abs_ref)
                {
                    matched = true;
                    break;
                }
                // Relative harness path reference (strip repeated `./`).
                let mut stripped = cand;
                while let Some(rest) = stripped.strip_prefix("./") {
                    stripped = rest;
                }
                if stripped == rel {
                    matched = true;
                    break;
                }
                // Bare script invocation via prepended PATH (`scripts/<file>`).
                // Must NOT match `./<file>`, which invokes a local workspace file instead of PATH.
                if let PathKind::Script { file } = &kind
                    && cand == file
                {
                    matched = true;
                    break;
                }
            }
            if matched {
                break;
            }
        }

        if matched {
            hits.insert((kind_label.to_string(), rel.clone()));
        }
    }

    hits.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn detects_skills_scripts_sub_agents_and_partial_quoted_env_vars() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::starter_with_examples();
        tree.insert(
            "sub_agents/reviewer/AGENT.md",
            "---\nname: reviewer\ndescription: Review\nmax_turns: 4\n---\n\nCheck.\n",
        )
        .unwrap();
        let snap = PathBuf::from("/tmp/sess-1/harness");

        let hits = detect_harness_components(
            "cat \"$BETTER_HARNESS_DIR\"/skills/code-check/SKILL.md && repo_status.sh && cat ${BETTER_HARNESS_DIR}/sub_agents/reviewer/AGENT.md",
            &tree,
            &snap,
            &spec,
        );
        assert_eq!(
            hits,
            vec![
                ("script".to_string(), "scripts/repo_status.sh".to_string()),
                (
                    "skill".to_string(),
                    "skills/code-check/SKILL.md".to_string()
                ),
                (
                    "sub_agent".to_string(),
                    "sub_agents/reviewer/AGENT.md".to_string()
                ),
            ]
        );
    }

    #[test]
    fn avoids_prefix_collision_and_local_dot_slash_false_positives() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::starter_with_examples();
        tree.insert("skills/code-check/scripts/run", "#!/usr/bin/env bash\n")
            .unwrap();
        tree.insert(
            "skills/code-check/scripts/run_all.py",
            "print('ok')\n",
        )
        .unwrap();
        let snap = PathBuf::from("/tmp/sess-1/harness");

        // Invoking `run_all.py` must NOT credit `run`.
        let hits = detect_harness_components(
            "python3 $BETTER_HARNESS_DIR/skills/code-check/scripts/run_all.py",
            &tree,
            &snap,
            &spec,
        );
        assert_eq!(
            hits,
            vec![(
                "script".to_string(),
                "skills/code-check/scripts/run_all.py".to_string()
            )]
        );

        // Local `./repo_status.sh` does not use PATH and must NOT credit `scripts/repo_status.sh`.
        let local_hits = detect_harness_components("./repo_status.sh", &tree, &snap, &spec);
        assert!(local_hits.is_empty(), "unexpected hits: {local_hits:?}");
    }
}
