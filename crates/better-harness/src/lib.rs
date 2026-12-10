//! Constrained Harness file-tree representation, static validation, diffing,
//! prompt rendering, and resolution for Better.
//!
//! Pure data and validation layer: zero network, zero UI, and zero LLM calls.

pub mod error;
pub mod frontmatter;
pub mod hooks_schema;
pub mod render;
pub mod resolve;
pub mod spec;
pub mod tree;
pub mod validate;

pub use error::HarnessError;
pub use frontmatter::{SkillMeta, SubAgentMeta, parse_skill_doc, parse_sub_agent_doc};
pub use hooks_schema::{
    HookErrorPolicy, HooksConfig, HooksLimits, PostBashRule, PostTurnRule, PreBashAction,
    PreBashRule,
};
pub use render::{RenderContext, render_system_prompt};
pub use resolve::{
    HarnessSource, ResolvedHarness, default_better_home, load_session_snapshot, resolve_harness,
};
pub use spec::{IGNORED_METADATA_FILES, PathKind, RESERVED_SCRIPT_STEMS, SurfaceSpec, normalize_rel};
pub use tree::{FileDiff, HarnessTree, TreeDiff};
pub use validate::{
    ValidationIssue, ValidationOptions, ValidationReport, ValidationSeverity, validate_dir,
    validate_tree,
};

/// Built-in default `AGENTS.md` content (matches legacy `prompt.md`).
pub const DEFAULT_AGENTS_MD: &str = include_str!("default_agents.md");

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn builtin_default_tree_validates_and_renders_legacy_prompt() {
        let spec = SurfaceSpec::default();
        let tree = HarnessTree::default_builtin();
        let report = validate_tree(&tree, &spec, ValidationOptions::default());
        assert!(report.is_valid(), "{}", report.format_human());

        let rendered = render_system_prompt(
            &tree,
            &spec,
            &RenderContext {
                harness_dir: "/tmp/h",
                transcript_path: "/tmp/transcript.json",
                image_part_hint: "<image>",
                interactive_note: None,
                has_bash: true,
                can_spawn_subagents: true,
            },
        );
        let expected = DEFAULT_AGENTS_MD
            .replace("{transcript_path}", "/tmp/transcript.json")
            .replace("{image_part}", "<image>");
        assert_eq!(rendered, expected);
    }

    #[test]
    fn starter_with_examples_passes_full_validation_including_syntax() {
        let spec = SurfaceSpec::default();
        let tree = HarnessTree::starter_with_examples();
        let report = validate_tree(&tree, &spec, ValidationOptions::default());
        assert!(report.is_valid(), "{}", report.format_human());
    }

    #[test]
    fn normalize_rel_rejects_traversal_absolute_whitespace_trailing_slash_and_backslashes() {
        assert_eq!(normalize_rel("./AGENTS.md").unwrap(), "AGENTS.md");
        assert_eq!(
            normalize_rel("skills/foo/SKILL.md").unwrap(),
            "skills/foo/SKILL.md"
        );
        assert!(normalize_rel("../AGENTS.md").is_err());
        assert!(normalize_rel("skills/../AGENTS.md").is_err());
        assert!(normalize_rel("/etc/passwd").is_err());
        assert!(normalize_rel("scripts\\run.sh").is_err());
        assert!(normalize_rel("AGENTS.md ").is_err());
        assert!(normalize_rel(" AGENTS.md").is_err());
        assert!(normalize_rel("AGENTS.md/").is_err());
        assert!(normalize_rel("AGENTS.md\0").is_err());
        assert!(normalize_rel("").is_err());
    }

    #[test]
    fn surface_spec_enforces_allowlist_and_reserved_scripts() {
        let spec = SurfaceSpec::default();
        assert!(spec.is_allowed("AGENTS.md"));
        assert!(spec.is_allowed("hooks.toml"));
        assert!(spec.is_allowed("skills/my-skill/SKILL.md"));
        assert!(spec.is_allowed("skills/my-skill/scripts/helper.py"));
        assert!(spec.is_allowed("scripts/check_build.py"));
        assert!(spec.is_allowed("scripts/lint.sh"));
        assert!(spec.is_allowed("sub_agents/reviewer/AGENT.md"));

        assert!(!spec.is_allowed("README.md"));
        assert!(!spec.is_allowed("skills/BadCase/SKILL.md"));
        assert!(!spec.is_allowed("scripts/git.sh")); // reserved stem
        assert!(!spec.is_allowed("scripts/tool.rb")); // disallowed extension
        assert!(!spec.is_allowed("hooks.json"));
    }

    #[test]
    fn validates_always_on_char_cap_and_missing_file() {
        let spec = SurfaceSpec {
            always_on_max_chars: 20,
            ..SurfaceSpec::default()
        };
        let empty = HarnessTree::default();
        let rep = validate_tree(&empty, &spec, ValidationOptions { check_script_syntax: false });
        assert!(rep.issues.iter().any(|i| i.code == "ALWAYS_ON_MISSING"));

        let mut too_long = HarnessTree::default();
        too_long
            .insert("AGENTS.md", "a".repeat(25))
            .expect("insert");
        let rep = validate_tree(
            &too_long,
            &spec,
            ValidationOptions { check_script_syntax: false },
        );
        assert!(rep.issues.iter().any(|i| i.code == "ALWAYS_ON_TOO_LONG"));
    }

    #[test]
    fn validates_skill_frontmatter_and_triggers() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "skills/deploy/SKILL.md",
            "---\nname: wrong-name\ndescription: Deploy app\ntriggers: []\n---\n\nSteps.\n",
        )
        .unwrap();
        let rep = validate_tree(&tree, &spec, ValidationOptions { check_script_syntax: false });
        assert!(rep.issues.iter().any(|i| i.code == "SKILL_NAME_MISMATCH"));
        assert!(rep.issues.iter().any(|i| i.code == "SKILL_TRIGGERS_EMPTY"));

        // TOML frontmatter (`+++`) also works.
        let mut ok_tree = HarnessTree::default_builtin();
        ok_tree
            .insert(
                "skills/deploy/SKILL.md",
                "+++\nname = \"deploy\"\ndescription = \"Deploy safely\"\ntriggers = [\"release\"]\n+++\n\nRun checks.\n",
            )
            .unwrap();
        let rep = validate_tree(
            &ok_tree,
            &spec,
            ValidationOptions { check_script_syntax: false },
        );
        assert!(rep.is_valid(), "{}", rep.format_human());
    }

    #[test]
    fn validates_hooks_toml_regex_timeouts_and_script_refs() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::default_builtin();
        tree.insert(
            "hooks.toml",
            concat!(
                "[limits]\n",
                "default_timeout_ms = 5000\n",
                "max_post_turn_retries = 5\n\n",
                "[[pre_bash]]\n",
                "name = \"bad-regex\"\n",
                "pattern = \"[unclosed\"\n",
                "action = \"block\"\n\n",
                "[[post_turn]]\n",
                "name = \"missing-script\"\n",
                "command = \"python3 scripts/nonexistent.py\"\n",
                "timeout_ms = 99999\n"
            ),
        )
        .unwrap();

        let rep = validate_tree(&tree, &spec, ValidationOptions { check_script_syntax: false });
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_RETRIES_OUT_OF_RANGE"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_REGEX_INVALID"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_SCRIPT_MISSING"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_TIMEOUT_OUT_OF_RANGE"));
    }

    #[test]
    fn catches_broken_shell_script_syntax() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::default_builtin();
        tree.insert("scripts/broken.sh", "if [ true; then\n  echo oops\n")
            .unwrap();
        let rep = validate_tree(&tree, &spec, ValidationOptions { check_script_syntax: true });
        assert!(
            rep.issues.iter().any(|i| i.code == "SCRIPT_SYNTAX_ERROR"),
            "{}",
            rep.format_human()
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape_inside_harness_dir() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let outside = tempdir().unwrap();
        let secret_file = outside.path().join("secret.txt");
        fs::write(&secret_file, "top-secret").unwrap();

        fs::write(dir.path().join("AGENTS.md"), "Valid agents prompt.\n").unwrap();
        fs::create_dir_all(dir.path().join("scripts")).unwrap();
        symlink(&secret_file, dir.path().join("scripts/leak.sh")).unwrap();

        let spec = SurfaceSpec::default();
        assert!(matches!(
            HarnessTree::load_from_dir(dir.path(), &spec),
            Err(HarnessError::SymlinkForbidden { .. })
        ));

        let (_, report) = validate_dir(
            dir.path(),
            &spec,
            ValidationOptions { check_script_syntax: false },
        )
        .unwrap();
        assert!(report.issues.iter().any(|i| i.code == "SYMLINK_FORBIDDEN"));
    }

    #[test]
    fn diff_and_digest_are_deterministic() {
        let a = HarnessTree::default_builtin();
        let mut b = a.clone();
        b.insert("AGENTS.md", format!("{}Extra rule.\n", DEFAULT_AGENTS_MD))
            .unwrap();
        b.insert("scripts/helper.sh", "#!/usr/bin/env bash\necho ok\n")
            .unwrap();

        assert_ne!(a.digest(), b.digest());
        assert_eq!(a.digest(), HarnessTree::default_builtin().digest());

        let diff = a.diff(&b);
        assert_eq!(diff.added, vec!["scripts/helper.sh".to_string()]);
        assert_eq!(diff.modified.len(), 1);
        assert_eq!(diff.modified[0].path, "AGENTS.md");
        assert_eq!(diff.modified[0].lines_added, 1);
    }

    #[test]
    fn resolve_precedence_cli_over_project_over_user_over_builtin() {
        let tmp = tempdir().unwrap();
        let workdir = tmp.path().join("repo");
        let user_home = tmp.path().join("better_home");
        let cli_dir = tmp.path().join("cli_harness");
        fs::create_dir_all(&workdir).unwrap();
        fs::create_dir_all(&user_home).unwrap();

        let spec = SurfaceSpec::default();
        let opts = ValidationOptions { check_script_syntax: false };

        // 1. Nothing exists -> Builtin
        let r = resolve_harness(None, &workdir, &user_home, &spec, opts).unwrap();
        assert_eq!(r.source, HarnessSource::Builtin);

        // 2. User harness exists -> User
        let user_h = user_home.join("harness");
        fs::create_dir_all(&user_h).unwrap();
        fs::write(user_h.join("AGENTS.md"), "User prompt.\n").unwrap();
        let r = resolve_harness(None, &workdir, &user_home, &spec, opts).unwrap();
        assert_eq!(r.source, HarnessSource::User { path: user_h.clone() });

        // 3. Project harness exists -> Project wins over User
        let proj_h = workdir.join(".better/harness");
        fs::create_dir_all(&proj_h).unwrap();
        fs::write(proj_h.join("AGENTS.md"), "Project prompt.\n").unwrap();
        let r = resolve_harness(None, &workdir, &user_home, &spec, opts).unwrap();
        assert_eq!(r.source, HarnessSource::Project { path: proj_h.clone() });

        // 4. CLI override -> CLI wins over Project
        fs::create_dir_all(&cli_dir).unwrap();
        fs::write(cli_dir.join("AGENTS.md"), "CLI prompt.\n").unwrap();
        let r = resolve_harness(Some(&cli_dir), &workdir, &user_home, &spec, opts).unwrap();
        assert_eq!(r.source, HarnessSource::Cli { path: cli_dir.clone() });

        // 5. Invalid CLI override fails closed (does not silently fall back)
        fs::write(cli_dir.join("AGENTS.md"), "   \n").unwrap();
        assert!(matches!(
            resolve_harness(Some(&cli_dir), &workdir, &user_home, &spec, opts),
            Err(HarnessError::ValidationFailed { .. })
        ));
    }

    #[test]
    fn render_includes_skills_and_scripts_index() {
        let spec = SurfaceSpec::default();
        let tree = HarnessTree::starter_with_examples();
        let rendered = render_system_prompt(
            &tree,
            &spec,
            &RenderContext {
                harness_dir: "/sess/harness",
                transcript_path: "/sess/transcript.json",
                image_part_hint: "<img/>",
                interactive_note: Some("\nInteractive.\n"),
                has_bash: true,
                can_spawn_subagents: true,
            },
        );
        assert!(rendered.contains("## Harness Skills (On-Demand)"));
        assert!(rendered.contains("`/sess/harness/skills/code-check/SKILL.md`"));
        assert!(rendered.contains("## Harness Scripts"));
        assert!(rendered.contains("`repo_status.sh`"));
        assert!(rendered.ends_with("\nInteractive.\n"));
    }

    #[test]
    fn disk_loader_rejects_whitespace_shadowing_and_unix_backslash_filenames() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("AGENTS.md"), "Real prompt.\n").unwrap();
        fs::write(dir.path().join("AGENTS.md "), "Shadowed prompt!\n").unwrap();

        let spec = SurfaceSpec::default();
        assert!(HarnessTree::load_from_dir(dir.path(), &spec).is_err());
        let (_, rep) = validate_dir(
            dir.path(),
            &spec,
            ValidationOptions { check_script_syntax: false },
        )
        .unwrap();
        assert!(rep.issues.iter().any(|i| i.code == "PATH_INVALID"));

        #[cfg(unix)]
        {
            let dir2 = tempdir().unwrap();
            fs::write(dir2.path().join("AGENTS.md"), "Real prompt.\n").unwrap();
            fs::write(dir2.path().join("scripts\\evil.sh"), "echo pwn\n").unwrap();
            assert!(HarnessTree::load_from_dir(dir2.path(), &spec).is_err());
            let (_, rep2) = validate_dir(
                dir2.path(),
                &spec,
                ValidationOptions { check_script_syntax: false },
            )
            .unwrap();
            assert!(rep2.issues.iter().any(|i| i.code == "PATH_INVALID"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_root_and_write_to_symlink_target() {
        use std::os::unix::fs::symlink;

        let tmp = tempdir().unwrap();
        let real = tmp.path().join("real_harness");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("AGENTS.md"), "Valid.\n").unwrap();

        let link = tmp.path().join("link_harness");
        symlink(&real, &link).unwrap();

        let spec = SurfaceSpec::default();
        assert!(matches!(
            HarnessTree::load_from_dir(&link, &spec),
            Err(HarnessError::SymlinkForbidden { .. })
        ));
        assert!(matches!(
            validate_dir(&link, &spec, ValidationOptions { check_script_syntax: false }),
            Err(HarnessError::SymlinkForbidden { .. })
        ));
        assert!(matches!(
            HarnessTree::default_builtin().write_to_dir(&link, &spec),
            Err(HarnessError::SymlinkForbidden { .. })
        ));

        // Project .better/harness symlink must fail closed in resolve_harness
        let repo = tmp.path().join("repo");
        fs::create_dir_all(repo.join(".better")).unwrap();
        symlink(&real, repo.join(".better/harness")).unwrap();
        assert!(matches!(
            resolve_harness(
                None,
                &repo,
                &tmp.path().join("home"),
                &spec,
                ValidationOptions { check_script_syntax: false }
            ),
            Err(HarnessError::SymlinkForbidden { .. })
        ));
    }

    #[test]
    fn validates_sub_agent_required_max_turns_and_yaml_edge_cases() {
        let spec = SurfaceSpec::default();

        // Missing max_turns must fail
        let mut missing = HarnessTree::default_builtin();
        missing
            .insert(
                "sub_agents/reviewer/AGENT.md",
                "---\nname: reviewer\ndescription: Review diffs\n---\n\nCheck code.\n",
            )
            .unwrap();
        let rep = validate_tree(
            &missing,
            &spec,
            ValidationOptions { check_script_syntax: false },
        );
        assert!(
            rep.issues.iter().any(|i| i.code == "SUBAGENT_MAX_TURNS_MISSING"),
            "{}",
            rep.format_human()
        );

        // BOM, CRLF, inline comments, escaped quotes, block scalar, and valid max_turns pass
        let mut rich = HarnessTree::default_builtin();
        rich.insert(
            "skills/rich-skill/SKILL.md",
            "\u{feff}---\r\nname: rich-skill # inline comment\r\ndescription: >\r\n  Handle colons: safely\r\n  across lines.\r\ntriggers: [\"say \\\"hi\\\", friend\", 'single''s'] # comment\r\n---\r\n\r\nBody text.\r\n",
        )
        .unwrap();
        rich.insert(
            "sub_agents/reviewer/AGENT.md",
            "---\nname: reviewer\ndescription: Review diffs\nmax_turns: 8 # cap\n---\n\nCheck code.\n",
        )
        .unwrap();
        let rep2 = validate_tree(
            &rich,
            &spec,
            ValidationOptions { check_script_syntax: false },
        );
        assert!(rep2.is_valid(), "{}", rep2.format_human());

        // Duplicate YAML key must fail
        let mut dup = HarnessTree::default_builtin();
        dup.insert(
            "skills/dup-skill/SKILL.md",
            "---\nname: dup-skill\nname: dup-skill\ndescription: d\ntriggers: [a]\n---\n\nBody.\n",
        )
        .unwrap();
        let rep3 = validate_tree(&dup, &spec, ValidationOptions { check_script_syntax: false });
        assert!(rep3.issues.iter().any(|i| i.code == "SKILL_FRONTMATTER_INVALID"));
    }

    #[test]
    fn validates_hooks_security_and_script_kinds() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::starter_with_examples();
        tree.insert(
            "hooks.toml",
            concat!(
                "[[pre_bash]]\n",
                "name = \"empty-pat\"\n",
                "pattern = \"   \"\n",
                "action = \"block\"\n\n",
                "[[pre_bash]]\n",
                "name = \"ambiguous\"\n",
                "pattern = \"ls\"\n",
                "action = \"block\"\n",
                "command = \"$BETTER_HARNESS_DIR/scripts/repo_status.sh\"\n\n",
                "[[post_bash]]\n",
                "name = \"shell-chain\"\n",
                "command = \"scripts/repo_status.sh; rm -rf /tmp/x\"\n\n",
                "[[post_turn]]\n",
                "name = \"non-script\"\n",
                "command = \"bash $BETTER_HARNESS_DIR/skills/code-check/SKILL.md\"\n\n",
                "[[post_turn]]\n",
                "name = \"missing-env-ref\"\n",
                "command = \"${BETTER_HARNESS_DIR}/scripts/nope.py\"\n"
            ),
        )
        .unwrap();

        let rep = validate_tree(&tree, &spec, ValidationOptions { check_script_syntax: false });
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_PATTERN_EMPTY"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_ACTION_AMBIGUOUS"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_COMMAND_UNSAFE"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_SCRIPT_INVALID_KIND"));
        assert!(rep.issues.iter().any(|i| i.code == "HOOK_SCRIPT_MISSING"));
    }

    #[test]
    fn catches_broken_python_compile_level_syntax_and_orphan_skill_script() {
        let spec = SurfaceSpec::default();
        let mut tree = HarnessTree::default_builtin();
        // Top-level `return` parses in ast.parse but fails in compile(..., 'exec')!
        tree.insert("scripts/bad.py", "return 1\n").unwrap();
        tree.insert("skills/ghost/scripts/run.sh", "echo hi\n")
            .unwrap();

        let rep = validate_tree(&tree, &spec, ValidationOptions { check_script_syntax: true });
        assert!(
            rep.issues.iter().any(|i| i.code == "SCRIPT_SYNTAX_ERROR"),
            "{}",
            rep.format_human()
        );
        assert!(rep.issues.iter().any(|i| i.code == "ORPHAN_SKILL_SCRIPT"));
    }

    #[test]
    fn rejects_invalid_utf8_and_oversized_file_on_disk() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("AGENTS.md"), "Valid.\n").unwrap();
        fs::create_dir_all(dir.path().join("scripts")).unwrap();
        fs::write(dir.path().join("scripts/bin.sh"), [0xff, 0xfe, 0x00]).unwrap();
        fs::write(dir.path().join("scripts/big.sh"), "a".repeat(200)).unwrap();

        let spec = SurfaceSpec {
            max_file_bytes: 100,
            ..SurfaceSpec::default()
        };
        let (_, rep) = validate_dir(
            dir.path(),
            &spec,
            ValidationOptions { check_script_syntax: false },
        )
        .unwrap();
        assert!(rep.issues.iter().any(|i| i.code == "INVALID_UTF8"));
        assert!(rep.issues.iter().any(|i| i.code == "FILE_TOO_LARGE"));
    }

    #[test]
    fn validates_skill_requires_dag_missing_and_cycles() {
        let spec = SurfaceSpec::default();
        let opts = ValidationOptions {
            check_script_syntax: false,
        };

        // Valid DAG: skill-b requires skill-a and scripts/helper.sh.
        let mut ok_tree = HarnessTree::default_builtin();
        ok_tree
            .insert("scripts/helper.sh", "#!/usr/bin/env bash\necho ok\n")
            .unwrap();
        ok_tree
            .insert(
                "skills/skill-a/SKILL.md",
                "---\nname: skill-a\ndescription: Base skill\ntriggers: [a]\n---\n\nStep A.\n",
            )
            .unwrap();
        ok_tree
            .insert(
                "skills/skill-b/SKILL.md",
                "---\nname: skill-b\ndescription: Uses A\ntriggers: [b]\nrequires: [skill-a, scripts/helper.sh]\n---\n\nStep B.\n",
            )
            .unwrap();
        let rep = validate_tree(&ok_tree, &spec, opts);
        assert!(rep.is_valid(), "{}", rep.format_human());

        let rendered = render_system_prompt(
            &ok_tree,
            &spec,
            &RenderContext {
                harness_dir: "/h",
                transcript_path: "/t",
                image_part_hint: "<img/>",
                interactive_note: None,
                has_bash: true,
                can_spawn_subagents: true,
            },
        );
        assert!(rendered.contains("Requires: skill-a, scripts/helper.sh."));

        // Cycle: skill-a -> skill-b -> skill-a must fail with SKILL_REQUIRE_CYCLE.
        let mut cyc = ok_tree.clone();
        cyc.insert(
            "skills/skill-a/SKILL.md",
            "---\nname: skill-a\ndescription: Base\ntriggers: [a]\nrequires: [skill-b]\n---\n\nA.\n",
        )
        .unwrap();
        let rep_cyc = validate_tree(&cyc, &spec, opts);
        assert!(
            rep_cyc.issues.iter().any(|i| i.code == "SKILL_REQUIRE_CYCLE"),
            "{}",
            rep_cyc.format_human()
        );

        // Missing skill & missing script must fail with SKILL_REQUIRE_MISSING.
        let mut missing = HarnessTree::default_builtin();
        missing
            .insert(
                "skills/skill-x/SKILL.md",
                "---\nname: skill-x\ndescription: X\ntriggers: [x]\nrequires: [ghost-skill, scripts/missing.sh]\n---\n\nX.\n",
            )
            .unwrap();
        let rep_miss = validate_tree(&missing, &spec, opts);
        assert_eq!(
            rep_miss
                .issues
                .iter()
                .filter(|i| i.code == "SKILL_REQUIRE_MISSING")
                .count(),
            2
        );

        // Diamond DAG (d -> b, d -> c, b -> a, c -> a), path-form skill ref, SkillScript with `..` in filename,
        // multiline YAML and TOML `+++`, and canonical dedup must all pass.
        let mut diamond = HarnessTree::default_builtin();
        diamond
            .insert("skills/skill-a/scripts/v1..2.sh", "#!/usr/bin/env bash\necho ok\n")
            .unwrap();
        diamond
            .insert(
                "skills/skill-a/SKILL.md",
                "---\nname: skill-a\ndescription: A\ntriggers: [a]\nrequires:\n  - skills/skill-a/scripts/v1..2.sh\n---\n\nA.\n",
            )
            .unwrap();
        diamond
            .insert(
                "skills/skill-b/SKILL.md",
                "+++\nname = \"skill-b\"\ndescription = \"B\"\ntriggers = [\"b\"]\nrequires = [\" skills/skill-a/SKILL.md \", \"skill-a\"]\n+++\n\nB.\n",
            )
            .unwrap();
        diamond
            .insert(
                "skills/skill-c/SKILL.md",
                "---\nname: skill-c\ndescription: C\ntriggers: [c]\nrequires: [skill-a]\n---\n\nC.\n",
            )
            .unwrap();
        diamond
            .insert(
                "skills/skill-d/SKILL.md",
                "---\nname: skill-d\ndescription: D\ntriggers: [d]\nrequires:\n  - skill-b\n  - skill-c\n---\n\nD.\n",
            )
            .unwrap();
        let rep_diamond = validate_tree(&diamond, &spec, opts);
        assert!(rep_diamond.is_valid(), "{}", rep_diamond.format_human());

        // Self-dependency (bare and path-form) must fail with SKILL_REQUIRE_CYCLE.
        let mut self_dep = HarnessTree::default_builtin();
        self_dep
            .insert(
                "skills/solo/SKILL.md",
                "---\nname: solo\ndescription: S\ntriggers: [s]\nrequires: [solo]\n---\n\nS.\n",
            )
            .unwrap();
        assert!(
            validate_tree(&self_dep, &spec, opts)
                .issues
                .iter()
                .any(|i| i.code == "SKILL_REQUIRE_CYCLE")
        );
        self_dep
            .insert(
                "skills/solo/SKILL.md",
                "---\nname: solo\ndescription: S\ntriggers: [s]\nrequires: [skills/solo/SKILL.md]\n---\n\nS.\n",
            )
            .unwrap();
        assert!(
            validate_tree(&self_dep, &spec, opts)
                .issues
                .iter()
                .any(|i| i.code == "SKILL_REQUIRE_CYCLE")
        );

        // 3-node cycle a -> b -> c -> a must fail with SKILL_REQUIRE_CYCLE.
        let mut tri = HarnessTree::default_builtin();
        tri.insert(
            "skills/n1/SKILL.md",
            "---\nname: n1\ndescription: 1\ntriggers: [1]\nrequires: [n2]\n---\n\n1.\n",
        )
        .unwrap();
        tri.insert(
            "skills/n2/SKILL.md",
            "---\nname: n2\ndescription: 2\ntriggers: [2]\nrequires: [n3]\n---\n\n2.\n",
        )
        .unwrap();
        tri.insert(
            "skills/n3/SKILL.md",
            "---\nname: n3\ndescription: 3\ntriggers: [3]\nrequires: [n1]\n---\n\n3.\n",
        )
        .unwrap();
        assert!(
            validate_tree(&tri, &spec, opts)
                .issues
                .iter()
                .any(|i| i.code == "SKILL_REQUIRE_CYCLE")
        );

        // Invalid requires: backslash, illegal bare name, traversal, control char -> SKILL_REQUIRE_INVALID.
        let mut bad = HarnessTree::default_builtin();
        bad.insert(
            "skills/bad/SKILL.md",
            "+++\nname = \"bad\"\ndescription = \"Bad\"\ntriggers = [\"bad\"]\nrequires = [\"scripts\\\\h.sh\", \"Bad Name!\", \"../etc/passwd\", \"ok\\u0007\"]\n+++\n\nBad.\n",
        )
        .unwrap();
        let rep_bad = validate_tree(&bad, &spec, opts);
        assert_eq!(
            rep_bad
                .issues
                .iter()
                .filter(|i| i.code == "SKILL_REQUIRE_INVALID")
                .count(),
            4,
            "{}",
            rep_bad.format_human()
        );
    }

    #[test]
    fn validates_extended_sub_agent_frontmatter_yaml_and_toml() {
        let spec = SurfaceSpec::default();
        let opts = ValidationOptions {
            check_script_syntax: false,
        };

        let mut ok_tree = HarnessTree::default_builtin();
        ok_tree
            .insert(
                "sub_agents/researcher/AGENT.md",
                "---\nname: researcher\ndescription: Fast read-only explorer\nmax_turns: 12\nmodel: deepseek-flash\nisolation: inherit\nbackground: true\nmax_cost_usd: 0.5\ntools: [bash, task_board]\ndisallowed_tools: [spawn_agent]\n---\n\nExplore the repo cleanly.\n",
            )
            .unwrap();
        ok_tree
            .insert(
                "sub_agents/coder/AGENT.md",
                "+++\nname = \"coder\"\ndescription = \"Isolated patch author\"\nmax_turns = 20\nisolation = \"worktree\"\nbackground = false\nmax_cost_usd = 1.25\n+++\n\nImplement and test edits.\n",
            )
            .unwrap();
        let rep = validate_tree(&ok_tree, &spec, opts);
        assert!(rep.is_valid(), "{}", rep.format_human());

        let (meta, _) =
            parse_sub_agent_doc(ok_tree.get("sub_agents/researcher/AGENT.md").unwrap()).unwrap();
        assert_eq!(meta.model.as_deref(), Some("deepseek-flash"));
        assert_eq!(meta.isolation.as_deref(), Some("inherit"));
        assert!(meta.background);
        assert_eq!(meta.max_cost_usd, Some(0.5));
        assert_eq!(meta.tools, vec!["bash", "task_board"]);
        assert_eq!(meta.disallowed_tools, vec!["spawn_agent"]);

        // Invalid isolation, invalid max_cost_usd, invalid tool name.
        let mut bad = HarnessTree::default_builtin();
        bad.insert(
            "sub_agents/bad/AGENT.md",
            "+++\nname = \"bad\"\ndescription = \"Bad\"\nmax_turns = 5\nisolation = \"docker\"\nmax_cost_usd = -1.0\ntools = [\"BAD TOOL!\"]\n+++\n\nBody.\n",
        )
        .unwrap();
        let rep_bad = validate_tree(&bad, &spec, opts);
        assert!(rep_bad.issues.iter().any(|i| i.code == "SUBAGENT_ISOLATION_INVALID"));
        assert!(rep_bad.issues.iter().any(|i| i.code == "SUBAGENT_MAX_COST_INVALID"));
        assert!(rep_bad.issues.iter().any(|i| i.code == "SUBAGENT_TOOL_INVALID"));

        // Padded/uppercase isolation & tools normalize consistently in both YAML and TOML.
        let (norm_meta, _) = parse_sub_agent_doc(
            "---\nname: coder\ndescription: D\nmax_turns: 5\nisolation: \" Worktree \"\ntools: [\" bash \"]\n---\n\nBody.\n",
        )
        .unwrap();
        assert_eq!(norm_meta.isolation.as_deref(), Some("worktree"));
        assert_eq!(norm_meta.tools, vec!["bash".to_string()]);

        // Unknown fields, NaN/Inf max_cost_usd, and empty model/isolation/background are rejected in both formats.
        assert!(
            parse_sub_agent_doc(
                "---\nname: x\ndescription: D\nmax_turns: 5\nmax_cost: 0.5\n---\n\nBody.\n"
            )
            .is_err()
        );
        assert!(
            parse_sub_agent_doc(
                "+++\nname = \"x\"\ndescription = \"D\"\nmax_turns = 5\nmax_cost = 0.5\n+++\n\nBody.\n"
            )
            .is_err()
        );
        assert!(
            parse_sub_agent_doc(
                "---\nname: x\ndescription: D\nmax_turns: 5\nmax_cost_usd: NaN\n---\n\nBody.\n"
            )
            .is_err()
        );
        assert!(
            parse_sub_agent_doc(
                "---\nname: x\ndescription: D\nmax_turns: 5\nisolation: \"\"\n---\n\nBody.\n"
            )
            .is_err()
        );
        assert!(
            parse_sub_agent_doc(
                "---\nname: x\ndescription: D\nmax_turns: 5\nbackground: \"\"\n---\n\nBody.\n"
            )
            .is_err()
        );
    }
}
