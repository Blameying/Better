use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

use crate::error::HarnessError;
use crate::spec::SurfaceSpec;
use crate::tree::HarnessTree;
use crate::validate::{ValidationOptions, ValidationReport, validate_dir, validate_tree};

/// Origin of the resolved Harness tree according to precedence order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HarnessSource {
    Cli { path: PathBuf },
    Project { path: PathBuf },
    User { path: PathBuf },
    SessionSnapshot { path: PathBuf },
    Builtin,
}

impl HarnessSource {
    pub fn label(&self) -> String {
        match self {
            Self::Cli { path } => format!("cli:{}", path.display()),
            Self::Project { path } => format!("project:{}", path.display()),
            Self::User { path } => format!("user:{}", path.display()),
            Self::SessionSnapshot { path } => format!("session:{}", path.display()),
            Self::Builtin => "builtin".to_string(),
        }
    }
}

/// Resolved, statically validated Harness tree ready for runtime use.
#[derive(Debug, Clone)]
pub struct ResolvedHarness {
    pub source: HarnessSource,
    pub tree: HarnessTree,
    pub digest: String,
    pub report: ValidationReport,
}

/// Resolve Better's user home directory (`BETTER_HOME` env var or `~/.better`).
pub fn default_better_home() -> PathBuf {
    if let Ok(env_home) = std::env::var("BETTER_HOME")
        && !env_home.trim().is_empty()
    {
        return PathBuf::from(env_home);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".better")
}

/// Check if an optional candidate directory exists without following symlinks.
/// Returns `Err(SymlinkForbidden)` if it is a symlink (fail-closed), `Ok(true)` if real dir, `Ok(false)` if absent.
fn check_optional_dir(dir: &Path) -> Result<bool, HarnessError> {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HarnessError::SymlinkForbidden {
                    path: dir.to_path_buf(),
                });
            }
            Ok(meta.is_dir())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(HarnessError::io(dir, err)),
    }
}

/// Resolve and statically validate the active Harness tree using strict fail-closed precedence:
/// 1. CLI `--harness <dir>` (must exist, not be a symlink, and be valid)
/// 2. `<workdir>/.better/harness` (if present, must not be a symlink and must be valid)
/// 3. `<user_home>/harness` (if present, must not be a symlink and must be valid)
/// 4. Built-in default tree
pub fn resolve_harness(
    cli_override: Option<&Path>,
    workdir: &Path,
    user_better_home: &Path,
    spec: &SurfaceSpec,
    opts: ValidationOptions,
) -> Result<ResolvedHarness, HarnessError> {
    if let Some(cli_dir) = cli_override {
        return load_and_validate_dir(
            cli_dir,
            HarnessSource::Cli {
                path: cli_dir.to_path_buf(),
            },
            spec,
            opts,
        );
    }

    let project_dir = workdir.join(".better").join("harness");
    if check_optional_dir(&project_dir)? {
        return load_and_validate_dir(
            &project_dir,
            HarnessSource::Project {
                path: project_dir.clone(),
            },
            spec,
            opts,
        );
    }

    let user_dir = user_better_home.join("harness");
    if check_optional_dir(&user_dir)? {
        return load_and_validate_dir(
            &user_dir,
            HarnessSource::User {
                path: user_dir.clone(),
            },
            spec,
            opts,
        );
    }

    let tree = HarnessTree::default_builtin();
    let report = validate_tree(&tree, spec, opts);
    if !report.is_valid() {
        return Err(HarnessError::validation_failed(
            HarnessSource::Builtin.label(),
            report,
        ));
    }
    let digest = tree.digest();
    Ok(ResolvedHarness {
        source: HarnessSource::Builtin,
        tree,
        digest,
        report,
    })
}

/// Load and validate a frozen session snapshot directory `<session_dir>/harness`.
pub fn load_session_snapshot(
    snapshot_dir: &Path,
    spec: &SurfaceSpec,
    opts: ValidationOptions,
) -> Result<ResolvedHarness, HarnessError> {
    load_and_validate_dir(
        snapshot_dir,
        HarnessSource::SessionSnapshot {
            path: snapshot_dir.to_path_buf(),
        },
        spec,
        opts,
    )
}

fn load_and_validate_dir(
    dir: &Path,
    source: HarnessSource,
    spec: &SurfaceSpec,
    opts: ValidationOptions,
) -> Result<ResolvedHarness, HarnessError> {
    let (tree, report) = validate_dir(dir, spec, opts)?;
    if !report.is_valid() {
        return Err(HarnessError::validation_failed(source.label(), report));
    }
    let digest = tree.digest();
    Ok(ResolvedHarness {
        source,
        tree,
        digest,
        report,
    })
}
