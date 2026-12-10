//! Shared filesystem primitives for `better-session`, `better-team`, and `better-evolve`.
//!
//! Centralizes lexical path normalization, prefix canonicalization (for macOS `/var` vs
//! `/private/var` lock/notify map keys), scoped symlink checks (never walking above the
//! managed root so OS/home symlinks like Fedora `/home -> /var/home` and Nix/Stow dotfiles
//! work cleanly), bounded file reads, atomic file writes, and atomic directory replacement.

use anyhow::{Context, Result, bail};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use uuid::Uuid;

/// Strip redundant trailing separators / `.` components without following a leaf symlink.
pub fn normalize_lstat(path: &Path) -> PathBuf {
    path.components().collect()
}

/// Convert `path` to an absolute path with `.` and `..` lexically collapsed (without following symlinks).
pub fn absolutize_lexical(path: &Path) -> Result<PathBuf> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .context("failed to determine current working directory")?
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    Ok(out)
}

/// Canonicalize the longest existing prefix of `path` and re-append any non-existent tail.
/// Ensures macOS `/var` vs `/private/var` and Linux symlinked `/home` map to identical keys
/// even before target files exist.
pub fn canonicalize_existing_prefix(path: &Path) -> PathBuf {
    let abs = absolutize_lexical(path).unwrap_or_else(|_| path.to_path_buf());
    let mut existing = abs.as_path();
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    loop {
        if fs::symlink_metadata(existing).is_ok() {
            let mut base = fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
            for seg in tail.into_iter().rev() {
                base.push(seg);
            }
            return base;
        }
        match (existing.parent(), existing.file_name()) {
            (Some(p), Some(name)) => {
                tail.push(name);
                existing = p;
            }
            _ => return abs,
        }
    }
}

/// Verify that `root` (if existing) is not a symlink, that `target` lies lexically inside `root`,
/// and that no existing component at or below `root` on the path to `target` is a symlink.
/// Legitimate OS/home symlinks strictly *above* `root` are allowed.
pub fn verify_no_symlink_under_root(root: &Path, target: &Path) -> Result<()> {
    let abs_root = absolutize_lexical(root)?;
    let abs_target = absolutize_lexical(target)?;
    let rel = abs_target.strip_prefix(&abs_root).map_err(|_| {
        anyhow::anyhow!(
            "path {} escapes managed root {}",
            abs_target.display(),
            abs_root.display()
        )
    })?;

    if let Ok(meta) = fs::symlink_metadata(&abs_root)
        && meta.file_type().is_symlink()
    {
        bail!(
            "refusing to use symlink managed root: {}",
            abs_root.display()
        );
    }

    let mut cur = abs_root;
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                cur.push(seg);
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            bail!("refusing to traverse symlink component: {}", cur.display());
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
                    Err(err) => return Err(err.into()),
                }
            }
            Component::CurDir => {}
            _ => bail!(
                "invalid path component inside managed root: {}",
                target.display()
            ),
        }
    }
    Ok(())
}

/// Reject a symlink at `path` or at its deepest existing non-root ancestor (when `path` does not
/// yet exist). Never walks above the first existing directory, so OS/home symlinks above an
/// existing workspace (e.g. Fedora `/home -> /var/home`, macOS `/var -> /private/var`, or `/tmp`)
/// are not rejected.
pub fn reject_leaf_symlink(path: &Path) -> Result<()> {
    let norm = normalize_lstat(path);
    let mut cur = norm.as_path();
    loop {
        match fs::symlink_metadata(cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    let is_root_level_ancestor =
                        cur != norm.as_path() && cur.parent() == Some(Path::new("/"));
                    if !is_root_level_ancestor {
                        bail!("refusing to use symlink path: {}", cur.display());
                    }
                }
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let Some(parent) = cur.parent() else {
                    return Ok(());
                };
                if parent.as_os_str().is_empty() || parent == cur {
                    return Ok(());
                }
                cur = parent;
            }
            Err(err) => return Err(err.into()),
        }
    }
}

/// Ensure `dir` exists as a real directory (not a symlink, and not beneath a symlinked immediate
/// existing ancestor).
pub fn ensure_dir_no_symlink(dir: &Path) -> Result<()> {
    let norm = normalize_lstat(dir);
    reject_leaf_symlink(&norm)?;
    if let Ok(meta) = fs::symlink_metadata(&norm) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            bail!(
                "refusing to use symlink or non-directory at {}",
                norm.display()
            );
        }
        return Ok(());
    }
    fs::create_dir_all(&norm).with_context(|| format!("failed to create {}", norm.display()))?;
    let meta = fs::symlink_metadata(&norm)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        bail!(
            "refusing to use symlink or non-directory at {}",
            norm.display()
        );
    }
    Ok(())
}

/// Ensure an immediate parent directory exists without traversing non-root symlinks.
/// Permits existing root-level OS directory symlinks (e.g. macOS `/tmp -> private/tmp`,
/// `/var -> private/var`, Fedora `/home -> /var/home`) whose resolved target is a real directory.
fn ensure_parent_dir_no_symlink(parent: &Path) -> Result<()> {
    let norm = normalize_lstat(parent);
    if let Ok(meta) = fs::symlink_metadata(&norm) {
        if meta.file_type().is_symlink() {
            if norm.parent() == Some(Path::new("/"))
                && fs::metadata(&norm).is_ok_and(|target_meta| target_meta.is_dir())
            {
                return Ok(());
            }
            bail!("refusing to use symlink path: {}", norm.display());
        }
        if !meta.is_dir() {
            bail!("refusing to use non-directory at {}", norm.display());
        }
        return Ok(());
    }
    ensure_dir_no_symlink(&norm)
}

/// Ensure `dir` exists inside `root` without any symlink at or below `root`.
/// Never walks above `root`, so symlinked parent directories above `root` (e.g. Nix/Stow dotfiles
/// or Fedora `/home -> /var/home`) work even before `root` itself exists on disk.
pub fn ensure_dir_under_root(root: &Path, dir: &Path) -> Result<()> {
    let abs_dir = absolutize_lexical(dir)?;
    verify_no_symlink_under_root(root, &abs_dir)?;
    if let Ok(meta) = fs::symlink_metadata(&abs_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            bail!(
                "refusing to use symlink or non-directory at {}",
                abs_dir.display()
            );
        }
        return Ok(());
    }
    fs::create_dir_all(&abs_dir)
        .with_context(|| format!("failed to create {}", abs_dir.display()))?;
    verify_no_symlink_under_root(root, &abs_dir)?;
    let meta = fs::symlink_metadata(&abs_dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        bail!(
            "refusing to use symlink or non-directory at {}",
            abs_dir.display()
        );
    }
    Ok(())
}

/// Ensure `dir` exists inside `root` with `0o700` permissions on Unix.
pub fn ensure_private_dir_under_root(root: &Path, dir: &Path) -> Result<()> {
    let abs_dir = absolutize_lexical(dir)?;
    verify_no_symlink_under_root(root, &abs_dir)?;
    if let Ok(meta) = fs::symlink_metadata(&abs_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            bail!(
                "refusing to use symlink or non-directory at {}",
                abs_dir.display()
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&abs_dir, fs::Permissions::from_mode(0o700))
                .with_context(|| format!("failed to enforce 0o700 on {}", abs_dir.display()))?;
        }
        return Ok(());
    }
    if let Some(parent) = abs_dir.parent()
        && parent != abs_dir
        && parent.starts_with(absolutize_lexical(root)?)
    {
        ensure_dir_under_root(root, parent)?;
    }
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder
        .recursive(true)
        .create(&abs_dir)
        .with_context(|| format!("failed to create private dir {}", abs_dir.display()))?;
    verify_no_symlink_under_root(root, &abs_dir)?;
    let meta = fs::symlink_metadata(&abs_dir)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        bail!(
            "refusing to use symlink or non-directory at {}",
            abs_dir.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&abs_dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed to enforce 0o700 on {}", abs_dir.display()))?;
    }
    Ok(())
}

/// Atomically write `data` to `path` via a unique sibling temp file, refusing to overwrite a leaf
/// symlink or non-regular file. When `private` is `true`, sets `0o600` on Unix.
pub fn write_atomic(path: &Path, data: &[u8], private: bool) -> Result<()> {
    let abs = absolutize_lexical(path)?;
    let parent = abs
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("cannot atomically write path without parent: {}", abs.display()))?;
    ensure_parent_dir_no_symlink(parent)?;
    write_atomic_inner(&abs, parent, data, private)
}

/// Atomically write `data` to `path` inside `root` without any symlink at or below `root`.
pub fn write_atomic_under_root(root: &Path, path: &Path, data: &[u8], private: bool) -> Result<()> {
    let abs = absolutize_lexical(path)?;
    verify_no_symlink_under_root(root, &abs)?;
    let parent = abs
        .parent()
        .ok_or_else(|| anyhow::anyhow!("cannot atomically write path without parent"))?;
    if private {
        ensure_private_dir_under_root(root, parent)?;
    } else {
        ensure_dir_under_root(root, parent)?;
    }
    write_atomic_inner(&abs, parent, data, private)
}

fn write_atomic_inner(target: &Path, parent: &Path, data: &[u8], private: bool) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(target)
        && (meta.file_type().is_symlink() || !meta.is_file())
    {
        bail!(
            "refusing to overwrite symlink or non-file: {}",
            target.display()
        );
    }
    let fname = target.file_name().and_then(|s| s.to_str()).unwrap_or("data");
    let tmp = parent.join(format!(".{fname}.{}.tmp", Uuid::new_v4().simple()));
    let write_res = (|| -> Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .with_context(|| format!("failed to create temp file `{}`", tmp.display()))?;
        f.write_all(data)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(err).with_context(|| format!("failed to rename temp file to `{}`", target.display()));
    }
    Ok(())
}

/// Read a UTF-8 file inside `root` bounded to `max_bytes` (returns `Ok(None)` if not found).
pub fn read_file_bounded_under_root(
    root: &Path,
    path: &Path,
    max_bytes: usize,
) -> Result<Option<String>> {
    let abs = absolutize_lexical(path)?;
    verify_no_symlink_under_root(root, &abs)?;
    match fs::symlink_metadata(&abs) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                bail!("refusing to read symlink or non-file at {}", abs.display());
            }
            let f = File::open(&abs)?;
            if !f.metadata()?.is_file() {
                bail!("refusing to read non-regular file at {}", abs.display());
            }
            let mut buf = Vec::new();
            f.take((max_bytes as u64).saturating_add(1))
                .read_to_end(&mut buf)?;
            if buf.len() > max_bytes {
                bail!(
                    "file {} exceeds {} byte safety cap",
                    abs.display(),
                    max_bytes
                );
            }
            let text = String::from_utf8(buf)
                .with_context(|| format!("file {} is not valid UTF-8", abs.display()))?;
            Ok(Some(text))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

/// Remove `dir` if it exists as a real directory or file, refusing symlinks.
pub fn remove_dir_if_real(dir: &Path) -> Result<()> {
    let norm = normalize_lstat(dir);
    match fs::symlink_metadata(&norm) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to remove symlink directory: {}", norm.display());
            }
            if meta.is_dir() {
                fs::remove_dir_all(&norm)?;
            } else {
                fs::remove_file(&norm)?;
            }
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

/// Stage a new directory via `populate(&staging)` and atomically swap it into `target` with
/// automatic backup rollback on rename failure. Refuses leaf symlinks at `target`.
pub fn atomic_replace_dir(
    target: &Path,
    allow_overwrite: bool,
    require_existing_dir: bool,
    populate: impl FnOnce(&Path) -> Result<()>,
) -> Result<()> {
    let norm_target = absolutize_lexical(target)?;
    let parent = norm_target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid target directory path: {}", norm_target.display()))?;

    let mut had_old = false;
    let mut old_is_dir = false;
    if let Ok(meta) = fs::symlink_metadata(&norm_target) {
        if meta.file_type().is_symlink() {
            bail!(
                "refusing to replace symlink path: {}",
                norm_target.display()
            );
        }
        if require_existing_dir && !meta.is_dir() {
            bail!(
                "refusing to replace non-directory path: {}",
                norm_target.display()
            );
        }
        if !allow_overwrite {
            bail!(
                "{} already exists (pass --force to replace)",
                norm_target.display()
            );
        }
        had_old = true;
        old_is_dir = meta.is_dir();
    }

    ensure_parent_dir_no_symlink(parent)?;
    let stem = norm_target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dir");
    let nonce = Uuid::new_v4().simple();
    let staging = parent.join(format!(".{stem}.staging.{nonce}"));
    let backup = parent.join(format!(".{stem}.backup.{nonce}"));

    if let Err(err) = populate(&staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(err);
    }

    if had_old
        && let Err(err) = fs::rename(&norm_target, &backup)
    {
        let _ = fs::remove_dir_all(&staging);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&staging, &norm_target) {
        if had_old {
            let _ = fs::rename(&backup, &norm_target);
        }
        let _ = fs::remove_dir_all(&staging);
        return Err(err.into());
    }
    if had_old {
        if old_is_dir {
            let _ = fs::remove_dir_all(&backup);
        } else {
            let _ = fs::remove_file(&backup);
        }
    }
    Ok(())
}

/// Acquire an exclusive advisory OS lockfile beside `target_path` for cross-process coordination
/// (e.g., project-local `.better/scheduled_tasks.json`).
pub fn acquire_state_file_lock(target_path: &Path) -> Result<File> {
    let abs_target = absolutize_lexical(target_path)?;
    let parent = abs_target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| anyhow::anyhow!("invalid state path `{}`", abs_target.display()))?;
    ensure_parent_dir_no_symlink(parent)?;
    let lock_name = format!(
        ".{}.lock",
        abs_target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("state")
    );
    let lock_path = parent.join(lock_name);
    reject_leaf_symlink(&lock_path)?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .with_context(|| format!("failed to open lockfile `{}`", lock_path.display()))?;
    file.lock()
        .with_context(|| format!("failed to lock `{}`", lock_path.display()))?;
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn write_atomic_and_ensure_dir_under_root_handle_deep_symlink_ancestors() {
        let tmp = tempdir().unwrap();

        // Standard write_atomic works even when tempdir itself sits under a root symlink (e.g. macOS /var -> /private/var).
        let direct = tmp.path().join("nested").join("state.json");
        write_atomic(&direct, b"{\"ok\":true}", true).unwrap();
        assert_eq!(fs::read_to_string(&direct).unwrap(), "{\"ok\":true}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // `ensure_dir_under_root` must succeed when `root` itself sits inside a symlinked ancestor
            // even BEFORE `root` exists on disk, while still rejecting symlinks at/below `root`.
            let real_parent = tmp.path().join("real_parent");
            fs::create_dir_all(&real_parent).unwrap();
            let linked_parent = tmp.path().join("linked_parent");
            symlink(&real_parent, &linked_parent).unwrap();

            let root = linked_parent.join("new_root");
            let child = root.join("sub").join("leaf");
            ensure_dir_under_root(&root, &child).unwrap();
            assert!(child.is_dir());

            // A symlink BELOW `root` must still be rejected.
            let outside = tmp.path().join("outside");
            fs::create_dir_all(&outside).unwrap();
            symlink(&outside, root.join("evil")).unwrap();
            assert!(ensure_dir_under_root(&root, &root.join("evil").join("x")).is_err());

            // Non-root symlinked parent for `write_atomic` must be rejected.
            assert!(write_atomic(&linked_parent.join("escape.txt"), b"x", false).is_err());
        }
    }
}
