//! Shared, file-locked prompt history persistence (`~/.better/history.txt`).
//!
//! Single canonical implementation shared by `better-tui` and `better-cli` (REPL) so concurrent
//! processes or async writers never interleave or drop entries during compaction.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

use crate::fs_util::{acquire_state_file_lock, reject_leaf_symlink, write_atomic};

/// Maximum number of entries retained in memory and after on-disk compaction.
pub const MAX_HISTORY_ENTRIES: usize = 500;
/// Line count above which `append_history_file` atomically compacts the file down to
/// `MAX_HISTORY_ENTRIES`.
pub const COMPACT_THRESHOLD_LINES: usize = 1000;

/// Load up to the last `MAX_HISTORY_ENTRIES` prompt history entries from `path`.
/// Silently returns an empty list if `path` is missing, unreadable, a symlink, or not a regular file.
pub fn load_history_file(path: &Path) -> Vec<String> {
    if reject_leaf_symlink(path).is_err() {
        return Vec::new();
    }
    if let Ok(meta) = fs::symlink_metadata(path)
        && (meta.file_type().is_symlink() || !meta.is_file())
    {
        return Vec::new();
    }
    let Ok(bytes) = fs::read(path) else {
        return Vec::new();
    };
    let raw = String::from_utf8_lossy(&bytes);
    let mut entries: Vec<String> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            if l.starts_with('"')
                && let Ok(decoded) = serde_json::from_str::<String>(l)
            {
                return decoded;
            }
            l.replace("\\n", "\n")
        })
        .collect();
    if entries.len() > MAX_HISTORY_ENTRIES {
        let drain = entries.len() - MAX_HISTORY_ENTRIES;
        entries.drain(0..drain);
    }
    entries
}

/// Append a single prompt history entry to `path` under an advisory state file lock, enforcing
/// `0o600` permissions on Unix and atomically compacting the file when it grows past
/// `COMPACT_THRESHOLD_LINES`.
pub fn append_history_file(path: &Path, entry: &str) {
    if reject_leaf_symlink(path).is_err() {
        return;
    }
    let Ok(_lock) = acquire_state_file_lock(path) else {
        return;
    };
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink() || !m.is_file()) {
        return;
    }

    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    if let Ok(mut f) = opts.open(path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
        if let Ok(encoded) = serde_json::to_string(entry) {
            let _ = writeln!(f, "{encoded}");
        } else {
            let escaped = entry.replace('\n', "\\n");
            let _ = writeln!(f, "{escaped}");
        }
        let _ = f.flush();
    } else {
        return;
    }

    if let Ok(bytes) = fs::read(path) {
        let raw = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.len() > COMPACT_THRESHOLD_LINES {
            let tail = &lines[lines.len() - MAX_HISTORY_ENTRIES..];
            let mut compacted = tail.join("\n");
            compacted.push('\n');
            let _ = write_atomic(path, compacted.as_bytes(), true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_and_load_round_trip_multiline_and_compact() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("history.txt");
        append_history_file(&path, "first line\nsecond line");
        append_history_file(&path, "plain command");
        let loaded = load_history_file(&path);
        assert_eq!(loaded, vec!["first line\nsecond line", "plain command"]);
    }

    #[test]
    fn concurrent_appends_under_lock_preserve_all_entries_across_compaction() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("history.txt");
        // Seed 995 entries so concurrent appends trigger compaction.
        {
            let mut seed = String::new();
            for i in 0..995 {
                seed.push_str(&format!("\"seed-{i}\"\n"));
            }
            fs::write(&path, seed).unwrap();
        }
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let p = path.clone();
                std::thread::spawn(move || {
                    for i in 0..5 {
                        append_history_file(&p, &format!("worker-{t}-entry-{i}"));
                    }
                })
            })
            .collect();
        for h in threads {
            h.join().unwrap();
        }
        let loaded = load_history_file(&path);
        assert!(loaded.len() <= MAX_HISTORY_ENTRIES + 20);
        for t in 0..4 {
            for i in 0..5 {
                let needle = format!("worker-{t}-entry-{i}");
                assert!(
                    loaded.contains(&needle),
                    "missing concurrent entry {needle} after locked compaction"
                );
            }
        }
    }

    #[test]
    fn invalid_utf8_byte_does_not_brick_load_or_compaction() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("history.txt");
        let mut raw = Vec::new();
        raw.extend_from_slice(b"\"valid-before\"\n");
        raw.extend_from_slice(b"bad-\xff-line\n");
        for i in 0..1005 {
            raw.extend_from_slice(format!("\"row-{i}\"\n").as_bytes());
        }
        fs::write(&path, &raw).unwrap();

        let loaded = load_history_file(&path);
        assert_eq!(loaded.len(), MAX_HISTORY_ENTRIES);
        assert_eq!(loaded.last().map(String::as_str), Some("row-1004"));

        append_history_file(&path, "after-corrupt");
        let after = load_history_file(&path);
        assert_eq!(after.last().map(String::as_str), Some("after-corrupt"));
        // Compaction must have rewritten clean UTF-8 capped at MAX_HISTORY_ENTRIES lines.
        let disk_text = fs::read_to_string(&path).expect("compacted history must be valid UTF-8");
        assert_eq!(disk_text.lines().count(), MAX_HISTORY_ENTRIES);
    }
}
