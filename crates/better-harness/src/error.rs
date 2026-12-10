use std::path::PathBuf;
use thiserror::Error;

use crate::validate::ValidationReport;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("invalid relative path `{path}`: {reason}")]
    InvalidPath { path: String, reason: String },

    #[error("path `{path}` is not allowed on the harness surface")]
    DisallowedPath { path: String },

    #[error("duplicate normalized path `{path}` in harness tree")]
    DuplicatePath { path: String },

    #[error("symlink not permitted inside harness tree: `{path}`")]
    SymlinkForbidden { path: PathBuf },

    #[error("directory nesting depth exceeded ({max_depth}) at `{path}`")]
    DepthExceeded { path: PathBuf, max_depth: usize },

    #[error("harness directory does not exist: `{path}`")]
    DirNotFound { path: PathBuf },

    #[error("file `{path}` exceeds maximum size ({size} bytes > {limit} bytes)")]
    FileTooLarge {
        path: String,
        size: u64,
        limit: u64,
    },

    #[error("file `{path}` is not valid UTF-8")]
    InvalidUtf8 { path: String },

    #[error("harness validation failed for {source_label} with {count} error(s):\n{details}")]
    ValidationFailed {
        source_label: String,
        count: usize,
        details: String,
        report: ValidationReport,
    },

    #[error("I/O error at `{path}`: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl HarnessError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub fn validation_failed(source_label: impl Into<String>, report: ValidationReport) -> Self {
        let count = report.error_count();
        let details = report.format_human();
        Self::ValidationFailed {
            source_label: source_label.into(),
            count,
            details,
            report,
        }
    }
}
