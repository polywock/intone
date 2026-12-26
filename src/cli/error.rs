//! Command errors ([`CliError`]) and their JSON document, exit statuses ([`Exit`]), and early
//! stops ([`Stop`]).

use super::layers::NoteOutOfRange;
use crate::Error;
use serde::Serialize;

/// The process exit status of a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Exit {
    Ok,
    /// An internal error, or the output file cannot be written.
    Internal,
    /// Bad arguments or input.
    Usage,
    /// The audio cannot be read or decoded.
    Audio,
    /// A cache error, or a timeout waiting for another process.
    Cache,
    /// A feature this tool does not support.
    Unsupported,
    /// `cache path --check`: the file is not cached.
    NotCached,
}

impl Exit {
    pub(super) const fn code(self) -> u8 {
        match self {
            Exit::Ok => 0,
            Exit::Internal => 1,
            Exit::Usage => 2,
            Exit::Audio => 3,
            Exit::Cache => 4,
            Exit::Unsupported => 5,
            Exit::NotCached => 8,
        }
    }
}

impl Serialize for Exit {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u8(self.code())
    }
}

/// The stable `code` of the JSON error document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ErrorCode {
    /// A bad command line, edits file or timeline file.
    UsageError,
    /// A well-formed request that does not fit the input ([`Error::Input`]).
    InvalidInput,
    /// The output cannot be written.
    IoError,
    /// A bug ([`Error::Invariant`]).
    InternalError,
    /// Input this tool does not support ([`Error::Unsupported`]).
    Unsupported,
    /// The audio cannot be read or decoded ([`Error::Audio`]).
    AudioUnreadable,
    /// The cache cannot be used, or holds a corrupt entry.
    CacheError,
    /// Another process held the cache lock too long ([`Error::LockTimeout`]).
    LockTimeout,
}

/// Code and exit status for a library error; unknown kinds are internal.
fn classify(e: &Error) -> (ErrorCode, Exit) {
    match e {
        Error::Unsupported(_) => (ErrorCode::Unsupported, Exit::Unsupported),
        Error::Audio { .. } => (ErrorCode::AudioUnreadable, Exit::Audio),
        Error::Cache { .. } | Error::CorruptEntry { .. } => (ErrorCode::CacheError, Exit::Cache),
        Error::LockTimeout { .. } => (ErrorCode::LockTimeout, Exit::Cache),
        Error::Input(_) => (ErrorCode::InvalidInput, Exit::Usage),
        _ => (ErrorCode::InternalError, Exit::Internal),
    }
}

/// A failed command, reported on stderr; with `--json`, as
/// `{"error": {"code", "message", "exit_code"}}`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(super) struct CliError {
    code: ErrorCode,
    message: String,
    #[serde(rename = "exit_code")]
    exit: Exit,
}

impl CliError {
    fn new(code: ErrorCode, exit: Exit, message: impl Into<String>) -> CliError {
        CliError { code, exit, message: message.into() }
    }

    /// A bad command line, edits file or timeline file (`usage_error`, exit 2).
    pub(super) fn usage(message: impl Into<String>) -> CliError {
        CliError::new(ErrorCode::UsageError, Exit::Usage, message)
    }

    /// Request that does not fit the input (`invalid_input`, exit 2; [`Error::Input`]).
    fn invalid_input(message: impl Into<String>) -> CliError {
        CliError::new(ErrorCode::InvalidInput, Exit::Usage, message)
    }

    /// The output cannot be written (`io_error`, exit 1).
    pub(super) fn io(message: impl Into<String>) -> CliError {
        CliError::new(ErrorCode::IoError, Exit::Internal, message)
    }

    /// A bug (`internal_error`, exit 1; [`Error::Invariant`]).
    pub(super) fn internal(message: impl Into<String>) -> CliError {
        CliError::new(ErrorCode::InternalError, Exit::Internal, message)
    }

    #[cfg(test)]
    pub(super) fn code(&self) -> ErrorCode {
        self.code
    }

    #[cfg(test)]
    pub(super) fn message(&self) -> &str {
        &self.message
    }

    pub(super) fn exit_code(&self) -> Exit {
        self.exit
    }

    /// Prints the error to stderr, as the JSON error document when `json`.
    pub(super) fn report(&self, json: bool) {
        if json {
            eprintln!("{}", serde_json::json!({ "error": self }));
        } else {
            eprintln!("notebend: error: {}", self.message);
        }
    }
}

/// Prints a warning to stderr: a one-line `{"warning": ...}` JSON document when `json`.
pub(super) fn warn(e: &Error, recovery: &str, json: bool) {
    let message = format!("{e}; {recovery}");
    if json {
        eprintln!("{}", serde_json::json!({ "warning": { "code": classify(e).0, "message": message } }));
    } else {
        eprintln!("notebend: warning: {message}");
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

impl From<NoteOutOfRange> for CliError {
    fn from(e: NoteOutOfRange) -> Self {
        CliError::invalid_input(e.to_string())
    }
}

impl From<Error> for CliError {
    fn from(e: Error) -> Self {
        let (code, exit) = classify(&e);
        CliError::new(code, exit, e.to_string())
    }
}

/// Why a command stopped before finishing: it failed, or the reader of its output went away.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Stop {
    /// The command failed.
    Failed(CliError),
    /// Stdout's reader went away (e.g. `| head`): not an error, so exit 0 with no report.
    StdoutClosed,
}

impl Stop {
    /// A failed write to stdout: a closed pipe, or an `io_error`.
    pub(super) fn stdout(e: &std::io::Error) -> Stop {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            Stop::StdoutClosed
        } else {
            Stop::Failed(CliError::io(format!("cannot write to stdout: {e}")))
        }
    }
}

impl From<CliError> for Stop {
    fn from(e: CliError) -> Self {
        Stop::Failed(e)
    }
}

impl From<Error> for Stop {
    fn from(e: Error) -> Self {
        Stop::Failed(e.into())
    }
}

impl From<NoteOutOfRange> for Stop {
    fn from(e: NoteOutOfRange) -> Self {
        Stop::Failed(e.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AudioError;
    use crate::cache::EntryError;
    use std::path::PathBuf;

    #[test]
    fn library_errors_keep_their_codes_and_exit_codes() {
        let cases = [
            (Error::Unsupported("x".into()), "unsupported", 5),
            (Error::Audio { path: PathBuf::from("p"), reason: AudioError::Decode("r".into()) }, "audio_unreadable", 3),
            (Error::Cache { action: "write", path: "c".into(), source: std::io::Error::other("x") }, "cache_error", 4),
            (Error::CorruptEntry { path: "e".into(), reason: EntryError::Checksum }, "cache_error", 4),
            (Error::LockTimeout { lock: "l".into(), timeout_s: 1 }, "lock_timeout", 4),
            (Error::Input("x".into()), "invalid_input", 2),
            (Error::Invariant("x".into()), "internal_error", 1),
        ];
        for (e, code, exit) in cases {
            let message = e.to_string();
            let c = CliError::from(e);
            assert_eq!((serde_json::to_value(c.code).unwrap(), c.exit.code(), c.message), (code.into(), exit, message));
        }
        let own = [
            (CliError::usage("m"), "usage_error", Exit::Usage),
            (CliError::invalid_input("m"), "invalid_input", Exit::Usage),
            (CliError::io("m"), "io_error", Exit::Internal),
            (CliError::internal("m"), "internal_error", Exit::Internal),
        ];
        for (e, code, exit) in own {
            assert_eq!((serde_json::to_value(e.code).unwrap(), e.exit), (code.into(), exit));
        }
    }

    #[test]
    fn exit_statuses_match_the_readme() {
        let all = [Exit::Ok, Exit::Internal, Exit::Usage, Exit::Audio, Exit::Cache, Exit::Unsupported, Exit::NotCached];
        assert_eq!(all.map(Exit::code), [0, 1, 2, 3, 4, 5, 8]);
        assert_eq!(serde_json::to_string(&Exit::NotCached).unwrap(), "8");
    }

    #[test]
    fn a_closed_stdout_stops_quietly_and_other_write_errors_are_io_errors() {
        use std::io::{Error, ErrorKind};
        assert_eq!(Stop::stdout(&Error::from(ErrorKind::BrokenPipe)), Stop::StdoutClosed);
        let Stop::Failed(full) = Stop::stdout(&Error::other("disk full")) else { panic!("a failure") };
        assert_eq!((full.code, full.exit), (ErrorCode::IoError, Exit::Internal));
        assert_eq!(full.message, "cannot write to stdout: disk full");
    }

    #[test]
    fn json_error_report_has_code_message_and_exit_code() {
        let v = serde_json::json!({ "error": CliError::usage("bad") });
        assert_eq!(v.to_string(), r#"{"error":{"code":"usage_error","message":"bad","exit_code":2}}"#);
    }
}
