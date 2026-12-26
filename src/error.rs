//! The library error type ([`Error`]) and its [`Result`] alias.

use crate::cache::EntryError;
use std::path::{Path, PathBuf};

/// Why a Notebend operation failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Input this library cannot handle.
    #[error("unsupported: {0}")]
    Unsupported(String),
    /// The input file cannot be read or decoded.
    #[error("audio: cannot read {}: {reason}", path.display())]
    Audio {
        /// The input file.
        path: PathBuf,
        /// What went wrong.
        #[source]
        reason: AudioError,
    },
    /// The cache directory or one of its files cannot be created, read, written, locked or removed.
    #[error("cache: cannot {action} {}: {source}", path.display())]
    Cache {
        /// The operation that failed.
        action: &'static str,
        /// The file or directory.
        path: PathBuf,
        /// Why.
        source: std::io::Error,
    },
    /// A stored cache entry cannot be read back.
    #[error("cache: {}: {reason}", path.display())]
    CorruptEntry {
        /// The entry file.
        path: PathBuf,
        /// Why it cannot be read.
        #[source]
        reason: EntryError,
    },
    /// The entry's lock was held past the timeout.
    #[error(
        "cache: timed out after {timeout_s} s waiting for the lock {} (another notebend process is detecting)",
        lock.display()
    )]
    LockTimeout {
        /// The lock file.
        lock: PathBuf,
        /// The timeout, in whole seconds.
        timeout_s: u64,
    },
    /// A request that does not fit the data.
    #[error("invalid input: {0}")]
    Input(String),
    /// A broken internal invariant: a bug.
    #[error("internal error: {0}")]
    Invariant(String),
}

impl Error {
    pub(crate) fn unsupported(what: impl Into<String>) -> Self {
        Error::Unsupported(what.into())
    }

    pub(crate) fn input(what: impl Into<String>) -> Self {
        Error::Input(what.into())
    }

    pub(crate) fn audio(path: &Path, reason: AudioError) -> Self {
        Error::Audio { path: path.to_path_buf(), reason }
    }

    pub(crate) fn invariant(what: impl Into<String>) -> Self {
        Error::Invariant(what.into())
    }

    pub(crate) fn cache(action: &'static str, path: &Path, source: std::io::Error) -> Self {
        Error::Cache { action, path: path.to_path_buf(), source }
    }
}

/// Why an audio file cannot be read or decoded ([`Error::Audio`]).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum AudioError {
    /// The file cannot be read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The file is not audio this build decodes, or its stream is broken.
    #[error("{0}")]
    Decode(String),
}

/// `std::result::Result` with [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_stage_and_the_file() {
        assert_eq!(Error::unsupported("meter lookup").to_string(), "unsupported: meter lookup");
        assert_eq!(Error::input("no notes").to_string(), "invalid input: no notes");
        let undecodable = Error::audio("a.wav".as_ref(), AudioError::Decode("eof".into()));
        assert_eq!(undecodable.to_string(), "audio: cannot read a.wav: eof");
        let unreadable = Error::audio("a.wav".as_ref(), std::io::Error::other("disk gone").into());
        assert_eq!(unreadable.to_string(), "audio: cannot read a.wav: disk gone");
        let source = std::error::Error::source(&unreadable).unwrap();
        assert!(matches!(source.downcast_ref(), Some(AudioError::Io(e)) if e.to_string() == "disk gone"));
        assert_eq!(Error::invariant("region not in timeline").to_string(), "internal error: region not in timeline");
        let io = std::io::Error::other("disk full");
        assert_eq!(
            Error::cache("write", "d/notes.json".as_ref(), io).to_string(),
            "cache: cannot write d/notes.json: disk full"
        );
        let corrupt = Error::CorruptEntry { path: "d/entry.bin".into(), reason: EntryError::Truncated };
        assert_eq!(corrupt.to_string(), "cache: d/entry.bin: truncated entry");
        let timeout = Error::LockTimeout { lock: "k.lock".into(), timeout_s: 3 };
        assert_eq!(
            timeout.to_string(),
            "cache: timed out after 3 s waiting for the lock k.lock (another notebend process is detecting)"
        );
    }
}
