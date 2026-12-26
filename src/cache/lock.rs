//! Lock files: a per-key exclusive lock while a file is detected, and the shared cache lock that
//! clearing checks.
//!
//! WebAssembly has no file locks, so there two processes may both detect a file. An entry is
//! renamed into place whole, so the one that comes second takes the first's.

use crate::error::{Error, Result};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::Path;
use std::time::{Duration, Instant};

/// How often a waiting process retries the lock.
const POLL: Duration = Duration::from_millis(25);

/// Held key lock; drops the key's file, then the cache lock.
#[derive(Debug)]
pub(super) struct KeyLock {
    _key: File,
    _cache: File,
}

/// Locks `path` (created), polling every [`POLL`] up to `timeout`; `on_wait` runs once if busy.
/// The cache lock at `cache_lock` is held shared throughout. Timeout is [`Error::LockTimeout`].
pub(super) fn acquire(cache_lock: &Path, path: &Path, timeout: Duration, on_wait: &mut dyn FnMut()) -> Result<KeyLock> {
    let cache = open(cache_lock)?;
    match cache.lock_shared() {
        Err(e) if e.kind() != ErrorKind::Unsupported => return Err(Error::cache("lock", cache_lock, e)),
        _ => {}
    }
    let file = open(path)?;
    let start = Instant::now();
    let mut notified = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(KeyLock { _key: file, _cache: cache }),
            Err(TryLockError::WouldBlock) => {}
            Err(TryLockError::Error(e)) if e.kind() == ErrorKind::Unsupported => {
                return Ok(KeyLock { _key: file, _cache: cache });
            }
            Err(TryLockError::Error(e)) if e.kind() == ErrorKind::Interrupted => {}
            Err(TryLockError::Error(e)) => return Err(Error::cache("lock", path, e)),
        }
        if !notified {
            on_wait();
            notified = true;
        }
        if start.elapsed() >= timeout {
            return Err(Error::LockTimeout { lock: path.to_path_buf(), timeout_s: timeout.as_secs() });
        }
        std::thread::sleep(POLL);
    }
}

/// The cache lock at `path` held exclusively, or `None` while any process holds a key lock, or
/// where there are no locks to tell.
pub(super) fn try_exclusive(path: &Path) -> Result<Option<File>> {
    let file = open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) if e.kind() == ErrorKind::Unsupported => Ok(None),
        Err(TryLockError::Error(e)) => Err(Error::cache("lock", path, e)),
    }
}

/// Opens the lock file at `path`, creating it.
fn open(path: &Path) -> Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| Error::cache("open the lock", path, e))
}
