//! The on-disk cache of [`Analysis`] results ([`Cache`]), keyed by the audio's SHA-256, the cache
//! format and the crate version ([`CacheKey`]).
//!
//! Entries are published by atomic rename. A per-key file lock makes concurrent processes (and
//! threads) detect a file once. Lock files are deleted only under the exclusive `cache.lock`, so
//! no process holds one open.

mod entry;
mod lock;

pub use entry::EntryError;
use entry::{EntryMeta, encode_entry};
use lock::KeyLock;

use crate::Analysis;
use crate::error::{Error, Result};
use crate::util::fs::{sync_dir, unique_name, write_synced};
use serde::Serialize;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bump when a stored type, the notes document or detection output changes. The key uses this and
/// the package version, not the build, so old builds' entries would otherwise be read back.
const CACHE_FORMAT: u32 = 64;
const NOTEBEND_VERSION: &str = env!("CARGO_PKG_VERSION");
/// Temp and trash dirs older than this belong to a dead process; newer ones may be live.
const STALE_AGE: Duration = Duration::from_secs(3600);
/// How long [`Cache::get_or_create`] waits for another process's detection, by default.
pub const DEFAULT_LOCK_TIMEOUT: Duration = Duration::from_secs(1800);

const ENTRY_BIN: &str = "entry.bin";
const NOTES_JSON: &str = "notes.json";
const META_JSON: &str = "meta.json";
/// Held shared by every key lock, and exclusively to delete key lock files.
const CACHE_LOCK: &str = "cache.lock";

/// How a lookup was served.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum CacheStatus {
    /// The entry was already cached.
    Hit,
    /// Another process detected the file; its entry was used.
    Waited,
    /// The file was detected and the entry stored.
    Miss,
}

impl CacheStatus {
    /// The lowercase name: `hit`, `waited` or `miss`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            CacheStatus::Hit => "hit",
            CacheStatus::Waited => "waited",
            CacheStatus::Miss => "miss",
        }
    }
}

/// Input's SHA-256 with the cache format and crate version; equal contents share a key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    audio_sha256: String,
    key: String,
}

impl CacheKey {
    /// The key of an input file with these contents.
    #[must_use]
    pub fn for_bytes(bytes: &[u8]) -> CacheKey {
        let audio_sha256 = crate::util::sha256_hex(bytes);
        let key = format!("{audio_sha256}-f{CACHE_FORMAT}-v{NOTEBEND_VERSION}");
        CacheKey { audio_sha256, key }
    }

    /// The key of the file at `path` (read in full).
    ///
    /// # Errors
    /// [`Error::Audio`] when the file can't be read.
    pub fn for_file(path: impl AsRef<Path>) -> Result<CacheKey> {
        let path = path.as_ref();
        let bytes = fs::read(path).map_err(|e| Error::audio(path, e.into()))?;
        Ok(Self::for_bytes(&bytes))
    }

    /// The input's SHA-256, as 64 lowercase hex digits.
    #[must_use]
    pub fn audio_sha256(&self) -> &str {
        &self.audio_sha256
    }

    /// The key itself, `<sha256>-f<format>-v<version>`: the name of the entry's directory.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.key
    }
}

/// A cache directory. Cheap to clone; clones share the directory.
#[derive(Clone)]
pub struct Cache {
    root: PathBuf,
    lock_timeout: Duration,
    corrupt_entry_notice: Arc<dyn Fn(&Error) + Send + Sync>,
}

impl std::fmt::Debug for Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cache")
            .field("root", &self.root)
            .field("lock_timeout", &self.lock_timeout)
            .finish_non_exhaustive()
    }
}

impl Cache {
    /// Default directory: `$NOTEBEND_CACHE_DIR` if set and non-empty, else `notebend` in the temp dir.
    #[must_use]
    pub fn default_root() -> PathBuf {
        if let Some(p) = std::env::var_os("NOTEBEND_CACHE_DIR").filter(|v| !v.is_empty()) {
            return PathBuf::from(p);
        }
        std::env::temp_dir().join("notebend")
    }

    /// The cache in directory `root` (created on first store), waiting [`DEFAULT_LOCK_TIMEOUT`] for
    /// other processes.
    pub fn new(root: impl Into<PathBuf>) -> Cache {
        Cache { root: root.into(), lock_timeout: DEFAULT_LOCK_TIMEOUT, corrupt_entry_notice: Arc::new(|_| {}) }
    }

    /// The same cache, waiting up to `timeout` for another process's detection.
    #[must_use]
    pub fn with_lock_timeout(self, timeout: Duration) -> Cache {
        Cache { lock_timeout: timeout, ..self }
    }

    /// The same cache, calling `notice` for each corrupt entry that
    /// [`get_or_create`](Self::get_or_create) replaces.
    #[must_use]
    pub fn with_corrupt_entry_notice(self, notice: impl Fn(&Error) + Send + Sync + 'static) -> Cache {
        Cache { corrupt_entry_notice: Arc::new(notice), ..self }
    }

    /// The cache directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The entry directory for `key` (may not exist).
    #[must_use]
    pub fn entry_dir(&self, key: &CacheKey) -> PathBuf {
        self.root.join(&key.key)
    }

    fn lock_path(&self, key: &str) -> PathBuf {
        self.root.join(format!("{key}.lock"))
    }

    /// Whether an entry for `key` is stored.
    #[must_use]
    pub fn is_ready(&self, key: &CacheKey) -> bool {
        self.entry_dir(key).join(ENTRY_BIN).is_file()
    }

    /// The cached entry for `key`, or `None`.
    ///
    /// # Errors
    /// [`Error::CorruptEntry`] when the entry can't be decoded; [`Error::Cache`] when it can't be
    /// read.
    pub fn read(&self, key: &CacheKey) -> Result<Option<Analysis>> {
        let path = self.entry_dir(key).join(ENTRY_BIN);
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::cache("read", &path, e)),
        };
        entry::parse_entry(&bytes).map(Some).map_err(|reason| Error::CorruptEntry { path, reason })
    }

    /// The entry for `key`, or else the result of `detect`, stored. Under the key lock, others call
    /// `on_wait` once and read the entry.
    ///
    /// A corrupt entry is replaced ([`CacheStatus::Miss`]) after the corrupt-entry notice.
    ///
    /// # Errors
    /// [`Error::LockTimeout`] when the key lock isn't free in time; [`Error::Cache`] on I/O
    /// failures; any error `detect` returns.
    pub fn get_or_create(
        &self,
        key: &CacheKey,
        source_path: &Path,
        detect: impl FnOnce() -> Result<Analysis>,
        mut on_wait: impl FnMut(),
    ) -> Result<(Analysis, CacheStatus)> {
        // A corrupt entry is replaced under the lock below.
        if let Some(e) = self.read_valid(key)? {
            return Ok((e, CacheStatus::Hit));
        }
        fs::create_dir_all(&self.root).map_err(|e| Error::cache("create", &self.root, e))?;
        let lock = self.lock(&key.key, &mut on_wait)?;
        match self.read(key) {
            Ok(Some(e)) => {
                drop(lock);
                return Ok((e, CacheStatus::Waited));
            }
            Ok(None) => {}
            Err(corrupt @ Error::CorruptEntry { .. }) => {
                (self.corrupt_entry_notice)(&corrupt);
                // Moved aside, so the new entry can be renamed into place.
                self.trash(&self.entry_dir(key), &key.key)?;
            }
            Err(e) => return Err(e),
        }
        self.remove_stale_leftovers();
        let t = Instant::now();
        let data = detect()?;
        let meta = EntryMeta::new(key, source_path, t.elapsed().as_secs_f64());
        let published = self.publish(key, data, &meta)?;
        drop(lock);
        Ok((published, CacheStatus::Miss))
    }

    /// [`read`](Self::read), with a corrupt entry read as none.
    fn read_valid(&self, key: &CacheKey) -> Result<Option<Analysis>> {
        match self.read(key) {
            Err(Error::CorruptEntry { .. }) => Ok(None),
            r => r,
        }
    }

    /// Renames a synced temporary directory into place; if another writer got there first, its
    /// entry is returned.
    fn publish(&self, key: &CacheKey, data: Analysis, meta: &EntryMeta) -> Result<Analysis> {
        let tmp = self.root.join(unique_name(&format!("{}.tmp", key.key)));
        if let Err(e) = Self::write_entry_dir(&tmp, key, &data, meta) {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        let dest = self.entry_dir(key);
        let Err(e) = fs::rename(&tmp, &dest) else {
            let _ = sync_dir(&self.root);
            return Ok(data);
        };
        let _ = fs::remove_dir_all(&tmp);
        if !dest.join(ENTRY_BIN).is_file() {
            return Err(Error::cache("publish", &dest, e));
        }
        let vanished = || std::io::Error::new(ErrorKind::NotFound, "the published entry vanished");
        self.read(key)?.ok_or_else(|| Error::cache("read", &dest.join(ENTRY_BIN), vanished()))
    }

    fn write_entry_dir(dir: &Path, key: &CacheKey, data: &Analysis, meta: &EntryMeta) -> Result<()> {
        fs::create_dir_all(dir).map_err(|e| Error::cache("create", dir, e))?;
        let write = |name: &str, bytes: std::io::Result<Vec<u8>>| {
            let path = dir.join(name);
            bytes.and_then(|b| write_synced(&path, &b)).map_err(|e| Error::cache("write", &path, e))
        };
        write(ENTRY_BIN, encode_entry(data).map_err(std::io::Error::other))?;
        let notes = crate::notes_doc::notes_document(
            &data.detection,
            &data.context,
            &key.audio_sha256,
            &meta.source_path,
            None,
        );
        write(NOTES_JSON, serde_json::to_vec_pretty(&notes).map_err(std::io::Error::from))?;
        write(META_JSON, serde_json::to_vec_pretty(meta).map_err(std::io::Error::from))?;
        sync_dir(dir).map_err(|e| Error::cache("sync", dir, e))
    }

    fn lock(&self, key: &str, on_wait: &mut dyn FnMut()) -> Result<KeyLock> {
        lock::acquire(&self.root.join(CACHE_LOCK), &self.lock_path(key), self.lock_timeout, on_wait)
    }

    /// Removes the entry for `key` and its lock file (unless a process has it); `false` if no
    /// entry.
    ///
    /// # Errors
    /// [`Error::LockTimeout`] when the key lock isn't free in time; [`Error::Cache`] on I/O
    /// failures.
    pub fn clear_entry(&self, key: &CacheKey) -> Result<bool> {
        let existed = self.remove_entry(&key.key)?;
        if existed {
            self.remove_lock_files([self.lock_path(&key.key)]);
        }
        Ok(existed)
    }

    /// Removes the entry directory `key` under its lock; `false` if there was none.
    fn remove_entry(&self, key: &str) -> Result<bool> {
        let dir = self.root.join(key);
        if !dir.exists() {
            return Ok(false);
        }
        let _lock = self.lock(key, &mut || {})?;
        self.trash(&dir, key)
    }

    /// Removes every entry and unheld key lock file; returns the number of entries removed.
    /// Only temporary directories older than an hour go (a newer one may be publishing).
    ///
    /// # Errors
    /// [`Error::LockTimeout`] when a key lock isn't free in time; [`Error::Cache`] on I/O
    /// failures. An unreadable cache directory is no entries, not an error.
    pub fn clear_all(&self) -> Result<usize> {
        let Ok(rd) = fs::read_dir(&self.root) else { return Ok(0) };
        let names: Vec<String> =
            rd.filter_map(std::result::Result::ok).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        let mut n = 0;
        for name in names.iter().filter(|name| !is_leftover(name)) {
            if self.root.join(name).join(ENTRY_BIN).exists() && self.remove_entry(name)? {
                n += 1;
            }
        }
        self.remove_stale_leftovers();
        let is_key_lock =
            |name: &&String| Path::new(name).extension().is_some_and(|e| e == "lock") && *name != CACHE_LOCK;
        self.remove_lock_files(names.iter().filter(is_key_lock).map(|name| self.root.join(name)));
        Ok(n)
    }

    /// Deletes lock files `paths` under the exclusive cache lock; best effort.
    fn remove_lock_files(&self, paths: impl IntoIterator<Item = PathBuf>) {
        let Ok(Some(_exclusive)) = lock::try_exclusive(&self.root.join(CACHE_LOCK)) else { return };
        for p in paths {
            let _ = fs::remove_file(p);
        }
    }

    /// Moves `dir` aside, so readers never see a half-deleted entry, then deletes it.
    fn trash(&self, dir: &Path, key: &str) -> Result<bool> {
        let t = self.root.join(unique_name(&format!("{key}.trash")));
        match fs::rename(dir, &t) {
            Ok(()) => {
                fs::remove_dir_all(&t).map_err(|e| Error::cache("remove", &t, e))?;
                Ok(true)
            }
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
            Err(e) => Err(Error::cache("move aside", dir, e)),
        }
    }

    /// Deletes the temporary and trash directories older than [`STALE_AGE`].
    fn remove_stale_leftovers(&self) {
        let Ok(rd) = fs::read_dir(&self.root) else { return };
        for e in rd.filter_map(std::result::Result::ok) {
            if !is_leftover(&e.file_name().to_string_lossy()) {
                continue;
            }
            let old = e
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age > STALE_AGE);
            if old {
                let _ = fs::remove_dir_all(e.path());
            }
        }
    }
}

/// A temporary or trash directory left by [`Cache::publish`] or [`Cache::trash`].
fn is_leftover(name: &str) -> bool {
    name.contains(".tmp-") || name.contains(".trash-")
}

#[cfg(test)]
mod tests;
