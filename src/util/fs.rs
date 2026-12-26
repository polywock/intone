//! File-system helpers: process-unique scratch names and durable, atomic file writes.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

/// This process's part of a unique name: its ID, or a random number in WebAssembly, which has no
/// process IDs.
fn process_part() -> u64 {
    #[cfg(target_family = "wasm")]
    {
        use std::hash::{BuildHasher, RandomState};
        use std::sync::OnceLock;
        static RANDOM: OnceLock<u64> = OnceLock::new();
        *RANDOM.get_or_init(|| RandomState::new().hash_one(0))
    }
    #[cfg(not(target_family = "wasm"))]
    {
        u64::from(std::process::id())
    }
}

/// `<prefix>-<pid>-<time>-<count>` (time and count in hex), unique across processes and calls.
pub(crate) fn unique_name(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let c = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{t:x}-{c:x}", process_part())
}

/// Writes `bytes` to a new file at `path` and syncs it to disk.
pub(crate) fn write_synced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}

/// Syncs `dir` so new or renamed entries survive a crash. A no-op on Windows, where directories
/// cannot be opened as files.
#[cfg_attr(not(unix), expect(clippy::unnecessary_wraps, reason = "it can fail only on Unix"))]
pub(crate) fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        File::open(dir)?.sync_all()
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// Replaces `path` with `bytes` atomically and durably, via a synced temporary file next to it,
/// then syncs the directory.
pub(crate) fn write_atomically(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let name = path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "not a file name"))?;
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = dir.join(unique_name(&format!(".{}.tmp", name.to_string_lossy())));
    let written = write_synced(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    if written.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    written?;
    sync_dir(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_writes_replace_the_file_and_leave_no_temporary() {
        let dir = notebend_testkit::ScratchDir::new("atomic-write");
        let p = dir.join("out.bin");
        write_atomically(&p, b"first").unwrap();
        write_atomically(&p, b"second").unwrap();
        assert_eq!(fs::read(&p).unwrap(), b"second");
        assert!(write_atomically(&dir.join("missing/out.bin"), b"x").is_err());
        let names: Vec<_> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, ["out.bin"]);
        assert_ne!(unique_name("a"), unique_name("a"));
    }
}
