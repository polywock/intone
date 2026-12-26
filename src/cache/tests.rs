//! Cache tests: lookups, races, lock timeouts, housekeeping, checksums and file-system failures.

use super::{Cache, CacheKey, CacheStatus, ENTRY_BIN, EntryMeta};
use crate::analysis::engine::{EngineResult, GridCurves};
use crate::analysis::{Detection, Note, PostInfo, Sibilance, Split};
use crate::audio::Audio;
use crate::error::Error;
use crate::util::fs::unique_name;
use crate::{Analysis, MusicalContext};
use notebend_testkit::ScratchDir;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Synthetic 64-sample, one-note entry, different for each key.
pub(super) fn probe_entry(key: &CacheKey) -> Analysis {
    let seed = key.audio_sha256.bytes().fold(0u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    let mono: Vec<f32> = (0..64).map(|i| ((seed.wrapping_add(i) % 1000) as f32) / 1000.0).collect();
    let audio = Audio { sr: 44100, samples: mono.clone(), mono, n_channels: 1, source: "probe".into() };
    let engine = EngineResult {
        sr: 44100.0,
        n_samples: 64,
        curves: GridCurves {
            period: vec![1.0],
            quality: vec![0.0],
            stable: vec![false],
            envelope: vec![0.0],
            energy: vec![0.0],
            active: vec![false],
        },
        cents: vec![0.0],
        slice_cents: vec![0.0],
        slice_quality: vec![0.0],
        slice_envelope: vec![0.0],
        separations: vec![],
    };
    let note = Note {
        start: 0,
        len: 64,
        separation: None,
        silent: false,
        pitch_center: Some(6900.0),
        quick_pitch_center: Some(6900.0),
        anchor: 0,
        release: 64,
        pitch_onset: 0,
        attack: None,
        approach: None,
        split: Split::default(),
        post: PostInfo { sibilance: Sibilance::None, sibilants_kept: false, suggested_head_end: None },
    };
    let context = MusicalContext { tuning_anchor: 6000.0, tempo: None, key: None };
    Analysis { detection: Detection { audio, engine, notes: vec![note] }, context }
}

fn probe_meta(key: &CacheKey) -> EntryMeta {
    EntryMeta {
        key: key.key.clone(),
        audio_sha256: key.audio_sha256.clone(),
        source_path: "x".into(),
        notebend_version: "t".into(),
        cache_format: super::CACHE_FORMAT,
        created_unix: 0,
        detect_s: 0.0,
    }
}

/// The entry for `key`, the probe entry detected and stored on a miss.
fn get_probe(cache: &Cache, key: &CacheKey) -> crate::Result<(Analysis, CacheStatus)> {
    cache.get_or_create(key, Path::new("x"), || Ok(probe_entry(key)), || {})
}

/// Creates the directory `dir`, last modified `age` ago.
fn dir_of_age(dir: &Path, age: Duration) {
    std::fs::create_dir_all(dir).unwrap();
    let then = std::time::SystemTime::now() - age;
    let times = std::fs::FileTimes::new().set_accessed(then).set_modified(then);
    open_dir(dir).set_times(times).unwrap();
}

/// `dir`, opened so that its times can be set. Windows opens a directory only with backup
/// semantics, and setting times needs the right to write attributes.
fn open_dir(dir: &Path) -> std::fs::File {
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_WRITE_ATTRIBUTES: u32 = 0x0100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        std::fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(dir)
            .unwrap()
    }
    #[cfg(not(windows))]
    {
        std::fs::File::open(dir).unwrap()
    }
}

#[test]
fn parallel_threads_detect_exactly_once() {
    let dir = ScratchDir::new("threads");
    let cache = Cache::new(dir.join("cache"));
    let key = CacheKey::for_bytes(b"thread test audio");
    let count = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let (cache, key, count) = (cache.clone(), key.clone(), count.clone());
            std::thread::spawn(move || {
                let (e, status) = cache
                    .get_or_create(
                        &key,
                        Path::new("x"),
                        || {
                            count.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(200));
                            Ok(probe_entry(&key))
                        },
                        || {},
                    )
                    .unwrap();
                (e, status)
            })
        })
        .collect();
    let res: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(count.load(Ordering::SeqCst), 1);
    assert!(res.iter().all(|(e, _)| *e == res[0].0));
    assert_eq!(res.iter().filter(|(_, s)| *s == CacheStatus::Miss).count(), 1);
    let (_, s) = cache.get_or_create(&key, Path::new("x"), || panic!("no detection on a hit"), || {}).unwrap();
    assert_eq!(s, CacheStatus::Hit);
}

#[test]
fn publish_race_keeps_the_first_entry() {
    let dir = ScratchDir::new("race");
    let cache = Cache::new(dir.to_path_buf());
    let key = CacheKey::for_bytes(b"race");
    let other = CacheKey::for_bytes(b"other");
    let meta = probe_meta(&key);
    let first = cache.publish(&key, probe_entry(&key), &meta).unwrap();
    let second = cache.publish(&key, probe_entry(&other), &meta).unwrap();
    assert_eq!(first, second, "the loser must adopt the published entry");
    assert_eq!(cache.read(&key).unwrap().unwrap(), probe_entry(&key));
}

#[test]
fn lock_timeout_is_reported() {
    let dir = ScratchDir::new("timeout");
    let cache = Cache::new(dir.to_path_buf()).with_lock_timeout(Duration::from_millis(150));
    let key = CacheKey::for_bytes(b"timeout");
    let held = cache.lock(&key.key, &mut || {}).unwrap();
    let mut waited = false;
    let r = cache.get_or_create(&key, Path::new("x"), || Ok(probe_entry(&key)), || waited = true);
    assert!(waited);
    assert!(matches!(r, Err(Error::LockTimeout { .. })), "expected a lock timeout");
    drop(held);
    assert!(get_probe(&cache, &key).is_ok());
}

#[test]
fn stale_tmp_dirs_are_removed_and_clear_works() {
    let dir = ScratchDir::new("housekeeping");
    let cache = Cache::new(dir.to_path_buf());
    let stale = dir.join("abc-f1-v0.tmp-1-1");
    let fresh = dir.join("abc-f1-v0.tmp-2-2");
    dir_of_age(&stale, Duration::from_secs(7200));
    dir_of_age(&fresh, Duration::ZERO);
    let key = CacheKey::for_bytes(b"hk");
    get_probe(&cache, &key).unwrap();
    assert!(!stale.exists(), "stale tmp dir must be removed");
    assert!(fresh.exists(), "a recent tmp dir may belong to a live writer");
    assert!(cache.is_ready(&key));
    assert!(cache.clear_entry(&key).unwrap());
    assert!(!cache.is_ready(&key));
    get_probe(&cache, &key).unwrap();
    let stale_trash = dir.join("abc-f1-v0.trash-1-1");
    dir_of_age(&stale_trash, Duration::from_secs(7200));
    assert_eq!(cache.clear_all().unwrap(), 1);
    assert!(!stale_trash.exists(), "clearing removes stale leftovers too");
    assert!(fresh.exists(), "and spares a recent one, like a detection");
}

#[test]
fn clearing_does_not_fail_a_writer_that_is_publishing() {
    let dir = ScratchDir::new("clear-while-publishing");
    let cache = Cache::new(dir.to_path_buf());
    let key = CacheKey::for_bytes(b"publishing");
    // Another process between writing and renaming its entry, as `publish` does.
    let tmp = dir.join(unique_name(&format!("{}.tmp", key.key)));
    Cache::write_entry_dir(&tmp, &key, &probe_entry(&key), &probe_meta(&key)).unwrap();
    assert_eq!(cache.clear_all().unwrap(), 0);
    std::fs::rename(&tmp, cache.entry_dir(&key)).expect("the writer's temporary directory is still there");
    assert_eq!(cache.read(&key).unwrap(), Some(probe_entry(&key)));
}

#[test]
fn file_system_failures_are_cache_errors_with_their_paths() {
    let dir = ScratchDir::new("fs-failures");
    let key = CacheKey::for_bytes(b"fs failure audio");
    // The cache root is a file, so nothing under it can be read or created.
    let root = dir.join("root-file");
    std::fs::write(&root, b"x").unwrap();
    let e = Cache::new(&root).get_or_create(&key, Path::new("a.wav"), || Ok(probe_entry(&key)), || {}).unwrap_err();
    assert!(matches!(&e, Error::Cache { path, .. } if path.starts_with(&root)), "{e}");
    let e = Cache::new(&root).clear_entry(&key).map(|_| ());
    assert!(e.is_ok(), "no entry to clear: {e:?}");
    // The entry file is a directory, so it cannot be read.
    let cache = Cache::new(dir.join("cache"));
    std::fs::create_dir_all(cache.entry_dir(&key).join(ENTRY_BIN)).unwrap();
    let e = cache.read(&key).unwrap_err();
    assert!(matches!(&e, Error::Cache { action: "read", .. }), "{e}");
    // Unlike a corrupt entry, an unreadable one is not replaced.
    let detect = || -> crate::Result<Analysis> { panic!("no detection after a read error") };
    let e2 = cache.get_or_create(&key, Path::new("a.wav"), detect, || {}).unwrap_err();
    assert!(matches!(&e2, Error::Cache { action: "read", .. }), "{e2}");
    assert!(
        e.to_string().starts_with(&format!("cache: cannot read {}", cache.entry_dir(&key).join(ENTRY_BIN).display()))
    );
}

static CORRUPT_NOTICES: AtomicUsize = AtomicUsize::new(0);

#[test]
fn corrupt_entries_are_detected_again_and_replaced() {
    use sha2::{Digest, Sha256};
    let dir = ScratchDir::new("corrupt");
    let cache = Cache::new(dir.to_path_buf()).with_corrupt_entry_notice(|e| {
        assert!(matches!(e, Error::CorruptEntry { .. }), "{e}");
        CORRUPT_NOTICES.fetch_add(1, Ordering::SeqCst);
    });
    let key = CacheKey::for_bytes(b"corrupt");
    let good = super::encode_entry(&probe_entry(&key)).unwrap();
    // Magic and cache format; the length and checksum follow.
    let header = 15 + 4;
    let undecodable = {
        let payload = [0xFFu8; 7];
        let mut b = good[..header].to_vec();
        b.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        b.extend_from_slice(&Sha256::digest(payload));
        b.extend_from_slice(&payload);
        b
    };
    let mut old_format = good.clone();
    old_format[15] = old_format[15].wrapping_sub(1);
    let corruptions: [(&str, Vec<u8>); 4] = [
        ("garbage", b"not an entry".to_vec()),
        ("truncated", good[..good.len() / 2].to_vec()),
        ("old format", old_format),
        ("undecodable payload", undecodable),
    ];
    let detections = AtomicUsize::new(0);
    let detect = || {
        detections.fetch_add(1, Ordering::SeqCst);
        Ok(probe_entry(&key))
    };
    cache.get_or_create(&key, Path::new("x"), detect, || {}).unwrap();
    for (n, (what, bytes)) in corruptions.into_iter().enumerate() {
        std::fs::write(cache.entry_dir(&key).join(ENTRY_BIN), &bytes).unwrap();
        assert!(matches!(cache.read(&key), Err(Error::CorruptEntry { .. })), "{what}: read reports it");
        let (entry, status) = cache.get_or_create(&key, Path::new("x"), detect, || {}).unwrap();
        assert_eq!((entry, status), (probe_entry(&key), CacheStatus::Miss), "{what}");
        assert_eq!(detections.load(Ordering::SeqCst), n + 2, "{what}: detected again");
        assert_eq!(CORRUPT_NOTICES.load(Ordering::SeqCst), n + 1, "{what}: told once");
        assert_eq!(cache.read(&key).unwrap(), Some(probe_entry(&key)), "{what}: replaced");
    }
    let (_, status) = cache.get_or_create(&key, Path::new("x"), || panic!("no detection on a hit"), || {}).unwrap();
    assert_eq!(status, CacheStatus::Hit);
}

#[test]
fn clearing_removes_the_lock_files_no_process_has_open() {
    let dir = ScratchDir::new("lock-files");
    let cache = Cache::new(dir.to_path_buf());
    let keys = [&b"a"[..], b"b", b"c"].map(CacheKey::for_bytes);
    for key in &keys[..2] {
        get_probe(&cache, key).unwrap();
    }
    let failed = cache.get_or_create(&keys[2], Path::new("x"), || Err(Error::input("no audio")), || {});
    assert!(failed.is_err());
    let locked = |key: &CacheKey| cache.lock_path(&key.key).exists();
    assert!(keys.iter().all(locked));
    assert!(cache.clear_entry(&keys[0]).unwrap());
    assert!(!locked(&keys[0]), "clearing an entry removes its lock file");
    // While a key lock is held, lock files stay.
    let held = cache.lock(&keys[2].key, &mut || {}).unwrap();
    assert_eq!(cache.clear_all().unwrap(), 1);
    assert!(locked(&keys[1]) && locked(&keys[2]), "lock files stay while one is in use");
    drop(held);
    assert_eq!(cache.clear_all().unwrap(), 0);
    assert!(!locked(&keys[1]) && !locked(&keys[2]), "clearing removes every key's lock file");
    let (_, status) = get_probe(&cache, &keys[1]).unwrap();
    assert_eq!(status, CacheStatus::Miss);
}
