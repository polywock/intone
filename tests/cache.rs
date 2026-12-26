//! Several processes share one cache: a file is detected exactly once, every process gets the same
//! entry, and no temporary directory is left behind.
//!
//! The processes are this test binary again, running only [`child_process`], which looks the file
//! up through [`Cache::get_or_create`] with a slow, logging detection.

use notebend::cache::{Cache, CacheKey, CacheStatus};
use notebend_testkit::cases::{audio_path, input};
use notebend_testkit::{ScratchDir, sha256_hex};
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

/// Set (to the cache directory) in the environment of a child process.
const CHILD_CACHE_DIR: &str = "NOTEBEND_TEST_CHILD_CACHE_DIR";
/// The input file the child looks up.
const CHILD_AUDIO: &str = "NOTEBEND_TEST_CHILD_AUDIO";
/// The file the child's detection appends a line to.
const CHILD_LOG: &str = "NOTEBEND_TEST_CHILD_LOG";
/// How long the child's detection sleeps, so that the others find it running.
const DETECT_DELAY: Duration = Duration::from_millis(400);
/// Starts the line a child reports its result on: `<prefix> <cache status> <entry SHA-256>`.
const REPORT: &str = "cache-child-result:";

/// Child-process half of [`parallel_processes_detect_exactly_once`]; does nothing unless started as
/// a child.
#[test]
fn child_process() {
    let Some(cache_dir) = std::env::var_os(CHILD_CACHE_DIR) else { return };
    let var = |name: &str| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} not set")));
    let (audio, log) = (var(CHILD_AUDIO), var(CHILD_LOG));
    let key = CacheKey::for_file(&audio).unwrap();
    let detect = || {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&log).expect("open the detect log");
        writeln!(f, "detect pid={}", std::process::id()).expect("write the detect log");
        std::thread::sleep(DETECT_DELAY);
        notebend::detect_file(&audio)
    };
    let (entry, status) = Cache::new(cache_dir).get_or_create(&key, &audio, detect, || {}).unwrap();
    let hash = sha256_hex(&bincode::serialize(&entry).unwrap());
    println!("{REPORT} {} {hash}", status.as_str());
}

#[test]
fn parallel_processes_detect_exactly_once() {
    let dir = ScratchDir::new("procs");
    let audio = audio_path(input("tone_a3_220hz"));
    let cache_dir = dir.join("cache");
    let log = dir.join("detect.log");
    let exe = std::env::current_exe().unwrap();
    let children: Vec<_> = (0..6)
        .map(|_| {
            Command::new(&exe)
                .args(["child_process", "--exact", "--nocapture", "--test-threads", "1"])
                .env(CHILD_CACHE_DIR, &cache_dir)
                .env(CHILD_AUDIO, audio)
                .env(CHILD_LOG, &log)
                .stdout(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let reports: Vec<(String, String)> = children
        .into_iter()
        .map(|c| {
            let o = c.wait_with_output().unwrap();
            let stdout = String::from_utf8_lossy(&o.stdout);
            assert!(o.status.success(), "child failed: {stdout}");
            let report = stdout.lines().find_map(|l| l.split_once(REPORT)).map(|(_, r)| r.trim().to_string());
            let report = report.unwrap_or_else(|| panic!("the child did not run: {stdout}"));
            let (status, hash) = report.split_once(' ').unwrap();
            (status.to_string(), hash.to_string())
        })
        .collect();
    let detections = std::fs::read_to_string(&log).unwrap().lines().count();
    assert_eq!(detections, 1, "detection must run exactly once");
    assert!(reports.iter().all(|(_, d)| *d == reports[0].1), "all processes must see the same entry");
    let statuses: Vec<&str> = reports.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(statuses.iter().filter(|s| **s == CacheStatus::Miss.as_str()).count(), 1, "{statuses:?}");
    let names: Vec<String> =
        std::fs::read_dir(&cache_dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert!(names.iter().all(|n| !n.contains(".tmp-")), "{names:?}");
}
