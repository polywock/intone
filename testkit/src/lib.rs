//! Test helpers for Notebend's unit and integration tests, and the evaluation harness (`eval/`):
//! WAVE files ([`wav`]), FFT ([`fft`]), seeded generators ([`XorShift64`]), synthetic singing with
//! exact ground truth ([`synth`]), an independent YIN tracker ([`yin`]), percentiles ([`stats`]),
//! file helpers ([`fsx`]) and accuracy floors ([`floors`]). Test-only: the per-input test generator
//! ([`input_tests!`]), scratch directories ([`ScratchDir`]), test data ([`testdata`]) and
//! bit-exact comparisons ([`assert_f64_eq`]).
//!
//! Nothing here knows Notebend's types.

pub mod cases;
pub mod fft;
pub mod floors;
pub mod fsx;
pub mod rng;
pub mod stats;
pub mod synth;
pub mod tempo_truth;
pub mod wav;
pub mod yin;

pub use rng::XorShift64;

use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// The workspace's `testdata/` directory.
///
/// # Panics
/// When the crate's directory has no parent.
#[must_use]
pub fn testdata() -> PathBuf {
    // This crate lives in `<workspace>/testkit`.
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("testkit lives inside the workspace");
    workspace.join("testdata")
}

/// `bytes` as lowercase hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::with_capacity(2 * bytes.len()), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// SHA-256 of `bytes`, as 64 lowercase hex digits.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// A value computed once per test process for each input, shared by all tests that ask for it.
/// Different inputs are computed in parallel.
pub struct OncePerInput<T: 'static> {
    slots: Mutex<BTreeMap<String, &'static OnceLock<T>>>,
}

impl<T: Send + Sync + 'static> OncePerInput<T> {
    /// An empty set of results, for a `static`.
    #[must_use]
    pub const fn new() -> Self {
        OncePerInput { slots: Mutex::new(BTreeMap::new()) }
    }

    /// The value for input `name`, computed by `init` on first use.
    pub fn get_or_init(&self, name: &str, init: impl FnOnce() -> T) -> &'static T {
        let slot = {
            let mut slots = self.slots.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // The slots live for the whole test process.
            let slot: &mut &'static OnceLock<T> =
                slots.entry(name.to_string()).or_insert_with(|| Box::leak(Box::default()));
            *slot
        };
        // Outside the lock, so that other inputs are computed in parallel.
        slot.get_or_init(init)
    }
}

impl<T: Send + Sync + 'static> Default for OncePerInput<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// One test per input of `cases.json`: `name_input` runs `$check("name")`. `slow` inputs are
/// `#[ignore]`d unless `--include-ignored`. One whose audio [isn't here](cases::is_absent) checks nothing.
#[macro_export]
macro_rules! input_tests {
    ($check:path; fast: $($fast:ident),* ; slow: $($slow:ident),* $(,)?) => {
        $(
            #[test]
            fn $fast() {
                let name = $crate::input_name(stringify!($fast));
                if $crate::cases::is_absent(name) {
                    return;
                }
                assert!($crate::cases::input(name).fast, "{name} is not a fast input");
                $check(name);
            }
        )*
        $(
            #[test]
            #[ignore = "slow input (run with --include-ignored)"]
            fn $slow() {
                let name = $crate::input_name(stringify!($slow));
                if $crate::cases::is_absent(name) {
                    return;
                }
                assert!(!$crate::cases::input(name).fast, "{name} is a fast input");
                $check(name);
            }
        )*
        /// The inputs these tests cover.
        const TESTED_INPUTS: &[&str] =
            &[$($crate::input_name(stringify!($fast)),)* $($crate::input_name(stringify!($slow)),)*];
    };
}

/// The input an [`input_tests!`] test checks: its name without the `_input` suffix.
#[doc(hidden)]
#[must_use]
pub const fn input_name(test: &'static str) -> &'static str {
    let (b, suffix) = (test.as_bytes(), b"_input".as_slice());
    assert!(b.len() > suffix.len(), "input tests are named <input>_input");
    let (name, tail) = b.split_at(b.len() - suffix.len());
    let mut i = 0;
    while i < suffix.len() {
        assert!(tail[i] == suffix[i], "input tests are named <input>_input");
        i += 1;
    }
    match std::str::from_utf8(name) {
        Ok(s) => s,
        Err(_) => panic!("input test names are UTF-8"),
    }
}

/// Fresh empty scratch directory (unique per process and thread).
fn scratch(tag: &str) -> PathBuf {
    let thread = format!("{:?}", std::thread::current().id()).replace(|c: char| !c.is_ascii_alphanumeric(), "");
    let d = std::env::temp_dir().join(format!("notebend-test-{tag}-{}-{thread}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Fresh empty scratch directory, removed on drop unless the thread is panicking (a failed test
/// keeps its files).
pub struct ScratchDir(PathBuf);

impl ScratchDir {
    /// Fresh empty directory named with `tag`.
    #[must_use]
    pub fn new(tag: &str) -> ScratchDir {
        ScratchDir(scratch(tag))
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for ScratchDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// The binary under test: `$NOTEBEND_CANDIDATE_BIN` if set, else `built`.
pub fn candidate_bin(built: &str) -> PathBuf {
    std::env::var_os("NOTEBEND_CANDIDATE_BIN").map_or_else(|| PathBuf::from(built), PathBuf::from)
}

/// `v` narrowed to `f32`.
#[must_use]
pub fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// The bits of one `f64`, with every NaN mapped to the same value.
fn bits_any_nan(x: f64) -> u64 {
    if x.is_nan() { u64::MAX } else { x.to_bits() }
}

/// Asserts `got` and `want` hold the same bits (any NaN matches any NaN), reporting the count and
/// first difference. For two code paths of one build; never for recorded values.
///
/// # Panics
/// When the lengths or any bits differ.
pub fn assert_f64_eq(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut differing = (0..got.len()).filter(|&i| bits_any_nan(got[i]) != bits_any_nan(want[i]));
    if let Some(i) = differing.next() {
        let n = 1 + differing.count();
        panic!("{what}: {n}/{} differ; first at {i}: got {:?} want {:?}", got.len(), got[i], want[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scratch_dir_is_removed_unless_its_test_fails() {
        let kept = std::thread::spawn(|| {
            let d = ScratchDir::new("kept");
            std::fs::write(d.join("x"), b"x").unwrap();
            let path = d.to_path_buf();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _d = d;
                panic!("a failing test");
            }));
            path
        })
        .join()
        .unwrap();
        assert!(kept.join("x").is_file(), "a failed test keeps its directory");
        let _ = std::fs::remove_dir_all(&kept);
        let d = ScratchDir::new("removed");
        let path = d.to_path_buf();
        assert!(path.is_dir());
        drop(d);
        assert!(!path.exists());
    }

    /// [`input_tests!`] with no fast inputs.
    mod slow_only {
        fn check(name: &str) {
            assert!(!name.is_empty());
        }
        crate::input_tests!(check; fast: ; slow: miguel_input);

        #[test]
        fn lists_its_inputs() {
            assert_eq!(TESTED_INPUTS, ["miguel"]);
        }
    }
}
