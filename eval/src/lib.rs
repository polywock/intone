//! `notebend-eval`: the evaluation harness, as a binary and a library. It drives two Notebend
//! builds through their command lines, so a reference and a candidate are treated alike.
//!
//! * **Agreement with the reference**: detection, context and rendered audio, against per-metric
//!   thresholds (`eval/thresholds.toml`).
//! * **Correctness**: detection against the exact ground truth of synthetic singing, and each
//!   render against its intent (a `--pitch 3` render must be 300 cents higher, by YIN).
//!
//! ```text
//! notebend-eval reference --bin <reference-binary> --out <dir>
//! notebend-eval compare --reference <dir> --candidate-bin <binary> --out <dir> [--thresholds FILE]
//!     [--noise-floor FILE | --strict]
//! notebend-eval truth --bin <binary> --out <dir> [--reference <dir>]
//! notebend-eval noise-floor --bin <reference-binary> --reference <dir> --out <dir> [--seeds N]
//! notebend-eval tempo-truth --bin <binary> [--bin <binary> ...] --out <dir> [--set dev|holdout]
//! notebend-eval tempo-consistency --bin <binary> [--bin <binary> ...] --reference <dir> --out <dir>
//! notebend-eval notes-consistency --bin <binary> [--bin <binary> ...] --reference <dir> --out <dir>
//! notebend-eval singing-truth [--bin <binary> ...] [--baselines] --out <dir> [--set molina] [--data <dir>]
//! notebend-eval onset-truth --bin <binary> [--bin <binary> ...] --out <dir> [--truth FILE] [--root DIR]
//! notebend-eval golden [--bin <reference-binary> | --reference <dir>] [--out <dir>]
//! notebend-eval golden-compare --candidate-bin <binary> --out <dir> [--strict]
//! ```
//!
//! Exit status: 0 when every check passes, 1 when a threshold fails, 2 on a usage or I/O error.
//!
//! As a library it also serves Notebend's tests: [`golden`], [`synth`], the null test ([`null`],
//! [`NullLimits`]), the committed [`NoiseFloor`], and the [`accuracy`] measures.

/// `Display` and `FromStr` of fieldless enums, by the names serde gives their variants.
macro_rules! named_by_serde {
    ($($name:ty),+) => {$(
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                serde::Serialize::serialize(self, f)
            }
        }

        impl std::str::FromStr for $name {
            type Err = String;

            fn from_str(s: &str) -> Result<Self, String> {
                let name = serde::de::value::StrDeserializer::<serde::de::value::Error>::new(s);
                serde::Deserialize::deserialize(name).map_err(|e| e.to_string())
            }
        }
    )+};
}
use named_by_serde;

pub mod accuracy;
mod audio_cmp;
mod check;
mod cli;
mod cmd;
mod compare;
mod detect_cmp;
pub mod golden;
mod intent;
mod loudness;
mod noise_floor;
mod notes;
mod pair;
mod report;
mod run;
mod stats;
pub mod synth;
mod tempo;
mod thresholds;
mod truth;

pub use audio_cmp::{Null, null};
pub use noise_floor::NoiseFloor;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
pub use thresholds::NullLimits;

/// The workspace root (this crate lives in `<workspace>/eval`).
fn workspace() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("eval lives inside the workspace").to_path_buf()
}

/// The file name of `p`, as the records name a binary.
fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The `notebend-eval` command line; returns its exit status.
pub fn cli_main() -> ExitCode {
    cli::main()
}
