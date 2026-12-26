//! Golden data: the reference's results on the test inputs (`testdata/cases/cases.json`), small
//! enough to commit, and the comparison of a build with them.
//!
//! Per test input, the golden data keeps the notes document, the outcome of every command, and per
//! render the loudness, the YIN f0 track, the band energies of every STFT frame
//! (`audio_cmp::BandFrames`) and the intent scores.
//!
//! [`compare`] runs a build on the test inputs and computes metrics from these measurements, with
//! the same code, thresholds and two-tier verdict. Not covered: the null residual of phase-locked
//! cases and the bin-level LSD diagnostic, which need the reference's samples. The identity render
//! needs none, so it is checked; the reference's own measurement of it is kept (`run::InputNull`).
//!
//! The render cases are the `compare` matrix plus every `cases.json` render case (`case.<name>`).
//! Inputs longer than [`MAX_MEASURED_S`] keep their detection only.
//!
//! **Precision.** Band energies in 1/32-dB steps (error at most 0.016 dB), f0 to 0.001 cent, frame
//! times to 10 µs; delta-coded varints.
//!
//! [`record`] writes the data from a reference binary (`--bin`, default `.reference/intone-v1`)
//! or a recorded reference run (`--reference`). The noise floor applies only when it was measured
//! on the same binary, as recorded in `reference.json`.
//!
//! ```text
//! notebend-eval golden                                   # the frozen reference, run now
//! notebend-eval golden --bin <reference-binary>          # another reference, run now
//! notebend-eval golden --reference corpus/reference      # a recorded reference run
//! ```

mod comparing;
mod measures;
mod recording;

pub use comparing::{Options, Verdict, compare};
pub use recording::record;

use crate::audio_cmp::Measured;
use crate::intent::IntentScore;
use crate::run::{Case, InputNull, Outcome, RenderOutcome};
use notebend_testkit::fsx;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The version of the golden data's layout.
const SCHEMA_VERSION: u32 = 1;

/// Inputs longer than this (seconds) keep their detection only, to bound the data's size and the
/// test's time.
pub const MAX_MEASURED_S: f64 = 60.0;

/// The prefix of the `cases.json` render cases' names.
const CASE_PREFIX: &str = "case.";

/// What a test-case argument path is written relative to (`testdata/`).
const TESTDATA: &str = "{testdata}";

/// The committed golden data: `testdata/golden/`.
#[must_use]
pub fn default_dir() -> PathBuf {
    notebend_testkit::testdata().join("golden")
}

/// The default reference build: `<workspace>/.reference/intone-v1`.
///
/// # Panics
/// When `testdata/` has no parent directory.
#[must_use]
pub fn default_reference() -> PathBuf {
    notebend_testkit::testdata().parent().expect("testdata lives in the workspace").join(".reference/intone-v1")
}

/// One render of the reference, as recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct RenderRec {
    #[serde(flatten)]
    outcome: RenderOutcome,
    /// Integrated loudness, LUFS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lufs: Option<f64>,
    /// Its measurements are in the input's measures file.
    #[serde(default)]
    measured: bool,
    /// The reference's intent score of this render.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    intent: Option<IntentScore>,
}

/// One test input of the reference, as recorded.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct RecordedInput {
    /// The input's name in `cases.json`.
    name: String,
    /// The audio file's SHA-256.
    sha256: String,
    /// Sample rate, channels and length of a WAVE input.
    sr: Option<u32>,
    channels: Option<u16>,
    duration_s: Option<f64>,
    /// `notes` through the cache.
    notes: Outcome,
    /// `--no-cache` printed the same document.
    cache_consistent: Option<bool>,
    /// The `cases.json` render cases of the input (their paths relative to [`TESTDATA`]).
    cases: Vec<Case>,
    /// Every render, by case name.
    renders: BTreeMap<String, RenderRec>,
    /// The identity render against the input (absent if the reference run has none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    input_null: Option<InputNull>,
}

/// `testdata/golden/reference.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct GoldenRecord {
    schema_version: u32,
    about: String,
    /// The reference binary's file name, SHA-256 and `--version`.
    binary: String,
    binary_sha256: String,
    version: String,
    /// The render matrix of `compare`.
    matrix: Vec<Case>,
    inputs: Vec<RecordedInput>,
}

/// One golden render, decoded.
#[derive(Clone, Debug)]
pub(crate) struct GoldenRender {
    /// Its measurements.
    pub(crate) measured: Measured,
    /// The reference's intent score.
    pub(crate) intent: Option<IntentScore>,
}

/// The golden data of one input, decoded, as [`crate::compare::compare_input`] reads it.
#[derive(Clone, Debug, Default)]
pub(crate) struct GoldenInput {
    /// The notes document.
    pub(crate) notes: Option<serde_json::Value>,
    /// The measured renders, by case name.
    pub(crate) renders: BTreeMap<String, GoldenRender>,
}

/// `c` with its [`TESTDATA`] paths spelled out, ready to render.
fn resolved(c: &Case) -> Case {
    let td = notebend_testkit::testdata();
    let args = c
        .args
        .iter()
        .map(|a| match a.strip_prefix(TESTDATA) {
            Some(rest) => td.join(rest.trim_start_matches('/')).display().to_string(),
            None => a.clone(),
        })
        .collect();
    Case { args, ..c.clone() }
}

/// The golden data in `dir`, decoded, with the reference's run record.
fn read(dir: &Path) -> Result<(GoldenRecord, BTreeMap<String, GoldenInput>), String> {
    let rp = dir.join("reference.json");
    let g: GoldenRecord = fsx::read_json(&rp)?;
    if g.schema_version != SCHEMA_VERSION {
        return Err(format!("{}: schema_version {} (expected {SCHEMA_VERSION})", rp.display(), g.schema_version));
    }
    let mut out = BTreeMap::new();
    for i in &g.inputs {
        let notes = i
            .notes
            .succeeded()
            .then(|| fsx::read_json(&dir.join("notes").join(format!("{}.json", i.name))))
            .transpose()?;
        let mp = dir.join("measures").join(format!("{}.bin", i.name));
        let mut measured = if i.renders.values().any(|r| r.measured) {
            measures::decode(&fsx::read(&mp)?).map_err(fsx::at(&mp))?
        } else {
            BTreeMap::new()
        };
        let mut renders = BTreeMap::new();
        for (name, r) in i.renders.iter().filter(|(_, r)| r.measured) {
            let mut m = measured.remove(name).ok_or_else(|| format!("{}: no measurements of {name}", mp.display()))?;
            m.lufs = r.lufs;
            renders.insert(name.clone(), GoldenRender { measured: m, intent: r.intent.clone() });
        }
        out.insert(i.name.clone(), GoldenInput { notes, renders });
    }
    Ok((g, out))
}
