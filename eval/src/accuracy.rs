//! Accuracy measures for Notebend's accuracy floors (`tests/`): the headline scores of
//! `tempo-truth`, `onset-truth`, `notes-consistency`, `tempo-consistency` and `singing-truth`.
//!
//! The held-out sets are not offered: a test running them on every build would make them
//! development sets.

use crate::cmd::{notes_consistency, onset_truth, singing_truth, tempo_consistency, tempo_truth};
use crate::run::{self, InputRec};
use crate::tempo::Build;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub use crate::cmd::onset_truth::{OnsetSummary, TRUTH_KEYS, TierScores};

/// Headline tempo-truth scores of a build (`tempo-truth`'s pooled row). A failed run or a run
/// with no tempo counts as zero, except in the offsets.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoTruthScores {
    /// Scenarios scored.
    pub scenarios: usize,
    /// Runs that failed.
    pub failed: usize,
    /// Share with every section's tempo within 4 % of the truth, or of 2, 3, 1/2 or 1/3 times it.
    pub tempo: f64,
    /// Mean beat F-measure.
    pub beat_f: f64,
    /// Share whose beats are right (beat F from 0.9).
    pub beats_right: f64,
    /// Share whose beats and bar lines are right.
    pub downbeats_right: f64,
    /// Median found-minus-true beat offset, ms (`None` without a found beat).
    pub offset_median_ms: Option<f64>,
    /// 95th percentile of the offsets' size, ms.
    pub offset_p95_ms: Option<f64>,
}

/// A build on the tempo-truth **dev** set.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoTruthDev {
    /// Set matches its frozen digest, so scores compare with recorded ones.
    pub frozen: bool,
    /// Over all its scenarios.
    pub all: TempoTruthScores,
    /// By scenario kind.
    pub by_kind: BTreeMap<String, TempoTruthScores>,
}

/// Scores `bin` on the tempo-truth dev set; audio and notes go under `out`.
///
/// # Errors
/// When `bin` can't be read, or the set can't be rendered or scored.
pub fn tempo_truth_dev(bin: &Path, out: &Path) -> Result<TempoTruthDev, String> {
    tempo_truth::dev_scores(&build(bin)?, out, run::available_jobs())
}

/// Committed onset truth file, and the directory its files are relative to (`testdata/`).
#[must_use]
pub fn committed_onset_truth() -> (PathBuf, PathBuf) {
    let td = notebend_testkit::testdata();
    (td.join("cases/onset_truth.json"), td)
}

/// Local onset truth file, and its directory `corpus/` (the audio is gitignored).
#[must_use]
pub fn local_onset_truth() -> (PathBuf, PathBuf) {
    let corpus = crate::workspace().join("corpus");
    (corpus.join("onset_truth.json"), corpus)
}

/// A build's note onsets against timed speech.
#[derive(Clone, Debug, PartialEq)]
pub struct OnsetTruth {
    /// Clips in the truth file.
    pub clips: usize,
    /// Copies scored: one per clip and rate.
    pub files: usize,
    /// By truth definition ([`TRUTH_KEYS`]).
    pub by_truth: BTreeMap<String, TierScores>,
}

/// Scores `bin`'s onsets on `truth` (files relative to `root`) at `rates`, under `keys`
/// ([`TRUTH_KEYS`]); notes go under `out`.
///
/// # Errors
/// When `bin` or `truth` can't be read, a key is unknown, or a run fails.
pub fn onset_truth(
    bin: &Path,
    truth: &Path,
    root: &Path,
    rates: &[&str],
    keys: &[&str],
    out: &Path,
) -> Result<OnsetTruth, String> {
    onset_truth::scores(&build(bin)?, truth, root, rates, keys, out, run::available_jobs())
}

/// The note consistency scores of one variation, or their mean or spread over several.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NotesScores {
    /// F-measure of note starts at ±12 ms.
    pub start_f_12: f64,
    /// At ±50 ms.
    pub start_f_50: f64,
    /// F-measure of note ends at ±50 ms.
    pub end_f_50: f64,
    /// Median |Δ pitch| of paired notes, cents.
    pub pitch_p50: f64,
    /// 95th percentile, cents.
    pub pitch_p95: f64,
    /// Share of pairs more than 50 cents apart.
    pub pitch_apart: f64,
    /// Share an octave apart.
    pub pitch_octave: f64,
    /// Share of inputs with the same note count.
    pub count_kept: f64,
    /// Share of inputs with the key kept.
    pub key_kept: f64,
    /// Share of inputs with the tempo kept.
    pub tempo_kept: f64,
    /// Inputs checked.
    pub checked: f64,
    /// Inputs with no sounded note in either detection.
    pub no_notes: f64,
}

/// The mean of the variations of one kind, and their spread.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KindScores {
    /// How many variations.
    pub variations: usize,
    /// Mean of the scores.
    pub mean: NotesScores,
    /// Standard deviation of the scores.
    pub sd: NotesScores,
}

/// A build's notes under variations of its inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct NotesConsistency {
    /// By variation.
    pub variations: BTreeMap<String, NotesScores>,
    /// By kind.
    pub kinds: BTreeMap<String, KindScores>,
}

/// Inputs of `cases.json` named `names`.
fn case_inputs(names: &[&str]) -> Result<Vec<InputRec>, String> {
    let all = run::case_inputs()?;
    names
        .iter()
        .map(|n| all.iter().find(|i| i.name() == *n).cloned().ok_or_else(|| format!("no test input {n}")))
        .collect()
}

/// Checks `bin`'s notes on `inputs` (names in `cases.json`) under a speed change and each of
/// `shifts`, `noise_leads` and `trims` (s).
///
/// # Errors
/// When an input is not in `cases.json`, `bin` can't be read, a variation is invalid, or a run
/// fails.
pub fn notes_consistency(
    bin: &Path,
    inputs: &[&str],
    shifts: &[f64],
    noise_leads: &[f64],
    trims: &[f64],
    out: &Path,
) -> Result<NotesConsistency, String> {
    let inputs = case_inputs(inputs)?;
    notes_consistency::scores(build(bin)?, &inputs, shifts, noise_leads, trims, out, run::available_jobs())
}

/// Tempo consistency of one variation; shares are over inputs with a tempo in either detection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TempoScores {
    /// Inputs with a tempo in either detection (or a failed run).
    pub checked: usize,
    /// Inputs without a tempo in both detections.
    pub no_tempo: usize,
    /// Checked inputs whose detections cannot be compared.
    pub failed: usize,
    /// The share whose tempo follows (within 4 %).
    pub tempo_kept: f64,
    /// The share whose tempo follows up to a factor of 2 or 3.
    pub tempo_kept_up_to_factor: f64,
    /// The mean beat F-measure at ±70 ms.
    pub mean_beat_f: f64,
    /// The share whose beats follow (beat F from 0.9).
    pub beats_kept: f64,
}

/// A build's tempo map under variations of its inputs.
#[derive(Clone, Debug, PartialEq)]
pub struct TempoConsistency {
    /// Speed variation; absent if no input's rate has a counterpart.
    pub speed: Option<TempoScores>,
    /// Each shift, by name, in the given order.
    pub shifts: Vec<(String, TempoScores)>,
}

/// Checks `bin`'s tempo maps on `inputs` (names in `cases.json`) under a speed change and `shifts`
/// (s).
///
/// # Errors
/// When an input is not in `cases.json`, `bin` can't be read, a shift is invalid, or a run fails.
pub fn tempo_consistency(bin: &Path, inputs: &[&str], shifts: &[f64], out: &Path) -> Result<TempoConsistency, String> {
    let inputs = case_inputs(inputs)?;
    tempo_consistency::scores(build(bin)?, &inputs, shifts, out, run::available_jobs())
}

/// A development set of hand-annotated singing (CSD English is held out).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SingingDevSet {
    /// Molina et al., ISMIR 2014.
    Molina,
    /// Children's Song Dataset, Korean songs.
    CsdKorean,
}

impl SingingDevSet {
    /// The set's name, as `singing-truth --set` takes it.
    #[must_use]
    pub fn name(self) -> &'static str {
        self.set().name()
    }

    /// Default directory, under `corpus/audio/singing-truth/`.
    #[must_use]
    pub fn default_dir(self) -> PathBuf {
        crate::workspace().join(self.set().default_dir())
    }

    fn set(self) -> singing_truth::SingingSet {
        match self {
            SingingDevSet::Molina => singing_truth::SingingSet::Molina,
            SingingDevSet::CsdKorean => singing_truth::SingingSet::CsdKo,
        }
    }
}

/// Notes against hand-annotated singing (`voiced` convention), pooled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingingScores {
    /// Recordings scored.
    pub recordings: usize,
    /// Runs that failed.
    pub failed: usize,
    /// Annotated notes.
    pub n_ref: usize,
    /// Transcribed notes.
    pub n_est: usize,
    /// F-measure of onset, pitch and offset (50 ms).
    pub conpoff: f64,
    /// F-measure of onset and pitch (50 ms).
    pub conp: f64,
    /// F-measure of onset (50 ms).
    pub con: f64,
    /// Share of annotated notes merged.
    pub merged: f64,
    /// Share of annotated notes split.
    pub split: f64,
    /// Share of transcribed notes spurious.
    pub spurious: f64,
    /// Octave errors among onset-matched notes.
    pub octave_errors: usize,
    /// Share of those notes.
    pub octave_share: f64,
}

/// Scores `bin` on `set` in `data` (see [`SingingDevSet::default_dir`]); notes go under `out`.
///
/// # Errors
/// When `bin` or the set can't be read, or a run fails.
pub fn singing_truth_dev(bin: &Path, set: SingingDevSet, data: &Path, out: &Path) -> Result<SingingScores, String> {
    singing_truth::dev_scores(&build(bin)?, set.set(), data, out, run::available_jobs())
}

fn build(bin: &Path) -> Result<Build, String> {
    Ok(Build::all(&[bin.to_path_buf()])?.remove(0))
}
