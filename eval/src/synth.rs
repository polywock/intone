//! Synthetic ground truth for tests: a build's detection and renders of the
//! [`notebend_testkit::synth`] scenarios, scored against their exact truth, so tests can hold
//! them to absolute accuracy floors.
//!
//! The scenarios are written as 32-bit float WAVE and run through the binary's command line.

use crate::audio_cmp::{self, Null};
use crate::intent::{self, Analysis};
use crate::notes::Detection;
use crate::run::{self, InputRec, InputRun, Layout};
use crate::thresholds::Thresholds;
use crate::truth::{self, TruthScore};
use notebend_testkit::{fsx, synth, wav};
use std::collections::BTreeMap;
use std::path::Path;

pub use crate::intent::{Applied, Change, IntentMetric, IntentScore};
pub use crate::run::MatrixCase;

/// The identity render against its input (same rate and channels): how far resynthesis alone
/// moves the audio.
#[derive(Clone, Copy, Debug)]
pub struct IdentityCmp {
    /// Output against the input.
    pub null: Null,
    /// Mean band-level log-spectral distance, dB.
    pub lsd_db_mean: f64,
    /// Median |f0 difference|, cents.
    pub f0_cents_p50: f64,
    /// |Integrated loudness difference|, LU.
    pub loudness_diff_lu: f64,
}

/// The scores of one scenario.
#[derive(Clone, Debug, Default)]
pub struct ScenarioResult {
    /// Scenario name.
    pub scenario: String,
    /// Exit status of `notes`; `None` if it did not exit.
    pub notes_exit: Option<i32>,
    /// True note count.
    pub true_notes: usize,
    /// Sung notes found.
    pub found_notes: usize,
    /// Note F-measure (onset and pitch within the thresholds' tolerances).
    pub f_measure: f64,
    /// Onset-only F-measure.
    pub onset_f_measure: f64,
    /// |Onset error| of each matched note, ms.
    pub onset_errors_ms: Vec<f64>,
    /// |Pitch error| of each matched note, cents.
    pub pitch_errors_cents: Vec<f64>,
    /// |Tuning error|, cents.
    pub tuning_error_cents: Option<f64>,
    /// True tempo, BPM, if any.
    pub true_bpm: Option<f64>,
    /// Detected BPM / true BPM.
    pub bpm_ratio: Option<f64>,
    /// True key, if any.
    pub true_key: Option<String>,
    /// The detected key equals the true one.
    pub key_correct: Option<bool>,
    /// Exit status of each render case; `None` if it did not exit.
    pub render_exits: BTreeMap<MatrixCase, Option<i32>>,
    /// Intent check of each render case (shift and preserve checks also measure the `Truth*`
    /// metrics).
    pub intents: BTreeMap<MatrixCase, IntentScore>,
    /// The identity render against the input, when their formats match.
    pub identity: Option<IdentityCmp>,
}

/// The names of every synthetic scenario.
#[must_use]
pub fn scenario_names() -> Vec<&'static str> {
    synth::scenarios().iter().map(|s| s.name).collect()
}

/// Runs `bin` on `scenarios` (all when empty) with `cases` in `work`, scoring each against its
/// truth.
///
/// # Errors
/// When the thresholds can't be read, a scenario is unknown, `work` can't be written, or a run or
/// its scoring fails.
///
/// # Panics
/// When the run record lacks an input it was given.
pub fn score(bin: &Path, work: &Path, scenarios: &[&str], cases: &[MatrixCase]) -> Result<Vec<ScenarioResult>, String> {
    let th = Thresholds::committed()?;
    let jobs = run::available_jobs();
    let all = synth::scenarios();
    let picked: Vec<&synth::Scenario> =
        all.iter().filter(|s| scenarios.is_empty() || scenarios.contains(&s.name)).collect();
    if !scenarios.is_empty() && picked.len() != scenarios.len() {
        return Err(format!("unknown scenario among {scenarios:?}"));
    }
    let matrix: Vec<run::Case> = cases.iter().map(|c| c.case()).collect();
    let l = Layout::new(work);
    let dir = l.synth_dir();
    fsx::create_dir_all(&dir)?;
    let rendered: Vec<(InputRec, synth::Synth)> =
        run::par_map(&picked, jobs, |sc| run::write_synth_input(&dir, sc)).into_iter().collect::<Result<_, _>>()?;
    let inputs: Vec<InputRec> = rendered.iter().map(|r| r.0.clone()).collect();
    let rec = run::execute(bin, work, &inputs, &matrix, jobs)?;
    let results = run::par_map(&rendered, jobs, |(inp, s)| {
        let ir = rec.inputs.iter().find(|r| r.input.id == inp.id).expect("every input ran");
        score_scenario(ir, &l, cases, s, &th)
    });
    let _ = std::fs::remove_dir_all(l.cache());
    results.into_iter().collect()
}

/// Scores run `ir` (in `l`) of synthetic scenario `rendered`.
fn score_scenario(
    ir: &InputRun,
    l: &Layout,
    cases: &[MatrixCase],
    rendered: &synth::Synth,
    th: &Thresholds,
) -> Result<ScenarioResult, String> {
    let id = &ir.input.id;
    let synth::Synth { audio, truth } = rendered;
    let unscored = ScenarioResult {
        scenario: truth.scenario.clone(),
        notes_exit: ir.notes.exit,
        true_bpm: truth.bpm,
        true_key: truth.key.clone(),
        render_exits: cases.iter().filter_map(|&c| Some((c, ir.renders.get(c.name())?.outcome.exit))).collect(),
        ..ScenarioResult::default()
    };
    if !ir.notes.succeeded() {
        return Ok(unscored);
    }
    let det = Detection::parse(&fsx::read_json(&l.notes(id))?)?;
    let TruthScore {
        n_truth,
        n_detected,
        f_measure,
        onset_f_measure,
        onset_errors,
        pitch_errors,
        tuning_error_cents,
        bpm_ratio,
        key_correct,
        ..
    } = truth::score(truth, &det, th.onset_tolerance_ms, th.pitch_tolerance_cents);
    let mut out = ScenarioResult {
        true_notes: n_truth,
        found_notes: n_detected,
        f_measure,
        onset_f_measure,
        onset_errors_ms: onset_errors,
        pitch_errors_cents: pitch_errors,
        tuning_error_cents: Some(tuning_error_cents),
        bpm_ratio,
        key_correct,
        ..unscored
    };
    let input_analysis = Analysis::of(audio);
    let mut analyses: BTreeMap<MatrixCase, (wav::Audio, Analysis)> = BTreeMap::new();
    for &c in cases {
        if ir.renders.get(c.name()).is_some_and(|r| r.outcome.succeeded()) {
            let a = wav::read(&l.render_wav(id, c.name()))?;
            let an = Analysis::of(&a);
            analyses.insert(c, (a, an));
        }
    }
    let identity = analyses.get(&MatrixCase::Identity);
    for (&c, (_, a)) in &analyses {
        let base = if c == MatrixCase::Identity { Some(&input_analysis) } else { identity.map(|x| &x.1) };
        let Some(base) = base else { continue };
        out.intents.insert(c, intent::score(c.intent(), base, a, &det, Some(truth), th));
    }
    if let Some((a, an)) = identity
        && a.sr == audio.sr
        && a.channels == audio.channels
    {
        let m = audio_cmp::compare(audio, a, &input_analysis.yin, &an.yin, None)?;
        out.identity = Some(IdentityCmp {
            null: audio_cmp::null(audio, a)?,
            lsd_db_mean: m.lsd_db_mean,
            f0_cents_p50: m.f0_cents.p50,
            loudness_diff_lu: m.loudness_diff_lu,
        });
    }
    Ok(out)
}
