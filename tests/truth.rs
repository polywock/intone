//! Detection accuracy and render effects on the synthetic scenarios, held to absolute floors. The
//! scenarios run through the command line and are scored by `notebend_eval::synth`.
//!
//! Every floor is in [`floors`], beside the `reference-v1` score it was set from (note F 0.945,
//! keys 6/6 on the clear-key scenarios) and its margin. The identity render is held to
//! [`NullLimits`].
//!
//! `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.

use notebend_eval::synth::{Applied, Change, IntentMetric, MatrixCase, ScenarioResult, score};
use notebend_eval::{NoiseFloor, NullLimits};
use notebend_testkit::floors::Floors;
use notebend_testkit::stats::percentile;
use notebend_testkit::{ScratchDir, candidate_bin};

/// The floors, with the `reference-v1` scores they come from.
mod floors {
    /// Mean note F-measure (onset within 50 ms, pitch within 50 ct): 0.945; `truth` lets a
    /// candidate lose 0.02.
    pub(super) const MEAN_NOTE_F_MIN: f64 = 0.925;
    /// Per scenario, the note F-measure: one note in ten below 1.000 on the scenarios it gets
    /// right...
    pub(super) const NOTE_F_MIN: f64 = 0.9;
    /// ... and on the hard ones, one note in ten below its score.
    pub(super) const NOTE_F_MIN_HARD: &[(&str, f64)] =
        &[("fast_run", 0.1), ("breathy_stereo", 0.8), ("vowels_drift_22k", 0.75)];
    /// Median |onset error| of matched notes, pooled: 2.7 ms.
    pub(super) const ONSET_MS_P50_MAX: f64 = 5.0;
    /// ... and 95th percentile: 10.5 ms.
    pub(super) const ONSET_MS_P95_MAX: f64 = 16.0;
    /// Median |pitch error| of matched notes, pooled: 1.18 ct.
    pub(super) const PITCH_CENTS_P50_MAX: f64 = 1.6;
    /// ... and 95th percentile: 2.79 ct.
    pub(super) const PITCH_CENTS_P95_MAX: f64 = 3.9;
    /// Mean |tuning error|: 1.90 ct.
    pub(super) const TUNING_MEAN_MAX: f64 = 3.0;
    /// Clear-key scenarios: the right key on each (the reference too). `staccato` is left out: its
    /// key flips under -100 dBFS dither.
    pub(super) const CLEAR_KEY: &[&str] =
        &["bass_scale", "alto_phrase_22k", "fast_run", "sharp_tuning", "flat_tuning_16k", "rhythmic_grid"];
    /// Rhythmic scenarios: BPM within 0.3 % of the truth. `fast_run`, a melisma the reference finds
    /// at 4/3 of its tempo, is not one.
    pub(super) const RHYTHMIC: &[&str] = &["staccato", "sharp_tuning", "flat_tuning_16k", "rhythmic_grid"];
    pub(super) const BPM_RATIO_MAX_DEVIATION: f64 = 0.01;
    /// `--pitch 3` / `--pitch -5`: median f0 error per scenario (output minus requested shift minus
    /// true f0): at most 1.31 ct.
    pub(super) const SHIFT_ERROR_MAX: f64 = 2.5;
    /// Median of those per-render medians: measured 0.11 ct.
    pub(super) const SHIFT_ERROR_MEDIAN_MAX: f64 = 1.0;
    /// Identity render and f0-preserving edits (formant, leveling): median output f0 error: at most
    /// 0.11 ct.
    pub(super) const PRESERVE_ERROR_MAX: f64 = 1.0;
    /// `--modulation 0`: vibrato depth after / before, where present: at most 0.124.
    pub(super) const VIBRATO_RATIO_MAX: f64 = 0.25;
    /// `--drift 0`: drift after / before, where present: measured at most 0.081.
    pub(super) const DRIFT_RATIO_MAX: f64 = 0.3;
    /// `--pitch-center 100 --snap-to-key`: median note distance to the semitone grid: at most 3.6
    /// ct.
    pub(super) const CENTER_DEVIATION_MAX: f64 = 4.0;
    /// `--leveling-*`: note level spread after / before: 0.062.
    pub(super) const LEVELING_RATIO_MAX: f64 = 0.3;
    /// `--quantize 1/16:100` on rhythmic scenarios: median distance of anchors to the nearest 1/16
    /// line, grid units: at most 0.010.
    pub(super) const QUANTIZE_AFTER_MAX: f64 = 0.2;
    /// ... and their ratio after / before (where at least 0.05 before): at most 0.08.
    pub(super) const QUANTIZE_RATIO_MAX: f64 = 0.6;
}
use floors::*;

/// Render cases scored: `notebend-eval compare`'s matrix without the combined case (no intent
/// check).
fn cases() -> Vec<MatrixCase> {
    MatrixCase::ALL.into_iter().filter(|&c| c != MatrixCase::Combined).collect()
}

/// What the intent check of `case` measured on scenario `s`, if it ran.
fn applied(s: &ScenarioResult, case: MatrixCase) -> Option<&Applied> {
    s.intents.get(&case)?.applied()
}

fn metric(s: &ScenarioResult, case: MatrixCase, name: IntentMetric) -> Option<f64> {
    applied(s, case)?.metric(name)
}

/// Floors on what an edit removes, where the scenario has enough to measure, on one scenario at
/// least: `(case, metric, limit)`.
const WHERE_PRESENT: [(MatrixCase, IntentMetric, f64); 3] = [
    (MatrixCase::Modulation0, IntentMetric::VibratoRatio, VIBRATO_RATIO_MAX),
    (MatrixCase::Drift0, IntentMetric::DriftRatio, DRIFT_RATIO_MAX),
    (MatrixCase::Leveling, IntentMetric::LevelSpreadRatio, LEVELING_RATIO_MAX),
];

/// `v` to `digits` decimals, or `-` when nothing was measured.
fn show(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "-".to_string(), |v| format!("{v:.digits$}"))
}

/// `v`, with nothing measured as NaN, which breaks every floor.
fn measured(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

/// The result of scenario `name`.
fn by_name<'a>(results: &'a [ScenarioResult], name: &str) -> &'a ScenarioResult {
    results.iter().find(|s| s.scenario == name).unwrap_or_else(|| panic!("no scenario {name}"))
}

/// Checks the notes, keys and tempos detected; returns a summary.
fn check_detection(f: &mut Floors, results: &[ScenarioResult]) -> String {
    for s in results {
        f.check(s.notes_exit == Some(0), || format!("{}: notes exited {:?}", s.scenario, s.notes_exit));
        let min = NOTE_F_MIN_HARD.iter().find(|h| h.0 == s.scenario).map_or(NOTE_F_MIN, |h| h.1);
        f.check(s.f_measure >= min, || format!("{}: note F {:.3} < {min}", s.scenario, s.f_measure));
        for (case, exit) in &s.render_exits {
            // Quantizing needs a tempo; without one it is refused.
            let refused_ok = *case == MatrixCase::Quantize16 && s.true_bpm.is_none();
            f.check(*exit == Some(0) || refused_ok, || format!("{}: render {case} exited {exit:?}", s.scenario));
        }
    }
    let mean_f = results.iter().map(|s| s.f_measure).sum::<f64>() / results.len() as f64;
    f.check(mean_f >= MEAN_NOTE_F_MIN, || format!("mean note F {mean_f:.3} < {MEAN_NOTE_F_MIN}"));
    let onsets: Vec<f64> = results.iter().flat_map(|s| s.onset_errors_ms.iter().copied()).collect();
    let pitches: Vec<f64> = results.iter().flat_map(|s| s.pitch_errors_cents.iter().copied()).collect();
    let (on50, on95) = (percentile(&onsets, 50.0), percentile(&onsets, 95.0));
    let (p50, p95) = (percentile(&pitches, 50.0), percentile(&pitches, 95.0));
    f.at_most("onset error p50, ms,", measured(on50), ONSET_MS_P50_MAX);
    f.at_most("onset error p95, ms,", measured(on95), ONSET_MS_P95_MAX);
    f.at_most("pitch error p50, ct,", measured(p50), PITCH_CENTS_P50_MAX);
    f.at_most("pitch error p95, ct,", measured(p95), PITCH_CENTS_P95_MAX);
    let tunings: Vec<f64> = results.iter().filter_map(|s| s.tuning_error_cents).collect();
    let tuning = tunings.iter().sum::<f64>() / tunings.len().max(1) as f64;
    f.check(tunings.len() == results.len(), || "a scenario has no tuning".into());
    f.check(tuning <= TUNING_MEAN_MAX, || format!("mean tuning error {tuning:.2} ct > {TUNING_MEAN_MAX}"));
    for &name in CLEAR_KEY {
        let s = by_name(results, name);
        f.check(s.key_correct == Some(true), || {
            format!("{name}: key {:?}, the truth is {:?}", s.key_correct, s.true_key)
        });
    }
    for &name in RHYTHMIC {
        let s = by_name(results, name);
        let ok = s.bpm_ratio.is_some_and(|r| (r - 1.0).abs() <= BPM_RATIO_MAX_DEVIATION);
        f.check(ok, || format!("{name}: BPM ratio {:?} to the true {:?}", s.bpm_ratio, s.true_bpm));
    }
    format!(
        "mean note F {mean_f:.3}; onset error p50 {} / p95 {} ms; pitch error p50 {} / p95 {} ct; mean tuning error \
         {tuning:.2} ct",
        show(on50, 2),
        show(on95, 2),
        show(p50, 2),
        show(p95, 2),
    )
}

/// Checks what each render case does to each scenario; returns a summary.
fn check_renders(f: &mut Floors, results: &[ScenarioResult]) -> String {
    // The identity render nulls against its input within eval's null limits.
    let null = NullLimits::read().unwrap();
    let mut shift_errors = Vec::new();
    let mut measured_on = [0; WHERE_PRESENT.len()];
    for s in results {
        let n = &s.scenario;
        for case in [MatrixCase::PitchUp3, MatrixCase::PitchDown5] {
            let e = metric(s, case, IntentMetric::TruthMedianErrorCents);
            f.check(e.is_some_and(|e| e <= SHIFT_ERROR_MAX), || format!("{n} / {case}: shift error {e:?} ct"));
            shift_errors.extend(e);
        }
        for case in [MatrixCase::Identity, MatrixCase::FormantUp250, MatrixCase::Leveling] {
            let e = metric(s, case, IntentMetric::TruthMedianErrorCents);
            f.check(e.is_some_and(|e| e <= PRESERVE_ERROR_MAX), || format!("{n} / {case}: f0 moved by {e:?} ct"));
        }
        let c = metric(s, MatrixCase::Center100Snap, IntentMetric::MedianGridDeviationCents);
        f.check(c.is_some_and(|c| c <= CENTER_DEVIATION_MAX), || {
            format!("{n} / center100_snap: {c:?} ct off the grid")
        });
        for (k, &(case, name, max)) in WHERE_PRESENT.iter().enumerate() {
            if let Some(v) = metric(s, case, name) {
                f.check(v <= max, || format!("{n} / {case}: {name} {v:.3} > {max}"));
                measured_on[k] += 1;
            }
        }
        if let Some(id) = &s.identity {
            let n0 = &id.null;
            f.check(null.pass(n0), || {
                format!("{n} / identity: null {:.1} dB, worst window {:.1} dB", n0.db, n0.window_db)
            });
            f.check(n0.length_diff_frames == 0, || format!("{n} / identity: {} frames longer", n0.length_diff_frames));
        }
    }
    for (&(case, name, _), n) in WHERE_PRESENT.iter().zip(measured_on) {
        f.check(n > 0, || format!("{case}: {name} was measured on no scenario"));
    }
    let shift = percentile(&shift_errors, 50.0);
    f.at_most("median pitch-shift error, ct,", measured(shift), SHIFT_ERROR_MEDIAN_MAX);
    let nulled = results.iter().filter(|s| s.identity.is_some()).count();
    f.check(nulled >= 4, || format!("only {nulled} identity renders could be nulled against their input"));
    for &name in RHYTHMIC {
        let change = applied(by_name(results, name), MatrixCase::Quantize16).and_then(|q| q.change);
        let after = change.map(|c| c.after);
        f.check(after.is_some_and(|a| a <= QUANTIZE_AFTER_MAX), || {
            format!("{name} / quantize16: anchors {after:?} grid units off")
        });
        if let Some(Change { before: b, after: a }) = change
            && b >= 0.05
        {
            f.check(a / b <= QUANTIZE_RATIO_MAX, || {
                format!("{name} / quantize16: anchors moved {b:.3} -> {a:.3} grid units")
            });
        }
    }
    format!("median shift error {} ct; {nulled} identity nulls", show(shift, 3))
}

#[test]
fn synthetic_scenarios_meet_the_accuracy_floors() {
    let dir = ScratchDir::new("truth");
    let bin = candidate_bin(env!("CARGO_BIN_EXE_notebend"));
    let results = score(&bin, &dir, &[], &cases()).unwrap_or_else(|e| panic!("truth: {e}"));
    assert_eq!(results.len(), notebend_eval::synth::scenario_names().len());
    let mut f = Floors::new("truth");
    let detection = check_detection(&mut f, &results);
    let renders = check_renders(&mut f, &results);
    eprintln!("truth: {} scenarios: {detection}; {renders}", results.len());
    f.assert();
}

/// The reference keeps its key on every clear-key scenario under noise-floor perturbations, but not
/// on `staccato`.
#[test]
fn clear_keys_are_the_ones_the_noise_floor_keeps() {
    let nf = NoiseFloor::read().unwrap();
    let flips = |name: &str| nf.key_unstable_runs(&format!("synth.{name}"));
    for &name in CLEAR_KEY {
        assert_eq!(flips(name), 0, "{name}: the reference's key flips under the noise floor");
    }
    assert!(flips("staccato") > 0, "staccato: the reference's key is stable now; add it to CLEAR_KEY");
}
