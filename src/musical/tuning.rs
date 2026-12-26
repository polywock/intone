//! Tuning detection: offset (cents) from A = 440 Hz equal temperament, by correlating the notes'
//! pitch-class histogram with a major-scale template.

use crate::analysis::Note;
use crate::analysis::engine::EngineResult;
use crate::dsp::hops::slice_hop;
use crate::dsp::{CrossCorrelation, FirEdge, smooth_hann};

use super::A440_TUNING_ANCHOR;
use super::key::MAJOR_STEPS;
use super::peaks::normalize_peak;
use crate::analysis::slices::owner_rule_slices;
use crate::util::index::signed;

/// Cents per octave: the histogram's period.
const PERIOD: usize = 1200;
/// Hann width (cents) smoothing the histogram and template.
const WIDTH: f64 = 45.0;
/// Bins of the resampled octave.
const BINS: usize = 1024;
const BIN_CENTS: f64 = PERIOD as f64 / BINS as f64;
/// Max distance (bins, cents) of a histogram peak from a scale degree.
const PEAK_SEARCH_BINS: usize = 20;
/// Weights of the fourth and fifth in scoring a template shift.
const FOURTH_WEIGHT: f64 = 0.6;
const FIFTH_WEIGHT: f64 = 0.8;
/// Relative minor, fourth and fifth, in cents above the tonic.
const RELATIVE_MINOR: usize = 900;
const FOURTH: usize = 500;
const FIFTH: usize = 700;

/// Tonality-weighted histogram (whole cents, one octave) of the slice pitches of `notes`. Silent
/// notes and negative cents are left out.
fn pitch_class_histogram(notes: &[Note], engine: &EngineResult) -> Vec<f64> {
    let cents = &engine.slice_cents;
    let tonality = &engine.slice_quality;
    let starts: Vec<i64> = notes.iter().map(|n| n.start).collect();
    let mut h = vec![0.0; PERIOD];
    for (note, slices) in notes.iter().zip(owner_rule_slices(&starts, cents.len(), signed(slice_hop(engine.sr)))) {
        if note.silent {
            continue;
        }
        for s in slices {
            let Ok(b) = usize::try_from(cents[s].round() as i64) else { continue };
            h[b % PERIOD] += tonality[s];
        }
    }
    h
}

/// First local peak of circular `s` within [`PEAK_SEARCH_BINS`] of `pos`, else `s[pos]`.
fn peak_near(s: &[f64], pos: usize) -> f64 {
    let n = s.len();
    for i in pos + n - PEAK_SEARCH_BINS..=pos + n + PEAK_SEARCH_BINS {
        let v = s[i % n];
        if v > s[(i - 1) % n] && v >= s[(i + 1) % n] {
            return v;
        }
    }
    s[pos]
}

/// Major-scale template: Hann-smoothed pulses on the degrees and octave, halved. Returns it with
/// its `width` padding on each side.
fn major_template(width: f64, n: usize) -> (Vec<f64>, usize) {
    let w = (width.round() as usize).max(1);
    let mut pulses = vec![0.0; n + 2 * w];
    for semitones in MAJOR_STEPS.into_iter().chain([12]) {
        pulses[w + 100 * usize::from(semitones)] = 1.0;
    }
    let template = normalize_peak(&smooth_hann(&pulses, width, FirEdge::Zero));
    (template.into_iter().map(|v| 0.5 * v).collect(), w)
}

/// Linearly resamples `s` and the template onto [`BINS`] bins of an octave.
fn resample(s: &[f64], template: &[f64], w: usize) -> (Vec<f64>, Vec<f64>) {
    let n = s.len();
    let mut a = vec![0.0; BINS];
    let mut b = vec![0.0; BINS];
    for k in 0..BINS {
        let x = k as f64 * BIN_CENTS;
        let i0 = x as usize;
        let frac = x - i0 as f64;
        let (i, j) = (i0 % n, (i0 + 1) % n);
        a[k] = s[i] + frac * (s[j] - s[i]);
        b[k] = template[i + w] + frac * (template[j + w] - template[i + w]);
    }
    (a, b)
}

/// Tuning offset (cents, −50..=50) of a pitch-class histogram, if it has a peak: the template
/// shift that best matches, less its nearest whole semitone.
fn histogram_offset(h: &[f64]) -> Option<f64> {
    if !h.iter().any(|&v| v != 0.0) {
        return None;
    }
    // The bins are sums of non-negative tonalities.
    let h: Vec<f64> = h.iter().map(|v| v.sqrt()).collect();
    let n = h.len();
    let tripled: Vec<f64> = h.iter().chain(&h).chain(&h).copied().collect();
    let t = normalize_peak(&smooth_hann(&tripled, WIDTH, FirEdge::Zero));
    let s = &t[n..2 * n];
    if !(0..n).any(|i| t[n + i - 1] < t[n + i] && t[n + i + 1] <= t[n + i]) {
        return None;
    }
    let (template, w) = major_template(WIDTH, n);
    let (a, b) = resample(s, &template, w);
    let correlation = normalize_peak(CrossCorrelation::new(a.len()).compute(&a, &b));
    // From half a semitone up, the shift is flat of the next one.
    let cents = best_shift(s, &correlation) % 100;
    Some(if cents < 50 { cents as f64 } else { -((100 - cents) as f64) })
}

/// Template shift (cents) at the peak of `correlation` (over [`BINS`]) that scores best: the
/// octave `s` at the shift's tonic, fourth and fifth, as a major or relative minor tonic, weighted
/// by the match. 0 if none scores.
fn best_shift(s: &[f64], correlation: &[f64]) -> usize {
    let n = s.len();
    let mut best = 0.0;
    let mut best_shift = 0;
    for k in 0..BINS {
        let peak = correlation[k];
        if peak <= correlation[(k + BINS - 1) % BINS] || peak < correlation[(k + 1) % BINS] {
            continue;
        }
        let shift = (k as f64 * BIN_CENTS).round() as usize;
        let at = |cents: usize| peak_near(s, (shift + cents) % n);
        let score = |tonic: usize| {
            (at(tonic) + FOURTH_WEIGHT * at(tonic + FOURTH) + FIFTH_WEIGHT * at(tonic + FIFTH)) * (peak * peak)
        };
        for score in [score(0), score(RELATIVE_MINOR)] {
            if score > best {
                (best, best_shift) = (score, shift);
            }
        }
    }
    best_shift
}

/// [Tuning anchor](crate::MusicalContext::tuning_anchor) of the notes: A = 440 Hz moved by the
/// [offset](histogram_offset), or unmoved without one.
pub(crate) fn detect_tuning(notes: &[Note], engine: &EngineResult) -> f64 {
    let offset = histogram_offset(&pitch_class_histogram(notes, engine));
    offset.map_or(A440_TUNING_ANCHOR, |offset| A440_TUNING_ANCHOR + offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_offset_is_where_the_scale_template_fits_less_its_semitone() {
        // The C major scale, `sharp` cents sharp, its tonic and fifth the strongest.
        let scale = |sharp: i64| {
            let mut h = vec![0.0; PERIOD];
            for (step, w) in MAJOR_STEPS.iter().zip([3.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0]) {
                h[(100 * i64::from(*step) + sharp).rem_euclid(1200) as usize] = w;
            }
            h
        };
        assert_eq!(histogram_offset(&scale(0)), Some(0.0));
        assert_eq!(histogram_offset(&scale(20)), Some(20.0));
        assert_eq!(histogram_offset(&scale(-35)), Some(-35.0));
        // 70 cents sharp is 30 cents flat of the next semitone.
        assert_eq!(histogram_offset(&scale(70)), Some(-30.0));
        assert_eq!(histogram_offset(&vec![0.0; PERIOD]), None);
    }

    /// Checks test input `name`'s histogram, offset (whole cents, within half a semitone) and
    /// tuning anchor.
    fn check(name: &str) {
        let (det, ctx) = crate::testutil::pipeline(name);
        let hist = pitch_class_histogram(&det.notes, &det.engine);
        assert_eq!(hist.len(), PERIOD, "{name}: one bin per cent of the octave");
        assert!(hist.iter().all(|&v| v.is_finite() && v >= 0.0), "{name}: histogram");
        let offset = histogram_offset(&hist);
        assert_eq!(offset.is_some(), hist.iter().any(|&v| v != 0.0), "{name}: an offset for a histogram with a peak");
        if let Some(offset) = offset {
            assert!((-50.0..=50.0).contains(&offset) && offset.fract() == 0.0, "{name}: tuning offset {offset}");
        }
        let anchor = detect_tuning(&det.notes, &det.engine);
        assert_eq!(anchor, A440_TUNING_ANCHOR + offset.unwrap_or(0.0), "{name}: tuning anchor");
        assert_eq!(anchor.to_bits(), ctx.tuning_anchor.to_bits(), "{name}: the context's tuning anchor");
    }

    #[test]
    fn the_tuning_of_the_test_inputs_is_a_whole_cent_offset_of_their_histogram() {
        notebend_testkit::cases::manifest().inputs.iter().filter(|i| i.fast).for_each(|i| check(&i.name));
    }

    #[test]
    #[ignore = "slow inputs (run with --include-ignored)"]
    fn the_tuning_of_the_slow_test_inputs_is_a_whole_cent_offset_of_their_histogram() {
        notebend_testkit::cases::manifest().inputs.iter().filter(|i| !i.fast).for_each(|i| check(&i.name));
    }

    #[test]
    fn peak_near_finds_the_first_peak_within_the_search_window() {
        let with_peaks = |peaks: &[(usize, f64)]| {
            let mut s = vec![0.0; 100];
            for &(i, v) in peaks {
                s[i] = v;
            }
            s
        };
        assert_eq!(peak_near(&with_peaks(&[(70, 1.0)]), 50), 1.0, "20 bins up");
        assert_eq!(peak_near(&with_peaks(&[(71, 1.0)]), 50), 0.0, "21 bins up");
        // The window wraps around the octave and is searched upwards from its low end.
        assert_eq!(peak_near(&with_peaks(&[(85, 2.0), (15, 3.0)]), 5), 2.0);
        assert_eq!(peak_near(&with_peaks(&[(84, 2.0), (15, 3.0)]), 5), 3.0);
    }
}
