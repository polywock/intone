//! Pitch estimates over a stretch of engine curves: histogram and quick centers, and relevance.

use std::ops::Range;

use crate::analysis::engine::EngineResult;
use crate::analysis::vibrato::devibrato_and_horizontality;
use crate::dsp::{FirEdge, GRID_RATE, VOICED_Q, cents_of_period, first_max, grid_point, smooth_hann};
use crate::error::{Error, Result};
use crate::util::index::{clamp_to_len, signed};

/// Devibrato smoothing before the pitch center histogram.
const CENTER_DEVIBRATO_S: f64 = 0.2;
/// Histogram smoothing, in 1-cent bins.
const CENTER_HIST_SMOOTHING: f64 = 50.0;

/// Quick center: weight floor and refinement count.
const QUICK_MIN_WEIGHT: f64 = 1e-5;
const QUICK_REFINEMENTS: usize = 22;
/// Half width (cents) of the re-weighting triangle around the estimate.
const QUICK_WINDOW_CENTS: f64 = 200.0;
/// Quick center weights: quality to the third power, envelope to the 0.25.
const QUICK_QUALITY_POWER: f64 = 3.0;
const QUICK_LOUDNESS_POWER: f64 = 0.25;

/// Converts between sample positions and analysis grid points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::analysis) struct GridMap {
    pub(in crate::analysis) sr: f64,
    pub(in crate::analysis) points: usize,
}

impl GridMap {
    pub(in crate::analysis) fn of(engine: &EngineResult) -> GridMap {
        GridMap { sr: engine.sr, points: engine.curves.period.len() }
    }

    /// The grid points from the one nearest to sample `start` to the one nearest to sample `end`,
    /// each clamped to the grid (empty if `end` maps before `start`, or the grid is empty).
    pub(in crate::analysis) fn span(&self, start: i64, end: i64) -> Range<usize> {
        let Some(last) = self.points.checked_sub(1) else { return 0..0 };
        let point = |sample: i64| clamp_to_len(grid_point(sample as f64 / self.sr), last);
        let (a, b) = (point(start), point(end));
        a..b.max(a)
    }
}

/// Engine curves a pitch estimate reads, over a range of grid points.
#[derive(Clone, Copy, Debug)]
pub(in crate::analysis) struct NoteCurves<'a> {
    pub(in crate::analysis) sr: f64,
    pub(in crate::analysis) period: &'a [f64],
    pub(in crate::analysis) quality: &'a [f64],
    /// Per point: inside a stable run of the pitch.
    pub(in crate::analysis) stable: &'a [bool],
    pub(in crate::analysis) envelope: &'a [f64],
}

impl<'a> NoteCurves<'a> {
    pub(in crate::analysis) fn of(engine: &'a EngineResult, span: Range<usize>) -> NoteCurves<'a> {
        NoteCurves {
            sr: engine.sr,
            period: &engine.curves.period[span.clone()],
            quality: &engine.curves.quality[span.clone()],
            stable: &engine.curves.stable[span.clone()],
            envelope: &engine.curves.envelope[span],
        }
    }

    /// Quality where the pitch is stable, else 0.
    fn stable_quality(&self) -> Vec<f64> {
        self.quality.iter().zip(self.stable).map(|(&q, &stable)| if stable { q } else { 0.0 }).collect()
    }
}

/// The quality thresholds [`quality_weights`] tries in turn.
const QUALITY_THRESHOLDS: [f64; 4] = [0.3, 0.2, 0.1, 0.0];

/// Per-point weights: squared quality above the highest threshold leaving some weight, floored at
/// `VOICED_Q`.
pub(in crate::analysis) fn quality_weights(q: &[f64]) -> Vec<f64> {
    let mut weights = Vec::new();
    for &t in &QUALITY_THRESHOLDS {
        let denom = 1.0 - t;
        weights = q
            .iter()
            .map(|&x| {
                let r = (x.min(1.0) - t) / denom;
                if x >= VOICED_Q && r >= VOICED_Q { (r * r).max(VOICED_Q) } else { VOICED_Q }
            })
            .collect();
        if weights.iter().any(|&v| v > VOICED_Q) {
            break;
        }
    }
    weights
}

/// Whole semitones a cents histogram spans, padded by one semitone on each side.
pub(super) struct SemitoneRange {
    /// Cents at the low edge of the first bin.
    pub(super) base: f64,
    pub(super) semitones: usize,
}

impl SemitoneRange {
    /// Range of the finite `values`; `None` if none.
    pub(super) fn of(values: &[f64]) -> Option<SemitoneRange> {
        let mut finite = values.iter().copied().filter(|v| v.is_finite());
        let first = finite.next()?;
        let (lowest, highest) = finite.fold((first, first), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let lo = (lowest / 100.0).floor() as i64;
        let hi = (highest / 100.0).ceil() as i64;
        Some(SemitoneRange { base: (lo - 1) as f64 * 100.0, semitones: (hi - lo + 2) as usize })
    }

    /// Number of `width`-cent bins over the range.
    pub(super) fn n_bins(&self, width: usize) -> usize {
        self.semitones * (100 / width)
    }

    /// Adds each value's weight to the `width`-cent bin it rounds into.
    pub(super) fn add_to_bins(&self, hist: &mut [f64], width: usize, values: &[f64], weights: &[f64]) {
        let width = signed(width);
        for (&v, &w) in values.iter().zip(weights) {
            let cents = (v - self.base).round() as i64;
            // Truncating division: values up to `width - 1` cents below `base` land in bin 0, lower
            // ones in none.
            if let Ok(bin) = usize::try_from(cents / width)
                && let Some(h) = hist.get_mut(bin)
            {
                *h += w;
            }
        }
    }
}

/// Pitch of a stretch (cents): peak of a 1-cent histogram of devibrated pitch, weighted by quality
/// and horizontality. Reads from first to last voiced point, or all of it; `None` if empty.
pub(in crate::analysis) fn pitch_center(curves: &NoteCurves) -> Result<Option<f64>> {
    let (period, q) = (curves.period, curves.stable_quality());
    let voiced = match (q.iter().position(|&v| v >= VOICED_Q), q.iter().rposition(|&v| v >= VOICED_Q)) {
        (Some(first), Some(last)) => first..last + 1,
        _ => 0..period.len(),
    };
    if voiced.is_empty() {
        return Ok(None);
    }
    let n = voiced.len();
    let dt = 1.0 / GRID_RATE;
    let cents = cents_of_period(curves.sr, &period[voiced.clone()]);
    let (cents, horizontality) = devibrato_and_horizontality(&cents, dt, CENTER_DEVIBRATO_S);

    // Qualities above twice the median count as the median.
    let mut quality = q[voiced].to_vec();
    let mut sorted = quality.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let median = sorted[n / 2];
    let limit = 2.0 * median;
    quality.iter_mut().filter(|v| **v > limit).for_each(|v| *v = median);
    let weights: Vec<f64> =
        horizontality.iter().zip(&quality_weights(&quality)).map(|(&h, &g)| (h * g).sqrt()).collect();

    let range = SemitoneRange::of(&cents).ok_or_else(|| Error::invariant("notes: no finite pitch to center"))?;
    let mut hist = vec![0.0; range.n_bins(1)];
    range.add_to_bins(&mut hist, 1, &cents, &weights);
    let hist = smooth_hann(&hist, CENTER_HIST_SMOOTHING, FirEdge::Zero);
    let (peak, _) = first_max(&hist).ok_or_else(|| Error::invariant("notes: empty pitch center histogram"))?;
    Ok(Some(range.base + peak as f64))
}

/// Pitch center of a note as `f64`; `None` for a silence.
pub(in crate::analysis) fn note_pitch_center(curves: &NoteCurves, silent: bool) -> Result<Option<f64>> {
    if silent {
        return Ok(None);
    }
    pitch_center(curves)
}

/// Quick pitch estimate (cents): quality and loudness weighted mean, refined by re-weighting around
/// the estimate until it moves by at most a cent. `None` if empty.
pub(in crate::analysis) fn quick_pitch_center(curves: &NoteCurves) -> Option<f64> {
    let (period, q, envelope) = (curves.period, curves.stable_quality(), curves.envelope);
    if period.is_empty() {
        return None;
    }
    let cents = cents_of_period(curves.sr, period);
    let voiced_weight: Vec<f64> = q
        .iter()
        .zip(envelope)
        .map(|(&qk, &e)| if qk >= VOICED_Q { qk.powf(QUICK_QUALITY_POWER) * e.powf(QUICK_LOUDNESS_POWER) } else { 0.0 })
        .collect();
    // The weights are at least `QUICK_MIN_WEIGHT`, so the sum is positive.
    let weighted_mean = |w: &[f64]| cents.iter().zip(w).map(|(&c, &wk)| c * wk).sum::<f64>() / w.iter().sum::<f64>();
    let refine = |pc: f64| {
        let triangle = |c: f64| (1.0 - (pc - c).abs() / QUICK_WINDOW_CENTS).max(0.0);
        let w: Vec<f64> =
            voiced_weight.iter().zip(&cents).map(|(&w, &c)| (w * triangle(c)).max(QUICK_MIN_WEIGHT)).collect();
        weighted_mean(&w)
    };
    let w: Vec<f64> = voiced_weight.iter().map(|&w| w.max(QUICK_MIN_WEIGHT)).collect();
    let mut pc = weighted_mean(&w);
    for _ in 0..QUICK_REFINEMENTS - 1 {
        let next = refine(pc);
        if (next - pc).abs() <= 1.0 {
            return Some(next);
        }
        pc = next;
    }
    // Still moving: average one more refinement with the last estimate.
    Some((pc + refine(pc)) * 0.5)
}

/// Sample offset where the pitch starts to matter: where half the tonal energy of the first two
/// seconds has arrived, at most one second in.
pub(in crate::analysis) fn pitch_onset_offset(curves: &NoteCurves, len: i64) -> i64 {
    let (energy, quality) = (curves.envelope, curves.stable_quality());
    let n = energy.len();
    if n < 1 {
        return 0;
    }
    let head = n.min((2.0 * GRID_RATE) as usize);
    let cumulative: Vec<f64> = (0..head)
        .scan(0.0, |total, k| {
            *total += energy[k] * if quality[k] >= VOICED_Q { quality[k] } else { 0.0 };
            Some(*total)
        })
        .collect();
    let half = cumulative[head - 1] * 0.5;
    let k = cumulative.iter().position(|&c| half <= c).unwrap_or(0).min(GRID_RATE as usize);
    let offset = (k as f64 / n as f64 * len as f64).round() as i64;
    offset.min(len - 1).max(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 44100.0;

    /// The period, in samples at `SR`, of a pitch of `cents`.
    fn period_of(cents: f64) -> f64 {
        let hz = 440.0 * 2f64.powf((cents - 6900.0) / 1200.0);
        SR / hz
    }

    /// Curves at `SR` with the pitch stable throughout.
    fn curves<'a>(period: &'a [f64], quality: &'a [f64], envelope: &'a [f64]) -> NoteCurves<'a> {
        NoteCurves { sr: SR, period, quality, stable: vec![true; quality.len()].leak(), envelope }
    }

    #[test]
    fn the_quick_pitch_center_follows_the_voiced_points_near_its_estimate() {
        // 80 voiced points at 6000 cents, 20 at 6300, 50 unvoiced at 7000.
        let cents: Vec<f64> = [vec![6000.0; 80], vec![6300.0; 20], vec![7000.0; 50]].concat();
        let period: Vec<f64> = cents.iter().map(|&c| period_of(c)).collect();
        let quality = [vec![1.0; 100], vec![0.0; 50]].concat();
        let envelope = vec![1.0; 150];
        // The 6300 points lie outside the triangle around the weighted mean.
        let center = quick_pitch_center(&curves(&period, &quality, &envelope)).unwrap();
        assert!((center - 6000.0).abs() < 1.0, "{center}");
        assert_eq!(quick_pitch_center(&curves(&[], &[], &[])), None);
        // Without a voiced point every weight is the floor: the plain mean.
        let unvoiced = quick_pitch_center(&curves(&period, &[0.0; 150], &envelope)).unwrap();
        let mean = cents.iter().sum::<f64>() / 150.0;
        assert!((unvoiced - mean).abs() < 1.0, "{unvoiced} vs {mean}");
    }

    #[test]
    fn the_pitch_center_is_the_peak_of_the_voiced_pitches() {
        let cents: Vec<f64> = [vec![5000.0; 20], vec![6012.0; 200], vec![5000.0; 20]].concat();
        let period: Vec<f64> = cents.iter().map(|&c| period_of(c)).collect();
        // The unvoiced ends are left out.
        let quality = [vec![0.0; 20], vec![0.8; 200], vec![0.0; 20]].concat();
        let center = pitch_center(&curves(&period, &quality, &[1.0; 240])).unwrap().unwrap();
        assert!((center - 6012.0).abs() <= 1.0, "{center}");
        assert_eq!(pitch_center(&curves(&[], &[], &[])).unwrap(), None);
        assert_eq!(note_pitch_center(&curves(&period, &quality, &[1.0; 240]), true).unwrap(), None, "a silence");
    }

    #[test]
    fn pitch_onset_is_where_half_the_tonal_energy_has_arrived() {
        // Unvoiced for 40 of 100 points: half the tonal energy has arrived at point 69.
        let quality = [vec![0.0; 40], vec![1.0; 60]].concat();
        let period = vec![100.0; 100];
        assert_eq!(pitch_onset_offset(&curves(&period, &quality, &[1.0; 100]), 10_000), 6900);
        // Only the first two seconds count, and the point is at most one second in.
        let quality = [vec![0.0; 600], vec![1.0; 1400]].concat();
        let period = vec![100.0; 2000];
        let offset = pitch_onset_offset(&curves(&period, &quality, &[1.0; 2000]), 200_000);
        assert_eq!(offset, 44_100, "one second in");
        assert_eq!(pitch_onset_offset(&curves(&[], &[], &[]), 100), 0);
    }

    #[test]
    fn semitone_range_pads_one_semitone_each_side() {
        let r = SemitoneRange::of(&[6930.0, f64::NAN, 7010.0, f64::INFINITY]).unwrap();
        assert_eq!((r.base, r.semitones, r.n_bins(5)), (6800.0, 4, 80));
        assert!(SemitoneRange::of(&[f64::NAN, f64::NEG_INFINITY]).is_none() && SemitoneRange::of(&[]).is_none());
        let mut hist = vec![0.0; r.n_bins(5)];
        r.add_to_bins(&mut hist, 5, &[6797.0, 6795.0, 6930.0], &[1.0, 2.0, 4.0]);
        assert_eq!((hist[0], hist[26]), (1.0, 4.0));
        assert_eq!(hist.iter().filter(|&&v| v != 0.0).count(), 2);
    }
}
