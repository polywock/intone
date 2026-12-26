//! The pitch merge's vibrato weight: how periodic the pitch oscillation is, per grid point.

use std::ops::Range;

use crate::dsp::{CrossCorrelation, GRID_RATE, Passes, PoleEdge, VOICED_Q, smooth_one_pole};

/// Grid points per merge-weight frame (23 ms).
const MERGE_FRAME_HOP: f64 = GRID_RATE * 0.023;
/// A voiced run shorter than this many grid points does not end an unvoiced gap.
const MIN_VOICED_RUN: usize = (GRID_RATE * 0.35) as usize;
/// Trend smoothing before measuring periodicity, in grid points.
const MERGE_TREND_POINTS: f64 = 80.0;
/// Periodicity frame length, in grid points.
const FRAME: usize = 512;
const INV_FRAME: f64 = 1.0 / FRAME as f64;
/// Lags (grid points) of a 4 to 11.3 Hz oscillation.
const VIBRATO_LAGS: Range<usize> = 39..109;
/// Periodicity of a frame too quiet to measure.
const NO_PERIODICITY: f64 = VOICED_Q;

/// An unvoiced stretch of a quality curve, between two voiced points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gap {
    /// Last voiced point before the gap (first point for a leading gap).
    from: usize,
    /// Next voiced point (last point for a gap running to the end).
    to: usize,
}

/// The runs of voiced points of `q`, in order.
fn voiced_runs(q: &[f64]) -> Vec<Range<usize>> {
    let voiced = |v: &f64| *v >= VOICED_Q;
    let mut start = 0;
    q.chunk_by(|a, b| voiced(a) == voiced(b))
        .filter_map(|chunk| {
            let run = start..start + chunk.len();
            start = run.end;
            voiced(&chunk[0]).then_some(run)
        })
        .collect()
}

/// Unvoiced gaps of `q`; a voiced run shorter than `MIN_VOICED_RUN` does not end the gap before it.
fn unvoiced_gaps(q: &[f64]) -> Vec<Gap> {
    let n = q.len();
    let mut gaps = Vec::new();
    let mut from = 0;
    for run in voiced_runs(q) {
        if run.end < n && run.len() < MIN_VOICED_RUN {
            continue;
        }
        if run.start > 0 {
            gaps.push(Gap { from, to: run.start });
        }
        if run.end < n {
            from = run.end - 1;
        }
    }
    if n >= 2 && q[n - 1] < VOICED_Q {
        gaps.push(Gap { from, to: n - 1 });
    }
    gaps
}

/// Height of the highest vibrato-lag autocorrelation peak, relative to frame energy.
fn frame_periodicity(frame: &[f64], energy: f64, xcorr: &mut CrossCorrelation) -> f64 {
    if energy * INV_FRAME < 1e-6 {
        return NO_PERIODICITY;
    }
    let mut r = xcorr.compute(frame, frame).to_vec();
    // Fold the circular correlation onto the positive lags.
    for k in 1..FRAME / 2 {
        r[k] = (r[k] + r[FRAME - k]) * 0.5;
    }
    let mut peak = 0.0;
    let mut prev_rise = -1.0;
    for lag in VIBRATO_LAGS {
        let rise = r[lag + 1] - r[lag];
        if prev_rise >= 0.0 && r[lag] > 0.0 && rise < 0.0 && r[lag] > peak {
            peak = r[lag];
        }
        prev_rise = rise;
    }
    peak / energy
}

/// Per grid point, how periodic the pitch oscillation is, zero inside unvoiced gaps.
pub(in crate::analysis) fn vibrato_merge_weight(cents: &[f64], q: &[f64]) -> Vec<f64> {
    let n = cents.len();
    let Some(MergeWeightFrames { frames, gaps }) = merge_weight_frames(cents, q) else {
        return vec![0.0; n];
    };
    let last = frames.len() - 1;
    let mut out: Vec<f64> = (0..n)
        .map(|k| {
            // `k / MERGE_FRAME_HOP >= 0`, so the rounded frame is never negative.
            let frame = (k as f64 / MERGE_FRAME_HOP).round() as usize;
            frames[frame.min(last)]
        })
        .collect();
    for Gap { from: a, to: b } in gaps {
        if a + 1 < b {
            out[a + 1..b].fill(0.0);
        }
    }
    out
}

/// Framewise periodicity behind [`vibrato_merge_weight`], and the gaps it bridged.
#[derive(Clone, Debug)]
struct MergeWeightFrames {
    frames: Vec<f64>,
    gaps: Vec<Gap>,
}

/// Draws `x` across each of `gaps` in a straight line between the gap's voiced ends.
fn bridge_gaps(x: &mut [f64], gaps: &[Gap]) {
    for &Gap { from: a, to: b } in gaps {
        if a + 1 < b {
            let (from, step) = (x[a], (x[b] - x[a]) / (b - a) as f64);
            for (i, xi) in (1..).zip(&mut x[a + 1..b]) {
                *xi = from + step * f64::from(i);
            }
        }
    }
}

/// Periodicity per `MERGE_FRAME_HOP` frame of the detrended cents, gaps bridged; `None` if too
/// short.
fn merge_weight_frames(cents: &[f64], q: &[f64]) -> Option<MergeWeightFrames> {
    let n = cents.len();
    let n_frames = ((n as f64 - 1.0) / MERGE_FRAME_HOP).round() as usize;
    if n_frames == 0 {
        return None;
    }
    let mut x = cents.to_vec();
    let gaps = unvoiced_gaps(q);
    bridge_gaps(&mut x, &gaps);
    let trend = smooth_one_pole(&x, MERGE_TREND_POINTS, PoleEdge::Hold, Passes::ForwardBackward);
    for (v, t) in x.iter_mut().zip(&trend) {
        *v -= *t;
    }
    let mut xcorr = CrossCorrelation::new(FRAME);
    let mut frame = vec![0.0; FRAME];
    let frames: Vec<f64> = (0..n_frames)
        .map(|f| {
            // `FRAME` points centered on the frame's point, zero outside the curve.
            let center = (MERGE_FRAME_HOP * f as f64) as usize;
            let mut energy = 0.0;
            for (j, v) in frame.iter_mut().enumerate() {
                *v = (center + j).checked_sub(FRAME / 2).and_then(|idx| x.get(idx)).copied().unwrap_or(0.0);
                energy += *v * *v;
            }
            frame_periodicity(&frame, energy, &mut xcorr)
        })
        .collect();
    Some(MergeWeightFrames { frames, gaps })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::vibrato::test_curves::{curve, max, middle, min, vibrato};

    #[test]
    fn merge_weight_frames_measure_periodicity() {
        let voiced = |c: &[f64]| vec![1.0; c.len()];
        let wobbly = vibrato(3.0, 50.0);
        let frames = merge_weight_frames(&wobbly, &voiced(&wobbly)).unwrap();
        assert_eq!(frames.frames.len(), 130, "one frame per 23 ms");
        assert!(min(middle(&frames.frames)) > 0.7, "{}", min(middle(&frames.frames)));
        // A glide detrends to (nearly) nothing periodic.
        let glide = curve(3.0, |t| 6000.0 + 200.0 * t);
        let frames = merge_weight_frames(&glide, &voiced(&glide)).unwrap();
        assert!(max(&frames.frames) < 1e-3, "{}", max(&frames.frames));
        // Too short for a frame: no frames, and no weight.
        assert!(merge_weight_frames(&[6000.0; 6], &[1.0; 6]).is_none());
        assert_eq!(vibrato_merge_weight(&[6000.0; 6], &[1.0; 6]), vec![0.0; 6]);
    }

    /// Quality curve alternating unvoiced and voiced at each of `edges`.
    fn quality(edges: &[usize], n: usize) -> Vec<f64> {
        (0..n).map(|k| if edges.iter().filter(|&&e| e <= k).count() % 2 == 1 { 1.0 } else { 0.0 }).collect()
    }

    #[test]
    fn a_gap_runs_from_the_last_voiced_point_to_the_next_across_short_voiced_runs() {
        // Voiced over 10..210, 220..250 (shorter than `MIN_VOICED_RUN`) and 260..500.
        let q = quality(&[10, 210, 220, 250, 260, 500], 505);
        let gap = |from, to| Gap { from, to };
        assert_eq!(unvoiced_gaps(&q), [gap(0, 10), gap(209, 260), gap(499, 504)]);
        // A short voiced run at the end, with nothing unvoiced after it, ends its gap.
        assert_eq!(unvoiced_gaps(&quality(&[10, 210, 220], 250)), [gap(0, 10), gap(209, 220)]);
        assert!(unvoiced_gaps(&[1.0; 300]).is_empty() && unvoiced_gaps(&[0.0]).is_empty());
    }

    #[test]
    fn the_merge_weight_is_zero_at_every_unvoiced_point_of_a_gap() {
        let wobbly = vibrato(3.0, 50.0);
        let q = quality(&[0, 400, 450, 1323], wobbly.len());
        let weight = vibrato_merge_weight(&wobbly, &q);
        assert!(weight[400..450].iter().all(|&w| w == 0.0), "{:?}", &weight[398..452]);
        assert!(weight[399] > 0.5 && weight[450] > 0.5, "the voiced points beside the gap");
    }
}
