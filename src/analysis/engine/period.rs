//! Period tracking in pitched segments (AMDF search walking out from the anchor), pitch stability,
//! and period smoothing between strong onsets.

use super::pitch_matrix::{NO_SEARCH_QUALITY, amdf_quality, mean_abs_deviation};
use super::process::Block;
use super::resample::{Resample, resample_window};
use super::segments::{Segment, SegmentPitch};
use crate::dsp::{
    GRID_RATE, Passes, PoleEdge, VOICED_Q, cents_of_period, grid_point, nearest_index, refine_peak, smooth_one_pole,
};
use crate::util::index::{clamp_to_len, clamped_range, index_of, signed};

/// Pitch assumed where none is tracked.
pub(super) const UNVOICED_HZ: f64 = 440.0;

/// `samples[s0..n_end]` resampled by `how`. Copying or summing keeps only whole input samples;
/// interpolating zero-pads past the end.
fn resample(samples: &[f64], s0: usize, n_end: i64, how: Resample) -> Vec<f64> {
    let length = (((n_end - signed(s0)) as f64) / how.ratio()) as i64;
    let Ok(length @ 1..) = usize::try_from(length) else {
        return Vec::new();
    };
    let available = samples.len().saturating_sub(s0);
    let length = match how {
        Resample::Copy => length.min(available),
        Resample::Sum(k) => length.min(available / k),
        Resample::Interpolate(_) => length,
    };
    let mut out = vec![0.0; length];
    resample_window(samples, s0, how, &mut out);
    out
}

/// Floor of the quality; flatter windows have no period.
const QUALITY_FLOOR: f64 = 0.0001;
/// Resampled period (samples) the search aims for: one lag step is then about 10 cents (1200 ×
/// log2(173/172)). Candidate rescoring aims one lower (`pitch_matrix::AMDF_TARGET`).
const TARGET_LAGS: f64 = 173.0;
/// The period may change by at most this many cents per millisecond.
const MAX_CENTS_PER_MS: f64 = 20.0;
/// The stability falls by this fraction per cent the pitch changes between grid points.
const STABILITY_LOSS_PER_CENT: f64 = 0.01;
/// Quality counted for an inactive point.
const INACTIVE_QUALITY: f64 = 0.3;
/// Next to a strong attack, a period jump larger than this (samples) splits the smoothing.
const MIN_PERIOD_JUMP: f64 = 10.0;
/// Period smoothing time constant (grid points).
const PERIOD_SMOOTHING: f64 = 5.0;

/// Searches `w` for the lag in `lag_min..=lag_max` with the best AMDF quality: starts at `lag_max`,
/// steps by half the remaining distance, and turns back at each improvement. Returns the best
/// quality (from `quality` on) and the best lag once the step falls below 2.
fn converge(w: &[f64], lag_min: i64, lag_max: i64, inv_mad: f64, mut quality: f64) -> (f64, Option<i64>) {
    let wl = signed(w.len());
    let mut best_lag = lag_min;
    let (mut lag, mut distance, mut direction) = (lag_max, lag_max - lag_min, 1i64);
    while lag < wl {
        let v = amdf_quality(w, index_of(lag), inv_mad);
        if quality < v {
            quality = v;
            best_lag = lag;
            direction = -direction;
        }
        if distance < 2 {
            return (quality, Some(best_lag));
        }
        distance = (distance + 1) / 2;
        lag = best_lag + direction * distance;
        if 2 * lag >= wl {
            break;
        }
    }
    (quality, None)
}

/// One segment's resampled signal, searched for the period at each grid point.
struct SegmentSearch<'a> {
    buf: &'a [f64],
    /// Input samples per resampled sample.
    step: f64,
    s0: i64,
    hop: f64,
    max_ratio: f64,
}

/// Walk state: the period the search is centered on, and the last period found.
#[derive(Clone, Copy, Debug)]
struct Walk {
    center: f64,
    period: f64,
}

impl SegmentSearch<'_> {
    /// Searches grid point `g` near `walk.center`, returning its quality; a converged search moves
    /// the walk.
    fn search(&self, g: i64, walk: &mut Walk) -> f64 {
        let step = self.step;
        let (p_min, p_max) = (walk.center / self.max_ratio, self.max_ratio * walk.center);
        let lag_min = (p_min / step).round() as i64;
        // A window of three shortest lags (at least 2 samples), centered on the point.
        let win = (3 * lag_min).max(2);
        let centered = (((self.hop * g as f64) - self.s0 as f64) / step) as i64 - win / 2;
        let win = index_of(win).min(self.buf.len());
        let start = clamp_to_len(centered, self.buf.len() - win);
        let w = &self.buf[start..start + win];
        let wl = signed(win);
        let Some(mad) = mean_abs_deviation(w).filter(|&mad| mad > QUALITY_FLOOR) else {
            return NO_SEARCH_QUALITY;
        };
        if lag_min * 2 >= wl {
            return NO_SEARCH_QUALITY;
        }
        let inv_mad = 1.0 / mad;
        let quality = amdf_quality(w, index_of(lag_min), inv_mad);
        let lag_max = (p_max / step).round() as i64;
        if lag_max * 2 >= wl {
            return quality;
        }
        let (quality, best_lag) = converge(w, lag_min, lag_max, inv_mad, quality);
        let Some(best_lag) = best_lag else { return quality };
        walk.center = step * (best_lag as f64);
        walk.period = walk.center;
        if best_lag >= 4 && best_lag + 3 < wl {
            let first = index_of(best_lag - 2);
            let a: [f64; 5] = std::array::from_fn(|j| amdf_quality(w, first + j, inv_mad));
            let peak = refine_peak(&a, 2, 0.05);
            walk.period = step * (peak.position + ((best_lag - 2) as f64));
            return peak.value;
        }
        quality
    }
}

/// Builds the period and quality curves segment by segment.
struct PeriodTracker<'a> {
    block: &'a Block<'a>,
    period: Vec<f64>,
    quality: Vec<f64>,
}

impl PeriodTracker<'_> {
    /// Sets grid point `g`, if the block has it (a search may run past either end).
    fn set(&mut self, g: i64, period: f64, quality: f64) {
        let Ok(g) = usize::try_from(g) else { return };
        if let (Some(p), Some(q)) = (self.period.get_mut(g), self.quality.get_mut(g)) {
            (*p, *q) = (period, quality);
        }
    }

    /// Tracks the period over `seg`, forward from its anchor and then back. Returns the next
    /// segment's pitch: the quality-weighted mean, or `f0_state` (which also fills an unpitched
    /// segment).
    fn track_segment(&mut self, seg: &Segment, f0_state: f64) -> f64 {
        let Block { samples, sr, .. } = *self.block;
        let (g0, g1) = (grid_point(seg.ext_start), grid_point(seg.ext_end));
        #[cfg(test)]
        super::oracle::note(
            "segment",
            [seg.start, seg.end, seg.pitch.map_or(0.0, |p| p.f0), seg.pitch.map_or(-1.0, |p| p.anchor)],
        );
        let Some(SegmentPitch { f0, anchor }) = seg.pitch else {
            let period = sr / f0_state;
            let points = clamped_range(g0, g1, self.period.len());
            self.period[points.clone()].fill(period);
            self.quality[points].fill(VOICED_Q);
            return f0_state;
        };
        let max_ratio = (MAX_CENTS_PER_MS * 1000.0 / GRID_RATE / 1200.0).exp2();
        let n_end = nearest_index(seg.ext_end, sr).min(signed(samples.len()));
        let s0 = nearest_index(seg.ext_start, sr);
        let p0 = sr / f0;
        let resampling = Resample::nearest(p0 / TARGET_LAGS);
        let step = resampling.ratio();
        let buf = resample(samples, index_of(s0.max(0)), n_end, resampling);
        let search = SegmentSearch { buf: &buf, step, s0, hop: sr / GRID_RATE, max_ratio };
        let g_anchor = grid_point(anchor);
        let (mut sum_pq, mut sum_q) = (0.0f64, 0.0f64);
        let mut restart = p0;
        for forward in [true, false] {
            let (mut g, count, dir) =
                if forward { (g_anchor, g1 - g_anchor, 1) } else { (g_anchor - 1, g_anchor - g0, -1) };
            let mut walk = Walk { center: restart, period: restart };
            for _ in 0..count.max(0) {
                let quality = search.search(g, &mut walk).max(QUALITY_FLOOR);
                // The backward walk starts from where the forward one settled at the anchor.
                if forward && g == g_anchor {
                    restart = walk.center;
                }
                self.set(g, walk.period, quality);
                sum_pq += walk.period * quality;
                sum_q += quality;
                g += dir;
            }
        }
        if sum_pq > 0.0 && sum_q > 0.0 { sr / (sum_pq / sum_q) } else { f0_state }
    }
}

/// Period (samples), quality and cents per grid point.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct TrackedPeriods {
    pub(super) period: Vec<f64>,
    /// Never negative.
    pub(super) quality: Vec<f64>,
    pub(super) cents: Vec<f64>,
}

/// Tracks the period through `segs` from `f0`, holding the first and last values outward. Untracked
/// points keep the magnitude of `first_quality`. Without segments the block holds `f0` at
/// [`VOICED_Q`].
pub(super) fn track_periods(block: &Block, f0: f64, segs: &[Segment], first_quality: &[f64]) -> TrackedPeriods {
    let sr = block.sr;
    let n_points = first_quality.len();
    let mut tracker = PeriodTracker {
        block,
        period: vec![sr / UNVOICED_HZ; n_points],
        quality: first_quality.iter().map(|q| q.abs()).collect(),
    };
    if segs.is_empty() {
        tracker.period.fill(sr / f0);
        tracker.quality.fill(VOICED_Q);
    } else {
        let mut state = f0;
        // The span of points the segments reach, clamped to the block.
        let (mut lo, mut hi) = (n_points, 0);
        for s in segs {
            lo = lo.min(clamp_to_len(grid_point(s.ext_start), n_points));
            hi = hi.max(clamp_to_len(grid_point(s.ext_end), n_points));
            state = tracker.track_segment(s, state);
        }
        let period = &mut tracker.period;
        if 0 < lo && lo < n_points {
            let v = period[lo];
            period[..lo].fill(v);
        }
        if 0 < hi && hi < n_points {
            let v = period[hi - 1];
            period[hi..].fill(v);
        }
    }
    let PeriodTracker { period, quality, .. } = tracker;
    let cents = cents_of_period(sr, &period);
    TrackedPeriods { period, quality, cents }
}

/// The stability curve counts as stable above this.
const STABLE: f64 = 0.75;
/// Runs shorter than this (30 ms) are merged away.
const MIN_RUN_POINTS: usize = (GRID_RATE * 0.03) as usize;
/// Runs with less area than this around [`STABLE`] are merged away.
const MIN_RUN_AREA: f64 = 0.1;

/// A crossing of the stability curve through [`STABLE`], between grid points.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Crossing {
    /// Grid position, halfway between two points.
    pos: f64,
    /// Area above [`STABLE`] over the run ending here (negative when unstable).
    area: f64,
}

/// The crossings of `x` through [`STABLE`], and its total area above it.
fn crossings(x: &[f64]) -> (Vec<Crossing>, f64) {
    let excess = |v: f64| v - STABLE;
    let mut points = Vec::new();
    let mut total = excess(x[0]);
    let mut run_area = total;
    for (k, w) in x.windows(2).enumerate() {
        let (prev, v) = (w[0], w[1]);
        if (v > STABLE) != (prev > STABLE) {
            points.push(Crossing { pos: (k + 1) as f64 + 0.5, area: run_area });
            run_area = 0.0;
        }
        run_area += excess(v);
        total += excess(v);
    }
    (points, total)
}

/// Removes runs shorter than 30 ms or with too little area, merging the runs either side (summing
/// their areas). A shorter run after a short one goes first.
fn merge_short(points: &mut Vec<Crossing>) {
    let (min_len, min_area) = (MIN_RUN_POINTS, MIN_RUN_AREA);
    let mut i = 0usize;
    let mut resume: Option<usize> = None;
    while i < points.len() {
        let c = points[i];
        let prev = i.checked_sub(1).map(|j| points[j]);
        let next = points.get(i + 1).copied();
        // Crossings are in order, so the runs have no negative length.
        let length = c.pos as usize - prev.map_or(0, |p| p.pos as usize);
        if min_area <= c.area.abs() && min_len <= length {
            i += 1;
            continue;
        }
        let mut at = i;
        match next {
            None => {
                if prev.is_some() {
                    points.remove(i - 1);
                    at = i - 1;
                }
            }
            Some(next) => {
                let next_len = next.pos as usize - c.pos as usize;
                let next_small = next_len < min_len || next.area.abs() < min_area;
                if next_small && next_len < length {
                    resume.get_or_insert(i);
                    i += 1;
                    continue;
                }
                if let Some(prev) = prev {
                    points[i + 1].area = prev.area + next.area;
                    points.remove(i - 1);
                    at = i - 1;
                }
            }
        }
        points.remove(at);
        i = resume.take().unwrap_or(at);
    }
}

/// What becomes of a crossing when it is moved into the unstable run next to it.
enum Shift {
    /// It stays, at this position.
    To(f64),
    /// Unstable run too short: drops with the previous crossing.
    DropWithPrevious,
    /// The same, with its next one.
    DropWithNext,
}

/// A crossing moves into the unstable run next to it while the curve stays above this...
const NEARLY_STABLE: f64 = 0.7;
/// ...and the cents stay within this many of the stable side.
const MAX_MOVE_CENTS: f64 = 30.0;
/// A crossing moved closer than this (grid points) to its neighbor goes with it.
const MIN_MOVED_RUN_POINTS: usize = MIN_RUN_POINTS / 2;

/// Where a crossing rising into stability at `u0` moves back to (not before `prev_pos`), or `None`.
fn move_back(u0: usize, x: &[f64], cents: &[f64], prev_pos: usize) -> Option<Shift> {
    let reference = cents[u0.checked_sub(1)?];
    let mut shift = None;
    for u in (0..u0).rev() {
        if x[u] <= NEARLY_STABLE || (cents[u] - reference).abs() >= MAX_MOVE_CENTS {
            break;
        }
        if u < prev_pos + MIN_MOVED_RUN_POINTS {
            return Some(Shift::DropWithPrevious);
        }
        shift = Some(Shift::To(u as f64 + 0.5));
    }
    shift
}

/// Where a crossing falling out of stability at `u0` moves forward to (not past `next_pos`), or
/// `None`.
fn move_forward(u0: usize, x: &[f64], cents: &[f64], next_pos: usize) -> Option<Shift> {
    let n = x.len();
    if u0 >= n || x[u0] <= NEARLY_STABLE {
        return None;
    }
    let reference = cents[if u0 > 2 { u0 - 2 } else { u0 }];
    let mut shift = None;
    for u in u0 + 1.. {
        if (cents[u - 1] - reference).abs() >= MAX_MOVE_CENTS {
            break;
        }
        if next_pos < u + MIN_MOVED_RUN_POINTS {
            return Some(Shift::DropWithNext);
        }
        shift = Some(Shift::To(u as f64 + 0.5));
        if u >= n || x[u] <= NEARLY_STABLE {
            break;
        }
    }
    shift
}

/// Moves crossings into the neighboring unstable run while the curve `x` stays nearly stable.
fn move_crossings(points: Vec<Crossing>, x: &[f64], cents: &[f64]) -> Vec<Crossing> {
    let mut out: Vec<Crossing> = Vec::with_capacity(points.len());
    let mut input = points.into_iter().peekable();
    while let Some(c) = input.next() {
        let u0 = c.pos as usize;
        let shift = if c.area <= 0.0 {
            move_back(u0, x, cents, out.last().map_or(0, |p| p.pos as usize))
        } else {
            move_forward(u0, x, cents, input.peek().map_or(x.len(), |p| p.pos as usize))
        };
        match shift.unwrap_or(Shift::To(c.pos)) {
            Shift::To(pos) => out.push(Crossing { pos, ..c }),
            Shift::DropWithPrevious => {
                out.pop();
            }
            Shift::DropWithNext => {
                input.next();
            }
        }
    }
    out
}

/// The pitch stability of a tracked block.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Stability {
    /// Per grid point: inside a stable run.
    pub(super) stable: Vec<bool>,
    /// The smoothed stability curve the runs were found on.
    pub(super) curve: Vec<f64>,
}

/// Stability before smoothing: per point, the root of the quality (fixed when inactive) times the
/// pitch steadiness since the previous point (full at the first).
fn raw_stability(quality: &[f64], cents: &[f64], mask: &[bool]) -> Vec<f64> {
    let max_change = MAX_CENTS_PER_MS * 1000.0 / GRID_RATE;
    (0..quality.len())
        .map(|k| {
            let steadiness = match k.checked_sub(1) {
                None => 1.0,
                Some(prev) => {
                    let change = (cents[k] - cents[prev]).abs().min(max_change);
                    (1.0 - change * STABILITY_LOSS_PER_CENT).max(0.0)
                }
            };
            let q = if mask[k] { quality[k] } else { INACTIVE_QUALITY };
            (steadiness * q).sqrt()
        })
        .collect()
}

/// Stable runs of a tracked block, from quality, cents change between grid points and the mask.
pub(super) fn stability(quality: &[f64], cents: &[f64], mask: &[bool]) -> Stability {
    let n = quality.len();
    if n == 0 {
        return Stability { stable: Vec::new(), curve: Vec::new() };
    }
    let curve = smooth_one_pole(&raw_stability(quality, cents, mask), 5.0, PoleEdge::Hold, Passes::ForwardBackward);
    let (mut points, total) = crossings(&curve);
    merge_short(&mut points);
    let points = move_crossings(points, &curve, cents);
    // A run ending at a crossing is unstable when its area is negative. The tail past the last
    // crossing is unstable when that crossing ended a stable run.
    let mut stable = vec![true; n];
    let mut run_start = 0usize;
    for c in &points {
        let end = c.pos as usize;
        if c.area < 0.0 && run_start < end {
            stable[run_start..end.min(n)].fill(false);
        }
        run_start = end;
    }
    match points.last() {
        None if total < 0.0 => stable.fill(false),
        Some(&Crossing { pos, area }) if area > 0.0 && (pos as usize) < n => stable[pos as usize..].fill(false),
        _ => {}
    }
    Stability { stable, curve }
}

/// The quality where the pitch is stable, and 0 where it is not.
pub(super) fn stable_quality(quality: &[f64], stable: &[bool]) -> Vec<f64> {
    quality.iter().zip(stable).map(|(&q, &s)| if s { q } else { 0.0 }).collect()
}

/// The period smoothed in pieces, split at the largest jump (over [`MIN_PERIOD_JUMP`]) near each
/// strong attack. Returns the period and its cents.
pub(super) fn smooth_period(sr: f64, period: &[f64], strong_attacks: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let t = PERIOD_SMOOTHING;
    let mut p = period.to_vec();
    let mut piece_start = 0usize;
    for &attack in strong_attacks {
        if let Ok(at) = usize::try_from(grid_point(attack))
            && at > 5
            && at + 5 < p.len()
        {
            let (mut largest, mut jump) = (MIN_PERIOD_JUMP, None);
            for k in at - 4..at + 5 {
                let d = (p[k] - p[k - 1]).abs();
                if d > largest {
                    largest = d;
                    jump = Some(k);
                }
            }
            if let Some(jump) = jump {
                if piece_start < jump {
                    let sm = smooth_one_pole(&p[piece_start..jump], t, PoleEdge::Hold, Passes::ForwardBackward);
                    p[piece_start..jump].copy_from_slice(&sm);
                }
                piece_start = jump;
            }
        }
    }
    let sm = smooth_one_pole(&p[piece_start..], t, PoleEdge::Hold, Passes::ForwardBackward);
    p[piece_start..].copy_from_slice(&sm);
    let cents = cents_of_period(sr, &p);
    (p, cents)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::segments::SegmentKind;
    use std::f64::consts::TAU;

    fn at(pos: f64, area: f64) -> Crossing {
        Crossing { pos, area }
    }

    fn positions(points: &[Crossing]) -> Vec<f64> {
        points.iter().map(|c| c.pos).collect()
    }

    #[test]
    fn crossings_end_the_runs_with_their_areas() {
        let (points, total) = crossings(&[0.8, 0.8, 0.5, 0.5, 0.9]);
        assert_eq!(positions(&points), [2.5, 4.5]);
        assert!((points[0].area - 0.1).abs() < 1e-6 && (points[1].area + 0.5).abs() < 1e-6, "{points:?}");
        assert!((total + 0.25).abs() < 1e-6, "{total}");
    }

    #[test]
    fn short_or_small_runs_merge_into_their_neighbors() {
        // Runs of 20 points with areas of 1 are kept.
        let mut points = vec![at(20.5, 1.0), at(40.5, -1.0), at(60.5, 1.0)];
        merge_short(&mut points);
        assert_eq!(points, [at(20.5, 1.0), at(40.5, -1.0), at(60.5, 1.0)]);
        // A run of 5 points, or one of too little area, goes: the runs either side of it merge,
        // with the sum of their areas.
        for middle in [at(25.5, -0.5), at(40.5, -0.05)] {
            let mut points = vec![at(20.5, 1.0), middle, at(60.5, 2.0)];
            merge_short(&mut points);
            assert_eq!(points, [at(60.5, 3.0)], "{middle:?}");
        }
        // A short last run takes the crossing before it along.
        let mut points = vec![at(20.5, 1.0), at(40.5, -1.0), at(45.5, 0.5)];
        merge_short(&mut points);
        assert_eq!(points, [at(20.5, 1.0)]);
        // When the run after a short one is shorter still, that one goes first.
        let mut points = vec![at(20.5, 1.0), at(28.5, -0.5), at(31.5, 0.5), at(60.5, -2.0), at(80.5, 1.0)];
        merge_short(&mut points);
        assert_eq!(points, [at(20.5, 1.0), at(60.5, -2.5), at(80.5, 1.0)]);
    }

    /// A stability curve of `n` points: stable (0.9) over `stable`, nearly stable (0.72) over
    /// `near`, and unstable (0.5) elsewhere.
    fn curve(n: usize, stable: std::ops::Range<usize>, near: std::ops::Range<usize>) -> Vec<f64> {
        let mut x = vec![0.5; n];
        x[near].fill(0.72);
        x[stable].fill(0.9);
        x
    }

    #[test]
    fn crossings_move_into_the_nearly_stable_points_next_to_them() {
        let flat = vec![0.0; 100];
        // Falling out of stability at 50: forward through the nearly stable points, to just past
        // the first unstable one.
        let x = curve(100, 0..50, 50..55);
        assert_eq!(positions(&move_crossings(vec![at(50.5, 1.0)], &x, &flat)), [55.5]);
        // Rising into stability at 50: back through the nearly stable points.
        let x = curve(100, 50..100, 45..50);
        assert_eq!(positions(&move_crossings(vec![at(50.5, -1.0)], &x, &flat)), [45.5]);
        // A change of 30 cents or more from the stable side stops the move.
        let x = curve(100, 0..50, 50..60);
        let cents: Vec<f64> = (0..100).map(|k| if k >= 53 { 40.0 } else { 0.0 }).collect();
        assert_eq!(positions(&move_crossings(vec![at(50.5, 1.0)], &x, &cents)), [53.5]);
        // A crossing that would come within half a minimum run of its neighbor goes with it.
        let x = curve(100, 0..50, 50..60);
        assert!(move_crossings(vec![at(50.5, 1.0), at(54.5, -1.0)], &x, &flat).is_empty());
        let x = curve(100, 0..10, 11..14);
        assert!(move_crossings(vec![at(10.5, 1.0), at(14.5, -1.0)], &x, &flat).is_empty());
    }

    #[test]
    fn a_wavering_pitch_is_unstable() {
        // Full quality throughout; the cents jump by 60 between points over 100..160.
        let n = 300;
        let cents: Vec<f64> = (0..n).map(|k| if (100..160).contains(&k) && k % 2 == 1 { 60.0 } else { 0.0 }).collect();
        let Stability { stable, curve } = stability(&vec![1.0; n], &cents, &vec![true; n]);
        assert_eq!(curve.len(), n);
        assert!(stable[..90].iter().all(|&s| s), "before");
        assert!(stable[110..150].iter().all(|&s| !s), "during");
        assert!(stable[175..].iter().all(|&s| s), "after");
        // A steady pitch is stable at full quality, and unstable at a low one.
        assert!(stability(&vec![1.0; n], &vec![0.0; n], &vec![true; n]).stable.iter().all(|&s| s));
        assert!(stability(&vec![0.3; n], &vec![0.0; n], &vec![true; n]).stable.iter().all(|&s| !s));
        assert_eq!(stable_quality(&[0.5, 0.7], &[true, false]), [0.5, 0.0]);
    }

    #[test]
    fn an_inactive_point_counts_the_inactive_quality_wherever_it_is() {
        // Inside a silence every point, the first too, counts the inactive quality: a flat curve.
        let n = 50;
        let Stability { curve, .. } = stability(&vec![1.0; n], &vec![0.0; n], &vec![false; n]);
        let want = INACTIVE_QUALITY.sqrt();
        assert!(curve.iter().all(|&v| (v - want).abs() < 1e-6), "{curve:?}");
    }

    #[test]
    fn a_tone_is_tracked_at_its_period() {
        let sr = 44100.0;
        let hz = 220.0;
        let samples: Vec<f64> = (0..44100)
            .map(|i| {
                let t = TAU * hz * f64::from(i) / sr;
                0.5 * t.sin() + 0.2 * (2.0 * t).sin()
            })
            .collect();
        let n_points = 442;
        let block = Block { samples: &samples, sr, n_points, frame_step: 1024.0 / sr, n_frames: 43 };
        // The segment's pitch is a little off; the walk finds the tone's.
        let mut seg = Segment::new(0.1, 0.9, SegmentKind::Pitched);
        seg.pitch = Some(SegmentPitch { f0: 215.0, anchor: 0.5 });
        let first_quality = vec![-0.25; n_points];
        let TrackedPeriods { period, quality, cents } = track_periods(&block, 215.0, &[seg], &first_quality);
        assert_eq!((period.len(), quality.len(), cents.len()), (n_points, n_points, n_points));
        let want = sr / hz;
        for g in 60..380 {
            assert!((period[g] - want).abs() < 0.01 * want, "point {g}: {} vs {want}", period[g]);
            assert!(quality[g] > 0.9, "point {g}: quality {}", quality[g]);
        }
        // Outside the segment the period holds, and the quality is the first track's, unsigned.
        assert!(period[..44].iter().all(|&p| p == period[44]) && period[397..].iter().all(|&p| p == period[396]));
        assert!(quality[..44].iter().chain(&quality[397..]).all(|&q| q == 0.25));
        // Without segments, the block holds the given pitch.
        let none = track_periods(&block, 200.0, &[], &first_quality);
        assert!(none.period.iter().all(|&p| p == (sr / 200.0)));
        assert!(none.quality.iter().all(|&q| q == VOICED_Q));
    }
}
