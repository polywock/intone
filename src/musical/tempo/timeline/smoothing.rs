//! Smoothing passes: re-grid anchors, smooth their times, prune collinear anchors.

use std::iter::successors;
use std::ops::Range;

use super::Timeline;
use super::editing::{BeatRange, ClosedBeatRange};
use crate::dsp::{FirEdge, smooth_hann};
use crate::error::{Error, Result};
use crate::musical::tempo::QuarterAnchor;
use crate::rational::Rational32;
use crate::rational::RoundMode;

/// Interval ratio range (across a boundary) where tempo is continuous; the boundary is dropped.
const CONTINUOUS_LO: f64 = 0.9;
const CONTINUOUS_HI: f64 = 1.0 / CONTINUOUS_LO;
/// Max slope difference (s per quarter, scaled by average tempo) for collinear anchors.
const SLOPE_TOLERANCE: f64 = 0.05;
/// Hann smoothing span (grid steps) in [`Timeline::reanalyze_range`].
const SMOOTH_SPAN: usize = 2;
/// Shortest stretch (beats) [`Timeline::reanalyze_range`] works on.
const MIN_REANALYSIS_BEATS: i32 = 3;
/// Beats past the last anchor that [`Timeline::refine`] lays anchors on.
const REFINE_TAIL_BEATS: i32 = 4;
/// Anchors at each end over which a re-grid fades into the old timeline.
const BLEND_ANCHORS: usize = 8;
/// 5-tap kernel `[1, 2, 3, 2, 1] / 9` for anchor times.
pub(super) const FIVE_TAP: [f64; 5] = [1.0 / 9.0, 2.0 / 9.0, 3.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0];

/// `t[j]` smoothed with [`FIVE_TAP`].
pub(super) fn five_tap(t: &[f64], j: usize) -> f64 {
    t[j - 2..=j + 2].iter().zip(&FIVE_TAP).map(|(t, w)| t * w).sum()
}

/// `t[j]` smoothed with `[1, 2, 1] / 4`.
fn three_tap(t: &[f64], j: usize) -> f64 {
    t[j - 1] * 0.25 + t[j] * 0.5 + t[j + 1] * 0.25
}

/// `times` with each inner value smoothed by `tap`, except next to a boundary.
fn smoothed_off_bounds(times: &[f64], on_bound: &[bool], tap: impl Fn(&[f64], usize) -> f64) -> Vec<f64> {
    let mut smoothed = times.to_vec();
    for j in 1..times.len().saturating_sub(1) {
        if !on_bound[j - 1..=j + 1].contains(&true) {
            smoothed[j] = tap(times, j);
        }
    }
    smoothed
}

/// `steps + 1` times from `t0` to `t1`, tempo changing by `ratio` overall.
fn interval_times(t0: f64, t1: f64, ratio: f64, steps: usize) -> Vec<f64> {
    if ratio == 1.0 {
        let step = (t1 - t0) / steps as f64;
        let mut times: Vec<f64> = successors(Some(t0), |t| Some(t + step)).take(steps).collect();
        times.push(t1);
        return times;
    }
    // Each interval is `growth` times the last; offsets are then scaled to the span.
    let growth = ratio.powf(1.0 / steps as f64);
    let mut offsets = Vec::with_capacity(steps + 1);
    let (mut offset, mut tempo) = (0.0f64, 1.0f64);
    for _ in 0..=steps {
        offsets.push(offset);
        offset += 1.0 / tempo;
        tempo *= growth;
    }
    let scale = (t1 - t0) / offsets[steps];
    offsets.iter().map(|o| scale * o + t0).collect()
}

/// Which neighbor's tempo change a grid interval's sub-steps follow.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Trend {
    /// Local tempo extremum: even sub-steps.
    Flat,
    Left,
    Right,
}

/// [`Trend`] of interval `i` (log tempi `y`): the side whose linear extrapolation predicts `y[i]`
/// better (left on a tie); right near the ends.
fn trend(quarters: &[Rational32], y: &[f64], i: usize) -> Trend {
    if i < 2 || i + 2 >= quarters.len() {
        return Trend::Right;
    }
    if (y[i] > y[i - 1] && y[i] > y[i + 1]) || (y[i] < y[i - 1] && y[i] < y[i + 1]) {
        return Trend::Flat;
    }
    let x = |k: usize| quarters[k].to_f64();
    let from_left = ((y[i - 1] - y[i - 2]) / (x(i - 1) - x(i - 2))) * (x(i) - x(i - 1)) + y[i - 1];
    let from_right = y[i + 1] - ((y[i + 2] - y[i + 1]) / (x(i + 2) - x(i + 1))) * (x(i + 1) - x(i));
    if (from_right - y[i]).abs() >= (y[i] - from_left).abs() { Trend::Left } else { Trend::Right }
}

/// Half-beat grid of a re-grid (see [`Timeline::regrid_and_smooth`]).
struct HalfBeatGrid {
    quarters: Vec<Rational32>,
    times: Vec<f64>,
    on_bound: Vec<bool>,
    /// Tempo of each interval; the last repeated for the final point.
    bpm: Vec<f64>,
    log_bpm: Vec<f64>,
    /// Index of the range's first quarter.
    first: usize,
}

impl HalfBeatGrid {
    /// Time ratio interval `i`'s sub-steps change by: even at boundaries and extrema, else follows
    /// the [`Trend`].
    fn step_ratio(&self, i: usize) -> f64 {
        if self.on_bound[i] || self.on_bound[i + 1] {
            return 1.0;
        }
        match trend(&self.quarters, &self.log_bpm, i) {
            Trend::Flat => 1.0,
            Trend::Right => self.bpm[i + 1] / self.bpm[i],
            // Needs an interval on its left.
            Trend::Left => self.bpm[i] / self.bpm[i - 1],
        }
    }
}

impl Timeline {
    /// Anchors on `quarters` at the current times.
    fn anchors_at(&self, quarters: impl IntoIterator<Item = Rational32>) -> Vec<QuarterAnchor> {
        quarters.into_iter().map(|quarter| QuarterAnchor { quarter, time: self.time_at(quarter) }).collect()
    }

    /// Replaces the anchors from the first to the last of `new` with `new`.
    fn replace_span(&mut self, new: Vec<QuarterAnchor>) -> Result<()> {
        let (Some(first), Some(last)) = (new.first(), new.last()) else { return Ok(()) };
        let range = self.anchors_in(first.quarter, last.quarter);
        self.replace_anchors(range, new)
    }

    /// Replaces the anchors on the whole beats of `range` with one per beat.
    fn resample_on_beats(&mut self, range: ClosedBeatRange) -> Result<()> {
        let (first, last) = (range.first.floor(), range.last.ceil());
        let beats = successors(Some(first), |&b| Some(b + 1)).take_while(|&b| b <= last);
        let new = self.anchors_at(beats.map(|b| self.beats_to_quarters(b)));
        self.replace_span(new)
    }

    /// Whole beats a re-grid of `range` covers (rounded out); `None` for two or fewer.
    fn regrid_extent(&self, range: BeatRange) -> Option<(Rational32, Rational32)> {
        let range = self.complete_range(range)?;
        (range.last > range.first + 1).then(|| (range.first.floor(), range.last.ceil()))
    }

    /// Re-lays the anchors of `range` on the [`STEP`](Self::STEP) grid with smoothed tempo.
    ///
    /// Each half beat is split by the tempo change on the better-extrapolating side (even at
    /// extrema and boundaries). New times are smoothed again and faded into the old over
    /// [`BLEND_ANCHORS`].
    pub(super) fn regrid_and_smooth(&mut self, range: BeatRange) -> Result<()> {
        let Some((first, last)) = self.regrid_extent(range) else {
            return Ok(());
        };
        let (start, end) = (self.beats_to_quarters(first), self.beats_to_quarters(last));
        let grid = self.half_beat_grid(start, end)?;
        let mut new = self.lay_steps(&grid, start, end)?;
        self.drop_continuous_boundaries(&new);
        self.smooth_anchor_times(&mut new);
        self.blend_regrid_ends(&mut new);
        self.replace_span(new)
    }

    /// Half-beat grid from `start` to `end`, with a margin of about three quarters each side.
    fn half_beat_grid(&self, start: Rational32, end: Rational32) -> Result<HalfBeatGrid> {
        let half_beat = self.beat_length((start + end) / 2) / 2;
        let margin_steps = (3 / half_beat).round(RoundMode::HalfAway);
        let margin = half_beat * margin_steps;
        let quarters: Vec<Rational32> =
            successors(Some(start - margin), |&q| Some(q + half_beat)).take_while(|&q| q <= end + margin).collect();
        let on_bound: Vec<bool> = quarters.iter().map(|&q| self.bounds.contains(q)).collect();
        let raw_times: Vec<f64> = quarters.iter().map(|&q| self.time_at(q)).collect();
        let times = smoothed_off_bounds(&raw_times, &on_bound, three_tap);
        let mut bpm: Vec<f64> = quarters
            .windows(2)
            .zip(times.windows(2))
            .map(|(q, t)| ((q[1] - q[0]).to_f64() * 60.0) / (t[1] - t[0]))
            .collect();
        let Some(&last_bpm) = bpm.last() else {
            return Err(Error::invariant("smoothing: a re-grid of fewer than two points"));
        };
        bpm.push(last_bpm);
        let log_bpm = bpm.iter().map(|&v| v.ln()).collect();
        let first =
            usize::try_from(margin_steps).map_err(|_| Error::invariant("smoothing: a negative re-grid margin"))?;
        Ok(HalfBeatGrid { quarters, times, on_bound, bpm, log_bpm, first })
    }

    /// New anchors on the [`STEP`](Self::STEP) grid from `start` to `end`: grid times at its
    /// points, spaced by the [`Trend`] between.
    fn lay_steps(&self, grid: &HalfBeatGrid, start: Rational32, end: Rational32) -> Result<Vec<QuarterAnchor>> {
        let mut new = Vec::new();
        for i in grid.first..grid.quarters.len().saturating_sub(1) {
            let (q0, q1) = (grid.quarters[i], grid.quarters[i + 1]);
            new.push(QuarterAnchor { quarter: q0, time: grid.times[i] });
            if end <= q0 {
                return Ok(new);
            }
            let steps = ((q1 - q0) / Self::STEP).round(RoundMode::HalfAway);
            if steps < 2 {
                continue;
            }
            let inner = (1..steps).map(|m| q0 + Self::STEP * m);
            if q0 == start || q1 == end {
                new.extend(self.anchors_at(inner));
            } else {
                let times = interval_times(grid.times[i], grid.times[i + 1], grid.step_ratio(i), steps as usize);
                new.extend(inner.zip(&times[1..]).map(|(quarter, &time)| QuarterAnchor { quarter, time }));
            }
        }
        Err(Error::invariant("smoothing: re-grid index out of range"))
    }

    /// Drops region-less boundaries at inner anchors of `new` where the tempo runs on continuously.
    fn drop_continuous_boundaries(&mut self, new: &[QuarterAnchor]) {
        for w in new.windows(3) {
            let q = w[1].quarter;
            if !self.bounds.contains(q) || self.region_starting_at(q).is_some() {
                continue;
            }
            let ratio = (w[1].time - w[0].time) / (w[2].time - w[1].time);
            if ratio > CONTINUOUS_LO && ratio < CONTINUOUS_HI {
                self.bounds.remove(q);
            }
        }
    }

    /// Smooths the times of the anchors `new` away from boundaries (3 taps at the ends, 5 inside).
    fn smooth_anchor_times(&self, new: &mut [QuarterAnchor]) {
        let n = new.len();
        let times: Vec<f64> = new.iter().map(|a| a.time).collect();
        let on_bound: Vec<bool> = new.iter().map(|a| self.bounds.contains(a.quarter)).collect();
        let tap = |t: &[f64], j: usize| if j == 1 || j == n - 2 { three_tap(t, j) } else { five_tap(t, j) };
        for (a, t) in new.iter_mut().zip(smoothed_off_bounds(&times, &on_bound, tap)) {
            a.time = t;
        }
    }

    /// Fades the re-gridded anchors `new` into the old timeline over [`BLEND_ANCHORS`] at each end.
    /// An end on a boundary keeps the old time.
    fn blend_regrid_ends(&self, new: &mut [QuarterAnchor]) {
        let n = new.len();
        let fade_len = (n / 2).min(BLEND_ANCHORS);
        for from_last in [false, true] {
            // Index of the `u`-th anchor from this end.
            let at = |u: usize| if from_last { n - 1 - u } else { u };
            let end = &mut new[at(0)];
            if self.bounds.contains(end.quarter) {
                end.time = self.time_at(end.quarter);
                continue;
            }
            for u in 0..fade_len {
                let a = &mut new[at(u)];
                let w = u as f64 / fade_len as f64;
                a.time = w * a.time + (1.0 - w) * self.time_at(a.quarter);
            }
        }
    }

    /// Removes inner anchors of runs whose slope stays within [`SLOPE_TOLERANCE`] of the first
    /// segment, keeping run ends and [`is_fixed`](Self::is_fixed) anchors.
    pub(super) fn prune_collinear(&mut self) -> Result<()> {
        let tolerance = SLOPE_TOLERANCE / self.average_tempo();
        let mut i = 1;
        while i + 3 <= self.anchors.len() {
            if self.is_fixed(self.anchors[i].quarter) || self.is_fixed(self.anchors[i + 1].quarter) {
                i += 1;
                continue;
            }
            let end = self.collinear_run_end(i, tolerance);
            if end >= i + 3 {
                self.splice_anchors(i + 1..end - 1, [])?;
                i += 2;
            } else {
                i = end;
            }
        }
        Ok(())
    }

    /// End of the run from anchor `start`: anchors `start + 1 .. end` continue its slope within
    /// `tolerance`; stops before a fixed anchor.
    fn collinear_run_end(&self, start: usize, tolerance: f64) -> usize {
        let slope = |a: &QuarterAnchor, b: &QuarterAnchor| (b.time - a.time) / (b.quarter - a.quarter).to_f64();
        let origin = &self.anchors[start];
        let mut end = start + 1;
        while end + 1 < self.anchors.len() {
            let (a, b) = (&self.anchors[end], &self.anchors[end + 1]);
            if self.is_fixed(b.quarter) || (slope(a, b) - slope(origin, a)).abs() > tolerance {
                break;
            }
            end += 1;
        }
        end
    }

    /// Final clean-up: anchors on every beat, re-gridded, collinear anchors pruned.
    pub(crate) fn refine(&mut self) -> Result<()> {
        if self.anchors.len() < 3 {
            return Ok(());
        }
        let first = self.quarters_to_beats(self.first_anchor().quarter);
        let last = self.quarters_to_beats(self.last_anchor().quarter) + REFINE_TAIL_BEATS;
        let range = ClosedBeatRange { first, last };
        self.resample_on_beats(range)?;
        self.regrid_and_smooth(range.into())?;
        self.prune_collinear()
    }

    /// Reanalyzes the tempo of `range` (widened to [`MIN_REANALYSIS_BEATS`]): drops its free
    /// boundaries, lays and smooths anchors on its beats, re-grids with two beats more each side,
    /// prunes collinear anchors.
    pub(super) fn reanalyze_range(&mut self, range: BeatRange) -> Result<()> {
        let Some(range) = self.complete_range(range) else {
            return Ok(());
        };
        let range = range.widened_to(MIN_REANALYSIS_BEATS);
        self.prune_boundaries(range.into());
        let (first, last) = (range.first, range.last + 1);
        let beats = self.lay_beats_around(first, last)?;
        self.smooth_region_anchors(beats)?;
        self.regrid_and_smooth(BeatRange::new(first - 2, last + 2))?;
        self.prune_collinear()
    }

    /// Lays anchors on the beats `first..=last` (plus margin); returns their indices.
    fn lay_beats_around(&mut self, first: Rational32, last: Rational32) -> Result<Range<usize>> {
        self.resample_on_beats(ClosedBeatRange { first, last })?;
        for b in [last + 3, last + 2, last + 1, first - 2, first - 1] {
            self.ensure_anchor(self.beats_to_quarters(b))?;
        }
        Ok(self.anchors_in(self.beats_to_quarters(first), self.beats_to_quarters(last)))
    }

    /// Hann-smooths the anchor times in `range`, region by region (see [`hann_smooth_times`]).
    fn smooth_region_anchors(&mut self, range: Range<usize>) -> Result<()> {
        if range.len() < 3 {
            return Ok(());
        }
        let mut start = range.start;
        while start < range.end {
            let quarter = self.anchors[start].quarter;
            let next_region = self.region_containing(quarter).and_then(|i| self.regions.get(i + 1));
            let end = next_region
                .map_or(range.end, |r| start + self.anchors[start..range.end].partition_point(|a| a.quarter < r.start));
            hann_smooth_times(&mut self.anchors[start..end])?;
            start = end;
        }
        Ok(())
    }
}

/// Hann-smooths the times of `anchors` (one region) over [`SMOOTH_SPAN`] grid steps. Uneven anchors
/// are smoothed on a grid fine enough to hold them all, gaps filled linearly.
fn hann_smooth_times(anchors: &mut [QuarterAnchor]) -> Result<()> {
    if anchors.len() < 3 {
        return Ok(());
    }
    let gaps: Vec<Rational32> = anchors.windows(2).map(|w| w[1].quarter - w[0].quarter).collect();
    if gaps.iter().all(|&g| g == gaps[0]) {
        let times: Vec<f64> = anchors.iter().map(|a| a.time).collect();
        for (a, t) in anchors.iter_mut().zip(smooth_times(&times, SMOOTH_SPAN as f64)) {
            a.time = t;
        }
        return Ok(());
    }
    // Finest grid holding every anchor: LCM of the gaps' denominators.
    let den = gaps
        .iter()
        .try_fold(1, |acc, g| lcm(acc, g.den()))
        .ok_or_else(|| Error::invariant("smoothing: the anchors need too fine a smoothing grid"))?;
    let origin = anchors[0].quarter;
    let grid_index = |q: Rational32, mode: RoundMode| usize::try_from(((q - origin) * den).round(mode)).ok();
    let last = grid_index(anchors[anchors.len() - 1].quarter, RoundMode::Floor)
        .ok_or_else(|| Error::invariant("smoothing: a negative smoothing grid size"))?;
    let mut grid = vec![None; last + 1];
    let mut points = Vec::with_capacity(anchors.len());
    for a in anchors.iter() {
        let i = grid_index(a.quarter, RoundMode::HalfUp)
            .filter(|&i| i <= last)
            .ok_or_else(|| Error::invariant("smoothing: anchor off the smoothing grid"))?;
        grid[i] = Some(a.time);
        points.push(i);
    }
    let smoothed = smooth_times(&fill_gaps(&grid)?, f64::from(den) * SMOOTH_SPAN as f64);
    for (a, i) in anchors.iter_mut().zip(points) {
        a.time = smoothed[i];
    }
    Ok(())
}

/// LCM of two positive numbers; `None` on overflow.
fn lcm(a: i32, b: i32) -> Option<i32> {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    (a / x).checked_mul(b)
}

/// `times` Hann-smoothed over `width` points, faded in at the ends (see [`fade_ends`]).
fn smooth_times(times: &[f64], width: f64) -> Vec<f64> {
    let mut smoothed = smooth_hann(times, width, FirEdge::Odd);
    if SMOOTH_SPAN < times.len() {
        fade_ends(&mut smoothed, times, SMOOTH_SPAN);
    }
    smoothed
}

/// `grid` with each run of gaps filled linearly.
fn fill_gaps(grid: &[Option<f64>]) -> Result<Vec<f64>> {
    let mut known = grid.iter().enumerate().filter_map(|(i, v)| Some((i, (*v)?)));
    let Some((0, first)) = known.next() else {
        return Err(Error::invariant("smoothing: a gap at the start of the smoothing grid"));
    };
    let mut filled = Vec::with_capacity(grid.len());
    filled.push(first);
    let mut before = (0, first);
    for (i, value) in known {
        let n = i - before.0;
        let step = (value - before.1) / n as f64;
        filled.extend(successors(Some(before.1), |t| Some(t + step)).skip(1).take(n - 1));
        filled.push(value);
        before = (i, value);
    }
    if filled.len() < grid.len() {
        return Err(Error::invariant("smoothing: a gap at the end of the smoothing grid"));
    }
    Ok(filled)
}

/// Fades the first and last `span` values of `smoothed` in from `original`.
fn fade_ends(smoothed: &mut [f64], original: &[f64], span: usize) {
    let last = smoothed.len() - 1;
    for u in 0..span {
        let w = (u + 1) as f64 / (span + 1) as f64;
        for k in [u, last - u] {
            smoothed[k] = w * smoothed[k] + (1.0 - w) * original[k];
        }
    }
}

#[cfg(test)]
mod tests;
