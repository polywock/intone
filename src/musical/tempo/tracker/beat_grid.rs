//! The beat grid: bridges 2:1 and 3:2 tempo changes with synthetic beats, cleans segment edges,
//! smooths and straightens beat times, and turns the beats into quarter anchors and regions.

use super::arena::TrackerArena;
use super::courses::PeriodTracks;
use super::math::folded_ratio;
use super::segments::{SegmentPlan, TempoSegment, by_beat_count_desc};
use super::types::{Beat, BeatId, OnsetSpan, RangeId, Subdivision};
use crate::dsp::{FirEdge, smooth_hann, upper_median};
use crate::error::{Error, Result};
use crate::musical::tempo::{QuarterAnchor, TempoRegion};
use crate::rational::Rational32;
use crate::util::index::signed;

/// A tempo change is bridged only when the middle segment's period differs by more than this.
const MIN_BRIDGE_RATIO: f64 = 1.1;
/// Ranges qualify as double (or 3:2) tempo when their period ratio is this close to it.
const RATIO_TOLERANCE: f64 = 0.1;
/// The step of a double-tempo bridge, in periods of the chosen course.
const DOUBLE_TEMPO_STEP: f64 = 0.5;
/// The step of a 3:2 bridge, in periods of the chosen course.
const THREE_HALVES_STEP: f64 = 2.0 / 3.0;
/// Relative period difference below which two courses count as the same tempo.
const SAME_TEMPO_TOLERANCE: f64 = 0.05;
/// Two courses are adjacent when the second starts less than this long after the first ends.
const MAX_COURSE_GAP_S: f64 = 0.8;
/// Weight and salience of a synthetic bridge beat.
const BRIDGE_BEAT_WEIGHT: f64 = 0.5;
/// A segment extended to the next drops its last beat if that lands closer than this fraction of
/// the shorter nearby step to the next segment's first beat.
const MIN_BORDER_STEP: f64 = 0.65;
/// A border beat moves to the next segment when the step after it fits the next step this many
/// times better than the step before.
const BORDER_STEP_PREFERENCE: f64 = 1.3;
/// Straight runs keep beats within this many seconds of either track end out (and at least three).
const RUN_EDGE_S: f64 = 2.0;
/// A constant tempo is fit to beats at least this many seconds from either track end (at most an
/// eighth of the beats).
const MIDDLE_MARGIN_S: f64 = 7.0;
/// Allowed off-line distance of a straight run's beats, in beat periods.
const RUN_TOLERANCE: f64 = 0.01;
/// Allowed off-line distance of a constant tempo's beats, as a multiple of [`RUN_TOLERANCE`].
const CONSTANT_TOLERANCE_FACTOR: f64 = 3.0;

/// The beats of the tracked segments as quarter anchors (one per beat) and tempo regions. A
/// constant tempo keeps only its first two beats as anchors.
#[derive(Clone, Debug)]
pub(crate) struct BeatGrid {
    pub(crate) anchors: Vec<QuarterAnchor>,
    pub(crate) regions: Vec<TempoRegion>,
}

/// The range whose period ratio is nearest a target, and the distance to that target.
#[derive(Clone, Copy, Debug)]
struct NearestRatio {
    range: RangeId,
    error: f64,
}

impl NearestRatio {
    fn within_tolerance(self) -> Option<RangeId> {
        (self.error < RATIO_TOLERANCE).then_some(self.range)
    }
}

/// The ranges at one end of a tempo change nearest to double and to 3:2 the period; `None` when no
/// range covers that end.
struct RatioRanges {
    double: Option<NearestRatio>,
    three_halves: Option<NearestRatio>,
}

impl RatioRanges {
    /// The ranges with beats covering time `t`, by the ratio of their period at `t` to `lag`.
    fn at(arena: &TrackerArena, ranges: &[RangeId], t: f64, lag: f64) -> RatioRanges {
        let ratios: Vec<(RangeId, f64)> = ranges
            .iter()
            .filter(|&&r| {
                let rr = &arena.ranges[r];
                !rr.beats.is_empty() && rr.start <= t && t <= rr.end
            })
            .map(|&r| (r, arena.lag_at(t, arena.ranges[r].course) / lag))
            .collect();
        // `min_by` keeps the first of equal minima.
        let nearest = |target: f64| {
            ratios
                .iter()
                .map(|&(range, q)| NearestRatio { range, error: (q - target).abs() })
                .min_by(|a, b| a.error.total_cmp(&b.error))
        };
        RatioRanges { double: nearest(2.0), three_halves: nearest(1.5) }
    }
}

/// How to bridge a tempo change between `t0` (end of the segment before) and `t2` (start of the
/// segment after).
struct BridgePlan {
    t0: f64,
    t2: f64,
    /// The bridge's beat step, in periods of the chosen range's course.
    factor: f64,
    chosen: RangeId,
    /// The double-tempo ranges at `t0` and `t2`.
    left: RangeId,
    right: RangeId,
}

/// A bridge for segments `j..=j + 2` when the middle one is on another course at a clearly
/// different tempo that the third does not continue, and double-tempo (or 3:2) ranges exist on
/// both sides.
fn plan_bridge(arena: &TrackerArena, segments: &[TempoSegment], ranges: &[RangeId], j: usize) -> Option<BridgePlan> {
    let [before, middle, after] = [j, j + 1, j + 2].map(|k| &segments[k].beats);
    if before.len() < 3 {
        return None;
    }
    let course_of = |k: usize| arena.ranges[segments[k].source].course;
    let (before_course, middle_course) = (course_of(j), course_of(j + 1));
    if before_course == middle_course {
        return None;
    }
    // Both ratios are to the period at the second-last beat before the change.
    let reference_lag = arena.lag_at(arena.time(before[before.len() - 2]), before_course);
    let middle_ratio = folded_ratio(arena.lag_at(arena.time(middle[middle.len() / 2]), middle_course), reference_lag);
    if middle_ratio <= MIN_BRIDGE_RATIO || after.len() < 3 {
        return None;
    }
    let after_course = course_of(j + 2);
    let after_ratio = folded_ratio(arena.lag_at(arena.time(after[1]), after_course), reference_lag);
    if after_ratio >= middle_ratio || after_course == middle_course {
        return None;
    }
    let (t0, t2) = (arena.time(before[before.len() - 1]), arena.time(after[0]));
    let at0 = RatioRanges::at(arena, ranges, t0, arena.lag_at(t0, before_course));
    let at2 = RatioRanges::at(arena, ranges, t2, arena.lag_at(t2, after_course));
    // Both ratios use the same ranges, so double-tempo ranges exist whenever 3:2 ones do.
    let (left, right) = (at0.double?.range, at2.double?.range);
    let (factor, chosen) = match double_tempo_bridge(arena, &at0, &at2, t0, t2) {
        Some(range) => (DOUBLE_TEMPO_STEP, range),
        None => (THREE_HALVES_STEP, three_halves_bridge(arena, &at0, &at2)?),
    };
    Some(BridgePlan { t0, t2, factor, chosen, left, right })
}

/// The 3:2 range to step a bridge along: the left one, when both sides are on one course.
fn three_halves_bridge(arena: &TrackerArena, at0: &RatioRanges, at2: &RatioRanges) -> Option<RangeId> {
    let (left, right) = (at0.three_halves?.within_tolerance()?, at2.three_halves?.within_tolerance()?);
    (arena.ranges[left].course == arena.ranges[right].course).then_some(left)
}

/// The double-tempo range to step a bridge along: the left one if both sides share a course; on
/// two adjacent courses at the same tempo, the one whose course reaches closer to the bridge.
fn double_tempo_bridge(
    arena: &TrackerArena,
    at0: &RatioRanges,
    at2: &RatioRanges,
    t0: f64,
    t2: f64,
) -> Option<RangeId> {
    let (left, right) = (at0.double?.within_tolerance()?, at2.double?.within_tolerance()?);
    let (left_course, right_course) = (arena.ranges[left].course, arena.ranges[right].course);
    if left_course == right_course {
        return Some(left);
    }
    let left_end = arena.courses[left_course].end_time();
    let right_start = arena.courses[right_course].start_time();
    let period_ratio = arena.lag_at(left_end, left_course) / arena.lag_at(right_start, right_course);
    let same_tempo = period_ratio > 1.0 - SAME_TEMPO_TOLERANCE && period_ratio < 1.0 + SAME_TEMPO_TOLERANCE;
    let adjacent = (0.0..MAX_COURSE_GAP_S).contains(&(right_start - left_end));
    (adjacent && same_tempo).then_some(if (t2 - right_start) <= (left_end - t0) { left } else { right })
}

/// The times of a bridge's synthetic beats, strictly between `t0` and `t2`: forward from half a
/// period after `t0` if the left range is chosen, else back from half a period before `t2`, in
/// steps of `factor` periods of the chosen course.
fn bridge_times(arena: &TrackerArena, plan: &BridgePlan) -> Vec<f64> {
    let BridgePlan { t0, t2, factor, chosen, left, .. } = *plan;
    let course = arena.ranges[chosen].course;
    let step = |t: f64| factor * arena.lag_at(t, course);
    let mut times = Vec::new();
    if chosen == left {
        let mut t = t0 + arena.period_at(t0, course) * 0.5;
        while t < t2 {
            times.push(t);
            t += step(t);
        }
    } else {
        let mut t = t2 - arena.period_at(t2, course) * 0.5;
        while t > t0 {
            times.push(t);
            t -= step(t);
        }
        times.reverse();
    }
    times
}

/// Cuts the double-tempo ranges back to `t0` and `t2` (splitting one that spans both, its right
/// part keeping the right link), and fills the gap with a new unlinked range of synthetic beats.
/// `None`, changing nothing, when no beat fits in the gap.
fn build_bridge(
    arena: &mut TrackerArena,
    ranges: &mut Vec<RangeId>,
    plan: &BridgePlan,
) -> Option<(RangeId, Vec<BeatId>)> {
    let times = bridge_times(arena, plan);
    if times.is_empty() {
        return None;
    }
    let BridgePlan { t0, t2, chosen, left, mut right, .. } = *plan;
    if left == right {
        let (course, end) = (arena.ranges[left].course, arena.ranges[left].end);
        right = arena.new_range(course, Some((t2, end)));
        ranges.push(right);
        arena.link_after(left, right);
        let beats = arena.ranges[left].beats.clone();
        arena.ranges[right].beats = beats;
    }
    arena.unlink_right(left);
    arena.unlink_left(right);
    arena.ranges[left].end = t0;
    arena.ranges[right].start = t2;
    let middle = arena.new_range(arena.ranges[chosen].course, Some((t0, t2)));
    ranges.push(middle);
    let bridge_beat = |time: f64| Beat { time, weight: BRIDGE_BEAT_WEIGHT, salience: BRIDGE_BEAT_WEIGHT };
    let new_beats: Vec<BeatId> = times.into_iter().map(|t| arena.new_beat(bridge_beat(t))).collect();
    arena.ranges[middle].beats.clone_from(&new_beats);
    Some((middle, new_beats))
}

/// Bridges one tempo change, trying segments by beat count (most first) as the first or last of a
/// triple. `done` marks middle segments that are already bridges. True if a bridge was built.
fn bridge_once(
    arena: &mut TrackerArena,
    segments: &mut [TempoSegment],
    ranges: &mut Vec<RangeId>,
    done: &mut [bool],
) -> bool {
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&a, &b| by_beat_count_desc(&segments[a], &segments[b]));
    let mut seen: Vec<usize> = Vec::new();
    for k in order {
        for j in [Some(k), k.checked_sub(2)].into_iter().flatten() {
            if j + 3 > segments.len() || done[j + 1] || seen.contains(&j) {
                continue;
            }
            seen.push(j);
            let Some(plan) = plan_bridge(arena, segments, ranges, j) else { continue };
            let Some((middle, new_beats)) = build_bridge(arena, ranges, &plan) else { continue };
            let mut bridge = TempoSegment::new(arena.time(new_beats[0]), plan.t2, middle);
            bridge.beats = new_beats;
            bridge.subdivision = segments[j].subdivision;
            segments[j + 1] = bridge;
            done[j + 1] = true;
            return true;
        }
    }
    false
}

/// Drops `seg`'s trailing beats at or after `next_first`; false when it then has too few beats
/// to keep (fewer than 2 on the way, or at most 3 at the end).
fn trim_overlap(arena: &TrackerArena, seg: &mut TempoSegment, next_first: f64) -> bool {
    loop {
        let b = &mut seg.beats;
        if b.len() < 2 {
            return false;
        }
        if arena.time(b[b.len() - 1]) < next_first {
            return b.len() > 3;
        }
        b.pop();
    }
}

/// Extends `segments[j]` by whole periods up to the next segment's first beat, dropping the last
/// beat if it then lands too close to it; false when too few beats remain.
fn extend_to_next(arena: &mut TrackerArena, segments: &mut [TempoSegment], j: usize) -> bool {
    let course = arena.ranges[segments[j].source].course;
    let (next_first, next_second) = (arena.time(segments[j + 1].beats[0]), arena.time(segments[j + 1].beats[1]));
    loop {
        let last = arena.time(segments[j].beats[segments[j].beats.len() - 1]);
        let t = last + arena.period_at(last, course);
        if t >= next_first {
            break;
        }
        let nb = arena.new_beat(Beat::at(t));
        segments[j].beats.push(nb);
    }
    let b = &mut segments[j].beats;
    if b.len() < 3 {
        return false;
    }
    let last_step = arena.time(b[b.len() - 1]) - arena.time(b[b.len() - 2]);
    let shorter_step = (next_second - next_first).min(last_step);
    if next_first - arena.time(b[b.len() - 1]) < MIN_BORDER_STEP * shorter_step {
        b.pop();
    }
    b.len() > 3
}

/// Cleans the borders between segments: removes overlaps, extends each segment to the next, and
/// moves a border beat to the next segment when that fits its steps better.
fn clean_edges(arena: &mut TrackerArena, segments: &mut Vec<TempoSegment>) {
    // Backwards, so that removing segment `j` leaves `j - 1` and its successor in place.
    for j in (0..segments.len().saturating_sub(1)).rev() {
        let next_first = arena.time(segments[j + 1].beats[0]);
        if !trim_overlap(arena, &mut segments[j], next_first) {
            segments.remove(j);
        }
    }
    for j in (0..segments.len().saturating_sub(1)).rev() {
        if !extend_to_next(arena, segments, j) {
            segments.remove(j);
        }
    }
    shift_border_beats(arena, segments);
}

/// Moves each segment's last beat to the next segment when the step after it matches the next
/// step much better than the step before it.
fn shift_border_beats(arena: &TrackerArena, segments: &mut [TempoSegment]) {
    let beats: Vec<BeatId> = segments.iter().flat_map(|s| s.beats.iter().copied()).collect();
    let beat_time = |i: usize| arena.time(beats[i]);
    for j in 0..segments.len().saturating_sub(1) {
        let last = segments[j].beats[segments[j].beats.len() - 1];
        let Some(k) = beats.iter().position(|&b| b == last).filter(|&k| k >= 1 && k + 2 < beats.len()) else {
            continue;
        };
        let step_before = beat_time(k) - beat_time(k - 1);
        let step_after = beat_time(k + 1) - beat_time(k);
        let step_next = beat_time(k + 2) - beat_time(k + 1);
        // The step after the border beat must match the next step much better than the one before.
        let off_next = (step_after - step_next).abs();
        let off_before = (step_after - step_before).abs();
        if off_before <= BORDER_STEP_PREFERENCE * off_next {
            continue;
        }
        let t = arena.time(last);
        segments[j + 1].beats.insert(0, last);
        segments[j].beats.pop();
        segments[j + 1].start = t;
        segments[j].end = t;
    }
}

/// Puts every beat on the line `t0 + d · (i - origin)`.
fn put_on_line(arena: &mut TrackerArena, beats: &[BeatId], t0: f64, d: f64, origin: usize) {
    for (&b, offset) in beats.iter().zip(-signed(origin)..) {
        arena.beats[b].time = t0 + d * offset as f64;
    }
}

/// Grows straight runs among `beats`. `mark` holds the beats already in a run or kept out of runs.
struct RunGrower<'a> {
    arena: &'a TrackerArena,
    beats: &'a [BeatId],
    mark: &'a mut [bool],
    /// How far (seconds) a beat may lie off the line and still join the run.
    tol: f64,
}

impl RunGrower<'_> {
    fn time(&self, i: usize) -> f64 {
        self.arena.time(self.beats[i])
    }

    /// The unmarked beat in `lo + 1..hi` whose neighbors best continue its step.
    fn best_fitting_beat(&self, lo: usize, hi: usize) -> Option<usize> {
        let error = |c: usize| {
            let step = self.time(c + 1) - self.time(c);
            (self.time(c + 2) - (2.0 * step + self.time(c))).abs() + (self.time(c - 1) - (self.time(c) - step)).abs()
        };
        // `min_by` keeps the first of equal minima.
        (lo + 1..hi).filter(|&c| !self.mark[c]).min_by(|&a, &b| error(a).total_cmp(&error(b)))
    }

    /// Whether every beat strictly between `a` and `b` lies within `tol` of the line through them.
    fn on_line(&self, a: usize, b: usize) -> bool {
        let t0 = self.time(a);
        let step = (self.time(b) - t0) / (b - a) as f64;
        (a + 1..b).all(|i| (self.time(i) - (t0 + step * (i - a) as f64)).abs() <= self.tol)
    }

    /// The beat next to `run` on `side`, if it can join: it lies within `lo..=hi`, is in no other
    /// run, and keeps the beats between it and the line's far end on the line.
    fn probe(&self, run: &StraightRun, side: Side, lo: usize, hi: usize) -> Result<usize, Stop> {
        let next = match side {
            Side::Left => run.start.checked_sub(1).filter(|&b| b >= lo),
            Side::Right => Some(run.end + 1).filter(|&b| b <= hi),
        };
        let next = next.filter(|&b| !self.mark[b]).ok_or(Stop::Edge)?;
        let (a, b) = match side {
            Side::Left => (next, run.line_end),
            Side::Right => (run.start, next),
        };
        if self.on_line(a, b) { Ok(next) } else { Err(Stop::OffLine(next)) }
    }

    /// Grows a run from `seed` within positions `lo..=hi`, marks its beats, and returns its first
    /// and last position.
    ///
    /// The sides take turns, right first. A side stops at an [edge](Stop::Edge) or at a beat
    /// [off the line](Stop::OffLine). An off-line right probe becomes the line's right end for
    /// later left probes; an off-line left probe ends the run.
    fn grow(&mut self, seed: usize, lo: usize, hi: usize) -> (usize, usize) {
        let mut run = StraightRun { start: seed, end: seed, line_end: seed };
        let (mut left, mut right) = (true, true);
        while left || right {
            if right {
                match self.probe(&run, Side::Right, lo, hi) {
                    Ok(next) => {
                        self.mark[run.start + 1..next].fill(true);
                        (run.end, run.line_end) = (next, next);
                    }
                    Err(Stop::Edge) => right = false,
                    Err(Stop::OffLine(next)) => {
                        right = false;
                        run.line_end = next;
                    }
                }
            }
            if left {
                match self.probe(&run, Side::Left, lo, hi) {
                    Ok(next) => {
                        self.mark[next + 1..run.line_end].fill(true);
                        run.start = next;
                    }
                    Err(Stop::Edge) => left = false,
                    Err(Stop::OffLine(_)) => break,
                }
            }
        }
        (run.start, run.end)
    }
}

/// A run being grown: positions `start..=end`, on the line from `start` to `line_end` (`end`, or
/// the off-line right probe past it).
#[derive(Clone, Copy, Debug)]
struct StraightRun {
    start: usize,
    end: usize,
    line_end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// The next beat is past the segment or in another run.
    Edge,
    /// The next beat (given) would put a beat of the run off the line.
    OffLine(usize),
}

/// A track's beats while their runs are straightened: which are `fixed` on a line, and which are
/// marked (in a run, or kept out of runs).
struct Straightening<'a> {
    beats: &'a [BeatId],
    fixed: Vec<bool>,
    mark: Vec<bool>,
    /// How far (seconds) a beat may lie off a run's line.
    tol: f64,
}

impl Straightening<'_> {
    /// Puts the beats strictly between `a` and `b` on the line through them if the run spans at
    /// least four steps. Those beats become fixed; `a` and `b` stay free.
    fn put_run_on_line(&mut self, arena: &mut TrackerArena, a: usize, b: usize) {
        let n_steps = b - a;
        if n_steps < 4 {
            return;
        }
        let beats = self.beats;
        let t0 = arena.time(beats[a]);
        let step = (arena.time(beats[b]) - t0) / n_steps as f64;
        for i in a + 1..b {
            arena.beats[beats[i]].time = t0 + step * (i - a) as f64;
        }
        self.fixed[a + 1..b].fill(true);
        (self.fixed[a], self.fixed[b]) = (false, false);
    }

    /// Grows runs within `seg` (positions `lo..=hi` of the beats) from the best-fitting unmarked
    /// beat ([`RunGrower::grow`]) and puts each on its line, until every beat of the segment is
    /// marked.
    fn straighten_runs(&mut self, arena: &mut TrackerArena, seg: &TempoSegment) {
        let pos = |x: BeatId| self.beats.iter().position(|&b| b == x);
        let (Some(lo), Some(hi)) = (pos(seg.beats[0]), pos(seg.beats[seg.beats.len() - 1])) else { return };
        if hi < lo + 2 {
            if hi >= lo {
                self.mark[lo..=hi].fill(true);
            }
            return;
        }
        loop {
            let mut grower = RunGrower { arena: &*arena, beats: self.beats, mark: &mut self.mark, tol: self.tol };
            let Some(best) = grower.best_fitting_beat(lo, hi) else { return };
            grower.mark[best] = true;
            let (start, end) = grower.grow(best, lo, hi);
            self.put_run_on_line(arena, start, end);
            if self.mark[lo..=hi].iter().all(|&m| m) {
                return;
            }
        }
    }

    /// Extrapolates the line through the first free beat at or after `edge` back over the first
    /// `edge` beats, when beat `edge` is free and the next one fixed. They become fixed except the
    /// first two, which anchor the line.
    fn fix_left_edge(&mut self, arena: &mut TrackerArena, edge: usize) {
        let (beats, fixed) = (self.beats, &mut self.fixed);
        let n = beats.len();
        if edge + 1 >= n || fixed[edge] || !fixed[edge + 1] {
            return;
        }
        let Some(anchor) = (edge + 1..n).find(|&i| !fixed[i]) else { return };
        let t0 = arena.time(beats[edge]);
        let step = (arena.time(beats[anchor]) - t0) / (anchor - edge) as f64;
        for (&b, offset) in beats[..=edge].iter().zip(-signed(edge)..) {
            arena.beats[b].time = t0 + step * offset as f64;
        }
        fixed[..=edge].fill(true);
        (fixed[0], fixed[1]) = (false, false);
    }

    /// The mirror of [`fix_left_edge`](Self::fix_left_edge) for the last `edge` beats (which all
    /// become fixed).
    fn fix_right_edge(&mut self, arena: &mut TrackerArena, edge: usize) {
        let (beats, fixed) = (self.beats, &mut self.fixed);
        let n = beats.len();
        let Some(edge_beat) = n.checked_sub(edge + 1).filter(|&i| i >= 1) else { return };
        if fixed[edge_beat] || !fixed[edge_beat - 1] {
            return;
        }
        let Some(anchor) = (0..edge_beat).rev().find(|&i| !fixed[i]) else { return };
        let t0 = arena.time(beats[anchor]);
        let step = (arena.time(beats[edge_beat]) - t0) / (edge_beat - anchor) as f64;
        for (i, &b) in beats.iter().enumerate().skip(edge_beat) {
            arena.beats[b].time = t0 + step * (i - anchor) as f64;
        }
        fixed[edge_beat..].fill(true);
    }

    /// Only the first two beats are free: every beat lies on their line.
    fn is_one_line(&self) -> bool {
        !self.fixed[0] && !self.fixed[1] && self.fixed[2..].iter().all(|&f| f)
    }
}

/// A line `intercept + slope · i` over beat indices.
#[derive(Clone, Copy, Debug)]
struct Line {
    intercept: f64,
    slope: f64,
}

/// The line through the middle beats `margin..n - margin - 1` (mean slope; intercept from the
/// median phase and mean residual), if every beat from `edge` to `n - edge - 1` is within `tol`
/// of it. Segments' last beats do not vote on the phase.
fn fit_middle_line(
    arena: &TrackerArena,
    beats: &[BeatId],
    last_beats: &[BeatId],
    edge: usize,
    margin: usize,
    tol: f64,
) -> Result<Option<Line>> {
    let n = beats.len();
    let beat_time = |i: usize| arena.time(beats[i]);
    let hi = n - margin - 1;
    let phases: Vec<f64> = (margin..hi)
        .filter(|&i| !last_beats.contains(&beats[i]))
        .map(|i| beat_time(i) - (beat_time(i + 1) - beat_time(i)) * i as f64)
        .collect();
    let phase = upper_median(&phases).ok_or_else(|| Error::invariant("tempo: no beat phases to fit"))?;
    let slope = (beat_time(hi) - beat_time(margin)) / (hi - margin) as f64;
    let residuals: f64 = (margin..hi).map(|i| beat_time(i) - (slope * i as f64 + phase)).sum();
    let intercept = residuals / (hi - margin) as f64 + phase;
    let max_deviation =
        (edge..n - edge - 1).map(|i| (beat_time(i) - (intercept + slope * i as f64)).abs()).fold(0.0, f64::max);
    Ok((max_deviation < tol).then_some(Line { intercept, slope }))
}

/// Straightens runs inside the segments (keeping the first and last `edge` beats out) and
/// extrapolates the edges. True when only the first two beats stay free, so every beat lies on
/// their line; otherwise the beat times are restored.
fn straighten_segments(
    arena: &mut TrackerArena,
    segments: &[TempoSegment],
    beats: &[BeatId],
    edge: usize,
    tol: f64,
) -> bool {
    let saved: Vec<f64> = beats.iter().map(|&b| arena.time(b)).collect();
    let n = beats.len();
    let mut straightening = Straightening { beats, fixed: vec![false; n], mark: vec![false; n], tol };
    straightening.mark[..edge].fill(true);
    straightening.mark[n - edge..].fill(true);
    for seg in segments {
        straightening.straighten_runs(arena, seg);
    }
    straightening.fix_left_edge(arena, edge);
    straightening.fix_right_edge(arena, edge);
    if straightening.is_one_line() {
        return true;
    }
    for (&b, t) in beats.iter().zip(saved) {
        arena.beats[b].time = t;
    }
    false
}

/// Puts the beats on one line where the middle of the track fits one (constant tempo), or on the
/// line through the two middle beats of a short track; otherwise tries [`straighten_segments`].
/// True when the tempo came out constant.
fn fit_constant(
    arena: &mut TrackerArena,
    segments: &[TempoSegment],
    beats: &[BeatId],
    beat_period: f64,
) -> Result<bool> {
    let n = beats.len();
    // Beat counts; `as` saturates a negative or NaN one to 0.
    let edge = ((RUN_EDGE_S / beat_period).round() as usize).max(3);
    let margin = ((MIDDLE_MARGIN_S / beat_period).round() as usize).min(n / 8).max(edge);
    let tol = beat_period * RUN_TOLERANCE;
    // At least four beats between the margins.
    if n > 2 * margin + 3 {
        let last_beats: Vec<BeatId> = segments.iter().map(|s| s.beats[s.beats.len() - 1]).collect();
        if let Some(line) = fit_middle_line(arena, beats, &last_beats, edge, margin, tol * CONSTANT_TOLERANCE_FACTOR)? {
            put_on_line(arena, beats, line.intercept, line.slope, 0);
            return Ok(true);
        }
    }
    if n <= 2 * edge + 3 {
        let mid = n / 2;
        let (i0, i1) = if n < 3 { (0, 1) } else { (mid, mid + 1) };
        let t0 = arena.time(beats[i0]);
        let step = arena.time(beats[i1]) - t0;
        put_on_line(arena, beats, t0, step, i0);
        return Ok(true);
    }
    Ok(straighten_segments(arena, segments, beats, edge, tol))
}

/// Adds beats a period apart before the first segment while they get closer to the first onset,
/// and after the last one up to 1.5 periods past the last onset.
fn extend_to_onsets(arena: &mut TrackerArena, segments: &mut [TempoSegment], span: &OnsetSpan) {
    extend_back(arena, &mut segments[0].beats, span.first_onset);
    let n_segments = segments.len();
    extend_forward(arena, &mut segments[n_segments - 1].beats, span.last_onset);
}

/// Adds beats before `beats` at their first step while each gets closer to `first_onset`.
fn extend_back(arena: &mut TrackerArena, beats: &mut Vec<BeatId>, first_onset: f64) {
    let mut t = arena.time(beats[0]);
    let period = arena.time(beats[1]) - t;
    let mut distance = (t - first_onset).abs();
    t -= period;
    let mut next_distance = (t - first_onset).abs();
    let mut before: Vec<BeatId> = Vec::new();
    while next_distance <= distance {
        before.push(arena.new_beat(Beat::at(t)));
        distance = next_distance;
        t -= period;
        next_distance = (t - first_onset).abs();
    }
    beats.splice(0..0, before.into_iter().rev());
}

/// Adds beats after `beats` at their last step up to 1.5 steps past `last_onset`.
fn extend_forward(arena: &mut TrackerArena, beats: &mut Vec<BeatId>, last_onset: f64) {
    let last = arena.time(beats[beats.len() - 1]);
    let period = last - arena.time(beats[beats.len() - 2]);
    let limit = last_onset + period * 1.5;
    let mut t = last + period;
    while t <= limit {
        beats.push(arena.new_beat(Beat::at(t)));
        t += period;
    }
}

/// Beat times Hann-smoothed over one beat and then over two, the ends extended oddly.
fn smooth_beat_times(times: &[f64]) -> Vec<f64> {
    smooth_hann(&smooth_hann(times, 1.0, FirEdge::Odd), 2.0, FirEdge::Odd)
}

/// Hann-smooths the beat times of every segment of at least three beats.
fn smooth_segments(arena: &mut TrackerArena, segments: &[TempoSegment]) {
    for seg in segments.iter().filter(|s| s.beats.len() >= 3) {
        let times: Vec<f64> = seg.beats.iter().map(|&b| arena.time(b)).collect();
        for (&b, t) in seg.beats.iter().zip(smooth_beat_times(&times)) {
            arena.beats[b].time = t;
        }
    }
}

/// The quarter anchors (one quarter per beat, counted across all segments) and a region per
/// segment with an anchor. A `constant` grid is the line through its first two beats, its only
/// anchors.
fn grid_of_segments(
    arena: &TrackerArena,
    segments: &[TempoSegment],
    subdivision: Subdivision,
    constant: bool,
) -> BeatGrid {
    // Undivided beats count as halves; a segment with undivided beats takes the overall subdivision.
    let default_sub = subdivision.max(Subdivision::HALVES);
    let subdivision_of =
        |seg: &TempoSegment| seg.subdivision.filter(|&s| s != Subdivision::UNDIVIDED).unwrap_or(default_sub);
    let mut beats = segments.iter().flat_map(|s| s.beats.iter().copied());
    let first_two = [beats.next(), beats.next()];
    let is_anchor = |b: BeatId| !constant || first_two.contains(&Some(b));
    let mut anchors: Vec<QuarterAnchor> = Vec::new();
    let mut regions: Vec<TempoRegion> = Vec::new();
    let mut q = 0i32;
    for seg in segments {
        let mut first = None;
        for &b in &seg.beats {
            if is_anchor(b) {
                let quarter = Rational32::int(q);
                first.get_or_insert(quarter);
                anchors.push(QuarterAnchor { quarter, time: arena.time(b) });
            }
            q += 1;
        }
        if let Some(start) = first {
            regions.push(TempoRegion { start, subdivision: subdivision_of(seg).to_rational() });
        }
    }
    anchors.sort_by(|a, b| a.time.total_cmp(&b.time));
    regions.sort_by_key(|r| r.start);
    BeatGrid { anchors, regions }
}

/// The beat grid of the planned segments: bridged, cleaned, smoothed and fitted, extended over the
/// onsets, and turned into quarter anchors and regions. `None` when no segment survives cleaning.
pub(super) fn build_beat_grid(
    tracks: &mut PeriodTracks,
    plan: SegmentPlan,
    span: &OnsetSpan,
) -> Result<Option<BeatGrid>> {
    let SegmentPlan { mut segments, subdivision, beat_period } = plan;
    let arena = &mut tracks.arena;
    let mut done = vec![false; segments.len()];
    while bridge_once(arena, &mut segments, &mut tracks.ranges, &mut done) {}
    clean_edges(arena, &mut segments);
    if segments.is_empty() {
        return Ok(None);
    }
    smooth_segments(arena, &segments);
    let beats: Vec<BeatId> = segments.iter().flat_map(|s| s.beats.iter().copied()).collect();
    let constant = fit_constant(arena, &segments, &beats, beat_period)?;
    extend_to_onsets(arena, &mut segments, span);
    Ok(Some(grid_of_segments(arena, &segments, subdivision, constant)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::tempo::tracker::courses::{BlockChoice, MinRangeLength};
    use crate::musical::tempo::tracker::math::farey_table;
    use crate::musical::tempo::tracker::types::{Course, CourseId, Period};

    fn course(arena: &mut TrackerArena, lag: f64) -> CourseId {
        let periods = (0..100).map(|_| arena.periods.alloc(Period::new(lag, 1.0))).collect();
        arena.courses.alloc(Course { start: 0, periods })
    }

    fn segment(arena: &mut TrackerArena, lag: f64, times: &[f64]) -> TempoSegment {
        let c = course(arena, lag);
        let mut seg = TempoSegment::new(times[0], times[times.len() - 1], arena.new_range(c, None));
        seg.beats = times.iter().map(|&t| arena.new_beat(Beat::at(t))).collect();
        seg
    }

    fn beats(start: f64, step: f64, n: usize) -> Vec<f64> {
        (0..n).map(|k| start + step * k as f64).collect()
    }

    fn beat_times(arena: &TrackerArena, beats: &[BeatId]) -> Vec<f64> {
        beats.iter().map(|&b| arena.time(b)).collect()
    }

    fn tempo_change(times: [&[f64]; 3]) -> (TrackerArena, Vec<TempoSegment>, Vec<RangeId>) {
        let mut arena = TrackerArena::default();
        let segments = [0.5, 0.75, 0.5].into_iter().zip(times).map(|(lag, t)| segment(&mut arena, lag, t)).collect();
        let double = course(&mut arena, 1.0);
        let range = arena.new_range(double, None);
        let double_beats = beats(0.0, 1.0, 20).into_iter().map(|t| arena.new_beat(Beat::at(t))).collect();
        arena.ranges[range].beats = double_beats;
        (arena, segments, vec![range])
    }

    #[test]
    fn the_last_triple_is_bridged_even_when_its_middle_segment_is_tried_first() {
        let (s0, s1, s2) = (beats(0.0, 0.5, 5), beats(2.75, 0.75, 8), beats(8.5, 0.5, 4));
        let (mut arena, mut segments, mut ranges) = tempo_change([&s0, &s1, &s2]);
        let mut done = vec![false; 3];
        assert!(bridge_once(&mut arena, &mut segments, &mut ranges, &mut done));
        assert_eq!(beat_times(&arena, &segments[1].beats), beats(2.5, 0.5, 12));
        assert!(!bridge_once(&mut arena, &mut segments, &mut ranges, &mut done));
    }

    #[test]
    fn a_bridge_with_no_room_for_a_beat_changes_nothing() {
        let (s0, s1, s2) = (beats(0.0, 0.5, 5), [2.2], beats(2.4, 0.5, 3));
        let (mut arena, mut segments, mut ranges) = tempo_change([&s0, &s1, &s2]);
        let before = arena.ranges[ranges[0]].clone();
        assert!(!bridge_once(&mut arena, &mut segments, &mut ranges, &mut [false; 3]));
        assert_eq!(ranges.len(), 1);
        let after = &arena.ranges[ranges[0]];
        assert_eq!((after.start, after.end, after.right), (before.start, before.end, before.right));
    }

    #[test]
    fn smoothing_steady_beats_keeps_their_times() {
        // Late in a long input, where an f32 time would be good to about 60 µs only.
        let times: Vec<f64> = (0..10).map(|k| 1000.1 + 0.5 * f64::from(k)).collect();
        for (t, want) in smooth_beat_times(&times).into_iter().zip(&times) {
            assert!((t - want).abs() < 1e-9, "{want} s became {t} s");
        }
    }

    fn grow_run(times: &[f64], marked: &[usize], seed: usize) -> ((usize, usize), Vec<bool>) {
        let mut arena = TrackerArena::default();
        let beats: Vec<BeatId> = times.iter().map(|&t| arena.new_beat(Beat::at(t))).collect();
        let mut mark = vec![false; times.len()];
        for &i in marked.iter().chain([&seed]) {
            mark[i] = true;
        }
        let run = RunGrower { arena: &arena, beats: &beats, mark: &mut mark, tol: 0.01 }.grow(seed, 0, times.len() - 1);
        (run, mark)
    }

    #[test]
    fn a_straight_run_grows_to_both_edges_and_marks_its_inside() {
        let (run, mark) = grow_run(&beats(0.0, 0.5, 8), &[], 3);
        assert_eq!(run, (0, 7));
        assert_eq!(mark, [false, true, true, true, true, true, true, false]);
    }

    #[test]
    fn a_run_stops_at_a_marked_beat() {
        let (run, _) = grow_run(&beats(0.0, 0.5, 8), &[0, 6], 3);
        assert_eq!(run, (1, 5));
    }

    #[test]
    fn a_left_probe_off_the_line_ends_the_run_and_marks_nothing() {
        let mut times = beats(0.0, 0.5, 10);
        times[7] += 0.009;
        times[1] -= 0.008;
        let (run, mark) = grow_run(&times, &[], 5);
        assert_eq!(run, (2, 9));
        assert_eq!(mark, [false, false, false, true, true, true, true, true, true, false]);
    }

    #[test]
    fn a_right_probe_off_the_line_stays_the_end_of_the_line() {
        let mut times = beats(0.0, 0.5, 8);
        times[6] += 0.03;
        let (run, _) = grow_run(&times, &[], 3);
        assert_eq!(run, (1, 5));
    }

    fn links_are_mutual(arena: &TrackerArena) -> bool {
        arena.ranges.iter().all(|(r, rr)| {
            rr.right.is_none_or(|n| arena.ranges[n].left == Some(r))
                && rr.left.is_none_or(|p| arena.ranges[p].right == Some(r))
        })
    }

    #[test]
    fn a_bridge_unlinks_the_ranges_it_cuts_on_both_sides() {
        let (s0, s1, s2) = (beats(0.0, 0.5, 5), beats(2.75, 0.75, 8), beats(8.5, 0.5, 4));
        let (mut arena, mut segments, ranges) = tempo_change([&s0, &s1, &s2]);
        let (course, double_beats) = (arena.ranges[ranges[0]].course, arena.ranges[ranges[0]].beats.clone());
        let mut ranges: Vec<RangeId> =
            [(0.0, 3.0), (3.0, 8.0), (8.0, 20.0)].into_iter().map(|span| arena.new_range(course, Some(span))).collect();
        for &r in &ranges {
            arena.ranges[r].beats = double_beats.clone();
        }
        arena.link_after(ranges[0], ranges[1]);
        arena.link_after(ranges[1], ranges[2]);
        let (left, between, right) = (ranges[0], ranges[1], ranges[2]);
        assert!(bridge_once(&mut arena, &mut segments, &mut ranges, &mut [false; 3]));
        assert!(links_are_mutual(&arena));
        let links = |r: RangeId| (arena.ranges[r].left, arena.ranges[r].right);
        assert_eq!([links(left), links(between), links(right)], [(None, None); 3]);
    }

    #[test]
    fn a_split_range_keeps_its_right_link_on_its_right_part() {
        let (s0, s1, s2) = (beats(0.0, 0.5, 5), beats(2.75, 0.75, 8), beats(8.5, 0.5, 4));
        let (mut arena, mut segments, mut ranges) = tempo_change([&s0, &s1, &s2]);
        let double = ranges[0];
        let next = arena.new_range(arena.ranges[double].course, Some((20.0, 25.0)));
        arena.link_after(double, next);
        assert!(bridge_once(&mut arena, &mut segments, &mut ranges, &mut [false; 3]));
        let right_part = ranges[1];
        assert_eq!((arena.ranges[right_part].start, arena.ranges[right_part].end), (8.5, 20.0));
        assert!(links_are_mutual(&arena));
        assert_eq!(arena.ranges[double].right, None);
        assert_eq!((arena.ranges[right_part].left, arena.ranges[right_part].right), (None, Some(next)));
    }

    #[test]
    fn a_straight_track_comes_out_constant() {
        let mut arena = TrackerArena::default();
        let seg = segment(&mut arena, 0.5, &beats(1.0, 0.5, 20));
        let all = seg.beats.clone();
        assert!(straighten_segments(&mut arena, &[seg], &all, 3, 0.005));
        for (t, want) in beat_times(&arena, &all).into_iter().zip(beats(1.0, 0.5, 20)) {
            assert!((t - want).abs() < 1e-12, "{t}, want {want}");
        }
    }

    #[test]
    fn a_track_with_a_tempo_change_is_restored() {
        let mut arena = TrackerArena::default();
        let mut times = beats(1.0, 0.5, 10);
        times.extend(beats(6.1, 0.6, 10));
        let seg = segment(&mut arena, 0.5, &times);
        let all = seg.beats.clone();
        assert!(!straighten_segments(&mut arena, &[seg], &all, 3, 0.005));
        assert_eq!(beat_times(&arena, &all), times);
    }

    #[test]
    fn the_grid_extends_towards_the_first_onset_and_past_the_last() {
        let mut arena = TrackerArena::default();
        let mut segments =
            vec![segment(&mut arena, 0.5, &beats(2.0, 0.5, 4)), segment(&mut arena, 0.5, &beats(4.0, 0.5, 3))];
        let span = OnsetSpan { first_onset: 0.3, last_onset: 5.6, duration: 6.0 };
        extend_to_onsets(&mut arena, &mut segments, &span);
        assert_eq!(beat_times(&arena, &segments[0].beats), [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]);
        assert_eq!(beat_times(&arena, &segments[1].beats), [4.0, 4.5, 5.0, 5.5, 6.0]);
    }

    fn grid_of(times: &[f64], duration: f64) -> BeatGrid {
        let mut arena = TrackerArena::default();
        let seg = segment(&mut arena, 0.5, times);
        let mut tracks = PeriodTracks {
            arena,
            ranges: Vec::new(),
            blocks: vec![BlockChoice::default(); 100],
            block_periods: Vec::new(),
            change_points: Vec::new(),
            salience_extrema: Vec::new(),
            beats: Vec::new(),
            farey: farey_table(8),
            min_length: MinRangeLength::for_input(duration),
        };
        let plan = SegmentPlan { segments: vec![seg], subdivision: Subdivision::UNDIVIDED, beat_period: 0.5 };
        let span = OnsetSpan { first_onset: times[0], last_onset: times[times.len() - 1], duration };
        build_beat_grid(&mut tracks, plan, &span).unwrap().unwrap()
    }

    #[test]
    fn a_constant_grid_stays_on_its_beats_whatever_the_length_of_the_input() {
        for shift in [0.0, 0.25] {
            let grid = grid_of(&beats(0.25 + shift, 0.5, 20), 10.0 + shift);
            let times: Vec<f64> = grid.anchors.iter().map(|a| a.time).collect();
            let want = [0.25 + shift, 0.75 + shift];
            assert!(
                times.len() == 2 && times.iter().zip(want).all(|(t, w)| (t - w).abs() < 1e-9),
                "{times:?}, want {want:?}"
            );
        }
    }
}
