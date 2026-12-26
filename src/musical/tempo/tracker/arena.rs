//! The tracker's object store ([`TrackerArena`]) and its lookups: a course's periods over time, a
//! range's beats, and the links between ranges.

use super::types::{Beat, BeatId, Course, CourseId, CourseRange, Period, PeriodId, RangeId};
use crate::util::Arena;
use crate::util::index::{clamp_to_len, clamped_range};
use std::cmp::Ordering;
use std::ops::Range;

/// Whether a time interval includes its upper end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum UpperEnd {
    Open,
    Closed,
}

/// The store every tracker stage reads and updates.
#[derive(Clone, Debug, Default)]
pub(super) struct TrackerArena {
    pub(super) periods: Arena<Period>,
    pub(super) beats: Arena<Beat>,
    pub(super) courses: Arena<Course>,
    pub(super) ranges: Arena<CourseRange>,
}

impl TrackerArena {
    /// The period (lag, in seconds) `course` has at time `t`, clamped to its first and last block.
    pub(super) fn lag_at(&self, t: f64, course: CourseId) -> f64 {
        self.periods[self.period_id_at(t, course)].lag
    }

    /// [`lag_at`](Self::lag_at), widened.
    pub(super) fn period_at(&self, t: f64, course: CourseId) -> f64 {
        self.lag_at(t, course)
    }

    /// The period of `course` at `t`, clamped to its first and last block.
    pub(super) fn period_id_at(&self, t: f64, course: CourseId) -> PeriodId {
        let c = &self.courses[course];
        c.periods[clamp_to_len(c.offset_at(t), c.periods.len() - 1)]
    }

    /// The offsets into `course`'s periods of the blocks nearest to `t0` up to (excluding) `t1`.
    pub(super) fn block_span(&self, t0: f64, t1: f64, course: CourseId) -> Range<usize> {
        let c = &self.courses[course];
        clamped_range(c.offset_at(t0), c.offset_at(t1), c.periods.len())
    }

    /// The periods of `course` from `t0` up to `t1`.
    pub(super) fn periods_in(&self, t0: f64, t1: f64, course: CourseId) -> &[PeriodId] {
        &self.courses[course].periods[self.block_span(t0, t1, course)]
    }

    /// The first of `ranges` whose own span covers `period`.
    pub(super) fn range_containing(&self, period: PeriodId, ranges: &[RangeId]) -> Option<RangeId> {
        ranges.iter().copied().find(|&r| {
            let rr = &self.ranges[r];
            self.periods_in(rr.start, rr.end, rr.course).contains(&period)
        })
    }

    /// A new unlinked range of `course` over `span`, or over the whole course.
    pub(super) fn new_range(&mut self, course: CourseId, span: Option<(f64, f64)>) -> RangeId {
        let (start, end) = span.unwrap_or_else(|| (self.courses[course].start_time(), self.courses[course].end_time()));
        self.ranges.alloc(CourseRange {
            course,
            right: None,
            left: None,
            beats: Vec::new(),
            start,
            end,
            joins_right: false,
            ratio: 0.0,
        })
    }

    /// Links `left` and `right` as neighbors.
    fn link(&mut self, left: RangeId, right: RangeId) {
        self.ranges[left].right = Some(right);
        self.ranges[right].left = Some(left);
    }

    /// Unlinks `r` from its right neighbor, on both sides.
    pub(super) fn unlink_right(&mut self, r: RangeId) {
        if let Some(right) = self.ranges[r].right.take() {
            self.ranges[right].left = None;
        }
    }

    /// Unlinks `r` from its left neighbor, on both sides.
    pub(super) fn unlink_left(&mut self, r: RangeId) {
        if let Some(left) = self.ranges[r].left {
            self.unlink_right(left);
        }
    }

    /// Links `new` in as `r`'s left neighbor, between `r` and its old left neighbor.
    pub(super) fn link_before(&mut self, r: RangeId, new: RangeId) {
        if let Some(old) = self.ranges[r].left {
            self.link(old, new);
        }
        self.link(new, r);
    }

    /// Links `new` in as `r`'s right neighbor, between `r` and its old right neighbor.
    pub(super) fn link_after(&mut self, r: RangeId, new: RangeId) {
        if let Some(old) = self.ranges[r].right {
            self.link(new, old);
        }
        self.link(r, new);
    }

    /// Moves the border between `r` and its right neighbor `right` to `t`.
    pub(super) fn move_border(&mut self, r: RangeId, right: RangeId, t: f64) {
        debug_assert_eq!(self.ranges[r].right, Some(right), "a border between neighbors");
        self.ranges[right].start = t;
        self.ranges[r].end = t;
    }

    /// Stores `beat`.
    pub(super) fn new_beat(&mut self, beat: Beat) -> BeatId {
        self.beats.alloc(beat)
    }

    /// The time of beat `b`, in seconds.
    pub(super) fn time(&self, b: BeatId) -> f64 {
        self.beats[b].time
    }

    /// Where `r`'s valid beats (those inside `start..end`) lie in its beats; `None` if it has none.
    pub(super) fn valid_span(&self, r: RangeId) -> Option<Range<usize>> {
        let rr = &self.ranges[r];
        let inside = |&b: &BeatId| (rr.start..rr.end).contains(&self.beats[b].time);
        let first = rr.beats.iter().position(inside)?;
        let last = rr.beats.iter().rposition(inside)?;
        Some(first..last + 1)
    }

    /// The first and last valid beat of `r`, if it has any.
    pub(super) fn beat_span(&self, r: RangeId) -> Option<(BeatId, BeatId)> {
        let span = self.valid_span(r)?;
        let beats = &self.ranges[r].beats;
        Some((beats[span.start], beats[span.end - 1]))
    }

    /// The beats of `r` from its first to its last valid beat.
    pub(super) fn valid_beats(&self, r: RangeId) -> &[BeatId] {
        self.valid_span(r).map_or(&[], |span| &self.ranges[r].beats[span])
    }

    /// The beats of `r` with a time from `lo` up to `hi`.
    pub(super) fn beats_between(&self, r: RangeId, lo: f64, hi: f64, upper: UpperEnd) -> Vec<BeatId> {
        let beats = &self.ranges[r].beats;
        let inside = |t: f64| match upper {
            UpperEnd::Open => lo <= t && t < hi,
            UpperEnd::Closed => lo <= t && t <= hi,
        };
        beats.iter().copied().filter(|&b| inside(self.beats[b].time)).collect()
    }

    /// The beat of `r` nearest to `t` (the first one on ties).
    pub(super) fn nearest_beat(&self, t: f64, r: RangeId) -> Option<BeatId> {
        let distance = |b: BeatId| (self.beats[b].time - t).abs();
        // `min_by` keeps the first of equal minima.
        self.ranges[r].beats.iter().copied().min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
    }

    /// `r` and the ranges linked to it, left to right.
    pub(super) fn chain_of(&self, r: RangeId) -> Vec<RangeId> {
        let mut chain: Vec<RangeId> = std::iter::successors(self.ranges[r].left, |&x| self.ranges[x].left).collect();
        chain.reverse();
        chain.push(r);
        chain.extend(std::iter::successors(self.ranges[r].right, |&x| self.ranges[x].right));
        chain
    }

    /// Merges `r`'s right neighbor into `r`: `r` keeps its beats up to its last valid beat, then the
    /// neighbor's from its first, and takes over its end, right link and seamless join. The neighbor
    /// is left unlinked with its own part. False, changing nothing, without a right neighbor or valid
    /// beats on either side.
    pub(super) fn merge_right(&mut self, r: RangeId) -> bool {
        let Some(rr) = self.ranges[r].right else {
            return false;
        };
        let (Some(left_span), Some(right_span)) = (self.valid_span(r), self.valid_span(rr)) else {
            return false;
        };
        let right = &mut self.ranges[rr];
        right.beats.drain(..right_span.start);
        let tail = right.beats.clone();
        let (after, end, ratio, joins_right) = (right.right, right.end, right.ratio, right.joins_right);
        self.unlink_right(rr);
        self.unlink_right(r);
        if let Some(after) = after {
            self.link(r, after);
        }
        let left = &mut self.ranges[r];
        left.beats.truncate(left_span.end);
        left.beats.extend(tail);
        left.end = end;
        left.ratio = left.ratio.max(ratio);
        left.joins_right = joins_right;
        true
    }

    /// Where `r`'s beats extend to from its last valid beat `last`: one period past it, limited by
    /// the range's end or by the right neighbor's first beat or start.
    pub(super) fn extended_end(&self, r: RangeId, last: BeatId) -> f64 {
        let rr = &self.ranges[r];
        let t_last = self.beats[last].time;
        let per = self.period_at(t_last, rr.course);
        let e = t_last + per;
        let Some(right) = rr.right else {
            return e.min(rr.end);
        };
        match self.beat_span(right) {
            Some((first, _)) => {
                let tf = self.beats[first].time;
                if tf < t_last + 2.0 * per { tf } else { e }
            }
            None => e.min(self.ranges[right].start),
        }
    }

    /// Orders ranges by their period at their middle.
    pub(super) fn by_mid_period(&self, a: RangeId, b: RangeId) -> Ordering {
        let (ra, rb) = (&self.ranges[a], &self.ranges[b]);
        let pa = self.period_at((ra.start + ra.end) * 0.5, ra.course);
        let pb = self.period_at((rb.start + rb.end) * 0.5, rb.course);
        pa.total_cmp(&pb)
    }

    /// Orders ranges by quality, best first.
    pub(super) fn by_quality_desc(&self, a: RangeId, b: RangeId) -> Ordering {
        self.ranges[b].quality().total_cmp(&self.ranges[a].quality())
    }

    /// Orders periods by lag, shortest first.
    pub(super) fn by_lag(&self, a: PeriodId, b: PeriodId) -> Ordering {
        self.periods[a].lag.total_cmp(&self.periods[b].lag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_ranges() -> (TrackerArena, [RangeId; 3]) {
        let mut arena = TrackerArena::default();
        let periods = (0..60).map(|_| arena.periods.alloc(Period::new(0.5, 1.0))).collect();
        let c = arena.courses.alloc(Course { start: 0, periods });
        let ranges = [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)].map(|span| arena.new_range(c, Some(span)));
        arena.link_after(ranges[0], ranges[1]);
        arena.link_after(ranges[1], ranges[2]);
        for r in ranges {
            arena.ranges[r].beats = (0..25).map(|k| arena.new_beat(Beat::at(0.5 * f64::from(k)))).collect();
        }
        (arena, ranges)
    }

    #[test]
    fn merge_right_takes_over_the_neighbors_end_beats_and_links() {
        let (mut arena, [a, b, c]) = three_ranges();
        arena.ranges[b].joins_right = true;
        arena.ranges[b].ratio = 3.0;
        let (a_beats, b_beats) = (arena.ranges[a].beats.clone(), arena.ranges[b].beats.clone());
        assert!(arena.merge_right(a));
        let merged = &arena.ranges[a];
        let want: Vec<BeatId> = a_beats[..8].iter().chain(&b_beats[8..]).copied().collect();
        assert_eq!(merged.beats, want);
        assert_eq!((merged.start, merged.end, merged.joins_right, merged.ratio), (0.0, 8.0, true, 3.0));
        assert_eq!(arena.beat_span(a), Some((a_beats[0], b_beats[15])));
        assert_eq!(merged.quality(), 3.0 * 8.0f64.sqrt());
        assert_eq!((merged.left, merged.right, arena.ranges[c].left), (None, Some(c), Some(a)));
        assert_eq!((arena.ranges[b].left, arena.ranges[b].right), (None, None));
        assert_eq!(arena.ranges[b].beats, b_beats[8..]);
    }

    #[test]
    fn merge_right_needs_a_neighbor_with_valid_beats() {
        let (mut arena, [a, b, c]) = three_ranges();
        assert!(!arena.merge_right(c));
        (arena.ranges[b].start, arena.ranges[b].end) = (4.1, 4.4);
        assert!(!arena.merge_right(a));
        assert_eq!(arena.ranges[a].right, Some(b));
    }

    #[test]
    fn unlinking_clears_both_sides() {
        let (mut arena, [a, b, c]) = three_ranges();
        arena.unlink_right(a);
        arena.unlink_left(c);
        for r in [a, b, c] {
            assert_eq!((arena.ranges[r].left, arena.ranges[r].right), (None, None));
        }
    }
}
