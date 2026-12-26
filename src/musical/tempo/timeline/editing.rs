//! Editing primitives: anchor and region lookup, the two anchor edits, boundaries, beat ranges.

use std::ops::Range;

use super::Timeline;
use super::anchor_map::segment_index;
use crate::error::{Error, Result};
use crate::musical::tempo::{DEFAULT_BPM, QuarterAnchor};
use crate::rational::Rational32;
use crate::rational::RoundMode;

/// Tempo between two anchors in quarters per minute ([`DEFAULT_BPM`] if either length is zero).
fn segment_tempo(a: &QuarterAnchor, b: &QuarterAnchor) -> f64 {
    let dq = b.quarter.to_f64() - a.quarter.to_f64();
    if dq == 0.0 {
        return DEFAULT_BPM;
    }
    let dt = b.time - a.time;
    if dt == 0.0 {
        return DEFAULT_BPM;
    }
    (dq * 60.0) / dt
}

/// Beats `first..=last`; open ends are completed by [`Timeline::complete_range`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct BeatRange {
    pub(super) first: Option<Rational32>,
    pub(super) last: Option<Rational32>,
}

impl BeatRange {
    pub(super) fn new(first: Rational32, last: Rational32) -> BeatRange {
        BeatRange { first: Some(first), last: Some(last) }
    }
}

/// Beats `first..=last`, with `first <= last`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ClosedBeatRange {
    pub(super) first: Rational32,
    pub(super) last: Rational32,
}

impl ClosedBeatRange {
    /// Grown to at least `beats` whole beats; the extra one goes at the start.
    pub(super) fn widened_to(self, beats: i32) -> ClosedBeatRange {
        let missing = beats - (self.last + 1 - self.first).round(RoundMode::Floor);
        if missing <= 0 {
            return self;
        }
        ClosedBeatRange { first: self.first - (missing + 1) / 2, last: self.last + missing / 2 }
    }
}

impl From<ClosedBeatRange> for BeatRange {
    fn from(r: ClosedBeatRange) -> BeatRange {
        BeatRange::new(r.first, r.last)
    }
}

impl Timeline {
    /// Index of the first anchor at or after quarter `q`.
    pub(super) fn count_before(&self, q: Rational32) -> usize {
        self.anchors.partition_point(|a| a.quarter < q)
    }

    /// Indices of the anchors from quarter `lo` to `hi`, inclusive.
    pub(super) fn anchors_in(&self, lo: Rational32, hi: Rational32) -> Range<usize> {
        let start = self.count_before(lo);
        start..self.anchors.partition_point(|a| a.quarter <= hi).max(start)
    }

    /// Index of the anchor at quarter `q`, if there is one.
    pub(super) fn exact_anchor(&self, q: Rational32) -> Option<usize> {
        let i = self.count_before(q);
        self.anchors.get(i).is_some_and(|a| a.quarter == q).then_some(i)
    }

    /// Tempo (quarters per minute) of the anchor segment holding quarter `q`.
    pub(super) fn tempo_at(&self, q: Rational32) -> f64 {
        let i = segment_index(&self.anchors, |a| a.quarter <= q);
        segment_tempo(&self.anchors[i], &self.anchors[i + 1])
    }

    /// Tempo (quarters per minute) from the first anchor to the last.
    pub(super) fn average_tempo(&self) -> f64 {
        segment_tempo(self.first_anchor(), self.last_anchor())
    }

    /// Replaces the anchors `range` with `new`, which must fit between the anchors around them.
    /// Keeps at least two anchors and the first region at the first anchor.
    pub(super) fn splice_anchors(
        &mut self,
        range: Range<usize>,
        new: impl IntoIterator<Item = QuarterAnchor>,
    ) -> Result<()> {
        self.anchors.splice(range, new);
        if self.anchors.len() < 2 {
            return Err(Error::invariant("timeline: an edit left fewer than two anchors"));
        }
        self.snap_first_region();
        Ok(())
    }

    /// [`splice_anchors`](Self::splice_anchors), also dropping the free boundaries in the replaced
    /// beats.
    pub(super) fn replace_anchors(&mut self, range: Range<usize>, new: Vec<QuarterAnchor>) -> Result<()> {
        let beat = |i: usize| self.anchors.get(i).map(|a| self.quarters_to_beats(a.quarter));
        let stretch = BeatRange {
            first: beat(range.start).map(crate::rational::Rational32::floor),
            last: beat(range.end).map(|b| b.ceil() - 1),
        };
        self.prune_boundaries(stretch);
        self.splice_anchors(range, new)
    }

    /// Moves the anchors from index `first`, and the regions and boundaries from quarter `from`, by
    /// `dq` quarters, keeping an anchor at each moved region start. Same guarantees as
    /// [`splice_anchors`](Self::splice_anchors).
    pub(super) fn shift_from(&mut self, first: usize, from: Rational32, dq: Rational32) -> Result<()> {
        if dq == Rational32::ZERO {
            return Ok(());
        }
        for a in &mut self.anchors[first..] {
            a.quarter += dq;
        }
        let moved = self.regions.partition_point(|r| r.start < from);
        for r in &mut self.regions[moved..] {
            r.start += dq;
        }
        self.bounds.shift_from(from, dq);
        self.snap_first_region();
        for i in moved..self.regions.len() {
            self.ensure_anchor(self.regions[i].start)?;
        }
        Ok(())
    }

    /// Moves every anchor, region and boundary by `dq` quarters.
    pub(super) fn shift_quarters(&mut self, dq: Rational32) -> Result<()> {
        self.shift_from(0, self.first_anchor().quarter, dq)
    }

    /// Moves the first region to the first anchor; regions passed over are dropped, but the last.
    fn snap_first_region(&mut self) {
        let first = self.anchors[0].quarter;
        let passed = self.regions.partition_point(|r| r.start <= first).saturating_sub(1);
        for r in self.regions.drain(..passed) {
            self.bounds.remove(r.start);
        }
        self.regions[0].start = first;
    }

    /// Inserts an anchor at quarter `q`, at the timeline's time, if none is there.
    fn insert_anchor(&mut self, q: Rational32) -> Result<()> {
        if self.exact_anchor(q).is_some() {
            return Ok(());
        }
        let (i, time) = (self.count_before(q), self.time_at(q));
        self.splice_anchors(i..i, [QuarterAnchor { quarter: q, time }])
    }

    /// Makes sure an anchor sits at quarter `q`. Before the first anchor, also adds the whole beat
    /// at or before `q`; after the last, one [`STEP`](Self::STEP) on.
    pub(super) fn ensure_anchor(&mut self, q: Rational32) -> Result<()> {
        let before_first = q < self.first_anchor().quarter;
        self.insert_anchor(q)?;
        if before_first {
            let beat = self.quarters_to_beats(q);
            if !beat.is_integer() {
                self.insert_anchor(self.beats_to_quarters(beat.floor()))?;
            }
        }
        if self.last_anchor().quarter == q {
            self.insert_anchor(q + Self::STEP)?;
        }
        Ok(())
    }

    /// Index of the region starting at quarter `q`.
    pub(super) fn region_starting_at(&self, q: Rational32) -> Option<usize> {
        self.regions.iter().position(|r| r.start == q)
    }

    /// Index of the last region starting at or before `q`.
    pub(super) fn region_containing(&self, q: Rational32) -> Option<usize> {
        self.regions.iter().rposition(|r| r.start <= q)
    }

    /// Length of region `i` in beats; `None` for the last.
    pub(super) fn region_length_beats(&self, i: usize) -> Option<Rational32> {
        let next = self.regions.get(i + 1)?;
        Some(self.quarters_to_beats(next.start) - self.quarters_to_beats(self.regions[i].start))
    }

    /// Removes region `i` (not the only one) and the boundary at its start.
    pub(super) fn remove_region(&mut self, i: usize) -> Result<()> {
        if self.regions.len() < 2 {
            return Err(Error::invariant("timeline: removing the only region"));
        }
        let removed = self.regions.remove(i);
        self.bounds.remove(removed.start);
        self.snap_first_region();
        Ok(())
    }

    /// Whether the tempo may change abruptly at `q`: a region or boundary is there.
    pub(super) fn is_fixed(&self, q: Rational32) -> bool {
        self.region_starting_at(q).is_some() || self.bounds.contains(q)
    }

    /// `range` with open ends set to the first and last anchor beats (rounded out); `None` if
    /// empty.
    pub(super) fn complete_range(&self, range: BeatRange) -> Option<ClosedBeatRange> {
        let first = range.first.unwrap_or_else(|| self.quarters_to_beats(self.first_anchor().quarter).floor());
        let last = range.last.unwrap_or_else(|| self.quarters_to_beats(self.last_anchor().quarter).ceil());
        (first <= last).then_some(ClosedBeatRange { first, last })
    }

    /// Removes the boundaries inside `range` that no region starts at.
    pub(super) fn prune_boundaries(&mut self, range: BeatRange) {
        let Some(ClosedBeatRange { first, last }) = self.complete_range(range) else { return };
        let inside = self.beats_to_quarters(first)..=self.beats_to_quarters(last);
        let Timeline { bounds, regions, .. } = self;
        bounds.retain(|b| !inside.contains(b) || regions.iter().any(|r| r.start == *b));
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    #[test]
    fn closed_ranges_widen_to_whole_beats() {
        assert_eq!(BeatRange::from(ClosedBeatRange { first: int(2), last: int(4) }), BeatRange::new(int(2), int(4)));
        let widened = |first: i32, last: i32| {
            let w = ClosedBeatRange { first: int(first), last: int(last) }.widened_to(3);
            (w.first.num(), w.last.num())
        };
        assert_eq!((widened(5, 5), widened(5, 6), widened(5, 7), widened(5, 9)), ((4, 6), (4, 6), (5, 7), (5, 9)));
    }

    #[test]
    fn completing_a_range_closes_it_on_the_anchor_beats() {
        let timeline = one_region(&[anchor(Rational32::new(-3, 2), 0.0), anchor(Rational32::new(17, 4), 3.0)]);
        let complete = |first: Option<i32>, last: Option<i32>| {
            let range = BeatRange { first: first.map(int), last: last.map(int) };
            timeline.complete_range(range).map(|r| (r.first.num(), r.last.num()))
        };
        assert_eq!(complete(None, None), Some((-2, 5)));
        assert_eq!(complete(Some(1), None), Some((1, 5)));
        assert_eq!(complete(None, Some(2)), Some((-2, 2)));
        assert_eq!(complete(Some(3), Some(3)), Some((3, 3)));
        // A last beat before the first: no beats, open or not.
        assert_eq!(complete(Some(7), Some(6)), None);
        assert_eq!(complete(Some(7), None), None);
    }

    #[test]
    fn anchor_lookups_count_by_quarter() {
        let timeline = one_region(&steady_anchors(4, 0.5));
        assert_eq!(timeline.anchors_in(int(1), int(3)), 1..4);
        assert_eq!(timeline.anchors_in(Rational32::new(1, 2), Rational32::new(5, 2)), 1..3);
        assert_eq!(timeline.anchors_in(Rational32::new(5, 4), Rational32::new(7, 4)), 2..2);
        assert_eq!(timeline.anchors_in(int(3), int(1)), 3..3);
        assert_eq!((timeline.exact_anchor(int(2)), timeline.exact_anchor(Rational32::new(5, 2))), (Some(2), None));
    }

    #[test]
    fn an_anchor_before_the_first_brings_the_beat_before_it_and_the_first_region() {
        let mut timeline = with_regions(&steady_anchors(4, 0.5), &[int(0), int(2)]);
        timeline.ensure_anchor(Rational32::new(-3, 2)).unwrap();
        assert_eq!(quarters(&timeline)[..3], [int(-2), Rational32::new(-3, 2), int(0)]);
        assert_eq!(starts(&timeline), [int(-2), int(2)]);
        // On the line of the first segment.
        assert_eq!(timeline.first_anchor().time, -1.0);
        // The last anchor gets a follower.
        timeline.ensure_anchor(int(5)).unwrap();
        assert_eq!(quarters(&timeline)[timeline.anchors().len() - 2..], [int(5), Rational32::new(21, 4)]);
        let before = timeline.anchors().to_vec();
        timeline.ensure_anchor(int(1)).unwrap();
        assert_eq!(timeline.anchors(), before);
    }

    #[test]
    fn edits_keep_the_first_region_at_the_first_anchor() {
        let mut timeline = with_regions(&steady_anchors(8, 0.5), &[int(0), int(4)]);
        timeline.splice_anchors(0..2, []).unwrap();
        assert_eq!(starts(&timeline), [int(2), int(4)]);
        timeline.remove_region(0).unwrap();
        assert_eq!(starts(&timeline), [int(2)]);
        assert!(timeline.remove_region(0).is_err(), "the only region stays");
        assert!(timeline.splice_anchors(0..6, []).is_err(), "two anchors stay");
    }

    #[test]
    fn shifting_moves_the_later_anchors_regions_and_boundaries() {
        let mut timeline = with_regions(&steady_anchors(8, 0.5), &[int(0), int(4), int(6)]);
        // Quarter 3 taken out, and what follows moved back into its place.
        timeline.splice_anchors(3..4, []).unwrap();
        timeline.shift_from(3, int(4), int(-1)).unwrap();
        assert_eq!(quarters(&timeline), (0..8).map(int).collect::<Vec<_>>());
        assert_eq!(starts(&timeline), [int(0), int(3), int(5)]);
        assert_eq!(timeline.bounds.0, [int(3), int(5)]);
        timeline.shift_quarters(int(2)).unwrap();
        assert_eq!(starts(&timeline), [int(2), int(5), int(7)]);
        assert_eq!(timeline.first_anchor().quarter, int(2));
    }

    #[test]
    fn replacing_anchors_drops_the_free_boundaries_they_cover() {
        let mut timeline = with_regions(&steady_anchors(8, 0.5), &[int(0), int(6)]);
        for q in [2, 3, 7] {
            timeline.bounds.insert(int(q));
        }
        let range = timeline.anchors_in(int(2), int(4));
        let new = timeline.anchors()[range.clone()].to_vec();
        timeline.replace_anchors(range, new).unwrap();
        // Boundaries at 2 and 3 go; the region start at 6 and the one at 7 stay.
        assert_eq!(timeline.bounds.0, [int(6), int(7)]);
    }
}
