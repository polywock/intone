//! Merges neighboring regions whose tempo and subdivision agree, retiming the seam.

use std::iter::successors;

use super::Timeline;
use super::editing::BeatRange;
use super::smoothing::five_tap;
use crate::error::Result;
use crate::musical::tempo::QuarterAnchor;
use crate::rational::Rational32;
use crate::rational::RoundMode;

/// Cross-fade quarters before a removed region start.
const CROSSFADE_BEFORE: i32 = 5;
/// Cross-fade quarters after a removed region start.
const CROSSFADE_AFTER: i32 = 4;
/// Cross-fade length in quarters.
const CROSSFADE_QUARTERS: i32 = CROSSFADE_BEFORE + CROSSFADE_AFTER;
/// Quarters a cross-fade needs from the previous region's start to its own.
const CROSSFADE_ROOM_BEFORE: i32 = 5;
/// Quarters a cross-fade needs from its end to the next region's start.
const CROSSFADE_ROOM_AFTER: i32 = 4;
/// A next region starting within this many quarters of a retimed seam is reanalyzed up to its
/// start.
const NEXT_REGION_REACH: i32 = 6;
/// Tempo ratio band (within 1.2 either way) in which the two grids cross-fade.
const SIMILAR_TEMPO_LO: f64 = 1.0 / SIMILAR_TEMPO_HI;
const SIMILAR_TEMPO_HI: f64 = 1.2;
/// Tempo runs on across a region start if the step after changes by less than this over
/// `max(subdivision, 2)`.
const MAX_STEP_CHANGE_PER_PULSE: f64 = 0.7;
/// And the step two before changes by less than this ratio.
const MAX_TWO_STEP_CHANGE: f64 = 1.2;
/// Quarters on each side of a seam re-laid without a cross-fade.
const SEAM_QUARTERS: i32 = 3;

/// `x` or its inverse, whichever is at least 1.
fn ratio_magnitude(x: f64) -> f64 {
    if x < 1.0 { 1.0 / x } else { x }
}

impl Timeline {
    /// Lays an anchor on every whole quarter of region `i`.
    fn resample_region_on_quarters(&mut self, i: usize) -> Result<()> {
        let start = self.regions[i].start;
        let end = match self.regions.get(i + 1) {
            Some(next) => next.start,
            None => self.last_anchor().quarter + 1,
        };
        // At least the start, for a region shorter than a quarter.
        let quarters = successors(Some(start), |&q| Some(q + 1)).take_while(|&q| q == start || q < end);
        let new = quarters.map(|quarter| QuarterAnchor { quarter, time: self.time_at(quarter) }).collect();
        let range = self.count_before(start)..self.count_before(end);
        self.replace_anchors(range, new)
    }

    /// Replaces the quarters from `before` to `after` with a cross-fade of the old grid continued
    /// forward at `tempo_before` and the new one continued back at `tempo_after`. Returns the
    /// quarters to retime from and to.
    fn crossfade_grids(
        &mut self,
        before: Rational32,
        after: Rational32,
        tempo_before: f64,
        tempo_after: f64,
    ) -> Result<(Rational32, Rational32)> {
        let (from_before, from_after) = (self.time_at(before), self.time_at(after));
        let (quarter_before_s, quarter_after_s) = (60.0 / tempo_before, 60.0 / tempo_after);
        let n = f64::from(CROSSFADE_QUARTERS);
        let faded = (1..CROSSFADE_QUARTERS).map(|k| {
            let (ahead, back) = (f64::from(k), -f64::from(CROSSFADE_QUARTERS - k));
            let time = (from_before + ahead * quarter_before_s) * (1.0 - ahead / n)
                + (from_after + back * quarter_after_s) * (ahead / n);
            QuarterAnchor { quarter: before + k, time }
        });
        let faded: Vec<QuarterAnchor> = faded.collect();
        self.ensure_anchor(before)?;
        self.ensure_anchor(before - 1)?;
        self.ensure_anchor(after)?;
        let between = self.count_before(before) + 1..self.count_before(after);
        self.splice_anchors(between, faded)?;
        Ok((before - 2, after + 2))
    }

    /// Times of the 11 quarters centered on `q`, the middle one the mean of its neighbors.
    fn quarter_times_around(&self, q: Rational32) -> [f64; 11] {
        let mut times = [0.0; 11];
        for (time, k) in times.iter_mut().zip(-5..) {
            *time = self.time_at(q + k);
        }
        times[5] = (times[4] + times[6]) * 0.5;
        times
    }

    /// Removes region `i` and retimes the quarters around its start: cross-fade if the tempi are
    /// close and there is room, else smoothed. Then reanalyzes the beats.
    fn remove_region_and_retime(&mut self, i: usize) -> Result<()> {
        if i == 0 || i >= self.regions.len() {
            return Ok(());
        }
        let seam = self.regions[i].start;
        let prev_start = self.regions[i - 1].start;
        self.remove_region(i)?;
        let next_start = self.regions.get(i).map(|r| r.start);
        let (before, after) = (seam - CROSSFADE_BEFORE, seam + CROSSFADE_AFTER);
        let room_after = next_start.is_none_or(|next| next - after >= Rational32::int(CROSSFADE_ROOM_AFTER));
        let room = (before - prev_start >= Rational32::int(CROSSFADE_ROOM_BEFORE)) && room_after;
        let tempo_before = self.tempo_at(before);
        let tempo_after = self.tempo_at(after);
        let similar = (SIMILAR_TEMPO_LO..=SIMILAR_TEMPO_HI).contains(&(tempo_before / tempo_after));
        let (lo, mut hi) = if similar && room {
            self.crossfade_grids(before, after, tempo_before, tempo_after)?
        } else {
            self.smooth_seam(seam, prev_start, next_start)?
        };
        if let Some(next) = next_start
            && next - hi < Rational32::int(NEXT_REGION_REACH)
        {
            hi = next;
        }
        let mut first = self.quarters_to_beats(lo).floor() - 2;
        let last = self.quarters_to_beats(hi).ceil();
        // Not before the previous region, which the retiming may have moved.
        let prev_start = self.regions[i - 1].start;
        if prev_start > self.beats_to_quarters(first) {
            first = self.quarters_to_beats(prev_start);
        }
        self.reanalyze_range(BeatRange::new(first, last))
    }

    /// Re-lays the quarters within [`SEAM_QUARTERS`] of `seam` (inside the neighbors) at smoothed
    /// times. Returns the first and last quarter re-laid.
    fn smooth_seam(
        &mut self,
        seam: Rational32,
        prev_start: Rational32,
        next_start: Option<Rational32>,
    ) -> Result<(Rational32, Rational32)> {
        let times = self.quarter_times_around(seam);
        // Whole quarters strictly inside `room`, up to `SEAM_QUARTERS`.
        let within = |room: Rational32| (room.round(RoundMode::Ceil) - 1).clamp(0, SEAM_QUARTERS);
        let back = within(seam - prev_start);
        let ahead = next_start.map_or(SEAM_QUARTERS, |next| within(next - seam));
        let (lo, hi) = (seam - back, seam + ahead);
        self.ensure_anchor(hi + 1)?;
        // `times` spans five quarters either side of `seam`, giving each re-laid quarter its taps.
        let new =
            (-back..=ahead).map(|k| QuarterAnchor { quarter: seam + k, time: five_tap(&times, (5 + k) as usize) });
        let range = self.anchors_in(lo, hi);
        self.splice_anchors(range, new.collect::<Vec<_>>())?;
        Ok((lo, hi))
    }

    /// Merges regions (last first) into the previous when subdivisions are equal or a factor of two
    /// apart and the tempo runs on smoothly across the start; then re-lays on whole quarters.
    pub(crate) fn merge_similar_regions(&mut self) -> Result<()> {
        if self.anchors.len() < 3 {
            return Ok(());
        }
        let mut merged = false;
        for i in (1..self.regions.len()).rev() {
            let (sub, prev_sub) = (self.regions[i].subdivision, self.regions[i - 1].subdivision);
            if prev_sub == Rational32::ZERO {
                continue;
            }
            let related = [Rational32::ONE, Rational32::new(1, 2), Rational32::int(2)].contains(&(sub / prev_sub));
            if related && self.tempo_runs_on(self.regions[i].start, sub) {
                merged = true;
                self.remove_region_and_retime(i)?;
            }
        }
        if merged {
            for i in 0..self.regions.len() {
                self.resample_region_on_quarters(i)?;
            }
        }
        Ok(())
    }

    /// Whether the tempo runs on smoothly across quarter `q`, a region start of subdivision `sub`.
    fn tempo_runs_on(&self, q: Rational32, sub: Rational32) -> bool {
        let t = self.time_at(q);
        let (before, two_before) = (self.time_at(q - 1), self.time_at(q - 2));
        let step_after = self.time_at(q + 1) - t;
        let change = ratio_magnitude(step_after / (t - before));
        let two_step_change = ratio_magnitude(step_after / (before - two_before));
        let pulses = sub.max(Rational32::int(2));
        change < (1.0 / pulses.to_f64()) * MAX_STEP_CHANGE_PER_PULSE + 1.0 && two_step_change < MAX_TWO_STEP_CHANGE
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;

    /// Quarters 0 to 4 half a second apart, then `step` seconds per quarter.
    fn tempo_change(step: f64) -> Timeline {
        one_region(&[anchor(int(0), 0.0), anchor(int(4), 2.0), anchor(int(8), 2.0 + 4.0 * step)])
    }

    #[test]
    fn a_crossfade_blends_the_grid_continued_forward_into_the_one_continued_back() {
        // 0.5 s per quarter to quarter 10, then 0.4 s.
        let mut timeline = one_region(&[anchor(int(0), 0.0), anchor(int(10), 5.0), anchor(int(20), 9.0)]);
        let (before, after) = (int(5), int(14));
        assert_eq!(timeline.crossfade_grids(before, after, 120.0, 150.0).unwrap(), (int(3), int(16)));
        for k in 1..9 {
            let w = f64::from(k) / 9.0;
            let want = (2.5 + 0.5 * f64::from(k)) * (1.0 - w) + (6.6 - 0.4 * f64::from(9 - k)) * w;
            let got = timeline.time_at(before + k);
            assert!((got - want).abs() < 1e-12, "quarter {} at {got} s, not {want} s", before + k);
        }
        // The quarters outside keep their times.
        for (q, t) in [(4, 2.0), (5, 2.5), (14, 6.6), (15, 7.0)] {
            assert!((timeline.time_at(int(q)) - t).abs() < 1e-12, "quarter {q}");
        }
    }

    #[test]
    fn the_tempo_runs_on_across_a_change_smaller_than_a_fraction_of_a_pulse() {
        let (q, sub) = (int(4), Rational32::ONE);
        // Subdivision 1 counts as 2: up to 1 + 0.7 / 2 = 1.35 times the step before.
        assert!(tempo_change(0.5).tempo_runs_on(q, sub));
        assert!(tempo_change(0.55).tempo_runs_on(q, sub));
        assert!(tempo_change(0.45).tempo_runs_on(q, sub));
        // Within 1.35 of the quarter before, but not within 1.2 of two before.
        assert!(!tempo_change(0.65).tempo_runs_on(q, sub));
        assert!(!tempo_change(0.4).tempo_runs_on(q, sub));
        // Finer subdivision allows less: 1 + 0.7 / 4 = 1.175.
        assert!(!tempo_change(0.59).tempo_runs_on(q, int(4)));
        assert!(tempo_change(0.58).tempo_runs_on(q, int(4)));
    }

    #[test]
    fn a_seam_without_room_to_crossfade_is_smoothed_quarter_by_quarter() {
        // 0.5 s per quarter, then 0.3 s from quarter 6 (a region start).
        let mut anchors = steady_anchors(6, 0.5);
        anchors.extend((7..=14).map(|q| anchor(int(q), 3.0 + 0.3 * f64::from(q - 6))));
        let mut timeline = with_regions(&anchors, &[int(0), int(6)]);
        let times = timeline.quarter_times_around(int(6));
        assert_eq!(times[5], (2.5 + 3.3) / 2.0, "the seam is the mean of its neighbours before the taps");
        assert_eq!(timeline.smooth_seam(int(6), int(0), None).unwrap(), (int(3), int(9)));
        let laid: Vec<f64> = (3..=9).map(|q| timeline.time_at(int(q))).collect();
        let want: Vec<f64> = (2..=8).map(|k| five_tap(&times, k)).collect();
        assert_eq!(laid, want);
        assert!(laid.windows(2).all(|w| w[0] < w[1]), "{laid:?}");
        assert_eq!((timeline.time_at(int(2)), timeline.time_at(int(10))), (1.0, 4.2));
        // Bounded by the region before.
        let mut timeline = with_regions(&anchors, &[int(0), int(6)]);
        assert_eq!(timeline.smooth_seam(int(6), int(5), Some(int(8))).unwrap(), (int(6), int(7)));
    }

    #[test]
    fn similar_neighbors_merge_and_every_region_is_relaid_on_quarters() {
        // One tempo in three regions: the last two merge into the first.
        let anchors: Vec<QuarterAnchor> =
            (0..=48).map(|k| anchor(Rational32::new(k, 2), 0.25 * f64::from(k))).collect();
        let regions = [(0, 2), (8, 2), (16, 4)]
            .map(|(start, sub)| crate::musical::tempo::TempoRegion { start: int(start), subdivision: int(sub) });
        let mut timeline = Timeline::new(&anchors, &regions).unwrap();
        timeline.merge_similar_regions().unwrap();
        assert_eq!(starts(&timeline), [int(0)]);
        assert!(timeline.bounds.0.is_empty(), "{:?}", timeline.bounds);
        assert!(quarters(&timeline).iter().all(|q| q.is_integer()), "{:?}", quarters(&timeline));
        for q in 0..=24 {
            assert!((timeline.time_at(int(q)) - 0.5 * f64::from(q)).abs() < 1e-9, "quarter {q}");
        }
        // Subdivision three times the one before: no merge.
        let regions = [(0, 1), (8, 3)]
            .map(|(start, sub)| crate::musical::tempo::TempoRegion { start: int(start), subdivision: int(sub) });
        let mut timeline = Timeline::new(&anchors, &regions).unwrap();
        timeline.merge_similar_regions().unwrap();
        assert_eq!(starts(&timeline), [int(0), int(8)]);
    }
}
