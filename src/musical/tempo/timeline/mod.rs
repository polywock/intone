//! Editable tempo timeline: quarter anchors pinned to seconds, regions and meter.
//!
//! Positions are quarter notes. Passes address stretches as [`BeatRange`](editing::BeatRange)s
//! (`None` is an open end); each computes a stretch's anchors and splices them in.

mod anchor_map;
mod downbeat;
mod editing;
mod merging;
mod smoothing;

use crate::error::{Error, Result};
use crate::musical::tempo::{MeterChange, QuarterAnchor, TempoMap, TempoRegion};
use crate::rational::Rational32;

/// The meter changes of a timeline, in quarter order; never empty.
#[derive(Clone, Debug, PartialEq)]
struct Meter(Vec<MeterChange>);

impl Meter {
    /// One meter from `change` on (and before it).
    fn new(change: MeterChange) -> Meter {
        Meter(vec![change])
    }

    /// `changes` in quarter order; a later one replaces an earlier one at the same position. `None`
    /// if there are none.
    fn from_changes(mut changes: Vec<MeterChange>) -> Option<Meter> {
        // Reversed, the stable sort puts the last change at each position first among its equals.
        changes.reverse();
        changes.sort_by_key(|m| m.position);
        changes.dedup_by_key(|m| m.position);
        (!changes.is_empty()).then_some(Meter(changes))
    }

    fn first(&self) -> &MeterChange {
        &self.0[0]
    }

    /// Change in effect at quarter `q` (the first, before all of them).
    fn at(&self, q: Rational32) -> &MeterChange {
        self.0.iter().rfind(|m| m.position <= q).unwrap_or(self.first())
    }

    fn changes(&self) -> &[MeterChange] {
        &self.0
    }

    /// Changes with their beat numbers.
    fn with_beats(&self) -> Vec<(&MeterChange, Rational32)> {
        let mut beat = Rational32::ZERO;
        let mut out = vec![(self.first(), beat)];
        for w in self.0.windows(2) {
            beat += (w[1].position - w[0].position) * w[0].signature.beats_per_quarter();
            out.push((&w[1], beat));
        }
        out
    }
}

/// Quarters where tempo may change abruptly (region starts, kept changes); sorted, distinct.
#[derive(Clone, Debug, Default, PartialEq)]
struct Boundaries(Vec<Rational32>);

impl Boundaries {
    fn contains(&self, q: Rational32) -> bool {
        self.0.binary_search(&q).is_ok()
    }

    fn insert(&mut self, q: Rational32) {
        if let Err(i) = self.0.binary_search(&q) {
            self.0.insert(i, q);
        }
    }

    fn remove(&mut self, q: Rational32) {
        if let Ok(i) = self.0.binary_search(&q) {
            self.0.remove(i);
        }
    }

    fn retain(&mut self, keep: impl FnMut(&Rational32) -> bool) {
        self.0.retain(keep);
    }

    /// Moves the boundaries at or after `from` by `dq`.
    fn shift_from(&mut self, from: Rational32, dq: Rational32) {
        for b in self.0.iter_mut().filter(|b| **b >= from) {
            *b += dq;
        }
        self.0.sort_unstable();
        self.0.dedup();
    }
}

/// Editable tempo map.
///
/// Anchors increase in quarter and time, and there are at least two, so every quarter has a
/// segment. Regions are in quarter order, never empty; the first starts at the first anchor.
#[derive(Clone, Debug)]
pub(crate) struct Timeline {
    anchors: Vec<QuarterAnchor>,
    regions: Vec<TempoRegion>,
    meter: Meter,
    bounds: Boundaries,
}

impl Timeline {
    /// Quarter spacing of the anchor grid: a sixteenth note.
    const STEP: Rational32 = Rational32::new(1, 4);

    /// Timeline of `anchors` and `regions` in common time; the first region moves to the first
    /// anchor, and each later start becomes a boundary.
    pub(super) fn new(anchors: &[QuarterAnchor], regions: &[TempoRegion]) -> Result<Timeline> {
        if anchors.len() < 2 {
            return Err(Error::invariant("timeline: fewer than two anchors"));
        }
        let [first, later @ ..] = regions else {
            return Err(Error::invariant("timeline: no tempo region"));
        };
        let first = TempoRegion { start: anchors[0].quarter, subdivision: first.subdivision };
        let mut bounds = Boundaries::default();
        for r in later {
            bounds.insert(r.start);
        }
        Ok(Timeline {
            anchors: anchors.to_vec(),
            regions: std::iter::once(first).chain(later.iter().cloned()).collect(),
            meter: Meter::new(MeterChange::COMMON_TIME),
            bounds,
        })
    }

    /// Replaces the timeline by one region at a constant `tempo` (quarters per minute), held by two
    /// anchors a [`STEP`](Self::STEP) apart from the first meter position at `time`.
    pub(super) fn reset_to_constant(&mut self, tempo: f64, time: f64) {
        let (start, step) = (self.first_meter_position(), Self::STEP);
        self.anchors = vec![
            QuarterAnchor { quarter: start, time },
            QuarterAnchor { quarter: start + step, time: time + 60.0 / tempo * step.to_f64() },
        ];
        self.regions = vec![TempoRegion { start, subdivision: self.regions[0].subdivision }];
        self.bounds = Boundaries::default();
    }

    /// The anchors, in order.
    pub(super) fn anchors(&self) -> &[QuarterAnchor] {
        &self.anchors
    }

    /// The regions, in quarter order.
    pub(super) fn regions(&self) -> &[TempoRegion] {
        &self.regions
    }

    pub(super) fn first_anchor(&self) -> &QuarterAnchor {
        &self.anchors[0]
    }

    fn last_anchor(&self) -> &QuarterAnchor {
        &self.anchors[self.anchors.len() - 1]
    }

    /// Time of quarter `q` ([`anchor_map::time_at`]).
    pub(super) fn time_at(&self, q: Rational32) -> f64 {
        anchor_map::time_at(&self.anchors, q)
    }

    /// The (fractional) quarter at time `t` ([`anchor_map::quarter_at`]).
    pub(super) fn quarter_at(&self, t: f64) -> f64 {
        anchor_map::quarter_at(&self.anchors, t)
    }

    /// The tempo map of the timeline's anchors, regions and meter.
    pub(crate) fn to_tempo_map(&self) -> TempoMap {
        TempoMap { anchors: self.anchors.clone(), regions: self.regions.clone(), meter: self.meter.changes().to_vec() }
    }

    /// The beat number of quarter `q`.
    fn quarters_to_beats(&self, q: Rational32) -> Rational32 {
        let changes = self.meter.with_beats();
        let &(m, beat) = changes.iter().rfind(|(m, _)| m.position <= q).unwrap_or(&changes[0]);
        beat + (q - m.position) * m.signature.beats_per_quarter()
    }

    /// The quarter of beat number `b`; inverse of [`quarters_to_beats`](Self::quarters_to_beats).
    fn beats_to_quarters(&self, b: Rational32) -> Rational32 {
        let changes = self.meter.with_beats();
        let &(m, beat) = changes.iter().rfind(|&&(_, beat)| beat <= b).unwrap_or(&changes[0]);
        (b - beat) / m.signature.beats_per_quarter() + m.position
    }

    pub(super) fn first_meter_position(&self) -> Rational32 {
        self.meter.first().position
    }

    /// Quarters per beat at quarter `q`.
    fn beat_length(&self, q: Rational32) -> Rational32 {
        self.meter.at(q).signature.quarters_per_beat()
    }
}

/// `q`, or an invariant error naming `what` if missing (does not fit 32 bits).
fn require_quarter(q: Option<Rational32>, what: &str) -> Result<Rational32> {
    q.ok_or_else(|| Error::invariant(format!("timeline: no 32-bit quarter for the {what}")))
}

#[cfg(test)]
mod test_support {
    use super::*;

    pub(super) fn int(n: i32) -> Rational32 {
        Rational32::int(n)
    }

    pub(super) fn anchor(quarter: Rational32, time: f64) -> QuarterAnchor {
        QuarterAnchor { quarter, time }
    }

    /// Anchors on the whole quarters `0..=last`, `quarter_s` seconds apart.
    pub(super) fn steady_anchors(last: i32, quarter_s: f64) -> Vec<QuarterAnchor> {
        (0..=last).map(|q| anchor(int(q), f64::from(q) * quarter_s)).collect()
    }

    /// The timeline through `anchors` with regions of subdivision 1 at `starts`.
    pub(super) fn with_regions(anchors: &[QuarterAnchor], starts: &[Rational32]) -> Timeline {
        let regions: Vec<TempoRegion> =
            starts.iter().map(|&start| TempoRegion { start, subdivision: Rational32::ONE }).collect();
        Timeline::new(anchors, &regions).unwrap()
    }

    /// The timeline through `anchors` with one region of subdivision 1.
    pub(super) fn one_region(anchors: &[QuarterAnchor]) -> Timeline {
        with_regions(anchors, &[anchors[0].quarter])
    }

    pub(super) fn quarters(timeline: &Timeline) -> Vec<Rational32> {
        timeline.anchors().iter().map(|a| a.quarter).collect()
    }

    pub(super) fn starts(timeline: &Timeline) -> Vec<Rational32> {
        timeline.regions().iter().map(|r| r.start).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use crate::musical::tempo::TimeSignature;

    fn change(q: i32, numerator: i32, denominator: i32) -> MeterChange {
        MeterChange { position: int(q), signature: TimeSignature::new(numerator, denominator).unwrap() }
    }

    #[test]
    fn beats_follow_the_meter() {
        let mut timeline = one_region(&steady_anchors(1, 0.5));
        timeline.meter = Meter::from_changes(vec![change(0, 3, 4), change(6, 3, 8)]).unwrap();
        assert_eq!(timeline.quarters_to_beats(int(8)), int(10));
        assert_eq!(timeline.beats_to_quarters(int(10)), int(8));
        assert_eq!(timeline.beats_to_quarters(Rational32::new(13, 2)), Rational32::new(25, 4));
        assert_eq!(timeline.beat_length(int(7)), Rational32::new(1, 2));
        assert_eq!(timeline.beat_length(int(-1)), int(1));
        assert_eq!(require_quarter(Some(int(3)), "x").unwrap(), int(3));
        assert!(require_quarter(None, "x").is_err());
    }

    #[test]
    fn a_meter_keeps_the_last_change_at_each_position_in_order() {
        let meter = Meter::from_changes(vec![change(4, 3, 4), change(0, 4, 4), change(4, 6, 8)]).unwrap();
        assert_eq!(meter.0, [change(0, 4, 4), change(4, 6, 8)]);
        assert_eq!((meter.at(int(-2)), meter.at(int(3)), meter.at(int(4))), (&meter.0[0], &meter.0[0], &meter.0[1]));
        assert_eq!(Meter::from_changes(Vec::new()), None);
    }

    #[test]
    fn the_constructor_puts_a_boundary_at_each_later_region_start_and_the_first_at_the_first_anchor() {
        let anchors = [anchor(int(0), 0.0), anchor(int(8), 4.0)];
        let timeline = with_regions(&anchors, &[int(-1), int(2), int(5)]);
        assert_eq!(timeline.bounds.0, [int(2), int(5)]);
        assert_eq!(starts(&timeline), [int(0), int(2), int(5)]);
        assert!(Timeline::new(&anchors[..1], timeline.regions()).is_err());
        assert!(Timeline::new(&anchors, &[]).is_err());
    }

    #[test]
    fn boundaries_stay_sorted_and_distinct() {
        let mut bounds = Boundaries::default();
        for q in [5, 2, 9, 2] {
            bounds.insert(int(q));
        }
        assert_eq!(bounds.0, [int(2), int(5), int(9)]);
        assert!(bounds.contains(int(5)) && !bounds.contains(int(4)));
        // Moved back onto an earlier one, a boundary merges into it.
        bounds.shift_from(int(5), int(-3));
        assert_eq!(bounds.0, [int(2), int(6)]);
        bounds.remove(int(2));
        bounds.remove(int(3));
        assert_eq!(bounds.0, [int(6)]);
    }
}
