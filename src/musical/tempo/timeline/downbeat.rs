//! Applies a detected meter: downbeat to quarter 0, tempo rescaled on a beat-unit change.

use super::editing::BeatRange;
use super::{Meter, Timeline, require_quarter};
use crate::error::{Error, Result};
use crate::musical::tempo::{MeterChange, QuarterAnchor, TimeSignature};
use crate::rational::Rational32;
use crate::rational::RoundMode;

/// Cap on the steps of one rescaled region.
const MAX_STEPS: usize = 10_000_000;
/// How far before the next region's start (beats at the new tempo) the rescaled grid may run.
const SEAM_BEATS: f64 = 0.65;
/// The rescaled grid follows the old one up to this many beats before the region's end.
const FOLLOW_BEATS: i32 = 3;
/// An off-beat region shorter than this is removed rather than moved.
const MIN_OFFBEAT_REGION_BEATS: i32 = 3;

/// A meter change located by time, so it survives rescaling.
#[derive(Clone, Copy, Debug)]
struct TimedMeterChange {
    time: f64,
    signature: TimeSignature,
}

/// Where [`Timeline::restore_meter`] puts the first saved meter change.
#[derive(Clone, Copy, Debug, PartialEq)]
enum FirstChange {
    /// At the timeline's first meter position.
    AtMeterStart,
    /// At its saved time, like the others.
    AtItsTime,
}

/// A rescaled region's grid ([`Timeline::stretched_grid`]): old times stretched by `ratio` until
/// `follow_until`, then `beat_s` seconds apart, up to the first beat past `end_time`.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    start: Rational32,
    step: Rational32,
    ratio: Rational32,
    follow_until: Rational32,
    beat_s: f64,
    end_time: f64,
}

impl Timeline {
    /// The meter changes, located by time.
    fn meter_times(&self) -> Vec<TimedMeterChange> {
        self.meter
            .changes()
            .iter()
            .map(|m| TimedMeterChange { time: self.time_at(m.position), signature: m.signature })
            .collect()
    }

    /// Puts the regions that start off the beat on it. Short ones (see
    /// [`MIN_OFFBEAT_REGION_BEATS`]) are removed; others start on the next beat, after the last.
    fn snap_region_starts(&mut self) -> Result<()> {
        let mut removed = false;
        let mut i = 0;
        while i < self.regions.len() {
            let start = self.regions[i].start;
            let beat = self.quarters_to_beats(start);
            if beat.is_integer() {
                i += 1;
                continue;
            }
            if self.region_length_beats(i).is_some_and(|d| d < Rational32::int(MIN_OFFBEAT_REGION_BEATS)) {
                self.remove_region(i)?;
                removed = true;
                continue;
            }
            if i == 0 {
                // The first region follows the first anchor.
                self.ensure_anchor(self.beats_to_quarters(beat.floor()))?;
            } else {
                let q = self.beats_to_quarters(beat.ceil());
                self.ensure_anchor(q)?;
                self.bounds.remove(start);
                self.bounds.insert(q);
                self.regions[i].start = q;
            }
            i += 1;
        }
        if removed {
            self.prune_collinear()?;
        }
        Ok(())
    }

    /// Puts the `saved` meter changes back at their times, each rounded to a beat of its meter
    /// (the first one where `first` says).
    fn restore_meter(&mut self, saved: &[TimedMeterChange], first: FirstChange) -> Result<()> {
        let q0 = self.first_meter_position();
        let changes = saved.iter().enumerate().map(|(i, m)| {
            let position = if i == 0 && first == FirstChange::AtMeterStart {
                Some(q0)
            } else {
                Rational32::round_to_grid(self.quarter_at(m.time), m.signature.quarters_per_beat(), RoundMode::HalfUp)
            };
            let position = require_quarter(position, "restored meter position")?;
            Ok(MeterChange { position, signature: m.signature })
        });
        let changes = changes.collect::<Result<Vec<_>>>()?;
        self.meter = Meter::from_changes(changes).ok_or_else(|| Error::invariant("downbeat: no meter to restore"))?;
        self.snap_region_starts()
    }

    /// Multiplies the tempo of region `i` by `ratio` and sets its subdivision to `sub`. The region
    /// is re-gridded and stretched from its start; the timeline after it moves to where it ends.
    fn scale_region(&mut self, i: usize, ratio: Rational32, sub: Rational32) -> Result<()> {
        if ratio == Rational32::ONE {
            return Ok(());
        }
        if self.anchors.len() < 3 {
            // Two anchors: the second moves to give the segment the new tempo.
            let origin = self.anchors[0].time;
            let second = &mut self.anchors[1];
            second.time = (second.time - origin) / ratio.to_f64() + origin;
        } else {
            self.stretch_region(i, ratio)?;
        }
        self.regions[i].subdivision = sub;
        Ok(())
    }

    /// [`scale_region`](Self::scale_region) on three or more anchors: lays region `i` on its
    /// [stretched grid](Self::stretched_grid), up to the seam before the next region, which moves
    /// to follow.
    fn stretch_region(&mut self, i: usize, ratio: Rational32) -> Result<()> {
        let start = self.regions[i].start;
        let next_start = self.regions.get(i + 1).map(|r| r.start);
        // Region end, beat length there, and where the stretch stops following the old grid.
        let (end, step, follow_until) = match next_start {
            None => {
                let last = self.last_anchor().quarter;
                (last, self.beat_length(last), last)
            }
            Some(next) => {
                let step = self.beat_length(self.beats_to_quarters(self.quarters_to_beats(next) - 1));
                (next, step, (next - step * FOLLOW_BEATS).max(start))
            }
        };
        let end_time = self.time_at(end);
        let (first_beat, last_beat) = (self.quarters_to_beats(start), self.quarters_to_beats(end));
        self.regrid_and_smooth(BeatRange::new(first_beat.floor(), last_beat.ceil()))?;
        let beat_s = 60.0 / self.tempo_at(follow_until) * step.to_f64() / ratio.to_f64();
        let mut beats = self.stretched_grid(&Stretch { start, step, ratio, follow_until, beat_s, end_time });
        if beats.last().is_none_or(|b| b.time.is_nan() || b.time <= end_time) {
            return Err(Error::invariant("downbeat: rescaled region never reaches its end"));
        }
        let range = self.count_before(start)..next_start.map_or(self.anchors.len(), |next| self.count_before(next));
        let Some(next) = next_start else {
            return self.replace_anchors(range, beats);
        };
        // Beats up to the seam, always keeping the first.
        let latest = end_time - beat_s * SEAM_BEATS;
        let kept = beats.iter().rposition(|b| b.time <= latest).unwrap_or(0);
        beats.truncate(kept + 1);
        let dq = (beats[kept].quarter + step) - next;
        let after = range.start + beats.len();
        self.replace_anchors(range, beats)?;
        self.shift_from(after, next, dq)
    }

    /// Beats of `stretch` with their times, up to the first past its end time.
    fn stretched_grid(&self, stretch: &Stretch) -> Vec<QuarterAnchor> {
        let &Stretch { start, step, ratio, follow_until, beat_s, end_time } = stretch;
        let mut beats = Vec::new();
        let mut quarter = start;
        // Set when the grid turns constant, at its first beat.
        let mut constant: Option<QuarterAnchor> = None;
        for _ in 0..MAX_STEPS {
            let (time, old_quarter) = match &constant {
                None => {
                    let old_quarter = start + (quarter - start) / ratio;
                    (self.time_at(old_quarter), Some(old_quarter))
                }
                Some(first) => (first.time + beat_s * ((quarter - first.quarter) / step).to_f64(), None),
            };
            beats.push(QuarterAnchor { quarter, time });
            if time > end_time {
                break;
            }
            if old_quarter.is_some_and(|old| old + step > follow_until) {
                constant = Some(QuarterAnchor { quarter, time });
            }
            quarter += step;
        }
        beats
    }

    /// Multiplies every region's tempo by `ratio` (see [`scale_region`](Self::scale_region)),
    /// keeping the meter changes at their times.
    fn scale_tempo(&mut self, ratio: Rational32) -> Result<()> {
        let saved = self.meter_times();
        let first_change = self.anchor_rescaled_start(ratio)?;
        let mut i = 0;
        while i < self.regions.len() {
            if ratio == Rational32::new(1, 2) {
                self.merge_odd_beat_regions(i)?;
            }
            let mut sub = self.regions[i].subdivision / ratio;
            if sub.den() == 2 {
                sub *= 2;
            }
            self.scale_region(i, ratio, sub)?;
            i += 1;
        }
        if self.anchors.len() >= 3 {
            // From the first region to the end.
            let first = self.quarters_to_beats(self.regions[0].start);
            self.regrid_and_smooth(BeatRange { first: Some(first), last: None })?;
            self.prune_collinear()?;
        }
        self.restore_meter(&saved, first_change)
    }

    /// Before rescaling by `ratio`, anchors where the rescaled grid starts: the first meter
    /// position when the first region starts after it; else the first step back from it (in beats
    /// times the ratio's denominator) at or before the region start. Returns where the first meter
    /// change goes back.
    fn anchor_rescaled_start(&mut self, ratio: Rational32) -> Result<FirstChange> {
        let start = self.regions[0].start;
        let m0 = self.first_meter_position();
        if start > m0 {
            self.ensure_anchor(m0)?;
        } else if m0 > start {
            let step = self.beat_length(m0) * ratio.den();
            self.ensure_anchor(m0 - step * ((m0 - start) / step).ceil())?;
            return Ok(FirstChange::AtItsTime);
        }
        Ok(FirstChange::AtMeterStart)
    }

    /// Before halving the tempo: while region `i` has an odd number of beats, removes the next
    /// region so `i` absorbs it.
    fn merge_odd_beat_regions(&mut self, i: usize) -> Result<()> {
        while self.region_length_beats(i).is_some_and(|len| !(len / 2).is_integer()) {
            self.remove_region(i + 1)?;
        }
        Ok(())
    }

    /// Applies the meter `signature` with its first downbeat at `downbeat_time`: the downbeat
    /// becomes quarter 0, and the tempo is rescaled by `ratio` times the change of beat unit.
    pub(crate) fn apply_meter(
        &mut self,
        downbeat_time: f64,
        signature: TimeSignature,
        ratio: Rational32,
    ) -> Result<()> {
        self.move_to_quarter_zero(downbeat_time)?;
        self.start_at_quarter_zero()?;
        let first_den = self.meter.first().signature.denominator();
        let tempo_ratio = ratio * first_den / signature.denominator();
        if tempo_ratio != Rational32::ONE {
            self.scale_tempo(tempo_ratio)?;
        }
        let grid = signature.quarters_per_beat().min(Rational32::ONE);
        let bar_q = Rational32::round_to_grid(self.quarter_at(downbeat_time), grid, RoundMode::HalfAway);
        self.meter = Meter::new(MeterChange { position: require_quarter(bar_q, "bar position")?, signature });
        Ok(())
    }

    /// Moves the quarter nearest to `t` to quarter 0; with two anchors, moves the times instead.
    fn move_to_quarter_zero(&mut self, t: f64) -> Result<()> {
        if self.anchors.len() <= 2 {
            let dt = t - self.first_anchor().time;
            if dt != 0.0 {
                self.anchors.iter_mut().for_each(|a| a.time += dt);
            }
            return Ok(());
        }
        let n = Rational32::round_to_grid(self.quarter_at(t), Rational32::ONE, RoundMode::HalfUp);
        self.shift_quarters(-require_quarter(n, "downbeat quarter")?)
    }

    /// Drops anchors before quarter 0 a quarter at a time, or extends back to quarter 0 likewise.
    fn start_at_quarter_zero(&mut self) -> Result<()> {
        while self.first_anchor().quarter < Rational32::ZERO {
            self.ensure_anchor(self.first_anchor().quarter + 1)?;
            self.splice_anchors(0..1, [])?;
        }
        while self.first_anchor().quarter > Rational32::ZERO {
            self.ensure_anchor(self.first_anchor().quarter - 1)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
