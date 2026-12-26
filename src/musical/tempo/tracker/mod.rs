//! The beat tracker: onset periodicity, tempo courses, beat sequences, segments, and finally a beat
//! grid of quarter anchors and regions. It works on note events, not the signal; `tempo::finalize`
//! turns the result into a timeline.

mod arena;
mod beat_grid;
mod beat_tracking;
pub(crate) mod candidates;
mod courses;
pub(crate) mod events;
mod math;
mod segments;
mod types;

use crate::error::Result;
pub(crate) use beat_grid::BeatGrid;
use beat_grid::build_beat_grid;
use beat_tracking::track_beats;
use candidates::{Periodicity, analyze_periodicity};
use courses::track_courses;
use events::Onset;
use segments::plan_segments;

/// `onsets` (sorted by time) of an input of `duration_s` seconds, moved so the first is at time 0
/// (the duration moved alike), and how far they moved back. `None` without onsets.
///
/// The tracker lays its analysis blocks from time 0, so the grid would otherwise depend on the
/// leading silence.
pub(crate) fn in_frame(onsets: &[Onset], duration_s: f64) -> Option<(Vec<Onset>, f64, f64)> {
    let origin = onsets.first()?.time;
    let moved = onsets.iter().map(|o| Onset { time: o.time - origin, weight: o.weight }).collect();
    Some((moved, duration_s - origin, origin))
}

/// The beat grid of `onsets` (sorted by time) in an input of `duration_s` seconds, tracked in
/// [`in_frame`]: leading silence moves the grid with the music and changes nothing else. `None`
/// without a usable grid.
pub(crate) fn track_onsets(onsets: &[Onset], duration_s: f64) -> Result<Option<BeatGrid>> {
    let Some((onsets, duration_s, origin)) = in_frame(onsets, duration_s) else { return Ok(None) };
    let Some(periodicity) = analyze_periodicity(&onsets, duration_s)? else { return Ok(None) };
    Ok(run_tracker(periodicity)?.map(|mut grid| {
        grid.anchors.iter_mut().for_each(|a| a.time += origin);
        grid
    }))
}

/// Tracks the beats of `periodicity`; `None` when it yields no usable beat grid.
fn run_tracker(mut periodicity: Periodicity) -> Result<Option<BeatGrid>> {
    let span = periodicity.span;
    let bpm_candidates = std::mem::take(&mut periodicity.bpm_candidates);
    let Some(mut tracks) = track_courses(&periodicity) else {
        return Ok(None);
    };
    track_beats(&mut tracks);
    let Some(plan) = plan_segments(&mut tracks, &bpm_candidates, span.duration)? else {
        return Ok(None);
    };
    build_beat_grid(&mut tracks, plan, &span)
}

/// What each stage of [`run_tracker`] decided, to diagnose which decision an onset change flips.
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct TrackerTrace {
    /// The BPM candidates of the periodicity analysis.
    pub(crate) bpm_candidates: Vec<f64>,
    /// Each block's chosen period (seconds), 0 without one.
    pub(crate) block_periods: Vec<f64>,
    /// The change points (seconds).
    pub(crate) change_points: Vec<f64>,
    /// The overall tempo `choose_tempo` reads, BPM.
    pub(crate) bpm_best: Option<f64>,
    /// The planned segments.
    pub(crate) segments: Vec<TracedSegment>,
    pub(crate) subdivision: Option<u8>,
    pub(crate) grid: Option<BeatGrid>,
}

/// A planned segment as [`TrackerTrace`] records it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct TracedSegment {
    /// Start, seconds.
    pub(crate) start: f64,
    /// End, seconds.
    pub(crate) end: f64,
    /// Beat period at the middle, seconds.
    pub(crate) period: f64,
    /// Beats in it.
    pub(crate) beats: usize,
}

/// [`run_tracker`], recording what each stage decided.
#[cfg(test)]
pub(crate) fn trace_tracker(mut periodicity: Periodicity) -> Result<TrackerTrace> {
    let span = periodicity.span;
    let bpm_candidates = std::mem::take(&mut periodicity.bpm_candidates);
    let mut trace = TrackerTrace { bpm_candidates: bpm_candidates.clone(), ..TrackerTrace::default() };
    let Some(mut tracks) = track_courses(&periodicity) else {
        return Ok(trace);
    };
    trace.block_periods = tracks.blocks.iter().map(|b| b.period.map_or(0.0, |p| tracks.arena.periods[p].lag)).collect();
    trace.change_points = tracks.change_points.clone();
    track_beats(&mut tracks);
    let Some(plan) = plan_segments(&mut tracks, &bpm_candidates, span.duration)? else {
        return Ok(trace);
    };
    trace.bpm_best = Some(60.0 / plan.beat_period);
    trace.subdivision = Some(plan.subdivision.parts());
    trace.segments = plan
        .segments
        .iter()
        .map(|s| {
            let course = tracks.arena.ranges[s.source].course;
            TracedSegment {
                start: s.start,
                end: s.end,
                period: tracks.arena.period_at((s.start + s.end) * 0.5, course),
                beats: s.beats.len(),
            }
        })
        .collect();
    trace.grid = build_beat_grid(&mut tracks, plan, &span)?;
    Ok(trace)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leading_silence_moves_the_grid_and_nothing_else() {
        let mut rng = notebend_testkit::XorShift64::new(0x2a);
        let mut onsets = Vec::new();
        let mut t = 0.4;
        while t < 20.0 {
            onsets.push(Onset { time: t + rng.uniform(-0.015, 0.015), weight: rng.uniform(0.2, 1.0) });
            t += if rng.int(0, 2) == 0 { 0.3 } else { 0.6 };
        }
        let grid = |shift: f64| {
            let moved: Vec<Onset> = onsets.iter().map(|o| Onset { time: o.time + shift, weight: o.weight }).collect();
            track_onsets(&moved, 21.0 + shift).unwrap().expect("a grid")
        };
        let base = grid(0.0);
        for shift in [0.0137, 0.25, 1.37] {
            let moved = grid(shift);
            assert_eq!((moved.anchors.len(), &moved.regions), (base.anchors.len(), &base.regions), "after {shift} s");
            for (a, b) in moved.anchors.iter().zip(&base.anchors) {
                assert!(
                    a.quarter == b.quarter && (a.time - shift - b.time).abs() < 1e-9,
                    "after {shift} s: {a:?} {b:?}"
                );
            }
        }
    }
}
