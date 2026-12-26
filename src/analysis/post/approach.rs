//! How each sung note is approached: where its voice starts and where its pitch arrives.

use super::GridMap;
use crate::analysis::engine::EngineResult;
use crate::analysis::{Approach, Note};
use crate::dsp::GRID_RATE;

/// Quality (of a stable pitch) from which a grid point counts as voiced.
const VOICED_QUALITY: f64 = 0.5;
/// The voice starts at the first run of voiced points this long (s).
const VOICE_RUN_S: f64 = 0.02;
/// The pitch arrives at the first voiced run this long (s) within [`ARRIVAL_CENTS`] of the note.
const ARRIVAL_RUN_S: f64 = 0.03;
const ARRIVAL_CENTS: f64 = 50.0;

/// Points in a run of `seconds`.
fn run_points(seconds: f64) -> usize {
    (seconds * GRID_RATE) as usize
}

/// First point in `span` that starts `len` consecutive points where `ok` holds.
fn first_run(span: std::ops::Range<usize>, len: usize, ok: impl Fn(usize) -> bool) -> Option<usize> {
    let mut run = 0;
    span.into_iter()
        .find(|&k| {
            run = if ok(k) { run + 1 } else { 0 };
            run >= len
        })
        .map(|k| k + 1 - len)
}

/// The approach of `note`: voice onset and arrival searched between its sibilant head and tail.
/// None for silences, unpitched and wholly sibilant notes, and notes without a voiced run.
pub(super) fn approach(note: &Note, engine: &EngineResult, grid: &GridMap) -> Option<Approach> {
    let center = note.pitch_center.filter(|_| !note.silent && !note.post.sibilance.covers(note.len))?;
    let sibilance = note.post.sibilance;
    let voiced_start = note.start + sibilance.head_end().unwrap_or(0);
    let voiced_end = note.start + sibilance.tail_start_within(note.len).unwrap_or(note.len);
    let span = grid.span(voiced_start, voiced_end);
    let voiced = |k: usize| engine.stable_quality(k) >= VOICED_QUALITY && engine.cents[k] > 0.0;
    let onset = first_run(span.clone(), run_points(VOICE_RUN_S), voiced)?;
    let arrival = first_run(onset..span.end, run_points(ARRIVAL_RUN_S), |k| {
        voiced(k) && (engine.cents[k] - center).abs() <= ARRIVAL_CENTS
    });
    // A grid point as a sample offset from the note's start, inside the note.
    let offset = |k: usize| ((k as f64 / GRID_RATE * grid.sr).round() as i64 - note.start).clamp(0, note.len - 1);
    Some(Approach { voice_onset: offset(onset), arrival: arrival.map(offset) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_starts_where_enough_points_in_a_row_hold() {
        let ok = |k: usize| [false, true, false, true, true, true, false].get(k).copied().unwrap_or(false);
        assert_eq!(first_run(0..7, 3, ok), Some(3));
        assert_eq!(first_run(0..7, 1, ok), Some(1));
        assert_eq!(first_run(0..7, 4, ok), None);
        assert_eq!(first_run(4..7, 2, ok), Some(4));
    }
}
