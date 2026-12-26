//! Cutting a note in two at a sample position.

use super::pitch::{GridMap, NoteCurves, note_pitch_center, pitch_onset_offset};
use crate::analysis::engine::EngineResult;
use crate::analysis::{Attack, Note, PostInfo};
use crate::error::Result;

/// How far before its position an attack's onset lies, at most.
const ONSET_LEAD_S: f64 = 0.015;
/// A split this close after an attack's onset moves to the onset.
const SNAP_WINDOW_S: f64 = 0.04;
/// Shortest part either side of a split.
const MIN_PART_S: f64 = 0.03;

/// An unrefined note over `start..start + len` with no pitch, separation or attack.
pub(super) fn plain_note(start: i64, len: i64, silent: bool) -> Note {
    Note {
        start,
        len,
        separation: None,
        silent,
        pitch_center: None,
        quick_pitch_center: None,
        anchor: 0,
        release: 0,
        pitch_onset: 0,
        attack: None,
        approach: None,
        split: crate::analysis::Split::default(),
        post: PostInfo::unrefined(),
    }
}

/// Moves a split `position` back to the onset of the attack it falls in.
fn snap_to_attack(position: i64, attacks: &[Attack], sr: f64) -> i64 {
    let nearest = attacks
        .iter()
        .filter(|a| a.start < position && position < a.start + a.len)
        .min_by_key(|a| (a.position - position).abs());
    let Some(attack) = nearest else { return position };
    let onset = (attack.position - (sr * ONSET_LEAD_S) as i64).min(attack.start);
    if onset < position && position - onset < (sr * SNAP_WINDOW_S) as i64 { onset } else { position }
}

/// Splits `note` at `position` (snapped to an attack onset): left keeps the note's fields, right
/// starts plain. `None` if either part is shorter than `MIN_PART_S`.
pub(in crate::analysis) fn split_note(
    note: &Note,
    position: i64,
    attacks: &[Attack],
    engine: &EngineResult,
    grid: &GridMap,
) -> Result<Option<(Note, Note)>> {
    let sr = grid.sr;
    let position = snap_to_attack(position, attacks, sr);
    let margin = (sr * MIN_PART_S) as i64;
    let end = note.end();
    if position < note.start + margin || position >= end - margin {
        return Ok(None);
    }
    let left_curves = NoteCurves::of(engine, grid.span(note.start, position));
    let right_curves = NoteCurves::of(engine, grid.span(position, end));
    let (left_len, right_len) = (position - note.start, end - position);
    let left = Note {
        len: left_len,
        pitch_center: note_pitch_center(&left_curves, note.silent)?,
        release: left_len,
        pitch_onset: pitch_onset_offset(&left_curves, left_len),
        ..note.clone()
    };
    let right = Note {
        pitch_center: note_pitch_center(&right_curves, note.silent)?,
        release: right_len,
        pitch_onset: pitch_onset_offset(&right_curves, right_len),
        ..plain_note(position, right_len, note.silent)
    };
    Ok(Some((left, right)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::AttackOrigin;

    #[test]
    fn splits_snap_back_to_a_nearby_attack_onset() {
        let sr = 1000.0;
        let a = |start, len, position| Attack { start, len, position, origin: AttackOrigin::Separation };
        // Onset at min(position - 15, start) = 100; 120 is within 40 samples of it.
        assert_eq!(snap_to_attack(120, &[a(100, 100, 130)], sr), 100);
        assert_eq!(snap_to_attack(150, &[a(100, 100, 130)], sr), 150);
        // Outside every attack: unchanged.
        assert_eq!(snap_to_attack(90, &[a(100, 100, 130)], sr), 90);
        // The nearest attack wins; the first on a tie.
        assert_eq!(snap_to_attack(120, &[a(105, 100, 140), a(110, 100, 118)], sr), 103);
        assert_eq!(snap_to_attack(120, &[a(110, 100, 125), a(105, 100, 115)], sr), 110);
    }
}
