//! Refines segmented notes: breath splits, then sibilant heads and tails and their attacks, then
//! each sung note's approach.

mod approach;
mod sibilants;
mod spectra;

use super::notes::pitch::GridMap;
use super::notes::splitting::split_note;
use crate::analysis::engine::EngineResult;
use crate::analysis::{Attack, AttackOrigin, Note, PostInfo, Sibilance, Split};
use crate::audio::Audio;
use crate::dsp::VOICED_Q;
use crate::error::Result;
use crate::util::index::signed;
use crate::util::par;
use sibilants::{breath_split_positions, sibilant_offsets};
use spectra::SliceSpectra;

/// Attack at a sibilant head's end: start before it, and length after it (s).
const SIBILANT_ATTACK_PRE_S: f64 = 0.004;
const SIBILANT_ATTACK_POST_S: f64 = 0.044;
/// Attack position, delay (s) after the head's end.
const SIBILANT_ATTACK_DELAY_S: f64 = 0.0001;
/// Cap on pitch deviations (cents).
const MAX_DEVIATION: f64 = 200.0;
/// Mean deviation (cents) below which the pitch is always steady.
const STEADY_DEVIATION: f64 = 10.0;
/// Floor of the sibilant share of sounding time.
const MIN_SIBILANT_SHARE: f64 = 0.05;
/// Otherwise steady when mean deviation (cents) times sibilant share is below this.
const MAX_SHARED_DEVIATION: f64 = 1.5;
/// Head share of its note above which the head gets no attack.
const MAX_HEAD_SHARE: f64 = 0.5;

/// The note has no voiced part, or its sibilant head covers it.
fn is_wholly_sibilant(note: &Note) -> bool {
    note.post.sibilance.covers(note.len)
}

/// Splits each note at its breaths; the pieces are sorted by start.
fn breath_separation(notes: &[Note], engine: &EngineResult, audio: &Audio, grid: &GridMap) -> Result<Vec<Note>> {
    let attacks: Vec<Attack> = notes.iter().filter_map(|n| n.attack).collect();
    let pieces = par::map_with(
        notes.len(),
        || SliceSpectra::new(audio, engine.sr),
        |spectra, k| note_pieces(&notes[k], &attacks, engine, spectra, grid),
    );
    let (mut originals, mut added) = (Vec::with_capacity(notes.len()), Vec::new());
    for pieces in pieces {
        let mut pieces = pieces?.into_iter();
        originals.extend(pieces.next());
        added.extend(pieces);
    }
    originals.extend(added);
    originals.sort_by_key(|n| n.start);
    Ok(originals)
}

/// Whether each grid point of `note` is voiced: stable, with quality at least [`VOICED_Q`].
fn voicing(note: &Note, engine: &EngineResult, grid: &GridMap) -> Vec<bool> {
    grid.span(note.start, note.end()).map(|k| engine.stable_quality(k) >= VOICED_Q).collect()
}

/// `note` split at each breath position in turn; the original's piece comes first.
fn note_pieces(
    note: &Note,
    attacks: &[Attack],
    engine: &EngineResult,
    spectra: &mut SliceSpectra,
    grid: &GridMap,
) -> Result<Vec<Note>> {
    let mut pieces = Vec::new();
    let mut rest = note.clone();
    for position in breath_split_positions(note, engine.sr, &voicing(note, engine, grid), spectra) {
        let Some((left, right)) = split_note(&rest, position, attacks, engine, grid)? else { break };
        pieces.push(left);
        rest = Note { split: Split { at_breath: true, ..right.split }, ..right };
    }
    pieces.push(rest);
    Ok(pieces)
}

/// `note` with the sibilant head and tail found for it.
fn with_sibilants(note: &Note, engine: &EngineResult, spectra: &mut SliceSpectra, grid: &GridMap) -> Note {
    let found = sibilant_offsets(note, engine.sr, &voicing(note, engine, grid), spectra);
    // How far the head reaches: no head reaches nothing.
    let head_reach = found.head_end().unwrap_or(0);
    let sibilance = if found == Sibilance::Whole || note.len < head_reach {
        Sibilance::Whole
    } else {
        // A head that reaches the end leaves no tail.
        Sibilance::edges(found.head_end(), found.tail_start().filter(|_| head_reach < note.len))
    };
    Note { post: PostInfo { sibilance, ..note.post }, ..note.clone() }
}

/// How long the sibilant parts of `note` last, in seconds.
fn sibilant_seconds(note: &Note, sr: f64) -> f64 {
    let sibilance = note.post.sibilance;
    if sibilance.covers(note.len) {
        return note.len as f64 / sr;
    }
    // A head end is a non-negative sample count, so this is never -0.0.
    let head = sibilance.head_end().map_or(0.0, |head| head as f64 / sr);
    match sibilance.tail_start_within(note.len) {
        Some(tail) => head + (note.len - tail) as f64 / sr,
        None => head,
    }
}

/// Cents from its pitch center of each voiced grid point of `note`, capped at `MAX_DEVIATION`.
fn pitch_deviations<'a>(note: &Note, engine: &'a EngineResult, grid: &GridMap) -> impl Iterator<Item = f64> + 'a {
    let span = grid.span(note.start, note.end());
    note.pitch_center.into_iter().flat_map(move |center| {
        span.clone()
            .filter(|&k| engine.stable_quality(k) >= VOICED_Q)
            .map(move |k| (engine.cents[k] - center).abs().min(MAX_DEVIATION))
    })
}

/// Whether voiced notes stay close enough to their pitch centers to drop sibilant parts.
fn is_pitch_consistent(notes: &[Note], engine: &EngineResult, grid: &GridMap) -> bool {
    let sr = engine.sr;
    let (mut total, mut count) = (0.0f64, 0usize);
    let (mut sounding_seconds, mut sib_seconds) = (0.0f64, 0.0f64);
    for note in notes.iter().filter(|n| !n.silent) {
        sib_seconds += sibilant_seconds(note, sr);
        sounding_seconds += note.len as f64 / sr;
        for d in pitch_deviations(note, engine, grid) {
            total += d;
            count += 1;
        }
    }
    if sounding_seconds == 0.0 || count == 0 {
        return false;
    }
    let share = (sib_seconds / sounding_seconds).max(MIN_SIBILANT_SHARE);
    let avg = total / count as f64;
    avg < STEADY_DEVIATION || avg * share < MAX_SHARED_DEVIATION
}

/// Attack of a note with a sibilant head: its own when the anchor is past the head, else one
/// placed at the head's end (if it fits in `total`); none when the head covers over half.
///
/// Sibilants are adjusted once, so the note's own attack never comes from a sibilant head.
fn sibilant_attack(note: &Note, sr: f64, total: i64) -> Option<Attack> {
    debug_assert!(
        note.attack.is_none_or(|a| a.origin != AttackOrigin::SibilantHead),
        "sibilant attacks are placed once"
    );
    if is_wholly_sibilant(note) {
        return None;
    }
    let Some(head_end) = note.post.sibilance.head_end() else {
        return note.attack;
    };
    // Past `is_wholly_sibilant`, the head ends inside the note.
    if head_end as f64 / note.len as f64 > MAX_HEAD_SHARE {
        return None;
    }
    match note.attack {
        Some(attack) if note.anchor >= head_end => Some(attack),
        _ => head_end_attack(note, head_end, sr, total),
    }
}

/// Attack just after the sibilant head ending `head_end` samples into `note`, if within `total`.
fn head_end_attack(note: &Note, head_end: i64, sr: f64, total: i64) -> Option<Attack> {
    let t = (note.start + head_end) as f64 / sr + SIBILANT_ATTACK_DELAY_S;
    let (pre, post) = (SIBILANT_ATTACK_PRE_S, SIBILANT_ATTACK_POST_S);
    let starts_in_source = t - pre >= 0.0;
    (starts_in_source && t + post < total as f64 / sr).then(|| {
        let pos = (sr * t).round() as i64;
        Attack {
            start: pos - (sr * pre).round() as i64,
            len: ((pre + post) * sr).round() as i64,
            position: pos,
            origin: AttackOrigin::SibilantHead,
        }
    })
}

/// `note` with its sibilant attack, anchor at the later of head end and attack, and head end.
fn adjust_for_sibilants(note: &Note, sr: f64, total: i64) -> Note {
    let attack = sibilant_attack(note, sr, total);
    let head = note.post.sibilance.head_end().filter(|_| !is_wholly_sibilant(note));
    let mut anchor = head.unwrap_or(0);
    if let Some(Attack { position: pos, .. }) = attack
        && anchor < pos - note.start
    {
        anchor = pos - note.start;
    }
    Note {
        attack,
        anchor,
        post: PostInfo { suggested_head_end: head, sibilants_kept: true, ..note.post },
        ..note.clone()
    }
}

/// Adjusts notes with sibilant parts. A wholly sibilant note takes the pitch of the last pitched
/// note before it (or the first one's, before any); silences give none.
fn keep_sibilants(notes: &[Note], sr: f64, total: i64) -> Vec<Note> {
    let mut out: Vec<Note> = Vec::with_capacity(notes.len());
    let mut last_pitch = notes.iter().filter(|n| !is_wholly_sibilant(n)).find_map(|n| n.pitch_center);
    for note in notes {
        let sibilance = note.post.sibilance;
        let whole = is_wholly_sibilant(note);
        let sibilant_part = whole || sibilance.head_end().is_some() || sibilance.tail_start_within(note.len).is_some();
        let mut adjusted = if sibilant_part { adjust_for_sibilants(note, sr, total) } else { note.clone() };
        if whole {
            adjusted.pitch_center = last_pitch;
        }
        last_pitch = adjusted.pitch_center.or(last_pitch);
        out.push(adjusted);
    }
    out
}

/// Refines [`make_notes`](super::notes::make_notes) output into final notes, sorted by start.
pub(crate) fn refine(notes: &[Note], audio: &Audio, engine: &EngineResult) -> Result<Vec<Note>> {
    debug_assert!(notes.windows(2).all(|w| w[0].start <= w[1].start), "notes sorted by start");
    debug_assert!(
        notes.iter().all(|n| n.post == PostInfo::unrefined() && n.approach.is_none()),
        "notes not yet refined"
    );
    let sr = engine.sr;
    let grid = GridMap::of(engine);
    let notes = breath_separation(notes, engine, audio, &grid)?;
    let notes: Vec<Note> = par::map_with(
        notes.len(),
        || SliceSpectra::new(audio, sr),
        |spectra, k| with_sibilants(&notes[k], engine, spectra, &grid),
    );
    let notes = settle_sibilants(notes, engine, &grid, signed(audio.mono.len()));
    Ok(notes.into_iter().map(|n| Note { approach: approach::approach(&n, engine, &grid), ..n }).collect())
}

/// Notes with sibilant parts dropped when [consistent](is_pitch_consistent), else
/// [kept](keep_sibilants).
fn settle_sibilants(notes: Vec<Note>, engine: &EngineResult, grid: &GridMap, total: i64) -> Vec<Note> {
    if is_pitch_consistent(&notes, engine, grid) {
        return notes
            .into_iter()
            .map(|n| Note { post: PostInfo { sibilance: Sibilance::None, ..n.post }, ..n })
            .collect();
    }
    keep_sibilants(&notes, engine.sr, total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::GridCurves;
    use crate::dsp::GRID_RATE;

    /// One-second note at 1 kHz from 1 s, anchored at `anchor`, with a sibilant head to `head_end`.
    fn note(head_end: i64, anchor: i64, attack: Option<Attack>) -> Note {
        Note {
            start: 1000,
            len: 1000,
            separation: None,
            silent: false,
            pitch_center: Some(6000.0),
            quick_pitch_center: Some(6000.0),
            anchor,
            release: 1000,
            pitch_onset: 0,
            attack,
            approach: None,
            split: Split::default(),
            post: PostInfo { sibilance: Sibilance::edges(Some(head_end), None), ..PostInfo::unrefined() },
        }
    }

    /// Engine result at 1 kHz with 441 voiced, stable grid points cycling through `cents`.
    fn voiced_engine(cents: &[f64]) -> EngineResult {
        let sr = 1000.0;
        let midi0_hz = 440.0 * 2f64.powf(-69.0 / 12.0);
        let period: Vec<f64> = (0..441).map(|k| sr / (midi0_hz * (cents[k % cents.len()] / 1200.0).exp2())).collect();
        let n = period.len();
        EngineResult {
            sr,
            n_samples: 1000,
            cents: period.iter().map(|&p| crate::dsp::period_cents(sr, p)).collect(),
            curves: GridCurves {
                period,
                quality: vec![1.0; n],
                stable: vec![true; n],
                envelope: vec![1.0; n],
                energy: vec![1.0; n],
                active: vec![true; n],
            },
            slice_cents: vec![],
            slice_quality: vec![],
            slice_envelope: vec![],
            separations: vec![],
        }
    }

    #[test]
    fn the_approach_is_where_the_voice_starts_and_where_the_pitch_arrives() {
        // A second at 1 kHz on C4: 100 ms unvoiced, a 100 ms scoop up from 200 cents under, then C4.
        let at = |seconds: f64| (seconds * GRID_RATE) as usize;
        let cents: Vec<f64> = (0..441)
            .map(|k| {
                if k < at(0.2) { 5800.0 + 200.0 * (k.saturating_sub(at(0.1))) as f64 / at(0.1) as f64 } else { 6000.0 }
            })
            .collect();
        let mut engine = voiced_engine(&cents);
        engine.curves.quality[..at(0.1)].fill(0.0);
        let grid = GridMap::of(&engine);
        let sung = Note { start: 0, ..note(0, 0, None) };
        let found = approach::approach(&sung, &engine, &grid).unwrap();
        assert!((99..=101).contains(&found.voice_onset), "{found:?}");
        // Within 50 cents three quarters of the way up the scoop.
        assert!(found.arrival.is_some_and(|a| (173..=177).contains(&a)), "{found:?}");
        // A pitch that never settles has no arrival; a silence has no approach.
        let far = Note { pitch_center: Some(6300.0), ..sung.clone() };
        assert_eq!(approach::approach(&far, &engine, &grid).unwrap().arrival, None);
        assert_eq!(approach::approach(&Note { silent: true, ..sung }, &engine, &grid), None);
    }

    #[test]
    fn steady_pitch_drops_the_sibilants_and_unsteady_pitch_keeps_them() {
        // Whole-second note at 6000 cents with a 100 ms sibilant head.
        let own = Attack { start: 50, len: 48, position: 60, origin: AttackOrigin::Separation };
        let sibilant = Note { start: 0, len: 1000, ..note(100, 60, Some(own)) };
        let notes = vec![sibilant.clone()];
        // Steady: every point within a cent of the center.
        let steady = voiced_engine(&[6000.0, 6001.0]);
        let settled = settle_sibilants(notes.clone(), &steady, &GridMap::of(&steady), 10_000);
        let dropped = Note { post: PostInfo { sibilance: Sibilance::None, ..sibilant.post }, ..sibilant.clone() };
        assert_eq!(settled, [dropped], "the sibilant head goes, and the note is otherwise as it was");
        // 30 cents off on average: past what the sibilant share allows.
        let unsteady = voiced_engine(&[5970.0, 6030.0]);
        let settled = settle_sibilants(notes, &unsteady, &GridMap::of(&unsteady), 10_000);
        assert_eq!(settled, keep_sibilants(std::slice::from_ref(&sibilant), 1000.0, 10_000));
        assert!(
            settled[0].post.sibilants_kept && settled[0].attack.is_some_and(|a| a.origin == AttackOrigin::SibilantHead),
            "{:?}",
            settled[0]
        );
        // 12 cents is past the 10 of a steady pitch, but a tenth of it is within the allowance.
        let slightly = voiced_engine(&[5988.0, 6012.0]);
        assert!(is_pitch_consistent(std::slice::from_ref(&sibilant), &slightly, &GridMap::of(&slightly)));
        let wholly = Note { post: PostInfo { sibilance: Sibilance::Whole, ..sibilant.post }, ..sibilant.clone() };
        assert!(!is_pitch_consistent(&[wholly], &unsteady, &GridMap::of(&unsteady)), "30 cents, all sibilant");
        let silence = Note { silent: true, ..sibilant };
        assert!(!is_pitch_consistent(&[silence], &steady, &GridMap::of(&steady)), "nothing sounding");
    }

    #[test]
    fn a_wholly_sibilant_note_takes_the_pitch_of_a_pitched_note() {
        // Wholly sibilant notes measure pitch over their unvoiced part (6900); silences have none.
        let wholly = Note {
            pitch_center: Some(6900.0),
            post: PostInfo { sibilance: Sibilance::Whole, ..PostInfo::unrefined() },
            ..note(0, 0, None)
        };
        let silence = Note { silent: true, pitch_center: None, post: PostInfo::unrefined(), ..note(0, 0, None) };
        let sung = |pitch| Note { pitch_center: Some(pitch), ..note(0, 0, None) };
        let pitches = |notes: &[Note]| keep_sibilants(notes, 1000.0, 10_000).iter().map(|n| n.pitch_center).collect();
        let notes = [
            wholly.clone(),
            silence.clone(),
            sung(6000.0),
            wholly.clone(),
            silence.clone(),
            wholly.clone(),
            sung(6200.0),
            wholly.clone(),
        ];
        let (low, high) = (Some(6000.0), Some(6200.0));
        let got: Vec<Option<f64>> = pitches(&notes);
        assert_eq!(got, [low, None, low, low, None, low, high, high], "the first pitched note's, then the last one's");
        let got: Vec<Option<f64>> = pitches(&[wholly.clone(), silence, wholly]);
        assert_eq!(got, [None, None, None], "no pitched note: no pitch, not the silence's or their own");
    }

    #[test]
    fn a_sibilant_head_keeps_or_replaces_the_attack() {
        let own = Attack { start: 1590, len: 20, position: 1600, origin: AttackOrigin::Separation };
        let at = |head_end: i64, anchor: i64, attack: Option<Attack>, total: i64| {
            sibilant_attack(&note(head_end, anchor, attack), 1000.0, total)
        };
        // Without a head the note keeps what it has.
        assert_eq!(at(0, 600, Some(own), 3000), Some(own));
        assert_eq!(at(0, 600, None, 3000), None);
        // A head over most of the note leaves it no attack.
        assert_eq!(at(600, 700, Some(own), 3000), None);
        // A shorter head keeps an attack anchored after it, and places one at its end otherwise.
        assert_eq!(at(400, 600, Some(own), 3000), Some(own));
        let placed = Some(Attack { start: 1396, len: 48, position: 1400, origin: AttackOrigin::SibilantHead });
        assert_eq!(at(400, 300, Some(own), 3000), placed);
        assert_eq!(at(400, 600, None, 3000), placed);
        // An attack that would run past the audio is not placed.
        assert_eq!(at(400, 600, None, 1420), None);
        // A head covering the whole note makes it wholly sibilant.
        assert_eq!(at(1000, 0, Some(own), 3000), None);
    }
}
