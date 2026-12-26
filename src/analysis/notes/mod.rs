//! Cutting the engine curves into notes: separations start notes, pitch merges undo the weak
//! ones, silences and short notes are tidied, then notes are measured and two-pitch notes split.

#[cfg(test)]
mod boundary_diag;
mod note_starts;
pub(super) mod pitch;
pub(super) mod splitting;
mod two_pitch;

use std::ops::Range;

use crate::analysis::engine::{EngineResult, SepFlags};
use crate::analysis::vibrato::vibrato_merge_weight;
use crate::analysis::{Attack, AttackOrigin, Note};
use crate::dsp::{GRID_RATE, VOICED_Q, first_max, grid_point, nearest_index, sample_of_point};
use crate::error::{Error, Result};
use crate::util::index::{clamp_to_len, signed};
use crate::util::par;
use note_starts::{Articulation, attack_separations, select_note_separations};
use pitch::{GridMap, NoteCurves, note_pitch_center, pitch_center, pitch_onset_offset, quick_pitch_center};
use splitting::plain_note;
use two_pitch::split_two_pitch_notes;

/// Audio before a first separation this late (s) is a note of its own.
const LEADING_NOTE_AFTER_S: f64 = 0.1;
/// Notes shorter than this (s) before a silence are absorbed into the note before.
const SHORT_NOTE_S: f64 = 0.07;
/// Attack window: at most this long (s) before the attack time, and this long.
const ATTACK_PRE_S: f64 = 0.004;
const ATTACK_LENGTH_S: f64 = 0.048;
/// Inactive note lasting this long (s), or coming first, is a silence.
const SILENCE_S: f64 = 1.0;
/// Edge margin of the activity search: this fraction of the note, at most [`INNER_MARGIN_S`].
const INNER_MARGIN_FRACTION: f64 = 0.1;
const INNER_MARGIN_S: f64 = 0.05;

/// Pitch jump (cents) that makes a separation strong whatever its kind.
const PITCH_JUMP_CENTS: f64 = 70.0;
/// Strength a pitch-change separation needs to be strong without a pitch jump.
const STRONG_PITCH_CHANGE: f64 = 1.0;
/// Strength a non-onset separation needs to be strong without a pitch jump.
const MIN_PLAIN_STRENGTH: f64 = 0.4;
/// At most this vibrato weight, every strong separation is real.
const VIBRATO_WEIGHT_FLOOR: f64 = 0.3;
/// Under vibrato, a strong separation is real when its jump (cents) reaches this per unit of
/// weight.
const CENTS_PER_WEIGHT: f64 = 500.0;
/// Strength above which a separation is real through any vibrato and keeps an unvoiced note apart.
const DECISIVE_STRENGTH: f64 = 1.5;
/// Re-articulation (a new syllable on the same pitch): the envelope dips before the attack and
/// rises from that low by at least this many dB after it...
const REARTICULATION_RISE_DB: f64 = 4.0;
/// ...and comes back to within this many dB of the level before the dip. (3 dB, the earlier
/// value, missed re-attacks that come back a little lower; 6 dB costs speech nothing.)
const REARTICULATION_RECOVERY_DB: f64 = 6.0;
/// Dip window (s): from this long before the attack to [`REARTICULATION_LAG_S`] after it.
const REARTICULATION_DIP_S: f64 = 0.06;
const REARTICULATION_LAG_S: f64 = 0.005;
/// The rise is measured up to this long (s) after the attack.
const REARTICULATION_RISE_S: f64 = 0.08;
/// The level before the dip is taken this long (s) before the dip's window.
const REARTICULATION_BEFORE_S: f64 = 0.2;
/// A repeated note keeps its pitch across the attack: the pitch is read from this far (s) from
/// the attack, past the consonant, to that far, on each side...
const REPEAT_WINDOW_S: (f64, f64) = (0.03, 0.15);
/// ...where at least this share of the points is voiced (quality at least
/// [`REPEAT_MIN_QUALITY`])...
const REPEAT_MIN_VOICED: f64 = 0.8;
const REPEAT_MIN_QUALITY: f64 = 0.5;
/// ...and the two sides' median pitches lie within this many cents.
const REPEAT_MAX_CENTS: f64 = 50.0;

/// A note while segmenting: sample span, starting separation, quick pitch.
#[derive(Clone, Debug)]
struct NoteSpan {
    start: i64,
    len: i64,
    /// Index into the engine's separations.
    separation: Option<usize>,
    silent: bool,
    quick_pitch_center: Option<f64>,
}

impl NoteSpan {
    fn new(start: i64, len: i64, separation: Option<usize>) -> NoteSpan {
        NoteSpan { start, len, separation, silent: false, quick_pitch_center: None }
    }

    fn silence(start: i64, len: i64) -> NoteSpan {
        NoteSpan { silent: true, ..NoteSpan::new(start, len, None) }
    }

    fn end(&self) -> i64 {
        self.start + self.len
    }
}

/// Sets each note's length to reach the next note's start (the last to `total`).
fn retile(notes: &mut [NoteSpan], total: i64) {
    for k in 0..notes.len() {
        let end = notes.get(k + 1).map_or(total, |next| next.start);
        notes[k].len = end - notes[k].start;
    }
}

/// Engine result being cut into notes.
struct Segmenter<'a> {
    engine: &'a EngineResult,
    sr: f64,
    total: i64,
    grid: GridMap,
}

impl<'a> Segmenter<'a> {
    fn new(engine: &'a EngineResult) -> Self {
        Segmenter { engine, sr: engine.sr, total: signed(engine.n_samples), grid: GridMap::of(engine) }
    }

    fn span(&self, start: i64, len: i64) -> Range<usize> {
        self.grid.span(start, start + len)
    }

    fn curves(&self, start: i64, len: i64) -> NoteCurves<'a> {
        NoteCurves::of(self.engine, self.span(start, len))
    }

    fn duration(&self) -> f64 {
        self.total as f64 / self.sr
    }

    /// One note per chosen separation, plus a leading note when the first one comes late.
    fn initial_notes(&self) -> Vec<NoteSpan> {
        let seps = &self.engine.separations;
        let mut out = Vec::new();
        for (i, &ci) in select_note_separations(seps, self.duration(), &self.articulations()).iter().enumerate() {
            if i == 0 && seps[ci].start_time > LEADING_NOTE_AFTER_S {
                out.push(NoteSpan::new(0, 0, None));
            }
            out.push(NoteSpan::new(nearest_index(seps[ci].start_time, self.sr), 0, Some(ci)));
        }
        if out.is_empty() {
            out.push(NoteSpan::new(0, 0, None));
        }
        retile(&mut out, self.total);
        out
    }

    /// Whether separation `sep` between `prev` and `note` stays: always when either has no pitch,
    /// else when strong (jump, kind-strength or re-articulation) and real under the vibrato weight.
    fn is_real_separation(&self, prev: &NoteSpan, note: &NoteSpan, sep: usize, weight: &[f64]) -> bool {
        // A note has a quick pitch only over grid points, so past here the grid is not empty.
        let (Some(prev_pitch), Some(pitch)) = (prev.quick_pitch_center, note.quick_pitch_center) else {
            return true;
        };
        let weight = weight[self.weight_index(sep)];
        let s = &self.engine.separations[sep];
        let jump = (prev_pitch - pitch).abs();
        let onset = s.flags.intersects(SepFlags::SIBILANT | SepFlags::ENERGY_MATCH | SepFlags::PITCHED_ONSET);
        let strong_for_kind = (!s.flags.is_pitch_change() || s.strength >= STRONG_PITCH_CHANGE)
            && (onset || s.strength >= MIN_PLAIN_STRENGTH);
        let strong = jump >= PITCH_JUMP_CENTS || strong_for_kind || self.is_rearticulation(sep);
        let real = weight <= VIBRATO_WEIGHT_FLOOR
            || onset
            || jump >= weight * CENTS_PER_WEIGHT
            || s.strength >= DECISIVE_STRENGTH;
        strong && real
    }

    /// Rise and recovery (dB) of the envelope around `sep`: the rise from the dip's low to the high
    /// after the attack, and that high against the level before the dip. `None` without grid
    /// points.
    fn envelope_around(&self, sep: usize) -> Option<(f64, f64)> {
        let env = &self.engine.curves.envelope;
        let last = env.len().checked_sub(1)?;
        let k = grid_point(self.engine.separations[sep].attack_time);
        let at = |dt: f64| clamp_to_len(k + (dt * GRID_RATE) as i64, last);
        let max = |from: f64, to: f64| env[at(from)..=at(to)].iter().copied().fold(0.0, f64::max);
        let low =
            env[at(-REARTICULATION_DIP_S)..=at(REARTICULATION_LAG_S)].iter().copied().fold(f64::INFINITY, f64::min);
        let high = max(0.0, REARTICULATION_RISE_S);
        let before = max(-REARTICULATION_DIP_S - REARTICULATION_BEFORE_S, -REARTICULATION_DIP_S);
        let db = |a: f64, b: f64| 20.0 * (a.max(f64::MIN_POSITIVE) / b.max(f64::MIN_POSITIVE)).log10();
        Some((db(high, low), db(high, before)))
    }

    /// Each separation's articulation: plain, a re-articulation (see [`REARTICULATION_RISE_DB`]),
    /// or a repeated note (a re-articulation that [keeps its pitch](Self::keeps_pitch)).
    fn articulations(&self) -> Vec<Articulation> {
        (0..self.engine.separations.len())
            .map(|sep| match (self.is_rearticulation(sep), self.keeps_pitch(sep)) {
                (false, _) => Articulation::Plain,
                (true, false) => Articulation::Rearticulated,
                (true, true) => Articulation::RepeatedNote,
            })
            .collect()
    }

    /// Whether the pitch is steady and unchanged across separation `sep`: both sides'
    /// [`REPEAT_WINDOW_S`] voiced, with medians within [`REPEAT_MAX_CENTS`].
    fn keeps_pitch(&self, sep: usize) -> bool {
        let k = grid_point(self.engine.separations[sep].attack_time);
        let (near, far) = REPEAT_WINDOW_S;
        match (self.voiced_median(k, -far, -near), self.voiced_median(k, near, far)) {
            (Some(before), Some(after)) => (before - after).abs() <= REPEAT_MAX_CENTS,
            _ => false,
        }
    }

    /// Median pitch (cents) of the voiced points from `from` to `to` s around grid point `k`, when
    /// at least [`REPEAT_MIN_VOICED`] of the points are voiced.
    fn voiced_median(&self, k: i64, from: f64, to: f64) -> Option<f64> {
        let cents = &self.engine.cents;
        let last = cents.len().checked_sub(1)?;
        let at = |dt: f64| clamp_to_len(k + (dt * GRID_RATE) as i64, last);
        let span = at(from)..at(to);
        let quality = &self.engine.curves.quality;
        let mut voiced: Vec<f64> =
            span.clone().filter(|&i| quality[i] >= REPEAT_MIN_QUALITY && cents[i] > 0.0).map(|i| cents[i]).collect();
        if span.is_empty() || (voiced.len() as f64) < REPEAT_MIN_VOICED * span.len() as f64 {
            return None;
        }
        voiced.sort_by(f64::total_cmp);
        Some(voiced[voiced.len() / 2])
    }

    /// Whether separation `sep` is a re-articulation.
    fn is_rearticulation(&self, sep: usize) -> bool {
        self.envelope_around(sep)
            .is_some_and(|(rise, recovery)| rise >= REARTICULATION_RISE_DB && recovery >= -REARTICULATION_RECOVERY_DB)
    }

    /// Grid point at which separation `sep`'s vibrato weight is read.
    fn weight_index(&self, sep: usize) -> usize {
        let k = grid_point(self.engine.separations[sep].attack_time);
        clamp_to_len(k, self.grid.points - 1)
    }

    /// Stable quality at each grid point.
    fn stable_quality(&self) -> Vec<f64> {
        (0..self.engine.curves.quality.len()).map(|k| self.engine.stable_quality(k)).collect()
    }

    /// `note` with its quick pitch center.
    fn with_quick_pitch(&self, note: &NoteSpan) -> NoteSpan {
        NoteSpan { quick_pitch_center: quick_pitch_center(&self.curves(note.start, note.len)), ..note.clone() }
    }

    /// Merges `note` into `prev`, which takes the merged note's full pitch center.
    fn absorb(&self, prev: &mut NoteSpan, note: &NoteSpan) -> Result<()> {
        prev.len += note.len;
        prev.quick_pitch_center = pitch_center(&self.curves(prev.start, prev.len))?;
        Ok(())
    }

    /// Merges a note into the one before when its separation is not real, then weak unvoiced notes.
    fn pitch_merge(&self, notes: &[NoteSpan]) -> Result<Vec<NoteSpan>> {
        let quality = self.stable_quality();
        let weight = vibrato_merge_weight(&self.engine.cents, &quality);
        let merged = self.merge_unreal_separations(notes, &weight)?;
        Ok(self.merge_weak_unvoiced(merged, &quality))
    }

    /// Merges each note whose separation is not real (under vibrato `weight`) into the one before.
    fn merge_unreal_separations(&self, notes: &[NoteSpan], weight: &[f64]) -> Result<Vec<NoteSpan>> {
        let mut merged: Vec<NoteSpan> = Vec::with_capacity(notes.len());
        for note in notes {
            let note = self.with_quick_pitch(note);
            if let Some(prev) = merged.last_mut()
                && let Some(sep) = note.separation
                && !self.is_real_separation(prev, &note, sep, weight)
            {
                self.absorb(prev, &note)?;
                continue;
            }
            merged.push(note);
        }
        Ok(merged)
    }

    /// Merges each unvoiced note (by stable `quality`) without a decisive separation into the one
    /// before.
    fn merge_weak_unvoiced(&self, notes: Vec<NoteSpan>, quality: &[f64]) -> Vec<NoteSpan> {
        let mut out: Vec<NoteSpan> = Vec::with_capacity(notes.len());
        for note in notes {
            let weak = note.separation.is_none_or(|ci| self.engine.separations[ci].strength <= DECISIVE_STRENGTH);
            let unvoiced = quality[self.span(note.start, note.len)].iter().all(|&v| v <= VOICED_Q);
            match out.last_mut() {
                Some(prev) if weak && unvoiced => prev.len += note.len,
                _ => out.push(note),
            }
        }
        out
    }

    /// Start of the first inactive run of at least [`SILENCE_S`] in `from..stop`, ending at the next
    /// active point or at `end`.
    fn long_inactive_run(&self, from: usize, stop: usize, end: usize) -> Option<usize> {
        let min_len = (GRID_RATE * SILENCE_S) as usize;
        let mut run_start = None;
        for (k, &on) in (from..).zip(&self.engine.curves.active[from..stop]) {
            match run_start {
                Some(start) if on => {
                    if k - start >= min_len {
                        return Some(start);
                    }
                    run_start = None;
                }
                None if !on => run_start = Some(k),
                _ => {}
            }
        }
        run_start.filter(|&start| end - start >= min_len)
    }

    /// Marks inactive notes as silences, and cuts a note at a long inactive run after its loudest
    /// point.
    fn silence_split(&self, notes: &[NoteSpan]) -> Vec<NoteSpan> {
        let energy = &self.engine.curves.energy;
        let min_silence = (GRID_RATE * SILENCE_S) as usize;
        let mut out = Vec::with_capacity(notes.len());
        for (i, note) in notes.iter().enumerate() {
            let Range { start: s, end: e } = self.span(note.start, note.len);
            // Look inside the note, away from its edges.
            let margin = (((e - s) as f64 * INNER_MARGIN_FRACTION) as usize).min((GRID_RATE * INNER_MARGIN_S) as usize);
            let inner = s + margin..e - margin;
            if inner.is_empty() || !self.engine.curves.active[inner.clone()].contains(&true) {
                let silent = i == 0 || min_silence <= e - s;
                out.push(if silent { NoteSpan::silence(note.start, note.len) } else { note.clone() });
                continue;
            }
            // `inner` is not empty here.
            let peak = inner.start + first_max(&energy[inner.clone()]).map_or(0, |(k, _)| k);
            let Some(run_start) = self.long_inactive_run(peak, inner.end, e) else {
                out.push(note.clone());
                continue;
            };
            let cut = sample_of_point(signed(run_start), self.sr);
            out.push(NoteSpan { len: cut - note.start, ..note.clone() });
            out.push(NoteSpan::silence(cut, note.end() - cut));
        }
        out
    }

    /// Absorbs a short note before a silence into the note before it (with the silence, if that is
    /// one). First and last notes stay.
    fn absorb_short_notes(&self, notes: &[NoteSpan]) -> Vec<NoteSpan> {
        let short = (SHORT_NOTE_S * self.sr) as i64;
        let mut out: Vec<NoteSpan> = Vec::with_capacity(notes.len());
        let mut rest = notes.iter().peekable();
        while let Some(note) = rest.next() {
            if let Some(prev) = out.last_mut()
                && let Some(next) = rest.peek()
                && next.silent
                && note.len < short
            {
                if prev.silent {
                    prev.len += note.len + next.len;
                    rest.next();
                } else {
                    prev.len += note.len;
                }
                continue;
            }
            out.push(note.clone());
        }
        out
    }

    /// Whether `note` must go: it does not start before `next`, or its separation's attack lies
    /// outside `note.start..next.start`.
    fn is_inconsistent(&self, note: &NoteSpan, next: &NoteSpan) -> bool {
        match note.separation {
            None => next.start <= note.start,
            Some(ci) => {
                let pos = nearest_index(self.engine.separations[ci].attack_time, self.sr);
                !(note.start <= pos && pos < next.start && note.start < next.start)
            }
        }
    }

    /// Drops inconsistent notes (judged against the next one), starts the first at 0 and re-tiles.
    fn drop_inconsistent(&self, notes: &[NoteSpan]) -> Result<Vec<NoteSpan>> {
        let mut kept: Vec<NoteSpan> =
            notes.windows(2).filter(|w| !self.is_inconsistent(&w[0], &w[1])).map(|w| w[0].clone()).collect();
        kept.extend(notes.last().cloned());
        let first = kept.first_mut().ok_or_else(|| Error::invariant("notes: segmentation left no note"))?;
        first.start = 0;
        retile(&mut kept, self.total);
        Ok(kept)
    }

    /// Measures each note's pitch and pitch relevance, and gives notes that start at an attack
    /// separation their attack and anchor.
    fn finish(&self, notes: &[NoteSpan]) -> Result<Vec<Note>> {
        let seps = &self.engine.separations;
        let mut starts_attack = vec![false; seps.len()];
        for ci in attack_separations(seps, self.duration()) {
            starts_attack[ci] = true;
        }
        par::map(notes.len(), |k| {
            let span = &notes[k];
            let curves = self.curves(span.start, span.len);
            let mut note = Note {
                separation: span.separation.map(|ci| seps[ci].clone()),
                quick_pitch_center: span.quick_pitch_center,
                pitch_center: note_pitch_center(&curves, span.silent)?,
                release: span.len,
                pitch_onset: pitch_onset_offset(&curves, span.len),
                ..plain_note(span.start, span.len, span.silent)
            };
            if let Some(ci) = span.separation
                && starts_attack[ci]
            {
                let attack = self.separation_attack(span, ci);
                note.anchor = (attack.position - span.start).max(0).min(span.len);
                note.attack = Some(attack);
            }
            Ok(note)
        })
        .into_iter()
        .collect()
    }

    /// The attack of `span` at its separation `ci`: from at most [`ATTACK_PRE_S`] before the
    /// attack time, cut at the end of the note.
    fn separation_attack(&self, span: &NoteSpan, ci: usize) -> Attack {
        let pre_max = (self.sr * ATTACK_PRE_S).round() as i64;
        let attack_length = (self.sr * ATTACK_LENGTH_S).round() as i64;
        let position = nearest_index(self.engine.separations[ci].attack_time, self.sr);
        let start = (position - pre_max).max(span.start);
        let len = attack_length.min(span.end() - start);
        Attack { start, len, position, origin: AttackOrigin::Separation }
    }
}

/// Joins each run of neighboring silences into one silence.
fn merge_silences(notes: &[NoteSpan]) -> Vec<NoteSpan> {
    let mut out: Vec<NoteSpan> = Vec::with_capacity(notes.len());
    for note in notes {
        match out.last_mut() {
            Some(last) if note.silent && last.silent => last.len += note.len,
            _ => out.push(note.clone()),
        }
    }
    out
}

/// Checks the engine curves note cutting relies on: equal lengths, positive finite periods, and
/// finite slice curves with a non-negative quality.
fn check_engine(engine: &EngineResult) -> Result<()> {
    let c = &engine.curves;
    let points = c.period.len();
    let grid_lens = [c.quality.len(), c.stable.len(), c.envelope.len(), c.energy.len(), c.active.len()];
    if grid_lens.into_iter().chain([engine.cents.len()]).any(|n| n != points) {
        return Err(Error::invariant("notes: engine grid curves of different lengths"));
    }
    let slices = engine.slice_cents.len();
    if engine.slice_quality.len() != slices || engine.slice_envelope.len() != slices {
        return Err(Error::invariant("notes: engine slice curves of different lengths"));
    }
    if !c.period.iter().all(|&p| p.is_finite() && p > 0.0) {
        return Err(Error::invariant("notes: an engine period is not positive and finite"));
    }
    let finite = |curve: &[f64]| curve.iter().all(|v| v.is_finite());
    let slice_curves = [&engine.slice_cents, &engine.slice_quality, &engine.slice_envelope];
    if !slice_curves.into_iter().all(|curve| finite(curve)) || engine.slice_quality.iter().any(|&q| q < 0.0) {
        return Err(Error::invariant("notes: engine slice curves not finite, or a negative slice quality"));
    }
    Ok(())
}

/// Cuts the engine result into unrefined notes, sorted by start.
pub(crate) fn make_notes(engine: &EngineResult) -> Result<Vec<Note>> {
    check_engine(engine)?;
    let seg = Segmenter::new(engine);
    let notes = seg.initial_notes();
    let notes = seg.pitch_merge(&notes)?;
    let notes = seg.silence_split(&notes);
    let notes = seg.absorb_short_notes(&notes);
    let notes = merge_silences(&notes);
    let notes = seg.drop_inconsistent(&notes)?;
    let notes = seg.finish(&notes)?;
    split_two_pitch_notes(&notes, engine)
}

/// Separations [`select_note_separations`] chooses without envelope: every one is plain.
#[cfg(test)]
pub(crate) fn chosen_separations(seps: &[crate::analysis::engine::Separation], duration: f64) -> Vec<usize> {
    select_note_separations(seps, duration, &[])
}

/// Start times (s) kept by each step of [`make_notes`], for the framing tests.
#[cfg(test)]
pub(crate) fn step_starts(engine: &EngineResult) -> Result<Vec<(&'static str, Vec<f64>)>> {
    let seg = Segmenter::new(engine);
    let seps = &engine.separations;
    let chosen = select_note_separations(seps, seg.duration(), &seg.articulations());
    let sounded = |notes: &[NoteSpan]| notes.iter().filter(|n| !n.silent).map(|n| n.start as f64 / seg.sr).collect();
    let merged = seg.pitch_merge(&seg.initial_notes())?;
    let notes = make_notes(engine)?;
    Ok(vec![
        ("separations", seps.iter().map(|s| s.start_time).collect()),
        ("chosen", chosen.iter().map(|&c| seps[c].start_time).collect()),
        (
            "chosen pitched-only",
            chosen.iter().filter(|&&c| seps[c].flags == SepFlags::PITCHED_ONSET).map(|&c| seps[c].start_time).collect(),
        ),
        ("pitch-merged", sounded(&merged)),
        ("notes", notes.iter().filter(|n| !n.silent).map(|n| n.start as f64 / seg.sr).collect()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::{GridCurves, Separation};
    use splitting::split_note;

    const SR: f64 = 44100.0;

    /// Silent, unvoiced engine result of `points` grid points (100 samples each).
    fn engine(points: usize, separations: Vec<Separation>) -> EngineResult {
        EngineResult {
            sr: SR,
            n_samples: 100 * points,
            curves: GridCurves {
                period: vec![100.0; points],
                quality: vec![0.0; points],
                stable: vec![true; points],
                envelope: vec![0.0; points],
                energy: vec![0.0; points],
                active: vec![true; points],
            },
            cents: vec![0.0; points],
            slice_cents: vec![],
            slice_quality: vec![],
            slice_envelope: vec![],
            separations,
        }
    }

    /// Onset whose attack and note start are at `t` s.
    fn onset(t: f64) -> Separation {
        Separation {
            attack_time: t,
            start_time: t,
            strength: 1.0,
            flags: SepFlags::ANY_ONSET,
            post_energy_max: 1.0,
            ..Separation::default()
        }
    }

    /// Breaks one engine curve.
    type Damage = fn(&mut EngineResult);

    #[test]
    fn notes_are_cut_only_from_finite_engine_curves() {
        let mut e = engine(100, vec![]);
        (e.slice_cents, e.slice_quality, e.slice_envelope) = (vec![6000.0; 10], vec![0.5; 10], vec![1.0; 10]);
        assert!(make_notes(&e).is_ok());
        let broken: [(&str, Damage); 6] = [
            ("a grid curve too short", |e| e.curves.stable.truncate(99)),
            ("a slice curve too short", |e| e.slice_envelope.truncate(9)),
            ("a zero period", |e| e.curves.period[50] = 0.0),
            ("an infinite period", |e| e.curves.period[50] = f64::INFINITY),
            ("a NaN slice pitch", |e| e.slice_cents[5] = f64::NAN),
            ("a negative slice quality", |e| e.slice_quality[5] = -0.1),
        ];
        for (what, damage) in broken {
            let mut e = e.clone();
            damage(&mut e);
            assert!(matches!(make_notes(&e), Err(Error::Invariant(_))), "{what}");
        }
    }

    #[test]
    fn weight_index_clamps_to_the_last_grid_point() {
        // 11 points: the last is point 10, at 1000 samples.
        let e = engine(11, vec![onset(2000.0 / SR), onset(1000.0 / SR), onset(500.0 / SR)]);
        let seg = Segmenter::new(&e);
        assert_eq!([0, 1, 2].map(|sep| seg.weight_index(sep)), [10, 10, 5]);
    }

    #[test]
    fn the_pitch_merge_reads_no_vibrato_weight_without_grid_points() {
        // No grid points: no weight to read, and no note has a pitch.
        let e = engine(0, vec![onset(0.0)]);
        let seg = Segmenter::new(&e);
        let merged = seg.pitch_merge(&[NoteSpan::new(0, 0, None), NoteSpan::new(0, 0, Some(0))]).unwrap();
        assert_eq!(merged.len(), 1, "the unvoiced note joins the one before it");
    }

    #[test]
    fn attack_position_is_the_sample_of_its_attack_time() {
        // These times convert to a sample a hair below the integer.
        for at in [22055, 22056, 22064, 22073] {
            let e = engine(441, vec![onset(at as f64 / SR)]);
            let seg = Segmenter::new(&e);
            let notes = [NoteSpan::new(0, at, None), NoteSpan::new(at, 44100 - at, Some(0))];
            let out = seg.finish(&notes).unwrap();
            assert_eq!(out[1].attack.map(|a| a.position), Some(at), "attack at {at}");
            assert_eq!(seg.initial_notes()[1].start, at);
        }
    }

    #[test]
    fn attack_is_cut_at_the_end_of_its_note() {
        // The 1000-sample note is shorter than an attack (2117 samples).
        let e = engine(441, vec![onset(0.5)]);
        let seg = Segmenter::new(&e);
        let notes =
            [NoteSpan::new(0, 22050, None), NoteSpan::new(22050, 1000, Some(0)), NoteSpan::new(23050, 21050, None)];
        let out = seg.finish(&notes).unwrap();
        assert_eq!(
            out[1].attack,
            Some(Attack { start: 22050, len: 1000, position: 22050, origin: AttackOrigin::Separation })
        );
    }

    #[test]
    fn silences_have_no_pitch() {
        // Unvoiced curves still measure a pitch center (from all of the stretch).
        let e = engine(441, vec![onset(0.5)]);
        let seg = Segmenter::new(&e);
        let notes = [NoteSpan::silence(0, 22050), NoteSpan::new(22050, 22050, Some(0))];
        let out = seg.finish(&notes).unwrap();
        assert_eq!((out[0].pitch_center, out[0].quick_pitch_center), (None, None), "the silence");
        assert!(out[1].pitch_center.is_some(), "the note");
        let (left, right) = split_note(&out[0], 11025, &[], &e, &seg.grid).unwrap().unwrap();
        assert_eq!((left.pitch_center, right.pitch_center), (None, None), "the parts of the silence");
        let (left, right) = split_note(&out[1], 33075, &[], &e, &seg.grid).unwrap().unwrap();
        assert!(left.pitch_center.is_some() && right.pitch_center.is_some(), "the parts of the note");
    }

    /// Each note's start, length and whether it is a silence.
    fn spans(notes: &[NoteSpan]) -> Vec<(i64, i64, bool)> {
        notes.iter().map(|n| (n.start, n.len, n.silent)).collect()
    }

    #[test]
    fn a_long_inactive_run_after_the_loudest_point_is_split_off_as_a_silence() {
        // 1000 points of 100 samples, active up to point 500 and loudest at point 100.
        let mut e = engine(1000, vec![]);
        e.curves.active[500..].fill(false);
        e.curves.energy[100] = 1.0;
        let whole = [NoteSpan::new(0, 100_000, None)];
        assert_eq!(spans(&Segmenter::new(&e).silence_split(&whole)), [(0, 50_000, false), (50_000, 50_000, true)]);
        // An inactive run shorter than a second stays in the note.
        e.curves.active[900..].fill(true);
        assert_eq!(spans(&Segmenter::new(&e).silence_split(&whole)), [(0, 100_000, false)]);
        // So does one before the loudest point.
        e.curves.active.fill(true);
        e.curves.active[..450].fill(false);
        e.curves.energy[600] = 2.0;
        assert_eq!(spans(&Segmenter::new(&e).silence_split(&whole)), [(0, 100_000, false)]);
    }

    #[test]
    fn a_note_without_activity_is_a_silence_when_it_comes_first_or_lasts_a_second() {
        let mut e = engine(1000, vec![]);
        e.curves.active.fill(false);
        let notes =
            [NoteSpan::new(0, 10_000, None), NoteSpan::new(10_000, 10_000, None), NoteSpan::new(20_000, 80_000, None)];
        let out = Segmenter::new(&e).silence_split(&notes);
        assert_eq!(spans(&out), [(0, 10_000, true), (10_000, 10_000, false), (20_000, 80_000, true)]);
    }

    #[test]
    fn a_short_note_before_a_silence_is_absorbed_into_the_note_before_it() {
        let e = engine(1000, vec![]);
        let seg = Segmenter::new(&e);
        let short = (SHORT_NOTE_S * SR) as i64 - 1;
        let (sung, silence) = (|start, len| NoteSpan::new(start, len, None), NoteSpan::silence);
        let after = 10_000 + short;
        // Into a sung note; into a silence, with the silence after it.
        let out = seg.absorb_short_notes(&[sung(0, 10_000), sung(10_000, short), silence(after, 5000)]);
        assert_eq!(spans(&out), [(0, after, false), (after, 5000, true)]);
        let out = seg.absorb_short_notes(&[silence(0, 10_000), sung(10_000, short), silence(after, 5000)]);
        assert_eq!(spans(&out), [(0, after + 5000, true)]);
        // A note of `SHORT_NOTE_S`, a short note before a sung one, and a short first note stay.
        let out = seg.absorb_short_notes(&[sung(0, 10_000), sung(10_000, short + 1), silence(after + 1, 5000)]);
        assert_eq!(out.len(), 3);
        let out = seg.absorb_short_notes(&[sung(0, 10_000), sung(10_000, short), sung(after, 5000)]);
        assert_eq!(out.len(), 3);
        assert_eq!(seg.absorb_short_notes(&[sung(0, short), silence(short, 5000)]).len(), 2);
    }

    #[test]
    fn retile_runs_each_note_to_the_next() {
        let mut s = vec![NoteSpan::new(0, 0, None), NoteSpan::new(10, 0, Some(1)), NoteSpan::new(25, 0, None)];
        retile(&mut s, 40);
        assert_eq!(s.iter().map(|x| x.len).collect::<Vec<_>>(), [10, 15, 15]);
    }

    /// Weak pitch-change separation at 0.5 s (point 220) on a 0.1 envelope that `shape` reshapes.
    fn weak_separation_between_same_pitches(shape: impl Fn(&mut [f64])) -> EngineResult {
        let sep = Separation {
            attack_time: 0.5,
            start_time: 0.5,
            strength: 0.5,
            flags: SepFlags::PITCH_CHANGE,
            ..Separation::default()
        };
        let mut e = engine(441, vec![sep]);
        e.curves.envelope.fill(0.1);
        shape(&mut e.curves.envelope);
        e
    }

    /// Whether the weak separation of `e` stays between two same-pitch notes at vibrato `weight`.
    fn stays(e: &EngineResult, weight: f64) -> bool {
        let seg = Segmenter::new(e);
        let pitched =
            |start: i64, len: i64, sep| NoteSpan { quick_pitch_center: Some(6000.0), ..NoteSpan::new(start, len, sep) };
        seg.is_real_separation(&pitched(0, 22050, None), &pitched(22050, 22050, Some(0)), 0, &vec![weight; 441])
    }

    /// The envelope's rise and recovery around the weak separation of `e`, rounded to 0.01 dB.
    fn around(e: &EngineResult) -> Option<(f64, f64)> {
        let round = |x: f64| (x * 100.0).round() / 100.0;
        Segmenter::new(e).envelope_around(0).map(|(rise, recovery)| (round(rise), round(recovery)))
    }

    #[test]
    fn a_weak_separation_on_the_same_pitch_stays_where_the_voice_attacks_again() {
        // A flat envelope: the pitch carries on, so the separation goes.
        let flat = weak_separation_between_same_pitches(|_| {});
        assert_eq!(around(&flat), Some((0.0, 0.0)));
        assert!(!stays(&flat, 0.0));
        // A 20 ms dip before the attack that comes back: a 6 dB re-articulation.
        let dip = |depth: f64| move |env: &mut [f64]| env[212..220].fill(0.1 * depth);
        let rearticulated = weak_separation_between_same_pitches(dip(0.5));
        assert_eq!(around(&rearticulated), Some((6.02, 0.0)));
        assert!(stays(&rearticulated, 0.0));
        // A dip of 2 dB is too shallow.
        assert!(!stays(&weak_separation_between_same_pitches(dip(0.8)), 0.0));
        // Through vibrato the re-articulation is not enough without a pitch jump.
        assert!(!stays(&rearticulated, 1.0));
    }

    /// Strong onset at 0.3 s and a weak one (strength 0.3) at 0.5 s, on a 0.1 envelope `shape`
    /// reshapes.
    fn weak_onset_after_a_strong_one(shape: impl Fn(&mut [f64])) -> EngineResult {
        let weak = Separation { strength: 0.3, flags: SepFlags::ENERGY_MATCH, ..onset(0.5) };
        let mut e = engine(882, vec![onset(0.3), weak]);
        e.curves.envelope.fill(0.1);
        shape(&mut e.curves.envelope);
        e
    }

    /// The separations that start the initial notes of `e`.
    fn initial_separations(e: &EngineResult) -> Vec<usize> {
        Segmenter::new(e).initial_notes().iter().filter_map(|n| n.separation).collect()
    }

    #[test]
    fn a_weak_onset_close_to_a_chosen_one_starts_a_note_where_the_voice_attacks_again() {
        // Without a dip the weak onset is too close to the strong one: 0.3 x 0.2 / 0.7 = 0.086.
        assert_eq!(initial_separations(&weak_onset_after_a_strong_one(|_| {})), [0]);
        // The level dips by 6 dB just before it and comes back: the voice attacks again.
        let rearticulated = weak_onset_after_a_strong_one(|env| env[212..220].fill(0.05));
        assert_eq!(initial_separations(&rearticulated), [0, 1]);
    }

    /// The weak separation of [`weak_separation_between_same_pitches`] with a 6 dB re-articulation
    /// and voiced pitch `before` and `after` the attack (cents), unvoiced from point `unvoiced` on.
    fn sung_around(before: f64, after: f64, unvoiced: usize) -> EngineResult {
        let mut e = weak_separation_between_same_pitches(|env| env[212..220].fill(0.05));
        e.curves.quality.fill(0.9);
        e.curves.quality[unvoiced..].fill(0.0);
        e.cents[..220].fill(before);
        e.cents[220..].fill(after);
        e
    }

    #[test]
    fn a_rearticulation_on_an_unchanged_pitch_is_a_repeated_note() {
        let articulation = |e: &EngineResult| Segmenter::new(e).articulations()[0];
        assert_eq!(articulation(&sung_around(6000.0, 6000.0, 441)), Articulation::RepeatedNote);
        // 40 cents apart still counts; a semitone does not.
        assert_eq!(articulation(&sung_around(6000.0, 6040.0, 441)), Articulation::RepeatedNote);
        assert_eq!(articulation(&sung_around(6000.0, 6100.0, 441)), Articulation::Rearticulated);
        // Unvoiced after the consonant: no pitch to compare.
        assert_eq!(articulation(&sung_around(6000.0, 6000.0, 240)), Articulation::Rearticulated);
        // Without the dip there is no re-articulation at all.
        let mut flat = sung_around(6000.0, 6000.0, 441);
        flat.curves.envelope.fill(0.1);
        assert_eq!(articulation(&flat), Articulation::Plain);
    }

    #[test]
    fn a_fading_note_or_a_dip_away_from_the_attack_is_no_rearticulation() {
        // The level falls at the attack and stays down: a decay, not a new attack.
        let decay = weak_separation_between_same_pitches(|env| env[220..].fill(0.05));
        assert_eq!(around(&decay), Some((0.0, -6.02)));
        assert!(!stays(&decay, 0.0));
        // Faded 12 dB, then a 6 dB wobble that does not come back.
        let fading = weak_separation_between_same_pitches(|env| {
            env[150..].fill(0.025);
            env[212..220].fill(0.0125);
        });
        assert_eq!(around(&fading), Some((6.02, -12.04)));
        assert!(!stays(&fading, 0.0));
        // A dip that ends 100 ms before the attack belongs to something else.
        let early = weak_separation_between_same_pitches(|env| env[160..176].fill(0.05));
        assert_eq!(around(&early).map(|(rise, _)| rise), Some(0.0));
        // A rise that comes 100 ms after the attack is not its own.
        let late = weak_separation_between_same_pitches(|env| env[..264].fill(0.05));
        assert!(!stays(&late, 0.0));
        // Without grid points there is no envelope to read.
        assert_eq!(Segmenter::new(&engine(0, vec![onset(0.0)])).envelope_around(0), None);
    }
}
