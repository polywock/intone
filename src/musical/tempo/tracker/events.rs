//! Tempo events from the detected notes: onsets (attacks, weak note starts, one per sounding
//! element) weighted for the periodicity analysis, and the element events the meter uses.

use crate::analysis::engine::EngineResult;
use crate::analysis::slices::slices_per_note;
use crate::analysis::{Attack, AttackOrigin, Note};
use crate::dsp::grid::{grid_point, grid_time};
use crate::dsp::hops::slice_hop;
use crate::error::{Error, Result};
use crate::util::index::{index_of, signed};
use std::cmp::Ordering;

/// Quality of an attack the user placed explicitly.
const EXPLICIT_ATTACK_QUALITY: f64 = 0.5;
/// Attack quality is `strength² * ATTACK_QUALITY_SCALE`.
const ATTACK_QUALITY_SCALE: f64 = 0.15;
/// Attack qualities below this knee are compressed to `ATTACK_QUALITY_FLOOR + q / 3`, meeting the
/// uncompressed quality at the knee.
const ATTACK_QUALITY_KNEE: f64 = 0.06;
/// The least quality an attack below the knee keeps.
const ATTACK_QUALITY_FLOOR: f64 = 0.04;

/// Spacing assumed between attacks when there are too few to measure it, in seconds.
const DEFAULT_ATTACK_SPACING_S: f64 = 0.4;
/// A weak onset is kept only this far (seconds) from every attack, or less when attacks are dense.
const MAX_WEAK_GAP_S: f64 = 0.4;
/// Weak onsets carry at most this weight.
const WEAK_ONSET_WEIGHT: f64 = 0.2;
/// Analysis grid points tracked below this quality are unvoiced (a consonant's noise) ...
const UNVOICED_QUALITY: f64 = 0.5;
/// ... and at or above this quality voiced.
const VOICED_QUALITY: f64 = 0.85;
/// A voicing onset rises from unvoiced to voiced within this many seconds: an abrupt start, whose
/// time small changes would not move.
const MAX_VOICING_RISE_S: f64 = 0.04;
/// An unvoiced head at least this long (seconds) starting a note is a consonant.
const MIN_CONSONANT_S: f64 = 0.03;
/// The frequency of MIDI note 0 (pitch 0 cents), in Hz.
const MIDI_ZERO_HZ: f64 = 8.175_799;
/// Element events are weighted by `sqrt(PITCH_WEIGHT_HZ / f0)`: lower notes weigh more.
const PITCH_WEIGHT_HZ: f64 = 400.0;

/// A detected note as the tempo tracker sees it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TempoElement {
    start: i64,
    len: i64,
    anchor: i64,
    release: i64,
    /// The note's pitch in cents.
    pitch_center: Option<f64>,
    silent: bool,
    spectral_sums: Vec<f64>,
    attack: Option<ElementAttack>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ElementAttack {
    identity: Attack,
    quality: f64,
}

/// How clearly `note`'s attack marks an onset, from its separation strength.
fn attack_quality(note: &Note) -> Result<f64> {
    if note.attack.is_some_and(|a| a.origin == AttackOrigin::SibilantHead) {
        return Ok(EXPLICIT_ATTACK_QUALITY);
    }
    let sep = note
        .separation
        .as_ref()
        .ok_or_else(|| Error::invariant(format!("tempo: note at {} has an attack but no separation", note.start)))?;
    let q = (sep.strength * sep.strength) * ATTACK_QUALITY_SCALE;
    Ok(if q < ATTACK_QUALITY_KNEE { ATTACK_QUALITY_FLOOR + q / 3.0 } else { q })
}

/// The order notes become tempo elements: plain notes by start, then pitch-split halves (deepest
/// last), then notes split off at a breath. Of notes sharing an attack, the first gives its onset
/// (see [`feed_events`]).
fn element_order(notes: &[Note]) -> Vec<usize> {
    let breath = |k: usize| notes[k].split.at_breath;
    let mut order: Vec<usize> = (0..notes.len()).collect();
    order.sort_by_key(|&k| notes[k].start);
    let mut depth: Vec<Option<usize>> = vec![None; notes.len()];
    let mut prev: Option<usize> = None;
    for &k in &order {
        if breath(k) {
            continue;
        }
        if notes[k].split.at_pitch {
            depth[k] = Some(prev.map_or(1, |p| depth[p].unwrap_or(0) + 1));
        }
        prev = Some(k);
    }
    let mut out: Vec<usize> = order.iter().copied().filter(|&k| depth[k].is_none() && !breath(k)).collect();
    let mut pitch_halves: Vec<usize> = order.iter().copied().filter(|&k| depth[k].is_some()).collect();
    pitch_halves.sort_by_key(|&k| (depth[k], notes[k].start));
    out.extend(pitch_halves);
    out.extend(order.iter().copied().filter(|&k| breath(k)));
    out
}

/// Where a note's voicing over `start..end` (seconds) begins, when a consonant comes first, on the
/// grid's tracking `quality`: halfway between the last unvoiced point before the first voiced one
/// and that point, if they are at most [`MAX_VOICING_RISE_S`] apart and at least
/// [`MIN_CONSONANT_S`] after the start. `None` if the note starts voiced, is never voiced, or its
/// voicing rises gradually.
fn voicing_onset(start: f64, end: f64, quality: &[f64]) -> Option<f64> {
    let (first, last) = (grid_point(start), grid_point(end));
    // Not for a note reaching before the grid.
    if first < 0 || last < 0 {
        return None;
    }
    let at = |k: i64| quality[index_of(k)];
    let voiced = (first..last.min(signed(quality.len()))).find(|&k| at(k) >= VOICED_QUALITY)?;
    let unvoiced = (first..voiced).rev().find(|&k| at(k) < UNVOICED_QUALITY)?;
    let rise = grid_time(voiced - unvoiced);
    let onset = 0.5 * (grid_time(unvoiced) + grid_time(voiced));
    (rise <= MAX_VOICING_RISE_S && onset - start >= MIN_CONSONANT_S).then_some(onset)
}

/// The notes as tempo elements, in [`element_order`], with attack qualities and spectral sums. A
/// note starting with a consonant is anchored where its voicing begins: a sung beat falls on the
/// vowel.
pub(crate) fn tempo_elements(notes: &[Note], engine: &EngineResult) -> Result<Vec<TempoElement>> {
    let sums = &engine.slice_envelope;
    let per_note = slices_per_note(notes, sums.len(), engine.sr, signed(slice_hop(engine.sr)));
    let mut out = Vec::with_capacity(notes.len());
    for k in element_order(notes) {
        let note = &notes[k];
        let attack = match note.attack {
            Some(identity) => Some(ElementAttack { identity, quality: attack_quality(note)? }),
            None => None,
        };
        let (start_s, end_s) = (note.start as f64 / engine.sr, (note.start + note.len) as f64 / engine.sr);
        let voicing = voicing_onset(start_s, end_s, &engine.curves.quality);
        // The voicing as a sample offset from the note's start, inside the note.
        let voicing = voicing.map(|t| ((t * engine.sr).round() as i64 - note.start).clamp(0, note.len - 1));
        out.push(TempoElement {
            start: note.start,
            len: note.len,
            anchor: voicing.map_or(note.anchor, |v| note.anchor.max(v)),
            release: note.release,
            pitch_center: note.pitch_center,
            silent: note.silent,
            spectral_sums: per_note[k].iter().map(|&s| sums[s]).collect(),
            attack,
        });
    }
    Ok(out)
}

/// A weighted onset (time in seconds) that the periodicity analysis looks for beats in.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Onset {
    pub(super) time: f64,
    pub(super) weight: f64,
}

/// A sounding (non-silent) element, as the meter and onset weights read it. Times are in seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ElementEvent {
    pub(crate) time: f64,
    pub(crate) duration: f64,
    /// The pitch in cents, if the element has one.
    pub(crate) pitch: Option<f64>,
    pub(crate) energy: f64,
}

/// The events tempo detection reads off the notes.
#[derive(Clone, Debug, Default)]
pub(crate) struct TempoEvents {
    pub(crate) onsets: Vec<Onset>,
    pub(crate) elements: Vec<ElementEvent>,
}

#[cfg(test)]
impl TempoEvents {
    /// The events with times mapped by `at` (an increasing map), durations included: what the
    /// tracker reads off the same notes moved or played at another speed.
    pub(crate) fn retimed(&self, at: impl Fn(f64) -> f64) -> TempoEvents {
        TempoEvents {
            onsets: self.onsets.iter().map(|o| Onset { time: at(o.time), ..o.clone() }).collect(),
            elements: self
                .elements
                .iter()
                .map(|e| ElementEvent { time: at(e.time), duration: at(e.time + e.duration) - at(e.time), ..e.clone() })
                .collect(),
        }
    }
}

/// The peak of a one-pole smoothing (0.7 / 0.3) of an element's spectral sums.
fn element_energy(spectral_sums: &[f64]) -> f64 {
    let (mut s, mut m) = (0.0, 0.0);
    for &v in spectral_sums {
        s = s * 0.7 + v * 0.3;
        if s > m {
            m = s;
        }
    }
    m
}

fn by_time(a: &Onset, b: &Onset) -> Ordering {
    a.time.total_cmp(&b.time)
}

/// The 80th-percentile weight of an onset list; `None` when it is empty.
fn percentile_80(events: &[Onset]) -> Option<f64> {
    let mut w: Vec<f64> = events.iter().map(|e| e.weight).collect();
    w.sort_unstable_by(f64::total_cmp);
    w.get(w.len() * 4 / 5).copied()
}

struct ElementFeed {
    attacks: Vec<Onset>,
    elements: Vec<ElementEvent>,
    weak: Vec<Onset>,
}

/// The events of the sounding `elements` (at sample rate `sr`). An attack shared by several
/// elements gives one onset, at the first.
fn feed_events(elements: &[TempoElement], sr: f64) -> ElementFeed {
    let mut feed = ElementFeed { attacks: Vec::new(), elements: Vec::new(), weak: Vec::new() };
    let mut seen_attacks: Vec<Attack> = Vec::new();
    for e in elements.iter().filter(|e| !e.silent) {
        let t0 = (e.start + e.anchor) as f64 / sr;
        let release = if 1 <= e.release && e.release < e.len { e.release } else { e.len };
        let t1 = (e.start + release) as f64 / sr;
        let energy = element_energy(&e.spectral_sums);
        feed.elements.push(ElementEvent { time: t0, duration: t1 - t0, pitch: e.pitch_center, energy });
        match e.attack {
            None => feed.weak.push(Onset { time: t0, weight: energy }),
            Some(ElementAttack { identity, quality }) if !seen_attacks.contains(&identity) => {
                feed.attacks.push(Onset { time: t0, weight: quality });
                seen_attacks.push(identity);
            }
            Some(_) => {}
        }
    }
    feed
}

fn median_spacing(attacks: &[Onset]) -> f64 {
    let n = attacks.len();
    let median = if n < 3 {
        DEFAULT_ATTACK_SPACING_S
    } else {
        let mut spacing: Vec<f64> = attacks.windows(2).map(|w| w[1].time - w[0].time).collect();
        spacing.sort_unstable_by(f64::total_cmp);
        spacing[(n - 1) / 2]
    };
    median.min(1.0)
}

fn scale_attack_weights(attacks: &mut [Onset]) {
    let Some(reference) = percentile_80(attacks).filter(|&r| r > 0.0) else { return };
    for a in attacks.iter_mut() {
        a.weight = (a.weight / reference).min(1.0);
    }
}

/// Scales weak-onset weights so the 80th percentile weighs [`WEAK_ONSET_WEIGHT`], capped there.
fn scale_weak_weights(weak: &mut [Onset]) {
    let Some(reference) = percentile_80(weak).filter(|&r| r > 0.0) else { return };
    let scale = WEAK_ONSET_WEIGHT / reference;
    for a in weak.iter_mut() {
        a.weight = (a.weight * scale).min(WEAK_ONSET_WEIGHT);
    }
}

/// The attacks (sorted by time) plus the weak onsets not near one: the first weak onset if before
/// every attack, the last if a gap after the last attack, and any other at least a gap from all.
fn merge_onsets(attacks: Vec<Onset>, mut weak: Vec<Onset>, median: f64) -> Vec<Onset> {
    if attacks.is_empty() || weak.is_empty() {
        let mut onsets = attacks;
        onsets.extend(weak);
        return onsets;
    }
    weak.sort_by(by_time);
    let mut kept = Vec::new();
    if weak[0].time < attacks[0].time {
        kept.push(weak.remove(0));
    }
    let gap = (median * 0.8).min(MAX_WEAK_GAP_S);
    let last_attack = attacks[attacks.len() - 1].time;
    if let Some(e) = weak.pop_if(|w| last_attack + gap < w.time) {
        kept.push(e);
    }
    for e in weak {
        let nearest = attacks.iter().map(|c| (e.time - c.time).abs()).fold(f64::INFINITY, f64::min);
        if gap < nearest {
            kept.push(e);
        }
    }
    let mut onsets = attacks;
    onsets.extend(kept);
    onsets
}

/// One onset per element, weighted by energy, duration and pitch (lower is heavier). An element
/// without a pitch has pitch weight 1.
fn element_onsets(element_events: &[ElementEvent]) -> impl Iterator<Item = Onset> {
    element_events.iter().map(|e| {
        let dur = e.duration.clamp(0.01, 1.5);
        let energy_weight = e.energy.max(0.01).powf(0.3);
        let pitch_weight = e.pitch.map_or(1.0, |cents| {
            let f0 = MIDI_ZERO_HZ * (cents / 1200.0).exp2();
            (PITCH_WEIGHT_HZ / f0).max(0.01).sqrt()
        });
        Onset { time: e.time, weight: energy_weight * (dur.sqrt() * pitch_weight) }
    })
}

/// The weighted onsets and element events of the tempo elements (at sample rate `sr`).
pub(crate) fn build_events(elements: &[TempoElement], sr: f64) -> TempoEvents {
    let ElementFeed { mut attacks, elements, mut weak } = feed_events(elements, sr);
    // Every attack and weak onset belongs to an element.
    if elements.is_empty() {
        return TempoEvents { onsets: Vec::new(), elements };
    }
    attacks.sort_by(by_time);
    let median = median_spacing(&attacks);
    scale_attack_weights(&mut attacks);
    scale_weak_weights(&mut weak);
    let mut onsets = merge_onsets(attacks, weak, median);
    onsets.extend(element_onsets(&elements));
    onsets.sort_by(by_time);
    TempoEvents { onsets, elements }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attacks_at(times: &[f64]) -> Vec<Onset> {
        times.iter().map(|&time| Onset { time, ..Onset::default() }).collect()
    }

    #[test]
    fn an_unvoiced_head_moves_the_onset_to_where_the_voicing_begins() {
        let onset = |head: &[f64]| {
            let mut quality = vec![0.99; 500];
            quality[100..100 + head.len()].copy_from_slice(head);
            voicing_onset(grid_time(100), grid_time(400), &quality)
        };
        let near = |got: Option<f64>, want: f64| got.is_some_and(|t| (t - want).abs() < 1e-9);
        let mut consonant = vec![0.35; 36];
        consonant.push(0.7);
        assert!(near(onset(&consonant), grid_time(136)), "{:?}", onset(&consonant));
        assert_eq!(onset(&[0.45; 10]), None);
        assert_eq!(onset(&[]), None);
        let gradual: Vec<f64> = (0..60).map(|k| if k < 10 { 0.3 } else { 0.45 + 0.008 * f64::from(k - 10) }).collect();
        assert_eq!(onset(&gradual), None);
        assert_eq!(onset(&[0.3; 300]), None);
    }

    #[test]
    fn median_spacing_is_capped_at_one_second() {
        assert_eq!(median_spacing(&attacks_at(&[0.0, 0.5, 1.0])), 0.5);
        assert_eq!(median_spacing(&attacks_at(&[0.0, 3.0, 6.0])), 1.0);
        assert_eq!(median_spacing(&attacks_at(&[0.0])), 0.4);
    }

    #[test]
    fn weak_onsets_near_an_attack_are_dropped() {
        let attacks = attacks_at(&[1.0, 2.0, 3.0]);
        let weak = attacks_at(&[1.15, 1.5, 3.0]);
        let times = |o: &[Onset]| o.iter().map(|e| e.time).collect::<Vec<_>>();
        assert_eq!(times(&merge_onsets(attacks.clone(), weak.clone(), 0.25)), vec![1.0, 2.0, 3.0, 1.5]);
        assert_eq!(times(&merge_onsets(attacks.clone(), weak.clone(), 1.0)), vec![1.0, 2.0, 3.0, 1.5]);
        let weak2 = attacks_at(&[1.3, 1.5]);
        assert_eq!(times(&merge_onsets(attacks.clone(), weak2, 0.5)), vec![1.0, 2.0, 3.0, 1.5]);
        assert_eq!(times(&merge_onsets(attacks, weak, 0.1)), vec![1.0, 2.0, 3.0, 1.15, 1.5]);
    }

    #[test]
    fn the_last_weak_onset_is_kept_only_a_gap_after_the_last_attack() {
        let attacks = attacks_at(&[1.0, 2.0, 3.0]);
        let times = |o: &[Onset]| o.iter().map(|e| e.time).collect::<Vec<_>>();
        let weak = attacks_at(&[0.5, 3.1]);
        assert_eq!(times(&merge_onsets(attacks.clone(), weak, 1.0)), vec![1.0, 2.0, 3.0, 0.5]);
        let weak = attacks_at(&[0.5, 3.5]);
        assert_eq!(times(&merge_onsets(attacks, weak, 1.0)), vec![1.0, 2.0, 3.0, 0.5, 3.5]);
    }
}
