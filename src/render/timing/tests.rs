//! Timeline tests: edited time maps, moved starts reaching predecessors, stretch following, blends
//! of short compressed notes, and warps.

use super::*;
use crate::analysis::Sibilance;
use crate::render::bezier::{Tolerance, linearize};
use crate::render::point_curve::Ends;

const SR: f64 = 44100.0;

fn samples(s: f64) -> i64 {
    (s * SR).round() as i64
}

/// A 0.4-s note with its attack end at `attack_end` s (none at 0) and end sibilant `gap` s later.
fn element(attack_end: f64, gap: f64) -> ModelElement {
    ModelElement {
        sibilance: Sibilance::Edges { head_end: None, tail_start: Some(samples(attack_end + gap)) },
        attack_end: Some(attack_end * SR),
        ..ModelElement::plain(0, samples(0.4), Some(6000.0))
    }
}

/// Back-to-back plain notes of `lens` seconds.
fn plain_elements(lens: &[f64]) -> Vec<ModelElement> {
    let mut start = 0;
    lens.iter()
        .map(|&s| {
            let e = ModelElement::plain(start, samples(s), Some(6000.0));
            start = e.end();
            e
        })
        .collect()
}

fn timeline_of(elements: Vec<ModelElement>, edits: &[NoteEdit]) -> ElementTimeline {
    let model = RenderModel::without_audio(SR, elements);
    ElementTimeline::new(&model, edits)
}

fn timeline(element: ModelElement, edit: NoteEdit) -> ElementTimeline {
    timeline_of(vec![element], &[edit])
}

/// Every time map is what rebuilding it again would give.
fn assert_current(t: &ElementTimeline, what: &str) {
    let mut rebuilt = t.clone();
    for k in 0..rebuilt.elements.len() {
        rebuilt.rebuild(k);
    }
    assert_eq!(*t, rebuilt, "{what}: a stale time map");
}

#[test]
fn a_pitch_edit_shifts_only_a_note_with_a_pitch() {
    let edit = NoteEdit { pitch_cents: -300.0, ..NoteEdit::default() };
    let pitched = timeline(element(0.05, 0.1), edit);
    let el = &pitched.elements[0];
    assert_eq!(el.pitch_center, Some(5700.0));
    assert_eq!(el.pitch_ratio(), 0.25f64.exp2());
    assert_eq!(pitched.renderer_edits().0[0].pitch_cents, -300.0);

    let unpitched = timeline(ModelElement { pitch_center: None, ..element(0.05, 0.1) }, edit);
    let el = &unpitched.elements[0];
    assert_eq!(el.pitch_center, None);
    assert_eq!(el.pitch_ratio(), 1.0);
    assert_eq!(unpitched.renderer_edits().0[0].pitch_cents, 0.0);
    // Its attack keeps the source's length, as without the edit.
    let unedited = timeline(ModelElement { pitch_center: None, ..element(0.05, 0.1) }, NoteEdit::default());
    assert_eq!(el.points, unedited.elements[0].points);
}

#[test]
fn an_unedited_note_has_the_identity_time_map_however_soon_its_end_sibilant_follows_the_attack() {
    // Gaps either side of the end-sibilant knot's minimum gap.
    for attack_end in [0.0, 0.05] {
        for gap_ms in [0.5, 1.9, 4.1, 6.4, 9.3, 9.9, 10.0, 25.0] {
            let t = timeline(element(attack_end, gap_ms * 1e-3), NoteEdit::default());
            let map = linearize(&t.elements[0].points, Tolerance { x: 1e-9, y: 1e-9 });
            let off = map.x().iter().zip(map.y()).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(off < 1e-12, "attack end {attack_end} s, end sibilant {gap_ms} ms later: the map is {off} s off");
        }
    }
}

#[test]
fn a_longer_attack_pushes_the_end_sibilant_by_at_most_the_source_gap() {
    // A pitch shift down lengthens the attack. The end-sibilant knot keeps its source time unless
    // the minimum gap after the attack is violated.
    let edit = NoteEdit { pitch_cents: -300.0, ..NoteEdit::default() };
    for gap_ms in [4.1, 7.0, 25.0] {
        let el = element(0.05, gap_ms * 1e-3);
        let end_sibilant = el.tail_sibilant_start().unwrap() as f64 / SR;
        let t = timeline(el, edit);
        let points = &t.elements[0].points;
        assert_eq!(points.len(), 4, "{gap_ms} ms: origin, attack, end sibilant and end knots");
        let (attack, knot) = (points[1], points[2]);
        assert!(attack.x > 0.055, "{gap_ms} ms: the attack lengthens, to {} s", attack.x);
        let min_gap = (end_sibilant - 0.05).min(END_SIBILANT_MIN_GAP_S);
        let want = end_sibilant.max(attack.x + min_gap);
        assert!((knot.x - want).abs() < 1e-12, "{gap_ms} ms: the end-sibilant knot at {} s, not {want} s", knot.x);
        assert_eq!(knot.y, end_sibilant, "{gap_ms} ms");
    }
}

/// A note of `before` s, then a 0.4-s note (anchor 40 ms, attack end 50 ms) shifted an octave down.
fn octave_down_after(before: f64) -> ElementTimeline {
    let mut elements = plain_elements(&[before, 0.4]);
    elements[1].anchor = 0.04 * SR;
    elements[1].attack_end = Some(0.05 * SR);
    let down = NoteEdit { pitch_cents: -1200.0, ..NoteEdit::default() };
    timeline_of(elements, &[NoteEdit::default(), down])
}

#[test]
fn a_longer_attack_moves_the_start_and_the_predecessor_ends_there() {
    let t = octave_down_after(0.2);
    let [prev, el] = &t.elements[..] else { unreachable!() };
    assert!((el.attack_slope - 0.5).abs() < 1e-6, "{}", el.attack_slope);
    assert!((el.start_time - 0.16).abs() < 1e-6 && (el.duration - 0.44).abs() < 1e-6, "{el:?}");
    assert!((el.anchor_time() - 0.24).abs() < 1e-12, "the anchor keeps its time: {}", el.anchor_time());
    assert!(prev.joins_next);
    assert_eq!(prev.end_time(), el.start_time, "the predecessor ends where the note now starts");
    // The predecessor was rebuilt for its new length, its map ending on the note's slope.
    let last = prev.points.last().unwrap();
    assert_eq!(last.right.dy / last.right.dx, el.attack_slope);
    assert!((prev.attack_slope - 1.0 / 0.8).abs() < 1e-6, "its stretch of 0.8 governs its start");
    assert_current(&t, "octave down");
}

#[test]
fn a_predecessor_that_the_moved_start_would_leave_too_short_is_unjoined() {
    let t = octave_down_after(0.05);
    let [prev, el] = &t.elements[..] else { unreachable!() };
    assert!((el.start_time - 0.01).abs() < 1e-6, "{el:?}");
    assert!(!prev.joins_next);
    assert_eq!(prev.duration, 0.05, "the predecessor keeps its length");
    let last = prev.points.last().unwrap();
    assert_eq!(last.right.dy / last.right.dx, 1.0, "an unjoined map ends on slope 1");
    assert_current(&t, "octave down after a short note");
}

#[test]
fn notes_without_an_attack_end_follow_the_stretch_nearer_one() {
    // (the predecessor's stretch, the note's, the stretch it follows)
    for (prev, own, want) in
        [(2.0, 0.8, 1.6), (1.0, 0.5, 1.0), (0.5, 1.5, 1.5), (1.25, 2.0, 1.25), (0.8, 0.5, 0.8), (1.0, 1.0, 1.0)]
    {
        let mut t = timeline_of(plain_elements(&[0.1, 0.1]), &[NoteEdit::default(); 2]);
        t.elements[0].duration = 0.1 * prev;
        t.elements[1].duration = 0.1 * own;
        assert!((t.governing_stretch(1) - want).abs() < 1e-12, "{prev} then {own}: {}", t.governing_stretch(1));
        assert!((t.governing_stretch(0) - prev).abs() < 1e-12, "the first note follows its own stretch");
    }
}

#[test]
fn a_changed_duration_rebuilds_a_successor_without_an_attack_end() {
    let mut t = timeline_of(plain_elements(&[0.1, 0.1]), &[NoteEdit::default(); 2]);
    t.elements[1].duration = 0.05;
    t.rebuild(1);
    assert_eq!(t.elements[1].attack_slope, 1.0, "compressed after an unstretched note: its predecessor's 1");
    t.change_duration(0, 0.05);
    assert!((t.elements[0].duration - 0.15).abs() < 1e-12);
    assert!((t.elements[1].attack_slope - 1.0 / (0.5 * 1.5)).abs() < 1e-12, "it follows 0.5 * 1.5 now");
    assert_current(&t, "lengthened");
}

#[test]
fn a_short_compressed_note_blends_its_knots_towards_a_uniform_stretch() {
    // 0.4-s note, attack end 50 ms, end sibilant at 300 ms: 0.25 s between them.
    let note = ModelElement {
        sibilance: Sibilance::Edges { head_end: Some(samples(0.02)), tail_start: Some(samples(0.3)) },
        attack_end: Some(0.05 * SR),
        ..ModelElement::plain(0, samples(0.4), Some(6000.0))
    };
    let (attack_end, end_sibilant) = (0.05, samples(0.3) as f64 / SR);
    let knots_at = |duration: f64| {
        let mut t = timeline(note.clone(), NoteEdit::default());
        let el = &mut t.elements[0];
        el.duration = duration;
        el.rebuild_time_map(1.0, 1.0, StartPolicy::Fixed);
        (el.points[1].x, el.points[2].x, el.anchor)
    };
    // (the duration, the weight of the unblended knots: 1 at BLEND_INNER_S or more between them,
    // 0 at BLEND_FULL_S or less)
    for (duration, w) in [(0.45, 1.0), (0.4, 1.0), (0.39, 0.7), (0.35, 0.5), (0.25, 0.0), (0.2, 0.0)] {
        let stretch = (duration / 0.4f64).min(1.0);
        let (attack, end, anchor) = knots_at(duration);
        let unblended_end = duration - (0.4 - end_sibilant);
        let want_attack = w * attack_end + (1.0 - w) * attack_end * stretch;
        let want_end = w * unblended_end + (1.0 - w) * end_sibilant * stretch;
        assert!((attack - want_attack).abs() < 1e-12, "{duration} s: the attack knot at {attack}, not {want_attack}");
        assert!((end - want_end).abs() < 1e-12, "{duration} s: the end-sibilant knot at {end}, not {want_end}");
        if stretch < 1.0 {
            assert_eq!(anchor, attack, "{duration} s: the anchor follows the blended attack knot");
        }
    }
}

/// A note at `start` of `len` seconds, anchor `anchor` s in.
fn anchored(start: f64, len: f64, anchor: f64) -> ModelElement {
    ModelElement { anchor: anchor * SR, ..ModelElement::plain(samples(start), samples(len), Some(6000.0)) }
}

#[test]
fn a_warp_moves_anchors_and_fits_each_note_to_the_next_start() {
    let elements = vec![anchored(0.0, 0.1, 0.02), anchored(0.1, 0.1, 0.02), anchored(0.2, 0.1, 0.02)];
    let mut t = timeline_of(elements, &[NoteEdit::default(); 3]);
    t.warp(|x| 2.0 * x);
    for (k, el) in t.elements.iter().enumerate() {
        let anchor = 2.0 * (0.1 * k as f64 + 0.02);
        assert!((el.anchor_time() - anchor).abs() < 1e-12, "note {k}: the anchor at {}", el.anchor_time());
        assert!(el.joins_next);
    }
    for k in 0..2 {
        let (el, next) = (&t.elements[k], &t.elements[k + 1]);
        assert!((el.end_time() - next.start_time).abs() < 1e-12, "note {k} ends where note {} starts", k + 1);
    }
    let last = &t.elements[2];
    assert!((last.end_time() - 0.6).abs() < 1e-12, "the last note ends where the warp takes its end");
    assert_current(&t, "warped");
}

#[test]
fn a_warp_keeps_notes_and_their_starts_the_shortest_element_apart() {
    // The warp squeezes the middle note's 0.1 s into 1 ms.
    let mut t = timeline_of(plain_elements(&[0.1, 0.1, 0.1]), &[NoteEdit::default(); 3]);
    t.warp(|x| {
        if x <= 0.1 {
            x
        } else if x <= 0.2 {
            0.1 + 0.01 * (x - 0.1)
        } else {
            x - 0.099
        }
    });
    let [first, squeezed, last] = &t.elements[..] else { unreachable!() };
    assert!((squeezed.duration - MIN_ELEMENT_S).abs() < 1e-12, "lengthened to {}", squeezed.duration);
    assert!(!squeezed.joins_next, "its start is less than the shortest element before the next");
    assert!(first.joins_next && (first.end_time() - squeezed.start_time).abs() < 1e-12);
    assert!((last.start_time - 0.101).abs() < 1e-12 && (last.duration - 0.1).abs() < 1e-12, "{last:?}");
    assert_current(&t, "squeezed");
}

#[test]
fn a_warp_that_moves_everything_keeps_the_placements_relative() {
    let elements = vec![element(0.05, 0.1), ModelElement { start: samples(0.4), ..element(0.05, 0.1) }];
    let pitched = NoteEdit { pitch_cents: -300.0, ..NoteEdit::default() };
    let before = timeline_of(elements, &[pitched; 2]);
    let mut after = before.clone();
    after.warp(|x| x + 0.5);
    for (a, b) in before.elements.iter().zip(&after.elements) {
        assert!((b.start_time - a.start_time - 0.5).abs() < 1e-12 && (b.duration - a.duration).abs() < 1e-12);
        assert_eq!(a.joins_next, b.joins_next);
        for (p, q) in a.points.iter().zip(&b.points) {
            assert!((p.x - q.x).abs() < 1e-12 && (p.y - q.y).abs() < 1e-12, "{p:?} vs {q:?}");
        }
    }
}

#[test]
fn retuning_every_note_leaves_no_stale_time_map() {
    let (det, _) = crate::testutil::pipeline("arabella");
    let model = crate::render::model::prepare(&det.audio, &det.notes, &det.engine).unwrap();
    let n = model.elements.len();
    for cents in [-150.0, -40.0, 150.0] {
        let mut t = ElementTimeline::new(&model, &vec![NoteEdit::default(); n]);
        let ids: Vec<usize> = (0..n).collect();
        let pitches: Vec<Option<f64>> = t.elements.iter().map(|e| e.pitch_center.map(|c| c + cents)).collect();
        t.retune(&ids, &pitches);
        assert_current(&t, &format!("every note retuned by {cents} ct"));
    }
}

/// A note of `len` seconds at `start` that sounds for `sound` of it.
fn sung(start: f64, len: f64, sound: f64) -> ModelElement {
    ModelElement {
        voice_onset: Some(0),
        sound_end: samples(sound),
        ..ModelElement::plain(samples(start), samples(len), Some(6000.0))
    }
}

/// A silence (`silent`) or a breath.
fn unsung(start: f64, len: f64, silent: bool) -> ModelElement {
    ModelElement { silent, ..ModelElement::plain(samples(start), samples(len), None) }
}

/// The source time that sounds at output time `t`.
fn source_at(t: &ElementTimeline, time: f64) -> f64 {
    let el = t.elements.iter().rfind(|e| e.start_time <= time).unwrap();
    let map = linearize(&el.points, Tolerance { x: 1e-4, y: 1e-4 });
    el.source.start + map.at(time - el.start_time, Ends::Extrapolate)
}

fn moved(elements: &[ModelElement], k: usize, start_s: f64, end_s: f64) -> Result<ElementTimeline> {
    let mut edits = vec![NoteEdit::default(); elements.len()];
    edits[k] = NoteEdit { start_s, end_s, ..NoteEdit::default() };
    let model = RenderModel::without_audio(SR, elements.to_vec());
    check_moves(&model, &edits)?;
    Ok(ElementTimeline::new(&model, &edits))
}

#[test]
fn a_note_moves_by_itself_and_silence_makes_the_room() {
    // Three notes with 0.3 s of silence after each.
    let notes = [sung(0.0, 1.0, 0.7), sung(1.0, 1.0, 0.7), sung(2.0, 1.0, 0.7)];
    let t = moved(&notes, 1, 0.2, 0.2).unwrap();
    for (time, source) in [(0.35, 0.35), (0.7, 0.7), (1.2, 1.0), (1.55, 1.35), (1.9, 1.7), (2.0, 2.0), (2.5, 2.5)] {
        assert!((source_at(&t, time) - source).abs() < 0.004, "{time} s: {}", source_at(&t, time));
    }
    assert_current(&t, "a moved note");
    // Its start alone: its end stays, so it lasts longer.
    let t = moved(&notes, 1, -0.2, 0.0).unwrap();
    for (time, source) in [(0.7, 0.7), (0.8, 1.0), (1.7, 1.7), (2.0, 2.0)] {
        assert!((source_at(&t, time) - source).abs() < 0.004, "{time} s: {}", source_at(&t, time));
    }
    // Its end alone.
    let t = moved(&notes, 1, 0.0, 0.2).unwrap();
    for (time, source) in [(1.0, 1.0), (1.9, 1.7), (2.0, 2.0)] {
        assert!((source_at(&t, time) - source).abs() < 0.004, "{time} s: {}", source_at(&t, time));
    }
}

#[test]
fn the_note_a_moved_one_is_joined_to_is_stretched_for_it() {
    let notes = [sung(0.0, 1.0, 1.0), sung(1.0, 1.0, 1.0), sung(2.0, 1.0, 1.0)];
    let t = moved(&notes, 1, 0.1, 0.0).unwrap();
    for (time, source) in [(0.0, 0.0), (0.55, 0.5), (1.1, 1.0), (2.0, 2.0), (2.5, 2.5)] {
        assert!((source_at(&t, time) - source).abs() < 0.02, "{time} s: {}", source_at(&t, time));
    }
}

#[test]
fn a_consonant_closing_between_two_notes_keeps_its_length() {
    // 40 ms of nothing before the second, as a "t" has: moved 0.12 s on, that's still about 40 ms.
    let notes = [sung(0.0, 1.0, 0.96), sung(1.0, 1.0, 0.7)];
    let t = moved(&notes, 1, 0.12, 0.0).unwrap();
    assert!((source_at(&t, 1.12) - 1.0).abs() < 0.004);
    let closes = (0..200).map(|i| 0.9 + f64::from(i) * 0.001).find(|&time| source_at(&t, time) >= 0.96).unwrap();
    assert!((1.12 - closes - 0.04).abs() < 0.01, "it lasts {:.3} s", 1.12 - closes);
}

#[test]
fn a_breath_goes_along_with_the_note_it_leads_into() {
    let notes = [sung(0.0, 1.0, 0.6), unsung(1.0, 0.2, false), sung(1.2, 1.0, 0.7)];
    let t = moved(&notes, 2, -0.1, -0.1).unwrap();
    let starts: Vec<f64> = t.elements.iter().map(|e| e.start_time).collect();
    assert!((starts[1] - 0.9).abs() < 1e-3 && (starts[2] - 1.1).abs() < 1e-3, "{starts:?}");
    assert!((source_at(&t, 0.6) - 0.6).abs() < 0.004, "the note before keeps its end");
    // A long one stays where it starts, and is squeezed for the note.
    let notes = [sung(0.0, 1.0, 1.0), unsung(1.0, 0.5, false), sung(1.5, 1.0, 0.7)];
    let t = moved(&notes, 2, -0.1, -0.1).unwrap();
    let starts: Vec<f64> = t.elements.iter().map(|e| e.start_time).collect();
    assert!((starts[1] - 1.0).abs() < 1e-3 && (starts[2] - 1.4).abs() < 1e-3, "{starts:?}");
}

#[test]
fn an_end_is_held_into_silence_and_past_the_last_note() {
    let notes = [sung(0.0, 1.0, 1.0), unsung(1.0, 1.5, true), sung(2.5, 1.0, 1.0)];
    let t = moved(&notes, 0, 0.0, 0.4).unwrap();
    assert!((t.elements[1].start_time - 1.4).abs() < 1e-3 && (t.elements[2].start_time - 2.5).abs() < 1e-3);
    let t = moved(&notes, 2, 0.0, 0.5).unwrap();
    assert!((t.elements[2].end_time() - 4.0).abs() < 1e-3);
}

#[test]
fn a_breath_that_ends_in_quiet_is_squeezed_whole() {
    let breath = ModelElement { sound_end: samples(0.13), ..unsung(1.0, 0.2, false) };
    let t = moved(&[sung(0.0, 1.0, 1.0), breath, sung(1.2, 1.0, 0.7)], 0, 0.0, 0.11).unwrap();
    assert!((t.elements[1].start_time - 1.11).abs() < 1e-3 && (t.elements[2].start_time - 1.2).abs() < 1e-3);
}

#[test]
fn a_move_there_is_no_room_for_is_an_input_error() {
    let notes = [sung(0.2, 0.8, 0.8), sung(1.0, 1.0, 0.7), sung(2.0, 1.0, 1.0)];
    let refused = |k: usize, start_s: f64, end_s: f64| moved(&notes, k, start_s, end_s).unwrap_err().to_string();
    assert!(refused(1, 0.0, 0.4).contains("note 1 can't end 0.400 s later: note 2 starts there"));
    assert!(refused(0, 0.0, -0.2).contains("note 0 can't end 0.200 s earlier: note 1 starts there"));
    assert!(refused(1, -0.7, 0.0).contains("note 0, 0.800 s long, would last 0.100 s"));
    assert!(refused(1, 0.6, 0.0).contains("note 1, 0.700 s long, would last 0.100 s"));
    assert!(refused(0, -0.3, 0.0).contains("can't start before the recording does"));
}
