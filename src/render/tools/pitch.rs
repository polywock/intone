//! Pitch correction onto the tuning grid (optionally snapping to a scale), and the contour,
//! scatter, formant-follow, voice-size and vowel-guard tools.

use super::pull_towards;
use crate::error::{Error, Result};
use crate::render::scale::ScaleLadder;
use crate::render::settings::{ScaleClasses, Scatter};
use crate::render::timing::ElementTimeline;
use crate::timbre::Timbre;
use crate::util::unit_hash;
use std::collections::BTreeSet;

/// Half a semitone, in cents: the tuning offset folds into it, and correction pulls in its widths.
const HALF_STEP_CENTS: f64 = 50.0;
/// The step by which a note is moved onto the scale.
const SNAP_STEP_CENTS: f64 = 5.0;

/// The settings of [`correct_pitch`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PitchCorrection<'a> {
    /// Pull towards the grid pitch (0..=1).
    pub(super) strength: f64,
    /// Fraction of drift to remove, in place of a drift edit.
    pub(super) drift: Option<f64>,
    /// The [tuning anchor](crate::MusicalContext::tuning_anchor).
    pub(super) tuning_anchor: f64,
    /// Pitch classes to snap to.
    pub(super) scale: Option<&'a ScaleClasses>,
    /// Anchor (absolute cents) of the grid pitches.
    pub(super) document_anchor: f64,
}

/// `cents` folded into ±[`HALF_STEP_CENTS`] by whole semitones; an exact half step keeps its sign.
fn fold_to_half_step(cents: f64) -> f64 {
    let r = cents % 100.0;
    if r > HALF_STEP_CENTS {
        r - 100.0
    } else if r < -HALF_STEP_CENTS {
        r + 100.0
    } else {
        r
    }
}

/// Equal-tempered semitone grid: semitone `i` lies at `anchor + 100 i` absolute cents.
#[derive(Clone, Copy, Debug)]
struct SemitoneGrid {
    anchor: f64,
    /// Tuning offset from the grid, folded to within half a step.
    tuning_offset: f64,
}

impl SemitoneGrid {
    /// Grid at `document_anchor`, for notes sung to `tuning_anchor`.
    fn new(document_anchor: f64, tuning_anchor: f64) -> Self {
        Self { anchor: document_anchor, tuning_offset: fold_to_half_step(tuning_anchor - document_anchor) }
    }

    fn pitch(self, i: i64) -> f64 {
        self.anchor + 100.0 * i as f64
    }

    /// The semitone nearest pitch `p` (the upper one at a tie).
    fn index_of(self, p: f64) -> i64 {
        let i = ((p - self.anchor) / 100.0).floor() as i64;
        if self.pitch(i + 1) - p <= p - self.pitch(i) { i + 1 } else { i }
    }

    /// Pitch `p` as heard against the grid: the tuning offset is taken off by as much as `p` is
    /// still within of `source` (near the source, a note is heard against the tuning).
    fn heard(self, p: f64, source: f64) -> f64 {
        let offset = self.tuning_offset;
        if offset == 0.0 {
            return p;
        }
        let c = (offset.abs() - (p - source).abs()).max(0.0);
        p - if offset > 0.0 { c } else { -c }
    }

    fn heard_index(self, p: f64, source: f64) -> i64 {
        self.index_of(self.heard(p, source))
    }
}

/// Semitone `i` belongs to `scale` (pitch classes).
fn on_scale(scale: &BTreeSet<i64>, i: i64) -> bool {
    scale.contains(&i.rem_euclid(12))
}

/// Nearest scale semitone to `p` (whose nearest semitone is `i`); the upper one wins a tie.
fn nearest_on_scale(scale: &BTreeSet<i64>, grid: SemitoneGrid, i: i64, p: f64) -> i64 {
    if on_scale(scale, i) {
        return i;
    }
    // The scale has a class, so both searches end within 12 steps.
    let (mut below, mut above) = (i - 1, i + 1);
    while !on_scale(scale, below) {
        below -= 1;
    }
    while !on_scale(scale, above) {
        above += 1;
    }
    if grid.pitch(above) - p <= p - grid.pitch(below) { above } else { below }
}

/// A note moved onto the scale.
struct Snapped {
    index: i64,
    pitch: f64,
}

/// Moves `pitch_center` in [`SNAP_STEP_CENTS`] steps until [heard](SemitoneGrid::heard_index) on
/// the nearest scale semitone. `None` if already on the scale or that semitone; keeps the pitch if
/// a step would overshoot.
fn snap_to_scale(
    pitch_center: f64,
    source_pitch_center: f64,
    scale: &BTreeSet<i64>,
    grid: SemitoneGrid,
) -> Option<Snapped> {
    let heard = |p: f64| grid.heard_index(p, source_pitch_center);
    let start = heard(pitch_center);
    if on_scale(scale, start) {
        return None;
    }
    let target = nearest_on_scale(scale, grid, grid.index_of(pitch_center), pitch_center);
    if target == start {
        return None;
    }
    let distance = (start - target).abs();
    let toward_target = grid.heard(pitch_center, source_pitch_center) - grid.pitch(target);
    let step = if toward_target > 0.0 { -SNAP_STEP_CENTS } else { SNAP_STEP_CENTS };
    let (mut pitch, mut index) = (pitch_center, start);
    while index != target {
        pitch += step;
        index = heard(pitch);
        if (index - target).abs() > distance {
            // Stepped past the target: give up and keep the pitch.
            return Some(Snapped { index: start, pitch: pitch_center });
        }
    }
    Some(Snapped { index, pitch })
}

/// Corrects elements `ids` (unpitched ones stay so); a drift correction replaces drift edits.
pub(super) fn correct_pitch(timeline: &mut ElementTimeline, ids: &[usize], settings: &PitchCorrection) {
    let PitchCorrection { strength, drift, tuning_anchor, scale, document_anchor } = *settings;
    let grid = SemitoneGrid::new(document_anchor, tuning_anchor);
    let scale: Option<BTreeSet<i64>> = scale.map(|s| s.classes().iter().map(|p| i64::from(p.semitones())).collect());
    let corrected: Vec<Option<f64>> = ids
        .iter()
        .map(|&k| {
            let el = &timeline.elements()[k];
            let (Some(src), Some(pitch)) = (el.source().pitch_center, el.pitch_center()) else { return None };
            let snapped = scale.as_ref().and_then(|pcs| snap_to_scale(pitch, src, pcs, grid));
            // Grid index pulled towards, and the pitch pulled from.
            let (index, from) = match snapped {
                Some(Snapped { index, pitch }) => (index, pitch),
                None => (grid.heard_index(src, src), src),
            };
            Some(pull_towards(from, grid.pitch(index), HALF_STEP_CENTS, strength))
        })
        .collect();
    timeline.retune(ids, &corrected);
    if let Some(d) = drift {
        for &k in ids {
            timeline.elements_mut()[k].drift = 1.0 - d;
        }
    }
}

/// Duration-weighted median of `(value, duration)` pairs: the lowest value with more than half
/// the total duration at or below it (else the highest). `None` if there are none.
fn weighted_median(mut values: Vec<(f64, f64)>) -> Option<f64> {
    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * values.iter().map(|&(_, duration)| duration).sum::<f64>();
    let mut below = 0.0;
    let median = values.iter().find(|&&(_, duration)| {
        below += duration;
        below > half
    });
    median.or(values.last()).map(|&(value, _)| value)
}

/// Duration-weighted [median](weighted_median) pitch (absolute cents) of the sung elements; the
/// upper of two middle ones. `None` if none is sung.
fn median_pitch(timeline: &ElementTimeline) -> Option<f64> {
    let sung = timeline
        .elements()
        .iter()
        .filter(|el| !el.source().wholly_sibilant)
        .filter_map(|el| Some((el.pitch_center()?, el.duration())));
    weighted_median(sung.collect())
}

/// Scales the melody by `factor` about `center` (absolute cents), or without one about the
/// [median pitch](median_pitch); drift scales alike (0 flattens a glide, negative flips it).
/// Vibrato is left to its own factor.
pub(super) fn scale_contour(timeline: &mut ElementTimeline, factor: f64, center: Option<f64>) {
    let Some(median) = center.or_else(|| median_pitch(timeline)) else { return };
    let ids: Vec<usize> = (0..timeline.elements().len()).collect();
    let pitches: Vec<Option<f64>> =
        timeline.elements().iter().map(|el| el.pitch_center().map(|p| median + (p - median) * factor)).collect();
    timeline.retune(&ids, &pitches);
    for el in timeline.elements_mut() {
        el.drift *= factor;
    }
}

/// The weight of a scatter jump of `k` (from 1) steps: each step further is half as likely.
fn jump_weight(k: u32) -> f64 {
    0.5f64.powf(f64::from(k - 1))
}

/// The jump, in scale steps (up when positive), of the note led by element `leader`: none on
/// `1 - share` of the notes, else 1 to `max` steps by [`jump_weight`]. The same in every render.
fn scatter_steps(leader: usize, max: u32, share: f64) -> i64 {
    let key = leader as u64;
    if unit_hash(key, 0) >= share {
        return 0;
    }
    let total: f64 = (1..=max).map(jump_weight).sum();
    let mut pick = unit_hash(key, 1) * total;
    let k = (1..=max)
        .find(|&k| {
            pick -= jump_weight(k);
            pick < 0.0
        })
        .unwrap_or(max);
    if unit_hash(key, 2) < 0.5 { -i64::from(k) } else { i64::from(k) }
}

/// Moves each sung note, a leader and the elements up to the next one, by its
/// [jump](scatter_steps) along `ladder`, counted from the leader's pitch.
pub(super) fn scatter(timeline: &mut ElementTimeline, leaders: &[usize], scatter: Scatter, ladder: &ScaleLadder) {
    let n = timeline.elements().len();
    let (mut ids, mut pitches) = (Vec::new(), Vec::new());
    for (i, &leader) in leaders.iter().enumerate() {
        let el = &timeline.elements()[leader];
        let Some(pitch) = el.pitch_center().filter(|_| el.is_sung()) else { continue };
        let steps = scatter_steps(leader, scatter.steps, scatter.share_pct / 100.0);
        if steps == 0 {
            continue;
        }
        let shift = ladder.step_cents(pitch, steps);
        for k in leader..leaders.get(i + 1).copied().unwrap_or(n) {
            if let Some(p) = timeline.elements()[k].pitch_center() {
                ids.push(k);
                pitches.push(Some(p + shift));
            }
        }
    }
    timeline.retune(&ids, &pitches);
}

/// Shifts the formants of sung elements by `share` of their distance from the [median
/// pitch](median_pitch), in cents, on top of their own shift.
pub(super) fn follow_formants(timeline: &mut ElementTimeline, share: f64) {
    let Some(median) = median_pitch(timeline) else { return };
    for el in timeline.elements_mut() {
        if let Some(pitch) = el.pitch_center().filter(|_| !el.source().wholly_sibilant) {
            el.formant_cents += share * (pitch - median);
        }
    }
}

/// The speed of sound in the vocal tract, in cm/s.
const SOUND_SPEED_CM_S: f64 = 35_000.0;
/// MIDI note 0 in Hz: 440 / 2^(69/12).
const MIDI0_HZ: f64 = 8.175_798_915_643_707;

/// Vocal tract length (cm) that formants `[f1, f2, f3]` (Hz) fit, as a tube closed at one end
/// (resonances at odd multiples of `c / 4 L`), least-squares.
fn tract_length_cm(formants: [f64; 3]) -> f64 {
    let [f1, f2, f3] = formants;
    // The quarter-wave frequency that fits: the sum of (2n - 1) F_n over the sum of (2n - 1)^2.
    let quarter_wave = (f1 + 3.0 * f2 + 5.0 * f3) / 35.0;
    SOUND_SPEED_CM_S / (4.0 * quarter_wave)
}

/// The elements with formants measured in a sung part: `(element, formants, duration)`.
fn measured<'a>(
    timeline: &'a ElementTimeline,
    timbres: &'a [Timbre],
) -> impl Iterator<Item = (usize, [f64; 3], f64)> + 'a {
    let elements = timeline.elements().iter().enumerate().zip(timbres);
    elements.filter_map(|((k, el), timbre)| Some((k, timbre.formants.filter(|_| el.is_sung())?, el.duration())))
}

/// Voice's tract length (cm): duration-weighted median of the [lengths](tract_length_cm) of its
/// notes. `None` if no sung note has formants. Vowels bias single notes, hence the median.
fn voice_tract_length_cm(timeline: &ElementTimeline, timbres: &[Timbre]) -> Option<f64> {
    let lengths = measured(timeline, timbres).map(|(_, formants, duration)| (tract_length_cm(formants), duration));
    weighted_median(lengths.collect())
}

/// Shifts sung elements' formants from the voice's [tract length](voice_tract_length_cm) to
/// `target_cm`: a tract shorter by a factor has formants higher by it. `Error::Input` if
/// unmeasurable.
pub(super) fn resize_voice(timeline: &mut ElementTimeline, target_cm: f64, timbres: &[Timbre]) -> Result<()> {
    let own = voice_tract_length_cm(timeline, timbres)
        .ok_or_else(|| Error::input("voice size: no sung note has formants to measure the voice by"))?;
    let cents = 1200.0 * (own / target_cm).log2();
    for el in timeline.elements_mut().iter_mut().filter(|el| el.is_sung()) {
        el.formant_cents += cents;
    }
    Ok(())
}

/// Raises the formants of sung elements whose pitch has passed their first formant, just enough
/// for the first formant to reach the pitch (above it a vowel loses its lowest resonance).
pub(super) fn guard_vowels(timeline: &mut ElementTimeline, timbres: &[Timbre]) {
    let raised: Vec<(usize, f64)> = measured(timeline, timbres)
        .filter_map(|(k, [f1, ..], _)| {
            let el = &timeline.elements()[k];
            let pitch_hz = MIDI0_HZ * (el.pitch_center()? / 1200.0).exp2();
            let first_formant = f1 * (el.formant_cents / 1200.0).exp2();
            (pitch_hz > first_formant).then(|| (k, 1200.0 * (pitch_hz / first_formant).log2()))
        })
        .collect();
    for (k, cents) in raised {
        timeline.elements_mut()[k].formant_cents += cents;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::PitchClass;
    use crate::render::model::{ModelElement, RenderModel};
    use crate::render::settings::NoteEdit;

    fn scale_of(classes: &[i64]) -> ScaleClasses {
        ScaleClasses::new(classes.iter().copied().map(PitchClass::wrapping).collect()).unwrap()
    }

    #[test]
    fn scatter_jumps_are_mostly_small_and_as_many_as_asked() {
        let jumps = |max: u32, share: f64| (0..20_000).map(|k| scatter_steps(k, max, share)).collect::<Vec<i64>>();
        assert!(jumps(3, 0.0).iter().all(|&s| s == 0), "a share of 0 moves nothing");
        let all = jumps(3, 1.0);
        assert!(all.iter().all(|&s| (1..=3).contains(&s.abs())), "every note, by 1 to 3 steps");
        let count = |k: i64| all.iter().filter(|&&s| s.abs() == k).count() as f64;
        // Weights 1, 1/2, 1/4: four sevenths, two sevenths and one seventh.
        assert!((count(1) / count(2) - 2.0).abs() < 0.1 && (count(2) / count(3) - 2.0).abs() < 0.2);
        let up = all.iter().filter(|&&s| s > 0).count() as f64 / all.len() as f64;
        assert!((up - 0.5).abs() < 0.02, "as often up as down: {up}");
        let some = jumps(3, 0.4);
        let moved = some.iter().filter(|&&s| s != 0).count() as f64 / some.len() as f64;
        assert!((moved - 0.4).abs() < 0.02, "{moved}");
        // A larger share moves the same notes and more: what jumps at 40 % jumps alike at 100 %.
        assert!(some.iter().zip(&all).all(|(&s, &a)| s == 0 || s == a));
        assert_eq!(jumps(1, 1.0).iter().map(|s| s.abs()).max(), Some(1));
    }

    #[test]
    fn scatter_moves_each_sung_note_as_one_along_the_scale() {
        // C4, its continuation (one note split), D4 and a silence, in C major.
        let elements = vec![
            ModelElement::plain(0, 4410, Some(6010.0)),
            ModelElement::plain(4410, 4410, Some(6010.0)),
            ModelElement::plain(8820, 4410, Some(6200.0)),
            ModelElement::plain(13230, 4410, None),
        ];
        let model = RenderModel::without_audio(44100.0, elements);
        let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 4]);
        let ladder = ScaleLadder::new(&scale_of(&[0, 2, 4, 5, 7, 9, 11]), 6000.0);
        let leaders = [0, 2, 3];
        scatter(&mut timeline, &leaders, Scatter { steps: 2, share_pct: 100.0 }, &ladder);
        let pitches: Vec<Option<f64>> =
            timeline.elements().iter().map(crate::render::timing::ElementTiming::pitch_center).collect();
        let tone = |k: usize, pitch: f64| pitch + ladder.step_cents(pitch, scatter_steps(k, 2, 1.0));
        assert_eq!(pitches[0], Some(tone(0, 6010.0)), "10 cents off a C major tone");
        assert_eq!(pitches[1], pitches[0], "the continuation moves with its note");
        assert_eq!(pitches[2], Some(tone(2, 6200.0)));
        assert_eq!(pitches[3], None);
    }

    #[test]
    fn the_contour_scales_the_melody_about_the_median_pitch() {
        // Three sung notes, a wholly sibilant one that borrowed a pitch, and a silence.
        let sibilant = ModelElement {
            sibilance: crate::analysis::Sibilance::Whole,
            ..ModelElement::plain(22050, 44100, Some(9000.0))
        };
        let elements = vec![
            ModelElement::plain(0, 4410, Some(6000.0)),
            ModelElement::plain(4410, 8820, Some(6200.0)),
            ModelElement::plain(13230, 4410, Some(6700.0)),
            ModelElement::plain(17640, 4410, None),
            sibilant,
        ];
        let model = RenderModel::without_audio(44100.0, elements);
        let shaped = |factor: f64| {
            let edits = [NoteEdit { drift: 0.5, ..NoteEdit::default() }; 5];
            let mut timeline = ElementTimeline::new(&model, &edits);
            assert_eq!(median_pitch(&timeline), Some(6200.0), "the long note's, whatever the sibilant borrowed");
            scale_contour(&mut timeline, factor, None);
            let pitches: Vec<Option<f64>> =
                timeline.elements().iter().map(crate::render::timing::ElementTiming::pitch_center).collect();
            (pitches, timeline.elements()[0].drift)
        };
        assert_eq!(shaped(1.0), (vec![Some(6000.0), Some(6200.0), Some(6700.0), None, Some(9000.0)], 0.5));
        assert_eq!(shaped(0.0), (vec![Some(6200.0); 3].into_iter().chain([None, Some(6200.0)]).collect(), 0.0));
        assert_eq!(shaped(-1.0), (vec![Some(6400.0), Some(6200.0), Some(5700.0), None, Some(3400.0)], -0.5));
        assert_eq!(shaped(2.0), (vec![Some(5800.0), Some(6200.0), Some(7200.0), None, Some(11800.0)], 1.0));
        // About a centre given: a monotone on it, and the melody widened about it.
        let about = |factor: f64, center: f64| {
            let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 5]);
            scale_contour(&mut timeline, factor, Some(center));
            timeline.elements().iter().map(crate::render::timing::ElementTiming::pitch_center).collect::<Vec<_>>()
        };
        assert_eq!(about(0.0, 5700.0), [Some(5700.0), Some(5700.0), Some(5700.0), None, Some(5700.0)]);
        assert_eq!(about(2.0, 6000.0), [Some(6000.0), Some(6400.0), Some(7400.0), None, Some(12000.0)]);
        let followed = |contour: f64, share: f64| {
            let edits = [NoteEdit { formant_cents: 30.0, ..NoteEdit::default() }; 5];
            let mut timeline = ElementTimeline::new(&model, &edits);
            scale_contour(&mut timeline, contour, None);
            follow_formants(&mut timeline, share);
            timeline.renderer_edits().0.iter().map(|e| e.formant_cents).collect::<Vec<f64>>()
        };
        assert_eq!(followed(1.0, 1.0), [-170.0, 30.0, 530.0, 30.0, 30.0], "not the silence, nor the sibilant");
        assert_eq!(followed(1.0, -0.5), [130.0, 30.0, -220.0, 30.0, 30.0]);
        assert_eq!(followed(-1.0, 1.0), [230.0, 30.0, -470.0, 30.0, 30.0], "the mirrored pitches");
        assert_eq!(followed(0.0, 1.0), [30.0; 5], "a monotone has nothing to follow");
        let unsung = RenderModel::without_audio(44100.0, vec![ModelElement::plain(0, 4410, None)]);
        let mut timeline = ElementTimeline::new(&unsung, &[NoteEdit::default()]);
        assert_eq!(median_pitch(&timeline), None);
        scale_contour(&mut timeline, 0.0, None);
        assert_eq!(timeline.elements()[0].drift, 1.0);
        // Two notes of one length: the upper one is the median.
        let pair = RenderModel::without_audio(
            44100.0,
            vec![ModelElement::plain(0, 4410, Some(6000.0)), ModelElement::plain(4410, 4410, Some(6100.0))],
        );
        assert_eq!(median_pitch(&ElementTimeline::new(&pair, &[NoteEdit::default(); 2])), Some(6100.0));
    }

    #[test]
    fn the_voice_size_and_the_vowel_guard_go_by_the_measured_formants() {
        // 17.5 cm tube resonates at 500, 1500, 2500 Hz; 14 cm, a fourth higher.
        assert!((tract_length_cm([500.0, 1500.0, 2500.0]) - 17.5).abs() < 1e-9);
        assert!((tract_length_cm([625.0, 1875.0, 3125.0]) - 14.0).abs() < 1e-9);
        let sibilant = ModelElement {
            sibilance: crate::analysis::Sibilance::Whole,
            ..ModelElement::plain(13230, 4410, Some(6000.0))
        };
        // Sung notes, a silence and a sibilant. A4 is 440 Hz.
        let elements = vec![
            ModelElement::plain(0, 4410, Some(5700.0)),
            ModelElement::plain(4410, 8820, Some(6900.0)),
            ModelElement::plain(13230, 4410, Some(8100.0)),
            ModelElement::plain(17640, 4410, None),
            sibilant,
        ];
        let model = RenderModel::without_audio(44100.0, elements);
        let with = |formants: [f64; 3]| Timbre { formants: Some(formants), ..Timbre::default() };
        // Tracts of 20, 17.5 and 14 cm; what the silence and the sibilant carry does not count.
        let timbres = [
            with([437.5, 1312.5, 2187.5]),
            with([500.0, 1500.0, 2500.0]),
            with([625.0, 1875.0, 3125.0]),
            with([100.0, 300.0, 500.0]),
            with([100.0, 300.0, 500.0]),
        ];
        let edits = [NoteEdit { formant_cents: 10.0, ..NoteEdit::default() }; 5];
        let formants = |t: &ElementTimeline| t.renderer_edits().0.iter().map(|e| e.formant_cents).collect::<Vec<f64>>();
        let mut timeline = ElementTimeline::new(&model, &edits);
        assert_eq!(voice_tract_length_cm(&timeline, &timbres), Some(17.5), "the long note's");
        // To 14 cm: 17.5 / 14 is 386.3 cents, on the sung notes.
        resize_voice(&mut timeline, 14.0, &timbres).unwrap();
        let third = 1200.0 * (17.5f64 / 14.0).log2();
        for (got, want) in formants(&timeline).iter().zip([10.0 + third, 10.0 + third, 10.0 + third, 10.0, 10.0]) {
            assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        }
        let unmeasured = [Timbre::default(); 5];
        let e = resize_voice(&mut ElementTimeline::new(&model, &edits), 14.0, &unmeasured).unwrap_err();
        assert_eq!(e.to_string(), "invalid input: voice size: no sung note has formants to measure the voice by");
        // Notes at 220, 440, 880 Hz; only the last passes its first formant (625 Hz), by 880 / 625.
        let mut timeline = ElementTimeline::new(&model, &edits);
        guard_vowels(&mut timeline, &timbres);
        let passed = 1200.0 * (880.0f64 / 625.0).log2() - 10.0;
        for (got, want) in formants(&timeline).iter().zip([10.0, 10.0, 10.0 + passed, 10.0, 10.0]) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        // After the guard the first formant is at the pitch, and a second pass changes nothing.
        let guarded = formants(&timeline);
        assert!((625.0 * (guarded[2] / 1200.0).exp2() - 880.0).abs() < 1e-6);
        guard_vowels(&mut timeline, &timbres);
        for (again, once) in formants(&timeline).iter().zip(&guarded) {
            assert!((again - once).abs() < 1e-6);
        }
        // A formant shift that already lifts the first formant past the pitch leaves nothing to do.
        let lifted = [NoteEdit { formant_cents: 700.0, ..NoteEdit::default() }; 5];
        let mut timeline = ElementTimeline::new(&model, &lifted);
        guard_vowels(&mut timeline, &timbres);
        assert_eq!(formants(&timeline), [700.0; 5]);
    }

    #[test]
    fn snap_to_scale_lands_on_a_scale_class() {
        let major: BTreeSet<i64> = [0, 2, 4, 5, 7, 9, 11].into();
        let grid = SemitoneGrid::new(6000.0, 6000.0);
        let s = snap_to_scale(6130.0, 6130.0, &major, grid).unwrap();
        assert!(major.contains(&s.index.rem_euclid(12)), "{}", s.index);
        assert_eq!((s.index, s.pitch), (2, 6150.0), "C# up to D: heard on D from 6150 cents");
        assert!(snap_to_scale(6200.0, 6200.0, &major, grid).is_none());
        // Against a tuning 20 cents flat, 6130 cents is heard as 6150: on D already.
        assert!(snap_to_scale(6130.0, 6130.0, &major, SemitoneGrid::new(6000.0, 5980.0)).is_none());
    }

    #[test]
    fn the_tuning_offset_folds_like_stepping_by_semitones() {
        let stepped = |mut d: f64| {
            while d > 50.0 {
                d -= 100.0;
            }
            while d < -50.0 {
                d += 100.0;
            }
            d
        };
        let offsets =
            [0.0, -0.0, 3.0, 49.999, 50.0, 50.0001, 99.9, 100.0, 150.0, 250.0, 1234.567, 999_999.996, 2e6 + 0.3];
        for d in offsets.into_iter().flat_map(|d| [d, -d, d + 0.003, -d - 0.003]) {
            // Equal, though a multiple of -100 folds to -0 rather than 0.
            assert_eq!(fold_to_half_step(d), stepped(d), "{d}");
        }
        assert!(fold_to_half_step(f64::INFINITY).is_nan() && fold_to_half_step(f64::NAN).is_nan());
    }

    #[test]
    fn correction_moves_notes_with_a_pitch_and_leaves_the_others_without_one() {
        let elements = vec![ModelElement::plain(0, 4410, Some(6130.0)), ModelElement::plain(4410, 4410, None)];
        let model = RenderModel::without_audio(44100.0, elements);
        let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 2]);
        let d_major = scale_of(&[2, 4, 6, 7, 9, 11, 1]);
        let correction = PitchCorrection {
            strength: 1.0,
            drift: Some(1.0),
            tuning_anchor: 6000.0,
            scale: Some(&d_major),
            document_anchor: 6000.0,
        };
        correct_pitch(&mut timeline, &[0, 1], &correction);
        let [pitched, unpitched] = timeline.elements() else { unreachable!() };
        // C# is the nearest D-major class to 6130 cents.
        assert_eq!(pitched.pitch_center(), Some(6100.0));
        assert_eq!(unpitched.pitch_center(), None);
        assert_eq!((pitched.drift, unpitched.drift), (0.0, 0.0), "drift correction applies to both");
        let edits = timeline.renderer_edits().0;
        assert_eq!((edits[0].pitch_cents, edits[1].pitch_cents), (-30.0, 0.0));
    }

    /// Pitch center a lone note at `pitch` is corrected to, at full strength.
    fn corrected(pitch: f64, tuning_anchor: f64, document_anchor: f64, scale: Option<&ScaleClasses>) -> f64 {
        let elements = vec![ModelElement::plain(0, 4410, Some(pitch))];
        let model = RenderModel::without_audio(44100.0, elements);
        let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default()]);
        let correction = PitchCorrection { strength: 1.0, drift: None, tuning_anchor, scale, document_anchor };
        correct_pitch(&mut timeline, &[0], &correction);
        timeline.elements()[0].pitch_center().unwrap()
    }

    #[test]
    fn a_tuning_far_from_the_document_anchor_corrects_to_the_nearest_semitone() {
        let c_major = scale_of(&[0, 2, 4, 5, 7, 9, 11]);
        // A tuning 80 cents above the grid is one 20 cents below it: 6180 cents is its D.
        assert_eq!(corrected(6180.0, 6080.0, 6000.0, None), 6200.0);
        assert_eq!(corrected(6180.0, 6080.0, 6000.0, Some(&c_major)), 6200.0, "D is in C major: it stays D");
        // Its C# (6080 cents) is corrected to the grid's, and one nearer C than D snaps to C.
        assert_eq!(corrected(6080.0, 6080.0, 6000.0, None), 6100.0);
        assert_eq!(corrected(6070.0, 6080.0, 6000.0, Some(&c_major)), 6000.0);
        // A tuning names the same semitones whichever of them is called its anchor.
        for (tuning, document) in [(6080.0, 6000.0), (5930.0, 6000.0), (7265.0, 6000.0), (6000.0, 6440.0)] {
            let folded = document + fold_to_half_step(tuning - document);
            for pitch in [5512.0, 6049.0, 6130.0, 6180.0, 6251.0, 6777.0] {
                for scale in [None, Some(&c_major)] {
                    let (far, near) =
                        (corrected(pitch, tuning, document, scale), corrected(pitch, folded, document, scale));
                    assert_eq!(far, near, "{pitch} ct, tuning {tuning}, document {document}, {scale:?}");
                }
            }
        }
    }

    #[test]
    fn a_snapped_note_gets_the_time_map_of_its_new_pitch_at_any_strength() {
        // A note whose attack follows its pitch (it has no start sibilant).
        let note = ModelElement { attack_end: Some(0.05 * 44100.0), ..ModelElement::plain(0, 17640, Some(6130.0)) };
        let model = RenderModel::without_audio(44100.0, vec![note]);
        // C# is not in C major: the note snaps up towards D.
        let c_major = scale_of(&[0, 2, 4, 5, 7, 9, 11]);
        for strength in [0.0, 0.5, f64::NAN] {
            let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default()]);
            let correction = PitchCorrection {
                strength,
                drift: None,
                tuning_anchor: 6000.0,
                scale: Some(&c_major),
                document_anchor: 6000.0,
            };
            correct_pitch(&mut timeline, &[0], &correction);
            let pitch = timeline.elements()[0].pitch_center().unwrap();
            assert_ne!(pitch, 6130.0, "{strength}: snapped");
            let edited =
                ElementTimeline::new(&model, &[NoteEdit { pitch_cents: pitch - 6130.0, ..NoteEdit::default() }]);
            assert_eq!(timeline.placements(), edited.placements(), "{strength}: the placement of the new pitch");
        }
    }
}
