//! The added voices: harmony voices on the tones of the scale, a double of the lead, and a sub
//! voice octaves under it. Each is the lead's elements with pitch, level and placement changed.
//!
//! Added voices have no sibilants (two hissing "s" a moment apart smear). Bloom keeps them out of
//! short notes.

use super::control::BuiltElement;
use super::curves::pitch::{held_span, is_sung};
use super::scale::ScaleLadder;
use super::settings::Harmony;
use super::timing::ToolPlacement;

/// The double's detune above the lead, in cents, plus or minus [`DOUBLE_JITTER_CENTS`] per note.
const DOUBLE_DETUNE_CENTS: f64 = 8.0;
const DOUBLE_JITTER_CENTS: f64 = 6.0;
/// The double's delay after the lead (s).
const DOUBLE_DELAY_S: f64 = 0.02;
/// Full bloom: silent in a held stretch up to `BLOOM_SILENT_S` (s), at level from `BLOOM_FULL_S`.
const BLOOM_SILENT_S: f64 = 0.25;
const BLOOM_FULL_S: f64 = 0.6;
/// Full-bloom fade-in over the first `BLOOM_FADE_S` (s) of a held stretch, or half of it.
const BLOOM_FADE_S: f64 = 0.35;

/// What the added voices of a render are made from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoicesPlan {
    /// The harmony voices, with the scale their degrees are counted along.
    pub(crate) harmony: Option<(Harmony, ScaleLadder)>,
    /// The level of the double, as a factor of the lead's.
    pub(crate) double: Option<f64>,
    /// The sub voice: its level, as a factor of the lead's, and how many octaves under it.
    pub(crate) sub: Option<(f64, u32)>,
    /// How far the voices are held back to held notes, 0 to 1.
    pub(crate) bloom: f64,
}

/// A value in `[-1, 1]` for note `k`, the same in every render.
fn jitter(k: usize) -> f64 {
    let bits = (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
    bits as f64 / (1u64 << 23) as f64 - 1.0
}

/// The lead's elements as an added voice at `level` times the lead's, held back by `bloom`.
/// `retune` gives each sung element its pitch center.
fn voice<'m>(
    lead: &[BuiltElement<'m>],
    level: f64,
    bloom: f64,
    retune: impl Fn(usize, f64) -> f64,
) -> Vec<BuiltElement<'m>> {
    let mut voice = lead.to_vec();
    for (k, el) in voice.iter_mut().enumerate() {
        // Silence sibilants, and the principal signal outside the voiced part.
        let mut tools = ToolPlacement { sibilant_balance: -1.0, voiced_only: true, ..el.placement.tool_placement() };
        el.amplitude_factor *= level;
        if is_sung(&lead[k]) {
            el.pitch_center = el.pitch_center.map(|pitch| retune(k, pitch));
            if bloom > 0.0 {
                hold_back(lead, k, bloom, el, &mut tools);
            }
        } else {
            el.amplitude_factor = 0.0;
        }
        el.placement.tools = Some(tools);
    }
    voice
}

/// Holds `el`, the added voice's copy of sung lead element `k`, back by `bloom` (0 to 1): turned
/// down in a short held stretch, and faded in at the start of a longer one.
fn hold_back(lead: &[BuiltElement], k: usize, bloom: f64, el: &mut BuiltElement, tools: &mut ToolPlacement) {
    let (start, end) = held_span(lead, k);
    let length = end - start;
    let held = ((length - BLOOM_SILENT_S) / (BLOOM_FULL_S - BLOOM_SILENT_S)).clamp(0.0, 1.0);
    el.amplitude_factor *= 1.0 - bloom * (1.0 - held);
    // The stretch's first element fades in from its start.
    let first = k == 0 || held_span(lead, k - 1) != (start, end) || !is_sung(&lead[k - 1]);
    if first && held > 0.0 {
        let fade_end = el.start_time() + bloom * BLOOM_FADE_S.min(0.5 * length);
        tools.fade_in_end = Some(tools.fade_in_end.map_or(fade_end, |end| end.max(fade_end)));
    }
}

/// Added voices of `plan` over the lead's elements: one per harmony degree, the double, then the
/// sub voice.
pub(crate) fn added_voices<'m>(lead: &[BuiltElement<'m>], plan: &VoicesPlan) -> Vec<Vec<BuiltElement<'m>>> {
    let mut voices = Vec::new();
    if let Some((harmony, ladder)) = &plan.harmony {
        for &degree in &harmony.degrees {
            // A third is two steps along the scale, up or down.
            let steps = degree - degree.signum();
            voices.push(voice(lead, harmony.level / 100.0, plan.bloom, |_, pitch| {
                pitch + ladder.step_cents(pitch, steps)
            }));
        }
    }
    if let Some(level) = plan.double {
        // Keeps the lead's pitch centers: retuning after the detune would land it on the lead.
        let mut double = voice(lead, level, plan.bloom, |_, pitch| pitch);
        for (k, el) in double.iter_mut().enumerate() {
            el.placement.start_time += DOUBLE_DELAY_S;
            if let Some(tools) = &mut el.placement.tools {
                tools.fade_in_end = tools.fade_in_end.map(|t| t + DOUBLE_DELAY_S);
                tools.fade_out_start = tools.fade_out_start.map(|t| t + DOUBLE_DELAY_S);
                tools.detune_cents = DOUBLE_DETUNE_CENTS + DOUBLE_JITTER_CENTS * jitter(k);
            }
        }
        voices.push(double);
    }
    if let Some((level, octaves)) = plan.sub {
        let down = 1200.0 * f64::from(octaves);
        // Each octave down places the grains half as often, which halves the power.
        let density = 2f64.powf(0.5 * f64::from(octaves));
        voices.push(voice(lead, level * density, plan.bloom, |_, pitch| pitch - down));
    }
    voices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Sibilance;
    use crate::dsp::GRID_RATE;
    use crate::musical::PitchClass;
    use crate::render::control::build_elements;
    use crate::render::model::{ModelElement, RenderModel};
    use crate::render::settings::{NoteEdit, ScaleClasses};

    /// A note of `seconds` from `start` seconds, with engine curves.
    fn note(start: f64, seconds: f64, pitch_center: Option<f64>) -> ModelElement {
        let n = (seconds * GRID_RATE) as usize;
        ModelElement {
            periods: vec![200.0; n],
            tonalities: vec![0.9; n],
            amplitude_envelope: vec![0.5; n],
            ..ModelElement::plain((start * 44100.0) as i64, (seconds * 44100.0) as i64, pitch_center)
        }
    }

    /// A short note on C4, a silence, a long note on E4, an "s", and a long note on G4.
    fn model() -> RenderModel {
        let elements = vec![
            note(0.0, 0.2, Some(6000.0)),
            ModelElement { silent: true, ..note(0.2, 0.3, None) },
            note(0.5, 1.0, Some(6400.0)),
            ModelElement { sibilance: Sibilance::Whole, ..note(1.5, 0.2, Some(6400.0)) },
            note(1.7, 0.4, Some(6700.0)),
        ];
        RenderModel::without_audio(44100.0, elements)
    }

    fn c_major() -> ScaleLadder {
        let scale = ScaleClasses::new([0, 2, 4, 5, 7, 9, 11].map(PitchClass::wrapping).to_vec()).unwrap();
        ScaleLadder::new(&scale, 6000.0)
    }

    #[test]
    fn harmony_voices_follow_the_scale_and_leave_out_what_is_not_sung() {
        let m = model();
        let lead = build_elements(&m, &[NoteEdit { amplitude: 0.5, ..NoteEdit::default() }; 5], None);
        let harmony = Harmony { degrees: vec![3, -3, 8], level: 40.0 };
        let plan = VoicesPlan { harmony: Some((harmony, c_major())), double: None, sub: None, bloom: 0.0 };
        let voices = added_voices(&lead, &plan);
        let pitches = |v: &[BuiltElement]| v.iter().map(|el| el.pitch_center).collect::<Vec<_>>();
        // A third above: C to E is major, E to G and G to B are what C major has there.
        assert_eq!(pitches(&voices[0]), [Some(6400.0), None, Some(6700.0), Some(6400.0), Some(7100.0)]);
        assert_eq!(pitches(&voices[1]), [Some(5700.0), None, Some(6000.0), Some(6400.0), Some(6400.0)], "below");
        assert_eq!(pitches(&voices[2]), [Some(7200.0), None, Some(7600.0), Some(6400.0), Some(7900.0)], "an octave");
        for v in &voices {
            let levels: Vec<f64> = v.iter().map(|el| el.amplitude_factor).collect();
            assert_eq!(levels, [0.2, 0.0, 0.2, 0.0, 0.2], "40 % of the lead's, and nothing where nothing is sung");
            assert!(v.iter().all(|el| el.placement.sibilant_balance() == -1.0), "no sibilants");
            assert!(v.iter().all(|el| el.placement.voiced_only()), "nor what they leave in the principal signal");
            assert!(v.iter().zip(&lead).all(|(a, b)| a.placement.start_time == b.placement.start_time));
        }
        assert!(added_voices(&lead, &VoicesPlan { harmony: None, double: None, sub: None, bloom: 1.0 }).is_empty());
    }

    #[test]
    fn the_double_is_a_little_sharp_and_a_little_late() {
        let m = model();
        let lead = build_elements(&m, &[NoteEdit::default(); 5], None);
        let voices = added_voices(&lead, &VoicesPlan { harmony: None, double: Some(0.7), sub: None, bloom: 0.0 });
        let [double] = &voices[..] else { panic!("one voice") };
        for (k, (el, was)) in double.iter().zip(&lead).enumerate() {
            assert!((el.placement.start_time - was.placement.start_time - 0.02).abs() < 1e-12, "20 ms late");
            assert_eq!(el.pitch_center, was.pitch_center, "the lead's pitch centers");
            let detune = el.placement.detune_cents();
            assert!((2.0..=14.0).contains(&detune), "note {k} is {detune} ct off");
            let sung = was.pitch_center.is_some() && k != 3;
            assert_eq!(el.amplitude_factor, if sung { 0.7 } else { 0.0 }, "note {k}");
        }
        let detunes: Vec<f64> = [0, 2, 4].map(|k| double[k].placement.detune_cents()).to_vec();
        assert!(detunes[0] != detunes[1] && detunes[1] != detunes[2], "not the same on every note: {detunes:?}");
        assert!((0..1000).all(|k| (-1.0..=1.0).contains(&jitter(k))));
    }

    #[test]
    fn the_sub_voice_sings_octaves_under_the_sung_notes() {
        let m = model();
        let lead = build_elements(&m, &[NoteEdit::default(); 5], None);
        for octaves in [1, 2] {
            let voices =
                added_voices(&lead, &VoicesPlan { harmony: None, double: None, sub: Some((0.5, octaves)), bloom: 0.0 });
            let [sub] = &voices[..] else { panic!("one voice") };
            let down = 1200.0 * f64::from(octaves);
            for (k, (el, was)) in sub.iter().zip(&lead).enumerate() {
                let sung = was.pitch_center.is_some() && k != 3;
                let pitch = was.pitch_center.map(|p| if sung { p - down } else { p });
                assert_eq!(el.pitch_center, pitch, "note {k}");
                // Each octave down is made up for by 3 dB.
                let level = if sung { 0.5 * 2f64.powf(0.5 * f64::from(octaves)) } else { 0.0 };
                assert!((el.amplitude_factor - level).abs() < 1e-12, "note {k}: {}", el.amplitude_factor);
                assert_eq!(el.placement.start_time, was.placement.start_time, "in time with the lead");
            }
        }
    }

    #[test]
    fn bloom_keeps_the_voices_out_of_short_notes_and_fades_them_in_on_held_ones() {
        let m = model();
        let lead = build_elements(&m, &[NoteEdit::default(); 5], None);
        let bloomed = |bloom: f64| {
            let plan = VoicesPlan { harmony: None, double: Some(1.0), sub: None, bloom };
            let v = added_voices(&lead, &plan).remove(0);
            let fades: Vec<Option<f64>> =
                v.iter().map(|el| el.placement.fade_in_end().map(|t| t - el.start_time())).collect();
            (v.iter().map(|el| el.amplitude_factor).collect::<Vec<f64>>(), fades)
        };
        // Notes of 0.2 s, 1 s and 0.4 s: silent, full, and 3/7 of the way between the two.
        let part = (0.4 - 0.25) / (0.6 - 0.25);
        let (levels, fades) = bloomed(1.0);
        assert_eq!(levels[..4], [0.0, 0.0, 1.0, 0.0]);
        assert!((levels[4] - part).abs() < 1e-9, "{}", levels[4]);
        let near = |got: Option<f64>, want: f64| got.is_some_and(|g| (g - want).abs() < 1e-9);
        assert!(fades[0].is_none() && near(fades[2], 0.35) && near(fades[4], 0.2), "{fades:?}");
        let (levels, fades) = bloomed(0.5);
        assert_eq!(levels[..4], [0.5, 0.0, 1.0, 0.0], "half way to that");
        assert!((levels[4] - (0.5 + 0.5 * part)).abs() < 1e-9);
        assert!(fades[0].is_none() && near(fades[2], 0.175), "{fades:?}");
        let (levels, fades) = bloomed(0.0);
        assert_eq!((levels, fades), (vec![1.0, 0.0, 1.0, 0.0, 1.0], vec![None; 5]));
    }
}
