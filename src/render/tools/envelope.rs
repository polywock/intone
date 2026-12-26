//! The envelope tools: attack speed, maximal fades, the sibilant balance and de-essing, and the
//! length of the transitions between notes.

use crate::render::curves::PITCH_TRANSITION;
use crate::render::settings::{ToolSettings, Vibrato};
use crate::render::timing::{ElementTimeline, SibilantGains};
use crate::timbre::Timbre;

/// Speeds up the attacks of elements `ids` by `2^(percent / 50)`.
pub(super) fn attack_speed(timeline: &mut ElementTimeline, percent: f64, ids: &[usize]) {
    timeline.speed_up_attacks(ids, 2.0f64.powf(percent / 50.0));
}

/// Fades elements `ids` in over their whole duration.
pub(super) fn fade_in_max(timeline: &mut ElementTimeline, ids: &[usize]) {
    for &k in ids {
        let el = &mut timeline.elements_mut()[k];
        el.fade_in_end = Some(el.end_time());
    }
}

/// Fades elements `ids` out over their whole duration.
pub(super) fn fade_out_max(timeline: &mut ElementTimeline, ids: &[usize]) {
    for &k in ids {
        let el = &mut timeline.elements_mut()[k];
        el.fade_out_start = Some(el.start_time());
    }
}

/// Pitch and formant transitions of every element: `percent` of the usual length.
pub(super) fn pitch_transition(timeline: &mut ElementTimeline, percent: f64) {
    for el in timeline.elements_mut() {
        el.pitch_transition = PITCH_TRANSITION * percent / 100.0;
    }
}

/// Asks for `vibrato` on every element; the pitch curve adds it within held stretches.
pub(super) fn add_vibrato(timeline: &mut ElementTimeline, vibrato: Vibrato) {
    for el in timeline.elements_mut() {
        el.vibrato = Some(vibrato);
    }
}

/// Shifts every element's principal / sibilant balance by `percent`.
pub(super) fn sibilant_balance(timeline: &mut ElementTimeline, percent: f64) {
    let balance = percent / 100.0;
    for el in timeline.elements_mut() {
        el.sibilant_balance = balance;
    }
}

/// De-essing gain of a sibilant part with centroid `centroid` (Hz): `1 - strength` from `above`
/// up, 1 below the knee ([`ToolSettings::DE_ESS_KNEE_HZ`]), linear between.
fn de_ess_gain(centroid: Option<f64>, strength: f64, above: f64) -> f64 {
    let Some(centroid) = centroid else { return 1.0 };
    let harshness =
        ((centroid - (above - ToolSettings::DE_ESS_KNEE_HZ)) / ToolSettings::DE_ESS_KNEE_HZ).clamp(0.0, 1.0);
    1.0 - strength * harshness
}

/// De-esses every element by `percent` ([`de_ess_gain`]); `timbres` has one per element.
pub(super) fn de_ess(timeline: &mut ElementTimeline, percent: f64, above: f64, timbres: &[Timbre]) {
    let gain = |centroid: Option<f64>| de_ess_gain(centroid, percent / 100.0, above);
    for (el, timbre) in timeline.elements_mut().iter_mut().zip(timbres) {
        // A wholly sibilant element has one centroid; one sibilant part gives both ends its gain.
        let head = timbre.whole_centroid.or(timbre.head_centroid).or(timbre.tail_centroid);
        let tail = timbre.whole_centroid.or(timbre.tail_centroid).or(timbre.head_centroid);
        el.sibilant_gains = SibilantGains { head: gain(head), tail: gain(tail) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::model::{ModelElement, RenderModel};
    use crate::render::settings::NoteEdit;

    #[test]
    fn de_essing_judges_the_head_and_the_tail_of_a_note_apart() {
        let elements = (0..4).map(|k| ModelElement::plain(4410 * k, 4410, Some(6000.0))).collect();
        let model = RenderModel::without_audio(44100.0, elements);
        let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 4]);
        let timbres = [
            Timbre { head_centroid: Some(7000.0), tail_centroid: Some(3000.0), ..Timbre::default() },
            Timbre { tail_centroid: Some(6000.0), ..Timbre::default() },
            Timbre { whole_centroid: Some(8000.0), ..Timbre::default() },
            Timbre::default(),
        ];
        de_ess(&mut timeline, 60.0, 5000.0, &timbres);
        let gains: Vec<(f64, f64)> =
            timeline.elements().iter().map(|e| (e.sibilant_gains.head, e.sibilant_gains.tail)).collect();
        // An "s" head with an "sh" tail; a lone tail and a whole note give both ends their gain.
        assert_eq!(gains, [(0.4, 1.0), (0.4, 0.4), (0.4, 0.4), (1.0, 1.0)]);
    }

    #[test]
    fn the_pitch_transition_scales_the_usual_one_and_stays_out_of_silences() {
        use crate::render::control::build_elements;
        let silence = ModelElement { silent: true, ..ModelElement::plain(8820, 4410, None) };
        let elements = vec![
            ModelElement::plain(0, 4410, Some(6000.0)),
            ModelElement::plain(4410, 4410, Some(6200.0)),
            silence,
            ModelElement::plain(13230, 4410, Some(6000.0)),
        ];
        let model = RenderModel::without_audio(44100.0, elements);
        let transitions = |percent: Option<f64>| -> Vec<f64> {
            let mut timeline = ElementTimeline::new(&model, &[NoteEdit::default(); 4]);
            if let Some(percent) = percent {
                pitch_transition(&mut timeline, percent);
            }
            let (edits, placements) = timeline.renderer_edits();
            build_elements(&model, &edits, Some(placements)).iter().map(|el| el.transition_next).collect()
        };
        // Into and out of the silence there is none, whatever is asked.
        assert_eq!(transitions(None), [0.3, 0.0, 0.0, 0.3]);
        assert_eq!(transitions(Some(100.0)), [0.3, 0.0, 0.0, 0.3]);
        assert_eq!(transitions(Some(0.0)), [0.0; 4]);
        assert_eq!(transitions(Some(50.0)), [0.15, 0.0, 0.0, 0.15]);
        assert!((transitions(Some(300.0))[0] - 0.9).abs() < 1e-12);
    }

    #[test]
    fn de_essing_turns_down_by_how_far_the_centroid_lies_above_the_knee() {
        let gain = |centroid| de_ess_gain(Some(centroid), 0.8, 5000.0);
        assert_eq!((gain(3000.0), gain(4000.0)), (1.0, 1.0), "an sh keeps its level");
        assert!((gain(4500.0) - 0.6).abs() < 1e-12, "half way up the knee: half the strength");
        assert!((gain(5000.0) - 0.2).abs() < 1e-12 && (gain(9000.0) - 0.2).abs() < 1e-12, "an s");
        assert_eq!(de_ess_gain(None, 0.8, 5000.0), 1.0, "a part without a centroid");
        assert_eq!(de_ess_gain(Some(7000.0), 0.0, 5000.0), 1.0);
        assert_eq!(de_ess_gain(Some(7000.0), 1.0, 5000.0), 0.0, "full strength silences it");
        assert!((de_ess_gain(Some(6500.0), 1.0, 7000.0) - 0.5).abs() < 1e-12, "the knee follows the centroid given");
    }
}
