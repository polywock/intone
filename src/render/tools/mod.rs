//! The macro tools: pitch, leveling, quantize and envelope tools, run by [`plan`] over the element
//! timeline into per-note edits and placements. [`resolve`] fills in the settings they need.

mod envelope;
mod level;
mod pitch;
mod quantize;
pub(crate) mod resolve;

use crate::error::{Error, Result};
use crate::render::curves::Shaping;
use crate::render::curves::pitch::{ArpeggioPlan, PitchShaping, RetunePlan};
use crate::render::model::{ModelElement, RenderModel};
use crate::render::point_curve::PointCurve;
use crate::render::settings::{NoteEdit, Quantize, QuantizeGrid, TempoSpec, ToolSettings};
use crate::render::timing::{ElementPlacement, ElementTimeline};
use crate::render::voices::VoicesPlan;
use pitch::PitchCorrection;
use resolve::ResolvedMacros;
use std::f64::consts::TAU;

/// The tools' result, as [`build_elements`](crate::render::control::build_elements) renders.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MacroPlan {
    pub(crate) edits: Vec<NoteEdit>,
    pub(crate) placements: Vec<ElementPlacement>,
    /// Curve tools beyond the elements' own controls: retuning, arpeggio, gate and wobble.
    pub(crate) shaping: Shaping,
    /// The voices to add to the lead, if any is asked for.
    pub(crate) voices: Option<VoicesPlan>,
}

/// Whether `e` continues `prev` without an onset: no anchor offset, no attack, same pitch center.
fn follows_previous(e: &ModelElement, prev: &ModelElement) -> bool {
    let same_pitch = matches!((e.pitch_center, prev.pitch_center), (Some(a), Some(b)) if a == b);
    e.anchor == 0.0 && e.attack_end.is_none_or(|end| end <= 0.0) && same_pitch
}

/// `x` pulled towards `target` at `strength` (0..=1), in `width`s: inside a dead zone of
/// `1 - sqrt(strength)` widths it stays; beyond, its excess shrinks by that factor.
fn pull_towards(x: f64, target: f64, width: f64, strength: f64) -> f64 {
    let d = (x - target) / width;
    let zone = 1.0 - strength.sqrt();
    let a = d.abs();
    let pulled = if zone <= a { zone + zone * (a - zone) } else { a };
    target + pulled.copysign(d) * width
}

/// The elements a tool applies to: `notes` (checked against the `n` elements), or all of them.
fn tool_ids(notes: Option<&[usize]>, n: usize, tool: &str) -> Result<Vec<usize>> {
    match notes {
        None => Ok((0..n).collect()),
        Some(ids) => match ids.iter().find(|&&k| k >= n) {
            Some(k) => Err(Error::input(format!("{tool}: note {k} out of range (0..{n})"))),
            None => Ok(ids.to_vec()),
        },
    }
}

/// Runs the tools in `settings` over the timeline of `model` with `edits`.
pub(crate) fn plan(model: &RenderModel, edits: &[NoteEdit], settings: &ResolvedMacros) -> Result<MacroPlan> {
    let mut timeline = ElementTimeline::new(model, edits);
    let leaders = leaders(model);
    apply_pitch_tools(&mut timeline, &leaders, settings)?;
    apply_leveling(&mut timeline, model, &leaders, &settings.tools);
    if let Some(Quantize { grid, strength }) = &settings.tools.quantize {
        let keep_approach = settings.tools.approach.keeps();
        quantize::quantize_time(
            &mut timeline,
            strength / 100.0,
            *grid,
            settings.tempo_for("quantize")?,
            keep_approach,
        )?;
    }
    apply_envelope_tools(&mut timeline, settings)?;
    // After every tool above: the grid lines spanned by the placed elements.
    let arpeggio = arpeggio_plan(&timeline, settings)?;
    let voices = voices_plan(settings)?;
    let approach = settings.tools.approach;
    let retune = settings.tools.retune.map(|ms| RetunePlan {
        ladder: settings.tone_ladder(),
        time_s: ms / 1000.0,
        keep_approach: approach.keeps_when_retuning(ms),
        expression: super::retune::Expression::from_tools(&settings.tools),
    });
    let (edits, placements) = timeline.renderer_edits();
    let pitch = PitchShaping { retune, arpeggio, vibrato_after_arrival: approach.keeps() };
    let shaping = Shaping { pitch, gain: gate_curve(&timeline, settings)?, formant: wobble_curve(&timeline, settings) };
    Ok(MacroPlan { edits, placements, shaping, voices })
}

/// The elements that start a note of their own: the first, and each that does not
/// [follow](follows_previous) its predecessor.
fn leaders(model: &RenderModel) -> Vec<usize> {
    let els = &model.elements;
    (0..els.len()).filter(|&k| k == 0 || !follows_previous(&els[k], &els[k - 1])).collect()
}

/// Pitch correction, then the contour, scatter, formant-follow, voice-size and vowel-guard tools.
fn apply_pitch_tools(timeline: &mut ElementTimeline, leaders: &[usize], settings: &ResolvedMacros) -> Result<()> {
    let s = &settings.tools;
    if s.pitch_correction.is_some() || s.drift_correction.is_some() {
        let correction = PitchCorrection {
            strength: s.pitch_correction.unwrap_or(0.0) / 100.0,
            drift: s.drift_correction.map(|d| d / 100.0),
            tuning_anchor: settings.tuning_anchor,
            scale: settings.scale.as_ref(),
            document_anchor: settings.document_anchor,
        };
        pitch::correct_pitch(timeline, leaders, &correction);
    }
    // After pitch correction: the contour scales what it left.
    if let Some(contour) = s.contour {
        pitch::scale_contour(timeline, contour.percent / 100.0, contour.center_cents);
    }
    // On the melody as the contour left it.
    if let Some(scatter) = s.scatter {
        pitch::scatter(timeline, leaders, scatter, &settings.tone_ladder());
    }
    // On the pitches all of the above left.
    if let Some(percent) = s.formant_follow {
        pitch::follow_formants(timeline, percent / 100.0);
    }
    if let Some(target_cm) = s.voice_size {
        pitch::resize_voice(timeline, target_cm, &settings.timbres)?;
    }
    // Last of the formant tools: it guards the formants the others leave.
    if s.vowel_guard {
        pitch::guard_vowels(timeline, &settings.timbres);
    }
    Ok(())
}

/// Leveling of the leaders, if either strength is on and not 0.
fn apply_leveling(timeline: &mut ElementTimeline, model: &RenderModel, leaders: &[usize], s: &ToolSettings) {
    let nonzero = |v: Option<f64>| v.is_some_and(|x| x != 0.0);
    if nonzero(s.leveling_loud) || nonzero(s.leveling_quiet) {
        let (loud, quiet) = (s.leveling_loud.map(|v| v / 100.0), s.leveling_quiet.map(|v| v / 100.0));
        level::level(timeline, model, leaders, loud, quiet);
    }
}

/// The attack, fade, transition, vibrato, sibilant-level and de-essing tools.
fn apply_envelope_tools(timeline: &mut ElementTimeline, settings: &ResolvedMacros) -> Result<()> {
    let s = &settings.tools;
    let n = timeline.elements().len();
    if let Some(percent) = s.attack_speed {
        envelope::attack_speed(timeline, percent, &tool_ids(s.attack_notes.as_deref(), n, "attack speed")?);
    }
    if s.fade_in || s.fade_out {
        let fade_ids = tool_ids(s.fade_notes.as_deref(), n, "fades")?;
        if s.fade_in {
            envelope::fade_in_max(timeline, &fade_ids);
        }
        if s.fade_out {
            envelope::fade_out_max(timeline, &fade_ids);
        }
    }
    if let Some(percent) = s.pitch_transition {
        envelope::pitch_transition(timeline, percent);
    }
    if let Some(vibrato) = s.vibrato {
        envelope::add_vibrato(timeline, vibrato);
    }
    if let Some(percent) = s.sibilant_level {
        envelope::sibilant_balance(timeline, percent);
    }
    if let Some(percent) = s.de_ess {
        let above = s.de_ess_above.unwrap_or(ToolSettings::DEFAULT_DE_ESS_ABOVE_HZ);
        envelope::de_ess(timeline, percent, above, &settings.timbres);
    }
    Ok(())
}

/// The output time the placed elements span: from the earliest start to the latest end (empty
/// when there are none).
fn placed_span(timeline: &ElementTimeline) -> (f64, f64) {
    let starts = timeline.elements().iter().map(super::timing::ElementTiming::start_time);
    let ends = timeline.elements().iter().map(super::timing::ElementTiming::end_time);
    (starts.fold(f64::INFINITY, f64::min), ends.fold(f64::NEG_INFINITY, f64::max))
}

/// The lines of `grid` for `tool` over the placed elements.
fn placed_grid_lines(
    timeline: &ElementTimeline,
    tempo: &TempoSpec,
    grid: QuantizeGrid,
    tool: &str,
) -> Result<Vec<f64>> {
    let (from, to) = placed_span(timeline);
    if from <= to { quantize::grid_lines(tempo, grid, from, to, tool) } else { Ok(Vec::new()) }
}

/// The arpeggio over the grid lines that span the placed elements, if it is on.
fn arpeggio_plan(timeline: &ElementTimeline, settings: &ResolvedMacros) -> Result<Option<ArpeggioPlan>> {
    let Some(arpeggio) = settings.tools.arpeggio else { return Ok(None) };
    let tempo = settings.tempo_for("arpeggio")?;
    let ladder = settings.melody_ladder_for("arpeggio")?;
    let lines = placed_grid_lines(timeline, tempo, arpeggio.grid, "arpeggio")?;
    Ok(Some(ArpeggioPlan { lines, ladder, scale_steps: arpeggio.pattern.scale_steps() }))
}

/// Edge (s) of a gate step's on part, at most a quarter of the shorter part.
const GATE_EDGE_S: f64 = 0.003;

/// The gate's gain over output time, if it is on: each grid step on, then down by the depth for
/// its last off share, with [`GATE_EDGE_S`] edges.
fn gate_curve(timeline: &ElementTimeline, settings: &ResolvedMacros) -> Result<Option<PointCurve>> {
    let Some(gate) = settings.tools.gate else { return Ok(None) };
    let lines = placed_grid_lines(timeline, settings.tempo_for("gate")?, gate.grid, "gate")?;
    let (low, off_share) = (1.0 - gate.depth_pct / 100.0, gate.off_pct / 100.0);
    let mut curve = PointCurve::new(vec![lines.first().copied().unwrap_or(0.0)], vec![low]);
    for step in lines.windows(2) {
        let (a, b) = (step[0], step[1]);
        let cut = b - off_share * (b - a);
        let edge = GATE_EDGE_S.min(0.25 * (b - a) * off_share.min(1.0 - off_share));
        for (x, y) in [(a, low), (a + edge, 1.0), (cut - edge, 1.0), (cut, low)] {
            curve.push(x, y);
        }
    }
    Ok(Some(curve))
}

/// Knots per second of the wobble's curve.
const WOBBLE_KNOTS_PER_S: f64 = 200.0;

/// The wobble's formant ratio over output time, if it is on: a sine of its depth (cents) and
/// rate from output time 0 over the placed elements.
fn wobble_curve(timeline: &ElementTimeline, settings: &ResolvedMacros) -> Option<PointCurve> {
    let wobble = settings.tools.wobble?;
    let (_, to) = placed_span(timeline);
    let n = (to.max(0.0) * WOBBLE_KNOTS_PER_S).ceil() as usize;
    let x: Vec<f64> = (0..=n).map(|i| i as f64 / WOBBLE_KNOTS_PER_S).collect();
    let ratio = |t: f64| (wobble.depth_cents * (TAU * wobble.rate_hz * t).sin() / 1200.0).exp2();
    let y = x.iter().map(|&t| ratio(t)).collect();
    Some(PointCurve::new(x, y))
}

/// The added voices, if the harmony, the double or the sub voice is on.
fn voices_plan(settings: &ResolvedMacros) -> Result<Option<VoicesPlan>> {
    let s = &settings.tools;
    let harmony = match &s.harmony {
        Some(harmony) => Some((harmony.clone(), settings.melody_ladder_for("harmony")?)),
        None => None,
    };
    Ok((harmony.is_some() || s.double.is_some() || s.sub.is_some()).then(|| VoicesPlan {
        harmony,
        double: s.double.map(|percent| percent / 100.0),
        sub: s.sub.map(|sub| (sub.level_pct / 100.0, sub.octaves)),
        bloom: s.bloom.unwrap_or(0.0) / 100.0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tools` with no musical context: tuning anchors at 0, and no scale, tempo or timbres.
    fn resolved(tools: ToolSettings) -> ResolvedMacros {
        ResolvedMacros {
            tools,
            tuning_anchor: 0.0,
            document_anchor: 0.0,
            scale: None,
            tempo: None,
            timbres: Vec::new(),
            melody_scale: None,
            tone_scale: None,
        }
    }

    fn plan_tools(tools: ToolSettings) -> Result<MacroPlan> {
        plan(&RenderModel::without_audio(44100.0, Vec::new()), &[], &resolved(tools))
    }

    #[test]
    fn pulling_keeps_the_dead_zone_and_shrinks_the_distance_beyond_it() {
        // Strength 0.36: a dead zone of 0.4 widths, and the excess shrinks to 0.4 of itself.
        for sign in [1.0, -1.0] {
            let pull = |d: f64| pull_towards(10.0 + sign * d, 10.0, 2.0, 0.36) - 10.0;
            assert_eq!(pull(0.5), sign * 0.5, "inside the zone");
            // 1.4 widths out: 0.4 + 0.4 * (1.4 - 0.4) = 0.8 widths.
            assert!((pull(2.8) - sign * 1.6).abs() < 1e-12, "{}", pull(2.8));
        }
        assert_eq!(pull_towards(13.0, 10.0, 2.0, 1.0), 10.0, "full strength lands on the target");
        assert_eq!(pull_towards(13.0, 10.0, 2.0, 0.0), 13.0, "zero strength keeps the value");
    }

    #[test]
    fn only_notes_of_one_pitch_center_follow_each_other() {
        let note = |pitch_center| ModelElement::plain(0, 100, pitch_center);
        assert!(follows_previous(&note(Some(6000.0)), &note(Some(6000.0))));
        assert!(!follows_previous(&note(Some(6000.0)), &note(Some(6001.0))));
        assert!(!follows_previous(&note(Some(6000.0)), &note(None)));
        assert!(!follows_previous(&note(None), &note(Some(6000.0))));
        assert!(!follows_previous(&note(None), &note(None)), "notes without pitch");
    }

    #[test]
    fn the_arpeggio_needs_a_tempo_and_a_scale() {
        use crate::musical::PitchClass;
        use crate::render::settings::{ScaleClasses, TempoGrid, TempoSpec};
        let arpeggio = ToolSettings { arpeggio: Some("1/8".parse().unwrap()), ..ToolSettings::default() };
        let plan_with = |tempo: Option<TempoSpec>, melody_scale: Option<ScaleClasses>| {
            let model = RenderModel::without_audio(44100.0, vec![ModelElement::plain(4410, 44100, Some(6000.0))]);
            let settings = ResolvedMacros {
                tuning_anchor: 6000.0,
                document_anchor: 6000.0,
                tempo,
                melody_scale,
                ..resolved(arpeggio.clone())
            };
            plan(&model, &[NoteEdit::default()], &settings)
        };
        let tempo = || Some(TempoSpec::Grid(TempoGrid::new(0.0, 0.5, 2).unwrap()));
        let scale = || ScaleClasses::new(vec![PitchClass::wrapping(0), PitchClass::wrapping(7)]);
        let message = |r: Result<MacroPlan>| r.unwrap_err().to_string();
        assert_eq!(message(plan_with(None, scale())), "invalid input: arpeggio: no tempo was given or detected");
        assert_eq!(
            message(plan_with(tempo(), None)),
            "invalid input: arpeggio: no key or snap scale was given or detected"
        );
        // The lines span the element, from 0.1 to 1.1 s: eighths of a quarter of a second.
        let planned = plan_with(tempo(), scale()).unwrap().shaping.pitch.arpeggio.unwrap();
        assert_eq!(planned.lines, [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]);
        assert_eq!(planned.scale_steps, [0, 2, 4]);
        assert_eq!(plan_tools(ToolSettings::default()).unwrap().shaping, Shaping::default());
    }

    #[test]
    fn the_gate_is_on_until_its_off_share_of_each_step_and_the_wobble_a_sine() {
        use crate::render::point_curve::Ends;
        use crate::render::settings::{TempoGrid, TempoSpec};
        let plan_with = |tools: ToolSettings, tempo: Option<TempoSpec>| {
            let model = RenderModel::without_audio(44100.0, vec![ModelElement::plain(4410, 44100, Some(6000.0))]);
            plan(&model, &[NoteEdit::default()], &ResolvedMacros { tempo, ..resolved(tools) })
        };
        let gate = |g: &str| ToolSettings { gate: Some(g.parse().unwrap()), ..ToolSettings::default() };
        let tempo = || Some(TempoSpec::Grid(TempoGrid::new(0.0, 0.5, 2).unwrap()));
        let message = plan_with(gate("1/8"), None).unwrap_err().to_string();
        assert_eq!(message, "invalid input: gate: no tempo was given or detected");
        let curve = plan_with(gate("1/8:60:50"), tempo()).unwrap().shaping.gain.unwrap();
        // Eighths of 0.25 s over the element, 0.1 to 1.1 s: on for half, then at 40 %.
        let at = |t: f64| curve.at(t, Ends::Hold);
        for step in 0..5 {
            let a = 0.25 * f64::from(step);
            assert_eq!((at(a), at(a + 0.003), at(a + 0.06), at(a + 0.122)), (0.4, 1.0, 1.0, 1.0), "step at {a} s");
            assert!((at(a + 0.125) - 0.4).abs() < 1e-12 && (at(a + 0.2) - 0.4).abs() < 1e-12, "off at {a} s");
            assert!((at(a + 0.0015) - 0.7).abs() < 1e-9, "a 3 ms edge");
        }
        // By default the last 30 % of each step is off, silent.
        let short = plan_with(gate("1/8"), tempo()).unwrap().shaping.gain.unwrap();
        for step in 0..5 {
            let a = 0.25 * f64::from(step);
            let at = |t: f64| short.at(t, Ends::Hold);
            assert_eq!((at(a + 0.01), at(a + 0.17), at(a + 0.18), at(a + 0.24)), (1.0, 1.0, 0.0, 0.0), "step at {a} s");
        }
        let wobble = ToolSettings { wobble: Some("600:2".parse().unwrap()), ..ToolSettings::default() };
        let ratio = plan_with(wobble, None).unwrap().shaping.formant.unwrap();
        for t in [0.0, 0.125, 0.25, 0.375, 1.1] {
            let want = (600.0 * (TAU * 2.0 * t).sin() / 1200.0).exp2();
            assert!((ratio.at(t, Ends::Hold) - want).abs() < 1e-3, "{t} s");
        }
        assert!(ratio.x().last().is_some_and(|&x| (1.1..1.11).contains(&x)), "to the end of the element, 1.1 s");
    }

    #[test]
    fn note_lists_are_checked_only_for_tools_that_are_on() {
        let notes = Some(vec![3]);
        assert!(plan_tools(ToolSettings { fade_notes: notes.clone(), ..ToolSettings::default() }).is_ok());
        assert!(plan_tools(ToolSettings { attack_notes: notes.clone(), ..ToolSettings::default() }).is_ok());
        for tools in [
            ToolSettings { fade_notes: notes.clone(), fade_in: true, ..ToolSettings::default() },
            ToolSettings { fade_notes: notes.clone(), fade_out: true, ..ToolSettings::default() },
            ToolSettings { attack_notes: notes.clone(), attack_speed: Some(50.0), ..ToolSettings::default() },
        ] {
            let err = plan_tools(tools.clone()).unwrap_err().to_string();
            assert!(err.contains("note 3 out of range (0..0)"), "{tools:?}: {err}");
        }
    }
}
