//! Re-rendering: detected notes and edits in, audio out. [`model`] builds the elements, [`timing`]
//! places them in output time, [`control`] and [`curves`] shape them, and [`kernel`] synthesizes.
//!
//! An *element* is a note as the renderer places it in output time; its *span* is where the note
//! lies in the source.
//!
//! Output frame 0 is source time 0 for every edit, so a render drops back in place. Material moved
//! before 0 is cut under a short fade-in. The output ends with the latest note
//! ([`kernel::export_len`]).

mod bezier;
pub(crate) mod channels;
pub(crate) mod control;
pub(crate) mod curves;
mod decompose;
mod freeze;
pub(crate) mod kernel;
pub mod live;
pub(crate) mod model;
mod point_curve;
mod retune;
mod ring;
mod scale;
pub(crate) mod scheduling;
pub(crate) mod settings;
mod timing;
pub(crate) mod tools;
mod voices;

use crate::analysis::Detection;
use crate::audio::Interleaved;
use crate::error::{Error, Result};
use crate::musical::MusicalContext;
use settings::{Edits, MacroSettings, NoteEdit};

/// The default output sample rate, in Hz.
pub const EXPORT_RATE: u32 = 48000;

/// The output sample rates [`render`] takes, in Hz.
pub const OUTPUT_RATES: std::ops::RangeInclusive<u32> = 8000..=768_000;

/// Renders `det` with `edits` and the macro tool `settings` at `rate` Hz, without resampling.
/// Tool settings needing musical context take it from `context` (usually
/// [`Analysis::context`](crate::Analysis::context)), or detect it.
///
/// Output frame 0 is source time 0 whatever the edits; the output ends with the latest note.
///
/// The output has the source's channels.
///
/// # Errors
/// [`Error::Unsupported`] for more than two channels. [`Error::Input`] for a `rate` outside
/// [`OUTPUT_RATES`]; a setting outside its range (NaN included); a note list naming a note past
/// the last; notes out of time order (a [`Detection`] not made by [`detect`](crate::detect)).
pub fn render(
    det: &Detection,
    edits: &Edits,
    settings: &MacroSettings,
    context: Option<&MusicalContext>,
    rate: u32,
) -> Result<Interleaved> {
    if !OUTPUT_RATES.contains(&rate) {
        return Err(Error::input(format!("render: output rate {rate} Hz is not in {OUTPUT_RATES:?}")));
    }
    settings.check().map_err(|e| Error::input(format!("render: {e}")))?;
    let n_channels = det.audio.n_channels;
    if n_channels > kernel::MAX_CHANNELS {
        return Err(Error::unsupported(format!("render: {n_channels} channels; only mono and stereo sources")));
    }
    let model = model::prepare(&det.audio, &det.notes, &det.engine)?;
    let note_edits = checked_note_edits(edits, model.elements.len())?;
    timing::check_moves(&model, &note_edits)?;
    let (mut elements, shaping, voices) = if settings.tools.uses_tools() {
        let resolved = tools::resolve::resolve(settings, det, context)?;
        let plan = tools::plan(&model, &note_edits, &resolved)?;
        (control::build_elements(&model, &plan.edits, Some(plan.placements)), plan.shaping, plan.voices)
    } else {
        (control::build_elements(&model, &note_edits, None), curves::Shaping::default(), None)
    };
    // Before the added voices copy the lead's elements: they freeze with it.
    if let Some(after_s) = settings.tools.freeze {
        freeze::freeze(&mut elements, after_s);
    }
    let out_sr = f64::from(rate);
    let render_elements = |elements: &[control::BuiltElement], curves: &[curves::ControlCurves]| {
        let jobs = scheduling::jobs(&model, elements);
        kernel::render_jobs(&model, elements, curves, &jobs, out_sr)
    };
    let lead = curves::control_curves(&elements, &shaping);
    let mut samples = render_elements(&elements, &lead)?;
    // Reuse the exact lead curves for ring modulation, including the retuner's history.
    let carrier = settings.tools.ring.and_then(|ring| curves::pitch::output_pitch(&elements, &lead).map(|p| (ring, p)));
    drop(lead);
    // Added voices render like the lead's elements, mixed in over the lead's length.
    for voice in voices.iter().flat_map(|plan| voices::added_voices(&elements, plan)) {
        let curves = curves::control_curves(&voice, &shaping);
        for (mixed, added) in samples.iter_mut().zip(render_elements(&voice, &curves)?) {
            *mixed += added;
        }
    }
    // Over the mix, on the lead's pitch.
    if let Some((ring, pitch)) = carrier {
        ring::ring_modulate(&mut samples, model.n_channels(), out_sr, &pitch, ring);
    }
    Interleaved::new(rate, model.n_channels(), samples)
        .ok_or_else(|| Error::invariant("render: the output is not whole frames of its channels"))
}

/// One edit for each of the `n` notes. `Error::Input` if `edits` edits a note past the last, or an
/// edit is outside its ranges.
fn checked_note_edits(edits: &Edits, n: usize) -> Result<Vec<NoteEdit>> {
    if let Edits::PerNote(v) = edits
        && let Some(k) = (n..v.len()).find(|&k| v[k].is_some())
    {
        return Err(Error::input(format!("render: note {k} out of range (0..{n})")));
    }
    let note_edits = control::expand_edits(edits, n);
    for (k, e) in note_edits.iter().enumerate() {
        e.check().map_err(|e| Error::input(format!("render: note {k}: {e}")))?;
    }
    Ok(note_edits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use settings::{NoteEdit, Quantize, QuantizeGrid, TempoGrid, TempoSpec, ToolSettings};

    #[test]
    fn sources_with_more_than_two_channels_are_unsupported() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let mut det = det.clone();
        let mono = det.audio.mono.clone();
        det.audio.samples = mono.iter().flat_map(|&v| [v; 3]).collect();
        det.audio.n_channels = 3;
        let e = render(&det, &Edits::default(), &MacroSettings::default(), Some(ctx), EXPORT_RATE).unwrap_err();
        assert_eq!(e.to_string(), "unsupported: render: 3 channels; only mono and stereo sources");
    }

    #[test]
    fn notes_out_of_time_order_are_an_input_error() {
        // Per-note edits are indexed by note, so sorting the notes would move them to other notes.
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let mut det = det.clone();
        assert!(det.notes.len() >= 2);
        det.notes.swap(0, 1);
        let edits = Edits::PerNote(vec![Some(NoteEdit { pitch_cents: 100.0, ..NoteEdit::default() })]);
        let e = render(&det, &edits, &MacroSettings::default(), Some(ctx), EXPORT_RATE).unwrap_err();
        assert!(matches!(&e, Error::Input(m) if m.contains("time order")), "{e}");
    }

    #[test]
    fn pitch_shifts_must_be_finite_and_within_a_million_cents() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        // Without the check, snapping a huge shift never ends, and a NaN shift is a silent no-op.
        let snap = MacroSettings {
            tools: settings::ToolSettings { pitch_correction: Some(100.0), ..Default::default() },
            snap_scale: settings::ScaleClasses::new(vec![crate::musical::PitchClass::wrapping(1)])
                .map(settings::SnapScale::Classes),
            ..MacroSettings::default()
        };
        for bad in [f64::NAN, f64::INFINITY, -1e300, 1.0001e6] {
            let edits = Edits::All(NoteEdit { pitch_cents: bad, ..NoteEdit::default() });
            for tools in [&MacroSettings::default(), &snap] {
                let e = render(det, &edits, tools, Some(ctx), EXPORT_RATE).unwrap_err();
                assert!(matches!(&e, Error::Input(m) if m.starts_with("render: note 0: pitch shift")), "{bad}: {e}");
            }
        }
        let per_note = Edits::PerNote(
            vec![None; det.notes.len()]
                .into_iter()
                .chain([Some(NoteEdit { pitch_cents: f64::NAN, ..NoteEdit::default() })])
                .collect(),
        );
        let e = render(det, &per_note, &MacroSettings::default(), Some(ctx), EXPORT_RATE).unwrap_err();
        let n = det.notes.len();
        assert_eq!(
            e.to_string(),
            format!("invalid input: render: note {n} out of range (0..{n})"),
            "past the last note"
        );
        let trailing = Edits::PerNote(vec![None; n + 3]);
        assert!(render(det, &trailing, &MacroSettings::default(), Some(ctx), EXPORT_RATE).is_ok(), "unedited");
        let edge = Edits::All(NoteEdit { pitch_cents: -1e6, ..NoteEdit::default() });
        assert!(render(det, &edge, &snap, Some(ctx), EXPORT_RATE).is_ok());
    }

    /// Settings that switch on every tool.
    fn all_tools(tools: ToolSettings) -> MacroSettings {
        MacroSettings {
            tools,
            tempo: Some(TempoSpec::Grid(TempoGrid::new(0.0, 0.5, 2).unwrap())),
            // The harmony follows a key, and the test tone has none to detect.
            key: Some("C:major".parse().unwrap()),
            ..Default::default()
        }
    }

    #[test]
    fn edits_and_settings_outside_their_ranges_are_input_errors() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let input_error = |edits: &Edits, settings: &MacroSettings, want: &str| {
            let e = render(det, edits, settings, Some(ctx), EXPORT_RATE).unwrap_err();
            assert!(matches!(&e, Error::Input(m) if m.starts_with(want)), "{settings:?}: {e}");
        };
        let unedited = MacroSettings::default();
        // Without the check, a NaN vibrato, drift or amplitude renders NaN, or silence.
        for bad in [f64::NAN, f64::INFINITY, -1.0001e4] {
            for (edit, want) in [
                (NoteEdit { modulation: bad, ..NoteEdit::default() }, "render: note 0: vibrato factor"),
                (NoteEdit { drift: bad, ..NoteEdit::default() }, "render: note 0: drift factor"),
                (NoteEdit { formant_cents: bad * 100.0, ..NoteEdit::default() }, "render: note 0: formant shift"),
            ] {
                input_error(&Edits::All(edit), &unedited, want);
            }
        }
        for bad in [f64::NAN, f64::INFINITY, 1.0001e6, -1e-9] {
            let edit = NoteEdit { amplitude: bad, ..NoteEdit::default() };
            input_error(&Edits::All(edit), &unedited, "render: note 0: amplitude factor");
        }
        let unedited = Edits::default();
        let tool = |tools: ToolSettings, want: &str| input_error(&unedited, &all_tools(tools), want);
        // Without the check, a NaN or huge attack speed renders NaN, or takes a gigabyte.
        for bad in [f64::NAN, 60000.0, 1000.01, -1000.01, f64::NEG_INFINITY] {
            tool(ToolSettings { attack_speed: Some(bad), ..Default::default() }, "render: attack speed");
        }
        for bad in [f64::NAN, -0.01, 100.01, f64::INFINITY] {
            tool(ToolSettings { pitch_correction: Some(bad), ..Default::default() }, "render: pitch correction");
            tool(ToolSettings { drift_correction: Some(bad), ..Default::default() }, "render: drift correction");
            tool(ToolSettings { leveling_loud: Some(bad), ..Default::default() }, "render: loud leveling");
            tool(ToolSettings { leveling_quiet: Some(bad), ..Default::default() }, "render: quiet leveling");
            let quantize = Some(Quantize { grid: QuantizeGrid::Auto, strength: bad });
            tool(ToolSettings { quantize, ..Default::default() }, "render: quantize strength");
        }
        for bad in [f64::NAN, -100.01, 100.01] {
            tool(ToolSettings { sibilant_level: Some(bad), ..Default::default() }, "render: sibilant level");
        }
        for bad in [f64::NAN, -0.01, 100.01] {
            tool(ToolSettings { de_ess: Some(bad), ..Default::default() }, "render: de-essing");
        }
        for bad in [f64::NAN, -0.01, 300.01] {
            tool(ToolSettings { pitch_transition: Some(bad), ..Default::default() }, "render: pitch transition");
        }
        for bad in [f64::NAN, 7.9, 25.1, f64::INFINITY] {
            tool(ToolSettings { voice_size: Some(bad), ..Default::default() }, "render: voice size");
        }
        for bad in [f64::NAN, -0.01, 1000.5] {
            tool(ToolSettings { retune: Some(bad), ..Default::default() }, "render: retune time");
        }
        for bad in [f64::NAN, -0.01, 100.01] {
            tool(ToolSettings { double: Some(bad), ..Default::default() }, "render: double level");
            tool(ToolSettings { bloom: Some(bad), ..Default::default() }, "render: bloom");
            let harmony = Some(settings::Harmony { degrees: vec![3], level: bad });
            tool(ToolSettings { harmony, ..Default::default() }, "render: harmony level");
        }
        let harmony = Some(settings::Harmony { degrees: vec![1], level: 50.0 });
        tool(ToolSettings { harmony, ..Default::default() }, "render: harmony degree");
        for (depth_cents, rate_hz, want) in [
            (f64::NAN, 5.5, "render: vibrato depth"),
            (600.5, 5.5, "render: vibrato depth"),
            (-1.0, 5.5, "render: vibrato depth"),
            (30.0, 0.0, "render: vibrato rate"),
            (30.0, f64::INFINITY, "render: vibrato rate"),
        ] {
            let vibrato = Some(settings::Vibrato { depth_cents, rate_hz });
            tool(ToolSettings { vibrato, ..Default::default() }, want);
        }
        for bad in [f64::NAN, -1000.01, 1000.01, f64::INFINITY] {
            let contour = Some(settings::Contour { percent: bad, center_cents: None });
            tool(ToolSettings { contour, ..Default::default() }, "render: contour");
            tool(ToolSettings { formant_follow: Some(bad), ..Default::default() }, "render: formant follow");
        }
        for bad in [f64::NAN, 499.0, 11_000.5, f64::INFINITY] {
            // Checked whether or not de-essing is on.
            tool(ToolSettings { de_ess_above: Some(bad), ..Default::default() }, "render: de-essing centroid");
        }
        for bad in [f64::INFINITY, f64::NAN, 1e30, -2e6] {
            // Checked whether or not a tool is on.
            let document = MacroSettings { document_tuning_anchor: Some(bad), ..MacroSettings::default() };
            input_error(&unedited, &document, "render: document tuning anchor");
            let given = MacroSettings { tuning_anchor: Some(bad), ..MacroSettings::default() };
            input_error(&unedited, &given, "render: tuning anchor");
        }
    }

    #[test]
    fn every_range_boundary_renders_finite_audio() {
        let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
        let finite = |edits: &Edits, settings: &MacroSettings| {
            let out = render(det, edits, settings, Some(ctx), EXPORT_RATE).unwrap();
            assert!(out.samples().iter().all(|v| v.is_finite()), "{edits:?}, {settings:?}");
        };
        let ends = |r: &std::ops::RangeInclusive<f64>| [*r.start(), *r.end()];
        let shift = ends(&NoteEdit::SHIFT_RANGE_CENTS);
        let movement = ends(&NoteEdit::MOVEMENT_RANGE);
        let amplitude = ends(&NoteEdit::AMPLITUDE_RANGE);
        for i in 0..2 {
            let edit = NoteEdit {
                pitch_cents: shift[i],
                modulation: movement[i],
                drift: movement[1 - i],
                formant_cents: shift[1 - i],
                amplitude: amplitude[i],
                ..NoteEdit::default()
            };
            finite(&Edits::All(edit), &MacroSettings::default());
        }
        let strength = ends(&ToolSettings::STRENGTH_RANGE_PCT);
        let attack = ends(&ToolSettings::ATTACK_SPEED_RANGE_PCT);
        let sibilant = ends(&ToolSettings::SIBILANT_RANGE_PCT);
        let de_ess_above = ends(&ToolSettings::DE_ESS_ABOVE_RANGE_HZ);
        let contour = ends(&ToolSettings::CONTOUR_RANGE_PCT);
        let transition = ends(&ToolSettings::PITCH_TRANSITION_RANGE_PCT);
        let anchor = ends(&MacroSettings::TUNING_ANCHOR_RANGE_CENTS);
        for i in 0..2 {
            for edit in [NoteEdit::default(), NoteEdit { amplitude: amplitude[i], ..NoteEdit::default() }] {
                let tools = ToolSettings {
                    pitch_correction: Some(strength[i]),
                    drift_correction: Some(strength[1 - i]),
                    leveling_loud: Some(strength[i]),
                    leveling_quiet: Some(strength[i]),
                    quantize: Some(Quantize { grid: QuantizeGrid::Auto, strength: strength[i] }),
                    attack_speed: Some(attack[i]),
                    fade_in: true,
                    fade_out: true,
                    sibilant_level: Some(sibilant[i]),
                    de_ess: Some(strength[1 - i]),
                    de_ess_above: Some(de_ess_above[i]),
                    contour: Some(settings::Contour { percent: contour[i], center_cents: None }),
                    formant_follow: Some(contour[1 - i]),
                    pitch_transition: Some(transition[i]),
                    harmony: Some(settings::Harmony { degrees: vec![[2, -15][i]], level: strength[i] }),
                    double: Some(strength[1 - i]),
                    bloom: Some(strength[i]),
                    retune: Some(ends(&ToolSettings::RETUNE_RANGE_MS)[i]),
                    vibrato: Some(settings::Vibrato {
                        depth_cents: ends(&settings::Vibrato::DEPTH_RANGE_CENTS)[i],
                        rate_hz: ends(&settings::Vibrato::RATE_RANGE_HZ)[1 - i],
                    }),
                    ..ToolSettings::default()
                };
                let settings = MacroSettings {
                    tuning_anchor: Some(anchor[1 - i]),
                    document_tuning_anchor: Some(anchor[i]),
                    ..all_tools(tools)
                };
                finite(&Edits::All(edit), &settings);
            }
        }
    }
}
