//! Builds a [`RenderRequest`] from the `render` arguments: flags override the edits file.

use super::CliError;
use super::args::RenderArgs;
use super::edits::{EditField, parse_edits_file, parse_note_spec};
use super::layers::{EditLayers, RenderRequest};
use super::timeline::{TimelineFile, TimelineSource, given_timeline};
use crate::pitch::PitchClass;
use crate::settings::{MacroSettings, ScaleClasses, SnapScale, TempoSpec, ToolSettings};
use crate::tempo::TempoMap;
use std::path::Path;

/// Replaces `setting` with the flag's value when the flag was given.
fn override_with<T>(setting: &mut Option<T>, flag: Option<T>) {
    if flag.is_some() {
        *setting = flag;
    }
}

fn read_text(path: &Path, what: &str) -> Result<String, CliError> {
    std::fs::read_to_string(path).map_err(|e| CliError::usage(format!("{what} {}: {e}", path.display())))
}

/// The tempo map of the timeline file at `path` (`--given-timeline`).
fn given_timeline_flag(path: &Path) -> Result<TempoMap, CliError> {
    let bad = |e: &dyn std::fmt::Display| CliError::usage(format!("--given-timeline {}: {e}", path.display()));
    let text = read_text(path, "--given-timeline")?;
    let f: TimelineFile = serde_json::from_str(&text).map_err(|e| bad(&e))?;
    given_timeline(&f, TimelineSource::File).map_err(|e| bad(&e))
}

/// The render request for `a`; a preset fills what the edits file leaves open, and flags override
/// both. A snap scale alone sets pitch correction to 0 %.
pub(super) fn from_args(a: &RenderArgs) -> Result<RenderRequest, CliError> {
    let mut r = RenderRequest::default();
    if let Some(path) = &a.edits {
        let f = parse_edits_file(&read_text(path, "edits file")?)?;
        r.edits.file_all = f.all.unwrap_or_default();
        r.edits.file_notes = f.notes;
        r.macros = f.macros.unwrap_or_default();
    }
    if let Some(preset) = a.preset {
        preset.fill(&mut r.edits.file_all, &mut r.macros.tools);
    }
    add_note_edit_flags(&mut r.edits, a)?;
    override_tools(&mut r.macros.tools, a);
    override_context(&mut r.macros, a)?;
    Ok(r)
}

/// The note-edit flags as the command-line layers of `edits`.
fn add_note_edit_flags(edits: &mut EditLayers, a: &RenderArgs) -> Result<(), CliError> {
    for (field, v) in [
        (EditField::Pitch, a.pitch),
        (EditField::Modulation, a.modulation),
        (EditField::Drift, a.drift),
        (EditField::Formant, a.formant),
        (EditField::Amplitude, a.amplitude),
    ] {
        if let Some(v) = v {
            field.set_cli_value(&mut edits.cli_all, v);
        }
    }
    for s in &a.notes {
        edits.cli_notes.push(parse_note_spec(s)?);
    }
    Ok(())
}

/// Overrides `tools` with the tool flags given; switch flags only switch a tool on.
fn override_tools(tools: &mut ToolSettings, a: &RenderArgs) {
    override_with(&mut tools.pitch_correction, a.pitch_center);
    override_with(&mut tools.drift_correction, a.pitch_drift);
    override_with(&mut tools.contour, a.contour);
    override_with(&mut tools.formant_follow, a.formant_follow);
    override_with(&mut tools.voice_size, a.voice_size);
    tools.vowel_guard |= a.vowel_guard;
    override_with(&mut tools.pitch_transition, a.pitch_transition);
    override_with(&mut tools.vibrato, a.vibrato);
    override_with(&mut tools.retune, a.retune);
    override_with(&mut tools.retune_mode, a.expression.retune_mode);
    override_with(&mut tools.preserve_vibrato, a.expression.preserve_vibrato);
    override_with(&mut tools.humanize, a.expression.humanize);
    override_with(&mut tools.flex_tune, a.expression.flex_tune);
    override_with(&mut tools.retune_confidence, a.expression.retune_confidence);
    override_with(&mut tools.scatter, a.scatter);
    override_with(&mut tools.arpeggio, a.arpeggio);
    override_with(&mut tools.harmony, a.harmony.clone());
    override_with(&mut tools.double, a.double);
    override_with(&mut tools.sub, a.sub);
    override_with(&mut tools.wobble, a.wobble);
    override_with(&mut tools.gate, a.gate);
    override_with(&mut tools.ring, a.ring);
    override_with(&mut tools.freeze, a.freeze);
    override_with(&mut tools.bloom, a.bloom);
    override_with(&mut tools.leveling_loud, a.leveling_loud);
    override_with(&mut tools.leveling_quiet, a.leveling_quiet);
    override_with(&mut tools.attack_speed, a.attack_speed);
    override_with(&mut tools.sibilant_level, a.sibilant);
    override_with(&mut tools.de_ess, a.de_ess);
    override_with(&mut tools.de_ess_above, a.de_ess_above);
    override_with(&mut tools.attack_notes, a.attack_notes.clone());
    override_with(&mut tools.fade_notes, a.fade_notes.clone());
    tools.fade_in |= a.fade_in;
    tools.fade_out |= a.fade_out;
    override_with(&mut tools.quantize, a.quantize.clone());
    if let Some(approach) = a.approach {
        tools.approach = approach;
    }
}

/// Overrides the tuning anchors, snap scale, tempo and key of `m` with the flags given.
fn override_context(m: &mut MacroSettings, a: &RenderArgs) -> Result<(), CliError> {
    override_with(&mut m.tuning_anchor, a.tuning_anchor);
    override_with(&mut m.document_tuning_anchor, a.doc_tuning_anchor);
    // clap rejects `--snap-scale` with `--snap-to-key`, and `--tempo` with `--given-timeline`.
    if let Some(pcs) = &a.snap_scale {
        let classes = ScaleClasses::new(pcs.iter().copied().map(PitchClass::wrapping).collect())
            .ok_or_else(|| CliError::usage("--snap-scale: no pitch classes"))?;
        m.snap_scale = Some(SnapScale::Classes(classes));
    } else if a.snap_to_key {
        m.snap_scale = Some(SnapScale::Auto);
    }
    if m.snap_scale.is_some() && m.tools.pitch_correction.is_none() {
        m.tools.pitch_correction = Some(0.0);
    }
    if let Some(t) = a.tempo {
        m.tempo = Some(TempoSpec::Grid(t));
    } else if let Some(path) = &a.given_timeline {
        m.tempo = Some(TempoSpec::Map(given_timeline_flag(path)?));
    }
    override_with(&mut m.key, a.key);
    Ok(())
}

/// The arguments of `notebend render in.wav -o out.wav` plus `extra`.
#[cfg(test)]
fn parse_render<S: AsRef<str>>(extra: &[S]) -> Result<RenderArgs, clap::Error> {
    use super::args::{Cli, Cmd};
    let argv = ["notebend", "render", "in.wav", "-o", "out.wav"].into_iter().chain(extra.iter().map(AsRef::as_ref));
    let Cmd::Render(a) = <Cli as clap::Parser>::try_parse_from(argv)?.cmd else { unreachable!() };
    Ok(*a)
}

/// Edits and macros that `render` gets for test case `case` on a detection of `n_notes` notes.
#[cfg(test)]
pub(crate) fn case_request(
    case: &notebend_testkit::cases::Case,
    n_notes: usize,
) -> (crate::settings::Edits, MacroSettings) {
    let what = format!("{}/{}", case.input, case.case);
    let args = parse_render(&notebend_testkit::cases::case_args(case)).unwrap_or_else(|e| panic!("{what}: {e}"));
    let request = from_args(&args).unwrap_or_else(|e| panic!("{what}: {e}"));
    let edits = request.edits.resolve(n_notes).unwrap_or_else(|e| panic!("{what}: {e}"));
    (edits, request.macros)
}

/// Tempo map of the timeline file at `path`.
#[cfg(test)]
pub(crate) fn timeline_file(path: &Path) -> TempoMap {
    given_timeline_flag(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{from_args, parse_render};
    use crate::cli::args::RenderArgs;
    use crate::cli::edits::{parse_edits_file, parse_note_spec};
    use crate::pitch::PitchClass;
    use crate::settings::{Edits, NoteEdit, ScaleClasses, SnapScale, TempoGrid, TempoSpec, amplitude_from_db};
    use notebend_testkit::ScratchDir;

    #[test]
    fn context_flags_set_the_tempo_key_and_anchors() {
        let a = args(|a| {
            a.pitch_center = Some(100.0);
            a.tempo = Some("-0.1,0.5,3".parse().unwrap());
            a.doc_tuning_anchor = Some(5_999.994_628_906_25);
            a.key = Some("A#:minor".parse().unwrap());
        });
        let r = from_args(&a).unwrap();
        assert_eq!(r.macros.tempo, Some(TempoSpec::Grid(TempoGrid::new(-0.1, 0.5, 3).unwrap())));
        assert_eq!(r.macros.document_tuning_anchor, Some(5_999.994_628_906_25));
        assert_eq!(r.macros.key.map(|k| k.to_string()).as_deref(), Some("A# Minor"));
        let r = from_args(&args(|a| a.tempo = Some("0.25,0.5".parse().unwrap()))).unwrap();
        assert_eq!(r.macros.tempo, Some(TempoSpec::Grid(TempoGrid::new(0.25, 0.5, 2).unwrap())));
        assert!(!r.macros.tools.uses_tools(), "context alone enables no tool");
        let dir = ScratchDir::new("timeline");
        let p = dir.join("tl.json");
        std::fs::write(
            &p,
            r#"{"schema_version": 1, "anchors": [{"quarter": "0", "time": 0.2981563568115235},
                {"quarter": "1", "time": 0.8827731132507325}], "regions": [{"start": "0", "subdivision": "2"}]}"#,
        )
        .unwrap();
        let r = from_args(&args(|a| a.given_timeline = Some(p.clone()))).unwrap();
        let Some(TempoSpec::Map(m)) = r.macros.tempo else { panic!() };
        assert_eq!(m.anchors().len(), 2);
        assert_eq!(m.anchors()[1].time, 0.882_773_113_250_732_5);
        assert_eq!(m.subdivision(), 2);
        for bad in [
            r#"{"anchors": [{"quarter": "0", "time": 0}, {"quarter": "1", "time": 1}]}"#,
            r#"{"schema_version": 1, "anchors": [{"quarter": "1/0", "time": 0}, {"quarter": "1", "time": 1}]}"#,
            r#"{"schema_version": 1, "anchors": [{"quarter": "1", "time": 0}, {"quarter": "0", "time": 1}]}"#,
            r#"{"schema_version": 2, "anchors": []}"#,
        ] {
            std::fs::write(&p, bad).unwrap();
            assert!(from_args(&args(|a| a.given_timeline = Some(p.clone()))).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_preset_fills_what_the_flags_leave_open() {
        let request = |flags: &[&str]| from_args(&parse_render(flags).unwrap()).unwrap();
        for preset in ["robot", "machine", "trance"] {
            let preset_args = request(&["--preset", preset]);
            assert_eq!(preset_args.macros.tools.retune_mode, Some(crate::settings::RetuneMode::Classic));
            let modern = request(&["--preset", preset, "--retune-mode", "modern"]);
            assert_eq!(modern.macros.tools.retune_mode, Some(crate::settings::RetuneMode::Modern));
        }
        let robot = request(&["--preset", "robot"]);
        assert_eq!(robot.macros.tools.retune, Some(0.0));
        assert_eq!(robot.edits.file_all.modulation, Some(0.0));
        let gentle = request(&["--preset", "robot", "--retune", "30", "--modulation", "50"]);
        assert_eq!(gentle.macros.tools.retune, Some(30.0), "the flag over the preset");
        assert_eq!(gentle.edits.cli_all.modulation, Some(0.5), "above the preset's layer");
        assert_eq!(gentle.macros.tools.scatter, robot.macros.tools.scatter, "the rest as the preset has it");
        assert!(parse_render(&["--preset", "opera"]).is_err());
    }

    #[test]
    fn every_tool_flag_sets_its_setting() {
        use crate::settings::{MacroSettings, ToolSettings};
        let flags = "--pitch-center 10 --pitch-drift 20 --leveling-loud 30 --leveling-quiet 40 --quantize 1/8T:50 \
            --attack-speed -60 --attack-notes 1,2 --fade-out --fade-notes 3 --sibilant -70 --tuning-anchor 6010 \
            --snap-scale 0,14 --de-ess 80 --de-ess-above 6000 --contour -100 \
            --formant-follow -50 --pitch-transition 0 --vibrato 30:6 \
            --arpeggio 1/8:down --harmony -3,5:40 --double 30 --bloom 80 \
            --voice-size 14.5 --vowel-guard --retune 25 --preserve-vibrato 75 --humanize 65 --flex-tune 30 \
            --retune-confidence 90 --retune-mode modern --approach correct \
            --scatter 2:40 --sub 60:2 --wobble 300:2 --gate 1/8:60:40 --ring 1.5:70 --freeze 0.4";
        let tools = ToolSettings {
            pitch_correction: Some(10.0),
            drift_correction: Some(20.0),
            leveling_loud: Some(30.0),
            leveling_quiet: Some(40.0),
            quantize: Some("1/8T:50".parse().unwrap()),
            attack_speed: Some(-60.0),
            attack_notes: Some(vec![1, 2]),
            fade_out: true,
            fade_notes: Some(vec![3]),
            sibilant_level: Some(-70.0),
            de_ess: Some(80.0),
            de_ess_above: Some(6000.0),
            contour: Some("-100".parse().unwrap()),
            formant_follow: Some(-50.0),
            pitch_transition: Some(0.0),
            vibrato: Some("30:6".parse().unwrap()),
            arpeggio: Some("1/8:down".parse().unwrap()),
            harmony: Some("-3,5:40".parse().unwrap()),
            double: Some(30.0),
            bloom: Some(80.0),
            voice_size: Some(14.5),
            vowel_guard: true,
            retune: Some(25.0),
            retune_mode: Some(crate::settings::RetuneMode::Modern),
            preserve_vibrato: Some(75.0),
            humanize: Some(65.0),
            flex_tune: Some(30.0),
            retune_confidence: Some(90.0),
            approach: crate::settings::ApproachMode::Correct,
            scatter: Some("2:40".parse().unwrap()),
            sub: Some("60:2".parse().unwrap()),
            wobble: Some("300:2".parse().unwrap()),
            gate: Some("1/8:60:40".parse().unwrap()),
            ring: Some("1.5:70".parse().unwrap()),
            freeze: Some(0.4),
            ..ToolSettings::default()
        };
        let classes = ScaleClasses::new([0, 2].map(PitchClass::wrapping).to_vec()).unwrap();
        let want = MacroSettings {
            tools,
            snap_scale: Some(SnapScale::Classes(classes)),
            tuning_anchor: Some(6010.0),
            ..MacroSettings::default()
        };
        let macros = |flags: &str| {
            let flags: Vec<&str> = flags.split_whitespace().collect();
            from_args(&parse_render(&flags).unwrap()).unwrap().macros
        };
        assert_eq!(macros(flags), want);
        // A snap scale alone switches pitch correction on, at 0 %.
        let snap_only = ToolSettings { pitch_correction: Some(0.0), ..ToolSettings::default() };
        let want = MacroSettings { tools: snap_only, snap_scale: Some(SnapScale::Auto), ..MacroSettings::default() };
        assert_eq!(macros("--snap-to-key"), want);
        let fade_in = ToolSettings { fade_in: true, ..ToolSettings::default() };
        assert_eq!(macros("--fade-in").tools, fade_in);
    }

    #[test]
    fn flags_that_give_the_same_setting_conflict() {
        for extra in
            [&["--tempo", "0,0.5", "--given-timeline", "tl.json"][..], &["--snap-to-key", "--snap-scale", "0,2"]]
        {
            let e = parse_render(extra).map(|_| ()).unwrap_err();
            assert_eq!(e.kind(), clap::error::ErrorKind::ArgumentConflict, "{extra:?}");
        }
    }

    /// The arguments of `notebend render in.wav -o out.wav`, changed by `f`.
    fn args(f: impl FnOnce(&mut RenderArgs)) -> RenderArgs {
        let mut a = parse_render::<&str>(&[]).unwrap();
        f(&mut a);
        a
    }

    #[test]
    fn note_edit_flags_convert_their_units_and_note_specs_override_them() {
        let a = args(|a| {
            a.pitch = Some(3.0);
            a.modulation = Some(50.0);
            a.amplitude = Some(-6.0);
        });
        let r = from_args(&a).unwrap();
        match r.edits.resolve(5).unwrap() {
            Edits::All(e) => {
                assert_eq!(e.pitch_cents, 300.0);
                assert_eq!(e.modulation, 0.5);
                assert_eq!(e.drift, 1.0);
                assert_eq!(e.amplitude, amplitude_from_db(-6.0));
            }
            other @ Edits::PerNote(_) => panic!("{other:?}"),
        }
        let a = args(|a| {
            a.pitch = Some(1.0);
            a.notes = vec!["2:pitch=-2,formant=-100".into(), "4:drift=0".into()];
        });
        let r = from_args(&a).unwrap();
        let Edits::PerNote(v) = r.edits.resolve(5).unwrap() else { panic!() };
        assert_eq!(v[0], Some(NoteEdit { pitch_cents: 100.0, ..NoteEdit::default() }));
        assert_eq!(v[2], Some(NoteEdit { pitch_cents: -200.0, formant_cents: -100.0, ..NoteEdit::default() }));
        assert_eq!(v[4], Some(NoteEdit { pitch_cents: 100.0, drift: 0.0, ..NoteEdit::default() }));
        assert!(r.edits.resolve(3).is_err(), "note index out of range");
        assert!(parse_note_spec("x:pitch=1").is_err());
        assert!(parse_note_spec("1:bogus=1").is_err());
    }

    #[test]
    fn edits_file_notes_apply_in_key_order() {
        let dir = ScratchDir::new("edits-keys");
        let p = dir.join("e.json");
        std::fs::write(
            &p,
            r#"{"schema_version": 1,
                "notes": {"2": {"pitch_cents": 2}, "10": {"drift": 0}, "02": {"pitch_cents": 1, "formant_cents": 5}}}"#,
        )
        .unwrap();
        let r = from_args(&args(|a| a.edits = Some(p.clone()))).unwrap();
        let keys: Vec<usize> = r.edits.file_notes.iter().map(|(i, _)| *i).collect();
        assert_eq!(keys, [2, 10, 2]);
        let Edits::PerNote(v) = r.edits.resolve(11).unwrap() else { panic!() };
        assert_eq!(v[2], Some(NoteEdit { pitch_cents: 2.0, formant_cents: 5.0, ..NoteEdit::default() }));
    }

    #[test]
    fn edits_files_are_checked_and_flags_override_them() {
        let f = parse_edits_file(
            r#"{"schema_version": 1, "all": {"pitch_cents": 300},
            "notes": {"1": {"formant_cents": -250.0}},
            "macros": {"pitch_center": 100, "drift": 0, "snap_scale": "auto", "quantize": ["1/16", 50.70922]}}"#,
        )
        .unwrap();
        assert_eq!(f.all.unwrap().pitch_cents, Some(300.0));
        assert!(parse_edits_file(r#"{"schema_version": 2}"#).is_err());
        assert!(parse_edits_file(r#"{"all": {}}"#).is_err());
        assert!(
            parse_edits_file(r#"{"schema_version": 1, "all": {"pitch": 3}}"#).is_err(),
            "unknown fields are rejected"
        );
        let dir = ScratchDir::new("edits");
        let p = dir.join("e.json");
        std::fs::write(
            &p,
            r#"{"schema_version": 1, "all": {"pitch_cents": 300, "modulation": 0.5},
            "macros": {"pitch_center": 100, "snap_scale": [0, 2, 4]}}"#,
        )
        .unwrap();
        let a = args(|a| {
            a.edits = Some(p.clone());
            a.modulation = Some(25.0);
            a.drift = Some(0.0);
        });
        let r = from_args(&a).unwrap();
        let Edits::All(e) = r.edits.resolve(2).unwrap() else { panic!() };
        assert_eq!((e.pitch_cents, e.modulation, e.drift), (300.0, 0.25, 0.0));
        assert_eq!(r.macros.tools.pitch_correction, Some(100.0));
        let classes = ScaleClasses::new([0, 2, 4].map(PitchClass::wrapping).to_vec()).unwrap();
        assert_eq!(r.macros.snap_scale, Some(SnapScale::Classes(classes)));
    }
}
