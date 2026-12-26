//! Note edits: `--note N:key=value,...` specs and the edits file (`--edits`).

use super::CliError;
use super::layers::PartialEdit;
use super::timeline::{TimelineFile, TimelineSource, given_timeline};
use crate::settings::{MacroSettings, TempoSpec, ToolSettings, amplitude_from_db};
use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// The edits file version this build reads.
const EDITS_SCHEMA_VERSION: u32 = 1;

/// A per-note edit field, in command-line units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EditField {
    Pitch,
    Modulation,
    Drift,
    Formant,
    Amplitude,
    Start,
    End,
}

impl EditField {
    fn from_key(key: &str) -> Result<EditField, CliError> {
        Ok(match key {
            "pitch" => EditField::Pitch,
            "modulation" => EditField::Modulation,
            "drift" => EditField::Drift,
            "formant" => EditField::Formant,
            "amplitude" => EditField::Amplitude,
            "start" => EditField::Start,
            "end" => EditField::End,
            k => {
                return Err(CliError::usage(format!(
                    "unknown note-edit key {k:?} (pitch, modulation, drift, formant, amplitude, start, end)"
                )));
            }
        })
    }

    /// Sets the field from its command-line value: pitch in semitones, modulation and drift in
    /// percent, formant in cents, amplitude in dB, and how far the start and end move in seconds.
    pub(super) fn set_cli_value(self, p: &mut PartialEdit, v: f64) {
        match self {
            EditField::Pitch => p.pitch_cents = Some(v * 100.0),
            EditField::Modulation => p.modulation = Some(v / 100.0),
            EditField::Drift => p.drift = Some(v / 100.0),
            EditField::Formant => p.formant_cents = Some(v),
            EditField::Amplitude => p.amplitude = Some(amplitude_from_db(v)),
            EditField::Start => p.start_s = Some(v),
            EditField::End => p.end_s = Some(v),
        }
    }
}

/// Parses a `--note` spec, `N:key=value,...`.
pub(super) fn parse_note_spec(s: &str) -> Result<(usize, PartialEdit), CliError> {
    let bad = |what: String| CliError::usage(format!("--note {s:?}: {what}"));
    let (n, rest) = s.split_once(':').ok_or_else(|| bad("expected N:key=value,...".into()))?;
    let n: usize = n.trim().parse().map_err(|_| bad("bad note index".into()))?;
    let mut p = PartialEdit::default();
    for kv in rest.split(',').filter(|x| !x.trim().is_empty()) {
        let (k, v) = kv.split_once('=').ok_or_else(|| bad(format!("expected key=value, got {kv:?}")))?;
        let v: f64 = v.trim().parse().map_err(|_| bad(format!("bad number {v:?}")))?;
        EditField::from_key(k.trim())?.set_cli_value(&mut p, v);
    }
    Ok((n, p))
}

/// An edits file (`--edits`).
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EditsFile {
    #[expect(dead_code, reason = "checked by `parse_edits_file` before the file is deserialized")]
    schema_version: u32,
    #[serde(default)]
    pub(super) all: Option<PartialEdit>,
    /// Edits by note index; `"2"` and `"02"` both apply, the later one winning.
    #[serde(default, deserialize_with = "note_edits")]
    pub(super) notes: Vec<(usize, PartialEdit)>,
    #[serde(default, deserialize_with = "macros_object")]
    pub(super) macros: Option<MacroSettings>,
}

fn note_edits<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(usize, PartialEdit)>, D::Error> {
    let by_key = BTreeMap::<String, PartialEdit>::deserialize(d)?;
    let indexed = by_key.into_iter().map(|(key, edit)| match key.parse() {
        Ok(index) => Ok((index, edit)),
        Err(_) => Err(D::Error::custom(format!("note key {key:?} is not an index"))),
    });
    indexed.collect()
}

/// An edits file's `macros` object: [`ToolSettings`] keys, `snap_scale`, the tuning anchors, and at
/// most one of `tempo` and `given_timeline`. Unknown keys are rejected.
fn macros_object<'de, D: Deserializer<'de>>(d: D) -> Result<Option<MacroSettings>, D::Error> {
    // `flatten` cannot combine with `deny_unknown_fields`: take the other keys out first.
    fn take<T: DeserializeOwned, E: serde::de::Error>(map: &mut Map<String, Value>, key: &str) -> Result<Option<T>, E> {
        let Some(v) = map.remove(key) else { return Ok(None) };
        serde_json::from_value(v).map_err(|e| E::custom(format!("macros.{key}: {e}")))
    }
    let Some(mut map) = Option::<Map<String, Value>>::deserialize(d)? else { return Ok(None) };
    let snap_scale = take(&mut map, "snap_scale")?;
    let tuning_anchor = take(&mut map, "tuning_anchor")?;
    let document_tuning_anchor = take(&mut map, "document_tuning_anchor")?;
    let tempo = take(&mut map, "tempo")?;
    let timeline: Option<TimelineFile> = take(&mut map, "given_timeline")?;
    let tools = ToolSettings::deserialize(Value::Object(map)).map_err(|e| D::Error::custom(format!("macros: {e}")))?;
    let tempo = match (tempo, timeline) {
        (Some(_), Some(_)) => return Err(D::Error::custom("give either macros.tempo or macros.given_timeline")),
        (Some(grid), None) => Some(TempoSpec::Grid(grid)),
        (None, Some(f)) => {
            let map = given_timeline(&f, TimelineSource::EditsFile);
            Some(TempoSpec::Map(map.map_err(|e| D::Error::custom(format!("macros.given_timeline: {e}")))?))
        }
        (None, None) => None,
    };
    Ok(Some(MacroSettings { tools, snap_scale, tuning_anchor, document_tuning_anchor, tempo, key: None }))
}

/// Parses an edits file, checking its `schema_version` first.
pub(super) fn parse_edits_file(text: &str) -> Result<EditsFile, CliError> {
    let bad = |what: String| CliError::usage(format!("edits file: {what}"));
    let v: Value = serde_json::from_str(text).map_err(|e| bad(e.to_string()))?;
    match v.get("schema_version").and_then(Value::as_u64) {
        Some(x) if x == u64::from(EDITS_SCHEMA_VERSION) => {}
        Some(x) => return Err(bad(format!("schema_version {x} is not supported (expected {EDITS_SCHEMA_VERSION})"))),
        None => return Err(bad("missing schema_version".into())),
    }
    serde_json::from_value(v).map_err(|e| bad(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::error::ErrorCode;
    use crate::pitch::PitchClass;
    use crate::settings::{ScaleClasses, SnapScale};

    #[test]
    fn note_specs_parse_in_command_line_units_and_report_errors() {
        let (n, p) = parse_note_spec("3:pitch=2, formant=-100,").unwrap();
        assert_eq!(n, 3);
        assert_eq!(p, PartialEdit { pitch_cents: Some(200.0), formant_cents: Some(-100.0), ..Default::default() });
        let (_, p) = parse_note_spec("3:start=-0.12,end=0.3").unwrap();
        assert_eq!(p, PartialEdit { start_s: Some(-0.12), end_s: Some(0.3), ..Default::default() });
        for (spec, msg) in [
            ("3", "--note \"3\": expected N:key=value,..."),
            ("x:pitch=1", "--note \"x:pitch=1\": bad note index"),
            ("1:pitch", "--note \"1:pitch\": expected key=value, got \"pitch\""),
            ("1:pitch=a", "--note \"1:pitch=a\": bad number \"a\""),
            ("1:bogus=1", "unknown note-edit key \"bogus\" (pitch, modulation, drift, formant, amplitude, start, end)"),
        ] {
            let e = parse_note_spec(spec).unwrap_err();
            assert_eq!((e.code(), e.message()), (ErrorCode::UsageError, msg), "{spec}");
        }
    }

    #[test]
    fn macros_objects_parse_and_reject_bad_keys() {
        let macros =
            |m: &str| parse_edits_file(&format!(r#"{{"schema_version": 1, "macros": {m}}}"#)).map(|f| f.macros);
        let m = macros(
            r#"{"fade_in": true, "tuning_anchor": 6010, "document_tuning_anchor": 5990, "tempo": [0.5, 0.5, 3],
                "quantize": ["1/8T", 40]}"#,
        )
        .unwrap()
        .unwrap();
        assert!(m.tools.fade_in && !m.tools.fade_out);
        assert_eq!((m.tuning_anchor, m.document_tuning_anchor), (Some(6010.0), Some(5990.0)));
        assert_eq!(m.tempo, Some(TempoSpec::Grid(crate::settings::TempoGrid::new(0.5, 0.5, 3).unwrap())));
        assert_eq!(m.tools.quantize.map(|q| (q.grid.to_string(), q.strength)), Some(("1/8T".into(), 40.0)));
        let err = |m: &str| macros(m).unwrap_err().message().to_string();
        assert!(err(r#"{"bogus": 1}"#).starts_with("edits file: macros: unknown field `bogus`"));
        assert_eq!(
            err(r#"{"tempo": [0, 0.5], "given_timeline": {"anchors": []}}"#),
            "edits file: give either macros.tempo or macros.given_timeline"
        );
        assert_eq!(err(r#"{"tempo": [0]}"#), "edits file: macros.tempo: expected 2 or 3 numbers, got 1");
        assert!(err(r#"{"snap_scale": "Auto"}"#).starts_with("edits file: macros.snap_scale: invalid value"));
        assert_eq!(err(r#"{"snap_scale": []}"#), "edits file: macros.snap_scale: the list of pitch classes is empty");
        assert_eq!(
            macros(r#"{"snap_scale": [14]}"#).unwrap().unwrap().snap_scale,
            ScaleClasses::new(vec![PitchClass::wrapping(2)]).map(SnapScale::Classes)
        );
        assert!(err(r#"{"tempo": [0, 1e19]}"#).starts_with("edits file: macros.tempo: quarter length"));
        assert!(
            err(r#"{"quantize": ["1/1000000", 50]}"#).starts_with("edits file: macros: quantize grid \"1/1000000\"")
        );
    }

    #[test]
    fn an_empty_snap_scale_flag_is_a_usage_error() {
        use crate::cli::args::Cli;
        use clap::Parser;
        for empty in ["", ","] {
            let argv = ["notebend", "render", "in.wav", "-o", "out.wav", "--snap-scale", empty];
            let e = Cli::try_parse_from(argv).map(|_| ()).unwrap_err();
            assert_eq!(e.kind(), clap::error::ErrorKind::ValueValidation, "{empty:?}");
        }
    }
}
