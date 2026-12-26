//! The parts of a `notes --json` document the metrics use, with times in seconds.
//!
//! Lacking values are `null`, and a missing key is an error. Schema versions 2 and 3 are read
//! alike (3 adds fields no metric reads).

use serde::{Deserialize, Deserializer};
use serde_json::Value;

/// The `schema_version`s of the documents read.
const SCHEMA_VERSIONS: std::ops::RangeInclusive<u32> = 2..=4;

/// One detected note; times in seconds.
#[derive(Clone, Debug, PartialEq)]
#[expect(clippy::struct_excessive_bools, reason = "mirrors the independent flags of a note in the notes document")]
pub(crate) struct Note {
    pub(crate) start: f64,
    pub(crate) end: f64,
    pub(crate) silent: bool,
    /// Pitch centre, absolute cents (MIDI × 100).
    pub(crate) pitch: Option<f64>,
    pub(crate) wholly_sibilant: bool,
    /// End of the sibilant head, if any.
    pub(crate) head_end: Option<f64>,
    /// Start of the sibilant tail, if any.
    pub(crate) tail_start: Option<f64>,
    pub(crate) sibilant_kept: bool,
    /// Later part of a note split between two pitches.
    pub(crate) split_pitch: bool,
    /// Later part of a note split at a breath.
    pub(crate) split_breath: bool,
    pub(crate) anchor: f64,
}

impl Note {
    /// A sung note: it has a pitch and is not wholly a sibilant.
    pub(crate) fn is_voiced(&self) -> bool {
        !self.silent && self.pitch.is_some() && !self.wholly_sibilant
    }

    /// Where the voiced part starts: after the sibilant head, if any.
    pub(crate) fn voiced_start(&self) -> f64 {
        self.head_end.unwrap_or(self.start)
    }

    /// The note's sibilant spans: the whole note, or its head and tail.
    pub(crate) fn sibilant_spans(&self) -> Vec<(f64, f64)> {
        if self.wholly_sibilant {
            return vec![(self.start, self.end)];
        }
        let mut v = Vec::new();
        if let Some(h) = self.head_end {
            v.push((self.start, h));
        }
        if let Some(t) = self.tail_start {
            v.push((t, self.end));
        }
        v
    }

    /// The flags compared between two detections, by name.
    pub(crate) fn flags(&self) -> [(&'static str, bool); 7] {
        [
            ("silent", self.silent),
            ("wholly_sibilant", self.wholly_sibilant),
            ("sibilant_head", self.head_end.is_some()),
            ("sibilant_tail", self.tail_start.is_some()),
            ("sibilant_kept", self.sibilant_kept),
            ("split_from_pitch", self.split_pitch),
            ("split_from_breath", self.split_breath),
        ]
    }
}

/// Tuning, key and tempo.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Context {
    /// Absolute cents of middle C.
    pub(crate) tuning_anchor: f64,
    /// Tuning offset from A4 = 440 Hz, cents.
    pub(crate) tuning_a440: f64,
    /// Key, if found.
    pub(crate) key: Option<String>,
    /// Tempo, if found.
    pub(crate) tempo: Option<TempoMap>,
}

impl Context {
    /// The tempo map's anchors (none without a tempo).
    pub(crate) fn anchors(&self) -> &[(f64, f64)] {
        self.tempo.as_ref().map_or(&[], |t| &t.anchors)
    }
}

/// A detected tempo: its BPM and its map from quarter positions to time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TempoMap {
    pub(crate) bpm: f64,
    /// `(quarter position, seconds)`, in time order.
    pub(crate) anchors: Vec<(f64, f64)>,
}

impl TempoMap {
    /// Quarter position at time `t` (piecewise linear, extrapolated); needs two anchors.
    pub(crate) fn quarter_at(&self, t: f64) -> Option<f64> {
        let a = &self.anchors;
        if a.len() < 2 {
            return None;
        }
        let i = a.windows(2).position(|w| t < w[1].1).unwrap_or(a.len() - 2);
        let ((q0, t0), (q1, t1)) = (a[i], a[i + 1]);
        Some(q0 + (t - t0) * (q1 - q0) / (t1 - t0))
    }
}

/// `"n/d"` or `"n"` as a number.
pub(crate) fn parse_fraction(s: &str) -> Option<f64> {
    match s.split_once('/') {
        Some((n, d)) => Some(n.trim().parse::<f64>().ok()? / d.trim().parse::<f64>().ok()?),
        None => s.trim().parse().ok(),
    }
}

/// Notes document `v` without its top-level `keys`.
pub(crate) fn strip_keys(mut v: Value, keys: &[&str]) -> Value {
    if let Some(o) = v.as_object_mut() {
        for k in keys {
            o.remove(*k);
        }
    }
    v
}

/// A parsed notes document.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Detection {
    pub(crate) sr: f64,
    pub(crate) duration: f64,
    pub(crate) notes: Vec<Note>,
    pub(crate) context: Context,
}

/// A required key whose value may be `null` (serde alone would accept it missing).
fn nullable<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    Option::deserialize(d)
}

/// The version of any notes document.
#[derive(Deserialize)]
struct VersionDoc {
    schema_version: u32,
}

/// The keys read of a notes document; positions and lengths are in samples.
#[derive(Deserialize)]
struct NotesDoc {
    sr: f64,
    duration_s: f64,
    context: ContextDoc,
    notes: Vec<NoteDoc>,
}

#[derive(Deserialize)]
struct ContextDoc {
    tuning_anchor: f64,
    tuning_cents_from_a440: f64,
    #[serde(deserialize_with = "nullable")]
    tempo_bpm: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    key: Option<String>,
    #[serde(deserialize_with = "nullable")]
    tempo: Option<TempoDoc>,
}

#[derive(Deserialize)]
struct TempoDoc {
    /// `(quarter as "n/d", seconds)`.
    anchors: Vec<(String, f64)>,
}

#[derive(Deserialize)]
struct NoteDoc {
    start: f64,
    count: f64,
    silent: bool,
    #[serde(deserialize_with = "nullable")]
    pitch_cents: Option<f64>,
    /// Offset from the start.
    anchor: f64,
    sibilant: SibilantDoc,
    split_from_pitch: bool,
    split_from_breath: bool,
}

/// Offsets from the note's start.
#[derive(Deserialize)]
struct SibilantDoc {
    #[serde(deserialize_with = "nullable")]
    start_sibilant_end: Option<f64>,
    #[serde(deserialize_with = "nullable")]
    end_sibilant_start: Option<f64>,
    wholly_sibilant: bool,
    has_sibilant_item: bool,
}

impl ContextDoc {
    /// The tempo, whose two keys are `null` together.
    fn tempo(&self) -> Result<Option<TempoMap>, String> {
        let (bpm, map) = match (self.tempo_bpm, &self.tempo) {
            (Some(bpm), Some(map)) => (bpm, map),
            (None, None) => return Ok(None),
            _ => return Err("notes: `tempo_bpm` and `tempo` must be null together".into()),
        };
        let anchor = |(quarter, time): &(String, f64)| {
            let q = parse_fraction(quarter).ok_or_else(|| format!("notes: tempo anchor at {quarter:?} quarters"))?;
            Ok((q, *time))
        };
        Ok(Some(TempoMap { bpm, anchors: map.anchors.iter().map(anchor).collect::<Result<_, String>>()? }))
    }
}

impl Detection {
    /// Reads a `notes --json` document.
    pub(crate) fn parse(v: &Value) -> Result<Detection, String> {
        let unreadable = |e: serde_json::Error| format!("notes: {e}");
        let version = VersionDoc::deserialize(v).map_err(unreadable)?.schema_version;
        if !SCHEMA_VERSIONS.contains(&version) {
            let (oldest, newest) = SCHEMA_VERSIONS.into_inner();
            return Err(format!("notes: schema_version {version} (expected {oldest} to {newest})"));
        }
        let doc = NotesDoc::deserialize(v).map_err(unreadable)?;
        let sr = doc.sr;
        let notes = doc
            .notes
            .iter()
            .map(|n| {
                let start = n.start / sr;
                Note {
                    start,
                    end: start + n.count / sr,
                    silent: n.silent,
                    pitch: n.pitch_cents,
                    wholly_sibilant: n.sibilant.wholly_sibilant,
                    head_end: n.sibilant.start_sibilant_end.map(|h| start + h / sr),
                    tail_start: n.sibilant.end_sibilant_start.map(|t| start + t / sr),
                    sibilant_kept: n.sibilant.has_sibilant_item,
                    split_pitch: n.split_from_pitch,
                    split_breath: n.split_from_breath,
                    anchor: start + n.anchor / sr,
                }
            })
            .collect();
        let context = Context {
            tuning_anchor: doc.context.tuning_anchor,
            tuning_a440: doc.context.tuning_cents_from_a440,
            tempo: doc.context.tempo()?,
            key: doc.context.key,
        };
        Ok(Detection { sr, duration: doc.duration_s, notes, context })
    }

    /// The sung notes.
    pub(crate) fn voiced(&self) -> impl Iterator<Item = &Note> {
        self.notes.iter().filter(|n| n.is_voiced())
    }
}

/// Notes documents built by hand, for the tests of what reads them.
#[cfg(test)]
pub(crate) mod fixtures {
    use serde_json::{Value, json};

    /// A minimal notes document: `(start_s, len_s, pitch or None)` at 1 kHz.
    pub(crate) fn doc(notes: &[(f64, f64, Option<f64>)]) -> Value {
        let ns: Vec<Value> = notes
            .iter()
            .map(|&(s, l, p)| {
                json!({"start": s * 1000.0, "count": l * 1000.0, "silent": p.is_none(), "pitch_cents": p,
                       "anchor": 0, "sibilant": {"start_sibilant_end": null, "end_sibilant_start": null,
                       "wholly_sibilant": false, "has_sibilant_item": false},
                       "split_from_pitch": false, "split_from_breath": false})
            })
            .collect();
        json!({"schema_version": 2, "sr": 1000, "duration_s": 10.0, "notes": ns,
               "context": {"tuning_anchor": 6036.0, "tuning_cents_from_a440": 36.0, "tempo_bpm": 120.0, "key": "C Major",
                           "tempo": {"anchors": [["0", 0.5], ["1", 1.0], ["2", 1.5]]}}})
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::doc;
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_notes_and_tempo() {
        let mut v = doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(6000.0))]);
        v["notes"][1]["sibilant"]["start_sibilant_end"] = json!(100);
        let d = Detection::parse(&v).unwrap();
        assert_eq!(d.notes.len(), 2);
        assert!(!d.notes[0].is_voiced() && d.notes[1].is_voiced());
        assert_eq!(d.notes[1].head_end, Some(0.6));
        assert_eq!(d.notes[1].voiced_start(), 0.6);
        assert_eq!(d.notes[1].sibilant_spans(), vec![(0.5, 0.6)]);
        let tempo = d.context.tempo.unwrap();
        assert_eq!(tempo.bpm, 120.0);
        assert_eq!(tempo.quarter_at(0.25), Some(-0.5));
        assert_eq!(tempo.quarter_at(2.0), Some(3.0));
        assert_eq!(tempo.quarter_at(0.625), Some(0.25));
        assert_eq!(parse_fraction("17/4"), Some(4.25));
    }

    /// The error of reading [`doc`] with the value at JSON pointer `at` replaced by `with`, or
    /// removed.
    fn error_with(at: &str, with: Option<Value>) -> String {
        let mut v = doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(6000.0))]);
        let (parent, key) = at.rsplit_once('/').unwrap();
        let parent = v.pointer_mut(parent).unwrap().as_object_mut().unwrap();
        match with {
            Some(x) => parent.insert(key.to_string(), x),
            None => parent.remove(key),
        };
        Detection::parse(&v).expect_err(at)
    }

    #[test]
    fn a_key_that_is_missing_is_an_error_not_a_default() {
        for at in [
            "/schema_version",
            "/sr",
            "/context",
            "/context/tuning_anchor",
            "/context/tempo_bpm",
            "/context/key",
            "/context/tempo",
            "/notes/1/start",
            "/notes/1/silent",
            "/notes/1/pitch_cents",
            "/notes/1/anchor",
            "/notes/1/split_from_pitch",
            "/notes/1/split_from_breath",
            "/notes/1/sibilant",
            "/notes/1/sibilant/start_sibilant_end",
            "/notes/1/sibilant/end_sibilant_start",
            "/notes/1/sibilant/wholly_sibilant",
            "/notes/1/sibilant/has_sibilant_item",
        ] {
            let e = error_with(at, None);
            let key = at.rsplit_once('/').unwrap().1;
            assert!(e.starts_with("notes: ") && e.contains(&format!("`{key}`")), "{at}: {e}");
        }
    }

    #[test]
    fn only_a_schema_2_to_4_document_is_a_detection() {
        assert_eq!(error_with("/schema_version", Some(json!(1))), "notes: schema_version 1 (expected 2 to 4)");
        assert_eq!(error_with("/schema_version", Some(json!(5))), "notes: schema_version 5 (expected 2 to 4)");
        for version in [3, 4] {
            let mut newer = doc(&[(0.0, 0.5, None)]);
            newer["schema_version"] = json!(version);
            assert_eq!(Detection::parse(&newer), Detection::parse(&doc(&[(0.0, 0.5, None)])));
        }
        // A document with no tempo has `null` for both of the tempo's keys.
        assert!(error_with("/context", Some(Value::Null)).starts_with("notes: invalid type: null"));
        assert!(error_with("/context/tempo", Some(Value::Null)).contains("null together"));
        assert!(error_with("/context/tempo/anchors", Some(json!([["one", 0.5], ["2", 1.0]]))).contains("\"one\""));
        let mut v = doc(&[(0.0, 0.5, None)]);
        (v["context"]["tempo"], v["context"]["tempo_bpm"]) = (Value::Null, Value::Null);
        assert_eq!(Detection::parse(&v).unwrap().context.tempo, None);
    }
}
