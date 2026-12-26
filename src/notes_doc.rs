//! The notes JSON document (`notes --json`, `notes.json` per cache entry). Its keys and values
//! are a published format: change them only with [`NOTES_SCHEMA_VERSION`]. `null`, never a
//! placeholder, marks a missing value.

use crate::analysis::{Detection, Note, PostInfo, Sibilance};
use crate::musical::MusicalContext;
use crate::musical::pitch::pitch_name;
use crate::musical::tempo::TempoMap;
use crate::timbre::{Timbre, measure_notes};
use serde::Serialize;

/// The document layout version, its `schema_version`.
pub const NOTES_SCHEMA_VERSION: u32 = 4;

/// The notes of one input, with its musical context.
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
pub struct NotesDocument {
    /// [`NOTES_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// The input as the caller named it.
    pub source: String,
    /// The input file's SHA-256, as hex.
    pub audio_sha256: String,
    /// Sample rate in Hz.
    pub sr: u32,
    /// Length in sample frames (the `n_samples` key).
    #[serde(rename = "n_samples")]
    pub frames: usize,
    /// Length in seconds.
    pub duration_s: f64,
    /// Notes detected, even when the document lists only some of them.
    pub n_notes: usize,
    /// Tuning, tempo and key; the tempo fields are `null` when no tempo is found.
    pub context: ContextDoc,
    /// The notes, in time order.
    pub notes: Vec<NoteDoc>,
}

/// Tuning, tempo and key of the input.
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
pub struct ContextDoc {
    /// [Tuning anchor](MusicalContext::tuning_anchor), in cents of middle C.
    pub tuning_anchor: f64,
    /// The tuning's distance from A 440 Hz, in cents.
    pub tuning_cents_from_a440: f64,
    /// The tempo, if one was found.
    pub tempo_bpm: Option<f64>,
    /// The key, if one was found.
    pub key: Option<String>,
    /// The tempo map, if one was found.
    pub tempo: Option<TempoDoc>,
}

/// Tempo map; quarter positions are `"n/d"` fractions.
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
pub struct TempoDoc {
    /// `(quarter, time in seconds)`.
    pub anchors: Vec<(String, f64)>,
    /// `(start quarter, subdivision)`.
    pub regions: Vec<(String, String)>,
    /// `(position, numerator, denominator)`.
    pub meter: Vec<(String, i32, i32)>,
}

impl TempoDoc {
    fn new(t: &TempoMap) -> TempoDoc {
        TempoDoc {
            anchors: t.anchors.iter().map(|a| (a.quarter.to_string(), a.time)).collect(),
            regions: t.regions.iter().map(|r| (r.start.to_string(), r.subdivision.to_string())).collect(),
            meter: t
                .meter
                .iter()
                .map(|m| (m.position.to_string(), m.signature.numerator(), m.signature.denominator()))
                .collect(),
        }
    }
}

/// One note. Positions and lengths are in input samples.
#[derive(Clone, Debug, Serialize)]
#[non_exhaustive]
pub struct NoteDoc {
    /// The note's index among all notes.
    pub index: usize,
    /// First sample.
    pub start: i64,
    /// Length in samples (the `count` key).
    #[serde(rename = "count")]
    pub len: i64,
    /// Start in seconds.
    pub start_s: f64,
    /// Length in seconds.
    pub duration_s: f64,
    /// A silence between sung notes; has no pitch.
    pub silent: bool,
    /// Pitch in cents above MIDI note 0. `midi`, `note` and `cents_offset` are `None` exactly when
    /// this is.
    pub pitch_cents: Option<f64>,
    /// The pitch as a fractional MIDI note number.
    pub midi: Option<f64>,
    /// The nearest note name.
    pub note: Option<String>,
    /// The pitch's offset from [`note`](Self::note), in cents.
    pub cents_offset: Option<f64>,
    /// Quick pitch estimate used in segmentation, in cents.
    pub quick_pitch_cents: Option<f64>,
    /// Rhythmic anchor, as a sample offset from the start.
    pub anchor: i64,
    /// Release, as a sample offset from the start.
    pub release: i64,
    /// Where the pitch starts to matter, as a sample offset from the start.
    pub pitch_relevance: i64,
    /// Where the voice starts, as a sample offset from the start; sung notes only.
    pub voice_onset: Option<i64>,
    /// Where the pitch arrives within 50 cents of the note, as a sample offset from the start;
    /// none if it never settles, and never before the voice onset.
    pub arrival: Option<i64>,
    /// The attack, if any.
    pub attack: Option<AttackDoc>,
    /// Formants of the voiced part, if measurable.
    pub formants: Option<FormantsDoc>,
    /// The note's sibilant parts.
    pub sibilant: SibilantDoc,
    /// The later part of a note split between two pitches.
    pub split_from_pitch: bool,
    /// The later part of a note split at a breath.
    pub split_from_breath: bool,
}

/// A note's attack, in samples.
#[derive(Clone, Copy, Debug, Serialize)]
#[non_exhaustive]
pub struct AttackDoc {
    /// First sample of the attack.
    pub start: i64,
    /// Length in samples (the `count` key).
    #[serde(rename = "count")]
    pub len: i64,
    /// The attack's moment.
    pub position: i64,
}

/// Three lowest formants of the voiced part, in whole Hz. Median over up to 24 frames of 40 ms
/// (LPC resonances below 5.5 kHz, frames within 12 dB of the loudest).
#[derive(Clone, Copy, Debug, Serialize)]
#[non_exhaustive]
pub struct FormantsDoc {
    /// First formant (low for close vowels, high for open ones).
    pub f1_hz: f64,
    /// Second formant (low for back vowels, high for front ones).
    pub f2_hz: f64,
    /// The third formant.
    pub f3_hz: f64,
}

/// Sibilant head and tail as sample offsets from the note start, with each part's spectral
/// centroid: the power-weighted mean frequency over 500 Hz to 11 kHz (or Nyquist), in whole Hz;
/// none for a part under 5 ms or below -80 dBFS.
#[derive(Clone, Copy, Debug, Serialize)]
#[non_exhaustive]
pub struct SibilantDoc {
    /// End of the sibilant head, if any (never for a wholly sibilant note).
    pub start_sibilant_end: Option<i64>,
    /// Start of the sibilant tail, if any (never for a wholly sibilant note).
    pub end_sibilant_start: Option<i64>,
    /// Head end that a render suggests, if any.
    pub suggested_start_sibilant_end: Option<i64>,
    /// The whole note is a sibilant.
    pub wholly_sibilant: bool,
    /// Sibilants were kept ([`PostInfo::sibilants_kept`](crate::PostInfo::sibilants_kept)).
    #[serde(rename = "has_sibilant_item")]
    pub sibilants_kept: bool,
    /// Head centroid (Hz), if any.
    pub start_sibilant_centroid_hz: Option<f64>,
    /// Tail centroid (Hz), if any.
    pub end_sibilant_centroid_hz: Option<f64>,
    /// Wholly sibilant centroid (Hz), if any.
    pub wholly_sibilant_centroid_hz: Option<f64>,
}

impl NoteDoc {
    fn new(index: usize, n: &Note, sr: f64, timbre: Timbre) -> NoteDoc {
        let (note, cents_offset) = n.pitch_center.and_then(pitch_name).unzip();
        NoteDoc {
            index,
            start: n.start,
            len: n.len,
            start_s: n.start as f64 / sr,
            duration_s: n.len as f64 / sr,
            silent: n.silent,
            pitch_cents: n.pitch_center,
            midi: n.pitch_center.map(|c| c / 100.0),
            note,
            cents_offset,
            quick_pitch_cents: n.quick_pitch_center,
            anchor: n.anchor,
            release: n.release,
            pitch_relevance: n.pitch_onset,
            voice_onset: n.approach.map(|a| a.voice_onset),
            arrival: n.approach.and_then(|a| a.arrival),
            attack: n.attack.map(|a| AttackDoc { start: a.start, len: a.len, position: a.position }),
            formants: timbre.formants.map(|[f1_hz, f2_hz, f3_hz]| FormantsDoc { f1_hz, f2_hz, f3_hz }),
            sibilant: SibilantDoc::new(&n.post, &timbre),
            split_from_pitch: n.split.at_pitch,
            split_from_breath: n.split.at_breath,
        }
    }
}

impl SibilantDoc {
    fn new(post: &PostInfo, timbre: &Timbre) -> SibilantDoc {
        SibilantDoc {
            start_sibilant_end: post.sibilance.head_end(),
            end_sibilant_start: post.sibilance.tail_start(),
            suggested_start_sibilant_end: post.suggested_head_end,
            wholly_sibilant: post.sibilance == Sibilance::Whole,
            sibilants_kept: post.sibilants_kept,
            start_sibilant_centroid_hz: timbre.head_centroid,
            end_sibilant_centroid_hz: timbre.tail_centroid,
            wholly_sibilant_centroid_hz: timbre.whole_centroid,
        }
    }
}

impl ContextDoc {
    fn new(c: &MusicalContext) -> ContextDoc {
        ContextDoc {
            tuning_anchor: c.tuning_anchor,
            tuning_cents_from_a440: c.cents_from_a440(),
            tempo_bpm: c.tempo.as_ref().map(super::musical::tempo::map::TempoMap::bpm),
            key: c.key.as_ref().map(ToString::to_string),
            tempo: c.tempo.as_ref().map(TempoDoc::new),
        }
    }
}

/// The document for `det`: every note, or only note `only`. `audio_sha256` is hex
/// ([`CacheKey::audio_sha256`]); `source` names the input.
///
/// [`CacheKey::audio_sha256`]: crate::cache::CacheKey::audio_sha256
#[must_use]
pub fn notes_document(
    det: &Detection,
    context: &MusicalContext,
    audio_sha256: &str,
    source: &str,
    only: Option<usize>,
) -> NotesDocument {
    let sr = f64::from(det.audio.sr);
    let listed: Vec<(usize, &Note)> =
        det.notes.iter().enumerate().filter(|(i, _)| only.is_none_or(|k| k == *i)).collect();
    let timbres = measure_notes(&det.audio, &listed.iter().map(|&(_, n)| n).collect::<Vec<_>>());
    NotesDocument {
        schema_version: NOTES_SCHEMA_VERSION,
        source: source.to_string(),
        audio_sha256: audio_sha256.to_string(),
        sr: det.audio.sr,
        frames: det.audio.frames(),
        duration_s: det.audio.frames() as f64 / sr,
        n_notes: det.notes.len(),
        context: ContextDoc::new(context),
        notes: listed.iter().zip(timbres).map(|(&(i, n), timbre)| NoteDoc::new(i, n, sr, timbre)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::{Note, PostInfo, Sibilance, Split};
    use crate::timbre::Timbre;
    use serde_json::{Value, json};

    /// A 10-sample note with the given pitch and sibilance, as a document note.
    fn doc_note(pitch: Option<f64>, sibilance: Sibilance, suggested_head_end: Option<i64>) -> Value {
        doc_note_with(pitch, sibilance, suggested_head_end, Timbre::default())
    }

    fn doc_note_with(
        pitch: Option<f64>,
        sibilance: Sibilance,
        suggested_head_end: Option<i64>,
        timbre: Timbre,
    ) -> Value {
        let n = Note {
            start: 0,
            len: 10,
            separation: None,
            silent: pitch.is_none(),
            pitch_center: pitch,
            quick_pitch_center: pitch,
            anchor: 0,
            release: 10,
            pitch_onset: 0,
            attack: None,
            approach: None,
            split: Split::default(),
            post: PostInfo { sibilance, sibilants_kept: false, suggested_head_end },
        };
        serde_json::to_value(super::NoteDoc::new(0, &n, 44100.0, timbre)).unwrap()
    }

    #[test]
    fn a_note_without_a_pitch_has_null_pitch_fields() {
        let pitch_fields = |pitch| {
            let v = doc_note(pitch, Sibilance::None, None);
            Value::from(
                ["pitch_cents", "midi", "note", "cents_offset", "quick_pitch_cents"].map(|k| v[k].clone()).to_vec(),
            )
        };
        assert_eq!(pitch_fields(None), json!([null, null, null, null, null]));
        assert_eq!(pitch_fields(Some(f64::NAN)), json!([null, null, null, null, null]));
        assert_eq!(pitch_fields(Some(6950.0)), json!([6950.0, 69.5, "A#4", -50.0, 6950.0]));
    }

    #[test]
    fn missing_sibilant_edges_are_null() {
        let sibilant = |sibilance, suggested| doc_note(Some(6000.0), sibilance, suggested)["sibilant"].clone();
        let keys = |v: &Value| {
            ["start_sibilant_end", "end_sibilant_start", "suggested_start_sibilant_end", "wholly_sibilant"]
                .map(|k| v[k].clone())
                .to_vec()
        };
        let cases = [
            (Sibilance::None, None, json!([null, null, null, false])),
            (Sibilance::Whole, None, json!([null, null, null, true])),
            (Sibilance::edges(Some(4), None), Some(4), json!([4, null, 4, false])),
            (Sibilance::edges(None, Some(7)), None, json!([null, 7, null, false])),
            (Sibilance::edges(Some(3), Some(8)), Some(3), json!([3, 8, 3, false])),
        ];
        for (sibilance, suggested, want) in cases {
            assert_eq!(Value::from(keys(&sibilant(sibilance, suggested))), want, "{sibilance:?}");
        }
    }

    /// Each centroid is `null` alone; the formants are `null` as a whole.
    #[test]
    fn the_timbre_that_is_missing_is_null() {
        let timbre_keys = |timbre| {
            let v = doc_note_with(Some(6000.0), Sibilance::edges(Some(3), Some(8)), Some(3), timbre);
            let centroids = ["start_sibilant_centroid_hz", "end_sibilant_centroid_hz", "wholly_sibilant_centroid_hz"];
            (v["formants"].clone(), Value::from(centroids.map(|k| v["sibilant"][k].clone()).to_vec()))
        };
        assert_eq!(timbre_keys(Timbre::default()), (Value::Null, json!([null, null, null])));
        let measured = Timbre {
            formants: Some([310.0, 870.0, 2240.0]),
            head_centroid: Some(6400.0),
            tail_centroid: None,
            whole_centroid: None,
        };
        assert_eq!(
            timbre_keys(measured),
            (json!({"f1_hz": 310.0, "f2_hz": 870.0, "f3_hz": 2240.0}), json!([6400.0, null, null]))
        );
        let whole = Timbre { whole_centroid: Some(5200.0), ..Timbre::default() };
        assert_eq!(timbre_keys(whole), (Value::Null, json!([null, null, 5200.0])));
    }
}
