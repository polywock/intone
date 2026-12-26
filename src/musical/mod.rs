//! Musical context of a detection: tuning, tempo map and key ([`MusicalContext`]).
//!
//! Works only on the notes and curves that [`crate::analysis`] produced.

pub(crate) mod key;
mod peaks;
pub(crate) mod pitch;
pub(crate) mod tempo;
pub(crate) mod tuning;

use crate::analysis::Detection;
use crate::error::Result;
use serde::{Deserialize, Serialize};
use tempo::TempoMap;

pub use key::{Key, KeyMode, ParseKeyError};
pub use pitch::{ParsePitchClassError, PitchClass, PitchClassRangeError, note_cents, pitch_name};

/// The [tuning anchor](MusicalContext::tuning_anchor) of standard A = 440 Hz tuning.
const A440_TUNING_ANCHOR: f64 = 6000.0;

/// The musical context of a detection: its tuning, tempo map and key.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MusicalContext {
    /// Tuning anchor: absolute cents (MIDI × 100) of middle C; 6000 under A = 440 Hz.
    pub tuning_anchor: f64,
    /// Tempo map, or `None` without a usable beat.
    pub tempo: Option<TempoMap>,
    /// Key, or `None` if none fits.
    pub key: Option<Key>,
}

impl MusicalContext {
    /// How far the tuning is from A = 440 Hz, in cents.
    #[must_use]
    pub fn cents_from_a440(&self) -> f64 {
        self.tuning_anchor - A440_TUNING_ANCHOR
    }
}

/// Musical context of a detection: tuning, tempo, then key. A failed tempo leaves no tempo map;
/// it never fails the detection.
///
/// # Errors
///
/// [`Error::Invariant`](crate::Error::Invariant) on a broken internal invariant in key detection
/// (a bug).
pub fn analyze_context(det: &Detection) -> Result<MusicalContext> {
    context_with_tempo(det, tempo::detect_tempo(&det.notes, &det.engine))
}

/// Context of `det` with the outcome of its tempo detection.
fn context_with_tempo(det: &Detection, tempo: Result<Option<TempoMap>>) -> Result<MusicalContext> {
    let tuning_anchor = tuning::detect_tuning(&det.notes, &det.engine);
    let tempo = tempo.unwrap_or_default();
    let key = key::detect_key(&det.notes, &det.engine, tempo.as_ref(), tuning_anchor)?;
    Ok(MusicalContext { tuning_anchor, tempo, key })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::render::settings::{Edits, MacroSettings, Quantize, ToolSettings};

    /// A failed tempo leaves the rest of the context intact; a render needing a tempo still fails.
    #[test]
    fn note_detection_survives_a_failed_tempo_analysis() {
        let (det, detected) = crate::testutil::pipeline("arabella");
        assert!(detected.tempo.is_some(), "arabella has a tempo");
        let ctx = context_with_tempo(det, Err(Error::invariant("an injected tempo failure"))).unwrap();
        assert_eq!((ctx.tuning_anchor, ctx.tempo.as_ref()), (detected.tuning_anchor, None));
        assert_eq!(ctx.key, key::detect_key(&det.notes, &det.engine, None, ctx.tuning_anchor).unwrap());

        let doc = crate::notes_doc::notes_document(det, &ctx, "", "arabella", None);
        let doc = serde_json::to_value(doc).unwrap();
        assert_eq!(doc["n_notes"], det.notes.len());
        assert!(doc["context"]["tempo"].is_null() && doc["context"]["tempo_bpm"].is_null(), "{}", doc["context"]);

        let quantize = Quantize { grid: "1/16".parse().unwrap(), strength: 100.0 };
        let tools = ToolSettings { quantize: Some(quantize), ..ToolSettings::default() };
        let settings = MacroSettings { tools, ..MacroSettings::default() };
        let err = crate::render(det, &Edits::default(), &settings, Some(&ctx), crate::EXPORT_RATE).unwrap_err();
        assert!(matches!(&err, Error::Input(m) if m == "quantize: no tempo was given or detected"), "{err}");
    }
}
