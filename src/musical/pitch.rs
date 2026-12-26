//! Pitch classes and note names.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// A pitch class: semitones above C, in `0..12`. Displays and parses as a note name (ignoring
/// case); serializes as the number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "u8", into = "u8")]
pub struct PitchClass(u8);

impl PitchClass {
    /// The pitch class `semitones` above C, wrapped into one octave.
    #[must_use]
    pub fn wrapping(semitones: i64) -> PitchClass {
        PitchClass(semitones.rem_euclid(12) as u8)
    }

    /// Semitones above C, in `0..12`.
    #[must_use]
    pub const fn semitones(self) -> u8 {
        self.0
    }

    /// The pitch class `semitones` above this one (below, when negative).
    pub(crate) fn transposed(self, semitones: i64) -> PitchClass {
        PitchClass::wrapping(i64::from(self.0) + semitones)
    }
}

/// The number is not a pitch class: it is 12 or more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0} semitones is not a pitch class (0 to 11)")]
pub struct PitchClassRangeError(u8);

impl TryFrom<u8> for PitchClass {
    type Error = PitchClassRangeError;
    fn try_from(semitones: u8) -> Result<PitchClass, PitchClassRangeError> {
        if semitones < 12 { Ok(PitchClass(semitones)) } else { Err(PitchClassRangeError(semitones)) }
    }
}

impl From<PitchClass> for u8 {
    fn from(pc: PitchClass) -> u8 {
        pc.0
    }
}

impl fmt::Display for PitchClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(NOTE_NAMES[usize::from(self.0)])
    }
}

/// The text is not a note name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("not a note name (C, C#, D, ... B)")]
pub struct ParsePitchClassError;

impl FromStr for PitchClass {
    type Err = ParsePitchClassError;
    fn from_str(name: &str) -> Result<PitchClass, ParsePitchClassError> {
        let i = NOTE_NAMES.iter().position(|n| n.eq_ignore_ascii_case(name)).ok_or(ParsePitchClassError)?;
        Ok(PitchClass(i as u8))
    }
}

/// The pitch (absolute cents, MIDI × 100) of a note name with its octave: `A3`, `C#4`, `Bb2`, `C-1`
/// (ignoring case; middle C is `C4`). `None` if `name` is not one.
#[must_use]
pub fn note_cents(name: &str) -> Option<f64> {
    let name = name.trim();
    let octave_at = name.find(|c: char| c.is_ascii_digit() || c == '-')?;
    let (class, octave) = name.split_at(octave_at);
    let octave: i64 = octave.parse().ok()?;
    let mut letters = class.chars();
    let letter: PitchClass = letters.next()?.to_string().parse().ok()?;
    let accidental = match letters.as_str() {
        "" => 0,
        "#" => 1,
        "b" | "B" => -1,
        _ => return None,
    };
    let semitones = (octave + 1).checked_mul(12)? + i64::from(letter.semitones()) + accidental;
    Some(semitones as f64 * 100.0)
}

/// Note name and octave nearest to `cents` (MIDI × 100), and the offset in cents; `None` if not
/// finite.
#[must_use]
pub fn pitch_name(cents: f64) -> Option<(String, f64)> {
    if !cents.is_finite() {
        return None;
    }
    let semis = (cents / 100.0).round();
    let off = cents - semis * 100.0;
    let n = semis as i64;
    Some((format!("{}{}", PitchClass::wrapping(n), n.div_euclid(12) - 1), off))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_names_with_octaves_are_pitches() {
        assert_eq!(note_cents("C4"), Some(6000.0));
        assert_eq!(note_cents("a3"), Some(5700.0));
        assert_eq!(note_cents("C#4"), Some(6100.0));
        assert_eq!(note_cents("Bb2"), Some(4600.0));
        assert_eq!(note_cents("Cb4"), Some(5900.0));
        assert_eq!(note_cents("C-1"), Some(0.0));
        for bad in ["", "H3", "C", "C##4", "4", "Cx4", "C4.5"] {
            assert_eq!(note_cents(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn pitch_name_gives_the_nearest_note_and_its_offset() {
        assert_eq!(pitch_name(6900.0), Some(("A4".to_string(), 0.0)));
        assert_eq!(pitch_name(5941.0), Some(("B3".to_string(), 41.0)));
        assert_eq!(pitch_name(6036.0), Some(("C4".to_string(), 36.0)));
        assert_eq!(pitch_name(-50.0).unwrap().0, "B-2");
        assert_eq!(pitch_name(f64::NAN), None);
        assert_eq!(pitch_name(f64::INFINITY), None);
    }

    #[test]
    fn pitch_classes_parse_and_display_as_note_names() {
        assert_eq!("a#".parse::<PitchClass>(), Ok(PitchClass::wrapping(10)));
        assert_eq!("H".parse::<PitchClass>(), Err(ParsePitchClassError));
        assert_eq!(PitchClass::wrapping(-1).to_string(), "B");
        assert!((0..12).all(|i| PitchClass::wrapping(i).to_string().parse() == Ok(PitchClass::wrapping(i))));
    }

    #[test]
    fn a_pitch_class_deserializes_only_from_0_to_11() {
        assert_eq!(serde_json::from_str::<PitchClass>("11").unwrap(), PitchClass::wrapping(11));
        assert_eq!(serde_json::to_string(&PitchClass::wrapping(7)).unwrap(), "7");
        assert!(serde_json::from_str::<PitchClass>("12").is_err());
        let err = serde_json::from_str::<PitchClass>("255").unwrap_err().to_string();
        assert!(err.starts_with("255 semitones is not a pitch class"), "{err}");
        assert_eq!(PitchClass::try_from(3), Ok(PitchClass::wrapping(3)));
        assert_eq!(PitchClass::try_from(12), Err(PitchClassRangeError(12)));
        let key = r#"{"tonic":15,"mode":"Major"}"#;
        assert!(serde_json::from_str::<crate::musical::Key>(key).is_err(), "a key with tonic 15");
        let stored = bincode::serialize(&PitchClass::wrapping(9)).unwrap();
        assert_eq!(stored, [9], "one byte in the cache");
        assert!(bincode::deserialize::<PitchClass>(&[12]).is_err());
    }
}
