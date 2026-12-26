//! Major and minor keys ([`Key`], [`KeyMode`]), named, parsed and detected from notes (`detect`).

mod detect;

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

use super::pitch::PitchClass;

pub(crate) use detect::detect_key;

/// The mode of a [`Key`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum KeyMode {
    /// A major key.
    Major,
    /// A (natural) minor key.
    Minor,
}

impl fmt::Display for KeyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            KeyMode::Major => "Major",
            KeyMode::Minor => "Minor",
        })
    }
}

/// A major or minor key. Parses from `TONIC[:MODE]` (mode defaults to major), ignoring case and
/// spaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Key {
    /// The tonic.
    pub tonic: PitchClass,
    /// Major or minor.
    pub mode: KeyMode,
}

impl fmt::Display for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.tonic, self.mode)
    }
}

/// Why a `TONIC[:MODE]` key spec was rejected.
#[derive(Clone, Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseKeyError {
    /// The tonic is not a note name.
    #[error("bad tonic {0:?}")]
    Tonic(String),
    /// The mode is not major or minor.
    #[error("bad mode {0:?}")]
    Mode(String),
}

impl FromStr for Key {
    type Err = ParseKeyError;
    fn from_str(s: &str) -> std::result::Result<Key, ParseKeyError> {
        let (t, m) = s.split_once(':').unwrap_or((s, "major"));
        let tonic = t.trim().parse().map_err(|_| ParseKeyError::Tonic(t.to_string()))?;
        let mode = match m.trim().to_ascii_lowercase().as_str() {
            "major" | "maj" => KeyMode::Major,
            "minor" | "min" => KeyMode::Minor,
            o => return Err(ParseKeyError::Mode(o.to_string())),
        };
        Ok(Key { tonic, mode })
    }
}

/// Semitones above the tonic of the seven degrees of a major scale.
pub(super) const MAJOR_STEPS: [u8; 7] = [0, 2, 4, 5, 7, 9, 11];
/// Semitones above the tonic of the seven degrees of a natural minor scale.
const MINOR_STEPS: [u8; 7] = [0, 2, 3, 5, 7, 8, 10];

impl Key {
    /// The seven pitch classes of the key's scale, from the tonic up.
    #[must_use]
    pub fn scale(self) -> [PitchClass; 7] {
        let steps = match self.mode {
            KeyMode::Major => MAJOR_STEPS,
            KeyMode::Minor => MINOR_STEPS,
        };
        steps.map(|s| self.tonic.transposed(i64::from(s)))
    }

    pub(crate) fn scale_pitch_classes(self) -> Vec<PitchClass> {
        self.scale().to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_parse_from_tonic_and_mode_and_display_as_names() {
        let key = |s: &str| s.parse::<Key>();
        assert_eq!(key("a#:Minor"), Ok(Key { tonic: PitchClass::wrapping(10), mode: KeyMode::Minor }));
        assert_eq!(key(" D "), Ok(Key { tonic: PitchClass::wrapping(2), mode: KeyMode::Major }));
        assert_eq!(key("F:maj"), Ok(Key { tonic: PitchClass::wrapping(5), mode: KeyMode::Major }));
        assert_eq!(key("H:major"), Err(ParseKeyError::Tonic("H".into())));
        assert_eq!(key("A:dorian"), Err(ParseKeyError::Mode("dorian".into())));
        assert_eq!(key("H:major").unwrap_err().to_string(), "bad tonic \"H\"");
        assert_eq!(Key { tonic: PitchClass::wrapping(10), mode: KeyMode::Major }.to_string(), "A# Major");
        assert_eq!(key("a#:minor").map(|k| k.to_string()).as_deref(), Ok("A# Minor"));
    }
}
