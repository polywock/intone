//! Notes a detection produces, and the [`Detection`] bundling them with audio and curves.

use super::engine::{EngineResult, Separation};
use crate::audio::Audio;
use serde::{Deserialize, Serialize};

/// Unvoiced (sibilant) parts of a note, as sample offsets from its start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Sibilance {
    /// No sibilant part.
    #[default]
    None,
    /// Voiced note with a sibilant head and/or tail; at least one set. Either may lie at or past
    /// the end.
    Edges {
        /// End of the sibilant head, if any.
        head_end: Option<i64>,
        /// Start of the sibilant tail, if any.
        tail_start: Option<i64>,
    },
    /// The note has no voiced frame.
    Whole,
}

impl Sibilance {
    /// The edges found for a voiced note; a head ending at offset 0 is empty, so no head.
    pub(crate) fn edges(head_end: Option<i64>, tail_start: Option<i64>) -> Sibilance {
        match (head_end.filter(|&h| h != 0), tail_start) {
            (None, None) => Sibilance::None,
            (head_end, tail_start) => Sibilance::Edges { head_end, tail_start },
        }
    }

    /// End of the sibilant head, if there is one (never for [`Sibilance::Whole`]).
    #[must_use]
    pub fn head_end(self) -> Option<i64> {
        match self {
            Sibilance::Edges { head_end, .. } => head_end,
            Sibilance::None | Sibilance::Whole => None,
        }
    }

    /// Start of the sibilant tail, if there is one (never for [`Sibilance::Whole`]).
    #[must_use]
    pub fn tail_start(self) -> Option<i64> {
        match self {
            Sibilance::Edges { tail_start, .. } => tail_start,
            Sibilance::None | Sibilance::Whole => None,
        }
    }

    /// The sibilant tail's start, when it begins before a note `len` samples long ends.
    pub(crate) fn tail_start_within(self, len: i64) -> Option<i64> {
        self.tail_start().filter(|&t| t < len)
    }

    /// Whether the sibilant part spans a note `len` samples long: it is wholly sibilant, or its
    /// head reaches the end.
    pub(crate) fn covers(self, len: i64) -> bool {
        match self {
            Sibilance::Whole => true,
            // No head counts as a head ending at 0, so an empty note is covered.
            _ => self.head_end().unwrap_or(0) >= len,
        }
    }
}

/// A detected note: a span of samples with its pitch and timing points.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Note {
    /// First sample (signed: offsets can fall before the audio).
    pub start: i64,
    /// Length in samples.
    pub len: i64,
    /// Separation the note starts at; none for a leading note, silence or split part.
    pub(crate) separation: Option<Separation>,
    /// A gap between sung notes, with no pitch or quick pitch.
    pub silent: bool,
    /// Pitch in cents above MIDI note 0 (100 per semitone), never NaN; `None` for silences and
    /// unpitched notes.
    pub pitch_center: Option<f64>,
    /// Quick pitch used while segmenting, same unit; `None` for silences and later split parts.
    pub quick_pitch_center: Option<f64>,
    /// Rhythmic anchor, as a sample offset from `start`.
    pub anchor: i64,
    /// Release point, as a sample offset from `start` (its length when detected).
    pub release: i64,
    /// Where the pitch starts to matter, as a sample offset from `start`.
    pub pitch_onset: i64,
    /// Attack, when it starts at a separation or after a sibilant head.
    pub attack: Option<Attack>,
    /// Where the voice starts and the pitch arrives; sung notes only, set by post-processing.
    pub approach: Option<Approach>,
    /// How the note came out of splitting a longer one.
    pub split: Split,
    /// What post-processing found out about the note.
    pub post: PostInfo,
}

impl Note {
    /// The sample after the note's last: `start + len`.
    #[must_use]
    pub fn end(&self) -> i64 {
        self.start + self.len
    }
}

/// How a sung note is approached, as sample offsets from its start: the voice starts, then the
/// pitch may glide or scoop before it arrives at the note.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Approach {
    /// First sample of the first steadily voiced stretch (past any sibilant head).
    pub voice_onset: i64,
    /// Where the pitch settles within 50 cents of the note's pitch center; none if it never does.
    /// Never before the voice onset.
    pub arrival: Option<i64>,
}

/// What post-processing found out about a note.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PostInfo {
    /// The note's sibilant parts.
    pub sibilance: Sibilance,
    /// Sibilants were kept, adjusting the attack and anchor.
    pub sibilants_kept: bool,
    /// Where renders should end the sibilant head (sample offset), unless it covers the note.
    pub suggested_head_end: Option<i64>,
}

impl PostInfo {
    /// The state of a note before post-processing: nothing found yet.
    pub(crate) fn unrefined() -> PostInfo {
        PostInfo { sibilance: Sibilance::None, sibilants_kept: false, suggested_head_end: None }
    }
}

/// Which splits a note is the later part of; both when a pitch-split part is split again at a
/// breath.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Split {
    /// Later part of a note split between two pitches.
    pub at_pitch: bool,
    /// Later part of a note split at a breath.
    pub at_breath: bool,
}

/// Where a note's attack comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AttackOrigin {
    /// Found at the separation the note starts at.
    #[default]
    Separation,
    /// Placed just after the note's sibilant head.
    SibilantHead,
}

/// A note's attack, in samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Attack {
    /// First sample of the attack.
    pub start: i64,
    /// Length in samples.
    pub len: i64,
    /// The attack's moment: the separation's attack time, or just after a sibilant head.
    pub position: i64,
    /// Where the attack comes from.
    pub origin: AttackOrigin,
}

/// Note detection output for one file: audio, notes in time order (silences included), and the
/// curves rendering uses. Made by [`detect`](crate::detect).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub(crate) audio: Audio,
    pub(crate) engine: EngineResult,
    pub(crate) notes: Vec<Note>,
}

impl Detection {
    /// The detected audio.
    #[must_use]
    pub fn audio(&self) -> &Audio {
        &self.audio
    }

    /// The notes, in time order.
    #[must_use]
    pub fn notes(&self) -> &[Note] {
        &self.notes
    }
}

#[cfg(test)]
mod tests {
    use super::Sibilance;

    #[test]
    fn edges_without_a_head_or_tail_are_no_sibilance() {
        assert_eq!(Sibilance::edges(None, None), Sibilance::None);
        assert_eq!(Sibilance::edges(Some(0), None), Sibilance::None, "an empty head");
        let tail = Sibilance::edges(Some(0), Some(90));
        assert_eq!(tail, Sibilance::Edges { head_end: None, tail_start: Some(90) });
        assert_eq!((tail.head_end(), tail.tail_start()), (None, Some(90)));
        let head = Sibilance::edges(Some(40), None);
        assert_eq!((head.head_end(), head.tail_start()), (Some(40), None));
        assert!(head.covers(40) && !head.covers(41));
        assert!(Sibilance::Whole.covers(1000) && Sibilance::None.covers(0) && !Sibilance::None.covers(1));
    }
}
