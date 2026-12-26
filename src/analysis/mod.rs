//! Note detection: audio in, [`Detection`] out.
//!
//! Three stages: [`engine`] tracks pitch, periods and onsets frame by frame
//! ([`EngineResult`](engine::EngineResult)); [`notes`] cuts the curves into notes; [`post`] refines
//! them (sibilants, breath splits). Nothing here knows about tempo, key or rendering. [`slices`]
//! and [`vibrato`] serve these and the musical analysis alike.

pub(crate) mod engine;
#[cfg(test)]
mod framing;
mod note;
pub(crate) mod notes;
pub(crate) mod post;
mod separations;
pub(crate) mod slices;
pub(crate) mod vibrato;

pub use note::{Approach, Attack, AttackOrigin, Detection, Note, PostInfo, Sibilance, Split};

use crate::audio::Audio;
use crate::error::Result;

/// Detects the notes of `audio`: tracks pitch, periods and onsets, cuts the curves into notes and
/// refines them (sibilants, breath splits).
///
/// # Errors
///
/// [`Error::Input`](crate::Error::Input) when the sample rate is too low to analyze;
/// [`Error::Invariant`](crate::Error::Invariant) on a broken internal invariant (a bug).
pub fn detect(audio: Audio) -> Result<Detection> {
    let engine = engine::analyze(&audio.mono, f64::from(audio.sr))?;
    let notes = notes::make_notes(&engine)?;
    let notes = post::refine(&notes, &audio, &engine)?;
    Ok(Detection { audio, engine, notes })
}
