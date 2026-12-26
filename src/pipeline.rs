//! The whole-file pipeline: load, detect and analyze one input ([`detect_file`]).

use crate::analysis::Detection;
use crate::error::Result;
use crate::musical::MusicalContext;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A detection with its musical context, as [`detect_file`] produces and the [cache](crate::cache)
/// stores. Deserializing checks the layout and tempo map, not that notes fit the audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Analysis {
    /// The detected notes, with their audio.
    pub detection: Detection,
    /// Tuning, tempo and key (the tempo is `None` when none is found).
    pub context: MusicalContext,
}

/// Loads and detects one audio file, with its [`analyze_context`](crate::analyze_context) result.
///
/// # Errors
/// What [`load`](crate::load), [`detect`](crate::detect) and
/// [`analyze_context`](crate::analyze_context) return.
pub fn detect_file(path: impl AsRef<Path>) -> Result<Analysis> {
    let audio = crate::audio::load(path)?;
    let detection = crate::analysis::detect(audio)?;
    let context = crate::musical::analyze_context(&detection)?;
    Ok(Analysis { detection, context })
}
