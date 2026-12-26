//! Melodic note detection, note-level re-rendering and live pitch correction.
//!
//! Notebend detects the notes in a melodic recording, such as a vocal, with the song's tuning,
//! tempo and key, and re-renders the audio with per-note edits and macro tools. The `notebend`
//! binary is a thin command-line layer over this library. `--no-default-features`
//! builds the library alone.
//!
//! For a microphone, [`live::Processor`] tunes consecutive blocks of mono or
//! stereo samples with fixed latency. The file pipeline below uses the entire performance.
//!
//! The pipeline, one function per step:
//!
//! 1. [`load`] reads an audio file into an [`Audio`];
//! 2. [`detect`] finds its notes: a [`Detection`] of [`Note`]s;
//! 3. [`analyze_context`] finds the [`MusicalContext`]: tuning, [`TempoMap`](tempo::TempoMap) and
//!    [`Key`](pitch::Key);
//! 4. [`render`] re-renders the detection with [`Edits`](settings::Edits) and
//!    [`MacroSettings`](settings::MacroSettings) into [`Interleaved`] samples;
//! 5. [`Wav::encode`](wav::Wav::encode) encodes them as a WAVE file, and
//!    [`Wav::write`](wav::Wav::write) stores it.
//!
//! [`detect_file`] runs steps 1 to 3 at once, and [`cache::Cache`] stores its [`Analysis`] on disk,
//! so a file is detected once however many processes ask. [`notes_doc::notes_document`] builds the
//! notes JSON document that `notebend notes --json` prints. Every fallible step returns [`Result`],
//! with [`Error`] saying what went wrong.
//!
//! # Modules
//!
//! The crate root holds the pipeline and its values. Each module groups the vocabulary of one
//! step: [`settings`] (what [`render`] applies), [`tempo`], [`pitch`], [`wav`], [`cache`] and
//! [`notes_doc`].
//!
//! # Example
//!
//! Print the notes, raise each by a minor third, and write 24-bit stereo WAVE:
//!
//! ```no_run
//! use notebend::settings::{Edits, MacroSettings, NoteEdit};
//! use notebend::wav::{Channels, SampleFormat, Wav};
//!
//! let analysis = notebend::detect_file("voice.mp3")?;
//! for note in analysis.detection.notes() {
//!     match note.pitch_center.and_then(notebend::pitch::pitch_name) {
//!         Some((name, cents)) => println!("{:>8} samples  {name} {cents:+.0} ct", note.start),
//!         None => println!("{:>8} samples  no pitch", note.start),
//!     }
//! }
//! let edits = Edits::All(NoteEdit { pitch_cents: 300.0, ..NoteEdit::default() });
//! let samples = notebend::render(
//!     &analysis.detection,
//!     &edits,
//!     &MacroSettings::default(),
//!     Some(&analysis.context),
//!     notebend::EXPORT_RATE,
//! )?;
//! Wav::encode(&samples, SampleFormat::I24, Channels::Stereo).write("out.wav")?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Platforms
//!
//! Notebend builds with stable Rust on macOS, Linux and Windows. Results can differ in the last
//! bits between platforms' libm, so the tempo map and key can differ on some inputs.

mod analysis;
mod audio;
mod beats;
pub mod cache;
#[cfg(feature = "cli")]
pub mod cli;
mod dsp;
mod error;
mod musical;
pub mod notes_doc;
mod pipeline;
mod rational;
mod render;
#[cfg(test)]
mod stage_tests;
#[cfg(test)]
mod testutil;
mod timbre;
mod util;

pub use analysis::{Approach, Attack, AttackOrigin, Detection, Note, PostInfo, Sibilance, Split, detect};
pub use audio::{Audio, Interleaved, load};
pub use beats::{Beats, find_beats};
pub use error::{AudioError, Error, Result};
pub use musical::{MusicalContext, analyze_context};
pub use pipeline::{Analysis, detect_file};
pub use render::{EXPORT_RATE, OUTPUT_RATES, live, render};

/// Pitch vocabulary: pitch classes, note names and keys ([`MusicalContext::key`]).
pub mod pitch {
    pub use crate::musical::{
        Key, KeyMode, ParseKeyError, ParsePitchClassError, PitchClass, PitchClassRangeError, note_cents, pitch_name,
    };
}

/// WAVE output: [`Wav::encode`](wav::Wav::encode) encodes [`Interleaved`] samples as a
/// [`SampleFormat`](wav::SampleFormat) with [`Channels`](wav::Channels).
pub mod wav {
    pub use crate::audio::{Channels, ParseSampleFormatError, SampleFormat, Wav};
}

/// Render settings: per-note [`Edits`](settings::Edits) and the macro settings
/// ([`MacroSettings`](settings::MacroSettings)) that [`render`](crate::render()) applies.
///
/// Parse from command-line text; deserialize from an edits file's `macros` object.
pub mod settings {
    pub use crate::render::settings::{
        ApproachMode, Arpeggio, ArpeggioPattern, Contour, Edits, Gate, Harmony, MacroSettings, NoteEdit, NoteValue,
        ParseApproachModeError, ParseArpeggioError, ParseContourError, ParseGateError, ParseHarmonyError,
        ParseNumbersError, ParseQuantizeError, ParseQuantizeGridError, ParseRetuneModeError, ParseTempoGridError,
        ParseVibratoError, Quantize, QuantizeGrid, RetuneMode, Ring, ScaleClasses, Scatter, SnapScale, Sub, TempoGrid,
        TempoGridError, TempoSpec, ToolSettings, Vibrato, Wobble, amplitude_from_db,
    };
}

/// Tempo maps: quarter positions pinned to times, with tempo regions and meter changes
/// (exact 32-bit fractions).
pub mod tempo {
    pub use crate::musical::tempo::{MeterChange, QuarterAnchor, TempoMap, TempoMapError, TempoRegion, TimeSignature};
    pub use crate::rational::{ParseRationalError, Rational32};
}
