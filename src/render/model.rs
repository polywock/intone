//! The render model: detected notes as renderable elements, and the source split into its principal
//! part and sibilant signals.

use super::channels::Channels;
use super::decompose::decompose;
use crate::analysis::engine::EngineResult;
use crate::analysis::{Note, Sibilance};
use crate::audio::Audio;
use crate::dsp::{Grid, VOICED_Q};
use crate::error::{Error, Result};
use crate::util::index::{clamp_to_len, signed};

/// The source audio and the notes to re-render from it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RenderModel {
    pub(crate) sr: f64,
    /// The notes, ordered by start.
    pub(crate) elements: Vec<ModelElement>,
    /// The source with the sibilant signals subtracted.
    pub(crate) principal: Channels,
    pub(crate) sibilants: Vec<SibilantSignal>,
}

impl RenderModel {
    pub(crate) fn n_channels(&self) -> usize {
        self.principal.n_channels()
    }
}

/// One detected note as the renderer sees it; positions and lengths in source samples.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ModelElement {
    pub(crate) start: i64,
    pub(crate) len: i64,
    pub(crate) sibilance: Sibilance,
    /// The note is in a run that gets its own sibilant signal.
    pub(crate) sibilants_kept: bool,
    pub(crate) silent: bool,
    /// Pitch center in absolute cents, if the note has a pitch.
    pub(crate) pitch_center: Option<f64>,
    /// The anchor (the note's rhythmic onset), from `start`.
    pub(crate) anchor: f64,
    /// Where the attack ends, from `start`, if the note has one.
    pub(crate) attack_end: Option<f64>,
    /// Where the voice starts and the pitch arrives, from `start` ([`Approach`](crate::analysis::Approach)).
    pub(crate) voice_onset: Option<i64>,
    pub(crate) arrival: Option<i64>,
    /// Where the note stops sounding, from `start`: what is after it is silence, up to the next note.
    pub(crate) sound_end: i64,
    /// Grid-rate period, tonality (the engine's [stable quality](EngineResult::stable_quality)) and
    /// amplitude curves over the note.
    pub(crate) periods: Vec<f64>,
    pub(crate) tonalities: Vec<f64>,
    pub(crate) amplitude_envelope: Vec<f64>,
}

impl ModelElement {
    pub(super) fn end(&self) -> i64 {
        self.start + self.len
    }

    /// The sibilant part spans the whole element.
    pub(crate) fn wholly_sibilant(&self) -> bool {
        self.sibilance.covers(self.len)
    }

    /// Where the start sibilant ends, from `start`.
    pub(super) fn head_sibilant_end(&self) -> Option<i64> {
        self.sibilance.head_end()
    }

    /// Where the end sibilant starts, from `start`, if it starts inside the note.
    pub(super) fn tail_sibilant_start(&self) -> Option<i64> {
        self.sibilance.tail_start_within(self.len)
    }
}

#[cfg(test)]
impl RenderModel {
    /// A test model of `elements` at `sr` Hz, over a mono source of no samples.
    pub(crate) fn without_audio(sr: f64, elements: Vec<ModelElement>) -> RenderModel {
        RenderModel { sr, elements, principal: Channels::zeros(1, 0), sibilants: Vec::new() }
    }
}

#[cfg(test)]
impl ModelElement {
    /// A test note over `[start, start + len)`, with no sibilance, attack, anchor or engine curves.
    pub(crate) fn plain(start: i64, len: i64, pitch_center: Option<f64>) -> ModelElement {
        ModelElement {
            start,
            len,
            sibilance: Sibilance::None,
            sibilants_kept: false,
            silent: false,
            pitch_center,
            anchor: 0.0,
            attack_end: None,
            voice_onset: None,
            arrival: None,
            sound_end: len,
            periods: Vec::new(),
            tonalities: Vec::new(),
            amplitude_envelope: Vec::new(),
        }
    }
}

/// A sibilant signal: the source with its lows shelved off over a run of sibilant notes (see
/// [`decompose`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SibilantSignal {
    pub(crate) start: i64,
    /// The elements of the run, ascending.
    pub(crate) elements: Vec<usize>,
    pub(crate) channels: Channels,
}

struct EngineCurves {
    periods: Vec<f64>,
    tonalities: Vec<f64>,
    amplitude_envelope: Vec<f64>,
}

/// The engine's grid-rate curves over `note`. Early periods take the first voiced point's.
fn engine_curves(note: &Note, sr: f64, engine: &EngineResult) -> EngineCurves {
    let len = engine.curves.period.len();
    let point_of = |sample: i64| Grid::ANALYSIS.nearest(sample as f64 / sr);
    let first = point_of(note.start);
    let n = (point_of(note.start + note.len) - first).min(signed(len) - first).max(1);
    let points = clamp_to_len(first, len)..clamp_to_len(first + n, len);
    let mut periods: Vec<f64> = engine.curves.period[points.clone()].to_vec();
    let tonalities: Vec<f64> = points.clone().map(|k| engine.stable_quality(k)).collect();
    let amplitude_envelope = engine.curves.envelope[points].to_vec();
    if let Some(first) = tonalities.iter().position(|&q| q >= VOICED_Q) {
        let p = periods[first];
        periods[..first].fill(p);
    }
    EngineCurves { periods, tonalities, amplitude_envelope }
}

/// Samples from the note start to its attack end: the suggested start-sibilant end (moved out
/// to the attack if later), else the attack's end; capped at half the note. `None` if none.
fn attack_end(note: &Note) -> Option<f64> {
    let head_end = note.post.suggested_head_end.filter(|&s| s >= 1);
    let end = match (head_end, note.attack) {
        (Some(suggested), Some(a)) => (note.start + suggested).max(a.position),
        (Some(suggested), None) => note.start + suggested,
        (None, Some(a)) => a.start + a.len,
        (None, None) => return None,
    };
    Some(((end - note.start) as f64).min(0.5 * note.len as f64)).filter(|&end| end != 0.0)
}

/// How far (dB) under a note's loudest moment nothing of it is heard.
const DIED_AWAY_DB: f64 = 40.0;
/// Length (s) of the pieces a note's level is taken over.
const LEVEL_PIECE_S: f64 = 0.01;

/// Samples from the note start to where it stops sounding: the end of its last piece less than
/// [`DIED_AWAY_DB`] under its loudest.
fn sound_end(note: &Note, mono: &[f32], sr: f64) -> i64 {
    let piece = ((LEVEL_PIECE_S * sr) as usize).max(1);
    let samples = &mono[clamp_to_len(note.start, mono.len())..clamp_to_len(note.end(), mono.len())];
    let power = |piece: &[f32]| piece.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / piece.len() as f64;
    let levels: Vec<f64> = samples.chunks(piece).map(power).collect();
    let least = levels.iter().copied().fold(0.0, f64::max) * 10f64.powf(-DIED_AWAY_DB / 10.0);
    match levels.iter().rposition(|&level| level > least) {
        Some(last) => signed((last + 1) * piece).min(note.len),
        None => note.len,
    }
}

/// `note` as an element, with its engine curves.
fn model_element(note: &Note, mono: &[f32], sr: f64, engine: &EngineResult) -> ModelElement {
    let (start, len) = (note.start, note.len);
    let sibilance = note.post.sibilance;
    let curves = engine_curves(note, sr, engine);
    ModelElement {
        start,
        len,
        sibilance,
        sibilants_kept: note.post.sibilants_kept,
        silent: note.silent,
        pitch_center: note.pitch_center,
        anchor: note.anchor as f64,
        attack_end: attack_end(note),
        voice_onset: note.approach.map(|a| a.voice_onset),
        arrival: note.approach.and_then(|a| a.arrival),
        sound_end: sound_end(note, mono, sr),
        periods: curves.periods,
        tonalities: curves.tonalities,
        amplitude_envelope: curves.amplitude_envelope,
    }
}

/// Builds the render model of `notes` over `audio`.
pub(crate) fn prepare(audio: &Audio, notes: &[Note], engine: &EngineResult) -> Result<RenderModel> {
    let sr = f64::from(audio.sr);
    let n_channels = audio.n_channels;
    // Per-note edits are indexed by note, so the notes are taken in the order given.
    if let Some(k) = notes.windows(2).position(|w| w[1].start < w[0].start) {
        return Err(Error::input(format!(
            "render: note {} starts before note {k}: the notes are not in time order",
            k + 1
        )));
    }
    for n in notes {
        if n.start < 0 || n.len < 0 || n.end() > signed(audio.mono.len()) {
            return Err(Error::input(format!("render: note [{}, {}) outside the audio", n.start, n.end())));
        }
    }
    let elements: Vec<ModelElement> = notes.iter().map(|n| model_element(n, &audio.mono, sr, engine)).collect();
    let source = Channels::from_interleaved(&audio.samples, n_channels);
    let (principal, sibilants) = decompose(&source, sr, &elements);
    Ok(RenderModel { sr, elements, principal, sibilants })
}
