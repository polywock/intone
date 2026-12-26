//! Loads input files into an [`Audio`] (WAVE by its own reader, else Symphonia), and encodes
//! rendered samples as WAVE ([`wav`]).

#[cfg(feature = "decode")]
mod decode;
#[cfg(feature = "decode")]
mod mp4;
mod wav;

pub use wav::{Channels, ParseSampleFormatError, SampleFormat, Wav};

use crate::error::{AudioError, Error, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A loaded input file, made by [`load`]: interleaved samples and their mono mix.
///
/// Deserialization checks the frame layout (whole frames; one mono sample per frame).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "AudioFields")]
pub struct Audio {
    pub(crate) sr: u32,
    pub(crate) mono: Vec<f32>,
    pub(crate) samples: Vec<f32>,
    pub(crate) n_channels: usize,
    pub(crate) source: String,
}

impl Audio {
    /// Sample rate in Hz.
    #[must_use]
    pub fn sr(&self) -> u32 {
        self.sr
    }

    /// The number of channels.
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// Interleaved samples, full scale ±1.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The channels mixed down to one: the input of note detection.
    #[must_use]
    pub fn mono(&self) -> &[f32] {
        &self.mono
    }

    /// The input's file name.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Length in sample frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.mono.len()
    }

    /// Length in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sr)
    }
}

#[derive(Deserialize)]
struct AudioFields {
    sr: u32,
    mono: Vec<f32>,
    samples: Vec<f32>,
    n_channels: usize,
    source: String,
}

impl TryFrom<AudioFields> for Audio {
    type Error = String;
    fn try_from(a: AudioFields) -> std::result::Result<Audio, String> {
        if a.n_channels == 0 || Some(a.samples.len()) != a.mono.len().checked_mul(a.n_channels) {
            return Err(format!(
                "audio: {} samples are not {} frames of {} channels",
                a.samples.len(),
                a.mono.len(),
                a.n_channels
            ));
        }
        Ok(Audio { sr: a.sr, mono: a.mono, samples: a.samples, n_channels: a.n_channels, source: a.source })
    }
}

/// Interleaved samples at a sample rate, as decoded or rendered.
#[derive(Clone, Debug, PartialEq)]
pub struct Interleaved {
    sr: u32,
    samples: Vec<f32>,
    n_channels: usize,
}

impl Interleaved {
    /// `None` without a channel, or when `samples` are not whole frames.
    #[must_use]
    pub fn new(sr: u32, n_channels: usize, samples: Vec<f32>) -> Option<Interleaved> {
        (n_channels > 0 && samples.len().is_multiple_of(n_channels)).then_some(Interleaved { sr, samples, n_channels })
    }

    /// Sample rate in Hz.
    #[must_use]
    pub fn sr(&self) -> u32 {
        self.sr
    }

    /// Samples per frame (at least 1).
    #[must_use]
    pub fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// The samples, frame by frame, full scale ±1.
    #[must_use]
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The samples, frame by frame.
    #[must_use]
    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    /// Length in sample frames.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.samples.len() / self.n_channels
    }

    /// Length in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sr)
    }

    /// Brings peaks over full scale down to -0.3 dBFS with a look-ahead limiter, all channels
    /// alike; samples that never go over (by more than 0.0001) are left as they are. Returns the
    /// deepest gain reduction in dB, 0 when nothing went over. For integer output, which would
    /// clip; float output can hold the peaks.
    pub fn limit(&mut self) -> f64 {
        crate::dsp::limiter::limit(&mut self.samples, self.n_channels, f64::from(self.sr))
    }
}

impl From<Interleaved> for Audio {
    /// Samples from anywhere but a file, which have no name.
    fn from(read: Interleaved) -> Audio {
        Audio {
            sr: read.sr,
            mono: mono_mix(&read.samples, read.n_channels),
            n_channels: read.n_channels,
            samples: read.samples,
            source: String::new(),
        }
    }
}

/// Reads WAVE (PCM or float, even with a truncated `data` chunk), else decodes with Symphonia.
fn read_samples(path: &Path) -> Result<Interleaved> {
    let bytes = std::fs::read(path).map_err(|e| Error::audio(path, e.into()))?;
    let not_wave = match wav::read_wave_bytes(&bytes) {
        Ok(audio) => return Ok(audio),
        Err(e) => e,
    };
    decode::decode(path, bytes).map_err(|reason| {
        let reason = match not_wave {
            wav::NotWave::NotRiff => reason,
            // A WAVE file that neither reader takes: what the WAVE reader saw, too.
            wave => format!("{reason}; as WAVE: {wave}"),
        };
        Error::audio(path, AudioError::Decode(reason))
    })
}

/// Without the `decode` feature, nothing but WAVE is read.
#[cfg(not(feature = "decode"))]
mod decode {
    pub(super) fn decode(_: &std::path::Path, _: Vec<u8>) -> Result<super::Interleaved, String> {
        Err("this build of Notebend reads WAVE files only".into())
    }
}

/// The mean of each frame's channels.
fn mono_mix(samples: &[f32], n_channels: usize) -> Vec<f32> {
    if n_channels == 1 {
        return samples.to_vec();
    }
    let scale = 1.0 / n_channels as f32;
    samples.chunks_exact(n_channels).map(|frame| frame.iter().sum::<f32>() * scale).collect()
}

/// Loads and mixes to mono. WAVE is read directly; MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis and AIFF
/// go through Symphonia, which the `decode` feature brings.
///
/// # Errors
/// [`Error::Audio`] with [`AudioError::Io`] when the file can't be read, or
/// [`AudioError::Decode`] when no reader takes it.
pub fn load(path: impl AsRef<Path>) -> Result<Audio> {
    let path = path.as_ref();
    let source = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Ok(Audio { source, ..read_samples(path)?.into() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_samples_are_whole_frames_of_at_least_one_channel() {
        let stereo = Interleaved::new(8000, 2, vec![0.5; 6]).unwrap();
        assert_eq!((stereo.frames(), stereo.n_channels(), stereo.duration_s()), (3, 2, 3.0 / 8000.0));
        assert_eq!(Interleaved::new(8000, 2, vec![0.5; 5]), None, "a partial frame");
        assert_eq!(Interleaved::new(8000, 0, Vec::new()), None, "no channel");
        assert_eq!(Interleaved::new(8000, 1, Vec::new()).map(|e| e.frames()), Some(0));
    }

    #[test]
    fn deserializing_checks_the_frame_layout() {
        let doc = |samples: &[f32], n_channels: usize| {
            serde_json::json!({
                "sr": 8000, "mono": [0.0, 1.0], "samples": samples, "n_channels": n_channels, "source": "x"
            })
        };
        let a: Audio = serde_json::from_value(doc(&[0.0, 0.0, 1.0, 1.0], 2)).unwrap();
        assert_eq!((a.frames(), a.n_channels(), a.samples().len()), (2, 2, 4));
        let bad = serde_json::from_value::<Audio>(doc(&[0.0, 0.0, 1.0], 2)).unwrap_err();
        assert_eq!(bad.to_string(), "audio: 3 samples are not 2 frames of 2 channels");
        assert!(serde_json::from_value::<Audio>(doc(&[], 0)).is_err());
    }

    #[test]
    fn mp3_without_a_lame_header_loses_the_decoder_delay_but_keeps_its_length() {
        // 286 MPEG frames of 1152 samples; the first 529 (decoder delay) dropped, silence appended.
        let a = load(notebend_testkit::cases::audio_path(notebend_testkit::cases::input("arabella"))).unwrap();
        assert_eq!((a.sr(), a.n_channels(), a.frames()), (44100, 1, 286 * 1152));
        assert!(a.samples()[a.samples().len() - 529..].iter().all(|&v| v == 0.0));
        assert!(a.samples()[a.samples().len() - 530] != 0.0);
    }

    #[test]
    fn a_wave_file_neither_reader_takes_reports_why_the_wave_reader_did_not() {
        // MS ADPCM (format tag 2): neither the WAVE reader nor Symphonia takes it.
        let mut fmt = Vec::new();
        for (v, n) in [(2u32, 2), (1, 2), (8000, 4), (4000, 4), (256, 2), (8, 2)] {
            fmt.extend_from_slice(&v.to_le_bytes()[..n]);
        }
        let mut wave = b"WAVE".to_vec();
        for (id, body) in [(b"fmt ", fmt), (b"data", vec![0x11; 256])] {
            wave.extend_from_slice(id);
            wave.extend_from_slice(&(body.len() as u32).to_le_bytes());
            wave.extend_from_slice(&body);
        }
        let mut file = b"RIFF".to_vec();
        file.extend_from_slice(&(wave.len() as u32).to_le_bytes());
        file.extend_from_slice(&wave);
        let dir = notebend_testkit::ScratchDir::new("adpcm");
        let p = dir.join("adpcm.wav");
        std::fs::write(&p, file).unwrap();
        let e = load(&p).unwrap_err().to_string();
        assert!(e.ends_with("; as WAVE: unsupported WAVE format tag=2 bits=8"), "{e}");
    }

    #[test]
    fn files_that_are_not_audio_are_audio_errors() {
        let dir = notebend_testkit::ScratchDir::new("not-audio");
        let p = dir.join("notes.mp3");
        std::fs::write(&p, b"these are not the samples you are looking for").unwrap();
        let e = load(&p).unwrap_err();
        assert!(matches!(&e, Error::Audio { path, .. } if path == &p), "{e}");
    }
}
