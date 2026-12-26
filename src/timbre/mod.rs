//! Timbre of a note: formants of its voiced part and spectral centroids of its sibilant parts.
//! Detection and rendering do not use it.

mod lpc;

use crate::analysis::{Note, Sibilance};
use crate::audio::Audio;
use crate::dsp::fft::{Complex64, FftPlan};
use crate::dsp::{hann_table, upper_median};
use crate::util::index::{clamped_range, get_signed, signed};
use crate::util::par;
use lpc::{BandLpc, N_FORMANTS};
use std::ops::Range;

/// Formant frame length (s): at least two periods of a low voice.
const FORMANT_WINDOW_S: f64 = 0.04;
/// Most formant frames per note, spread over its voiced part.
const MAX_FORMANT_FRAMES: i64 = 24;
/// Formant frame hop (s), where the note has room.
const FORMANT_HOP_S: f64 = 0.01;
/// Frames below this energy fraction of the loudest frame (-12 dB) are left out.
const FORMANT_ENERGY_FLOOR: f64 = 0.063;
/// Centroid frame length (s), short enough for a sibilant to fill several.
const CENTROID_WINDOW_S: f64 = 0.012;
/// Most centroid frames per sibilant part, spread over it.
const MAX_CENTROID_FRAMES: i64 = 64;
/// Sibilant parts shorter than this (s) have no centroid.
const MIN_CENTROID_S: f64 = 0.005;
/// Bottom of the centroid band (Hz): above voice fundamentals and hum.
const CENTROID_LOW_HZ: f64 = 500.0;
/// Top of the centroid band (Hz), capped at Nyquist: below lossy cutoffs.
const CENTROID_HIGH_HZ: f64 = 11_000.0;
/// Mean square (-80 dBFS) below which a sibilant part is a pause, with no centroid.
const CENTROID_POWER_FLOOR: f64 = 1e-8;

/// The timbre of one note; frequencies are in whole Hz.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Timbre {
    /// F1 to F3 (Hz): medians over frames. `None` without a measurable voiced part.
    pub(crate) formants: Option<[f64; N_FORMANTS]>,
    /// Centroid (Hz) of the sibilant head, if any.
    pub(crate) head_centroid: Option<f64>,
    /// Centroid (Hz) of the sibilant tail, if any.
    pub(crate) tail_centroid: Option<f64>,
    /// Centroid (Hz) of a wholly sibilant note, if any.
    pub(crate) whole_centroid: Option<f64>,
}

/// Timbre of each of `notes`, measured in parallel, in order.
pub(crate) fn measure_notes(audio: &Audio, notes: &[&Note]) -> Vec<Timbre> {
    par::map_with(notes.len(), || Analyzer::new(audio.sr), |analyzer, k| analyzer.measure(&audio.mono, notes[k]))
}

/// FFT with the buffers of one frame.
struct Spectra {
    fft: FftPlan<f64>,
    frame: Vec<f64>,
    spectrum: Vec<Complex64>,
}

impl Spectra {
    /// Spectrum of windowed samples of `mono` from `start` (zero outside it), into `self.spectrum`;
    /// returns the frame energy.
    fn transform(&mut self, mono: &[f32], start: i64, window: &[f64]) -> f64 {
        let mut energy = 0.0;
        for (i, (slot, &w)) in self.frame.iter_mut().zip(window).enumerate() {
            let sample = get_signed(mono, start + signed(i)).map_or(0.0, |&v| f64::from(v));
            *slot = sample * w;
            energy += *slot * *slot;
        }
        self.frame[window.len()..].fill(0.0);
        self.fft.forward(&self.frame, &mut self.spectrum);
        energy
    }
}

/// One formant frame: its energy, and its formants if it shows three.
struct FormantFrame {
    energy: f64,
    formants: Option<[f64; N_FORMANTS]>,
}

/// Measures note timbre at one sample rate, reusing its FFT plan and buffers.
pub(crate) struct Analyzer {
    sr: f64,
    spectra: Spectra,
    formant_window: Vec<f64>,
    centroid_window: Vec<f64>,
    /// `None` when the sample rate is too low for formants.
    lpc: Option<BandLpc>,
}

impl Analyzer {
    pub(crate) fn new(sr: u32) -> Analyzer {
        let sr = f64::from(sr);
        let samples = |seconds: f64| ((seconds * sr).round() as usize).max(2);
        let formant_window = hann_table(samples(FORMANT_WINDOW_S));
        let fft = FftPlan::new(formant_window.len().next_power_of_two().trailing_zeros());
        Analyzer {
            sr,
            lpc: BandLpc::new(fft.n(), sr),
            formant_window,
            centroid_window: hann_table(samples(CENTROID_WINDOW_S)),
            spectra: Spectra { frame: vec![0.0; fft.n()], spectrum: vec![Complex64::ZERO; fft.bins()], fft },
        }
    }

    /// Timbre of `note` in `mono`, the mix it was detected in.
    pub(crate) fn measure(&mut self, mono: &[f32], note: &Note) -> Timbre {
        let (start, end) = (note.start, note.end());
        if note.silent {
            return Timbre::default();
        }
        let sibilance = note.post.sibilance;
        if sibilance == Sibilance::Whole {
            return Timbre { whole_centroid: self.centroid(mono, start, end), ..Timbre::default() };
        }
        // A head that reaches the note's end leaves no voiced part, and no tail.
        let head_end = sibilance.head_end().map_or(start, |h| start + h.clamp(0, note.len));
        let tail_start = sibilance.tail_start_within(note.len).map_or(end, |t| start + t.max(0)).max(head_end);
        Timbre {
            formants: self.formants(mono, head_end, tail_start),
            head_centroid: self.centroid(mono, start, head_end),
            tail_centroid: self.centroid(mono, tail_start, end),
            whole_centroid: None,
        }
    }

    /// F1 to F3 (Hz) of `mono[from..to]`: medians over the loud frames showing three formants.
    fn formants(&mut self, mono: &[f32], from: i64, to: i64) -> Option<[f64; N_FORMANTS]> {
        let lpc = self.lpc.as_ref()?;
        let window = &self.formant_window;
        let hop = ((FORMANT_HOP_S * self.sr).round() as i64).max(1);
        let frames: Vec<FormantFrame> = frame_starts(from..to, signed(window.len()), hop, MAX_FORMANT_FRAMES)
            .map(|start| {
                let energy = self.spectra.transform(mono, start, window);
                let power: Vec<f64> = self.spectra.spectrum[..lpc.bins()].iter().map(Complex64::norm_sqr).collect();
                FormantFrame { energy, formants: lpc.formants(&power) }
            })
            .collect();
        let floor = frames.iter().map(|f| f.energy).fold(0.0, f64::max) * FORMANT_ENERGY_FLOOR;
        let counted: Vec<[f64; N_FORMANTS]> =
            frames.iter().filter(|f| f.energy >= floor).filter_map(|f| f.formants).collect();
        let mut median = [0.0; N_FORMANTS];
        for (i, m) in median.iter_mut().enumerate() {
            *m = upper_median(&counted.iter().map(|f| f[i]).collect::<Vec<f64>>())?.round();
        }
        Some(median)
    }

    /// Power-weighted mean frequency (Hz) of `mono[from..to]` over [`CENTROID_LOW_HZ`] to
    /// [`CENTROID_HIGH_HZ`]; `None` if too short or quiet.
    fn centroid(&mut self, mono: &[f32], from: i64, to: i64) -> Option<f64> {
        let inside = clamped_range(from, to, mono.len());
        if inside.len() < ((MIN_CENTROID_S * self.sr).ceil() as usize).max(2) {
            return None;
        }
        let (from, to) = (signed(inside.start), signed(inside.end));
        let part = &mono[inside];
        if !is_audible(part) {
            return None;
        }
        // A part shorter than a frame is one frame of its own length.
        let short;
        let window: &[f64] = if part.len() < self.centroid_window.len() {
            short = hann_table(part.len());
            &short
        } else {
            &self.centroid_window
        };
        let n = signed(window.len());
        let size = self.spectra.fft.n();
        let hz_per_bin = self.sr / size as f64;
        let first = (CENTROID_LOW_HZ / hz_per_bin).ceil() as usize;
        let last = ((CENTROID_HIGH_HZ / hz_per_bin).floor() as usize).min(size / 2);
        let (mut power, mut moment) = (0.0f64, 0.0f64);
        for start in frame_starts(from..to, n, (n / 2).max(1), MAX_CENTROID_FRAMES) {
            self.spectra.transform(mono, start, window);
            for (k, z) in self.spectra.spectrum.iter().enumerate().take(last + 1).skip(first) {
                let p = z.norm_sqr();
                power += p;
                moment += p * k as f64;
            }
        }
        (power > 0.0).then(|| (moment / power * hz_per_bin).round()).filter(|hz| hz.is_finite())
    }
}

/// Whether the mean square of `part` reaches [`CENTROID_POWER_FLOOR`]; written so that a NaN from
/// non-finite samples does not.
fn is_audible(part: &[f32]) -> bool {
    let mean_square = part.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / part.len() as f64;
    !(mean_square.is_nan() || mean_square < CENTROID_POWER_FLOOR)
}

/// Frame starts of `window` samples covering `span`: `hop` apart, or evenly spread when there are
/// more than `most`. One centred frame for a span under a frame and a hop; none under half a frame.
fn frame_starts(span: Range<i64>, window: i64, hop: i64, most: i64) -> impl Iterator<Item = i64> {
    let Range { start: from, end: to } = span;
    let room = to - from - window;
    let count = if 2 * (to - from) < window { 0 } else { (room.max(0) / hop + 1).min(most) };
    (0..count).map(move |i| if count == 1 { from + room / 2 } else { from + i * room / (count - 1) })
}

#[cfg(test)]
mod tests;
