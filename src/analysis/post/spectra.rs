//! Spectral features per analysis slice, for sibilant and breath detection: total magnitude and
//! sibilance (high-band magnitude, scaled by how high the spectral median lies). Cached per slice.

use std::collections::HashMap;
use std::ops::Range;

use crate::audio::Audio;
use crate::dsp::fft::{Complex64, FftPlan};
use crate::dsp::hann_table;
use crate::dsp::hops::{frame_hop, hop_scale};
use crate::util::index::{get_signed, signed};

/// Lower edge of the sibilance band.
const HIGH_BAND_HZ: f64 = 4000.0;
/// Samples per analysis frame.
const FRAME: usize = 4096;
const FRAME_LOG2: u32 = FRAME.trailing_zeros();
/// Frequency bins per frame below the Nyquist bin.
const BINS: usize = FRAME / 2;
/// Bin magnitudes as amplitudes: `2 / FRAME` times the DFT's.
const AMPLITUDE_SCALE: f64 = 2.0 / FRAME as f64;
/// Slices per frame.
const OVERLAP: usize = 8;

/// The spectral features of one slice.
#[derive(Clone, Copy, Debug)]
struct SliceFeatures {
    total: f64,
    /// High-band magnitude, scaled by the spectral median's share of bins.
    sibilance: f64,
}

/// Slice features of one audio source, with scratch state.
pub(super) struct SliceSpectra<'a> {
    source: &'a Audio,
    /// Source frames per slice.
    hop: i64,
    /// Seconds per slice.
    dt: f64,
    /// First bin of the sibilance band.
    high_bin: usize,
    /// Analysis rate divisor relative to the source (1, 2, 4 or 8).
    reduction: f64,
    window: Vec<f64>,
    fft: FftPlan<f64>,
    cache: HashMap<i64, SliceFeatures>,
}

impl<'a> SliceSpectra<'a> {
    pub(super) fn new(source: &'a Audio, sr: f64) -> Self {
        let reduction = hop_scale(sr);
        let hop = signed(frame_hop(sr, FRAME, OVERLAP));
        let bin_hz = (sr / FRAME as f64) / reduction;
        let high_bin = (HIGH_BAND_HZ / bin_hz).round() as usize;
        SliceSpectra {
            source,
            hop,
            dt: hop as f64 / sr,
            high_bin,
            reduction,
            window: hann_table(FRAME),
            fft: FftPlan::new(FRAME_LOG2),
            cache: HashMap::new(),
        }
    }

    /// Slice period (s).
    pub(super) fn dt(&self) -> f64 {
        self.dt
    }

    /// The total magnitude and the sibilance of slices `span`.
    pub(super) fn slices(&mut self, span: Range<i64>) -> (Vec<f64>, Vec<f64>) {
        span.map(|j| {
            let f = self.features(j);
            (f.total, f.sibilance)
        })
        .unzip()
    }

    fn features(&mut self, j: i64) -> SliceFeatures {
        if let Some(&f) = self.cache.get(&j) {
            return f;
        }
        let f = self.compute(j);
        self.cache.insert(j, f);
        f
    }

    /// The analysis frame centered on slice `j`, zero outside the audio.
    fn frame(&self, j: i64) -> Vec<f64> {
        if self.reduction > 1.0 {
            return self.decimated_frame(j);
        }
        let samples = &self.source.mono;
        let lo = j * self.hop - signed(FRAME / 2);
        (lo..lo + signed(FRAME)).map(|s| get_signed(samples, s).map_or(0.0, |&v| f64::from(v))).collect()
    }

    /// Analysis frame of slice `j` at the reduced rate: means of `reduction` source frames.
    fn decimated_frame(&self, j: i64) -> Vec<f64> {
        // `reduction` is a small power of two, so this is exact.
        let m = self.reduction as usize;
        let c = self.source.n_channels.max(1);
        let x = &self.source.samples;
        let frames = x.len() / c;
        // The hop is `m` times a reduced-rate hop, so every frame starts on a multiple of `m`.
        let start = j * self.hop - signed(m * (FRAME / 2));
        let gain = 1.0 / (m * c) as f64;
        (0..FRAME)
            .map(|i| {
                // The `m` source frames from `s`, when all are inside the audio.
                let Some(s) = usize::try_from(start + signed(i * m)).ok().filter(|&s| s + m <= frames) else {
                    return 0.0;
                };
                let mut acc = 0.0;
                for ch in 0..c {
                    for k in s..s + m {
                        acc += f64::from(x[k * c + ch]);
                    }
                }
                gain * acc
            })
            .collect()
    }

    /// The features of slice `j`, computed afresh.
    fn compute(&mut self, j: i64) -> SliceFeatures {
        let frame = self.frame(j);
        let mut buf = vec![0.0; FRAME];
        for ((b, &x), &w) in buf.iter_mut().zip(&frame).zip(&self.window) {
            *b = x * w;
        }
        buf.rotate_left(FRAME / 2);
        let mut spectrum = vec![Complex64::ZERO; self.fft.bins()];
        self.fft.forward(&buf, &mut spectrum);
        // Each bin's number and amplitude; DC and Nyquist are left out.
        let mag: Vec<(usize, f64)> = (1..BINS).map(|k| (k, AMPLITUDE_SCALE * spectrum[k].norm())).collect();
        let total: f64 = mag.iter().map(|&(_, m)| m).sum();
        let high: f64 = mag.iter().filter(|&&(k, _)| k >= self.high_bin).map(|&(_, m)| m).sum();
        // The bin by which half the total magnitude has accumulated (0 if never).
        let half_total = total * 0.5;
        let mut cumulative = 0.0;
        let median_bin = mag
            .iter()
            .find(|&&(_, m)| {
                cumulative += m;
                cumulative >= half_total
            })
            .map_or(0, |&(k, _)| k);
        SliceFeatures { total, sibilance: high * (median_bin as f64 / BINS as f64) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decimated_frame_averages_frame_pairs_centered_on_its_slice() {
        // Channel 0 counts frames; channel 1 is its negative plus 2, so each pair averages to 1.
        let sr = 96000;
        let n = 20_000;
        let samples: Vec<f32> = (0..n).flat_map(|s| [s as f32, 2.0 - s as f32]).collect();
        let audio = Audio { sr, mono: vec![0.0; n], samples, n_channels: 2, source: "ramp".into() };
        let spectra = SliceSpectra::new(&audio, f64::from(sr));
        let frame = spectra.decimated_frame(5);
        assert!(frame.iter().all(|&v| v == 1.0), "slice 5 lies wholly inside the audio");
        // Slice 0's frame starts 4096 frames before the audio, and slice 16's runs past its end.
        let first_inside = spectra.decimated_frame(0).iter().position(|&v| v != 0.0);
        assert_eq!(first_inside, Some(2048));
        let past_end = spectra.decimated_frame(16).iter().rposition(|&v| v != 0.0);
        assert_eq!(past_end, Some((n - 16 * 1024 + 4096) / 2 - 1));
    }

    #[test]
    fn sibilance_band_starts_at_high_bin() {
        // At 40960 Hz bins are 10 Hz apart; a 4000 Hz tone spreads over bins 399-401.
        let sr = 40960;
        let mono: Vec<f32> = (0..16384)
            .map(|n| (2.0 * std::f64::consts::PI * 4000.0 * f64::from(n) / f64::from(sr)).sin() as f32)
            .collect();
        let audio = Audio { sr, samples: mono.clone(), mono, n_channels: 1, source: "tone".into() };
        let mut spectra = SliceSpectra::new(&audio, f64::from(sr));
        assert_eq!(spectra.high_bin, 400);
        let (total, sibilance) = spectra.slices(16..17);
        let high_share = sibilance[0] / (total[0] * 400.0 / BINS as f64);
        assert!((high_share - 0.75).abs() < 1e-3, "high-band share {high_share}");
    }
}
