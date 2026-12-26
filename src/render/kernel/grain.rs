//! Grain synthesis for the principal path: windowing, and formant shifting through a harmonic
//! spectral envelope.

use super::buffer::PADDING;
use super::tables::{HALF_WINDOW, tables};
use crate::dsp::fft::{Complex32, FftPlan};

/// Samples per channel in a grain buffer.
pub(super) const GRAIN_BUF_LEN: usize = 8192;
/// Formant factors within this band leave the grain unshifted.
const FORMANT_LOW: f32 = 0.999;
const FORMANT_HIGH: f32 = 1.001;
const MIN_GRAIN_FFT: usize = 16;
const MAX_GRAIN_FFT: usize = 4096;
/// Harmonics of the spectral envelope above this are ignored.
const MAX_HARMONICS: i32 = 1023;
/// Cap on the envelope's normalization gain.
const MAX_NORM: f32 = 100.0;

/// `table` at the fractional index `base + position` (`position` in `0..HALF_WINDOW`),
/// interpolated linearly between its neighbouring entries, which the tables always have. A
/// position below 8192 is exact to a thousandth of an entry in `f32`.
#[inline]
fn table_at(table: &[f32], base: usize, position: f32) -> f32 {
    let k = position as usize;
    let (a, b) = (table[base + k], table[base + k + 1]);
    a + (b - a) * (position - k as f32)
}

/// Multiplies `g` by half of window `table` (from `base`), stretched over `g.len()` samples.
pub(super) fn apply_half_window(g: &mut [f32], table: &[f32], base: usize) {
    let step = HALF_WINDOW as f32 / g.len() as f32;
    for (i, v) in g.iter_mut().enumerate() {
        *v *= table_at(table, base, i as f32 * step);
    }
}

/// The rising half of the Hann window at `u` in `[0, 1]` (0 before, 1 after).
#[inline]
fn hann_rise(hann: &[f32], u: f32) -> f32 {
    if u <= 0.0 {
        0.0
    } else if u >= 1.0 {
        1.0
    } else {
        table_at(hann, 0, u * HALF_WINDOW as f32)
    }
}

/// The formant factor moves the formants.
#[inline]
pub(super) fn formant_shifted(formant: f32) -> bool {
    formant < FORMANT_LOW || formant > FORMANT_HIGH
}

/// One grain: `rise` samples of the rising half, then `fall` of the falling half.
pub(super) struct GrainSpec {
    pub(super) rise: usize,
    pub(super) fall: usize,
    /// Formant factor; a shifted one re-shapes the grain's spectrum.
    pub(super) formant: f32,
    /// Fundamental frequency, in Hz.
    pub(super) f0: f32,
    /// Window the fall too (otherwise it is left as read).
    pub(super) window_fall: bool,
    pub(super) src_sr: f64,
}

/// Windowing and formant-shift state of one principal voice.
pub(super) struct GrainSynth {
    spectra: Vec<Vec<Complex32>>,
    magnitudes: Vec<f32>,
    shaper: FormantShaper,
    fft_by_size: Vec<Option<FftPlan<f32>>>,
}

impl GrainSynth {
    pub(super) fn new(n_channels: usize) -> Self {
        GrainSynth {
            spectra: vec![vec![Complex32::ZERO; MAX_GRAIN_FFT / 2 + 1]; n_channels],
            magnitudes: vec![0.0f32; MAX_GRAIN_FFT],
            shaper: FormantShaper::new(),
            fft_by_size: (0..=MAX_GRAIN_FFT.trailing_zeros()).map(|_| None).collect(),
        }
    }

    /// Windows the grains in `buffers` in place, formant-shifting them first if `g.formant` asks.
    pub(super) fn synthesize(&mut self, buffers: &mut GrainBuffers, g: &GrainSpec) {
        let grains = &mut buffers.channels[..];
        let (rise, fall) = (g.rise, g.fall);
        let windows = tables();
        let shift_formant = formant_shifted(g.formant);
        let mut written = rise + fall;
        if shift_formant {
            // Analysis and synthesis each take a square-root Hann window.
            for grain in grains.iter_mut() {
                apply_half_window(&mut grain.samples[..rise], &windows.sqrt_hann, 0);
                apply_half_window(&mut grain.samples[rise..rise + fall], &windows.sqrt_hann, HALF_WINDOW);
            }
            written = written.max(self.shift_formant(grains, rise + fall, g));
        }
        let window: &[f32] = if shift_formant { &windows.sqrt_hann } else { &windows.hann };
        for grain in grains.iter_mut() {
            if rise != 0 {
                apply_half_window(&mut grain.samples[..rise], window, 0);
            }
            if g.window_fall && fall != 0 {
                apply_half_window(&mut grain.samples[rise..rise + fall], window, HALF_WINDOW);
            }
        }
        buffers.mark_written(written);
    }

    /// Moves the formants of the `len`-sample grains by `g.formant`; returns the FFT size used.
    fn shift_formant(&mut self, grains: &mut [GrainChannel], len: usize, g: &GrainSpec) -> usize {
        let n = len.next_power_of_two().clamp(MIN_GRAIN_FFT, MAX_GRAIN_FFT);
        let log2n = n.trailing_zeros();
        let nyquist = n / 2;
        let fft = self.fft_by_size[log2n as usize].get_or_insert_with(|| FftPlan::new(log2n));
        for (grain, spectrum) in grains.iter().zip(self.spectra.iter_mut()) {
            fft.forward(&grain.samples[..n], &mut spectrum[..=nyquist]);
        }
        let n_channels = grains.len();
        // The magnitude spectrum below the Nyquist bin, averaged over channels (DC excluded).
        let magnitudes = &mut self.magnitudes[..nyquist];
        magnitudes.fill(0.0);
        for spectrum in &self.spectra[..n_channels] {
            for (m, z) in magnitudes[1..].iter_mut().zip(&spectrum[1..nyquist]) {
                *m += z.norm();
            }
        }
        if n_channels >= 2 {
            let scale = (n_channels as f32).recip();
            for m in magnitudes.iter_mut() {
                *m *= scale;
            }
        }
        let bin_hz = g.src_sr as f32 / n as f32;
        let factors = self.shaper.factors(magnitudes, &FormantShift { f0: g.f0, formant: g.formant, bin_hz });
        for spectrum in &mut self.spectra[..n_channels] {
            for (z, &f) in spectrum.iter_mut().zip(factors) {
                *z *= f;
            }
            // The factors zero DC; the Nyquist bin, which they do not reach, is zeroed too.
            spectrum[nyquist] = Complex32::ZERO;
        }
        for (grain, spectrum) in grains.iter_mut().zip(self.spectra.iter_mut()) {
            fft.inverse(&mut spectrum[..=nyquist], &mut grain.samples[..n]);
        }
        n
    }
}

/// One channel of [`GrainBuffers`].
#[derive(Clone)]
struct GrainChannel {
    samples: Vec<f32>,
    /// Every sample at or after this index is zero.
    zero_from: usize,
}

/// Per-channel grain buffers, tracking how much of each may be non-zero.
pub(super) struct GrainBuffers {
    channels: Vec<GrainChannel>,
}

impl GrainBuffers {
    pub(super) fn new(n_channels: usize) -> Self {
        let channel = GrainChannel { samples: vec![0.0f32; GRAIN_BUF_LEN + PADDING], zero_from: 0 };
        GrainBuffers { channels: vec![channel; n_channels] }
    }

    pub(super) fn channel(&self, ch: usize) -> &[f32] {
        &self.channels[ch].samples
    }

    pub(super) fn channels(&self) -> impl Iterator<Item = &[f32]> {
        self.channels.iter().map(|channel| &channel.samples[..])
    }

    /// Zeroes channel `ch` and returns it, for the caller to write its first `len` samples.
    pub(super) fn zeroed(&mut self, ch: usize, len: usize) -> &mut [f32] {
        let GrainChannel { samples, zero_from } = &mut self.channels[ch];
        if *zero_from <= GRAIN_BUF_LEN {
            samples[..*zero_from].fill(0.0);
            *zero_from = 0;
        } else {
            samples[..GRAIN_BUF_LEN].fill(0.0);
        }
        *zero_from = (*zero_from).max(len);
        samples
    }

    /// Records that every channel was written up to `end`.
    fn mark_written(&mut self, end: usize) {
        for channel in &mut self.channels {
            channel.zero_from = channel.zero_from.max(end);
        }
    }
}

#[derive(Clone, Copy)]
struct FormantShift {
    f0: f32,
    formant: f32,
    /// Width of one FFT bin, in Hz.
    bin_hz: f32,
}

/// Per-bin gains that move a harmonic envelope by a formant factor: each harmonic's Hann lobe gets
/// the envelope at its shifted frequency over that at the harmonic.
struct FormantShaper {
    shaped: Vec<f32>,
    lobe: Vec<f32>,
    factors: Vec<f32>,
}

impl FormantShaper {
    fn new() -> Self {
        FormantShaper { shaped: vec![0.0; MAX_GRAIN_FFT], lobe: Vec::new(), factors: vec![0.0; MAX_GRAIN_FFT] }
    }

    /// The gain of each bin of magnitude spectrum `m`.
    fn factors(&mut self, m: &[f32], shift: &FormantShift) -> &[f32] {
        let lobes = Lobes::new(m, shift);
        let n_bins = m.len();
        let harmonics = ((n_bins as f32 * lobes.inv_spacing).ceil() as i32).min(MAX_HARMONICS);
        let sum_m: f64 = m[1..].iter().map(|&v| f64::from(v)).sum();
        let shaped = &mut self.shaped[..n_bins];
        shaped.fill(0.0);
        self.lobe.clear();
        self.lobe.resize(lobes.width, 0.0);
        for h in 0..=harmonics {
            let center = lobes.spacing * h as f32;
            let first_bin = lobes.first_bin(center);
            let mut lobe_sum = 0.0f32;
            for (b, slot) in (first_bin..).zip(self.lobe.iter_mut()) {
                let v = lobes.weight(b, center);
                *slot = v;
                lobe_sum += v;
            }
            // The envelope at the shifted frequency over the envelope at the harmonic.
            let gain = if lobe_sum >= f32::MIN_POSITIVE { lobes.sum(center * shift.formant) / lobe_sum } else { 1.0 };
            for (b, &v) in (first_bin..).zip(&self.lobe) {
                if let Some(b) = lobes.bin(b) {
                    shaped[b] += gain * v;
                }
            }
        }
        let sum_shaped: f64 = shaped[1..].iter().map(|&v| f64::from(v)).sum();
        let norm = if sum_shaped >= f64::from(f32::MIN_POSITIVE) { (sum_m / sum_shaped) as f32 } else { 1.0 };
        let norm = norm.min(MAX_NORM);
        let factors = &mut self.factors[..n_bins];
        for ((f, &s), &v) in factors.iter_mut().zip(shaped.iter()).zip(m) {
            let ratio = if v >= f32::MIN_POSITIVE { s / v } else { 1.0 };
            *f = if s < f32::MIN_POSITIVE { 0.0 } else { ratio * norm };
        }
        factors
    }
}

/// The harmonic lobes of a magnitude spectrum: Hann windows one harmonic spacing wide on each side.
struct Lobes<'a> {
    m: &'a [f32],
    hann: &'static [f32],
    /// Harmonic spacing, in bins.
    spacing: f32,
    inv_spacing: f32,
    /// Bins on each side of a lobe's center bin, and the lobe's width in bins.
    half_width: i64,
    width: usize,
}

impl<'a> Lobes<'a> {
    fn new(m: &'a [f32], shift: &FormantShift) -> Self {
        let spacing = shift.f0 / shift.bin_hz;
        let half_width = spacing.ceil() as i64;
        Lobes {
            m,
            hann: &tables().hann,
            spacing,
            inv_spacing: spacing.recip(),
            half_width,
            width: usize::try_from(2 * half_width + 1).unwrap_or(0),
        }
    }

    /// Bin `b` as an index, if it is in the spectrum above DC.
    fn bin(&self, b: i64) -> Option<usize> {
        usize::try_from(b).ok().filter(|&i| i > 0 && i < self.m.len())
    }

    /// The first bin of the lobe at `center`, negative for a lobe reaching below DC.
    fn first_bin(&self, center: f32) -> i64 {
        center.round() as i64 - self.half_width
    }

    /// Hann-weighted magnitude of bin `b` in the lobe at `center` (0 outside it and at DC).
    fn weight(&self, b: i64, center: f32) -> f32 {
        if let Some(i) = self.bin(b) {
            let d = (b as f32 - center).abs();
            if d < self.spacing {
                return hann_rise(self.hann, 1.0 - self.inv_spacing * d) * self.m[i];
            }
        }
        0.0
    }

    /// The summed weights of the lobe at `center`.
    fn sum(&self, center: f32) -> f32 {
        (self.first_bin(center)..).take(self.width).map(|b| self.weight(b, center)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn half_windows_follow_the_hann_shape_and_rise_and_fall_to_one() {
        let t = tables();
        for len in [3, 40, 100, 147, 441, 1000, 4096] {
            let (mut rise, mut fall) = (vec![1.0f32; len], vec![1.0f32; len]);
            apply_half_window(&mut rise, &t.hann, 0);
            apply_half_window(&mut fall, &t.hann, HALF_WINDOW);
            for (i, (&r, &f)) in rise.iter().zip(&fall).enumerate() {
                let want = (FRAC_PI_2 * i as f64 / len as f64).sin().powi(2);
                assert!((f64::from(r) - want).abs() < 1e-6, "len {len} sample {i}: {r} vs {want}");
                assert!((f64::from(r + f) - 1.0).abs() < 1e-6, "len {len} sample {i}: rise and fall sum to one");
            }
        }
        // Between entries too, and held beyond the ends.
        let u = 0.3f32 + 0.5 / HALF_WINDOW as f32;
        let want = (FRAC_PI_2 * f64::from(u)).sin().powi(2);
        assert!((f64::from(hann_rise(&t.hann, u)) - want).abs() < 1e-6);
        assert_eq!((hann_rise(&t.hann, -0.1), hann_rise(&t.hann, 1.1)), (0.0, 1.0));
    }
}
