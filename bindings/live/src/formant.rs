//! Shift the spectral envelope, leaving the harmonic frequencies in place.
//! Pack L + iR into one FFT. Applying the same real gain to each conjugate
//! pair preserves stereo phase, including anti-phase inputs.
use rustfft::{Fft, FftDirection, algorithm::Radix4, num_complex::Complex32};
use std::f32::consts::TAU;

const N: usize = 1024;
const HALF: usize = N / 2;
const HOP: usize = N / 4;
/// How many frames later it gives back what it's given.
pub(super) const DELAY: usize = N;
type Spectrum = [f32; HALF + 1];

pub(super) struct Formant {
    fft: Radix4<f32>,
    inverse: Radix4<f32>,
    input: Vec<Complex32>,
    output: Vec<Complex32>,
    frame: Vec<Complex32>,
    scratch: Vec<Complex32>,
    window: Vec<f32>,
    cursor: usize,
    bin_hz: f64,
}

impl Formant {
    pub(super) fn new(rate: u32) -> Self {
        let fft = Radix4::new(N, FftDirection::Forward);
        let inverse = Radix4::new(N, FftDirection::Inverse);
        let scratch = vec![Complex32::default(); fft.get_inplace_scratch_len().max(inverse.get_inplace_scratch_len())];
        Self {
            fft,
            inverse,
            scratch,
            input: vec![Complex32::default(); N],
            output: vec![Complex32::default(); N],
            frame: vec![Complex32::default(); N],
            window: (0..N).map(|i| 0.5 - 0.5 * (TAU * i as f32 / N as f32).cos()).collect(),
            cursor: 0,
            bin_hz: f64::from(rate) / N as f64,
        }
    }

    pub(super) fn process(&mut self, audio: &mut [f32], cents: f64, hz: Option<f64>) {
        for pair in audio.as_chunks_mut::<2>().0 {
            self.input[self.cursor] = Complex32::new(pair[0], pair[1]);
            let out = std::mem::take(&mut self.output[self.cursor]);
            pair[0] = out.re;
            pair[1] = out.im;
            self.cursor = (self.cursor + 1) % N;
            if self.cursor.is_multiple_of(HOP) {
                self.render(cents, hz);
            }
        }
    }

    fn render(&mut self, cents: f64, hz: Option<f64>) {
        // Four overlapping squared Hann windows sum to 1.5. Unvoiced frames
        // take the same path and delay without changing consonants.
        let shift = cents != 0.0 && hz.is_some();
        for i in 0..N {
            self.frame[i] = self.input[(self.cursor + i) % N] * self.window[i];
        }
        if let Some(f0) = hz.filter(|_| shift) {
            self.fft.process_with_scratch(&mut self.frame, &mut self.scratch);
            self.warp(cents, f0);
            self.inverse.process_with_scratch(&mut self.frame, &mut self.scratch);
        }
        let norm = if shift { 1.0 / (1.5 * N as f32) } else { 1.0 / 1.5 };
        for i in 0..N {
            self.output[(self.cursor + i) % N] += self.frame[i] * (norm * self.window[i]);
        }
    }

    fn warp(&mut self, cents: f64, hz: f64) {
        let mag: Spectrum =
            std::array::from_fn(|i| (self.frame[i].norm_sqr() + self.frame[(N - i) % N].norm_sqr()).sqrt());
        // Smooth across about one harmonic spacing twice, suppressing the
        // individual peaks that otherwise make a shifted vowel whistle.
        let radius = (0.6 * hz / self.bin_hz).round().clamp(2.0, 24.0) as usize;
        let env = smooth(&smooth(&mag, radius), radius);
        let floor = env.iter().copied().fold(0.0_f32, f32::max) * 0.008 + 1e-8;
        let stretch = (-cents as f32 / 1200.0).exp2();
        let mut gains = [1.0; HALF + 1];
        let mut before = 0.0;
        let mut after = 0.0;
        for i in 1..HALF {
            let source = (i as f32 * stretch).min(HALF as f32);
            let j = (source as usize).min(HALF - 1);
            let target = env[j] + (source - j as f32) * (env[j + 1] - env[j]);
            let gain = ((target + floor) / (env[i] + floor)).clamp(0.18, 5.5);
            let weight = ((9000.0 - i as f64 * self.bin_hz) / 3000.0).clamp(0.0, 1.0) as f32;
            gains[i] = 1.0 + weight * (gain - 1.0);
            before += mag[i].powi(2);
            after += (mag[i] * gains[i]).powi(2);
        }
        let level = ((before + 1e-8) / (after + 1e-8)).sqrt().clamp(0.5, 1.8);
        for (i, &gain) in gains.iter().enumerate().take(HALF).skip(1) {
            self.frame[i] *= gain * level;
            self.frame[N - i] *= gain * level;
        }
    }
}

fn smooth(input: &Spectrum, radius: usize) -> Spectrum {
    let mut sum = input[..radius].iter().sum::<f32>();
    std::array::from_fn(|i| {
        if i > radius {
            sum -= input[i - radius - 1];
        }
        if i + radius <= HALF {
            sum += input[i + radius];
        }
        sum.max(0.0) / ((i + radius).min(HALF) + 1 - i.saturating_sub(radius)) as f32
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_or_unvoiced_windows_reconstruct_with_constant_delay() {
        let dry: Vec<f32> = (0..N * 10).map(|i| (i as f32 * 0.142).sin()).collect();
        for (cents, pitch) in [(0.0, Some(190.0)), (-510.0, None)] {
            let mut f = Formant::new(44100);
            let mut out = dry.clone();
            for block in out.chunks_mut(182) {
                f.process(block, cents, pitch);
            }
            assert!(out[..N * 2].iter().all(|&x| x == 0.0));
            assert!(out[N * 2..].iter().zip(&dry).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }

    #[test]
    fn it_moves_a_resonance_in_both_directions_on_a_fixed_harmonic_series() {
        // Exact FFT bins, 187.5 Hz fundamental and a broad peak around harmonic 8.
        let mut dry = vec![0.0; N * 12];
        for (i, pair) in dry.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for harmonic in 1..=18 {
                let phase = TAU * (i * 4 * harmonic) as f32 / N as f32;
                pair[0] += phase.sin() / (1.0 + ((harmonic as f32 - 8.0) / 1.5).powi(2));
            }
            pair[1] = -pair[0];
        }
        let center = |cents| {
            let mut out = dry.clone();
            Formant::new(48000).process(&mut out, cents, Some(187.5));
            let mut total = 0.0;
            let mut weighted = 0.0;
            for h in 1..=18 {
                let amplitude: f32 = out[8 * N..10 * N]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, pair)| {
                        assert!((pair[0] + pair[1]).abs() < 1e-5);
                        pair[0] * (TAU * (i * 4 * h) as f32 / N as f32).sin()
                    })
                    .sum();
                total += amplitude.powi(2);
                weighted += h as f32 * amplitude.powi(2);
            }
            weighted / total
        };
        let normal = center(0.0);
        assert!((normal - 8.0).abs() < 0.1);
        assert!(center(-540.0) < normal - 1.0);
        assert!(center(540.0) > normal + 1.0);
    }
}
