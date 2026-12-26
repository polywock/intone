//! Formants of one frame by linear prediction of the band below a ceiling frequency.
//!
//! Selective linear prediction: the band's autocorrelation is the cosine transform of its power,
//! and formants are the roots of the predictor polynomial.

use realfft::num_complex::Complex64;
use std::f64::consts::{PI, TAU};

/// Band top (Hz), above the five formants of an adult voice.
const CEILING_HZ: f64 = 5500.0;
/// Hz per formant: sets the predictor order (two poles per formant).
const HZ_PER_FORMANT: f64 = 1100.0;
/// Corner (Hz) of the +6 dB/octave pre-emphasis.
const PRE_EMPHASIS_HZ: f64 = 50.0;
/// Resonances within this (Hz) of 0 or the ceiling are edge artefacts, not formants.
const EDGE_HZ: f64 = 50.0;
/// Resonances wider than this (Hz) are spectral slope, not formants.
const MAX_BANDWIDTH_HZ: f64 = 700.0;
/// The formants reported: F1, F2 and F3.
pub(super) const N_FORMANTS: usize = 3;

/// The linear predictor of the band from 0 Hz to the ceiling of spectra of one size and rate.
pub(super) struct BandLpc {
    /// Band top (Hz): the frequency of its last bin.
    ceiling: f64,
    /// Pre-emphasis power gain per bin, halved at the ends (trapezoid weights).
    weight: Vec<f64>,
    /// `cos(pi j k / m)` for lag `j` up to the predictor order and bin `k` in `0..=m`, lag by lag.
    cos: Vec<f64>,
}

impl BandLpc {
    /// Predictor for `n`-point spectra at `sr` Hz; `None` if the band cannot hold three formants.
    pub(super) fn new(n: usize, sr: f64) -> Option<BandLpc> {
        let m = ((CEILING_HZ * n as f64 / sr) as usize).min(n / 2);
        let ceiling = m as f64 * sr / n as f64;
        let formants = (ceiling / HZ_PER_FORMANT).round() as usize;
        if formants < N_FORMANTS {
            return None;
        }
        let order = 2 * formants;
        // `y[i] = x[i] - a x[i - 1]` at the band's rate, twice the ceiling.
        let a = (-PI * PRE_EMPHASIS_HZ / ceiling).exp();
        let weight = (0..=m)
            .map(|k| {
                let gain = 1.0 + a * a - 2.0 * a * (PI * k as f64 / m as f64).cos();
                if k == 0 || k == m { 0.5 * gain } else { gain }
            })
            .collect();
        let cos =
            (0..=order).flat_map(|j| (0..=m).map(move |k| (PI * (j * k % (2 * m)) as f64 / m as f64).cos())).collect();
        Some(BandLpc { ceiling, weight, cos })
    }

    /// Bins of the band: the first ones of a spectrum.
    pub(super) fn bins(&self) -> usize {
        self.weight.len()
    }

    /// The three lowest formants (Hz, rising) of a frame's power spectrum over the band's bins;
    /// `None` if the fit fails or fewer than three resonances count.
    pub(super) fn formants(&self, power: &[f64]) -> Option<[f64; N_FORMANTS]> {
        let bins = self.bins();
        let weighted: Vec<f64> = power[..bins].iter().zip(&self.weight).map(|(p, w)| p * w).collect();
        let lags: Vec<f64> =
            self.cos.chunks_exact(bins).map(|cos| weighted.iter().zip(cos).map(|(p, c)| p * c).sum()).collect();
        let predictor = levinson(&lags)?;
        let mut found: Vec<f64> = roots(&predictor)?
            .into_iter()
            .filter(|z| z.im > 0.0)
            .map(|z| (z.arg() * self.ceiling / PI, -z.norm().ln() * 2.0 * self.ceiling / PI))
            .filter(|&(hz, bandwidth)| hz > EDGE_HZ && hz < self.ceiling - EDGE_HZ && bandwidth < MAX_BANDWIDTH_HZ)
            .map(|(hz, _)| hz)
            .collect();
        found.sort_unstable_by(f64::total_cmp);
        found.first_chunk::<N_FORMANTS>().copied()
    }
}

/// Levinson-Durbin predictor `a[1..=p]` of autocorrelation `r[0..=p]`, for
/// `A(z) = 1 + a[1] / z + ... + a[p] / z^p`. `None` if `r` is not a valid autocorrelation.
fn levinson(r: &[f64]) -> Option<Vec<f64>> {
    let p = r.len() - 1;
    let mut a = vec![0.0; p + 1];
    a[0] = 1.0;
    let mut error = r[0];
    for i in 1..=p {
        if error.is_nan() || error <= 0.0 || error.is_infinite() {
            return None;
        }
        let reflection = -(0..i).map(|j| a[j] * r[i - j]).sum::<f64>() / error;
        let previous = a.clone();
        for j in 1..=i {
            a[j] = previous[j] + reflection * previous[i - j];
        }
        error *= 1.0 - reflection * reflection;
    }
    a.iter().all(|v| v.is_finite()).then(|| a.split_off(1))
}

/// The value and the derivative at `z` of the monic polynomial `z^p + c[0] z^(p-1) + ... + c[p-1]`.
fn evaluate(c: &[f64], z: Complex64) -> (Complex64, Complex64) {
    let (mut value, mut derivative) = (Complex64::ONE, Complex64::ZERO);
    for &coefficient in c {
        derivative = derivative * z + value;
        value = value * z + coefficient;
    }
    (value, derivative)
}

/// Roots of the monic polynomial with coefficients `c`, by Aberth's iteration; `None` if it does
/// not settle.
fn roots(c: &[f64]) -> Option<Vec<Complex64>> {
    /// Far more than a predictor-degree polynomial needs (about 20).
    const MAX_ITERATIONS: usize = 200;
    /// Iteration stops when every root's step is shorter than this.
    const SETTLED: f64 = 1e-12;
    let p = c.len();
    // Starting points on a circle inside the unit circle, at asymmetric angles.
    let mut z: Vec<Complex64> = (0..p).map(|k| Complex64::from_polar(0.9, TAU * k as f64 / p as f64 + 0.4)).collect();
    for _ in 0..MAX_ITERATIONS {
        let mut longest = 0.0f64;
        for k in 0..p {
            let (value, derivative) = evaluate(c, z[k]);
            let newton = value / derivative;
            let repulsion: Complex64 = (0..p).filter(|&j| j != k).map(|j| (z[k] - z[j]).inv()).sum();
            let step = newton / (Complex64::ONE - newton * repulsion);
            if !step.is_finite() {
                // On a root the Newton step is 0 and the root stays; other non-finite steps fail.
                if value.norm() == 0.0 {
                    continue;
                }
                return None;
            }
            z[k] -= step;
            longest = longest.max(step.norm());
        }
        if longest < SETTLED {
            return Some(z);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    /// Predictor order: one less than its lags.
    fn order(lpc: &BandLpc) -> usize {
        lpc.cos.len() / lpc.bins() - 1
    }

    /// Coefficients of the monic polynomial with roots `z`.
    fn polynomial(z: &[Complex64]) -> Vec<f64> {
        let mut c = vec![Complex64::ONE];
        for &root in z {
            c.push(Complex64::ZERO);
            for i in (1..c.len()).rev() {
                c[i] = c[i] - root * c[i - 1];
            }
        }
        assert!(c.iter().all(|v| v.im.abs() < 1e-9), "the roots are not conjugate pairs");
        c[1..].iter().map(|v| v.re).collect()
    }

    /// `pairs` conjugate pairs of roots inside the unit circle.
    fn random_roots(rng: &mut XorShift64, pairs: usize) -> Vec<Complex64> {
        (0..pairs)
            .flat_map(|_| {
                let z = Complex64::from_polar(rng.uniform(0.5, 0.99), rng.uniform(0.05, 3.0));
                [z, z.conj()]
            })
            .collect()
    }

    fn sorted(mut z: Vec<Complex64>) -> Vec<Complex64> {
        z.sort_unstable_by(|a, b| a.arg().total_cmp(&b.arg()));
        z
    }

    #[test]
    fn roots_are_the_roots_the_polynomial_was_built_from() {
        let mut rng = XorShift64::new(0x5eed_0f0a);
        for case in 0..200 {
            let want = sorted(random_roots(&mut rng, 1 + case % 6));
            let got = sorted(roots(&polynomial(&want)).unwrap_or_else(|| panic!("case {case} did not settle")));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).norm() < 1e-6, "case {case}: {g} vs {w}");
            }
        }
        // Real roots, and a root at the starting radius.
        let real = [0.5, -0.25, 0.9, 0.0].map(|re| Complex64::new(re, 0.0));
        let mut got: Vec<f64> = roots(&polynomial(&real)).unwrap().iter().map(|z| z.re).collect();
        got.sort_unstable_by(f64::total_cmp);
        for (g, w) in got.iter().zip([-0.25, 0.0, 0.5, 0.9]) {
            assert!((g - w).abs() < 1e-9, "{g} vs {w}");
        }
        assert_eq!(roots(&[f64::NAN, 1.0]), None);
    }

    /// The autocorrelation at lags `0..=p` of the impulse response of `1 / A(z)`.
    fn all_pole_autocorrelation(a: &[f64], p: usize) -> Vec<f64> {
        let mut h = vec![0.0f64; 20_000];
        for i in 0..h.len() {
            let fed_back: f64 = a.iter().enumerate().take(i).map(|(j, c)| c * h[i - 1 - j]).sum();
            h[i] = f64::from(u8::from(i == 0)) - fed_back;
        }
        (0..=p).map(|lag| (lag..h.len()).map(|i| h[i] * h[i - lag]).sum()).collect()
    }

    #[test]
    fn levinson_recovers_an_all_pole_filter_from_its_autocorrelation() {
        let mut rng = XorShift64::new(0x5eed_0f0b);
        for case in 0..40 {
            // Poles well inside the unit circle, so the impulse response ends within the buffer.
            let poles: Vec<Complex64> =
                random_roots(&mut rng, 1 + case % 5).iter().map(|z| z.scale(0.95 / 0.99)).collect();
            let want = polynomial(&poles);
            let got = levinson(&all_pole_autocorrelation(&want, want.len())).unwrap();
            // Close poles make the fit ill-conditioned.
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5 * (1.0 + w.abs()), "case {case}: {got:?} vs {want:?}");
            }
        }
        assert_eq!(levinson(&[0.0, 0.0, 0.0]), None, "no power");
        assert_eq!(levinson(&[f64::NAN, 0.0]), None);
        assert_eq!(levinson(&[1.0, 2.0, 0.0]), None, "not an autocorrelation");
    }

    /// Power at `hz` of resonances `(frequency, bandwidth)`, before pre-emphasis.
    fn resonance_power(hz: f64, ceiling: f64, formants: &[(f64, f64)]) -> f64 {
        let z = Complex64::from_polar(1.0, PI * hz / ceiling);
        let a = (-PI * PRE_EMPHASIS_HZ / ceiling).exp();
        let mut power = 1.0 / (Complex64::ONE - z.inv() * a).norm_sqr();
        for &(f, bandwidth) in formants {
            let pole = Complex64::from_polar((-PI * bandwidth / (2.0 * ceiling)).exp(), PI * f / ceiling);
            power /= ((z - pole) * (z - pole.conj())).norm_sqr();
        }
        power
    }

    #[test]
    fn formants_are_the_resonances_of_an_all_pole_spectrum() {
        let vowels: [[(f64, f64); 5]; 3] = [
            [(730.0, 70.0), (1090.0, 90.0), (2440.0, 120.0), (3400.0, 150.0), (4300.0, 200.0)],
            [(280.0, 70.0), (2250.0, 90.0), (2900.0, 120.0), (3500.0, 150.0), (4300.0, 200.0)],
            [(310.0, 70.0), (870.0, 90.0), (2240.0, 120.0), (3300.0, 150.0), (4300.0, 200.0)],
        ];
        for (n, sr) in [(2048, 44_100.0), (2048, 48_000.0), (4096, 96_000.0), (1024, 16_000.0), (1024, 11_000.0)] {
            let lpc = BandLpc::new(n, sr).unwrap();
            assert_eq!((order(&lpc), lpc.bins()), (10, (5500.0 * n as f64 / sr) as usize + 1), "{sr} Hz");
            for vowel in &vowels {
                let power: Vec<f64> =
                    (0..lpc.bins()).map(|k| resonance_power(k as f64 * sr / n as f64, lpc.ceiling, vowel)).collect();
                let got = lpc.formants(&power).unwrap();
                for (g, (want, _)) in got.iter().zip(vowel) {
                    assert!((g - want).abs() < 0.01 * want, "{sr} Hz: {got:?} vs {vowel:?}");
                }
            }
            assert_eq!(lpc.formants(&vec![0.0; lpc.bins()]), None, "an empty band");
        }
    }

    #[test]
    fn the_band_follows_the_sample_rate() {
        // Below 11 kHz the band ends at Nyquist, with fewer formants.
        let narrow = BandLpc::new(512, 8000.0).unwrap();
        assert_eq!((narrow.ceiling, order(&narrow), narrow.bins()), (4000.0, 8, 257));
        assert!(BandLpc::new(512, 4000.0).is_none(), "2 kHz holds no three formants");
        // Wide resonances and edge ones are not formants.
        let lpc = BandLpc::new(2048, 44_100.0).unwrap();
        let spectrum = |formants: &[(f64, f64)]| -> Vec<f64> {
            (0..lpc.bins()).map(|k| resonance_power(k as f64 * 44_100.0 / 2048.0, lpc.ceiling, formants)).collect()
        };
        let wide = [(500.0, 60.0), (1500.0, 1500.0), (2500.0, 90.0), (3500.0, 120.0), (4500.0, 150.0)];
        let got = lpc.formants(&spectrum(&wide)).unwrap();
        for (g, want) in got.iter().zip([500.0, 2500.0, 3500.0]) {
            assert!((g - want).abs() < 0.02 * want, "{got:?}");
        }
        let few = [(500.0, 60.0), (1500.0, 1500.0), (2500.0, 90.0), (3500.0, 2000.0), (4500.0, 2000.0)];
        assert_eq!(lpc.formants(&spectrum(&few)), None, "two formants are not three");
    }
}
