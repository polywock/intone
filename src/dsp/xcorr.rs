//! Circular cross-correlation through the FFT.

use super::fft::{Complex64, FftPlan};

/// Circular cross-correlation of two `n`-sample signals, `r[m] = sum_k a[(k + m) % n] * b[k]`.
pub(crate) struct CrossCorrelation {
    n: usize,
    fft: FftPlan<f64>,
    spectrum_a: Vec<Complex64>,
    spectrum_b: Vec<Complex64>,
    correlation: Vec<f64>,
}

impl CrossCorrelation {
    /// Plans for signals of `n` samples; `n` must be a power of two of at least 4.
    pub(crate) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4, "correlation size must be a power of two >= 4, got {n}");
        let fft = FftPlan::new(n.trailing_zeros());
        let bins = fft.bins();
        CrossCorrelation {
            n,
            fft,
            spectrum_a: vec![Complex64::ZERO; bins],
            spectrum_b: vec![Complex64::ZERO; bins],
            correlation: vec![0.0; n],
        }
    }

    /// The correlation of `a` with `b` (both exactly `n` samples) at lags `0..n`: the inverse
    /// transform of `A * conj(B)`.
    pub(crate) fn compute(&mut self, a: &[f64], b: &[f64]) -> &[f64] {
        let n = self.n;
        assert!(a.len() == n && b.len() == n, "correlation inputs must hold {n} floats");
        self.fft.forward(a, &mut self.spectrum_a);
        self.fft.forward(b, &mut self.spectrum_b);
        for (x, y) in self.spectrum_a.iter_mut().zip(&self.spectrum_b) {
            *x *= y.conj();
        }
        self.fft.inverse(&mut self.spectrum_a, &mut self.correlation);
        &self.correlation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::test_curves::curve;
    use notebend_testkit::XorShift64;
    use std::f64::consts::TAU;

    /// The sizes the tests cover: 4 to 4096.
    fn sizes() -> impl Iterator<Item = usize> {
        (2..=12).map(|lg| 1usize << lg)
    }

    fn direct(a: &[f64], b: &[f64]) -> Vec<f64> {
        let n = a.len();
        (0..n)
            .map(|m| {
                let mut acc = 0.0f64;
                for k in 0..n {
                    acc += a[(k + m) % n] * b[k];
                }
                acc
            })
            .collect()
    }

    fn norm(x: &[f64]) -> f64 {
        x.iter().map(|&v| v.powi(2)).sum::<f64>().sqrt()
    }

    /// `+1, -1, +1, ...`: a signal at the Nyquist frequency.
    fn alternating(n: usize) -> Vec<f64> {
        (0..n).map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect()
    }

    /// A unit impulse at sample `i` of `n`.
    fn unit(n: usize, i: usize) -> Vec<f64> {
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        v
    }

    /// `obj`'s correlation of `a` with `b` is the direct sum at every lag.
    fn assert_matches_direct(obj: &mut CrossCorrelation, a: &[f64], b: &[f64], what: &str) {
        let n = a.len();
        let tol = 1e-6 * norm(a) * norm(b);
        for (m, (&rm, dm)) in obj.compute(a, b).iter().zip(direct(a, b)).enumerate() {
            assert!((rm - dm).abs() <= tol, "{what} n={n} m={m}: {rm} vs direct {dm} (tol {tol:e})");
        }
    }

    #[test]
    fn nyquist_self_correlation_alternates_sign() {
        for n in [4usize, 512, 1024] {
            let alt = alternating(n);
            let r = CrossCorrelation::new(n).compute(&alt, &alt).to_vec();
            for (m, &rm) in r.iter().enumerate() {
                let want = if m % 2 == 0 { n as f64 } else { -(n as f64) };
                assert!((rm - want).abs() <= 1e-4 * n as f64, "n={n} m={m}: {rm} vs {want}");
            }
        }
    }

    #[test]
    fn cross_correlation_matches_the_direct_sum_at_every_size() {
        let mut rng = XorShift64::new(0x5eed_c0ff_ee00_0e2a);
        for n in sizes() {
            let mut obj = CrossCorrelation::new(n);
            for case in 0..if n <= 256 { 8 } else { 2 } {
                let a = curve(&mut rng, n);
                let b = curve(&mut rng, n);
                assert_matches_direct(&mut obj, &a, &b, &format!("case {case} a x b"));
                assert_matches_direct(&mut obj, &a, &a, &format!("case {case} a x a"));
                // An autocorrelation is even in the lag and largest at lag 0.
                let r = obj.compute(&a, &a).to_vec();
                let tol = 1e-6 * norm(&a).powi(2);
                for m in 1..n {
                    assert!((r[m] - r[n - m]).abs() <= tol, "N {n}: r[{m}] vs r[{}]", n - m);
                    assert!(r[m] <= r[0] + tol, "N {n}: r[{m}] above r[0]");
                }
            }
        }
    }

    #[test]
    fn impulses_correlate_at_the_lag_between_them_and_constants_at_every_lag() {
        for n in sizes() {
            let mut obj = CrossCorrelation::new(n);
            for (i, j) in [(0, 0), (1, 0), (0, n - 1), (n / 2, 3)] {
                let at = (i + n - j) % n;
                for (m, &v) in obj.compute(&unit(n, i), &unit(n, j)).iter().enumerate() {
                    let want = if m == at { 1.0 } else { 0.0 };
                    assert!((v - want).abs() < 1e-5, "N {n} impulses {i} x {j} lag {m}: {v}");
                }
            }
            let dc = vec![1.0; n];
            assert!(obj.compute(&dc, &dc).iter().all(|&v| (v - n as f64).abs() < 1e-5 * n as f64), "N {n}: dc x dc");
        }
    }

    /// Signals at the Nyquist frequency, whose bin the real FFT packs apart.
    #[test]
    fn nyquist_signals_match_the_direct_sum() {
        let mut rng = XorShift64::new(0x5eed_c0ff_ee00_0e2b);
        for n in sizes() {
            let mut obj = CrossCorrelation::new(n);
            let alt = alternating(n);
            let others = [("nyquist", alt.clone()), ("impulse", unit(n, 0)), ("last impulse", unit(n, n - 1))];
            for (what, b) in others.into_iter().chain([("dc", vec![1.0f64; n])]) {
                assert_matches_direct(&mut obj, &alt, &b, &format!("nyquist x {what}"));
            }
            assert_matches_direct(&mut obj, &unit(n, 0), &alt, "impulse x nyquist");
            let biased_alt: Vec<f64> = alt.iter().map(|&v| 0.25 + 0.75 * v + 0.1 * rng.signed()).collect();
            assert_matches_direct(&mut obj, &biased_alt, &biased_alt, "alternating + dc + noise, self");
            assert_matches_direct(&mut obj, &biased_alt, &curve(&mut rng, n), "alternating x noise");
        }
    }

    /// A periodic signal (in the first half, so it does not wrap) peaks one period on.
    #[test]
    fn a_periodic_signal_peaks_one_period_on() {
        let mut rng = XorShift64::new(0x5eed_c0ff_ee00_0e2c);
        for (n, period) in [(1024usize, 61.0f64), (2048, 97.0), (4096, 171.0)] {
            let x: Vec<f64> = (0..n)
                .map(|i| if i < n / 2 { 30.0 * (TAU * i as f64 / period).sin() + rng.signed() } else { 0.0 })
                .collect();
            let r = CrossCorrelation::new(n).compute(&x, &x).to_vec();
            let per_sample = |m: usize| r[m] / (n / 2 - m) as f64;
            let p = period.round() as usize;
            let best = (p / 2..p + p / 2).max_by(|&a, &b| per_sample(a).total_cmp(&per_sample(b))).unwrap();
            assert!(best.abs_diff(p) <= 1, "N {n} period {period}: best lag {best}");
        }
    }
}
