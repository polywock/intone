//! Autocorrelation through the power spectrum.

use super::fft::{Complex64, FftPlan};

/// Linear (zero-padded) autocorrelation of frames of up to `n` samples, with reusable buffers.
pub(crate) struct Autocorrelation {
    n: usize,
    /// Plan for `2n` points, so the circular correlation does not wrap.
    fft: FftPlan<f64>,
    padded: Vec<f64>,
    spectrum: Vec<Complex64>,
}

impl Autocorrelation {
    /// Plans for frames of up to `n` samples; `n` must be a power of two of at least 4.
    pub(crate) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4, "autocorrelation size must be a power of two >= 4, got {n}");
        let fft = FftPlan::new(n.trailing_zeros() + 1);
        let spectrum = vec![Complex64::ZERO; fft.bins()];
        Autocorrelation { n, fft, padded: vec![0.0; 2 * n], spectrum }
    }

    /// The autocorrelation of `frame` (cut or zero-padded to `n` samples) at lags `0..=n`.
    pub(crate) fn compute(&mut self, frame: &[f64]) -> &[f64] {
        let m = frame.len().min(self.n);
        self.padded[..m].copy_from_slice(&frame[..m]);
        self.padded[m..].fill(0.0);
        self.fft.forward(&self.padded, &mut self.spectrum);
        for z in &mut self.spectrum {
            *z = Complex64::new(z.norm_sqr(), 0.0);
        }
        self.fft.inverse(&mut self.spectrum, &mut self.padded);
        &self.padded[..=self.n]
    }
}

/// One-off [`Autocorrelation::compute`] of `frame` with a fresh plan of `size`: lags `0..=size`.
pub(crate) fn autocorrelation(frame: &[f64], size: usize) -> Vec<f64> {
    Autocorrelation::new(size).compute(frame).to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::test_curves::curve;
    use notebend_testkit::{XorShift64, assert_f64_eq};
    use std::f64::consts::TAU;

    /// The linear autocorrelation of `x` (cut to `n` samples) at `lag`, summed directly.
    fn direct_acf(x: &[f64], n: usize, lag: usize) -> f64 {
        let x = &x[..x.len().min(n)];
        (lag..x.len()).map(|k| x[k] * x[k - lag]).sum()
    }

    #[test]
    fn autocorrelation_matches_the_direct_sum_at_every_size() {
        let mut rng = XorShift64::new(0xdead_beef_cafe_f00d);
        for lg in 2..=13 {
            let n = 1usize << lg;
            let mut obj = Autocorrelation::new(n);
            for case in 0..if n <= 256 { 12 } else { 3 } {
                let len = if case % 3 == 0 { rng.int(0, n as i64 + 1) as usize } else { n };
                let x = curve(&mut rng, len);
                let got = obj.compute(&x).to_vec();
                assert_eq!(got.len(), n + 1);
                // A reused plan gives what a fresh one does.
                assert_f64_eq(&autocorrelation(&x, n), &got, &format!("autocorrelation N {n} case {case}"));
                let r0 = direct_acf(&x, n, 0);
                for (lag, &r) in got.iter().enumerate() {
                    let want = direct_acf(&x, n, lag);
                    assert!((r - want).abs() <= 5e-5 * r0.max(1e-30), "N {n} case {case} lag {lag}: {r} vs {want}");
                }
            }
        }
        // A frame longer than the plan is cut to it.
        let x = curve(&mut rng, 700);
        let mut acf = Autocorrelation::new(512);
        let long = acf.compute(&x).to_vec();
        assert_f64_eq(&long, acf.compute(&x[..512]), "truncated frame");
        // A periodic frame peaks again one period on.
        let period = 37.0;
        let x: Vec<f64> = (0..256).map(|i| (TAU * f64::from(i) / period).sin()).collect();
        let r = autocorrelation(&x, 256);
        let best = (19..56).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
        assert!(best.abs_diff(37) <= 1, "best lag {best}");
    }
}
