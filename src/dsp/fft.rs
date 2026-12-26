//! Real FFTs of power-of-two sizes, through `realfft`: in `f64` for the analysis, in `f32` for the
//! synthesis kernel.

use realfft::num_complex::Complex;
pub(crate) use realfft::num_complex::{Complex32, Complex64};
use realfft::{ComplexToReal, FftNum, RealFftPlanner, RealToComplex};
use std::sync::{Arc, OnceLock};

/// Largest FFT size, as a power of two.
const MAX_LOG2N: u32 = 20;
/// FFT sizes, by their power of two.
const N_SIZES: usize = MAX_LOG2N as usize + 1;

/// Forward and inverse plans of one size, shared per process.
pub(crate) struct SharedPlans<T: FftNum> {
    forward: Arc<dyn RealToComplex<T>>,
    inverse: Arc<dyn ComplexToReal<T>>,
}

/// The plans of every size, made on first use.
type PlanCache<T> = [OnceLock<SharedPlans<T>>; N_SIZES];

/// A sample type of an [`FftPlan`]: `f32` or `f64`, each with its own process-wide plans.
pub(crate) trait FftSample: FftNum {
    fn plans() -> &'static PlanCache<Self>;
}

impl FftSample for f32 {
    fn plans() -> &'static PlanCache<f32> {
        static PLANS: PlanCache<f32> = [const { OnceLock::new() }; N_SIZES];
        &PLANS
    }
}

impl FftSample for f64 {
    fn plans() -> &'static PlanCache<f64> {
        static PLANS: PlanCache<f64> = [const { OnceLock::new() }; N_SIZES];
        &PLANS
    }
}

impl<T: FftSample> SharedPlans<T> {
    /// Plans for `2^log2n` points, made on first use.
    fn get(log2n: u32) -> &'static SharedPlans<T> {
        assert!((1..=MAX_LOG2N).contains(&log2n), "FFT size 2^{log2n} is outside 2^1..=2^{MAX_LOG2N}");
        T::plans()[log2n as usize].get_or_init(|| {
            let mut planner = RealFftPlanner::new();
            let n = 1usize << log2n;
            SharedPlans { forward: planner.plan_fft_forward(n), inverse: planner.plan_fft_inverse(n) }
        })
    }
}

/// A real FFT of `n = 2^log2n` points with its work buffers.
///
/// A spectrum is the `n / 2 + 1` bins `X[0..=n / 2]` of the unnormalized DFT
/// `X[k] = sum_j x[j] e^(-2 pi i j k / n)`; [`FftPlan::inverse`] divides by `n`.
pub(crate) struct FftPlan<T: FftSample> {
    plans: &'static SharedPlans<T>,
    /// Signal buffer; `realfft` uses it as scratch.
    time: Vec<T>,
    scratch: Vec<Complex<T>>,
}

impl<T: FftSample> FftPlan<T> {
    /// A plan for `2^log2n` points (`1 <= log2n <= 20`).
    pub(crate) fn new(log2n: u32) -> Self {
        let plans = SharedPlans::get(log2n);
        let scratch_len = plans.forward.get_scratch_len().max(plans.inverse.get_scratch_len());
        FftPlan {
            plans,
            time: plans.forward.make_input_vec(),
            scratch: vec![Complex::new(T::zero(), T::zero()); scratch_len],
        }
    }

    pub(crate) fn n(&self) -> usize {
        self.time.len()
    }

    /// The bins of a spectrum: `n / 2 + 1`.
    pub(crate) fn bins(&self) -> usize {
        self.n() / 2 + 1
    }

    /// Spectrum of the `n` samples of `signal`, into `spectrum`.
    pub(crate) fn forward(&mut self, signal: &[T], spectrum: &mut [Complex<T>]) {
        self.time.copy_from_slice(signal);
        self.plans
            .forward
            .process_with_scratch(&mut self.time, spectrum, &mut self.scratch)
            .expect("the spectrum has the plan's size");
    }

    /// Signal of `spectrum` into `signal`; `spectrum` is scratch, and its DC and Nyquist imaginary
    /// parts are ignored.
    pub(crate) fn inverse(&mut self, spectrum: &mut [Complex<T>], signal: &mut [T]) {
        let n = self.n();
        assert_eq!(spectrum.len(), n / 2 + 1, "a spectrum of {n} points has {} bins", n / 2 + 1);
        spectrum[0].im = T::zero();
        spectrum[n / 2].im = T::zero();
        self.plans
            .inverse
            .process_with_scratch(spectrum, signal, &mut self.scratch)
            .expect("the signal has the plan's size");
        let scale = T::one() / T::from_usize(n).expect("an FFT size is a float");
        for v in signal.iter_mut() {
            *v = *v * scale;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize, seed: u32) -> Vec<f64> {
        let mut rng = notebend_testkit::XorShift64::new(u64::from(seed));
        (0..n).map(|_| rng.uniform(-0.5, 0.5)).collect()
    }

    /// The DFT of `x` at bin `k`, summed directly.
    fn dft(x: &[f64], k: usize) -> (f64, f64) {
        let n = x.len();
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &v) in x.iter().enumerate() {
            let a = -std::f64::consts::TAU * ((j * k) % n) as f64 / n as f64;
            re += v * a.cos();
            im += v * a.sin();
        }
        (re, im)
    }

    #[test]
    fn forward_is_the_dft_and_inverse_undoes_it() {
        for log2n in 1..=10u32 {
            let n = 1usize << log2n;
            let x = signal(n, 3 + log2n);
            let mut plan = FftPlan::new(log2n);
            let mut spectrum = vec![Complex64::ZERO; plan.bins()];
            plan.forward(&x, &mut spectrum);
            let tol = 1e-12 * n as f64;
            let close = |got: f64, want: f64, what: &str| {
                assert!((got - want).abs() < tol, "n={n} {what}: {got} vs {want}");
            };
            for (k, z) in spectrum.iter().enumerate() {
                let (re, im) = dft(&x, k);
                close(z.re, re, "re");
                close(z.im, im, "im");
            }
            let mut back = vec![0.0; n];
            plan.inverse(&mut spectrum, &mut back);
            for (&b, &v) in back.iter().zip(&x) {
                assert!((b - v).abs() < 1e-14, "n={n} round trip: {b} vs {v}");
            }
        }
    }

    #[test]
    fn f32_plans_transform_as_f64_ones_do() {
        for log2n in [1u32, 5, 10] {
            let n = 1usize << log2n;
            let x = signal(n, 7 + log2n);
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let (mut plan, mut plan32) = (FftPlan::new(log2n), FftPlan::new(log2n));
            let mut spectrum = vec![Complex64::ZERO; plan.bins()];
            let mut spectrum32 = vec![Complex32::ZERO; plan32.bins()];
            plan.forward(&x, &mut spectrum);
            plan32.forward(&x32, &mut spectrum32);
            let tol = 1e-5 * n as f64;
            for (z, z32) in spectrum.iter().zip(&spectrum32) {
                assert!((z.re - f64::from(z32.re)).abs() < tol && (z.im - f64::from(z32.im)).abs() < tol, "n={n}");
            }
            let mut back = vec![0.0f32; n];
            plan32.inverse(&mut spectrum32, &mut back);
            for (&b, &v) in back.iter().zip(&x32) {
                assert!((b - v).abs() < 1e-6, "n={n} round trip: {b} vs {v}");
            }
        }
    }

    #[test]
    fn inverse_ignores_the_imaginary_dc_and_nyquist_parts() {
        let mut plan = FftPlan::new(4);
        let x = signal(16, 5);
        let mut spectrum = vec![Complex64::ZERO; plan.bins()];
        plan.forward(&x, &mut spectrum);
        spectrum[0].im = 3.0;
        spectrum[8].im = -2.0;
        let mut back = vec![0.0; 16];
        plan.inverse(&mut spectrum, &mut back);
        for (&b, &v) in back.iter().zip(&x) {
            assert!((b - v).abs() < 1e-14, "{b} vs {v}");
        }
    }

    #[test]
    fn plans_reuse_their_buffers_across_calls() {
        let mut plan = FftPlan::new(9);
        let (a, b) = (signal(512, 1), signal(512, 2));
        let [mut fa, mut fb, mut fa2] = [(); 3].map(|()| vec![Complex64::ZERO; plan.bins()]);
        plan.forward(&a, &mut fa);
        plan.forward(&b, &mut fb);
        plan.forward(&a, &mut fa2);
        assert_eq!(fa, fa2, "a transform does not depend on the previous one");
        assert_ne!(fa, fb);
    }

    #[test]
    #[should_panic(expected = "FFT size 2^0")]
    fn plans_need_at_least_two_points() {
        let _ = FftPlan::<f64>::new(0);
    }

    #[test]
    #[should_panic(expected = "FFT size 2^21")]
    fn plans_are_limited_in_size() {
        let _ = FftPlan::<f64>::new(MAX_LOG2N + 1);
    }
}
