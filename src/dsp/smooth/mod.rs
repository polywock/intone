//! Smoothing filters over curves: a one-pole low-pass, Hann and cosine FIR windows, and a shelving
//! biquad.

use super::tables::hann_table_normalized;

/// Curve extension past its ends for the one-pole smoother (apart from [`FirEdge`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PoleEdge {
    /// Zeros.
    Zero,
    /// The end sample, repeated.
    Hold,
    /// The curve point-reflected about its end sample: `x[0] + (x[0] - x[k])`.
    Odd,
    /// Fixed values before and after the curve.
    Given { pre: f64, post: f64 },
}

/// Curve extension past its ends for the FIR smoothers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FirEdge {
    /// Zeros.
    Zero,
    /// The end sample, repeated.
    Hold,
    /// The curve point-reflected about its end sample: `x[0] + (x[0] - x[k])`.
    Odd,
    /// The curve repeated periodically.
    Circular,
}

/// Which way a one-pole smoother runs over a curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Passes {
    /// Forward only (causal, with phase lag).
    Forward,
    /// Forward and back, cancelling the phase lag.
    ForwardBackward,
}

/// One-pole low-pass of `x` with time constant `t` samples (coefficient `exp(-2.5 / t)`). Returns
/// `x` unchanged if `t` or the coefficient is below the smallest normal `f64`.
pub(crate) fn smooth_one_pole(x: &[f64], t: f64, edge: PoleEdge, passes: Passes) -> Vec<f64> {
    let mut y = x.to_vec();
    if y.is_empty() || t < f64::MIN_POSITIVE {
        return y;
    }
    let a = (-2.5 / t).exp();
    if a < f64::MIN_POSITIVE {
        return y;
    }
    one_pole_inplace(&mut y, a, edge, passes);
    y
}

/// [`smooth_one_pole`] in place with coefficient `a`.
///
/// Pads one time constant on each side per `edge`; the backward pass starts from the trailing
/// pad's end.
fn one_pole_inplace(x: &mut [f64], a: f64, edge: PoleEdge, passes: Passes) {
    let n = x.len();
    if n == 0 {
        return;
    }
    // `as` maps the NaN and negative time constants of coefficients outside (0, 1) to 0.
    let pad_len = ((-2.5 / a.ln()) as usize).max(1);
    let last = n - 1;
    let mut pre = vec![0.0; pad_len];
    let mut post = vec![0.0; pad_len];
    match edge {
        PoleEdge::Hold => {
            pre.fill(x[0]);
            post.fill(x[last]);
        }
        PoleEdge::Given { pre: before, post: after } => {
            pre.fill(before);
            post.fill(after);
        }
        PoleEdge::Odd => {
            for j in 0..pad_len {
                let (inner_first, inner_last) = (x[(j + 1).min(last)], x[last.saturating_sub(j + 1)]);
                pre[pad_len - 1 - j] = x[0] + (x[0] - inner_first);
                post[j] = x[last] + (x[last] - inner_last);
            }
        }
        PoleEdge::Zero => {}
    }
    let step = |y: f64, v: f64| v + (y - v) * a;
    let mut y = pre[0];
    for &v in &pre[1..] {
        y = step(y, v);
    }
    for v in x.iter_mut().chain(post.iter_mut()) {
        y = step(y, *v);
        *v = y;
    }
    if passes == Passes::ForwardBackward {
        for &v in post.iter().rev() {
            y = step(y, v);
        }
        for v in x.iter_mut().rev() {
            y = step(y, *v);
            *v = y;
        }
    }
}

/// Smooths `x` with a normalized Hann window of `2 * round(t) + 1` taps (at most 255). A `t`
/// below 1, or NaN, returns `x` unchanged.
pub(crate) fn smooth_hann(x: &[f64], t: f64, edge: FirEdge) -> Vec<f64> {
    if x.is_empty() || t < 1.0 {
        return x.to_vec();
    }
    let half_width = (t.round() as usize).min(127);
    let table = hann_table_normalized(2 * half_width + 2);
    fir_with_edges(x, &table[1..], half_width, edge)
}

/// Smooths `x` with a quarter-cosine window of `2 * round(t) + 1` taps, zero at `t` from the
/// centre. A `t` below 1, or NaN, returns `x` unchanged.
pub(crate) fn smooth_cos(x: &[f64], t: f64, edge: FirEdge) -> Vec<f64> {
    if x.is_empty() || t < 1.0 {
        return x.to_vec();
    }
    let half_width = t.round() as usize;
    let step = std::f64::consts::FRAC_PI_2 / t;
    let mut kernel = vec![0.0; 2 * half_width + 1];
    kernel[half_width] = 1.0;
    for i in 1..=half_width {
        let v = (step * i as f64).cos();
        kernel[half_width + i] = v;
        kernel[half_width - i] = v;
    }
    let total: f64 = kernel.iter().sum();
    for v in &mut kernel {
        *v /= total;
    }
    fir_with_edges(x, &kernel, half_width, edge)
}

/// Convolves `x` with a centered `kernel` of `2 * h + 1` taps, padding `h` samples at each end.
fn fir_with_edges(x: &[f64], kernel: &[f64], h: usize, edge: FirEdge) -> Vec<f64> {
    let n = x.len();
    let (x0, xl) = (x[0], x[n - 1]);
    let mut pad = vec![0.0; n + 2 * h];
    pad[h..h + n].copy_from_slice(x);
    match edge {
        FirEdge::Zero => {}
        FirEdge::Odd => {
            // The trailing pad starts as the held end sample, which a one-sample curve reads first.
            pad[h + n..].fill(xl);
            for k in 1..=h {
                let a = pad[h + k];
                pad[h - k] = x0 + (x0 - a);
                let b = pad[h + n - 1 - k];
                pad[h + n - 1 + k] = xl + (xl - b);
            }
        }
        FirEdge::Circular => {
            for k in 1..=h {
                pad[h - k] = pad[h + n - k];
                pad[h + n - 1 + k] = pad[h + k - 1];
            }
        }
        FirEdge::Hold => {
            pad[..h].fill(x0);
            pad[h + n..].fill(xl);
        }
    }
    // Tap by tap over the whole output, so that the inner loop vectorizes.
    let mut y = vec![0.0; n];
    for (j, &k) in kernel.iter().enumerate() {
        for (yi, &v) in y.iter_mut().zip(&pad[j..j + n]) {
            *yi += v * k;
        }
    }
    y
}

/// Which band a [`Shelf`] changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShelfKind {
    /// Changes the band below the corner.
    Low,
    /// Changes the band above the corner.
    High,
}

/// An RBJ cookbook shelf filter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shelf {
    /// Which band it changes.
    pub(crate) kind: ShelfKind,
    /// Gain of the shelved band, dB.
    pub(crate) gain_db: f64,
    /// Corner frequency, Hz (capped at Nyquist).
    pub(crate) corner_hz: f64,
    /// Quality factor.
    pub(crate) q: f64,
}

impl Shelf {
    /// `x` at `rate` Hz, filtered forward and backward, so the gain applies twice and the phase
    /// cancels.
    pub(crate) fn apply(&self, x: &[f64], rate: f64) -> Vec<f64> {
        let mut out = x.to_vec();
        let filter = self.biquad(rate);
        filter.run(out.iter_mut());
        filter.run(out.iter_mut().rev());
        out
    }

    /// [`Shelf::apply`] to audio samples, filtered in `f64`.
    pub(crate) fn apply_to_audio(&self, x: &[f32], rate: f64) -> Vec<f32> {
        let wide: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        self.apply(&wide, rate).into_iter().map(|v| v as f32).collect()
    }

    /// The cookbook biquad at `rate` Hz.
    fn biquad(&self, rate: f64) -> Biquad {
        let Shelf { kind, gain_db, corner_hz, q } = *self;
        let corner = corner_hz.min(0.5 * rate);
        let a = 10f64.powf(gain_db / 40.0);
        let (sin, cos) = (std::f64::consts::TAU * corner / rate).sin_cos();
        // 2 * sqrt(A) * alpha, with the cookbook's alpha = sin(w0) / (2 Q).
        let alpha_term = sin * (a.sqrt() / q);
        let (ap1, am1) = (a + 1.0, a - 1.0);
        let (b0, b1, b2, a0, a1, a2) = match kind {
            ShelfKind::Low => (
                a * (ap1 - cos * am1 + alpha_term),
                2.0 * a * (am1 - cos * ap1),
                a * (ap1 - cos * am1 - alpha_term),
                ap1 + cos * am1 + alpha_term,
                -2.0 * (am1 + cos * ap1),
                ap1 + cos * am1 - alpha_term,
            ),
            ShelfKind::High => (
                a * (ap1 + cos * am1 + alpha_term),
                -2.0 * a * (am1 + cos * ap1),
                a * (ap1 + cos * am1 - alpha_term),
                ap1 - cos * am1 + alpha_term,
                2.0 * (am1 - cos * ap1),
                ap1 - cos * am1 - alpha_term,
            ),
        };
        Biquad { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }
}

/// A direct-form-I biquad with `a0` normalized to 1.
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Biquad {
    /// Filters `samples` in place, in iteration order, from a zero state.
    fn run<'a>(&self, samples: impl Iterator<Item = &'a mut f64>) {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
        for v in samples {
            let x = *v;
            let y = self.b0 * x + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2;
            *v = y;
            (x2, x1, y2, y1) = (x1, x, y1, y);
        }
    }
}

#[cfg(test)]
mod tests;
