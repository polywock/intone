//! Window and ramp tables: Hann windows and the raised-cosine fade table.

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

/// An `n`-point periodic Hann window starting at its zero: `(1 + cos(-pi + 2 pi k / n)) / 2`.
pub(crate) fn hann_table(n: usize) -> Vec<f64> {
    let step = TAU / n as f64;
    (0..n).map(|k| 0.5 * (1.0 + (k as f64 * step - PI).cos())).collect()
}

/// [`hann_table`] scaled to sum to 1.
pub(super) fn hann_table_normalized(n: usize) -> Vec<f64> {
    let mut v = hann_table(n);
    let inv = 1.0 / v.iter().sum::<f64>();
    for e in &mut v {
        *e *= inv;
    }
    v
}

/// [`hann_table`] with a trailing zero: `n + 1` entries.
pub(crate) fn hann_with_zero(n: usize) -> Vec<f64> {
    let mut w = hann_table(n);
    w.push(0.0);
    w
}

/// Points in the shared raised-cosine table (plus its trailing zero).
const RAISED_COSINE_LEN: usize = 16384;
/// Steps of [`cosine_ramp`] from 0 to 1.
const RAMP_STEPS: usize = RAISED_COSINE_LEN / 2;

/// The shared 16384-point [`hann_with_zero`] table, built once.
pub(crate) fn raised_cosine_table() -> &'static [f64] {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| hann_with_zero(RAISED_COSINE_LEN))
}

/// Raised-cosine fade: maps `x` in `[0, 1]` to the nearest of 8192 steps of the table's rising
/// half; clamped outside, 0 for NaN.
pub(crate) fn cosine_ramp(x: &[f64]) -> Vec<f64> {
    let table = raised_cosine_table();
    let steps = RAMP_STEPS as f64;
    // `as usize` maps a NaN step to 0.
    x.iter().map(|&v| table[(v * steps).round().clamp(0.0, steps) as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    #[test]
    fn hann_tables_rise_from_zero_to_one_and_back() {
        let w = hann_table(8);
        let want = [0.0, 0.146_446_6, 0.5, 0.853_553_4, 1.0, 0.853_553_4, 0.5, 0.146_446_6];
        for (k, (&got, &want)) in w.iter().zip(&want).enumerate() {
            assert!((got - want).abs() < 1e-7, "tap {k}: {got} vs {want}");
        }
        let n = hann_table_normalized(64);
        assert!((n.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let t = raised_cosine_table();
        assert_eq!((t.len(), t[0], t[RAMP_STEPS], t[RAISED_COSINE_LEN]), (16385, 0.0, 1.0, 0.0));
    }

    #[test]
    fn cosine_ramp_clamps_to_the_table_ends() {
        let r = cosine_ramp(&[f64::NAN, f64::NEG_INFINITY, -0.5, 0.0, 0.5, 1.0, 2.0, f64::INFINITY]);
        assert_eq!(r, [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
    }

    /// The `n`-point periodic Hann window in closed form.
    fn hann(n: usize) -> Vec<f64> {
        (0..n).map(|k| 0.5 * (1.0 - (TAU * k as f64 / n as f64).cos())).collect()
    }

    const SIZES: [usize; 20] = [1, 2, 3, 4, 5, 6, 10, 16, 64, 100, 128, 200, 255, 256, 257, 511, 512, 1000, 2048, 4096];

    #[test]
    fn hann_tables_follow_the_closed_form() {
        for n in SIZES {
            let w = hann_table(n);
            assert_eq!(w.len(), n);
            assert_eq!(w[0], 0.0, "n {n}: a periodic Hann window starts at its zero");
            for (k, (&got, want)) in w.iter().zip(hann(n)).enumerate() {
                assert!((got - want).abs() < 1e-12, "n {n} tap {k}: {got} vs {want}");
            }
            for k in 1..n {
                assert!((w[k] - w[n - k]).abs() < 1e-12, "n {n}: tap {k} vs {}", n - k);
            }
            if n >= 2 {
                let sum: f64 = w.iter().sum();
                assert!((sum - n as f64 / 2.0).abs() < 1e-12 * n as f64, "n {n}: sum {sum}");
                let normalized = hann_table_normalized(n);
                assert!((normalized.iter().sum::<f64>() - 1.0).abs() < 1e-12, "n {n}: normalized sum");
                for (k, (&v, &raw)) in normalized.iter().zip(&w).enumerate() {
                    let want = raw / sum;
                    assert!((v - want).abs() < 1e-15, "n {n} tap {k}: {v} vs {want}");
                }
            }
        }
        let z = hann_with_zero(10);
        assert_eq!((z.len(), z[10]), (11, 0.0));
        assert_eq!(z[..10], hann_table(10)[..]);
        assert_eq!(raised_cosine_table(), &hann_with_zero(16384)[..]);
    }

    #[test]
    fn cosine_ramp_is_a_clamped_monotonic_raised_cosine() {
        let mut g = XorShift64::new(20_261_123);
        let mut x = g.uniforms(3000, -0.5, 1.5);
        x.extend([0.0, -0.0, 1.0, 1e-40, -1e-40, 0.5, 1.0001, -1.0, 1.0 / 16384.0, 6.1e-05, 1.83e-4]);
        let y = cosine_ramp(&x);
        assert_eq!(y.len(), x.len());
        // The table steps are 1/8192 apart, and the ramp's slope is at most pi/2.
        let tol = PI / 2.0 / 8192.0;
        for (&xi, &yi) in x.iter().zip(&y) {
            let want = 0.5 * (1.0 - (PI * xi.clamp(0.0, 1.0)).cos());
            assert!((yi - want).abs() <= tol, "ramp({xi}) = {yi}, want {want}");
            assert!((0.0..=1.0).contains(&yi));
        }
        let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(pairs.windows(2).all(|w| w[0].1 <= w[1].1), "the ramp rises with its input");

        let edge = cosine_ramp(&[f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0, 1.0, 2.0]);
        let t0 = raised_cosine_table()[0];
        assert_eq!(edge[0].to_bits(), t0.to_bits());
        assert_eq!(edge[1].to_bits(), t0.to_bits());
        assert_eq!(edge[2], 1.0);
        assert_eq!(edge[3], 0.0);
        assert_eq!(edge[4].to_bits(), t0.to_bits());
        assert_eq!(edge[5].to_bits(), t0.to_bits());
        assert_eq!(edge[6], raised_cosine_table()[8192]);
        assert_eq!(edge[7], 1.0);
    }
}
