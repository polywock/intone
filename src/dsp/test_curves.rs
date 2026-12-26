//! The random curves the kernel tests run on.

use notebend_testkit::XorShift64;

/// Random test curve of `n` points: noise, a random walk or a noisy sine.
pub(super) fn curve(rng: &mut XorShift64, n: usize) -> Vec<f64> {
    let scale = 10f64.powi(rng.int(-3, 4) as i32);
    let kind = rng.int(0, 3);
    let mut acc = 0.0;
    (0..n)
        .map(|i| {
            let e = rng.signed();
            acc += e;

            (match kind {
                0 => e,
                1 => acc,
                _ => (i as f64 * 0.05).sin() + 0.1 * e,
            } * scale)
        })
        .collect()
}
