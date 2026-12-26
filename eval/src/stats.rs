//! Summaries of error distributions (percentiles and a maximum), and bootstrap intervals.

use notebend_testkit::rng::XorShift64;
pub(crate) use notebend_testkit::stats::percentile;
use notebend_testkit::stats::percentile_sorted;
use serde::Serialize;

/// Distribution of a non-negative error: count, median, 95th percentile, max.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Summary {
    /// Number of values.
    pub(crate) n: usize,
    /// Median.
    pub(crate) p50: f64,
    /// 95th percentile (linear interpolation).
    pub(crate) p95: f64,
    /// Largest value.
    pub(crate) max: f64,
}

impl Summary {
    /// The summary of `v` (all zeros when it is empty).
    pub(crate) fn of(v: &[f64]) -> Summary {
        if v.is_empty() {
            return Summary::default();
        }
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        Summary { n: s.len(), p50: percentile_sorted(&s, 50.0), p95: percentile_sorted(&s, 95.0), max: s[s.len() - 1] }
    }
}

/// The median of `v`, or `None` when empty.
pub(crate) fn median(v: &[f64]) -> Option<f64> {
    percentile(v, 50.0)
}

/// The mean of `v`, or `None` when empty.
pub(crate) fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().fold(0.0, |a, b| a + b) / v.len() as f64)
}

/// Bootstrap resamples behind an [`Interval`].
pub(crate) const BOOTSTRAP_RESAMPLES: usize = 10_000;
/// Bootstrap seed, fixed so a report is reproducible.
const BOOTSTRAP_SEED: u64 = 0x5106_7457;

/// A value and its 90 % bootstrap interval.
#[derive(Clone, Copy, Debug, Serialize)]
pub(crate) struct Interval {
    pub(crate) value: f64,
    pub(crate) ci90: [f64; 2],
}

impl Interval {
    /// `stat` of all `n` units, with the 5th and 95th percentiles of `stat` over `resamples`.
    pub(crate) fn of(n: usize, resamples: &[Vec<usize>], stat: impl Fn(&[usize]) -> f64) -> Interval {
        let all: Vec<usize> = (0..n).collect();
        let v: Vec<f64> = resamples.iter().map(|r| stat(r)).collect();
        Interval {
            value: stat(&all),
            ci90: [percentile(&v, 5.0).unwrap_or(f64::NAN), percentile(&v, 95.0).unwrap_or(f64::NAN)],
        }
    }
}

/// [`BOOTSTRAP_RESAMPLES`] draws of `n` unit indices with replacement, from the fixed seed.
pub(crate) fn resamples(n: usize) -> Vec<Vec<usize>> {
    let mut rng = XorShift64::new(BOOTSTRAP_SEED);
    (0..BOOTSTRAP_RESAMPLES).map(|_| (0..n).map(|_| rng.int(0, n as i64) as usize).collect()).collect()
}

/// Level of exact silence, dB: the floor of [`db10`], which reports print as `-inf`.
pub(crate) const SILENCE_DB: f64 = -300.0;

/// `10·log10(x)`, floored at [`SILENCE_DB`] (which zero gives).
pub(crate) fn db10(x: f64) -> f64 {
    if x > 0.0 { (10.0 * x.log10()).max(SILENCE_DB) } else { SILENCE_DB }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate() {
        let s = Summary::of(&[3.0, 1.0, 2.0, 4.0, 5.0]);
        assert_eq!((s.n, s.p50, s.max), (5, 3.0, 5.0));
        assert!((s.p95 - 4.8).abs() < 1e-12);
        assert_eq!(Summary::of(&[]), Summary::default());
        assert_eq!(median(&[1.0, 2.0]), Some(1.5));
        assert_eq!(mean(&[1.0, 2.0, 6.0]), Some(3.0));
        assert_eq!(db10(0.0), SILENCE_DB);
        assert!((db10(0.001) + 30.0).abs() < 1e-12);
    }
}
