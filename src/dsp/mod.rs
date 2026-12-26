//! Numeric kernels shared by analysis, tempo and rendering: FFTs, correlations, smoothing, windows,
//! peaks, cents and the analysis grid. They work in `f64`, the analysis precision; the FFT and the
//! interpolator also come in `f32`, for the synthesis kernel's audio.

mod acf;
mod cents;
pub(crate) mod fft;
pub(crate) mod grid;
pub(crate) mod hops;
mod lagrange;
pub(crate) mod limiter;
mod peaks;
mod smooth;
mod tables;
#[cfg(test)]
mod test_curves;
mod xcorr;

pub(crate) use acf::{Autocorrelation, autocorrelation};
pub(crate) use cents::{CENTS_PER_LN, INV_MIDI0_HZ, cents_of_period, period_cents};
pub(crate) use grid::{
    GRID_RATE, Grid, grid_point, grid_point_at_or_before, grid_time, index_at_or_before, nearest_index,
    point_at_or_before_sample, sample_of_point,
};
pub(crate) use lagrange::{lagrange4, lagrange4_f32};
pub(crate) use peaks::{Extremum, extrema, first_max, first_max_by, refine_peak};
pub(crate) use smooth::{FirEdge, Passes, PoleEdge, Shelf, ShelfKind, smooth_cos, smooth_hann, smooth_one_pole};
pub(crate) use tables::{cosine_ramp, hann_table, hann_with_zero, raised_cosine_table};
pub(crate) use xcorr::CrossCorrelation;

/// Smallest pitch quality counted as voiced, and the floor of quality weights.
pub(crate) const VOICED_Q: f64 = 1e-6;

/// Element at `len / 2` of the sorted values.
pub(crate) fn upper_median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted.get(values.len() / 2).copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    #[test]
    fn upper_median_is_the_middle_value_rounding_up() {
        assert_eq!(upper_median(&[]), None);
        assert_eq!(upper_median(&[5.0]), Some(5.0));
        assert_eq!(upper_median(&[3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(upper_median(&[4.0, 1.0, 3.0, 2.0]), Some(3.0));
        let mut g = XorShift64::new(0x5eed_0009);
        for _ in 0..50 {
            let n = g.int(1, 40) as usize;
            let v: Vec<f64> = g.normals(n).into_iter().map(|e| (e * 3.0).round()).collect();
            let m = upper_median(&v).unwrap();
            assert!(v.contains(&m));
            let (below, at_or_below) = (v.iter().filter(|&&x| x < m).count(), v.iter().filter(|&&x| x <= m).count());
            assert!(below <= n / 2 && n / 2 < at_or_below, "{v:?}: {m}");
        }
    }
}
