//! Fixed-length resampling of a signal window by a whole factor, zero-padded past its end.

/// Resampling by a whole factor: input samples per output sample, or the reverse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Resample {
    Copy,
    /// Each output sample is the sum of this many (more than one) input samples.
    Sum(usize),
    /// Each input sample is followed by this many less one linear steps toward the next one.
    Interpolate(usize),
}

impl Resample {
    /// The resampling nearest to the ratio `r` (input samples per output sample): `r` rounded
    /// above 1, else `1 / round(1 / r)`.
    pub(super) fn nearest(r: f64) -> Resample {
        let decimates = r > 1.0;
        match if decimates { r } else { 1.0 / r }.round() as usize {
            ..=1 => Resample::Copy,
            k if decimates => Resample::Sum(k),
            k => Resample::Interpolate(k),
        }
    }

    /// Input samples per output sample.
    pub(super) fn ratio(self) -> f64 {
        match self {
            Resample::Copy => 1.0,
            Resample::Sum(k) => k as f64,
            Resample::Interpolate(k) => 1.0 / k as f64,
        }
    }
}

/// Fills `out` from `x[start..]` (zeros past its end) resampled by `how`.
pub(super) fn resample_window(x: &[f64], start: usize, how: Resample, out: &mut [f64]) {
    let at = |i: usize| x.get(i).copied().unwrap_or(0.0);
    match how {
        Resample::Copy => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = at(start + i);
            }
        }
        Resample::Sum(k) => {
            for (i, v) in out.iter_mut().enumerate() {
                *v = (0..k).map(|j| at(start + i * k + j)).sum();
            }
        }
        Resample::Interpolate(k) => {
            let step = how.ratio();
            let mut left = at(start);
            for (i, chunk) in out.chunks_mut(k).enumerate() {
                let right = at(start + i + 1);
                let slope = step * (right - left);
                let mut v = left;
                for dst in chunk {
                    *dst = v;
                    v += slope;
                }
                left = right;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_resampling_is_a_whole_factor_or_its_reciprocal() {
        assert_eq!(Resample::nearest(2.4), Resample::Sum(2));
        assert_eq!(Resample::nearest(2.5), Resample::Sum(3));
        assert_eq!(Resample::nearest(1.2), Resample::Copy);
        assert_eq!(Resample::nearest(1.0), Resample::Copy);
        assert_eq!(Resample::nearest(0.7), Resample::Copy);
        assert_eq!(Resample::nearest(0.3), Resample::Interpolate(3));
        assert_eq!(Resample::Sum(3).ratio(), 3.0);
        assert_eq!(Resample::Interpolate(3).ratio(), 1.0 / 3.0);
    }

    #[test]
    fn windows_are_copied_summed_or_interpolated() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = [0.0; 4];
        resample_window(&x, 2, Resample::Copy, &mut out);
        assert_eq!(out, [3.0, 4.0, 5.0, 0.0]);
        resample_window(&x, 0, Resample::Sum(2), &mut out);
        assert_eq!(out, [3.0, 7.0, 5.0, 0.0]);
        resample_window(&x, 1, Resample::Interpolate(2), &mut out);
        assert_eq!(out, [2.0, 2.5, 3.0, 3.5]);
        let mut short = [9.0; 2];
        resample_window(&x, 0, Resample::Sum(3), &mut short);
        assert_eq!(short, [6.0, 9.0]);
    }
}
