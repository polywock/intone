//! Uniform time grids ([`Grid`]), and the analysis grid at [`GRID_RATE`] points per second.

/// Analysis grid points per second.
pub(crate) const GRID_RATE: f64 = 441.0;

/// Slack (points) for a time on a point in [`Grid::at_or_before`], covering float error.
const ON_POINT: f64 = 1e-6;

/// Uniform grid of `rate` points per second, point 0 at time 0. Times map to points by
/// [`nearest`](Self::nearest) or [`at_or_before`](Self::at_or_before).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Grid {
    rate: f64,
}

impl Grid {
    /// The analysis grid.
    pub(crate) const ANALYSIS: Grid = Grid::of_rate(GRID_RATE);

    pub(crate) const fn of_rate(rate: f64) -> Grid {
        Grid { rate }
    }

    /// Time (s) of point `k`.
    #[inline]
    pub(crate) fn time(self, k: i64) -> f64 {
        k as f64 / self.rate
    }

    /// The point nearest to time `t` (seconds).
    #[inline]
    pub(crate) fn nearest(self, t: f64) -> i64 {
        (t * self.rate).round() as i64
    }

    /// Last point at or before time `t` (s), whose interval `[k, k + 1)` holds `t`; unlike
    /// [`Grid::nearest`], never past `t`.
    #[inline]
    pub(crate) fn at_or_before(self, t: f64) -> i64 {
        (t * self.rate + ON_POINT).floor() as i64
    }
}

/// [`Grid::time`] on the analysis grid.
pub(crate) fn grid_time(k: i64) -> f64 {
    Grid::ANALYSIS.time(k)
}

/// [`Grid::nearest`] on the grid of `rate` points per second.
#[inline]
pub(crate) fn nearest_index(t: f64, rate: f64) -> i64 {
    Grid::of_rate(rate).nearest(t)
}

/// [`Grid::at_or_before`] on the grid of `rate` points per second.
#[inline]
pub(crate) fn index_at_or_before(t: f64, rate: f64) -> i64 {
    Grid::of_rate(rate).at_or_before(t)
}

/// [`Grid::nearest`] on the analysis grid.
#[inline]
pub(crate) fn grid_point(t: f64) -> i64 {
    Grid::ANALYSIS.nearest(t)
}

/// [`Grid::at_or_before`] on the analysis grid.
#[inline]
pub(crate) fn grid_point_at_or_before(t: f64) -> i64 {
    Grid::ANALYSIS.at_or_before(t)
}

/// The sample position nearest to grid point `k` at sample rate `sr`.
#[inline]
pub(crate) fn sample_of_point(k: i64, sr: f64) -> i64 {
    (k as f64 * sr / GRID_RATE).round() as i64
}

/// Last grid point at or before sample `n` at rate `sr`; multiplying first keeps on-point
/// samples exact.
#[inline]
pub(crate) fn point_at_or_before_sample(n: usize, sr: f64) -> usize {
    (n as f64 * GRID_RATE / sr) as usize
}

/// The grid point nearest to sample position `sample` at sample rate `sr`.
#[inline]
fn point_of_sample(sample: f64, sr: f64) -> i64 {
    Grid::ANALYSIS.nearest(sample / sr)
}

/// [`point_of_sample`] clamped to `0..=max_index`; a negative `max_index` wins over the lower
/// bound.
#[inline]
pub(crate) fn clamped_point_of_sample(sample: f64, sr: f64, max_index: i64) -> i64 {
    point_of_sample(sample, sr).max(0).min(max_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_points_are_441_per_second() {
        assert_eq!(grid_time(0), 0.0);
        assert_eq!(grid_time(441), 1.0);
        assert_eq!(grid_time(-882), -2.0);
        assert_eq!(Grid::of_rate(8000.0).time(2000), 0.25);
    }

    #[test]
    fn the_free_functions_are_the_grid_methods() {
        let sr = Grid::of_rate(48000.0);
        for t in [-0.3, 0.0, 0.0113, 1.0 / 3.0, 2.5, 17.000_001] {
            assert_eq!(grid_point(t), Grid::ANALYSIS.nearest(t), "{t}");
            assert_eq!(grid_point_at_or_before(t), Grid::ANALYSIS.at_or_before(t), "{t}");
            assert_eq!(nearest_index(t, 48000.0), sr.nearest(t), "{t}");
            assert_eq!(index_at_or_before(t, 48000.0), sr.at_or_before(t), "{t}");
        }
    }

    #[test]
    fn grid_times_map_back_to_their_points() {
        for k in 0..100_000 {
            assert_eq!(grid_point(grid_time(k)), k, "point {k}");
        }
        // The same on the pitch-frame grids and for sample positions.
        for (rate, n) in
            [(44100.0 / 1024.0, 20_000), (48000.0 / 1024.0, 20_000), (44100.0, 2_000_000), (48000.0, 2_000_000)]
        {
            for k in (0..n).step_by(7) {
                assert_eq!(nearest_index(k as f64 / rate, rate), k, "point {k} at {rate}");
            }
        }
        assert_eq!(grid_point(grid_time(5) + 0.4 / GRID_RATE), 5);
        assert_eq!(grid_point(grid_time(5) + 0.6 / GRID_RATE), 6);
    }

    #[test]
    fn index_at_or_before_floors_but_keeps_points_on_themselves() {
        for k in 0..100_000 {
            assert_eq!(grid_point_at_or_before(grid_time(k)), k, "point {k}");
        }
        for (rate, n) in
            [(44100.0 / 1024.0, 20_000), (48000.0 / 1024.0, 20_000), (44100.0, 2_000_000), (48000.0, 2_000_000)]
        {
            for k in (0..n).step_by(7) {
                assert_eq!(index_at_or_before(k as f64 / rate, rate), k, "point {k} at {rate}");
            }
        }
        // Anything short of the next point stays on this one, unlike nearest rounding.
        assert_eq!(grid_point_at_or_before(grid_time(5) + 0.6 / GRID_RATE), 5);
        assert_eq!(grid_point_at_or_before(grid_time(5) + 0.999 / GRID_RATE), 5);
        assert_eq!(grid_point_at_or_before(grid_time(5) - 0.001 / GRID_RATE), 4);
        // 22055 / 44100 s, which `t * sr` puts a hair below 22055.
        assert_eq!(index_at_or_before(22055.0 / 44100.0, 44100.0), 22055);
    }

    #[test]
    fn grid_points_map_to_the_nearest_sample() {
        assert_eq!(sample_of_point(441, 44100.0), 44100);
        assert_eq!(sample_of_point(3, 48000.0), 327); // 326.53
        assert_eq!(sample_of_point(-1, 44100.0), -100);
    }

    #[test]
    fn point_at_or_before_sample_is_exact_on_grid_points() {
        // Every whole number of hops at 44.1 kHz is a grid point.
        for k in 0..100_000 {
            assert_eq!(point_at_or_before_sample(100 * k, 44100.0), k, "point {k}");
            assert_eq!(point_at_or_before_sample(100 * k + 99, 44100.0), k);
        }
        assert_eq!(point_at_or_before_sample(48000, 48000.0), 441);
        assert_eq!(point_at_or_before_sample(47999, 48000.0), 440);
    }

    #[test]
    fn samples_map_to_the_nearest_grid_point() {
        assert_eq!(point_of_sample(0.0, 44100.0), 0);
        assert_eq!(point_of_sample(50.0, 44100.0), 1);
        assert_eq!(point_of_sample(49.0, 44100.0), 0);
        assert_eq!(point_of_sample(-100.0, 44100.0), -1);
        assert_eq!(point_of_sample(-200.0, 44100.0), -2);
        assert_eq!(point_of_sample(12345.0, 48000.0), 113);
        assert_eq!(clamped_point_of_sample(-200.0, 44100.0, 10), 0);
        assert_eq!(clamped_point_of_sample(1e9, 44100.0, 10), 10);
        assert_eq!(clamped_point_of_sample(5.0, 44100.0, -1), -1);
    }
}
