//! Piecewise-linear functions given by their knots: [`PointCurve`] and its evaluation.

/// A piecewise-linear function through the knots `(x[i], y[i])`: one or more, `x` ascending.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PointCurve {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl PointCurve {
    /// The curve through the knots `(x[i], y[i])`: at least one, with `x` ascending.
    pub(super) fn new(x: Vec<f64>, y: Vec<f64>) -> PointCurve {
        assert_eq!(x.len(), y.len(), "a knot is an x and a y");
        assert!(!x.is_empty(), "a curve has a knot");
        debug_assert!(x.is_sorted(), "knots ascend");
        PointCurve { x, y }
    }

    /// The knots' `x`, ascending.
    pub(crate) fn x(&self) -> &[f64] {
        &self.x
    }

    /// The knots' `y`.
    pub(crate) fn y(&self) -> &[f64] {
        &self.y
    }

    /// Appends a knot at or after the last one.
    pub(super) fn push(&mut self, x: f64, y: f64) {
        debug_assert!(self.x.last().is_none_or(|&last| last <= x), "knots ascend");
        self.x.push(x);
        self.y.push(y);
    }

    /// The curve's value at `x`.
    pub(super) fn at(&self, x: f64, ends: Ends) -> f64 {
        value(&self.x, &self.y, x, ends)
    }

    /// Where a rising curve reaches `y`: the inverse function, evaluated by swapping the axes.
    pub(super) fn inverse_at(&self, y: f64, ends: Ends) -> f64 {
        value(&self.y, &self.x, y, ends)
    }
}

/// Element time map: output time (`x`) to source time (`y`), in seconds from its start.
pub(crate) type TimeMap = PointCurve;

/// What a piecewise-linear function does beyond its first and last knots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ends {
    /// Hold the end knot's value.
    Hold,
    /// Continue the end segment's line; a single knot continues with slope 1.
    Extrapolate,
}

/// The function through the knots `(xs[i], ys[i])` (one or more) at `x`; NaN at a NaN `x`.
fn value(xs: &[f64], ys: &[f64], x: f64, ends: Ends) -> f64 {
    let extrapolate = ends == Ends::Extrapolate;
    let n = xs.len();
    if x.is_nan() {
        return x;
    }
    if n == 1 && extrapolate {
        return (x - xs[0]) + ys[0];
    }
    let last = n - 1;
    let i = if x <= xs[0] {
        if !extrapolate {
            return ys[0];
        }
        0
    } else if x > xs[last] {
        if !extrapolate {
            return ys[last];
        }
        last - 1
    } else {
        // The last knot below `x`.
        xs.partition_point(|&k| k < x) - 1
    };
    let (x0, y0, x1, y1) = (xs[i], ys[i], xs[i + 1], ys[i + 1]);
    if x0 == x1 {
        return y0;
    }
    y0 + (x - x0) * (y1 - y0) / (x1 - x0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Ends::{Extrapolate, Hold};

    #[test]
    fn value_holds_or_extrapolates_past_the_ends_and_interpolates_between() {
        let (xs, ys) = ([0.0, 1.0, 3.0], [10.0, 20.0, 0.0]);
        assert_eq!(value(&xs, &ys, -1.0, Hold), 10.0);
        assert_eq!(value(&xs, &ys, -1.0, Extrapolate), 0.0);
        assert_eq!(value(&xs, &ys, 4.0, Hold), 0.0);
        assert_eq!(value(&xs, &ys, 4.0, Extrapolate), -10.0);
        for (i, &x) in xs.iter().enumerate() {
            assert_eq!(value(&xs, &ys, x, Hold), ys[i]);
            assert_eq!(value(&xs, &ys, x, Extrapolate), ys[i]);
        }
        assert_eq!(value(&xs, &ys, 0.25, Hold), 12.5);
        assert_eq!(value(&xs, &ys, 2.5, Hold), 5.0);
        assert_eq!(value(&[2.0], &[5.0], 7.0, Extrapolate), 10.0);
        assert_eq!(value(&[2.0], &[5.0], 7.0, Hold), 5.0);
        assert_eq!(value(&[0.0, 1.0, 1.0, 2.0], &[0.0, 1.0, 5.0, 6.0], 1.0, Hold), 1.0);
        assert!(value(&xs, &ys, f64::NAN, Extrapolate).is_nan() && value(&xs, &ys, f64::NAN, Hold).is_nan());
        let curve = PointCurve::new(xs.to_vec(), ys.to_vec());
        assert_eq!(curve.at(0.25, Hold), value(&xs, &ys, 0.25, Hold));
        assert_eq!(curve.inverse_at(15.0, Hold), value(&ys, &xs, 15.0, Hold));
    }
}
