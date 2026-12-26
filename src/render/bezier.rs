//! Cubic Bezier time maps: [`BezierPoint`] knots with tangent handles, and their flattening into a
//! piecewise-linear [`PointCurve`] by adaptive de Casteljau subdivision.

use super::point_curve::PointCurve;

/// A tangent handle, as an offset from its knot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Handle {
    pub(crate) dx: f64,
    pub(crate) dy: f64,
}

impl Handle {
    pub(super) const ZERO: Handle = Handle { dx: 0.0, dy: 0.0 };

    pub(super) fn is_zero(self) -> bool {
        self.dx == 0.0 && self.dy == 0.0
    }
}

/// A knot of a Bezier spline, with handles on its left and right segments.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct BezierPoint {
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) left: Handle,
    pub(crate) right: Handle,
}

impl BezierPoint {
    /// A knot without handles.
    pub(super) fn corner(x: f64, y: f64) -> BezierPoint {
        BezierPoint { x, y, left: Handle::ZERO, right: Handle::ZERO }
    }
}

/// How far a flattened segment may stray from the curve, per axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Tolerance {
    pub(super) x: f64,
    pub(super) y: f64,
}

/// Recursion depth at which subdivision stops, flat or not.
const MAX_DEPTH: u32 = 24;
/// Legs (squared lengths) are balanced when each outer leg is over `1 / LEG_RATIO` of each other,
/// and the middle leg within `MIDDLE_LEG_RATIO` of the outer two.
const LEG_RATIO: f64 = 128.0;
const MIDDLE_LEG_RATIO: f64 = 8.0;

#[derive(Clone, Copy)]
struct Point {
    x: f64,
    y: f64,
}

/// `u * a + v * b`, per coordinate.
fn weighted(u: f64, a: Point, v: f64, b: Point) -> Point {
    Point { x: u * a.x + v * b.x, y: u * a.y + v * b.y }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flatness {
    /// Within tolerance: emit the chord.
    Flat,
    /// Within twice the tolerance.
    Near,
    Curved,
}

#[derive(Clone, Copy)]
struct Cubic {
    start: Point,
    c1: Point,
    c2: Point,
    end: Point,
}

impl Cubic {
    /// How far the control points stray from the chord, against the tolerance.
    fn flatness(&self, tol: Tolerance) -> Flatness {
        let (dx_start, dy_start) = (self.c1.x - self.start.x, self.c1.y - self.start.y);
        let (dx_end, dy_end) = (self.c2.x - self.end.x, self.c2.y - self.end.y);
        let classify = |within: bool, within_twice: bool| match (within, within_twice) {
            (true, _) => Flatness::Flat,
            (false, true) => Flatness::Near,
            (false, false) => Flatness::Curved,
        };
        if self.end.x - self.start.x == 0.0 {
            // A vertical chord: only the horizontal offsets count, on either side.
            let (start_x, end_x) = (dx_start.abs(), dx_end.abs());
            return classify(start_x <= tol.x && end_x <= tol.x, start_x <= 2.0 * tol.x && end_x <= 2.0 * tol.x);
        }
        let s = (self.end.y - self.start.y) / (self.end.x - self.start.x);
        let s2 = s * s;
        // Perpendicular offsets from the chord, times `s2 + 1`; tolerances scaled to match.
        let start_x = (dy_start * s - dx_start * s2).abs();
        let start_y = (dx_start * s - dy_start).abs();
        let end_x = (dy_end * s - dx_end * s2).abs();
        let end_y = (dx_end * s - dy_end).abs();
        let (tx, ty) = ((s2 + 1.0) * tol.x, (s2 + 1.0) * tol.y);
        let within = start_x <= tx && end_x <= tx && start_y <= ty && end_y <= ty;
        let (tx2, ty2) = (2.0 * tx, 2.0 * ty);
        let within_twice = start_x <= tx2 && end_x <= tx2 && start_y <= ty2 && end_y <= ty2;
        classify(within, within_twice)
    }

    fn is_finite(&self) -> bool {
        [self.start, self.c1, self.c2, self.end].iter().all(|p| p.x.is_finite() && p.y.is_finite())
    }

    /// Squared lengths of the three control legs: start-c1, c1-c2, c2-end.
    fn leg_lengths_sq(&self) -> [f64; 3] {
        let len_sq = |a: Point, b: Point| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            dx * dx + dy * dy
        };
        [len_sq(self.start, self.c1), len_sq(self.c1, self.c2), len_sq(self.end, self.c2)]
    }

    /// De Casteljau split at parameter `t`: the pieces before and after.
    fn split(self, t: f64) -> (Cubic, Cubic) {
        let s = 1.0 - t;
        let p01 = weighted(t, self.c1, s, self.start);
        let p12 = weighted(t, self.c2, s, self.c1);
        let p23 = weighted(t, self.end, s, self.c2);
        let p012 = weighted(s, p01, t, p12);
        let p123 = weighted(s, p12, t, p23);
        let mid = weighted(s, p012, t, p123);
        (
            Cubic { start: self.start, c1: p01, c2: p012, end: mid },
            Cubic { start: mid, c1: p123, c2: p23, end: self.end },
        )
    }
}

/// Whether the three legs are of comparable length, so a split by their proportions is even.
fn balanced([l0, l1, l2]: [f64; 3]) -> bool {
    let outer = l0 + l2;
    outer / MIDDLE_LEG_RATIO < l1
        && l1 < outer * MIDDLE_LEG_RATIO
        && l1 / LEG_RATIO < l0
        && l2 / LEG_RATIO < l0
        && l1 / LEG_RATIO < l2
        && l0 / LEG_RATIO < l2
}

/// Appends the interior vertices of `c`'s flattening to `out`. A non-finite piece stays a chord.
fn subdivide(c: Cubic, tol: Tolerance, depth: u32, out: &mut Vec<Point>) {
    let flatness = c.flatness(tol);
    if flatness == Flatness::Flat || depth > MAX_DEPTH || !c.is_finite() {
        return;
    }
    let depth = depth + 1;
    let legs @ [l0, l1, l2] = c.leg_lengths_sq();
    if flatness == Flatness::Curved && balanced(legs) {
        let t = l0 / (l0 + l1 + l2);
        let (first, rest) = c.split(t);
        let (second, third) = rest.split(l1 / (l1 + l2));
        subdivide(first, tol, depth, out);
        out.push(first.end);
        subdivide(second, tol, depth, out);
        out.push(second.end);
        subdivide(third, tol, depth, out);
        return;
    }
    let t = (l0 + l1 * 0.5) / (l0 + l1 + l2);
    let (first, second) = c.split(t);
    subdivide(first, tol, depth, out);
    out.push(first.end);
    subdivide(second, tol, depth, out);
}

/// Flattens the spline through `points` (at least one) into line segments within `tol`.
pub(super) fn linearize(points: &[BezierPoint], tol: Tolerance) -> PointCurve {
    let at = |p: &BezierPoint| Point { x: p.x, y: p.y };
    let mut out = vec![at(&points[0])];
    for w in points.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let c = Cubic {
            start: at(a),
            c1: Point { x: a.x + a.right.dx, y: a.y + a.right.dy },
            c2: Point { x: b.x + b.left.dx, y: b.y + b.left.dy },
            end: at(b),
        };
        subdivide(c, tol, 0, &mut out);
        out.push(at(b));
    }
    PointCurve::new(out.iter().map(|p| p.x).collect(), out.iter().map(|p| p.y).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cubic of `linearize`'s segment from `a` to `b`, at parameter `t`.
    fn on_curve(a: &BezierPoint, b: &BezierPoint, t: f64) -> (f64, f64) {
        let s = 1.0 - t;
        let (c1, c2) = ((a.x + a.right.dx, a.y + a.right.dy), (b.x + b.left.dx, b.y + b.left.dy));
        let bernstein = |p0: f64, p1: f64, p2: f64, p3: f64| {
            s * s * s * p0 + 3.0 * s * s * t * p1 + 3.0 * s * t * t * p2 + t * t * t * p3
        };
        (bernstein(a.x, c1.0, c2.0, b.x), bernstein(a.y, c1.1, c2.1, b.y))
    }

    #[test]
    fn a_flattened_time_map_stays_within_its_tolerance_of_the_curve() {
        // An attack-like map: steep, then a long gentle stretch.
        let a = BezierPoint { right: Handle { dx: 0.01, dy: 0.04 }, ..BezierPoint::corner(0.0, 0.0) };
        let b = BezierPoint {
            left: Handle { dx: -0.01, dy: -0.04 },
            right: Handle { dx: 0.2, dy: 0.1 },
            ..BezierPoint::corner(0.05, 0.1)
        };
        let c = BezierPoint { left: Handle { dx: -0.2, dy: -0.1 }, ..BezierPoint::corner(1.0, 0.6) };
        let points = [a, b, c];
        for tol in [1e-3, 1e-5, 1e-7] {
            let map = linearize(&points, Tolerance { x: tol, y: tol });
            assert!(map.x().windows(2).all(|w| w[0] < w[1]), "{tol}: increasing");
            assert!(map.x().len() < 1000, "{tol}: {} vertices", map.x().len());
            for w in points.windows(2) {
                for j in 0..=1000 {
                    let (x, y) = on_curve(&w[0], &w[1], f64::from(j) / 1000.0);
                    // The chord of the map around `x`.
                    let i = map.x().partition_point(|&v| v <= x).clamp(1, map.x().len() - 1) - 1;
                    let u = (x - map.x()[i]) / (map.x()[i + 1] - map.x()[i]);
                    let chord = map.y()[i] + u * (map.y()[i + 1] - map.y()[i]);
                    assert!((chord - y).abs() <= 4.0 * tol, "{tol}: {} off at x = {x}", chord - y);
                }
            }
        }
    }

    #[test]
    fn a_vertical_chord_is_flat_only_when_its_control_points_are_near_it_on_either_side() {
        let tol = Tolerance { x: 1e-3, y: 1e-3 };
        let cubic = |c1x: f64, c2x: f64| Cubic {
            start: Point { x: 0.0, y: 0.0 },
            c1: Point { x: c1x, y: 0.3 },
            c2: Point { x: c2x, y: 0.6 },
            end: Point { x: 0.0, y: 1.0 },
        };
        assert!(cubic(5e-4, -5e-4).flatness(tol) == Flatness::Flat);
        assert!(cubic(-1.5e-3, 0.0).flatness(tol) == Flatness::Near);
        assert!(cubic(0.0, 1.5e-3).flatness(tol) == Flatness::Near);
        assert!(cubic(-1.0, 0.0).flatness(tol) == Flatness::Curved, "a bulge to the left");
        assert!(cubic(0.0, -1.0).flatness(tol) == Flatness::Curved, "a bulge to the left");
    }

    #[test]
    fn a_segment_with_a_non_finite_handle_stays_a_chord() {
        let tol = Tolerance { x: 1e-9, y: 1e-9 };
        for bad in [f64::NAN, f64::INFINITY] {
            let a = BezierPoint { right: Handle { dx: 0.01, dy: bad }, ..BezierPoint::corner(0.0, 0.0) };
            let map = linearize(&[a, BezierPoint::corner(1.0, 1.0)], tol);
            assert_eq!((map.x(), map.y()), ([0.0, 1.0].as_slice(), [0.0, 1.0].as_slice()), "{bad}");
        }
    }
}
