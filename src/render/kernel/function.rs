//! Control functions: piecewise-linear curves (time map, pitch ratio, period, formant, amplitude)
//! that drive a component, and the ramp targets followed between control updates.

use crate::dsp::GRID_RATE;
use crate::render::point_curve::{Ends, PointCurve};

/// Piecewise-linear control curve over time from 0, with at least one point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ControlFn<'a>(Points<'a>);

#[derive(Clone, Copy, Debug)]
enum Points<'a> {
    /// Values on the control grid: [`GRID_RATE`] points per second, the first at 0.
    Sampled(&'a [f64]),
    Knots(&'a PointCurve),
}

/// Where a control ramp should head: reach `value` after `steps` frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct RampTarget {
    pub(super) value: f64,
    pub(super) steps: i32,
}

impl<'a> ControlFn<'a> {
    /// Curve through `y` on the control grid; `None` if empty.
    pub(super) fn sampled(y: &'a [f64]) -> Option<Self> {
        (!y.is_empty()).then_some(ControlFn(Points::Sampled(y)))
    }

    /// The curve through the knots of `curve`.
    pub(super) fn knots(curve: &'a PointCurve) -> Self {
        ControlFn(Points::Knots(curve))
    }

    fn len(&self) -> usize {
        match self.0 {
            Points::Sampled(y) => y.len(),
            Points::Knots(curve) => curve.x().len(),
        }
    }

    /// Whether every point `(x, y)` of the curve satisfies `f`.
    pub(super) fn all_points(&self, f: impl Fn(f64, f64) -> bool) -> bool {
        (0..self.len()).all(|i| f(self.x_at(i), self.y_at(i)))
    }

    #[inline]
    fn x_at(&self, i: usize) -> f64 {
        match self.0 {
            Points::Sampled(_) => i as f64 / GRID_RATE,
            Points::Knots(curve) => curve.x()[i],
        }
    }

    #[inline]
    fn y_at(&self, i: usize) -> f64 {
        match self.0 {
            Points::Sampled(y) => y[i],
            Points::Knots(curve) => curve.y()[i],
        }
    }

    /// The value at `x` on the line through points `i` and `i + 1`.
    #[inline]
    fn on_segment(&self, i: usize, x: f64) -> f64 {
        let (x0, y0) = (self.x_at(i), self.y_at(i));
        (x - x0) * ((self.y_at(i + 1) - y0) / (self.x_at(i + 1) - x0)) + y0
    }

    /// The curve's value at `x`.
    pub(super) fn value(&self, x: f64, ends: Ends) -> f64 {
        let y = match self.0 {
            Points::Knots(curve) => return curve.at(x, ends),
            Points::Sampled(y) => y,
        };
        let last = y.len() - 1;
        if last == 0 {
            return self.y_at(0);
        }
        // Grid point at or before `x` (saturating: 0 before the curve).
        let point = (GRID_RATE * x) as usize;
        match ends {
            Ends::Hold if x <= 0.0 => self.y_at(0),
            Ends::Hold if point >= last => self.y_at(last),
            // Extrapolating, the end segments' lines continue past the curve.
            _ => self.on_segment(point.min(last - 1), x),
        }
    }

    /// The point at or before `x`, for `x` within the curve.
    fn locate(&self, x: f64) -> usize {
        match self.0 {
            Points::Sampled(y) => {
                // Guess from the grid, then correct by walking.
                let last = y.len() - 1;
                let mut i = ((x * GRID_RATE) as usize).min(last);
                while i > 0 && self.x_at(i) > x {
                    i -= 1;
                }
                while i < last && self.x_at(i + 1) <= x {
                    i += 1;
                }
                i
            }
            Points::Knots(curve) => curve.x().partition_point(|&k| k <= x).saturating_sub(1),
        }
    }

    /// Target of a linear ramp from `x` (`step` per frame, about `steps` frames), shortened to end
    /// on the next point it would cross, so the curve stays exact at its corners.
    pub(super) fn ramp(&self, x: f64, step: f64, steps: i32, ends: Ends) -> RampTarget {
        let steps = steps.max(1);
        let last = self.len() - 1;
        if last == 0 {
            return RampTarget { value: self.y_at(0), steps };
        }
        // Where the ramp is after `steps` frames.
        let after = |steps: i32| f64::from(steps) * step + x;
        if x >= 0.0 && x <= self.x_at(last) {
            return self.ramp_inside(x, step, steps, ends);
        }
        if x >= 0.0 {
            // Past the end: hold or extrapolate the last segment (one frame when moving away).
            let steps = if step >= 0.0 { 1 } else { steps };
            let value = match ends {
                Ends::Hold => self.y_at(last),
                Ends::Extrapolate => self.on_segment(last - 1, after(steps)),
            };
            return RampTarget { value, steps };
        }
        // Before the start.
        if step > 0.0 && after(steps) >= 0.0 {
            // The ramp reaches the curve: run it to just past the first point.
            let steps = ((-x / step) as i32).max(0).saturating_add(1);
            return RampTarget { value: self.on_segment(0, after(steps)), steps };
        }
        let steps = if step <= 0.0 { 1 } else { steps };
        let value = match ends {
            Ends::Hold => self.y_at(0),
            Ends::Extrapolate => self.on_segment(0, after(steps)),
        };
        RampTarget { value, steps }
    }

    /// [`ControlFn::ramp`] from inside the curve: follows the segment its first frame lands in,
    /// clipped at that segment's end.
    fn ramp_inside(&self, x: f64, step: f64, steps: i32, ends: Ends) -> RampTarget {
        let last = self.len() - 1;
        let start = self.locate(x).min(last - 1);
        let target = f64::from(steps) * step + x;
        if step.is_nan() || step <= 0.0 {
            // Not advancing: along the line of the segment it is in.
            return RampTarget { value: self.on_segment(start, target), steps };
        }
        let first_frame = x + step;
        let Some(landing) = (start..last).find(|&segment| first_frame <= self.x_at(segment + 1)) else {
            // The first frame lies past the curve.
            let value = match ends {
                Ends::Hold => self.y_at(last),
                Ends::Extrapolate => self.on_segment(last - 1, first_frame),
            };
            return RampTarget { value, steps: 1 };
        };
        let segment_end = self.x_at(landing + 1);
        if target <= segment_end {
            return RampTarget { value: self.on_segment(landing, target), steps };
        }
        // Stop on the last frame at or before the segment's end; when extrapolating past the last
        // point, one frame more.
        let extend_past_last = landing + 1 == last && ends == Ends::Extrapolate;
        let frames = (((segment_end - x) / step) as i32).saturating_add(i32::from(extend_past_last)).max(1);
        // A ramp whose first frame crossed into the next segment takes one frame more.
        let one_frame_into_next_segment = i32::from(landing != start);
        RampTarget {
            value: self.on_segment(landing, f64::from(frames) * step + x),
            steps: frames.saturating_add(one_frame_into_next_segment),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tent: 0 at 0, 10 at 1, 0 at 2.
    fn tent() -> PointCurve {
        PointCurve::new(vec![0.0, 1.0, 2.0], vec![0.0, 10.0, 0.0])
    }

    #[test]
    fn ramps_end_on_the_corner_they_would_cross() {
        let (hold, extrapolate) = (Ends::Hold, Ends::Extrapolate);
        let target = |value, steps| RampTarget { value, steps };
        let tent = tent();
        let f = ControlFn::knots(&tent);
        // (start, step per frame, frames, ends, the target)
        for (x, step, steps, ends, want) in [
            // Inside a segment: as asked.
            (0.25, 0.125, 4, hold, target(7.5, 4)),
            // Over the corner at 1: shortened to end on it.
            (0.5, 0.125, 8, hold, target(10.0, 4)),
            // The first frame lands past the corner: the ramp follows the next segment.
            (0.9375, 0.125, 4, hold, target(5.625, 4)),
            // And is stopped on its last frame before that segment's end (1.9375), a frame late;
            // extrapolating, on the frame after.
            (0.9375, 0.125, 16, hold, target(0.625, 9)),
            (0.9375, 0.125, 16, extrapolate, target(-0.625, 10)),
            // The first frame lands past the last point: one frame, held or extrapolated.
            (1.9375, 0.125, 4, hold, target(0.0, 1)),
            (1.9375, 0.125, 4, extrapolate, target(-0.625, 1)),
            // Over the last point: stopped there, or one frame past it when extrapolating.
            (1.5, 0.125, 8, hold, target(0.0, 4)),
            (1.5, 0.125, 8, extrapolate, target(-1.25, 5)),
            // Past the end: one frame, held or extrapolated.
            (2.5, 0.125, 8, hold, target(0.0, 1)),
            (2.5, 0.125, 8, extrapolate, target(-6.25, 1)),
            // Before the start, reaching the curve: run to just past its first point.
            (-0.5, 0.125, 8, hold, target(0.0 + 10.0 * 0.125, 5)),
            // Before the start, not reaching it: held, or the first segment extrapolated.
            (-0.5, 0.125, 2, hold, target(0.0, 2)),
            (-0.5, 0.125, 2, extrapolate, target(-2.5, 2)),
            // Not moving: the value where it is. Moving back: along the segment's line, unclipped.
            (0.5, 0.0, 3, hold, target(5.0, 3)),
            (1.25, -0.125, 4, hold, target(12.5, 4)),
            (-0.5, -0.125, 3, hold, target(0.0, 1)),
        ] {
            assert_eq!(f.ramp(x, step, steps, ends), want, "from {x} by {step} x {steps}, {ends:?}");
        }
        let single = PointCurve::new(vec![1.0], vec![4.0]);
        assert_eq!(ControlFn::knots(&single).ramp(0.5, 0.125, 0, hold), target(4.0, 1));
    }

    #[test]
    fn a_sampled_curve_is_its_samples_on_the_control_grid() {
        assert!(ControlFn::sampled(&[]).is_none());
        let y = [0.0, 10.0, 0.0, 5.0];
        let sampled = ControlFn::sampled(&y).unwrap();
        let knots = PointCurve::new((0..4).map(|i| f64::from(i) / GRID_RATE).collect(), y.to_vec());
        let knots = ControlFn::knots(&knots);
        // In grid steps.
        for (x, step, steps) in
            [(0.25, 0.125, 4), (0.5, 0.125, 8), (0.9375, 0.125, 4), (1.5, 0.125, 16), (2.5, 0.25, 8)]
        {
            let (x, step) = (x / GRID_RATE, step / GRID_RATE);
            for ends in [Ends::Hold, Ends::Extrapolate] {
                assert_eq!(sampled.ramp(x, step, steps, ends), knots.ramp(x, step, steps, ends), "{x}");
            }
        }
        for (x, hold, extrapolate) in [(-1.0, 0.0, -10.0), (0.5, 5.0, 5.0), (2.25, 1.25, 1.25), (4.0, 5.0, 10.0)] {
            let at = |ends| sampled.value(x / GRID_RATE, ends);
            assert!((at(Ends::Hold) - hold).abs() < 1e-9 && (at(Ends::Extrapolate) - extrapolate).abs() < 1e-9, "{x}");
        }
    }
}
