//! 4-point Lagrange interpolation, for peak refinement and (in `f32`) the render read cursor.

/// The cubic through `y` at positions -1, 0, 1 and 2, evaluated at `t` (in `0..1` between `y[1]`
/// and `y[2]`).
#[inline]
pub(crate) fn lagrange4([y0, y1, y2, y3]: [f64; 4], t: f64) -> f64 {
    const SIXTH: f64 = 1.0 / 6.0;
    let outer = (y3 - y0) * SIXTH;
    let inner = (y1 - y2) * 0.5;
    let mean = (y0 + y2) * 0.5;
    let c3 = inner + outer;
    let c2 = mean - y1;
    let c1 = ((mean - outer) - inner) - y0;
    y1 + t * (c1 + t * (c2 + t * c3))
}

/// [`lagrange4`] on audio samples.
#[inline]
pub(crate) fn lagrange4_f32([y0, y1, y2, y3]: [f32; 4], t: f32) -> f32 {
    const SIXTH: f32 = 1.0 / 6.0;
    let outer = (y3 - y0) * SIXTH;
    let inner = (y1 - y2) * 0.5;
    let mean = (y0 + y2) * 0.5;
    let c3 = inner + outer;
    let c2 = mean - y1;
    let c1 = ((mean - outer) - inner) - y0;
    y1 + t * (c1 + t * (c2 + t * c3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interpolant_passes_through_the_samples_and_is_exact_on_cubics() {
        let cubic = |x: f64| 0.5 * x * x * x - x * x + 2.0 * x - 3.0;
        let taps = [-1.0, 0.0, 1.0, 2.0].map(cubic);
        let taps32 = taps.map(|y| y as f32);
        assert_eq!(lagrange4(taps, 0.0), taps[1]);
        assert_eq!(lagrange4_f32(taps32, 0.0), taps32[1]);
        for j in 0..=8 {
            let t = f64::from(j) / 8.0;
            assert!((lagrange4(taps, t) - cubic(t)).abs() < 1e-12, "{t}");
            assert!((f64::from(lagrange4_f32(taps32, t as f32)) - cubic(t)).abs() < 1e-5, "{t}");
        }
        // Linear data stays linear, constants constant.
        assert_eq!(lagrange4([1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
        assert_eq!(lagrange4([0.25; 4], 0.3), 0.25);
        assert_eq!(lagrange4_f32([1.0, 2.0, 3.0, 4.0], 0.5), 2.5);
        assert_eq!(lagrange4_f32([0.25; 4], 0.3), 0.25);
    }
}
