//! Peaks of the curves that tuning, key and tempo detection work on.

use crate::dsp;

/// Step of the sub-sample peak refinement.
const PEAK_STEP: f64 = 0.01;

/// `x` scaled so its largest magnitude is 1 (unscaled below the smallest normal `f64`); NaN is
/// left out of the magnitude.
pub(crate) fn normalize_peak(x: &[f64]) -> Vec<f64> {
    let m = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if m >= f64::MIN_POSITIVE {
        let scale = 1.0 / m;
        x.iter().map(|&v| v * scale).collect()
    } else {
        x.to_vec()
    }
}

/// Refined position and value of the peak of `a` at `i`.
pub(crate) fn peak_position(a: &[f64], i: usize) -> (f64, f64) {
    let peak = dsp::refine_peak(a, i, PEAK_STEP);
    (peak.position, peak.value)
}

/// Whether a value lies above the neighbor it is compared with.
#[derive(Clone, Copy, PartialEq)]
enum Slope {
    /// Not yet known: flat from the start.
    Unknown,
    Up,
    /// Down, or not comparable (NaN).
    NotUp,
}

fn slope(from: f64, to: f64) -> Slope {
    if from < to { Slope::Up } else { Slope::NotUp }
}

/// Refined positive peaks (position, value) of `x`: the first value above its neighbor, and each
/// value (or plateau middle) the curve rises to and falls from.
pub(crate) fn local_maxima(x: &[f64]) -> Vec<(f64, f64)> {
    let n = x.len();
    let mut out = Vec::new();
    if n <= 2 {
        return out;
    }
    if 0.0 < x[0] && x[1] < x[0] {
        out.push(peak_position(x, 0));
    }
    // The slope into the current value, and the length of the plateau it ends.
    let (mut into, mut plateau) = (Slope::Unknown, 0usize);
    for i in 1..n - 1 {
        let (prv, cur) = (x[i - 1], x[i]);
        if prv != cur {
            into = slope(prv, cur);
        } else if into == Slope::Unknown {
            let nxt = x[i + 1];
            if nxt == cur {
                plateau += 1;
                continue;
            }
            into = slope(nxt, cur);
        }
        let run = if prv == cur { plateau + 1 } else { 0 };
        if 0.0 < cur && into == Slope::Up && x[i + 1] < cur {
            out.push(peak_position(x, i - run / 2));
        }
        plateau = run;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;
    use std::f64::consts::TAU;

    #[test]
    fn a_falling_start_is_a_peak_only_when_positive() {
        let x = [5.0f64, 4.0, 3.0, 4.0, 3.0];
        let at = |offset: f64| {
            let shifted: Vec<f64> = x.iter().map(|v| v - offset).collect();
            local_maxima(&shifted).iter().map(|p| p.0.round()).collect::<Vec<_>>()
        };
        assert_eq!(at(0.0), [0.0, 3.0]);
        assert_eq!(at(4.5), [0.0]);
        assert!(at(6.0).is_empty());
    }

    #[test]
    fn local_maxima_find_the_peaks_of_known_shapes() {
        // A sine with period 20: peaks at 5, 25, ... of height 1.
        let x: Vec<f64> = (0..100).map(|i| (TAU * f64::from(i) / 20.0).sin()).collect();
        let m = local_maxima(&x);
        assert_eq!(m.len(), 5, "{m:?}");
        for (k, &(pos, val)) in m.iter().enumerate() {
            assert!((pos - (5.0 + 20.0 * k as f64)).abs() < 0.02 && (val - 1.0).abs() < 1e-3, "peak {k}: {pos} {val}");
        }
        // Peaks at or below zero are left out; a falling start counts as a peak.
        let x = [5.0f64, 4.0, 3.0, 4.0, 3.0, 2.0, 2.5, 2.0, 1.0];
        let at = |offset: f64| {
            let shifted: Vec<f64> = x.iter().map(|v| v - offset).collect();
            local_maxima(&shifted).iter().map(|p| p.0.round() as usize).collect::<Vec<_>>()
        };
        assert_eq!(at(0.0), [0, 3, 6]);
        assert_eq!(at(3.0), [0, 3]);
        // A plateau gives one peak, also at the curve's start.
        for (x, plateau) in
            [(&[0.0f64, 1.0, 2.0, 2.0, 2.0, 1.0, 0.0][..], 2.0..=4.0), (&[2.0, 2.0, 2.0, 1.0, 0.0], 0.0..=2.0)]
        {
            let m = local_maxima(x);
            assert!(m.len() == 1 && plateau.contains(&m[0].0) && m[0].1 >= 2.0, "{x:?}: {m:?}");
        }
        assert!(local_maxima(&[1.0, 1.0, 1.0, 1.0]).is_empty());
        assert!(local_maxima(&[0.0, 1.0]).is_empty());
    }

    #[test]
    fn peak_position_refines_a_parabola_to_its_vertex() {
        let mut g = XorShift64::new(0x5eed_0007);
        for _ in 0..100 {
            let vertex = g.uniform(4.0, 12.0);
            let a: Vec<f64> = (0..18).map(|i| 3.0 - 0.4 * (f64::from(i) - vertex).powi(2)).collect();
            let (pos, val) = peak_position(&a, vertex.round() as usize);
            assert!((pos - vertex).abs() < 0.006, "vertex {vertex}: {pos}");
            assert!(val >= a[vertex.round() as usize] && (val - 3.0).abs() < 1e-4, "vertex {vertex}: {val}");
        }
    }

    #[test]
    fn normalize_peak_scales_the_largest_magnitude_to_one() {
        let mut g = XorShift64::new(0x5eed_0008);
        for n in [1usize, 2, 7, 100] {
            for scale in [1e-3, 1.0, 250.0] {
                let x: Vec<f64> = g.normals(n).into_iter().map(|v| v * scale).collect();
                let y = normalize_peak(&x);
                let m = x.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
                let top = y.iter().fold(0.0f64, |a, &v| a.max(v.abs()));
                assert!((top - 1.0).abs() < 1e-6, "n {n}: peak {top}");
                for (&a, &b) in x.iter().zip(&y) {
                    assert!((b - a / m).abs() < 1e-6, "n {n}: {a} -> {b}");
                }
            }
        }
        assert!(normalize_peak(&[]).is_empty());
        assert_eq!(normalize_peak(&[0.0, 0.0]), [0.0, 0.0]);
        assert_eq!(normalize_peak(&[1e-310, -1e-310]), [1e-310, -1e-310]);
        let y = normalize_peak(&[f64::NAN, 2.0, -4.0]);
        assert_eq!((y[1], y[2]), (0.5, -1.0));
        assert!(y[0].is_nan());
    }
}
