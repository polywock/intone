//! Peaks of sampled curves: first maximum, sub-sample refinement, and local extrema.

use super::lagrange4;

/// First of `items` with the largest `key`, and that key; `None` if empty.
pub(crate) fn first_max_by<T>(items: impl IntoIterator<Item = T>, mut key: impl FnMut(&T) -> f64) -> Option<(T, f64)> {
    items
        .into_iter()
        .map(|item| {
            let k = key(&item);
            (item, k)
        })
        .reduce(|best, cur| if cur.1 > best.1 { cur } else { best })
}

/// Index and value of the first largest element of `v`.
pub(crate) fn first_max(v: &[f64]) -> Option<(usize, f64)> {
    first_max_by(v.iter().copied().enumerate(), |&(_, x)| x).map(|(item, _)| item)
}

/// 4-point Lagrange cubic through the samples around `x`. `x` truncates toward zero to pick its
/// interval; missing neighbors repeat the end samples. Beyond the ends the value is the end sample.
fn cubic_at(a: &[f64], x: f64) -> f64 {
    let n = a.len();
    let Ok(k) = usize::try_from(x as i64) else {
        return a[0];
    };
    if k >= n - 1 {
        return a[n - 1];
    }
    let t = x - k as f64;
    lagrange4([a[k.saturating_sub(1)], a[k], a[k + 1], a[(k + 2).min(n - 1)]], t)
}

/// A peak refined between samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefinedPeak {
    /// Fractional sample position.
    pub(crate) position: f64,
    pub(crate) value: f64,
}

/// Refines the peak at sample `i` of `a` to a sub-sample position and value.
///
/// Walks the cubic in `step`s toward the higher neighbor while it rises. Returns sample `i` as is
/// near the ends, for `step` above 0.5, or at a local maximum.
pub(crate) fn refine_peak(a: &[f64], i: usize, step: f64) -> RefinedPeak {
    let n = a.len();
    let fi = i as f64;
    let at_sample = RefinedPeak { position: fi, value: a[i] };
    if i < 2 || i + 3 > n || step > 0.5 {
        return at_sample;
    }
    let (lo_x, hi_x) = (fi - step, fi + step);
    let (lo, hi, c) = (cubic_at(a, lo_x), cubic_at(a, hi_x), a[i]);
    if c >= lo && c >= hi {
        return at_sample;
    }
    let (mut position, mut value, dx) = if hi > lo { (hi_x, hi, step) } else { (lo_x, lo, -step) };
    // With `c` below a neighbor, the chosen side rises from `c` unless a NaN is involved.
    if value.is_nan() || c.is_nan() {
        return at_sample;
    }
    loop {
        let next = position + dx;
        let v = cubic_at(a, next);
        // A NaN stops the walk too.
        if v > value {
            (position, value) = (next, v);
        } else {
            return RefinedPeak { position, value };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slope {
    Falling,
    Rising,
}

/// A local minimum or maximum of a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Extremum {
    /// The sample index, as a float.
    pub(crate) position: f64,
    pub(crate) value: f64,
}

impl Extremum {
    fn at(position: usize, value: f64) -> Extremum {
        Extremum { position: position as f64, value }
    }
}

/// Local minima and maxima of `v`, alternating, starting and ending on a minimum.
///
/// A plateau reports its middle sample. Sample 0 and the last sample are added to make that so.
pub(crate) fn extrema(v: &[f64]) -> Vec<Extremum> {
    let n = v.len();
    let mut out: Vec<Extremum> = Vec::new();
    if n <= 2 {
        return out;
    }
    let mut plateau = 0usize;
    let mut slope: Option<Slope> = None;
    for i in 1..n - 1 {
        let (a, b, c) = (v[i - 1], v[i], v[i + 1]);
        let valley = match slope {
            Some(s) if a == b => {
                plateau += 1;
                s == Slope::Falling
            }
            _ if a == b && c == b => {
                plateau += 1;
                continue;
            }
            _ => {
                let reference = if a == b { c } else { a };
                plateau = if a == b { plateau + 1 } else { 0 };
                let falling = b <= reference;
                slope = Some(if falling { Slope::Falling } else { Slope::Rising });
                falling
            }
        };
        let pos = i - plateau / 2;
        if valley {
            if b <= a && b < c {
                out.push(Extremum::at(pos, b));
            }
        } else if a <= b && c < b {
            if out.is_empty() {
                out.push(Extremum::at(0, v[0]));
            }
            out.push(Extremum::at(pos, b));
        }
    }
    if out.len() > 1 && out.len().is_multiple_of(2) {
        out.push(Extremum::at(n - 1, v[n - 1]));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;
    use std::f64::consts::TAU;

    #[test]
    fn first_max_takes_the_first_of_equal_maxima() {
        assert_eq!(first_max(&[]), None);
        assert_eq!(first_max(&[1.0, 3.0, -2.0, 3.0]), Some((1, 3.0)));
    }

    #[test]
    fn first_max_by_takes_the_first_of_equal_maxima() {
        assert_eq!(first_max_by(Vec::<u8>::new(), |_| 0.0), None);
        assert_eq!(first_max_by([1.0, 3.0, -2.0, 3.0].into_iter().enumerate(), |x| x.1), Some(((1, 3.0), 3.0)));
    }

    #[test]
    fn cubic_interpolates_the_samples_and_cubics() {
        let a: Vec<f64> = (0..8).map(|i| f64::from(i * i * i) - 4.0 * f64::from(i)).collect();
        for (k, &y) in a.iter().enumerate() {
            assert_eq!(cubic_at(&a, k as f64), y, "sample {k}");
        }
        assert!((cubic_at(&a, 3.5) - (3.5 * 3.5 * 3.5 - 14.0)).abs() < 1e-4);
        assert_eq!(cubic_at(&a, -2.0), a[0]);
        assert_eq!(cubic_at(&a, 9.0), a[7]);
    }

    #[test]
    fn extrema_report_plateau_middles_and_refined_peaks_move_between_samples() {
        let v = [0.0, 2.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 0.0];
        let got: Vec<(f64, f64)> = extrema(&v).iter().map(|e| (e.position, e.value)).collect();
        assert_eq!(got, vec![(0.0, 0.0), (1.0, 2.0), (3.0, 1.0), (6.0, 3.0), (8.0, 0.0)]);
        assert!(extrema(&[1.0, 2.0]).is_empty());
        let a = [0.0, 1.0, 3.0, 4.0, 3.0, 1.0, 0.0];
        assert_eq!(refine_peak(&a, 3, 0.1), RefinedPeak { position: 3.0, value: 4.0 });
        let RefinedPeak { position, value } = refine_peak(&[0.0, 1.0, 3.0, 4.0, 4.0, 1.0, 0.0], 3, 0.05);
        assert!(position > 3.0 && position < 4.0 && value > 4.0, "{position} {value}");
    }

    #[test]
    fn refine_peak_finds_the_vertex_of_a_parabola() {
        let mut g = XorShift64::new(20_261_125);
        for _ in 0..200 {
            let n = 24;
            let vertex = g.uniform(5.0, 18.0);
            let (height, curvature) = (g.uniform(-5.0, 5.0), g.uniform(0.05, 2.0));
            let a: Vec<f64> = (0..n).map(|i| height - curvature * (i as f64 - vertex).powi(2)).collect();
            let i = vertex.round() as usize;
            for step in [0.01, 0.1, 0.25, 0.5] {
                let p = refine_peak(&a, i, step);
                let pos = p.position;
                // The walk stops at the step nearest the vertex (the cubic is exact on a parabola).
                assert!((pos - vertex).abs() <= step / 2.0 + 1e-3, "vertex {vertex} step {step}: {pos}");
                let want = height - curvature * (pos - vertex).powi(2);
                assert!((p.value - want).abs() < 1e-4 * (1.0 + height.abs()), "value {} vs {want}", p.value);
                assert!(p.value >= a[i]);
            }
            // Steps above 0.5 and samples near the ends are not refined.
            let unrefined =
                |i: usize, step: f64| refine_peak(&a, i, step) == RefinedPeak { position: i as f64, value: a[i] };
            assert!(unrefined(i, 0.6));
            assert!(unrefined(0, 0.1) && unrefined(1, 0.1) && unrefined(n - 2, 0.1) && unrefined(n - 1, 0.1));
        }
        // A sample that is already the maximum of its cubic stays put.
        let a: Vec<f64> = (0..20).map(|i| -((f64::from(i) - 9.0).powi(2))).collect();
        assert_eq!(refine_peak(&a, 9, 0.01), RefinedPeak { position: 9.0, value: 0.0 });
        // On a sampled sine, the refined peak lands on the true maximum.
        let a: Vec<f64> = (0..60).map(|i| (TAU * (f64::from(i) + 0.37) / 24.0).sin()).collect();
        let p = refine_peak(&a, 6, 0.01);
        assert!((p.position - (6.0 - 0.37)).abs() < 0.02, "{p:?}");
        assert!((p.value - 1.0).abs() < 1e-3, "{p:?}");
    }

    fn positions(e: &[Extremum]) -> Vec<f64> {
        e.iter().map(|e| e.position).collect()
    }

    /// The structural promises of [`extrema`] for curve `v`.
    fn check_extrema(v: &[f64], what: &str) {
        let e = extrema(v);
        if v.len() <= 2 {
            assert!(e.is_empty(), "{what}");
            return;
        }
        assert!(e.is_empty() || e.len() % 2 == 1, "{what}: {} extrema", e.len());
        assert!(e.windows(2).all(|w| w[0].position < w[1].position), "{what}: positions {:?}", positions(&e));
        for (k, x) in e.iter().enumerate() {
            let p = x.position as usize;
            assert_eq!(x.position, p as f64, "{what}: whole sample positions");
            assert_eq!(x.value, v[p], "{what}: the value at the position");
            // Entries alternate minimum, maximum, minimum, ...
            let is_max = k % 2 == 1;
            for j in [k.wrapping_sub(1), k + 1] {
                if let Some(o) = e.get(j) {
                    assert!(if is_max { x.value >= o.value } else { x.value <= o.value }, "{what}: entry {k} vs {j}");
                }
            }
            // Interior entries are local extrema of the curve.
            if p > 0 && p + 1 < v.len() {
                let (l, c, r) = (v[p - 1], v[p], v[p + 1]);
                assert!(if is_max { c >= l && c >= r } else { c <= l && c <= r }, "{what}: entry {k} at {p}");
            }
        }
    }

    #[test]
    fn extrema_alternate_at_the_turning_points() {
        // A sine with period 40, its maxima nearest samples 10, 50, ... and its minima 30, 70, ...
        let v: Vec<f64> = (0..200).map(|i| (TAU * (f64::from(i) + 0.3) / 40.0).sin()).collect();
        let e = extrema(&v);
        let want: Vec<f64> = std::iter::once(0.0).chain((0..10).map(|k| f64::from(10 + 20 * k))).collect();
        assert_eq!(positions(&e), want);
        check_extrema(&v, "sine");

        let mut g = XorShift64::new(0xe7_7e3a);
        for n in [0usize, 1, 2, 3, 4, 5, 8, 13, 40, 200, 1000] {
            for quant in [0.0f64, 0.5, 2.0] {
                let mut acc = 0.0;
                let v: Vec<f64> = (0..n)
                    .map(|i| {
                        acc += g.normal();
                        let x = acc + (i as f64 * 0.2).sin() * 3.0;
                        if quant > 0.0 { (x / quant).round() * quant } else { x }
                    })
                    .collect();
                check_extrema(&v, &format!("n {n} quant {quant}"));
            }
        }
        check_extrema(&[1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 1.0, 1.0, 0.0, 0.0, 0.0, 4.0, 4.0], "plateaus");
        assert!(extrema(&[2.0; 10]).is_empty());
    }
}
