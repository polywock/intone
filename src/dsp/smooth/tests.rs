//! The smoothers and the shelf against their definitions.

use super::*;
use crate::dsp::test_curves::curve;
use crate::util::index::{get_signed, index_of, signed};
use notebend_testkit::{XorShift64, assert_f64_eq};
use std::f64::consts::{FRAC_PI_2, TAU};

#[test]
fn hann_smoothing_keeps_constants() {
    let flat = vec![2.5; 50];
    assert!(smooth_hann(&flat, 4.0, FirEdge::Hold).iter().all(|v| (v - 2.5).abs() < 1e-12));
    assert_eq!(smooth_hann(&flat, 0.5, FirEdge::Zero), flat);
}

fn peak(x: &[f64]) -> f64 {
    x.iter().fold(0.0f64, |m, &v| m.max(v.abs()))
}

/// Asserts `got` is within `rel` of `want`, relative to `want`'s peak magnitude.
fn assert_close(got: &[f64], want: &[f64], rel: f64, what: &str) {
    let scale = want.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    assert_close_to_scale(got, want, rel, scale, what);
}

fn assert_close_to_scale(got: &[f64], want: &[f64], rel: f64, scale: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = scale.max(1e-30);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= rel * scale, "{what}: sample {i}: {g} vs {w} (scale {scale:e})");
    }
}

fn sum_of(x: &[f64]) -> f64 {
    x.iter().sum()
}

/// Reference one-pole smoother in `f64`: a time constant of padding each side, then the passes.
fn one_pole_reference(x: &[f64], a: f64, edge: PoleEdge, passes: Passes) -> Vec<f64> {
    let n = x.len();
    // Pad length as the smoother derives it.
    let pad = ((-2.5 / a.ln()) as usize).max(1);
    let (pre, post): (Vec<f64>, Vec<f64>) = match edge {
        PoleEdge::Zero => (vec![0.0; pad], vec![0.0; pad]),
        PoleEdge::Hold => (vec![x[0]; pad], vec![x[n - 1]; pad]),
        PoleEdge::Given { pre, post } => (vec![pre; pad], vec![post; pad]),
        PoleEdge::Odd => (
            (0..pad).rev().map(|j| 2.0 * x[0] - x[(j + 1).min(n - 1)]).collect(),
            (0..pad).map(|j| 2.0 * x[n - 1] - x[(n - 1).saturating_sub(j + 1)]).collect(),
        ),
    };
    let mut ext: Vec<f64> = pre.iter().chain(x).chain(&post).copied().collect();
    let mut y = ext[0];
    for v in &mut ext[1..] {
        y = *v + (y - *v) * a;
        *v = y;
    }
    if passes == Passes::ForwardBackward {
        // The trailing pad is filtered again from the end of the forward pass.
        for v in ext[pad..].iter_mut().rev() {
            y = *v + (y - *v) * a;
            *v = y;
        }
    }
    ext[pad..pad + n].to_vec()
}

const POLE_EDGES: [PoleEdge; 4] =
    [PoleEdge::Zero, PoleEdge::Hold, PoleEdge::Odd, PoleEdge::Given { pre: 0.7, post: -1.3 }];

const BOTH_PASSES: [Passes; 2] = [Passes::Forward, Passes::ForwardBackward];

#[test]
fn one_pole_smoother_follows_its_recurrence() {
    let mut rng = XorShift64::new(0x9e37_79b9_7f4a_7c15);
    let mut sizes: Vec<usize> = (1..=20).collect();
    sizes.extend([63, 257, 1000, 4410]);
    for &n in &sizes {
        for a in [1e-30f64, 0.05, 0.3, 0.778_800_8, 0.9, 0.99, 0.9995] {
            for edge in POLE_EDGES {
                for passes in BOTH_PASSES {
                    let mut x = curve(&mut rng, n);
                    if let PoleEdge::Given { .. } = edge {
                        // Pads of the curve's scale.
                        let s = peak(&x).max(1e-3);
                        for v in &mut x {
                            *v /= s;
                        }
                    }
                    let mut got = x.clone();
                    one_pole_inplace(&mut got, a, edge, passes);
                    let want = one_pole_reference(&x, a, edge, passes);
                    // Relative to the input and pad levels.
                    let scale = peak(&x).max(if let PoleEdge::Given { .. } = edge { 1.3 } else { 0.0 });
                    assert_close_to_scale(
                        &got,
                        &want,
                        1e-4,
                        scale,
                        &format!("one_pole n {n} a {a} {edge:?} {passes:?}"),
                    );
                }
            }
        }
    }
    // A zero coefficient passes the curve through.
    let x = curve(&mut rng, 100);
    let mut y = x.clone();
    one_pole_inplace(&mut y, 0.0, PoleEdge::Odd, Passes::ForwardBackward);
    assert_eq!(y, x);
}

#[test]
fn one_pole_smoother_keeps_levels_and_is_linear() {
    let mut rng = XorShift64::new(0x0bad_5eed_1234_5678);
    for t in [0.5f64, 2.1, 37.3, 400.0] {
        for passes in BOTH_PASSES {
            // A held constant stays constant: DC gain 1.
            let c = vec![-3.25f64; 300];
            assert_eq!(smooth_one_pole(&c, t, PoleEdge::Hold, passes), c);
            assert_eq!(smooth_one_pole(&c, t, PoleEdge::Given { pre: -3.25, post: -3.25 }, passes), c);
            // Linear for edges that add no values of their own.
            let (x, y) = (curve(&mut rng, 500), curve(&mut rng, 500));
            let mix: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| 2.0 * a - 0.5 * b).collect();
            for edge in [PoleEdge::Zero, PoleEdge::Hold, PoleEdge::Odd] {
                let (sx, sy) = (smooth_one_pole(&x, t, edge, passes), smooth_one_pole(&y, t, edge, passes));
                let want: Vec<f64> = sx.iter().zip(&sy).map(|(&a, &b)| 2.0 * a - 0.5 * b).collect();
                let got = smooth_one_pole(&mix, t, edge, passes);
                assert_close(&got, &want, 1e-5, &format!("linearity T {t} {edge:?} {passes:?}"));
            }
        }
    }
}

#[test]
fn forward_backward_one_pole_has_no_phase_lag() {
    // A symmetric bump far from the ends of a silent curve.
    let n = 4001;
    let mid = 2000.0;
    let bump: Vec<f64> = (0..n).map(|i| (-((f64::from(i) - mid) / 30.0).powi(2)).exp()).collect();
    let centroid = |y: &[f64]| y.iter().enumerate().map(|(i, &v)| i as f64 * v).sum::<f64>() / sum_of(y);
    for t in [2.0f64, 10.0, 40.0] {
        let a = (-2.5f64 / t).exp();
        let fb = smooth_one_pole(&bump, t, PoleEdge::Zero, Passes::ForwardBackward);
        let fwd = smooth_one_pole(&bump, t, PoleEdge::Zero, Passes::Forward);
        let scale = peak(&fb);
        for k in 0..1500 {
            let (l, r) = (fb[2000 - k], fb[2000 + k]);
            assert!((l - r).abs() < 1e-5 * scale, "T {t}: the output is symmetric about the bump ({k})");
        }
        assert!((centroid(&fb) - mid).abs() < 1e-3, "T {t}: centered at {}", centroid(&fb));
        // One pass delays the bump by a / (1 - a); both keep its area.
        let lag = a / (1.0 - a);
        assert!(
            (centroid(&fwd) - mid - lag).abs() < 1e-3 * (1.0 + lag),
            "T {t}: lag {} vs {lag}",
            centroid(&fwd) - mid
        );
        for y in [&fb, &fwd] {
            assert!((sum_of(y) - sum_of(&bump)).abs() < 1e-4 * sum_of(&bump), "T {t}: area");
        }
    }
}

#[test]
fn smooth_one_pole_is_one_pole_inplace_with_the_time_constant_coefficient() {
    let mut rng = XorShift64::new(0x1234_0000_9876_0001);
    let x = curve(&mut rng, 500);
    for t in [0.0f64, 1e-310, 1e-39, 0.4, 2.1, 5.0, 102.4, 1e6] {
        let mut want = x.clone();
        let a = (-2.5 / t).exp();
        if t >= f64::MIN_POSITIVE && a >= f64::MIN_POSITIVE {
            one_pole_inplace(&mut want, a, PoleEdge::Odd, Passes::ForwardBackward);
        }
        let got = smooth_one_pole(&x, t, PoleEdge::Odd, Passes::ForwardBackward);
        assert_f64_eq(&got, &want, &format!("smooth_one_pole T {t}"));
    }
    assert!(smooth_one_pole(&[], 5.0, PoleEdge::Hold, Passes::ForwardBackward).is_empty());
}

/// Reference FIR: `x` convolved with the centred `kernel` in `f64`, extended as `edge` says.
fn fir_reference(x: &[f64], kernel: &[f64], edge: FirEdge) -> Vec<f64> {
    let n = signed(x.len());
    // Tap `h` of the (non-empty) kernel is its centre.
    let h = signed((kernel.len() - 1) / 2);
    let at = |i: i64| -> f64 {
        if let Some(&v) = get_signed(x, i) {
            return v;
        }
        let (first, last) = (x[0], x[x.len() - 1]);
        match edge {
            FirEdge::Zero => 0.0,
            FirEdge::Hold => {
                if i < 0 {
                    first
                } else {
                    last
                }
            }
            FirEdge::Odd => {
                if i < 0 {
                    2.0 * first - x[index_of(-i)]
                } else {
                    2.0 * last - x[index_of(2 * (n - 1) - i)]
                }
            }
            FirEdge::Circular => x[index_of(i.rem_euclid(n))],
        }
    };
    (0..n).map(|i| kernel.iter().zip(i - h..).map(|(&k, p)| k * at(p)).sum()).collect()
}

fn normalized(v: Vec<f64>) -> Vec<f64> {
    let s: f64 = v.iter().sum();
    v.into_iter().map(|k| k / s).collect()
}

/// Taps of [`smooth_hann`]: a periodic Hann window one tap longer, without its leading zero.
fn hann_kernel(t: f64) -> Vec<f64> {
    let h = (t.round() as usize).min(127);
    let m = 2 * h + 2;
    normalized((1..m).map(|k| 0.5 * (1.0 - (TAU * k as f64 / m as f64).cos())).collect())
}

/// Taps of [`smooth_cos`].
fn cos_kernel(t: f64) -> Vec<f64> {
    let h = t.round() as i64;
    normalized((-h..=h).map(|i| (FRAC_PI_2 / t * i as f64).cos()).collect())
}

const FIR_EDGES: [FirEdge; 4] = [FirEdge::Zero, FirEdge::Hold, FirEdge::Odd, FirEdge::Circular];

type Fir = fn(&[f64], f64, FirEdge) -> Vec<f64>;

type Taps = fn(f64) -> Vec<f64>;

/// The FIR smoothers with their names and taps.
fn firs() -> [(&'static str, Fir, Taps); 2] {
    [("hann", smooth_hann, hann_kernel), ("cos", smooth_cos, cos_kernel)]
}

#[test]
fn fir_smoothers_convolve_with_their_windows() {
    let mut rng = XorShift64::new(0x0f1e_2d3c_4b5a_6978);
    let mut sizes: Vec<usize> = (1..=12).collect();
    sizes.extend([31, 100, 441, 1000]);
    for (name, smooth, kernel) in firs() {
        for &n in &sizes {
            for t in [1.0f64, 1.499_999_9, 1.5, 2.0, 2.5, 3.3, 7.0, 12.0, 30.0, 127.6, 200.0] {
                let k = kernel(t);
                for edge in FIR_EDGES {
                    let x = curve(&mut rng, n);
                    let got = smooth(&x, t, edge);
                    assert_eq!(got.len(), n);
                    let short = k.len() / 2 >= n;
                    if short && matches!(edge, FirEdge::Odd | FirEdge::Circular) {
                        assert!(got.iter().all(|v| v.is_finite()), "{name} n {n} T {t} {edge:?}");
                        continue;
                    }
                    let want = fir_reference(&x, &k, edge);
                    assert_close(&got, &want, 1e-5, &format!("{name} n {n} T {t} {edge:?}"));
                }
            }
            // Windows of one tap pass the curve through.
            let x = curve(&mut rng, n);
            for t in [0.0, 0.5, 0.999, f64::NAN] {
                assert_eq!(smooth(&x, t, FirEdge::Odd), x, "{name} T {t}");
            }
        }
        assert!(smooth(&[], 2.0, FirEdge::Odd).is_empty());
    }
}

#[test]
fn fir_smoothers_keep_lines_and_are_zero_phase() {
    let mut rng = XorShift64::new(0x5150_0000_0000_0007);
    for (name, smooth, _) in firs() {
        for t in [1.0f64, 3.3, 12.0, 60.0] {
            for n in [2usize, 3, 10, 200] {
                // Constants are kept with held ends, lines with odd ones (symmetric, sum 1).
                let c = vec![1.75f64; n];
                assert_close(&smooth(&c, t, FirEdge::Hold), &c, 1e-6, &format!("{name} T {t} n {n} constant"));
                let line: Vec<f64> = (0..n).map(|i| 0.5 - 0.03 * i as f64).collect();
                assert_close(&smooth(&line, t, FirEdge::Odd), &line, 1e-5, &format!("{name} T {t} n {n} line"));
            }
            let x = curve(&mut rng, 300);
            let rev: Vec<f64> = x.iter().rev().copied().collect();
            for edge in FIR_EDGES {
                // Smoothing commutes with time reversal: no phase shift.
                let mut back = smooth(&rev, t, edge);
                back.reverse();
                assert_close(&back, &smooth(&x, t, edge), 1e-5, &format!("{name} T {t} {edge:?} reversed"));
                // Linear in the curve.
                let y = curve(&mut rng, 300);
                let mix: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| a + 3.0 * b).collect();
                let (sx, sy) = (smooth(&x, t, edge), smooth(&y, t, edge));
                let want: Vec<f64> = sx.iter().zip(&sy).map(|(&a, &b)| a + 3.0 * b).collect();
                assert_close(&smooth(&mix, t, edge), &want, 1e-5, &format!("{name} T {t} {edge:?} linearity"));
            }
        }
    }
}

/// RMS gain from `x` to `y` over the middle half, away from start-up.
fn middle_gain(x: &[f64], y: &[f64]) -> f64 {
    let (a, b) = (x.len() / 4, 3 * x.len() / 4);
    let rms = |v: &[f64]| (v[a..b].iter().map(|&s| s.powi(2)).sum::<f64>() / (b - a) as f64).sqrt();
    rms(y) / rms(x)
}

#[test]
fn shelf_gains_match_the_requested_levels() {
    let n = 40000;
    for (db, f, q, sr) in [
        (-6.0f64, 2000.0, 0.7f64, 44100.0),
        (12.0, 500.0, 0.5, 44100.0),
        (-18.0, 3000.0, 0.8, 48000.0),
        (-30.0, 5000.0, 1.0, 48000.0),
        (6.0, 1000.0, std::f64::consts::FRAC_1_SQRT_2, 22050.0),
    ] {
        // Run forward and backward, the shelf applies its gain twice.
        let full = 10f64.powf(db / 10.0);
        let dc = vec![0.5f64; n];
        let nyquist: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.5 } else { -0.5 }).collect();
        // At the corner a cookbook shelf has half its gain in dB.
        let w = TAU * f / sr;
        let corner: Vec<f64> = (0..n).map(|i| 0.5 * (w * i as f64).sin()).collect();
        for kind in [ShelfKind::Low, ShelfKind::High] {
            let run = |x: &[f64]| Shelf { kind, gain_db: db, corner_hz: f, q }.apply(x, sr);
            let (want_dc, want_nyquist) = match kind {
                ShelfKind::Low => (full, 1.0),
                ShelfKind::High => (1.0, full),
            };
            let what = format!("shelf {db} dB at {f} Hz Q {q} sr {sr} {kind:?}");
            for (name, x, want) in
                [("dc", &dc, want_dc), ("nyquist", &nyquist, want_nyquist), ("corner", &corner, full.sqrt())]
            {
                let got = middle_gain(x, &run(x));
                assert!((got / want - 1.0).abs() < 2e-3, "{what}: {name} gain {got} vs {want}");
            }
        }
    }
}

#[test]
fn shelf_is_linear_and_flat_at_zero_db() {
    let mut rng = XorShift64::new(0x1234_5678_9abc_def1);
    for n in [0usize, 1, 2, 3, 17, 441, 2000] {
        let x = curve(&mut rng, n);
        let y = curve(&mut rng, n);
        for kind in [ShelfKind::Low, ShelfKind::High] {
            let flat = Shelf { kind, gain_db: 0.0, corner_hz: 1500.0, q: 0.7 };
            assert_close(&flat.apply(&x, 44100.0), &x, 1e-5, &format!("0 dB n {n}"));
            let mix: Vec<f64> = x.iter().zip(&y).map(|(&a, &b)| a - 2.0 * b).collect();
            let cut = Shelf { kind, gain_db: -9.0, corner_hz: 800.0, q: 0.9 };
            let (sx, sy) = (cut.apply(&x, 44100.0), cut.apply(&y, 44100.0));
            assert_eq!((sx.len(), sy.len()), (n, n));
            let want: Vec<f64> = sx.iter().zip(&sy).map(|(&a, &b)| a - 2.0 * b).collect();
            // f64 rounding scales with the terms, not their difference, which can cancel.
            let peak = |v: &[f64]| v.iter().fold(0.0f64, |m, &s| m.max(s.abs()));
            let scale = peak(&sx) + 2.0 * peak(&sy);
            let got = cut.apply(&mix, 44100.0);
            assert_close_to_scale(&got, &want, 4e-5, scale, &format!("linearity n {n}"));
            // The corner is capped at Nyquist.
            assert_eq!(
                Shelf { kind, gain_db: 3.0, corner_hz: 30000.0, q: 0.7 }.apply(&x, 44100.0),
                Shelf { kind, gain_db: 3.0, corner_hz: 22050.0, q: 0.7 }.apply(&x, 44100.0)
            );
        }
    }
}
