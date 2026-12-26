//! Unit tests of the fraction arithmetic and order against exact `i128` references.

use super::*;
use notebend_testkit::XorShift64;
use std::collections::HashSet;

fn r(n: i32, d: i32) -> Rational32 {
    Rational32::new(n, d)
}

/// Reduced `n / d`, or `None` if `d` is zero.
fn exact(n: i128, d: i128) -> Option<(i128, i128)> {
    if d == 0 {
        return None;
    }
    let (mut a, mut b) = (n.abs(), d.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let s = if (n < 0) == (d < 0) { 1 } else { -1 };
    Some(if n == 0 { (0, 1) } else { (s * n.abs() / a, d.abs() / a) })
}

/// [`exact`] as a `Rational32`, or `None` where it does not fit.
fn exact_fit(n: i128, d: i128) -> Option<Rational32> {
    let (n, d) = exact(n, d)?;
    Some(Rational32 { num: n.try_into().ok()?, den: d.try_into().ok()? })
}

fn words(q: Rational32) -> (i128, i128) {
    (i128::from(q.num), i128::from(q.den))
}

/// An integer in `-m..=m`.
fn small(g: &mut XorShift64, m: i64) -> i32 {
    g.int(-m, m + 1) as i32
}

/// An `i32` of random bit length, randomly signed.
fn big(g: &mut XorShift64) -> i32 {
    let shift = (g.next_u64() % 32) as u32;
    ((g.next_u64() >> 32) as u32).cast_signed() >> shift
}

/// A fraction of two [`big`] parts, or `None` where they do not make one.
fn fraction(g: &mut XorShift64) -> Option<Rational32> {
    exact_fit(big(g).into(), big(g).into())
}

#[test]
fn construction_reduces_and_normalizes_the_sign() {
    assert_eq!(words(r(6, 4)), (3, 2));
    assert_eq!(words(r(-6, -4)), (3, 2));
    assert_eq!(words(r(6, -4)), (-3, 2));
    assert_eq!(words(r(0, -7)), (0, 1));
    assert_eq!(words(r(i32::MIN, 2)), (-(1 << 30), 1));
    assert_eq!(words(r(i32::MIN, i32::MIN)), (1, 1));
    assert_eq!(words(r(12, 18)), (2, 3));
    assert_eq!(words(r(1 << 30, 1 << 29)), (2, 1));
    let mut g = XorShift64::new(0x2545_f491_4f6c_dd1d);
    for _ in 0..200_000 {
        let (n, d) = (small(&mut g, 100_000), small(&mut g, 100_000));
        if d != 0 {
            assert_eq!(Some(words(r(n, d))), exact(n.into(), d.into()), "{n}/{d}");
        }
        let (n, d) = (big(&mut g), big(&mut g));
        if d != 0 {
            assert_eq!(Rational32::reduced(n.into(), d.into()), exact_fit(n.into(), d.into()), "{n}/{d}");
        }
    }
}

#[test]
#[should_panic(expected = "zero denominator")]
fn a_zero_denominator_panics() {
    r(5, 0);
}

#[test]
#[should_panic(expected = "does not fit")]
fn an_unrepresentable_fraction_panics() {
    r(1, i32::MIN);
}

#[test]
fn arithmetic_is_exact_and_checked() {
    let mut g = XorShift64::new(0x9e37_79b9_7f4a_7c15);
    let mut overflowed = 0;
    for i in 0..300_000 {
        // Half the pairs small (exact results), half of random size (overflow at times).
        let (a, b) = if i % 2 == 0 {
            let (an, ad, bn, bd) =
                (small(&mut g, 3000), small(&mut g, 60).max(1), small(&mut g, 3000), small(&mut g, 60).max(1));
            (r(an, ad), r(bn, bd))
        } else {
            let (Some(a), Some(b)) = (fraction(&mut g), fraction(&mut g)) else { continue };
            (a, b)
        };
        let ((an, ad), (bn, bd)) = (words(a), words(b));
        let sum = exact_fit(an * bd + bn * ad, ad * bd);
        assert_eq!(a.checked_add(b), sum, "{a} + {b}");
        assert_eq!(a.checked_sub(b), exact_fit(an * bd - bn * ad, ad * bd), "{a} - {b}");
        assert_eq!(a.checked_mul(b), exact_fit(an * bn, ad * bd), "{a} * {b}");
        assert_eq!(a.checked_div(b), exact_fit(an * bd, ad * bn), "{a} / {b}");
        assert_eq!(a.checked_neg(), exact_fit(-an, ad), "-{a}");
        overflowed += usize::from(sum.is_none());
        if let Some(sum) = sum {
            assert_eq!((a + b, sum - b), (sum, a));
        }
        if i % 2 == 0 {
            let k = small(&mut g, 50);
            assert_eq!(Some(words(a + k)), exact(an + i128::from(k) * ad, ad), "{a} + {k}");
            assert_eq!(Some(words(a - k)), exact(an - i128::from(k) * ad, ad), "{a} - {k}");
            assert_eq!(Some(words(a * k)), exact(an * i128::from(k), ad), "{a} * {k}");
            if k != 0 {
                assert_eq!(Some(words(a / k)), exact(an, ad * i128::from(k)), "{a} / {k}");
            }
            if an != 0 {
                assert_eq!(Some(words(k / a)), exact(i128::from(k) * ad, an), "{k} / {a}");
            }
            assert_eq!(a.to_f64(), an as f64 / ad as f64);
        }
    }
    assert!(overflowed > 1000, "{overflowed}");
}

#[test]
fn overflow_is_checked_at_the_extremes() {
    let (max, min) = (Rational32::int(i32::MAX), Rational32::int(i32::MIN));
    assert_eq!(max.checked_add(Rational32::ONE), None);
    assert_eq!(min.checked_sub(Rational32::ONE), None);
    assert_eq!(min.checked_neg(), None);
    assert_eq!(min.checked_div(Rational32::int(-1)), None);
    assert_eq!(Rational32::int(1 << 16).checked_mul(Rational32::int(1 << 16)), None);
    assert_eq!(r(1, 1 << 16).checked_mul(r(1, 1 << 16)), None);
    assert_eq!(r(1, 65536).checked_add(r(1, 65537)), None);
    assert_eq!(r(3, 2).checked_div(Rational32::ZERO), None);
    // Results that fit stay exact even where the intermediates would not fit an i32.
    assert_eq!(max.checked_add(min), Some(Rational32::int(-1)));
    assert_eq!(r(i32::MAX, 2).checked_mul(r(2, i32::MAX)), Some(Rational32::ONE));
    assert_eq!(r(1, i32::MAX).checked_sub(r(1, i32::MAX)), Some(Rational32::ZERO));
    assert_eq!((max - 1) + 1, max);
}

#[test]
#[should_panic(expected = "attempt to add with overflow")]
fn adding_past_the_range_panics() {
    let _ = Rational32::int(i32::MAX) + 1;
}

#[test]
#[should_panic(expected = "attempt to divide by zero")]
fn dividing_by_zero_panics() {
    let _ = 3 / Rational32::ZERO;
}

#[test]
fn the_order_is_total_and_exact_for_any_values() {
    let mut g = XorShift64::new(0x1234_5678_9abc_def1);
    let exact_cmp = |a: Rational32, b: Rational32| (words(a).0 * words(b).1).cmp(&(words(b).0 * words(a).1));
    let mut values: Vec<Rational32> = Vec::new();
    while values.len() < 3000 {
        values.extend(fraction(&mut g));
    }
    values.extend([Rational32::int(i32::MAX), Rational32::int(i32::MIN), r(1, i32::MAX), r(-1, i32::MAX)]);
    values.extend([r(i32::MAX, i32::MAX - 1), r(i32::MAX - 1, i32::MAX - 2), Rational32::ZERO]);
    for (i, &a) in values.iter().enumerate() {
        for &b in values.iter().skip(i).step_by(7) {
            let ord = a.cmp(&b);
            assert_eq!(ord, exact_cmp(a, b), "{a} cmp {b}");
            assert_eq!(b.cmp(&a), ord.reverse(), "{b} cmp {a}");
            assert_eq!(a.partial_cmp(&b), Some(ord));
            assert_eq!(ord.is_eq(), a == b);
        }
    }
    // A sorted list is ordered pairwise and agrees with the exact order.
    let mut sorted = values.clone();
    sorted.sort();
    assert!(sorted.windows(2).all(|w| exact_cmp(w[0], w[1]).is_le()));
    let mut by_exact = values.clone();
    by_exact.sort_by(|&a, &b| exact_cmp(a, b));
    assert_eq!(sorted, by_exact);
    // Each value has one representation, so equal values are equal and hash alike.
    let set: HashSet<Rational32> = values.iter().copied().collect();
    assert_eq!(set.len(), sorted.windows(2).filter(|w| w[0] != w[1]).count() + 1);
    assert_eq!(HashSet::from([r(2, 4), r(1, 2), r(-3, -6), Rational32::ONE / 2]).len(), 1);
    assert!(r(2_000_000_003, 3) > r(700_000_001, 2) && r(0x7fff_ffff, 2) > r(0x7fff_fffd, 2));
}

#[test]
fn rounding_is_exact_in_every_mode() {
    use RoundMode::*;
    let modes = [HalfAway, Floor, Ceil, Trunc, HalfUp];
    for (n, d, want) in [(5, 2, [3, 2, 3, 2, 3]), (-5, 2, [-3, -3, -2, -2, -2]), (7, 3, [2, 2, 3, 2, 2])] {
        let q = r(n, d);
        for (m, w) in modes.into_iter().zip(want) {
            assert_eq!(q.round(m), w, "{q} {m:?}");
        }
    }
    assert_eq!(r(-1, 3).round(HalfUp), 0);
    assert_eq!(r(-2, 3).round(HalfUp), -1);
    assert_eq!(
        (r(-5, 2).floor(), r(-5, 2).ceil(), r(4, 1).floor()),
        (Rational32::int(-3), Rational32::int(-2), r(4, 1))
    );
    for (q, want) in [(Rational32::int(i32::MAX), i32::MAX), (Rational32::int(i32::MIN), i32::MIN)] {
        assert!(modes.iter().all(|&m| q.round(m) == want), "{q}");
    }
    assert_eq!(r(i32::MAX, 2).round(HalfUp), 1 << 30);
    assert_eq!(r(i32::MIN + 1, 2).round(HalfAway), -(1 << 30));
    assert_eq!(r(i32::MAX - 1, i32::MAX).round(Ceil), 1);
    // A double holds an `i32` fraction closely enough that rounding it gives the exact result.
    let mut g = XorShift64::new(0x5851_f42d_4c95_7f2d);
    for _ in 0..200_000 {
        let Some(q) = fraction(&mut g) else { continue };
        for m in modes {
            assert_eq!(f64::from(q.round(m)), m.round(q.to_f64()), "{q} {m:?}");
        }
    }
}

#[test]
fn rounding_to_a_grid_rejects_what_does_not_fit() {
    use RoundMode::*;
    let grid = Rational32::round_to_grid;
    assert_eq!(grid(1.3, r(1, 4), HalfUp), Some(r(5, 4)));
    assert_eq!(grid(1.3, r(2, 3), HalfUp), Some(r(4, 3)));
    assert_eq!(grid(0.1, r(1, 4), HalfUp), Some(Rational32::ZERO));
    assert_eq!(grid(-2.5, Rational32::ONE, HalfAway), Some(Rational32::int(-3)));
    assert_eq!(grid(2_147_483_647.2, Rational32::ONE, HalfUp), Some(Rational32::int(i32::MAX)));
    assert_eq!(grid(-2_147_483_648.0, Rational32::ONE, HalfUp), Some(Rational32::int(i32::MIN)));
    assert_eq!(grid(2_147_483_647.5, Rational32::ONE, HalfUp), None);
    assert_eq!(grid(1e9, r(1, 4), HalfUp), None);
    assert_eq!(grid(3e9, Rational32::int(3), HalfUp), None);
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(grid(x, r(1, 4), HalfUp), None);
    }
}

#[test]
fn conversions_and_display() {
    const QUARTER: Rational32 = Rational32::new(2, 8);
    assert_eq!(r(-3, 4).to_f64(), -0.75);
    assert_eq!(r(1, 3).to_f64(), 1.0 / 3.0);
    assert_eq!(format!("{} {} {}", r(17, 4), r(-3, 1), r(6, 4)), "17/4 -3 3/2");
    assert_eq!(format!("{:?}", r(-3, 4)), "Rational32 { num: -3, den: 4 }");
    assert!(r(3, 1).is_integer() && !r(3, 2).is_integer());
    assert_eq!(QUARTER, r(1, 4));
    assert_eq!(Rational32::from(-3), Rational32::int(-3));
}

#[test]
fn deserializing_accepts_only_reduced_fractions() {
    let de = |num: i32, den: i32| serde_json::from_value::<Rational32>(serde_json::json!({"num": num, "den": den}));
    assert_eq!(de(3, 2).unwrap(), r(3, 2));
    assert_eq!(de(-7, 1).unwrap(), Rational32::int(-7));
    assert_eq!(de(i32::MIN, 1).unwrap(), Rational32::int(i32::MIN));
    for (num, den) in [(1, 0), (0, 0), (-1, 0)] {
        assert_eq!(de(num, den).unwrap_err().to_string(), format!("fraction {num}/{den} has a zero denominator"));
    }
    for (num, den) in [(6, 4), (3, -2), (0, 5), (1, i32::MIN), (0, -1)] {
        let msg = format!("fraction {num}/{den} is not in lowest terms with a positive denominator");
        assert_eq!(de(num, den).unwrap_err().to_string(), msg);
    }
    // The bincode layout is the two fields in order, as cache entries store it.
    let bytes = bincode::serialize(&r(-5, 8)).unwrap();
    assert_eq!(bytes, bincode::serialize(&(-5i32, 8i32)).unwrap());
    assert_eq!(bincode::deserialize::<Rational32>(&bytes).unwrap(), r(-5, 8));
    let zero_den = bincode::serialize(&(0i32, 0i32)).unwrap();
    let err = bincode::deserialize::<Rational32>(&zero_den).unwrap_err().to_string();
    assert_eq!(err, "fraction 0/0 has a zero denominator");
}
