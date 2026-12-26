//! Ratio arithmetic for the tracker: continued-fraction approximation, and the Farey table scoring
//! how close a ratio is to a simple fraction.

/// The ratio `a / b`, folded to be at least 1.
pub(super) fn folded_ratio(a: f64, b: f64) -> f64 {
    let r = a / b;
    if r < 1.0 { 1.0 / r } else { r }
}

/// The best approximation `(numerator, denominator)` of `x` by a continued-fraction convergent with
/// both terms at most `max_den`: the first within `1e-6` of `x`, else the last before either
/// exceeds `max_den`.
pub(super) fn continued_fraction(x: f64, max_den: i32) -> (i32, i32) {
    let max = i64::from(max_den);
    // The two previous convergents `(p, q)`, by the usual recurrence.
    let (mut prev, mut cur) = ((0i64, 1i64), (1i64, 0i64));
    let mut best = (1, 1);
    let mut v = x;
    for _ in 0..64 {
        // `as` saturates, and a saturated term overshoots `max_den` at once.
        let a = v.trunc() as i64;
        let next = (a.saturating_mul(cur.0).saturating_add(prev.0), a.saturating_mul(cur.1).saturating_add(prev.1));
        (prev, cur) = (cur, next);
        let (p, q) = next;
        if q > max || p > max {
            return best;
        }
        // Both fit in `i32`: they are at most `max_den`.
        let convergent = (p as i32, q as i32);
        if (p as f64 / q as f64 - x).abs() < 1e-6 {
            return convergent;
        }
        best = convergent;
        let frac = v - v.trunc();
        v = if frac != 0.0 && frac.is_finite() { 1.0 / frac } else { f64::INFINITY };
    }
    best
}

/// Whether the ratio of two periods is nearest to 1 among the fractions [`continued_fraction`]
/// finds with denominators up to 8.
pub(super) fn is_unison(ratio: f64) -> bool {
    continued_fraction(ratio, 8) == (1, 1)
}

/// The Farey sequence of `order` with each neighboring pair's mediant between them: `[f0, m01, f1,
/// ..]`, fractions at even and mediants at odd indices.
pub(super) fn farey_table(order: i64) -> Vec<f64> {
    let mut fracs: Vec<(i64, i64)> = Vec::new();
    for d in 1..=order {
        for n in 0..=d {
            let g = gcd(n, d);
            let f = (n / g, d / g);
            if !fracs.contains(&f) {
                fracs.push(f);
            }
        }
    }
    fracs.sort_by(|a, b| (a.0 * b.1).cmp(&(b.0 * a.1)));
    let quotient = |n: i64, d: i64| n as f64 / d as f64;
    let mut out = Vec::with_capacity(2 * fracs.len());
    for (i, &(n, d)) in fracs.iter().enumerate() {
        out.push(quotient(n, d));
        if let Some(&(n2, d2)) = fracs.get(i + 1) {
            out.push(quotient(n + n2, d + d2));
        }
    }
    out
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 { a.abs() } else { gcd(b, a % b) }
}

/// How close `|x|` (or its reciprocal, folded into `[0, 1]`) is to the nearest fraction of a
/// [`farey_table`]: 1 on a fraction, falling linearly to 0 at the neighboring mediant.
pub(super) fn ratio_closeness(x: f64, table: &[f64]) -> f64 {
    let count = table.len();
    debug_assert!(count % 2 == 1, "a Farey table ends on a fraction");
    let a = x.abs();
    let a = if a > 1.0 { 1.0 / a } else { a };
    // The first mediant above `a` (or past the end); the fraction below it is the nearest one.
    let above = (1..count).step_by(2).find(|&i| a < table[i]).unwrap_or(count);
    let frac = table[above - 1];
    // The mediant on the side of the fraction that `a` lies on (the inner one at either end).
    let mediant = match (a <= frac, above) {
        (true, 1) => 1,
        (false, _) if above < count => above,
        _ => above - 2,
    };
    let q = (a - frac) / (frac - table[mediant]);
    (1.0 - q.abs()).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn continued_fraction_finds_simple_ratios() {
        assert_eq!(continued_fraction(0.5, 8), (1, 2));
        assert_eq!(continued_fraction(1.0, 8), (1, 1));
        assert_eq!(continued_fraction(0.333_333_4, 8), (1, 3));
        assert_eq!(continued_fraction(2.0 / 3.0 + 0.001, 8), (2, 3));
    }

    #[test]
    fn ratio_closeness_is_one_on_fractions_and_zero_on_mediants() {
        let t = farey_table(8);
        for x in [0.0, 1.0, 0.5, 2.0, 1.0 / 3.0, 3.0, 0.75] {
            assert_eq!(ratio_closeness(x, &t), 1.0, "{x}");
        }
        assert_eq!(ratio_closeness(-0.5, &t), 1.0);
        assert!(ratio_closeness(t[1], &t) < 1e-5);
        assert_eq!(ratio_closeness(f64::INFINITY, &t), 1.0);
    }

    #[test]
    fn farey_table_of_order_8_runs_from_0_to_1() {
        let t = farey_table(8);
        assert_eq!(t.len(), 2 * 23 - 1);
        assert_eq!(t[0], 0.0);
        assert_eq!(t[t.len() - 1], 1.0);
    }
}
