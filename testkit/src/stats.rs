//! Percentiles, for the tests and the evaluation harness alike.

/// The `p`th percentile (0 to 100, linear interpolation) of sorted, non-empty `s`.
#[must_use]
pub fn percentile_sorted(s: &[f64], p: f64) -> f64 {
    let pos = (p / 100.0).clamp(0.0, 1.0) * (s.len() - 1) as f64;
    let i = pos.floor() as usize;
    let f = pos - i as f64;
    if i + 1 < s.len() { s[i] * (1.0 - f) + s[i + 1] * f } else { s[i] }
}

/// The `p`th percentile of `v` ([`percentile_sorted`]), or `None` when it is empty.
pub fn percentile(v: &[f64], p: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    Some(percentile_sorted(&s, p))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_between_values() {
        let v = [3.0, 1.0, 2.0, 4.0, 5.0];
        assert_eq!(
            (percentile(&v, 50.0), percentile(&v, 0.0), percentile(&v, 100.0)),
            (Some(3.0), Some(1.0), Some(5.0))
        );
        assert!((percentile(&v, 95.0).unwrap() - 4.8).abs() < 1e-12);
        assert_eq!(percentile(&[], 50.0), None);
        assert_eq!(percentile_sorted(&[2.0], 30.0), 2.0);
    }
}
