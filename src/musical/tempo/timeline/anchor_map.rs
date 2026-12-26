//! Quarter-second conversion by linear interpolation between anchors (at least two).

use crate::musical::tempo::{QuarterAnchor, TempoMap};
use crate::rational::Rational32;

impl TempoMap {
    /// Time (s) of quarter `q`, interpolated between the anchors around it, extrapolated beyond.
    #[must_use]
    pub fn time_at(&self, q: Rational32) -> f64 {
        time_at(&self.anchors, q)
    }

    /// (Fractional) quarter at time `t` (s): the inverse of [`TempoMap::time_at`].
    #[must_use]
    pub fn quarter_at(&self, t: f64) -> f64 {
        quarter_at(&self.anchors, t)
    }
}

/// Index `i` of the segment `[i, i + 1]` starting at the last anchor where `at_or_before` holds;
/// the first or last segment beyond the ends.
pub(super) fn segment_index(anchors: &[QuarterAnchor], at_or_before: impl FnMut(&QuarterAnchor) -> bool) -> usize {
    debug_assert!(anchors.len() >= 2, "a segment needs two anchors");
    anchors.partition_point(at_or_before).clamp(1, anchors.len() - 1) - 1
}

/// Time of quarter `q`, interpolated in its anchor segment and clamped to its times.
pub(super) fn time_at(anchors: &[QuarterAnchor], q: Rational32) -> f64 {
    let i = segment_index(anchors, |p| p.quarter <= q);
    let (p0, p1) = (&anchors[i], &anchors[i + 1]);
    if p0.quarter == q {
        return p0.time;
    }
    if p1.quarter == q {
        return p1.time;
    }
    let x = q.to_f64();
    let (q0, q1) = (p0.quarter.to_f64(), p1.quarter.to_f64());
    let (t0, t1) = (p0.time, p1.time);
    if q1 - q0 <= 0.0 {
        return t0;
    }
    let t = (t1 * (x - q0) + t0 * (q1 - x)) / (q1 - q0);
    if t < t0 && x >= q0 {
        t0
    } else if x <= q1 && t > t1 {
        t1
    } else {
        t
    }
}

/// (Fractional) quarter at time `t`: [`time_at`] with quarters and times swapped.
pub(super) fn quarter_at(anchors: &[QuarterAnchor], t: f64) -> f64 {
    if !t.is_finite() {
        return t;
    }
    let i = segment_index(anchors, |p| p.time <= t);
    let (p0, p1) = (&anchors[i], &anchors[i + 1]);
    let (t0, t1) = (p0.time, p1.time);
    let (q0, q1) = (p0.quarter.to_f64(), p1.quarter.to_f64());
    if t == t0 {
        return q0;
    }
    if t == t1 {
        return q1;
    }
    if t1 - t0 <= 0.0 {
        return q0;
    }
    let q = ((t1 - t) * q0 + (t - t0) * q1) / (t1 - t0);
    if q < q0 && t >= t0 {
        q0
    } else if t <= t1 && q > q1 {
        q1
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchors(qs: &[Rational32], ts: &[f64]) -> Vec<QuarterAnchor> {
        qs.iter().zip(ts).map(|(&quarter, &time)| QuarterAnchor { quarter, time }).collect()
    }

    /// The segment holding `q`, by linear scan.
    fn exact_segment(qs: &[Rational32], q: Rational32) -> usize {
        let n = qs.len();
        if qs[1] > q {
            return 0;
        }
        if qs[n - 2] <= q {
            return n - 2;
        }
        (0..n - 1).rev().find(|&i| qs[i] <= q).unwrap()
    }

    #[test]
    fn segment_search_matches_the_exact_order() {
        let mut rng = notebend_testkit::XorShift64::new(0x0123_4567_89ab_cdef);
        let mut next = move |m: u64| rng.next_u64() % m;
        for _ in 0..3000 {
            let n = 2 + next(9) as usize;
            let mut qs = Vec::new();
            let mut q = Rational32::new(next(41) as i32 - 20, 1 + next(6) as i32);
            for _ in 0..n {
                qs.push(q);
                q += Rational32::new(1 + next(7) as i32, 1 + next(6) as i32);
            }
            let ts: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + 0.1).collect();
            let map = anchors(&qs, &ts);
            for _ in 0..30 {
                let x = Rational32::new(next(161) as i32 - 60, 1 + next(12) as i32);
                let i = exact_segment(&qs, x);
                let (q0, q1) = (qs[i].to_f64(), qs[i + 1].to_f64());
                let xf = x.to_f64();
                let want = if qs[i] == x {
                    ts[i]
                } else if qs[i + 1] == x {
                    ts[i + 1]
                } else {
                    let mut t = (ts[i + 1] * (xf - q0) + ts[i] * (q1 - xf)) / (q1 - q0);
                    if t < ts[i] && xf >= q0 {
                        t = ts[i];
                    } else if xf <= q1 && t > ts[i + 1] {
                        t = ts[i + 1];
                    }
                    t
                };
                let got = time_at(&map, x);
                assert_eq!(got.to_bits(), want.to_bits(), "{qs:?} at {x}");
            }
        }
    }

    #[test]
    fn time_at_tells_apart_quarters_that_round_to_one_double() {
        let (b, a) = (Rational32::new(2_147_483_647, 2_147_483_646), Rational32::new(2_147_483_646, 2_147_483_645));
        assert!(b < a && b.to_f64() == a.to_f64());
        let map = anchors(&[Rational32::ZERO, b, a, Rational32::int(2)], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!((time_at(&map, b), time_at(&map, a)), (1.0, 2.0));
    }

    #[test]
    fn time_at_two_anchors_uses_their_one_segment() {
        let int = Rational32::int;
        // Decreasing quarters: 1/2 is neither below the second anchor nor at or past the first.
        let map = anchors(&[int(1), int(0)], &[0.0, 1.0]);
        assert_eq!(time_at(&map, Rational32::new(1, 2)), 0.0);
    }
}
