//! A causal estimate of the vibrato in a pitch contour. Compare successive cycles
//! and look for the direction of motion to reverse half a cycle apart.

/// One pitch estimate per 5 ms. The slowest vibrato considered is about 3.5 Hz.
const MIN_PERIOD: usize = 22;
const MAX_PERIOD: usize = 57;
const LEN: usize = 2 * MAX_PERIOD;

pub(super) struct Motion {
    history: [f64; LEN * 2],
    write: usize,
    available: usize,
    depth: f64,
    period: usize,
}

impl Default for Motion {
    fn default() -> Self {
        Self { history: [0.0; LEN * 2], write: 0, available: 0, depth: 0.0, period: 0 }
    }
}

impl Motion {
    /// The periodic part in cents, retaining the phase of the current point.
    pub(super) fn observe(&mut self, pitch: f64) -> f64 {
        self.history[self.write] = pitch;
        self.history[self.write + LEN] = pitch;
        self.write = (self.write + 1) % LEN;
        self.available = (self.available + 1).min(LEN);
        let end = self.write + LEN;
        let history = &self.history[end - self.available..end];
        let (period, strength) = cycle(history);
        if strength > 0.0 {
            self.period = period;
        }
        // Let a few uneven points pass before giving up on the oscillation.
        self.depth += (strength - self.depth) * if strength > self.depth { 0.25 } else { 0.15 };
        if self.period == 0 || self.depth < 0.001 {
            return 0.0;
        }
        let mean = history[history.len() - self.period..].iter().sum::<f64>() / self.period as f64;
        self.depth * (pitch - mean).clamp(-150.0, 150.0)
    }
}

/// Fit the recent contour to an oscillation. Half-cycle symmetry lets the
/// estimate follow changes in vibrato speed and depth sooner than a full repeat.
fn cycle(history: &[f64]) -> (usize, f64) {
    let mut best = 0.55;
    let mut period = 0;
    for n in MIN_PERIOD..=(history.len() * 2 / 3).min(MAX_PERIOD) {
        let start = history.len() - n;
        let recent = &history[start..];
        let half = start - n / 2;
        let mut error = mismatch(&history[half..half + n], recent, -1.0);
        if start >= n {
            error = error.min(mismatch(&history[start - n..start], recent, 1.0));
        }
        if error < best {
            best = error;
            period = n;
        }
    }
    (period, ((0.55 - best) / 0.40).clamp(0.0, 1.0))
}

/// Squared error relative to the two contours' combined variation. Compare
/// deviations in opposite directions for a half-cycle. In either case the
/// centers must agree, which rejects a slide. Ignore jitter and very wide runs.
fn mismatch(a: &[f64], b: &[f64], direction: f64) -> f64 {
    let n = a.len() as f64;
    let (mut sx, mut sy, mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x - b[0], y - b[0]);
        sx += x;
        sy += y;
        xx += x * x;
        yy += y * y;
        xy += x * y;
    }
    let vx = xx - sx * sx / n;
    let vy = yy - sy * sy / n;
    let allowed = 25.0 * n..=10_000.0 * n;
    if !allowed.contains(&vx) || !allowed.contains(&vy) {
        return f64::INFINITY;
    }
    let covariance = xy - sx * sy / n;
    let drift = (sx - sy) * (sx - sy) / n;
    1.0 + (drift - 2.0 * direction * covariance) / (vx + vy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn follows_vibrato_but_rejects_a_glide() {
        for rate in [4.0, 5.4, 7.5] {
            let mut motion = Motion::default();
            for j in 0..500 {
                let v = 42.0 * (TAU * rate * f64::from(j) * 0.005).sin();
                let actual = motion.observe(5740.0 + v);
                if j > 150 {
                    assert!((actual - v).abs() < 1.5, "{rate} Hz: {actual} vs {v}");
                }
            }
        }
        let mut motion = Motion::default();
        for j in 0..250 {
            assert_eq!(motion.observe(5700.0 + f64::from(j) * 2.0), 0.0);
        }
    }
}
