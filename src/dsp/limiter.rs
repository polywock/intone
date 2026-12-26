//! A look-ahead peak limiter for output that would go over full scale.
//!
//! It acts only where a frame's peak goes over [`OVER_FULL_SCALE`]: there the gain comes down so
//! that the peak reaches [`CEILING`], ramping over [`RAMP_S`] on each side and recovering over
//! [`RELEASE_S`]. Everything else keeps unity gain, so output that never goes over is unchanged.

use std::collections::VecDeque;

/// A peak above this (full scale 1) is limited. Decoded audio reaches 1 exactly (a negative full
/// scale integer), and an unedited render nulls against it, so a hair above it counts.
pub(crate) const OVER_FULL_SCALE: f32 = 1.0001;
/// Where a limited peak ends up: -0.3 dBFS.
pub(crate) const CEILING: f64 = 0.966_050_878_244_7;
/// The gain ramps down over this long (s) before a peak, and back up as long after it.
const RAMP_S: f64 = 0.005;
/// Time constant (s) of the recovery after the ramp.
const RELEASE_S: f64 = 0.08;

/// The smallest of `v` within `radius` of each index.
fn window_min(v: &[f64], radius: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(v.len());
    let mut window: VecDeque<usize> = VecDeque::new();
    let push = |window: &mut VecDeque<usize>, j: usize| {
        while window.back().is_some_and(|&b| v[b] >= v[j]) {
            window.pop_back();
        }
        window.push_back(j);
    };
    for j in 0..radius.min(v.len()) {
        push(&mut window, j);
    }
    for i in 0..v.len() {
        if i + radius < v.len() {
            push(&mut window, i + radius);
        }
        while window.front().is_some_and(|&f| f + radius < i) {
            window.pop_front();
        }
        out.push(v[*window.front().expect("the window holds index i")]);
    }
    out
}

/// The mean of `v` within `radius` of each index (fewer at the ends).
fn window_mean(v: &[f64], radius: usize) -> Vec<f64> {
    let mut sums = Vec::with_capacity(v.len() + 1);
    sums.push(0.0);
    for &x in v {
        sums.push(sums.last().copied().unwrap_or(0.0) + x);
    }
    (0..v.len())
        .map(|i| {
            let (from, to) = (i.saturating_sub(radius), (i + radius + 1).min(v.len()));
            (sums[to] - sums[from]) / (to - from) as f64
        })
        .collect()
}

/// Limits interleaved `samples` (`n_channels` at `rate` Hz) in place, all channels alike. Returns
/// the deepest gain reduction in dB (0 when nothing went over).
pub(crate) fn limit(samples: &mut [f32], n_channels: usize, rate: f64) -> f64 {
    let peaks: Vec<f32> =
        samples.chunks_exact(n_channels).map(|f| f.iter().fold(0.0f32, |m, v| m.max(v.abs()))).collect();
    if !peaks.iter().any(|&p| p > OVER_FULL_SCALE) {
        return 0.0;
    }
    let needed: Vec<f64> =
        peaks.iter().map(|&p| if p > OVER_FULL_SCALE { CEILING / f64::from(p) } else { 1.0 }).collect();
    // Every gain within the radius of a frame is at most what the frame needs, so their mean is.
    let radius = (RAMP_S * rate).ceil() as usize;
    let ramped = window_mean(&window_min(&needed, radius), radius);
    // The recovery only slows the rise: the gain never goes above the ramped one.
    let a = (-1.0 / (RELEASE_S * rate)).exp();
    let mut gain = 1.0f64;
    let mut deepest = 1.0f64;
    for (frame, &ramp) in samples.chunks_exact_mut(n_channels).zip(&ramped) {
        gain = ramp.min(a * gain + (1.0 - a) * ramp);
        deepest = deepest.min(gain);
        for v in frame {
            *v = (f64::from(*v) * gain) as f32;
        }
    }
    -20.0 * deepest.log10()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    /// A stereo sine of `amplitude` at 100 Hz for `seconds` at 8 kHz, with a burst of `burst`
    /// times it from 0.5 to 0.51 s.
    fn signal(amplitude: f64, burst: f64, seconds: f64) -> Vec<f32> {
        (0..(seconds * 8000.0) as usize)
            .flat_map(|i| {
                let t = i as f64 / 8000.0;
                let a = if (0.5..0.51).contains(&t) { amplitude * burst } else { amplitude };
                [(a * (TAU * 100.0 * t).sin()) as f32, (0.5 * a * (TAU * 100.0 * t).sin()) as f32]
            })
            .collect()
    }

    #[test]
    fn output_that_never_goes_over_is_left_as_it_is() {
        let quiet = signal(0.5, 1.9, 1.0);
        let mut kept = quiet.clone();
        assert_eq!(limit(&mut kept, 2, 8000.0), 0.0);
        assert_eq!(kept, quiet);
        // Full scale itself, as decoded audio reaches it, is not over.
        let mut full = vec![1.0f32, -1.0, 0.5, -0.5];
        assert_eq!(limit(&mut full, 2, 8000.0), 0.0);
        assert_eq!(full, [1.0, -1.0, 0.5, -0.5]);
    }

    #[test]
    fn a_burst_over_full_scale_comes_down_to_the_ceiling_smoothly() {
        let loud = signal(0.6, 2.5, 1.0);
        let mut limited = loud.clone();
        let reduction = limit(&mut limited, 2, 8000.0);
        // The burst peaks at 1.5: about 3.8 dB down to -0.3 dBFS.
        assert!((reduction - 20.0 * (1.5 / CEILING).log10()).abs() < 0.05, "{reduction} dB");
        let peak = limited.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(f64::from(peak) <= CEILING + 1e-6, "peak {peak}");
        // Both channels by the same gain, so the image stays.
        for (l, r) in limited.as_chunks::<2>().0.iter().zip(loud.as_chunks::<2>().0) {
            assert!((f64::from(l[1]) * f64::from(r[0]) - f64::from(l[0]) * f64::from(r[1])).abs() < 1e-6);
        }
        // Untouched well before, and back to unity well after.
        let at = |t: f64| (t * 8000.0) as usize * 2;
        assert_eq!(limited[..at(0.49)], loud[..at(0.49)], "before the ramp");
        let gain_at = |t: f64| {
            let k = at(t) + 2 * 20;
            f64::from(limited[k]) / f64::from(loud[k])
        };
        assert!(gain_at(0.9) > 0.99, "recovered by 0.9 s: {}", gain_at(0.9));
        // No step: the gain moves at most a little from one frame to the next.
        let gains: Vec<f64> = limited
            .as_chunks::<2>()
            .0
            .iter()
            .zip(loud.as_chunks::<2>().0)
            .filter(|(_, r)| r[0].abs() > 0.05)
            .map(|(l, r)| f64::from(l[0]) / f64::from(r[0]))
            .collect();
        assert!(gains.windows(2).all(|w| (w[1] - w[0]).abs() < 0.02), "a smooth gain");
    }

    #[test]
    fn the_window_helpers_take_the_smallest_and_the_mean_nearby() {
        assert_eq!(window_min(&[5.0, 3.0, 4.0, 1.0, 2.0, 6.0], 1), [3.0, 3.0, 1.0, 1.0, 1.0, 2.0]);
        assert_eq!(window_mean(&[1.0, 2.0, 3.0, 4.0], 1), [1.5, 2.0, 3.0, 3.5]);
        assert_eq!(window_min(&[2.0], 3), [2.0]);
    }
}
