//! Level curves on the analysis grid: windowed RMS, typical peak level, and the peak-following
//! envelope.

use super::process::Block;
use crate::dsp::{
    GRID_RATE, Passes, PoleEdge, first_max, grid_point_at_or_before, grid_time, index_at_or_before, smooth_one_pole,
};
use crate::util::index::{clamp_to_len, clamped_slice, signed};

/// The envelope never falls below this.
const ENVELOPE_FLOOR: f64 = 1e-4;
/// A region's smoothing starts at the steepest rise within this many points of its start.
const RISE_SEARCH_POINTS: usize = 7;

/// Sample boundary of each grid point: half a hop past it. Point `g` covers the samples from point
/// `g - 1`'s boundary (0 for the first) up to its own; empty when a hop is under one sample.
pub(super) fn point_boundaries(hop: f64) -> impl Iterator<Item = usize> {
    debug_assert!(hop > 0.0, "point_boundaries: hop {hop}");
    let h = (hop * 0.5) as usize;
    (0usize..).map(move |g| (hop * g as f64) as usize + h)
}

/// The RMS of `x` (at `sr` Hz) per grid point, over the samples of [`point_boundaries`]. Points
/// past the end of `x` repeat the last one.
fn point_rms(sr: f64, x: &[f64], n_points: usize) -> Vec<f64> {
    let hop = sr / GRID_RATE;
    let inv_hop = 1.0 / hop;
    let mut out = Vec::with_capacity(n_points);
    let mut from = 0;
    for to in point_boundaries(hop).take(n_points).take_while(|&to| to < x.len()) {
        let s = x[from..to].iter().fold(0.0, |s, &v| s + v * v);
        out.push((inv_hop * s).sqrt());
        from = to;
    }
    let last = out.last().copied().unwrap_or(0.0);
    out.resize(n_points, last);
    out
}

/// [`point_rms`] smoothed over `t` grid points.
pub(super) fn smoothed_rms(sr: f64, x: &[f64], n_points: usize, t: f64) -> Vec<f64> {
    smooth_one_pole(&point_rms(sr, x, n_points), t, PoleEdge::Zero, Passes::ForwardBackward)
}

/// The typical level of a curve and the peaks it was taken from.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LevelPeaks {
    /// Mean of the local peaks above a fifth of the mean of all positive peaks.
    pub(super) level: f64,
    pub(super) times: Vec<f64>,
}

/// The typical level of `x`, a curve on the analysis grid.
pub(super) fn level_peaks(x: &[f64]) -> LevelPeaks {
    if x.len() < 3 {
        return LevelPeaks { level: 0.0, times: Vec::new() };
    }
    // The local peaks above `floor`, as (grid point, value).
    let peaks = |floor: f64| {
        x.windows(3)
            .enumerate()
            .filter(move |(_, w)| w[1] >= w[0] && w[2] < w[1] && w[1] > floor)
            .map(|(i, w)| (i + 1, w[1]))
    };
    let mean = |floor: f64| {
        let (sum, count) = peaks(floor).fold((0.0, 0usize), |(s, c), (_, v)| (s + v, c + 1));
        (count != 0).then_some(sum / count as f64)
    };
    let mean_all = mean(0.0).unwrap_or(0.0);
    let floor = mean_all * 0.2;
    let times = peaks(floor).map(|(g, _)| grid_time(signed(g))).collect();
    LevelPeaks { level: mean(floor).unwrap_or(mean_all), times }
}

/// The largest of `ax[lo..hi]` (clamped to `ax`; `lo` is not negative) and its index, or
/// `(floor, default_index)` when it is not above `floor`.
fn peak_in(ax: &[f64], lo: i64, hi: i64, floor: f64, default_index: i64) -> (f64, i64) {
    match first_max(clamped_slice(ax, lo, hi)) {
        Some((k, v)) if v > floor => (v, lo + signed(k)),
        _ => (floor, default_index),
    }
}

/// Amplitude envelope of `block`'s samples (scaled by `gain`) on the grid. Each point interpolates
/// the largest magnitudes within `half_width` samples (at least a hop) either side, not crossing
/// the strong attacks at `bounds` (s). Regions between attacks are then smoothed from their
/// steepest early rise.
pub(super) fn amplitude_envelope(block: &Block, gain: f64, half_width: &[f64], bounds: &[f64]) -> Vec<f64> {
    let mut env = peak_envelope(block, gain, half_width, bounds);
    let hop = block.sr / GRID_RATE;
    if bounds.is_empty() {
        env = smooth_one_pole(&env, 10.0, PoleEdge::Hold, Passes::ForwardBackward);
    } else {
        smooth_regions(&mut env, half_width, bounds, hop);
    }
    env.iter().map(|&v| v.max(ENVELOPE_FLOOR)).collect()
}

/// The unsmoothed envelope of [`amplitude_envelope`].
fn peak_envelope(block: &Block, gain: f64, half_width: &[f64], bounds: &[f64]) -> Vec<f64> {
    let Block { samples, sr, n_points, .. } = *block;
    let n = signed(samples.len());
    let hop = sr / GRID_RATE;
    let ax: Vec<f64> = samples.iter().map(|&v| (v * gain).abs()).collect();
    let mut env = vec![0.0; n_points];
    // A point belongs to the region before an attack while its center sample (`hop * i`, floored)
    // is before the attack's sample (floored too), so both sides of that test use the same floor.
    let mut attacks = bounds.iter().map(|&t| index_at_or_before(t, sr));
    let mut next_attack = attacks.next();
    let mut left_bound = 0i64;
    let floor = ENVELOPE_FLOOR;
    let mut prev = floor;
    let min_reach = hop as i64;
    for (i, out) in env.iter_mut().enumerate() {
        let center = (hop * i as f64) as i64;
        if let Some(attack) = next_attack
            && attack <= center
        {
            left_bound = attack;
            next_attack = attacks.next();
        }
        let region_end = next_attack.unwrap_or(n - 1);
        let reach = (half_width[i] as i64).max(min_reach);
        let lo = (center - reach).max(left_bound).max(0);
        let hi = (center + reach).min(region_end).min(n);
        let (peak_l, idx_l) = if lo < center { peak_in(&ax, lo, center, floor, lo) } else { (floor, lo) };
        let (peak_r, idx_r) = if center < hi { peak_in(&ax, center, hi, floor, hi) } else { (floor, hi) };
        // A side cut short by an attack holds the previous value rather than fall.
        let v_l = if peak_l < prev && center - reach < left_bound { prev } else { peak_l };
        let v_r = if peak_r < prev && center + reach > region_end { prev } else { peak_r };
        let v = if idx_r - idx_l <= 0 {
            v_l.max(v_r)
        } else {
            let frac = ((center - idx_l) as f64) / ((idx_r - idx_l) as f64);
            v_l + (v_r - v_l) * frac
        }
        .max(floor);
        *out = v;
        prev = v;
    }
    env
}

/// Smooths each region of `env` between the attacks at `bounds` (seconds), from its steepest rise
/// within its first [`RISE_SEARCH_POINTS`]. The span is twice the half width at the region's
/// middle.
fn smooth_regions(env: &mut [f64], half_width: &[f64], bounds: &[f64], hop: f64) {
    let n_points = env.len();
    let mut start = 0usize;
    for k in 0..=bounds.len() {
        // The region runs through the last point at or before the attack.
        let end = bounds.get(k).map_or(n_points, |&t| clamp_to_len(grid_point_at_or_before(t) + 1, n_points));
        let mut prev = if start < 1 { ENVELOPE_FLOOR } else { env[start - 1] };
        let (mut steepest, mut rise_at) = (0.0, start);
        let search_end = (start + RISE_SEARCH_POINTS).min(end).max(start);
        for (j, &v) in (start..).zip(&env[start..search_end]) {
            let rise = v - prev;
            if rise > steepest {
                steepest = rise;
                rise_at = j;
            }
            prev = v;
        }
        // The region's middle, rounded toward `start` (`end` is before it only for unordered `bounds`).
        let middle = if start <= end { start + (end - start) / 2 } else { start - (start - end) / 2 };
        let middle = middle.min(n_points - 1);
        let t = (half_width[middle] / hop * 2.0).max(6.0);
        if end > rise_at {
            let smoothed = smooth_one_pole(&env[rise_at..end], t, PoleEdge::Odd, Passes::ForwardBackward);
            env[rise_at..end].copy_from_slice(&smoothed);
        }
        start = end;
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    fn noise(seed: u64, n: usize, scale: f64) -> Vec<f64> {
        let mut rng = XorShift64::new(seed);
        (0..n).map(|_| rng.signed() * scale).collect()
    }

    /// [`point_rms`] as documented, in `f64`: point `g` is the RMS (over a hop) of the samples
    /// from the boundary of point `g - 1` (0 for the first) up to its own, the boundaries half a
    /// hop past each point; the points whose boundary the samples do not reach repeat the last
    /// one that is reached (0 without one).
    pub(in crate::analysis::engine) fn reference_point_rms(sr: f64, x: &[f64], n_points: usize) -> Vec<f64> {
        let hop = sr / GRID_RATE;
        let boundary = |g: usize| (hop * g as f64) as usize + (hop * 0.5) as usize;
        let mut out = Vec::with_capacity(n_points);
        let mut from = 0;
        for g in 0..n_points {
            let to = boundary(g);
            if to >= x.len() {
                break;
            }
            out.push((x[from..to].iter().map(|&v| v.powi(2)).sum::<f64>() / hop).sqrt());
            from = to;
        }
        let last = out.last().copied().unwrap_or(0.0);
        out.resize(n_points, last);
        out
    }

    const RATES: [f64; 6] = [44100.0, 48000.0, 22050.0, 96000.0, 8000.0, 44099.5];

    #[test]
    fn envelope_region_smoothing_reads_the_half_width_at_its_middle() {
        // An attack after point 300 splits two regions. Point 50's half-width must not change
        // the envelope.
        let (sr, n_points) = (44100.0, 401);
        let samples: Vec<f64> = (0..40100)
            .map(|i| {
                let level = if i < 30100 || (i / 1000) % 2 == 0 { 0.5 } else { 0.1 };
                if i % 2 == 0 { level } else { -level }
            })
            .collect();
        let block = Block { samples: &samples, sr, n_points, frame_step: 0.01, n_frames: 1 };
        let bounds = [300.5 / GRID_RATE];
        let half_width = vec![100.0; n_points];
        let mut wide_at_50 = half_width.clone();
        wide_at_50[50] = 5000.0;
        let base = amplitude_envelope(&block, 1.0, &half_width, &bounds);
        assert_eq!(base, amplitude_envelope(&block, 1.0, &wide_at_50, &bounds));
    }

    #[test]
    fn envelope_regions_split_where_the_attack_is() {
        // Level steps from 0.1 to 0.5 at sample 30070 (point 300.7); points 300 and 301 must not
        // smear across it.
        let (sr, n_points) = (44100.0, 401);
        let samples: Vec<f64> = (0..40100)
            .map(|i| {
                let level = if i < 30070 { 0.1 } else { 0.5 };
                if i % 2 == 0 { level } else { -level }
            })
            .collect();
        let block = Block { samples: &samples, sr, n_points, frame_step: 0.01, n_frames: 1 };
        let env = amplitude_envelope(&block, 1.0, &vec![100.0; n_points], &[30070.0 / sr]);
        assert!((env[300] - 0.1).abs() < 1e-4, "point 300: {}", env[300]);
        assert!((env[301] - 0.5).abs() < 1e-4, "point 301: {}", env[301]);
    }

    #[test]
    fn every_attack_bounds_the_envelope_alike_the_last_one_too() {
        // Three cycles of 10000 samples, each quiet for 2000 after its attack. With a reach of 1000
        // samples, the points after each attack get the same envelope, the last one too.
        let (sr, n_points) = (44100.0, 401);
        let samples: Vec<f64> = (0..40000)
            .map(|i| {
                let level = if i >= 10000 && i % 10000 < 2000 { 0.1 } else { 0.5 };
                if i % 2 == 0 { level } else { -level }
            })
            .collect();
        let block = Block { samples: &samples, sr, n_points, frame_step: 0.01, n_frames: 1 };
        let bounds = [10000.0 / sr, 20000.0 / sr, 30000.0 / sr];
        let env = peak_envelope(&block, 1.0, &vec![1000.0; n_points], &bounds);
        assert_eq!(env[100..160], env[200..260]);
        assert_eq!(env[200..260], env[300..360]);
    }

    #[test]
    fn point_rms_is_the_rms_of_each_hop() {
        for (k, &sr) in RATES.iter().enumerate() {
            for &n in &[0usize, 1, 49, 50, 51, 100, 1000, 4410, 44101, 300_007] {
                let x = noise(0x9e37_79b9 + k as u64 * 1000 + n as u64, n, 0.8);
                let full = (n as f64 / sr * GRID_RATE) as usize + 1;
                for &np in &[0usize, 1, full / 2 + 1, full, full + 7] {
                    let got = point_rms(sr, &x, np);
                    let want = reference_point_rms(sr, &x, np);
                    assert_eq!(got.len(), np);
                    for (g, (&a, &b)) in got.iter().zip(&want).enumerate() {
                        assert!((a - b).abs() <= 1e-5 * b.max(1e-3), "sr {sr} n {n} np {np} point {g}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn point_rms_measures_known_levels() {
        // A constant: each full hop at its level, the first point half a hop.
        for &sr in &RATES {
            let x = vec![0.25; (sr * 0.5) as usize];
            let got = point_rms(sr, &x, 100);
            let tol = 0.25 * (1.0 / (sr / GRID_RATE));
            assert!((got[0] - 0.25 * 0.5f64.sqrt()).abs() <= tol, "sr {sr}: first point {}", got[0]);
            assert!(got[1..].iter().all(|&v| (v - 0.25).abs() <= tol), "sr {sr}: {got:?}");
        }
        // A sine with two whole periods per hop: amplitude over the square root of 2.
        let x: Vec<f64> = (0..44100).map(|i| 0.6 * (std::f64::consts::TAU * f64::from(i) / 50.0).sin()).collect();
        let got = point_rms(44100.0, &x, 441);
        let want = 0.6 / 2f64.sqrt();
        assert!(got[1..].iter().all(|&v| (v - want).abs() < 1e-5), "sine levels");
        // Twice the signal, twice the level; and a point depends only on the samples up to it.
        let twice: Vec<f64> = x.iter().map(|&v| 2.0 * v).collect();
        let doubled = point_rms(44100.0, &twice, 441);
        assert!(got.iter().zip(&doubled).all(|(&a, &b)| (2.0 * a - b).abs() <= 1e-6 * b), "scaling");
        let head = point_rms(44100.0, &x[..20000], 441);
        assert_eq!(head[..199], got[..199]);
        assert_eq!(point_rms(44100.0, &[], 3), [0.0; 3]);
    }
}
