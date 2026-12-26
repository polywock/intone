//! Vibrato strength in pitch curves, devibrato with horizontality, and the pitch merge's weight.

mod merge_weight;

use std::ops::{Range, RangeInclusive};
use std::sync::OnceLock;

use crate::dsp::{Autocorrelation, FirEdge, Passes, PoleEdge, cosine_ramp, hann_table, smooth_hann, smooth_one_pole};
pub(super) use merge_weight::vibrato_merge_weight;

/// Cross-fade length at each end of a smoothed region.
const FADE_S: f64 = 0.15;
/// Half width of the pitch slope window.
const SLOPE_HALF_WIDTH_S: f64 = 0.07;
/// Slope (cents/s) above which a curve is not level.
const LEVEL_SLOPE: f64 = 300.0;
/// Slope of a one-point curve, which has none to measure: never level.
const SINGLE_POINT_SLOPE: f64 = 400.0;
/// Lowest steadiness before the cosine ramp, so steep curves keep some weight.
const MIN_STEADINESS: f64 = 0.1;

/// Smoothing of the per-point vibrato strength.
const STRENGTH_SMOOTH_S: f64 = 0.2;
/// Smoothing that removes vibrato from slice pitch before measuring horizontality.
const SLICE_DEVIBRATO_S: f64 = 0.2;

/// Resampling rate (points/s): the 256-point window spans 0.85 s.
const STRENGTH_RATE: f64 = 256.0 / 0.85;
/// Hop between strength frames (20 per second), in resampled points.
const FRAME_HOP: f64 = STRENGTH_RATE / 20.0;
/// Trend smoothing (0.2 s) before the autocorrelation, in resampled points.
const TREND_SMOOTH_POINTS: f64 = STRENGTH_RATE / 5.0;
/// Taper half length (0.05 s), in resampled points.
const TAPER_HALF: f64 = STRENGTH_RATE / 20.0;
/// Lags of 16, 12 and 2.5 Hz: lag weight is zero below the first, fades in to the second and out
/// past the third.
const LAG_16_HZ: f64 = STRENGTH_RATE / 16.0;
const LAG_12_HZ: f64 = STRENGTH_RATE / 12.0;
const LAG_2_5_HZ: f64 = STRENGTH_RATE / 2.5;
/// Analysis window, lags searched, and narrow window length.
const ACF_LEN: usize = 256;
const MAX_LAG: usize = ACF_LEN / 2;
const NARROW_LEN: usize = ACF_LEN / 2;
/// Trend slopes (cents/s) over which a frame's strength fades out.
const SLOPE_GATE: Range<usize> = 300..600;
/// Oscillation amplitude (cents): below the first a frame has no strength, above the second full.
const MIN_AMPLITUDE: f64 = 10.0;
const FULL_AMPLITUDE: f64 = 20.0;
/// Turns the RMS of the narrow window into an oscillation amplitude.
const AMPLITUDE_SCALE: f64 = 2.31;
const INV_NARROW_LEN: f64 = 1.0 / NARROW_LEN as f64;

/// A region grows from a strength peak above `REGION_PEAK` to where strength first drops below
/// `REGION_EDGE`, or turns up.
const REGION_PEAK: f64 = 0.15;
const REGION_EDGE: f64 = 0.05;
/// Strength below which a region edge always stops.
const REGION_FLOOR: f64 = 0.01;

/// Windows and fades of [`vibrato_strength`], built once.
struct StrengthTables {
    min_lag: usize,
    lag_weight: Vec<f64>,
    /// A Hann window over all 256 points.
    wide_window: Vec<f64>,
    /// A 128-point Hann window centered in 256 points.
    narrow_window: Vec<f64>,
    /// The falling half of a Hann window over the `SLOPE_GATE` slopes.
    slope_gate: Vec<f64>,
    /// The falling half of a Hann window, in 0.1-cent amplitude steps, then zeros.
    amplitude_fade: Vec<f64>,
    taper: Vec<f64>,
}

fn strength_tables() -> &'static StrengthTables {
    static TABLES: OnceLock<StrengthTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let min_lag = LAG_16_HZ.round() as usize;
        let fade_in_end = LAG_12_HZ.round() as usize;
        let fade_out_start = LAG_2_5_HZ.round() as usize;
        let mut lag_weight = vec![1.0; MAX_LAG];
        lag_weight[..min_lag].fill(0.0);
        lag_weight[min_lag..fade_in_end]
            .copy_from_slice(&hann_table(2 * (fade_in_end - min_lag))[..fade_in_end - min_lag]);
        if fade_out_start < MAX_LAG {
            lag_weight[fade_out_start..]
                .copy_from_slice(&hann_table(2 * (MAX_LAG - fade_out_start))[MAX_LAG - fade_out_start..]);
        }
        let mut narrow_window = vec![0.0; ACF_LEN];
        narrow_window[NARROW_LEN / 2..ACF_LEN - NARROW_LEN / 2].copy_from_slice(&hann_table(NARROW_LEN));
        let mut amplitude_fade = hann_table(200)[100..200].to_vec();
        amplitude_fade.extend_from_slice(&[0.0; 10]);
        StrengthTables {
            min_lag,
            lag_weight,
            wide_window: hann_table(ACF_LEN),
            narrow_window,
            slope_gate: hann_table(600)[300..600].to_vec(),
            amplitude_fade,
            taper: hann_table(2 * TAPER_HALF.round() as usize),
        }
    })
}

/// `v` linearly interpolated at `i0 + frac`.
fn lerp_at(v: &[f64], i0: usize, frac: f64) -> f64 {
    v[i0] + frac * (v[i0 + 1] - v[i0])
}

/// `m` points of `c` read every `step`, linearly interpolated; past the end, the last value.
fn resample_linear(c: &[f64], step: f64, m: usize) -> Vec<f64> {
    let n = c.len();
    (0..m)
        .map(|i| {
            let pos = step * i as f64;
            let i0 = pos as usize;
            if i0 + 1 >= n { c[n - 1] } else { lerp_at(c, i0, pos - i0 as f64) }
        })
        .collect()
}

impl StrengthTables {
    /// How much of a frame's strength a trend `slope` (cents/s) lets through.
    fn slope_gate(&self, slope: usize) -> f64 {
        if slope < SLOPE_GATE.start {
            1.0
        } else if slope >= SLOPE_GATE.end {
            0.0
        } else {
            self.slope_gate[slope - SLOPE_GATE.start]
        }
    }
}

/// Vibrato strength of one frame: squared height of the strongest vibrato-lag autocorrelation
/// peak, gated by trend slope and amplitude.
fn frame_strength(
    frame: usize,
    trend: &[f64],
    detrended: &[f64],
    t: &StrengthTables,
    acf: &mut Autocorrelation,
) -> f64 {
    let m = detrended.len();
    let center = (frame as f64 * FRAME_HOP).round() as usize;
    // Trend slope at the center (or at the last two points).
    let at = center.min(m - 2);
    let gate = t.slope_gate(((trend[at] - trend[at + 1]).abs() * STRENGTH_RATE) as usize);
    // `ACF_LEN` points centered on `center`, zero outside the curve.
    let window: Vec<f64> = (0..ACF_LEN)
        .map(|j| (center + j).checked_sub(ACF_LEN / 2).and_then(|idx| detrended.get(idx)).copied().unwrap_or(0.0))
        .collect();
    let narrow: Vec<f64> = window.iter().zip(&t.narrow_window).map(|(&s, &w)| s * w).collect();
    let wide: Vec<f64> = window.iter().zip(&t.wide_window).map(|(&s, &w)| s * w).collect();
    let energy: f64 = wide.iter().map(|&v| v * v).sum();
    let energy_narrow: f64 = narrow.iter().map(|&v| v * v).sum();
    if energy < f64::MIN_POSITIVE {
        return 0.0;
    }
    let ac = acf.compute(&wide);
    let peak = (t.min_lag..MAX_LAG).map(|k| ac[k] * t.lag_weight[k]).fold(0.0, f64::max);
    let r = peak / energy;
    let strength = gate * (r * r);
    let amplitude = (energy_narrow * INV_NARROW_LEN).sqrt() * AMPLITUDE_SCALE;
    if amplitude >= FULL_AMPLITUDE {
        return strength;
    }
    if amplitude >= MIN_AMPLITUDE {
        // In 0.1-cent steps down from full amplitude.
        let i = ((FULL_AMPLITUDE - amplitude) * 10.0).round() as usize;
        return strength * t.amplitude_fade[i];
    }
    0.0
}

/// Vibrato strength per point of `c` at `rate` points/s; zero if too short, rate < 10, or < 2
/// points.
pub(crate) fn vibrato_strength(c: &[f64], rate: f64) -> Vec<f64> {
    let n = c.len();
    if rate < 10.0 || rate * STRENGTH_SMOOTH_S > n as f64 {
        return vec![0.0; n];
    }
    let t = strength_tables();
    let step = rate / STRENGTH_RATE;
    let m = (n as f64 / step).round() as usize;
    if m < 2 {
        return vec![0.0; n];
    }
    let x = resample_linear(c, step, m);
    let trend = smooth_hann(&x, TREND_SMOOTH_POINTS, FirEdge::Hold);
    let mut detrended: Vec<f64> = x.iter().zip(&trend).map(|(&a, &b)| a - b).collect();
    for (i, &w) in t.taper[..t.taper.len() / 2].iter().enumerate() {
        detrended[i] *= w;
        detrended[m - 1 - i] *= w;
    }
    let n_frames = (m as f64 / FRAME_HOP).round() as usize;
    let mut acf = Autocorrelation::new(ACF_LEN);
    let frames: Vec<f64> = (0..n_frames).map(|f| frame_strength(f, &trend, &detrended, t, &mut acf)).collect();
    let last = frames.last().copied().unwrap_or(0.0);
    let inv = 1.0 / (step * FRAME_HOP);
    let per_point: Vec<f64> = (0..n)
        .map(|k| {
            let pos = inv * k as f64;
            let i0 = pos as usize;
            if i0 + 1 >= n_frames { last } else { lerp_at(&frames, i0, pos - i0 as f64) }
        })
        .collect();
    smooth_one_pole(&per_point, rate * STRENGTH_SMOOTH_S, PoleEdge::Hold, Passes::ForwardBackward)
}

/// Left edge of the region around the strength peak at `i >= 2`.
fn walk_left(v: &[f64], i: usize) -> usize {
    let mut first_low = None;
    for j in (1..i).rev() {
        if first_low.is_none() && v[j] < REGION_EDGE {
            first_low = Some(j);
        }
        let stop = if v[j] >= v[j + 1] {
            v[j] < REGION_FLOOR
        } else {
            v[j] < REGION_FLOOR || (v[j] <= v[j - 1] && v[j] < 0.5 * v[i])
        };
        if stop {
            return first_low.unwrap_or(j);
        }
    }
    first_low.unwrap_or(0)
}

/// Right edge of the region around the strength peak at `i <= v.len() - 3`.
fn walk_right(v: &[f64], i: usize) -> usize {
    let n = v.len();
    let mut first_low = None;
    for j in i + 1..n - 1 {
        if first_low.is_none() && v[j] < REGION_EDGE {
            first_low = Some(j);
        }
        let stop = if v[j] < v[j - 1] { v[j] < REGION_FLOOR || v[j] <= v[j + 1] } else { v[j] < REGION_FLOOR };
        if stop {
            return first_low.unwrap_or(j);
        }
    }
    first_low.unwrap_or(n - 1)
}

/// Vibrato regions of a strength curve, in order; each starts no earlier than the previous ends.
fn vibrato_regions(v: &[f64]) -> Vec<RangeInclusive<usize>> {
    let n = v.len();
    let mut regions = Vec::new();
    if n < 3 {
        return regions;
    }
    let mut prev_end = 0;
    for i in 1..n - 1 {
        if v[i] > v[i - 1] && v[i] >= v[i + 1] && v[i] > REGION_PEAK {
            let left = if i < 2 { 0 } else { walk_left(v, i) };
            let start = left.max(prev_end);
            let end = if i + 1 >= n - 1 { n - 1 } else { walk_right(v, i) };
            regions.push(start..=end);
            prev_end = end;
        }
    }
    regions
}

/// `c` (one point per `dt` s) with each vibrato region cross-faded, over `fade` points at each
/// end, into `c` smoothed over `smooth_points`.
fn devibrato(c: &[f64], dt: f64, fade: usize, smooth_points: f64) -> Vec<f64> {
    let mut c = c.to_vec();
    let regions = vibrato_regions(&vibrato_strength(&c, 1.0 / dt));
    if regions.is_empty() {
        return c;
    }
    let smoothed = smooth_hann(&c, smooth_points, FirEdge::Hold);
    let fade_f = fade as f64;
    for region in regions {
        let (lo, hi) = (*region.start(), *region.end());
        for k in region {
            // Fade in over the first `fade` points, out over the last; fade-out wins on overlap.
            let alpha = if k + fade > hi {
                (hi - k + 1) as f64 / fade_f
            } else if k < lo + fade {
                (k - lo + 1) as f64 / fade_f
            } else {
                1.0
            };
            c[k] = (1.0 - alpha) * c[k] + alpha * smoothed[k];
        }
    }
    c
}

/// Slope (cents/s) of `c` (one point per `dt` s) across `half_width` points each side, smoothed
/// over as many.
fn slope(c: &[f64], dt: f64, half_width: usize) -> Vec<f64> {
    let n = c.len();
    let mut slope = vec![0.0; n];
    match n {
        0 => {}
        1 => slope[0] = SINGLE_POINT_SLOPE,
        2 => slope.fill((c[0] - c[1]).abs() / dt),
        _ => {
            for (k, s) in (1..n - 1).zip(&mut slope[1..n - 1]) {
                let (left, right) = (k.saturating_sub(half_width), (k + half_width).min(n - 1));
                let d = (c[left] - c[right]).abs() / (right - left) as f64;
                *s = d / dt;
            }
            (slope[0], slope[n - 1]) = (slope[1], slope[n - 2]);
        }
    }
    smooth_hann(&slope, half_width as f64, FirEdge::Hold)
}

/// `c` (one point per `dt` s) devibrated over `smooth_s`, and its horizontality (1 where level).
pub(super) fn devibrato_and_horizontality(c: &[f64], dt: f64, smooth_s: f64) -> (Vec<f64>, Vec<f64>) {
    let fade = (FADE_S / dt).round() as usize;
    let half_width = ((SLOPE_HALF_WIDTH_S / dt).round() as usize).max(1);
    let c = devibrato(c, dt, fade, smooth_s / dt);
    let slope = slope(&c, dt, half_width);
    let steadiness: Vec<f64> = slope.iter().map(|&s| ((LEVEL_SLOPE - s) / LEVEL_SLOPE).max(MIN_STEADINESS)).collect();
    (c, cosine_ramp(&steadiness))
}

/// `slice_cents` (one slice per `dt` s) devibrated, and its horizontality.
pub(crate) fn horizontality(slice_cents: &[f64], dt: f64) -> (Vec<f64>, Vec<f64>) {
    devibrato_and_horizontality(slice_cents, dt, SLICE_DEVIBRATO_S)
}

/// Pitch curves on the grid, and summaries of them, for the vibrato tests.
#[cfg(test)]
mod test_curves {
    use crate::dsp::GRID_RATE;
    use std::f64::consts::TAU;

    pub(super) const RATE: f64 = GRID_RATE;

    /// `secs` seconds of a pitch curve on the grid: `f(t)` cents at time `t`.
    pub(super) fn curve(secs: f64, f: impl Fn(f64) -> f64) -> Vec<f64> {
        (0..(secs * RATE) as usize).map(|k| f(k as f64 / RATE)).collect()
    }

    /// A 5.5 Hz vibrato of `depth` cents around middle C.
    pub(super) fn vibrato(secs: f64, depth: f64) -> Vec<f64> {
        curve(secs, |t| 6000.0 + depth * (TAU * 5.5 * t).sin())
    }

    /// The middle half of `v`.
    pub(super) fn middle(v: &[f64]) -> &[f64] {
        &v[v.len() / 4..3 * v.len() / 4]
    }

    pub(super) fn min(v: &[f64]) -> f64 {
        v.iter().copied().fold(f64::INFINITY, f64::min)
    }

    pub(super) fn max(v: &[f64]) -> f64 {
        v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }
}

#[cfg(test)]
mod tests {
    use super::test_curves::{RATE, curve, max, middle, min, vibrato};
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn vibrato_strength_is_high_for_a_vibrato_and_zero_without_one() {
        let rate = RATE;
        let strength = vibrato_strength(&vibrato(3.0, 50.0), rate);
        assert!(min(middle(&strength)) > 0.5, "a 50-cent vibrato: {}", min(middle(&strength)));
        // A glide has no oscillation; a 3-cent wobble is below the amplitude threshold.
        assert_eq!(max(&vibrato_strength(&curve(3.0, |t| 6000.0 + 200.0 * t), rate)), 0.0, "a glide");
        assert_eq!(max(&vibrato_strength(&vibrato(3.0, 3.0), rate)), 0.0, "a 3-cent wobble");
        // Too short to smooth (0.2 s), or too coarse a curve: no strength.
        assert_eq!(vibrato_strength(&vibrato(0.19, 50.0), rate), vec![0.0; 83]);
        assert_eq!(vibrato_strength(&[6000.0; 50], 9.0), vec![0.0; 50]);
    }

    #[test]
    fn a_vibrato_region_runs_from_the_strength_peak_to_where_it_dies_down_or_turns_up() {
        // One burst: from the last zero before it to the first after it.
        let burst = [0.0, 0.0, 0.0, 0.1, 0.3, 0.6, 0.8, 0.6, 0.3, 0.1, 0.0, 0.0];
        assert_eq!(vibrato_regions(&burst), [RangeInclusive::new(2, 10)]);
        // The dip, below half the peak, stops both regions' edges.
        let deep = [0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.3, 0.4, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0];
        assert_eq!(vibrato_regions(&deep), [1..=8, 8..=15]);
        // A shallower dip does not stop a left edge, which runs to the start.
        let shallow = [0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.5, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0];
        assert_eq!(walk_left(&shallow, 8), 0);
        assert_eq!(vibrato_regions(&shallow), [0..=6, 6..=12]);
        // Peaks must stand above `REGION_PEAK`.
        assert!(vibrato_regions(&[0.0, 0.1, 0.0, 0.15, 0.0]).is_empty());
    }

    #[test]
    fn devibrato_flattens_a_vibrato_and_horizontality_falls_on_a_glide() {
        let dt = 1.0 / RATE;
        // 50-cent vibrato from 1 s to 3 s, in two regions; well inside the first it is smoothed
        // out.
        let wobbly = curve(4.0, |t| 6000.0 + if (1.0..3.0).contains(&t) { 50.0 * (TAU * 5.5 * t).sin() } else { 0.0 });
        assert_eq!(vibrato_regions(&vibrato_strength(&wobbly, RATE)), [388..=882, 882..=1376]);
        let (smoothed, level) = devibrato_and_horizontality(&wobbly, dt, 0.2);
        let inside = 480..800;
        let spread = |v: &[f64]| max(&v[inside.clone()]) - min(&v[inside.clone()]);
        assert!(spread(&smoothed) < 0.1 * spread(&wobbly), "{} of {}", spread(&smoothed), spread(&wobbly));
        assert!(min(&level[inside.clone()]) > 0.9, "the smoothed vibrato is level: {}", min(&level[inside.clone()]));
        assert!(level[..300].iter().all(|&h| h == 1.0), "the level start");
        // A glide of 1000 cents a second is far past `LEVEL_SLOPE`.
        let (_, steep) = devibrato_and_horizontality(&curve(3.0, |t| 6000.0 + 1000.0 * t), dt, 0.2);
        assert!(max(middle(&steep)) < 0.1, "a steep glide: {}", max(middle(&steep)));
    }
}
