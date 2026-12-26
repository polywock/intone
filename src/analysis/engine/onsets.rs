//! Onset detection: per band, the backward-to-forward envelope ratio peaks just after an attack.
//! Positive runs of the detrended ratio become onset separations, with energy features and close
//! low/high pairs merged.

use super::envelope::point_boundaries;
use super::resample::{Resample, resample_window};
use super::result::{Band, Separation};
use super::sep_store::{SepId, SepStore, new_separation};
use super::tracking::PitchedSpan;
use crate::analysis::separations::{FilterParams, select_isolated};
use crate::dsp::fft::{Complex64, FftPlan};
use crate::dsp::{GRID_RATE, Shelf, ShelfKind, first_max, grid_point_at_or_before, nearest_index};
use crate::util::index::{clamp_to_len, signed};

/// Envelope follower floors per band, relative to a full-scale peak.
pub(super) const HIGH_BAND_FLOOR: f64 = 0.03;
pub(super) const LOW_BAND_FLOOR: f64 = 0.8;
/// The followers' decay half-life (seconds).
pub(super) const ONSET_HALF_LIFE: f64 = 0.0025;

/// A local maximum of the envelope ratio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct OnsetEvent {
    /// When the largest sample ratio near the maximum occurs (seconds).
    pub(super) time: f64,
    /// The ratio's excess over 1.
    pub(super) strength: f64,
}

/// The cap of the onset function's ratio (less 1).
const MAX_RATIO: f64 = 4.0;

/// One band's onset curve, level and ratio maxima on the analysis grid.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct OnsetFunction {
    /// The mean backward-to-forward envelope ratio per grid point, less 1 and capped at
    /// [`MAX_RATIO`].
    pub(super) ratio: Vec<f64>,
    /// The band's RMS per grid point.
    pub(super) rms: Vec<f64>,
    pub(super) events: Vec<OnsetEvent>,
}

/// Samples per spectral-median frame.
const FFT_LEN: usize = 1024;

/// Frequency (Hz) below which half the spectral magnitude lies, over frames at `peak_times`, on the
/// signal resampled to about 44 kHz.
pub(super) fn spectral_median(samples: &[f64], sr: f64, peak_times: &[f64]) -> f64 {
    let resampling = Resample::nearest(sr / 44000.0);
    let fac = resampling.ratio();
    let mut power = [0.0f64; FFT_LEN / 2];
    // The last frame start whose window fits (0 when none does).
    let limit = samples.len().saturating_sub((fac * FFT_LEN as f64) as usize);
    let mut fft = FftPlan::new(FFT_LEN.trailing_zeros());
    let mut frame = vec![0.0f64; FFT_LEN];
    let mut spec = vec![Complex64::ZERO; fft.bins()];
    for &t in peak_times {
        let s0 = clamp_to_len(nearest_index(t, sr), limit);
        resample_window(samples, s0, resampling, &mut frame);
        fft.forward(&frame, &mut spec);
        // The DC bin is skipped, and `power` ends below the Nyquist bin.
        for (p, z) in power.iter_mut().zip(&spec).skip(1) {
            *p += z.norm_sqr();
        }
    }
    let magnitude = power.map(f64::sqrt);
    let half = magnitude.iter().sum::<f64>() * 0.5;
    let mut cum = 0.0;
    let bin = magnitude
        .iter()
        .position(|&v| {
            cum += v;
            half <= cum
        })
        .unwrap_or(FFT_LEN / 2);
    bin as f64 * sr / FFT_LEN as f64 / fac
}

/// Splits `samples` at `corner_hz` (clamped to 1–5 kHz) into a high band and the low remainder.
pub(super) fn band_split(samples: &[f64], sr: f64, corner_hz: f64) -> (Vec<f64>, Vec<f64>) {
    let corner = corner_hz.clamp(1000.0, 5000.0);
    let high = Shelf { kind: ShelfKind::Low, gain_db: -18.0, corner_hz: corner, q: 0.8 }.apply(samples, sr);
    let low = samples.iter().zip(&high).map(|(&a, &b)| a - b).collect();
    (low, high)
}

/// One peak-follower step: the decayed previous value plus `|s|`, floored at `floor`.
#[inline]
fn follow(y: f64, s: f64, decay: f64, floor: f64) -> f64 {
    (y * decay + s.abs()).max(floor)
}

/// Per sample, the backward over the forward follower. The backward one jumps at an attack only
/// once the attack is behind it.
fn envelope_ratios(x: &[f64], decay: f64, floor: f64) -> Vec<f64> {
    let mut backward = vec![0.0f64; x.len()];
    let mut y = floor;
    for (v, &s) in backward.iter_mut().zip(x).rev() {
        y = follow(y, s, decay, floor);
        *v = y;
    }
    let mut forward = floor;
    x.iter()
        .zip(&backward)
        .map(|(&s, &b)| {
            forward = follow(forward, s, decay, floor);
            b / forward
        })
        .collect()
}

/// Onset for a mean-ratio maximum at `g - 1`, seen at `g`: the largest sample ratio within
/// `peak_window` samples of `g - 2`'s boundary, up to `g`'s. `ends` holds each point's boundary.
fn ratio_peak(ratios: &[f64], ends: &[usize], g: usize, peak_window: usize, sr: f64) -> Option<OnsetEvent> {
    let from = g.checked_sub(2).map_or(0, |k| ends[k]);
    let (at, r) = first_max(&ratios[from..(from + peak_window).min(ends[g])])?;
    Some(OnsetEvent { time: (from + at) as f64 / sr, strength: r - 1.0 })
}

/// Onset function of one band (`x` at `sr` Hz): per grid point, the mean backward-to-forward ratio
/// (floors `floor`, decay `half_life` s) and RMS over its samples ([`point_boundaries`]). An event
/// at each ratio maximum, timed at its largest sample ratio in the two hops before. Points past
/// `x` repeat the last one.
pub(super) fn onset_function(sr: f64, floor: f64, half_life: f64, x: &[f64], n_points: usize) -> OnsetFunction {
    let hop = sr / GRID_RATE;
    let decay = (-std::f64::consts::LN_2 / (half_life * sr)).exp();
    let ratios = envelope_ratios(x, decay, floor);
    // Per grid point whose samples `x` holds: its boundary, mean ratio less 1, and RMS.
    let (mut ends, mut means, mut levels) = (Vec::new(), Vec::new(), Vec::new());
    let mut from = 0;
    for to in point_boundaries(hop).take_while(|&to| to < x.len()) {
        let sum_ratio = ratios[from..to].iter().fold(0.0f64, |sum, &r| sum + r);
        let sum_sq = x[from..to].iter().fold(0.0f64, |sum, &s| sum + s * s);
        ends.push(to);
        means.push(sum_ratio / hop - 1.0);
        levels.push((sum_sq / hop).sqrt());
        from = to;
    }
    let peak_window = (2.0 * hop) as usize;
    let mut events = Vec::new();
    let (mut prev, mut prev_d) = (0.0f64, -1.0f64);
    for (g, &v) in means.iter().enumerate() {
        let dv = v - prev;
        if prev > 0.0 && prev_d >= 0.0 && dv < 0.0 {
            events.extend(ratio_peak(&ratios, &ends, g, peak_window, sr));
        }
        (prev, prev_d) = (v, dv);
    }
    let held = |mut v: Vec<f64>| {
        v.truncate(n_points);
        let last = v.last().copied().unwrap_or(0.0);
        v.resize(n_points, last);
        v
    };
    OnsetFunction { ratio: held(means.iter().map(|v| v.min(MAX_RATIO)).collect()), rms: held(levels), events }
}

/// Onset shelf corner change, at a span whose pitch (clamped to [`MIN_CORNER_HZ`]–
/// [`MAX_CORNER_HZ`]) differs by 1 Hz or more from the previous breakpoint's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Breakpoint {
    pub(super) time: f64,
    pub(super) corner_hz: f64,
}

const MIN_CORNER_HZ: f64 = 16.0;
const MAX_CORNER_HZ: f64 = 100.0;

/// Shelf breakpoints from the first track's spans (one at 0 s if none), each halfway from the
/// previous span.
pub(super) fn breakpoints(spans: &[PitchedSpan]) -> Vec<Breakpoint> {
    let mut out: Vec<Breakpoint> = Vec::new();
    for (i, s) in spans.iter().enumerate() {
        let corner_hz = s.f0.clamp(MIN_CORNER_HZ, MAX_CORNER_HZ);
        if out.last().is_some_and(|b| (corner_hz - b.corner_hz).abs() < 1.0) {
            continue;
        }
        let time = if i == 0 { 0.0 } else { (spans[i - 1].end + s.start) * 0.5 };
        out.push(Breakpoint { time, corner_hz });
    }
    if out.is_empty() {
        out.push(Breakpoint { time: 0.0, corner_hz: MAX_CORNER_HZ });
    }
    out
}

/// High shelf applied piece by piece, each piece with its breakpoint's corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PiecewiseShelf {
    /// Cross-fade length between neighboring pieces (seconds).
    pub(super) fade_s: f64,
    pub(super) gain_db: f64,
    pub(super) q: f64,
    pub(super) floor: Option<f64>,
}

/// A grid piece: its breakpoint, the next one, and its faded span.
#[derive(Clone, Copy, Debug)]
struct Piece {
    cur: i64,
    next: i64,
    start: i64,
    end: i64,
}

impl Piece {
    /// The pieces of a curve of `n` points at the breakpoints `bps`, each fading over up to `fade`
    /// points (and at most half the distance to the neighboring breakpoint) either side.
    fn all(bps: &[Breakpoint], n: i64, fade: i64) -> Vec<Piece> {
        let idx: Vec<i64> = bps.iter().map(|b| (b.time * GRID_RATE).round() as i64).collect();
        let nb = idx.len();
        (0..nb)
            .map(|i| {
                let cur = idx[i];
                let next = if i + 1 < nb { idx[i + 1] } else { n };
                let start = if i > 0 { cur - fade.min((cur - idx[i - 1]) / 2) } else { cur };
                let tail = if i + 2 < nb {
                    fade.min((idx[i + 2] - next) / 2)
                } else if i + 1 < nb {
                    fade
                } else {
                    0
                };
                Piece { cur, next, start: start.max(0), end: n.min(next + tail) }
            })
            .collect()
    }

    /// Adds `shelved` over the piece to `out`, fading in from its start to the start mirrored
    /// about its breakpoint, and out from its end mirrored about the next breakpoint to its end.
    fn add_faded(&self, shelved: &[f64], out: &mut [f64]) {
        let Piece { cur, next, start, end } = *self;
        let len = out.len();
        let n = signed(len);
        let clamp = |v: i64| clamp_to_len(v, len);
        let fade_in_end = n.min(2 * cur - start);
        let fade_out_start = fade_in_end.max(2 * next - end);
        let fade_in_len = fade_in_end - start;
        let fade_in_step = if fade_in_len >= 1 { 1.0 / (fade_in_len as f64) } else { 1.0 };
        for (k, j) in (clamp(start)..clamp(fade_in_end)).enumerate() {
            out[j] += (fade_in_step * k as f64) * shelved[j];
        }
        for j in clamp(fade_in_end)..clamp(fade_out_start) {
            out[j] += shelved[j];
        }
        let fade_out_len = end - fade_out_start;
        let fade_out_step = if fade_out_len >= 1 { 1.0 / (fade_out_len as f64) } else { 1.0 };
        for (k, j) in (clamp(fade_out_start)..clamp(end)).enumerate() {
            out[j] += (1.0 - fade_out_step * k as f64) * shelved[j];
        }
    }
}

/// `curve` shelved with each breakpoint's corner over its piece, the pieces cross-faded linearly.
pub(super) fn piecewise_shelf(settings: &PiecewiseShelf, curve: &[f64], bps: &[Breakpoint]) -> Vec<f64> {
    let PiecewiseShelf { fade_s, gain_db, q, floor } = *settings;
    let n = curve.len();
    let pieces = Piece::all(bps, signed(n), (fade_s * GRID_RATE) as i64);
    // Even and odd pieces are shelved in separate copies, so overlapping fades read unshelved
    // neighbors.
    let mut bufs = [curve.to_vec(), curve.to_vec()];
    for (i, (bp, &Piece { start, end, .. })) in bps.iter().zip(&pieces).enumerate() {
        if end > start {
            let b = &mut bufs[i % 2];
            let (a, e) = (clamp_to_len(start, n), clamp_to_len(end, n));
            let filtered =
                Shelf { kind: ShelfKind::High, gain_db, corner_hz: bp.corner_hz, q }.apply(&b[a..e], GRID_RATE);
            b[a..e].copy_from_slice(&filtered);
        }
    }
    let mut out = vec![0.0f64; n];
    for (i, piece) in pieces.iter().enumerate() {
        piece.add_faded(&bufs[i % 2], &mut out);
    }
    if let Some(fl) = floor {
        for v in &mut out {
            *v = v.max(fl);
        }
    }
    out
}

/// Band curves less their slow parts: each less its own high shelf (-40 dB above a corner from
/// `low_cut`), then both less a 7 Hz shelf of their upper envelope.
fn detrend(low: &[f64], high: &[f64], low_cut: f64) -> (Vec<f64>, Vec<f64>) {
    let fc = (low_cut * 0.3).clamp(15.0, 30.0);
    let rate = GRID_RATE;
    let minus_shelf = |x: &[f64]| -> Vec<f64> {
        let s = Shelf { kind: ShelfKind::High, gain_db: -40.0, corner_hz: fc, q: 0.8 }.apply(x, rate);
        x.iter().zip(&s).map(|(&v, &w)| v - w).collect()
    };
    let lo = minus_shelf(low);
    let hi = minus_shelf(high);
    let upper: Vec<f64> = lo.iter().zip(&hi).map(|(&a, &b)| a.max(b)).collect();
    let trend = Shelf { kind: ShelfKind::High, gain_db: -40.0, corner_hz: 7.0, q: 0.8 }.apply(&upper, rate);
    let sub = |x: &[f64]| -> Vec<f64> { x.iter().zip(&trend).map(|(&v, &t)| v - t).collect() };
    (sub(&lo), sub(&hi))
}

/// A band's onset function and its shelved ratio curve.
#[derive(Clone, Copy, Debug)]
pub(super) struct BandOnsets<'a> {
    pub(super) function: &'a OnsetFunction,
    pub(super) curve: &'a [f64],
}

/// One candidate per positive run longer than `min_len` points: at its strongest onset event, else
/// at its peak. The peak is its strength.
fn band_candidates(curve: &[f64], events: &[OnsetEvent], band: Band, min_len: usize) -> Vec<Separation> {
    let time = |g: usize| g as f64 / GRID_RATE;
    let mut out = Vec::new();
    let (mut ei, mut st) = (0usize, 0usize);
    for u in 1..curve.len() {
        let (p, cur) = (curve[u - 1], curve[u]);
        if cur > 0.0 && p <= 0.0 {
            st = u;
        }
        // Only the end of a long enough positive run makes a candidate.
        if p <= 0.0 || cur > 0.0 || u <= st + min_len {
            continue;
        }
        let run = &curve[st..u];
        let Some((k, peak)) = first_max(run) else {
            continue;
        };
        if peak <= 0.0 {
            continue;
        }
        // The strongest event inside the run; the first of equals.
        let mut best: Option<&OnsetEvent> = None;
        while let Some(e) = events.get(ei).filter(|e| e.time <= time(u)) {
            if time(st) < e.time && best.is_none_or(|b| b.strength < e.strength) {
                best = Some(e);
            }
            ei += 1;
        }
        let t = match best {
            Some(e) if e.strength >= 0.0 => e.time,
            _ => time(st + k),
        };
        out.push(new_separation(band.flag(), t, peak));
    }
    out
}

/// The onset candidates of both bands (low first), from their detrended shelved ratio curves.
pub(super) fn onset_candidates(
    low_cut: f64,
    min_len_s: f64,
    low: BandOnsets<'_>,
    high: BandOnsets<'_>,
) -> Vec<Separation> {
    let (lo, hi) = detrend(low.curve, high.curve, low_cut);
    let min_len = (min_len_s * GRID_RATE) as usize;
    let mut out = band_candidates(&lo, &low.function.events, Band::Low, min_len);
    out.extend(band_candidates(&hi, &high.function.events, Band::High, min_len));
    out
}

/// The strength gate: this share of the 95th-percentile strength...
const GATE_SHARE: f64 = 0.15;
/// ...clamped to this range.
const GATE_RANGE: (f64, f64) = (0.08, 0.15);

/// Drops the candidates weaker than [`GATE_SHARE`] of the 95th-percentile strength (within
/// [`GATE_RANGE`]), and returns the rest by attack time with that percentile.
pub(super) fn strength_gate(candidates: Vec<Separation>) -> (Vec<Separation>, f64) {
    let mut by_strength = candidates;
    by_strength.sort_by(|a, b| a.strength.total_cmp(&b.strength));
    let p95 = by_strength.get(by_strength.len() * 19 / 20).map_or(1.0, |s| s.strength);
    let threshold = (p95 * GATE_SHARE).clamp(GATE_RANGE.0, GATE_RANGE.1);
    let first_kept = by_strength.partition_point(|s| s.strength < threshold);
    by_strength.drain(..first_kept);
    by_strength.sort_by(|a, b| a.attack_time.total_cmp(&b.attack_time));
    (by_strength, p95)
}

/// The isolation rules for the strong onsets.
const STRONG: FilterParams =
    FilterParams { min_score: 0.1, min_strength: 0.0, min_post_energy: 0.1, min_gap: 0.05, pitch_changes: None };

/// Attacks of isolated onsets stronger than `min_strength`; they bound period and envelope
/// smoothing.
pub(super) fn strong_attacks(store: &SepStore, separations: &[SepId], min_strength: f64, dur: f64) -> Vec<f64> {
    select_isolated(store, separations.iter().copied(), &[], &STRONG, dur)
        .into_iter()
        .map(|id| &store[id])
        .filter(|s| s.strength > min_strength && 0.0 <= s.attack_time && s.attack_time < dur)
        .map(|s| s.attack_time)
        .collect()
}

/// Windows for a separation's energy features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FeatureWindows {
    /// Window of the post-attack maxima (seconds).
    pub(super) max_s: f64,
    /// Window of the pre- and post-attack means (seconds).
    pub(super) mean_s: f64,
}

/// Sets each separation's energy features from the band envelopes: energy at the attack, the mean
/// energy rise across it (from the lower of the pre-attack mean and the attack energy), the
/// high-band rise, and the post-attack maxima of each band's halving average.
pub(super) fn set_energy_features(
    windows: &FeatureWindows,
    store: &mut SepStore,
    separations: &[SepId],
    low: &[f64],
    high: &[f64],
) {
    let FeatureWindows { max_s, mean_s } = *windows;
    let max_len = ((max_s * GRID_RATE) as usize).max(1);
    let mean_len = ((mean_s * GRID_RATE) as usize).max(1);
    let inv_mean_len = 1.0 / mean_len as f64;
    let end = low.len();
    for &id in separations {
        let sep = &mut store[id];
        // The pre-attack window ends at the last point at or before the attack, the post-attack one
        // starts at the next; the attack energy is the mean of those two points.
        let before = usize::try_from(grid_point_at_or_before(sep.attack_time)).ok();
        let after = before.map_or(0, |b| b + 1);
        let pre = after.saturating_sub(mean_len)..after.min(end);
        let post = after..(after + max_len).min(end);
        let post_mean_end = (after + mean_len).min(end);
        // The averages start from the first pre-attack value.
        let (mut average_low, mut average_high) = (low[pre.start], high[pre.start]);
        let (mut pre_low, mut pre_high) = (0.0f64, 0.0f64);
        for k in pre {
            pre_low += low[k];
            pre_high += high[k];
            average_low = (average_low + low[k]) * 0.5;
            average_high = (average_high + high[k]) * 0.5;
        }
        let (mut post_low, mut post_high, mut max_low, mut max_high) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for k in post {
            if k < post_mean_end {
                post_low += low[k];
                post_high += high[k];
            }
            average_low = (average_low + low[k]) * 0.5;
            average_high = (average_high + high[k]) * 0.5;
            max_low = max_low.max(average_low);
            max_high = max_high.max(average_high);
        }
        let first_after = low[after.min(low.len() - 1)];
        let energy_at = before.map_or(first_after, |b| (first_after + low[b]) * 0.5);
        let pre_mean = inv_mean_len * pre_low;
        sep.energy = energy_at;
        sep.energy_rise = inv_mean_len * post_low - pre_mean.min(energy_at);
        sep.high_band_rise = inv_mean_len * (post_high - pre_high);
        sep.post_energy_max = max_low;
        sep.post_energy_at_high_max = max_high;
    }
}

/// A low-band onset this close before a high-band one merges with it...
const LOW_THEN_HIGH_S: f64 = 0.025;
/// ...and a high-band onset this close before a low-band one.
const HIGH_THEN_LOW_S: f64 = 0.01;

/// Merges each close low/high (or high/low) pair into the better-scoring one, which takes both
/// flags and the maxima. A pair merges only if no farther apart than a following onset with other
/// flags.
pub(super) fn merge_bands(store: &mut SepStore, separations: &[SepId]) -> Vec<SepId> {
    let score = |s: &Separation| s.energy_rise * s.strength * (1.0 - s.energy).powi(2);
    let mut out = Vec::with_capacity(separations.len());
    let mut i = 0;
    while i < separations.len() {
        let a = separations[i];
        let Some(&b) = separations.get(i + 1) else {
            out.push(a);
            break;
        };
        let (sa, sb) = (&store[a], &store[b]);
        let d = sb.attack_time - sa.attack_time;
        let mut merge = match (sa.flags.single_band(), sb.flags.single_band()) {
            (Some(Band::Low), Some(Band::High)) => d < LOW_THEN_HIGH_S,
            (Some(Band::High), Some(Band::Low)) => d < HIGH_THEN_LOW_S,
            _ => false,
        };
        if let Some(&c) = separations.get(i + 2)
            && merge
            && store[c].flags != sb.flags
        {
            merge = d <= store[c].attack_time - sb.attack_time;
        }
        if !merge {
            out.push(a);
            i += 1;
            continue;
        }
        let (keep, drop) = if score(sa) > score(sb) { (a, b) } else { (b, a) };
        let (a_flags, a_attack, a_strength) = (sa.flags, sa.attack_time, sa.strength);
        let dropped = store[drop].clone();
        let k = &mut store[keep];
        if a_flags.single_band() == Some(Band::High) && keep == b {
            k.start_time = a_attack;
            k.reference_strength = a_strength;
        }
        absorb(k, &dropped);
        out.push(keep);
        i += 2;
    }
    out
}

/// Gives `keep` the flags of `dropped`, and the larger of each one's strength and energy features.
fn absorb(keep: &mut Separation, dropped: &Separation) {
    keep.strength = keep.strength.max(dropped.strength);
    keep.energy = keep.energy.max(dropped.energy);
    keep.energy_rise = keep.energy_rise.max(dropped.energy_rise);
    keep.high_band_rise = keep.high_band_rise.max(dropped.high_band_rise);
    keep.post_energy_max = keep.post_energy_max.max(dropped.post_energy_max);
    keep.post_energy_at_high_max = keep.post_energy_at_high_max.max(dropped.post_energy_at_high_max);
    keep.flags |= dropped.flags;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::envelope::tests::reference_point_rms;
    use notebend_testkit::XorShift64;

    /// Quiet noise with loud noise bursts of 3000 samples every 9000, the first at sample 0.
    fn signal(seed: u64, n: usize) -> Vec<f64> {
        let mut rng = XorShift64::new(seed);
        (0..n)
            .map(|i| {
                let r = rng.signed();
                let burst = if (i / 3000) % 3 == 0 { 1.0 } else { 0.05 };
                r * burst
            })
            .collect()
    }

    #[test]
    fn onset_function_shapes_and_ranges() {
        for (k, &sr) in [44100.0, 48000.0, 22050.0, 96000.0].iter().enumerate() {
            for &n in &[0usize, 1, 99, 100, 101, 5000, 44100, 200_003] {
                let x = signal(0x51ed_270b + (k * 31 + n) as u64, n);
                let full = (n as f64 / sr * GRID_RATE) as usize + 1;
                for &floor in &[HIGH_BAND_FLOOR, LOW_BAND_FLOOR, 1e-4] {
                    for &np in &[0usize, 1, full, full + 5] {
                        let what = format!("sr {sr} n {n} floor {floor} np {np}");
                        let got = onset_function(sr, floor, ONSET_HALF_LIFE, &x, np);
                        assert_eq!((got.ratio.len(), got.rms.len()), (np, np), "{what}");
                        // Ratios of positive followers, less 1 and capped at 4.
                        assert!(got.ratio.iter().all(|r| (-1.0..=4.0).contains(r)), "{what}: ratios");
                        assert!(got.rms.iter().all(|v| v.is_finite() && *v >= 0.0), "{what}: levels");
                        // The band level is the grid RMS.
                        for (g, (&a, b)) in got.rms.iter().zip(reference_point_rms(sr, &x, np)).enumerate() {
                            assert!((a - b).abs() <= 1e-5 * b.max(1e-3), "{what}: rms at {g}: {a} vs {b}");
                        }
                        let duration = n as f64 / sr;
                        assert!(got.events.windows(2).all(|w| w[0].time < w[1].time), "{what}: events in order");
                        for e in &got.events {
                            assert!((0.0..duration).contains(&e.time) && e.strength >= 0.0, "{what}: {e:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_point_is_measured_when_a_hop_is_under_one_sample() {
        // At 300 Hz a hop is 0.68 samples, so some points share their boundary with the one before
        // and cover no samples.
        let sr = 300.0;
        let x = signal(0x0300, 600);
        let np = (600.0 / sr * GRID_RATE) as usize + 1;
        let got = onset_function(sr, HIGH_BAND_FLOOR, ONSET_HALF_LIFE, &x, np);
        for (g, (&a, b)) in got.rms.iter().zip(reference_point_rms(sr, &x, np)).enumerate() {
            assert!((a - b).abs() <= 1e-5 * b.max(1e-3), "rms at {g}: {a} vs {b}");
        }
    }

    #[test]
    fn onsets_mark_the_bursts() {
        for sr in [44100.0, 48000.0] {
            let n = (sr * 2.0) as usize;
            let x = signal(0x5eed, n);
            let np = (n as f64 / sr * GRID_RATE) as usize + 1;
            let got = onset_function(sr, HIGH_BAND_FLOOR, ONSET_HALF_LIFE, &x, np);
            // Silence has a flat ratio and no onsets. (A fractional hop can leave events of
            // strength 0.)
            let quiet = onset_function(sr, HIGH_BAND_FLOOR, ONSET_HALF_LIFE, &vec![0.0; n], np);
            assert!(quiet.ratio[1..].iter().all(|r| r.abs() < 0.02), "sr {sr}: silence has a flat ratio");
            assert!(quiet.events.iter().all(|e| e.strength == 0.0), "sr {sr}: onsets in silence: {:?}", quiet.events);
            let bursts: Vec<f64> = (9000..n).step_by(9000).map(|s| s as f64 / sr).collect();
            // A strong onset (ratio over 2) at each burst and nowhere else, except at the start.
            let strong = |e: &&OnsetEvent| e.strength > 1.0;
            for &t in &bursts {
                let near = got.events.iter().filter(strong).filter(|e| (e.time - t).abs() < 0.005).count();
                assert_eq!(near, 1, "sr {sr}: strong onsets at the burst at {t} s: {:?}", got.events);
            }
            for e in got.events.iter().filter(strong) {
                let at_burst = e.time < 0.005 || bursts.iter().any(|&t| (e.time - t).abs() < 0.005);
                assert!(at_burst, "sr {sr}: a strong onset off the bursts: {e:?}");
            }
        }
    }

    #[test]
    fn events_take_the_largest_ratio_of_the_two_hops_before() {
        // A fractional hop makes the two hops before a point one sample longer than the window.
        for sr in [44100.0, 48000.0, 22050.0, 96000.0] {
            let hop = sr / GRID_RATE;
            let peak_window = (2.0 * hop) as usize;
            let n = (sr * 2.0) as usize;
            // Noise whose level drifts, for many maxima of the ratio.
            let mut rng = XorShift64::new(0x0dd5);
            let x: Vec<f64> = (0..n)
                .map(|i| {
                    let t = i as f64 / sr;
                    rng.signed() * (3.0 + (t * 100.0).sin() + (t * 830.0).sin())
                })
                .collect();
            let decay = (-std::f64::consts::LN_2 / (ONSET_HALF_LIFE * sr)).exp();
            let sample_ratio = envelope_ratios(&x, decay, HIGH_BAND_FLOOR);
            // The mean ratio less 1 of each grid point up to the last boundary within the samples.
            let boundary = |g: usize| (hop * g as f64) as usize + (hop * 0.5) as usize;
            // The boundary of point `g - 1`, 0 for the first point.
            let boundary_before = |g: usize| g.checked_sub(1).map_or(0, boundary);
            #[expect(clippy::maybe_infinite_iter, reason = "the points end at the first boundary past the samples")]
            let points: Vec<f64> = (0usize..)
                .map(|g| (boundary_before(g), boundary(g)))
                .take_while(|&(_, to)| to < n)
                .map(|(from, to)| sample_ratio[from..to].iter().sum::<f64>() / hop - 1.0)
                .collect();
            let got = onset_function(sr, HIGH_BAND_FLOOR, ONSET_HALF_LIFE, &x, points.len());
            assert_eq!(got.ratio, points.iter().map(|r| r.min(4.0)).collect::<Vec<_>>(), "sr {sr}");
            // A maximum at point g - 1 is seen at point g and timed in the two hops before it.
            let mut want = Vec::new();
            for g in 1..points.len() {
                let before = if g >= 2 { points[g - 2] } else { 0.0 };
                let (prev, v) = (points[g - 1], points[g]);
                if prev > 0.0 && prev - before >= 0.0 && v - prev < 0.0 {
                    let s0 = boundary_before(g - 1);
                    let (at, r) = first_max(&sample_ratio[s0..s0 + peak_window]).unwrap();
                    want.push(OnsetEvent { time: (s0 + at) as f64 / sr, strength: r - 1.0 });
                }
            }
            assert!(want.len() > 20, "sr {sr}: {} maxima", want.len());
            assert_eq!(got.events.len(), want.len(), "sr {sr}");
            if let Some((g, w)) = got.events.iter().zip(&want).find(|(g, w)| g != w) {
                panic!("sr {sr}: {g:?} instead of {w:?}");
            }
        }
    }

    #[test]
    fn post_maxima_track_their_own_band() {
        let n = 64;
        let low = vec![0.25f64; n];
        let mut high = vec![0.0f64; n];
        high[20..30].fill(1.0);
        let mut store = SepStore::new();
        // The attack at grid point 10, with windows of 44 and 4 points.
        let id = store.alloc(new_separation(Band::High.flag(), 10.5 / GRID_RATE, 1.0));
        let windows = FeatureWindows { max_s: 0.1, mean_s: 0.01 };
        set_energy_features(&windows, &mut store, &[id], &low, &high);
        let s = &store[id];
        assert_eq!(s.post_energy_max, 0.25, "the low-band max follows the low band");
        assert!(s.post_energy_at_high_max > 0.9, "high-band max follows the high band: {}", s.post_energy_at_high_max);
    }

    #[test]
    fn energy_features_split_at_the_attack() {
        // Energy steps from 0 to 1 between points 10 and 11. Rounding the attack to the nearest
        // point would put point 11 in the pre-attack window from 10.5 on.
        let n = 64;
        let mut low = vec![0.0f64; n];
        low[11..].fill(1.0);
        let high = vec![0.0f64; n];
        let windows = FeatureWindows { max_s: 0.03, mean_s: 0.01 };
        for at in [10.0, 10.3, 10.5, 10.7, 10.999] {
            let mut store = SepStore::new();
            let id = store.alloc(new_separation(Band::Low.flag(), at / GRID_RATE, 1.0));
            set_energy_features(&windows, &mut store, &[id], &low, &high);
            let s = &store[id];
            assert_eq!((s.energy, s.energy_rise), (0.5, 1.0), "attack at point {at}");
        }
    }

    #[test]
    fn energy_features_read_the_last_point() {
        // Energy only at the last of 20 points, which both post-attack windows reach.
        let mut low = vec![0.0f64; 20];
        low[19] = 1.0;
        let mut store = SepStore::new();
        let id = store.alloc(new_separation(Band::Low.flag(), 15.5 / GRID_RATE, 1.0));
        set_energy_features(&FeatureWindows { max_s: 0.03, mean_s: 0.01 }, &mut store, &[id], &low, &low);
        let s = &store[id];
        assert_eq!((s.energy_rise, s.high_band_rise, s.post_energy_max), (0.25, 0.25, 0.5));
    }

    /// Separations of `onsets` (band, attack time, strength) with an energy rise of 1.
    fn onsets(store: &mut SepStore, onsets: &[(Band, f64, f64)]) -> Vec<SepId> {
        onsets
            .iter()
            .map(|&(band, t, strength)| {
                store.alloc(Separation { energy_rise: 1.0, ..new_separation(band.flag(), t, strength) })
            })
            .collect()
    }

    #[test]
    fn close_band_pairs_merge_into_the_better_one() {
        let both = Band::Low.flag() | Band::High.flag();
        // A low-band onset 20 ms before a high-band one: the stronger low one stays, with both flags.
        let mut store = SepStore::new();
        let ids = onsets(&mut store, &[(Band::Low, 1.0, 2.0), (Band::High, 1.02, 1.0)]);
        let merged = merge_bands(&mut store, &ids);
        assert_eq!(merged, [ids[0]]);
        assert_eq!((store[ids[0]].flags, store[ids[0]].strength), (both, 2.0));
        // A high-band onset 5 ms before a low-band one: the low one stays, starting at the high one
        // and referring to its strength.
        let mut store = SepStore::new();
        let ids = onsets(&mut store, &[(Band::High, 1.0, 1.0), (Band::Low, 1.005, 2.0)]);
        assert_eq!(merge_bands(&mut store, &ids), [ids[1]]);
        let kept = &store[ids[1]];
        assert_eq!((kept.start_time, kept.reference_strength, kept.flags), (1.0, 1.0, both));
        // The other way round, 20 ms is too far apart.
        let mut store = SepStore::new();
        let ids = onsets(&mut store, &[(Band::High, 1.0, 1.0), (Band::Low, 1.02, 2.0)]);
        assert_eq!(merge_bands(&mut store, &ids), ids);
        // A pair closer to the next onset than to each other: the second merges into that one.
        let mut store = SepStore::new();
        let ids = onsets(&mut store, &[(Band::Low, 1.0, 1.0), (Band::High, 1.02, 1.0), (Band::Low, 1.025, 3.0)]);
        assert_eq!(merge_bands(&mut store, &ids), [ids[0], ids[2]]);
        assert_eq!((store[ids[2]].start_time, store[ids[2]].flags), (1.02, both));
    }

    #[test]
    fn shelf_breakpoints_follow_pitch_changes_of_a_hertz_or_more() {
        let span = |start: f64, end: f64, f0: f64| PitchedSpan { start, end, f0 };
        let spans = [span(0.1, 0.5, 80.0), span(0.6, 0.9, 80.5), span(1.0, 1.4, 300.0), span(1.6, 2.0, 10.0)];
        let got: Vec<(f64, f64)> = breakpoints(&spans).iter().map(|b| (b.time, b.corner_hz)).collect();
        assert_eq!(got, [(0.0, 80.0), (0.95, 100.0), (1.5, 16.0)]);
        assert_eq!(breakpoints(&[]), [Breakpoint { time: 0.0, corner_hz: MAX_CORNER_HZ }]);
    }
}
