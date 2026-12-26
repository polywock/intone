//! Pitch candidates per frame, and the voice register.
//!
//! Each frame's row of [`N_BINS`] bins (60 per octave above [`BIN0_HZ`]) comes from octave-band
//! autocorrelations. Its strongest lobes are candidates, rescored by AMDF. The register is a
//! semitone histogram of the frame winners.

use super::process::Block;
use super::resample::{Resample, resample_window};
use crate::dsp::{Autocorrelation, Passes, PoleEdge, grid_point, smooth_one_pole};
use crate::util::index::{clamp_to_len, index_of, signed};
use crate::util::{Arena, Id};
use std::sync::OnceLock;

/// Pitch bins per octave.
const OCTAVE_BINS: usize = 60;
pub(super) const BINS_PER_OCTAVE: f64 = OCTAVE_BINS as f64;
/// Pitch bins per frame row: eight octaves.
const N_BINS: usize = 8 * OCTAVE_BINS;
/// Resampled period (samples) candidate rescoring aims for: one lag below the period search's
/// (`period::TARGET_LAGS`). The two were tuned apart; one value for both moves the key, the tuning
/// or the tempo of a few inputs as dither does, with nothing measured to gain.
const AMDF_TARGET: f64 = 172.0;
/// Candidates kept per frame once the register is known.
pub(super) const KEEP: usize = 4;
/// Candidates kept per frame before that.
const MAX_CANDIDATES: usize = 20;

/// Frequency of bin 0 (and of semitone 0 of the register histogram).
const BIN0_HZ: f64 = 44100.0 / 2048.0;

/// Samples per autocorrelation frame.
const FRAME_LEN: usize = 256;
/// Autocorrelation lag (band samples) of a band's lowest bin: the period of its lowest pitch.
/// Each octave up halves it, so a band's bins read lags `TOP_LAG / 4..=TOP_LAG`.
const TOP_LAG: usize = 128;
const _: () = assert!(TOP_LAG < FRAME_LEN, "every lag fits in the frame");
/// Bins per octave band (two octaves).
const BAND_BINS: usize = 2 * OCTAVE_BINS;
/// Bins between the starts of neighboring bands: each band spans two octaves and starts one octave
/// above the last, so two bands cover every bin. (Measured: no overlap is worse; a half-octave
/// stride is no better and slower.)
const STRIDE_BINS: usize = OCTAVE_BINS;
/// Bands covering the row.
const N_BANDS: usize = (N_BINS - BAND_BINS) / STRIDE_BINS + 1;
/// Sample spacing (at 44.1 kHz) of band `k`.
fn band_step(k: usize) -> f64 {
    16.0 * (-((k * STRIDE_BINS) as f64) / BINS_PER_OCTAVE).exp2()
}
/// Pitch bins per semitone.
pub(super) const SEMITONE_BINS: usize = OCTAVE_BINS / 12;

const N_SEMITONES: usize = 96;
const LAST_SEMITONE: usize = N_SEMITONES - 1;
/// Histogram peaks below this (of the maximum) are ignored.
const PEAK_FLOOR: f64 = 0.25;
/// The plateau around the lowest peak is where the histogram stays at least this.
const PLATEAU: f64 = 0.5;

/// A pitch candidate of one frame.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PitchCandidate {
    pub(super) frame: usize,
    /// The pitch bin (60 per octave above [`BIN0_HZ`]).
    pub(super) bin: i64,
    /// The sort key: the quality, weighted toward the expected register.
    pub(super) height: f64,
    /// The pitch quality (an AMDF score once rescored).
    pub(super) quality: f64,
}

pub(super) type CandidateId = Id<PitchCandidate>;
pub(super) type CandidatePool = Arena<PitchCandidate>;

impl PitchCandidate {
    fn new(frame: usize, bin: i64, value: f64) -> Self {
        PitchCandidate { frame, bin, height: value, quality: value }
    }
}

/// Every frame's candidates, best first.
#[derive(Clone, Debug, Default)]
pub(super) struct PitchMatrix {
    pub(super) pool: CandidatePool,
    /// Per frame, its candidates' ids.
    pub(super) lists: Vec<Vec<CandidateId>>,
}

/// The voice register, in Hz.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Register {
    pub(super) center: f64,
    /// Below the plateau around the lowest peak.
    pub(super) low_cut: f64,
    /// Histogram falloff edge below the lowest and above the highest peak.
    pub(super) low_edge: f64,
    pub(super) high_edge: f64,
    /// The core band around the center.
    core_low: f64,
    core_high: f64,
}

/// The nearest pitch bin to `f` Hz.
pub(super) fn bin_of_hz(f: f64) -> i64 {
    ((f / BIN0_HZ).log2() * BINS_PER_OCTAVE).round() as i64
}

/// The frequency of (fractional) bin `b` at `bins_per_octave` above [`BIN0_HZ`].
pub(super) fn hz_of_bin(b: f64, bins_per_octave: f64) -> f64 {
    (b / bins_per_octave).exp2() * BIN0_HZ
}

fn sort_by_height(pool: &CandidatePool, ids: &mut [CandidateId]) {
    ids.sort_by(|&a, &b| pool[b].height.total_cmp(&pool[a].height));
}

/// Per bin of a band: its autocorrelation lag; per band and bin: its weight, normalized so the
/// weights of the bands covering a row bin sum to one (times the unbiased-ACF scale).
struct LagTables {
    lag: [usize; BAND_BINS],
    w: Vec<[f64; BAND_BINS]>,
}

/// A band's weight over its bins: rising over its lower octave, falling over its upper one, so
/// neighboring bands cross-fade. (A raised-cosine cross-fade measured no better.)
fn shape(j: usize) -> f64 {
    if j <= OCTAVE_BINS { j as f64 / BINS_PER_OCTAVE } else { (BAND_BINS - j) as f64 / BINS_PER_OCTAVE }
}

fn lag_tables() -> &'static LagTables {
    static T: OnceLock<LagTables> = OnceLock::new();
    T.get_or_init(|| {
        let lag: [usize; BAND_BINS] =
            std::array::from_fn(|j| (TOP_LAG as f64 / (j as f64 / BINS_PER_OCTAVE).exp2()).round() as usize);
        let mut norm = [0.0; N_BINS];
        for k in 0..N_BANDS {
            for j in 0..BAND_BINS {
                norm[k * STRIDE_BINS + j] += shape(j);
            }
        }
        let w = (0..N_BANDS)
            .map(|k| {
                std::array::from_fn(|j| {
                    let n = norm[k * STRIDE_BINS + j];
                    if n > 0.0 { shape(j) / n / ((FRAME_LEN - lag[j]) as f64) } else { 0.0 }
                })
            })
            .collect();
        LagTables { lag, w }
    })
}

/// Per-bin weights falling by 0.9 per octave from the top bin down.
fn octave_tilt() -> &'static [f64; N_BINS] {
    static T: OnceLock<[f64; N_BINS]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|b| 0.9f64.powf((N_BINS - 1 - b) as f64 / BINS_PER_OCTAVE)))
}

/// Fills `frame` with `x` read every `step` samples from `pos`: nearest sample near a step of 1,
/// linear interpolation below 0.6, box averages above. Zeros once the signal runs out.
fn fill_frame(x: &[f64], mut pos: f64, step: f64, frame: &mut [f64; FRAME_LEN]) {
    let n = x.len();
    // `pos` and `step` are never negative, so `as usize` floors them.
    let boxlen = (step + 0.4) as usize;
    frame.fill(0.0);
    match boxlen {
        0 => {
            for v in frame.iter_mut() {
                let idx = pos as usize;
                if idx + 1 >= n {
                    break;
                }
                let (x0, x1) = (x[idx], x[idx + 1]);
                *v = x0 + (x1 - x0) * pos.fract();
                pos += step;
            }
        }
        1 => {
            for v in frame.iter_mut() {
                let Some(&s) = x.get(pos.round() as usize) else { break };
                *v = s;
                pos += step;
            }
        }
        _ => {
            let inv = 1.0 / (boxlen as f64);
            for v in frame.iter_mut() {
                let idx = pos as usize;
                if idx + boxlen >= n {
                    break;
                }
                *v = inv * x[idx..idx + boxlen].iter().sum::<f64>();
                pos += step;
            }
        }
    }
}

/// The pitch row (`N_BINS` values) and the mean power of the frame at each of `centers`.
fn pitch_rows(x: &[f64], centers: &[f64], sr: f64) -> (Vec<f64>, Vec<f64>) {
    let t = lag_tables();
    let sratio = sr / 44100.0;
    let mut rows = vec![0.0; centers.len() * N_BINS];
    let mut power = vec![0.0; centers.len()];
    let mut acf = Autocorrelation::new(FRAME_LEN);
    let mut frame = [0.0; FRAME_LEN];
    for ((row, power), &center) in rows.as_chunks_mut::<N_BINS>().0.iter_mut().zip(power.iter_mut()).zip(centers) {
        let mut power_sum = 0.0;
        for (k, w) in t.w.iter().enumerate() {
            let band_step = band_step(k);
            let step = band_step * sratio;
            let pos = (center - step * (FRAME_LEN / 2) as f64).max(0.0);
            fill_frame(x, pos, step, &mut frame);
            let r = acf.compute(&frame);
            let bins = &mut row[STRIDE_BINS * k..STRIDE_BINS * k + BAND_BINS];
            for ((b, &lag), &wj) in bins.iter_mut().zip(&t.lag).zip(w) {
                *b += r[lag] * wj;
            }
            power_sum += r[0] / FRAME_LEN as f64;
        }
        *power = power_sum / N_BANDS as f64;
    }
    (rows, power)
}

/// AMDF quality of window `w` at `lag` (`lag < w.len()`): one minus the mean absolute difference
/// over the mean absolute deviation (`1 / inv_mad`), halved.
pub(super) fn amdf_quality(w: &[f64], lag: usize, inv_mad: f64) -> f64 {
    debug_assert!(lag < w.len(), "amdf_quality: lag {lag} leaves no overlap in {} samples", w.len());
    let m = w.len() - lag;
    let total: f64 = w[..m].iter().zip(&w[lag..]).map(|(&a, &b)| (a - b).abs()).sum();
    1.0 - inv_mad * (total / (2 * m) as f64)
}

/// The mean absolute deviation of `w` from its mean, or `None` for an empty window.
pub(super) fn mean_abs_deviation(w: &[f64]) -> Option<f64> {
    if w.is_empty() {
        return None;
    }
    let n = w.len() as f64;
    let mean = w.iter().sum::<f64>() / n;
    Some(w.iter().map(|&v| (v - mean).abs()).sum::<f64>() / n)
}

/// The AMDF quality of a window too flat (or too short) to search: a third, below the quality of
/// any period worth keeping.
pub(super) const NO_SEARCH_QUALITY: f64 = 1.0 / 3.0;

/// AMDF quality of `period` (samples) around `pos`, over `n_periods` periods resampled by a whole
/// factor so the period is about `target` samples. Best of the lags at the period and one either
/// side. Periods or targets below 2 score 0; a flat or too-short window has no score.
fn amdf_score(x: &[f64], period: f64, target: f64, n_periods: f64, pos: f64) -> Option<f64> {
    if period < 2.0 || target < 2.0 {
        return Some(0.0);
    }
    let n = x.len();
    let resampling = Resample::nearest(period / target);
    let fac = resampling.ratio();
    // At least 2: `fac` brings the period to within a factor of 0.75 of `target`, or leaves it.
    let lag = (period / fac).round() as usize;
    debug_assert!(lag >= 2, "amdf_score: lag {lag} for period {period} and target {target}");
    let span = (lag as f64 * n_periods) as usize;
    let span_samples = (fac * span as f64) as usize;
    let (win, len) = if span_samples < n { (span_samples + 1, span) } else { (n, (n as f64 / fac) as usize) };
    // Centered on `pos`, ending before the last sample where it fits.
    let start = clamp_to_len(pos as i64 - signed(win / 2), (n - win).saturating_sub(1));
    let mut buf = vec![0.0; len.max(2)];
    resample_window(x, start, resampling, &mut buf);
    let mad = mean_abs_deviation(&buf).filter(|&mad| mad > 0.0)?;
    let inv = 1.0 / mad;
    [lag - 1, lag, lag + 1].into_iter().filter(|&l| l < buf.len()).map(|l| amdf_quality(&buf, l, inv)).reduce(f64::max)
}

/// AMDF window length in periods at bin 0 and at the top bin (linear in between).
const RESCORE_PERIODS: (f64, f64) = (2.0, 6.0);
/// Height multiplier per octave of the first rescoring, favoring higher candidates.
const RESCORE_TILT: f64 = 1.05;

/// Replaces the quality of each of `ids` with its AMDF score at `pos` ([`NO_SEARCH_QUALITY`] when
/// it has none) and its height with the score times `tilt` per octave.
fn rescore(pool: &mut CandidatePool, ids: &[CandidateId], pos: f64, block: &Block, tilt: f64) {
    let (n_min, n_max) = RESCORE_PERIODS;
    for &id in ids {
        let c = &mut pool[id];
        let fb = c.bin as f64;
        let octave = fb / BINS_PER_OCTAVE;
        let period = block.sr / (octave.exp2() * BIN0_HZ);
        let n_periods = ((n_max - n_min) * (fb / N_BINS as f64)) + n_min;
        let q = amdf_score(block.samples, period, AMDF_TARGET, n_periods, pos).unwrap_or(NO_SEARCH_QUALITY);
        c.height = q * tilt.powf(octave);
        c.quality = q;
    }
}

/// A lobe of a pitch row: a run of positive bins, at its maximum.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Lobe {
    bin: usize,
    height: f64,
}

/// Lobes of a row (tilted toward high bins) reaching a fifth of the highest. A lobe running into
/// the top bin is ignored.
fn row_peaks(row: &[f64]) -> Vec<Lobe> {
    let last = (0..N_BINS - 1).rev().find(|&j| row[j] > 0.0 && row[j + 1] <= 0.0).unwrap_or(N_BINS - 1);
    let mut peaks = Vec::new();
    // The lobe being scanned, at its maximum so far.
    let mut open: Option<Lobe> = None;
    let mut prev = 0.0;
    for (u, (&v, &w)) in row[..=last].iter().zip(octave_tilt()).enumerate() {
        let cur = v * w;
        if prev > 0.0 && cur <= 0.0 {
            peaks.extend(open.take());
        } else {
            if prev <= 0.0 && cur > 0.0 {
                open = Some(Lobe { bin: u, height: cur });
            }
            if let Some(lobe) = &mut open {
                if u == last && cur < lobe.height {
                    peaks.push(*lobe);
                    open = None;
                } else if lobe.height < cur {
                    *lobe = Lobe { bin: u, height: cur };
                }
            }
        }
        prev = cur;
    }
    let top = peaks.iter().map(|p| p.height).fold(0.0, f64::max);
    let limit = top * 0.2;
    peaks.retain(|p| p.height >= limit);
    peaks
}

/// The candidates of every frame of `block` whose grid RMS exceeds `threshold` and whose frame
/// power exceeds its square.
pub(super) fn pitch_matrix(block: &Block, rms: &[f64], threshold: f64) -> PitchMatrix {
    let Block { samples, sr, frame_step, n_frames, .. } = *block;
    let centers: Vec<f64> = (0..n_frames).map(|f| f as f64 * frame_step * sr).collect();
    let loud: Vec<usize> = (0..n_frames)
        .filter(|&f| threshold < rms[clamp_to_len(grid_point(f as f64 * frame_step), rms.len() - 1)])
        .collect();
    let mut m = PitchMatrix { pool: Arena::new(), lists: vec![Vec::new(); n_frames] };
    if loud.is_empty() {
        return m;
    }
    let loud_centers: Vec<f64> = loud.iter().map(|&f| centers[f]).collect();
    let (rows, power) = pitch_rows(samples, &loud_centers, sr);
    for ((&f, row), &p) in loud.iter().zip(rows.as_chunks::<N_BINS>().0).zip(&power) {
        if p <= threshold * threshold {
            continue;
        }
        let mut ids: Vec<CandidateId> = row_peaks(row)
            .into_iter()
            .map(|lobe| m.pool.alloc(PitchCandidate::new(f, signed(lobe.bin), lobe.height)))
            .collect();
        sort_by_height(&m.pool, &mut ids);
        ids.truncate(MAX_CANDIDATES);
        let k = ids.len().min(KEEP);
        rescore(&mut m.pool, &ids[..k], centers[f], block, RESCORE_TILT);
        sort_by_height(&m.pool, &mut ids[..k]);
        m.lists[f] = ids;
    }
    m
}

/// Smoothed semitone histogram of the winners' qualities above 0.5, normalized, and the semitone of
/// its maximum.
fn register_histogram(m: &PitchMatrix) -> (Vec<f64>, usize) {
    let mut hist = vec![0.0; N_SEMITONES];
    for l in &m.lists {
        if let Some(&id) = l.first() {
            let c = &m.pool[id];
            let w = c.quality - 0.5;
            if w > 0.0 {
                hist[index_of(c.bin) / SEMITONE_BINS] += w;
            }
        }
    }
    let mut h = smooth_one_pole(&hist, 12.0, PoleEdge::Zero, Passes::ForwardBackward);
    let (mut argmax, mut max) = (0usize, 0.0);
    for (i, &v) in h.iter().enumerate() {
        if v > max {
            argmax = i;
            max = v;
        }
    }
    if max > 0.0 {
        for v in &mut h {
            *v /= max;
        }
    }
    (h, argmax)
}

/// A span of semitones of the register histogram, both ends included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Semitones {
    low: usize,
    high: usize,
}

impl Semitones {
    /// `center` ± 6 semitones, clamped to the histogram.
    fn around(center: usize) -> Semitones {
        Semitones { low: center.saturating_sub(6), high: (center + 6).min(LAST_SEMITONE) }
    }
}

/// Register of the frame winners: from the lowest and highest histogram peaks, their falloff edges,
/// the plateau below the lowest peak, and the core.
pub(super) fn estimate_register(m: &PitchMatrix) -> Register {
    let (h, argmax) = register_histogram(m);
    let rises_to = |u: usize| h[u] - h[u - 1] >= 0.0 && h[u + 1] - h[u] < 0.0 && h[u] > PEAK_FLOOR;
    let falls_from = |u: usize| h[u] - h[u + 1] >= 0.0 && h[u - 1] - h[u] < 0.0 && h[u] > PEAK_FLOOR;
    let lowest_peak = if argmax >= 1 { (1..LAST_SEMITONE).find(|&u| rises_to(u)).unwrap_or(0) } else { 0 };
    let highest_peak = if argmax >= LAST_SEMITONE {
        LAST_SEMITONE
    } else {
        (1..LAST_SEMITONE).rev().find(|&u| falls_from(u)).unwrap_or(lowest_peak)
    };
    let edge_threshold = |peak: usize| (h[peak] * 0.5).min(PEAK_FLOOR);
    let below_high = edge_threshold(highest_peak);
    let high_edge = (highest_peak..LAST_SEMITONE).find(|&u| h[u] < below_high).unwrap_or(LAST_SEMITONE);
    let below_low = edge_threshold(lowest_peak);
    let low_edge = if lowest_peak == 0 { 0 } else { (1..lowest_peak).rev().find(|&u| h[u] < below_low).unwrap_or(0) };
    let low_cut = if h[lowest_peak] >= PLATEAU {
        (0..lowest_peak).rev().find(|&u| h[u] < PLATEAU).unwrap_or(0)
    } else {
        lowest_peak
    };
    let (center, core) = register_core(&h, argmax, low_edge, high_edge);
    let hz = |semitone: usize| hz_of_bin(semitone as f64, 12.0);
    Register {
        center: hz(center),
        low_cut: hz(low_cut),
        low_edge: hz(low_edge),
        high_edge: hz(high_edge),
        core_low: hz(core.low),
        core_high: hz(core.high),
    }
}

/// Register center and core band (semitones): the histogram maximum, and the span around it above a
/// falling threshold once wider than 11 semitones (capped at ±6 beyond 13). Outside the edges, the
/// center is their middle, ±6.
fn register_core(h: &[f64], argmax: usize, low_edge: usize, high_edge: usize) -> (usize, Semitones) {
    if argmax <= low_edge || high_edge <= argmax {
        let center = (low_edge + high_edge) / 2;
        return (center, Semitones::around(center));
    }
    let mut threshold = 0.9;
    loop {
        let high = (argmax..LAST_SEMITONE).find(|&u| h[u] <= threshold).unwrap_or(LAST_SEMITONE);
        let low = (1..=argmax).rev().find(|&j| h[j] <= threshold).unwrap_or(0);
        if high - low > 11 {
            let core = if high - low > 13 { Semitones::around(argmax) } else { Semitones { low, high } };
            return (argmax, core);
        }
        if high == LAST_SEMITONE && low == 0 {
            return (argmax, Semitones { low, high });
        }
        threshold -= 0.1;
    }
}

/// For a center at most 200 Hz, reweights each frame's top candidates by
/// 1.05 + 0.1 · log2(200 Hz / center) per octave (mirrored above the high edge) and re-sorts.
/// Candidates past [`KEEP`] stay put if the best one is inside the register.
pub(super) fn bias_low_voices(m: &mut PitchMatrix, register: &Register) {
    const LOW_VOICE_HZ: f64 = 200.0;
    let center = register.center;
    if center > LOW_VOICE_HZ {
        return;
    }
    let o_up = (register.high_edge / BIN0_HZ).log2();
    let b_lo = bin_of_hz(register.low_edge);
    let b_up = bin_of_hz(register.high_edge);
    let base = (LOW_VOICE_HZ / center).log2() * 0.1 + 1.05;
    let PitchMatrix { pool, lists } = m;
    for l in lists.iter_mut() {
        let Some(&first) = l.first() else { continue };
        let b0 = pool[first].bin;
        let tail = if b_lo < b0 && b0 < b_up && l.len() > KEEP { l.split_off(KEEP) } else { Vec::new() };
        for &id in l.iter() {
            let c = &mut pool[id];
            let o = c.bin as f64 / BINS_PER_OCTAVE;
            let o = if o > o_up { 2.0 * o_up - o } else { o };
            c.height = c.quality * base.powf(o);
        }
        sort_by_height(pool, l);
        l.extend(tail);
    }
}

/// Weight falloff per bin of distance from the register center (1/120: zero two octaves away).
const RESCUE_FALLOFF: f64 = 1.0 / BAND_BINS as f64;

/// Keeps [`KEEP`] candidates per frame. A frame whose kept candidates all lie outside the core band
/// gets its best in-band candidate in the last slot, rescored and weighted by closeness to the
/// center.
pub(super) fn rescue_register(m: &mut PitchMatrix, register: &Register, block: &Block) {
    let (b_lo, b_hi) = (bin_of_hz(register.core_low), bin_of_hz(register.core_high));
    let b_center = bin_of_hz(register.center);
    let PitchMatrix { pool, lists } = m;
    let in_band = |c: &PitchCandidate| b_lo < c.bin && c.bin < b_hi;
    for (f, l) in lists.iter_mut().enumerate() {
        if l.is_empty() {
            continue;
        }
        let k = l.len().min(KEEP);
        if !l[..k].iter().any(|&id| in_band(&pool[id])) && KEEP < l.len() {
            let mut band: Vec<CandidateId> = l[k..].iter().copied().filter(|&id| in_band(&pool[id])).collect();
            if !band.is_empty() {
                rescore(pool, &band, f as f64 * block.frame_step * block.sr, block, 1.0);
                for &id in &band {
                    let c = &mut pool[id];
                    let w = 1.0 - (c.bin - b_center).abs() as f64 * RESCUE_FALLOFF;
                    c.height *= w.max(0.0);
                }
                sort_by_height(pool, &mut band);
                l.insert(KEEP - 1, band[0]);
            }
        }
        l.truncate(KEEP);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;
    use std::f64::consts::TAU;

    #[test]
    fn row_peaks_are_the_tilted_maxima_of_the_lobes() {
        let tilt = octave_tilt();
        let row_with = |lobes: &[(usize, &[f64])]| {
            let mut row = [0.0; N_BINS];
            for &(start, values) in lobes {
                row[start..start + values.len()].copy_from_slice(values);
            }
            row
        };
        let peak = |bin: usize, value: f64| Lobe { bin, height: value * tilt[bin] };
        let top = N_BINS - 3;
        // The last lobe counts while it falls at the scan's end; a lobe into the top bin does not.
        let row =
            row_with(&[(10, &[1.0, 2.0, 5.0, 2.0, 1.0]), (50, &[0.5]), (100, &[1.0, 3.0, 1.0]), (top, &[1.0; 3])]);
        assert_eq!(row_peaks(&row), [peak(12, 5.0), peak(101, 3.0)]);
        // A last lobe still rising at its end does not count.
        let row = row_with(&[(10, &[1.0, 2.0, 5.0, 2.0, 1.0]), (100, &[1.0, 3.0])]);
        assert_eq!(row_peaks(&row), [peak(12, 5.0)]);
        assert!(row_peaks(&[0.0; N_BINS]).is_empty());
    }

    fn signal(rng: &mut XorShift64, n: usize) -> Vec<f64> {
        let f = 0.002 + 0.05 * (rng.signed() + 1.0);
        (0..n).map(|i| 0.7 * (i as f64 * f).sin() + 0.3 * rng.signed()).collect()
    }

    fn tone(n: usize, hz: f64, sr: f64) -> Vec<f64> {
        (0..n).map(|i| 0.5 * (TAU * hz * i as f64 / sr).sin()).collect()
    }

    #[test]
    fn pitch_rows_are_finite_and_quadratic_in_the_signal() {
        let mut rng = XorShift64::new(0x1234_5678_9abc_def1);
        for case in 0..24 {
            let n = [3000usize, 20_000, 60_000, 441_000][case % 4];
            let x = signal(&mut rng, n);
            let sr = [44100.0, 48000.0, 22050.0, 96000.0][case % 4];
            let mut centers: Vec<f64> = (0..6).map(|_| (rng.signed() + 1.0) * 0.5 * n as f64).collect();
            centers.extend([0.0, 1.0, n as f64 - 1.0, n as f64 - 300.5, n as f64 + 10.0]);
            let (rows, power) = pitch_rows(&x, &centers, sr);
            assert_eq!((rows.len(), power.len()), (centers.len() * N_BINS, centers.len()));
            assert!(
                rows.iter().all(|v| v.is_finite()) && power.iter().all(|&p| p.is_finite() && p >= 0.0),
                "case {case}"
            );
            // Autocorrelations: twice the signal, four times the rows and power.
            let twice: Vec<f64> = x.iter().map(|&v| 2.0 * v).collect();
            let (rows2, power2) = pitch_rows(&twice, &centers, sr);
            let scale = rows.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(rows.iter().zip(&rows2).all(|(&a, &b)| (4.0 * a - b).abs() <= 1e-5 * scale), "case {case}: rows");
            assert!(
                power.iter().zip(&power2).all(|(&a, &b)| (4.0 * a - b).abs() <= 1e-5 * b.max(1e-12)),
                "case {case}"
            );
        }
        let (rows, power) = pitch_rows(&vec![0.0; 5000], &[2500.0], 44100.0);
        assert!(rows.iter().chain(&power).all(|&v| v == 0.0), "silence");
    }

    #[test]
    fn pitch_rows_peak_at_the_pitch_of_a_tone() {
        let sr = 44100.0;
        for hz in [60.0, 110.0, 220.0, 440.0, 880.0, 1500.0] {
            let x = tone(44100, hz, sr);
            let (rows, _) = pitch_rows(&x, &[22050.0], sr);
            let b = index_of(bin_of_hz(hz));
            let (lo, hi) = (b.saturating_sub(30), (b + 30).min(N_BINS - 1));
            let best = (lo..=hi).max_by(|&i, &j| rows[i].total_cmp(&rows[j])).unwrap();
            assert!(best.abs_diff(b) <= 2, "{hz} Hz: the row peaks at bin {best}, not {b}");
        }
        let (_, power) = pitch_rows(&vec![0.3; 20000], &[10000.0], sr);
        assert!((power[0] - 0.09).abs() < 1e-4, "a constant's power: {}", power[0]);
    }

    /// A signal with a period of exactly `period` samples.
    fn periodic(n: usize, period: f64) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = TAU * i as f64 / period;
                0.6 * t.sin() + 0.3 * (2.0 * t + 0.4).sin() + 0.1 * (3.0 * t + 1.1).sin()
            })
            .collect()
    }

    #[test]
    fn amdf_score_is_best_at_the_true_period() {
        for (period, target) in [(100.0, 172.0), (400.0, 172.0), (37.0, 50.0), (172.0, 172.0), (900.0, 400.0)] {
            let x = periodic(30000, period);
            let score = |p: f64| amdf_score(&x, p, target, 4.0, 15000.0);
            let at = score(period).unwrap();
            assert!(at > 0.95 && at <= 1.0, "period {period}: {at}");
            for off in [0.7, 0.8, 1.25, 1.5] {
                let off_score = score(period * off).unwrap();
                assert!(off_score < at, "period {period}: {off_score} at {off} of it vs {at}");
            }
        }
        let x = periodic(5000, 100.0);
        assert_eq!(amdf_score(&x, 1.9, 172.0, 4.0, 100.0), Some(0.0));
        assert_eq!(amdf_score(&x, 100.0, 1.5, 4.0, 100.0), Some(0.0));
        assert_eq!(amdf_score(&vec![0.25; 5000], 100.0, 172.0, 4.0, 2500.0), None, "a flat window");
    }

    #[test]
    fn a_window_shorter_than_the_period_is_not_scored() {
        // 1000 samples hold less than one period of 2048: no lag fits in the resampled window.
        let x = periodic(1000, 300.0);
        assert_eq!(amdf_score(&x, 2048.0, 172.0, 2.0, 500.0), None);
        // The shortest lag the guards allow: a period of 2 samples at a target of 2.
        assert!(amdf_score(&periodic(100, 2.0), 2.0, 2.0, 4.0, 50.0).is_some_and(|q| q <= 1.0));
    }

    #[test]
    fn amdf_score_stays_finite_everywhere() {
        let mut rng = XorShift64::new(0x0fed_cba9_8765_4321);
        for case in 0..80 {
            let n = [500usize, 4000, 30_000, 200_000][case % 4];
            let x = signal(&mut rng, n);
            for _ in 0..12 {
                let p0 = 2.0 + (rng.signed() + 1.0) * 600.0;
                let target = [172.0, 2.0, 1.5, 50.0, 400.0][(rng.signed().abs() * 5.0) as usize % 5];
                let nper = 1.0 + (rng.signed() + 1.0) * 3.0;
                let pos = match (rng.signed().abs() * 4.0) as usize {
                    0 => 0.0,
                    1 => n as f64 - 1.0,
                    _ => (rng.signed() + 1.0) * 0.5 * n as f64,
                };
                let got = amdf_score(&x, p0, target, nper, pos);
                assert!(
                    got.is_none_or(|q| q.is_finite() && q <= 1.0),
                    "case {case}: period {p0} target {target} periods {nper} at {pos}: {got:?}"
                );
            }
        }
    }
}
