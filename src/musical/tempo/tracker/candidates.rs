//! Periodicity analysis of the onsets: a salience curve refined over comb-filter passes, per-block
//! period candidates (autocorrelation peaks), salience peaks as beat candidates, and up to four
//! BPM candidates. Everything is in curve samples; [`courses`](super::courses) converts to seconds.

use super::events::Onset;
use super::types::{BLOCK_S, BLOCKS_PER_SECOND, OnsetSpan, Peak};
use crate::dsp::{
    Autocorrelation, FirEdge, Passes, PoleEdge, autocorrelation, extrema, hann_table, hann_with_zero,
    raised_cosine_table, smooth_hann, smooth_one_pole,
};
use crate::error::{Error, Result};
use crate::musical::peaks::{local_maxima, normalize_peak, peak_position};
use crate::util::index::{get_signed, signed};
use crate::util::par;
use std::cmp::Ordering;

/// Sample rate of the onset and salience curves, in Hz.
pub(super) const RATE: f64 = 512.0;
/// Seconds per curve sample.
pub(super) const SECONDS_PER_SAMPLE: f64 = 1.0 / RATE;
/// The curves start this many seconds (`LEAD_SAMPLES` samples) before time 0.
const LEAD_S: f64 = 10.0;
/// Samples in the lead before time 0.
pub(super) const LEAD_SAMPLES: i64 = (LEAD_S * RATE) as i64;
/// Curve samples between two analysis blocks.
pub(super) const BLOCK_HOP_SAMPLES: f64 = BLOCK_S * RATE;
/// Analysis blocks per curve sample, exactly `5 / 512`.
const BLOCKS_PER_SAMPLE: f64 = BLOCKS_PER_SECOND / RATE;
/// The autocorrelation window of an analysis block, in curve samples.
const BLOCK_SIZE: usize = 4096;
/// The final pass also analyzes a window half as long.
const SHORT_BLOCK_SIZE: usize = 2048;
/// The longest tempo period considered, in seconds.
pub(super) const MAX_PERIOD_S: f64 = 2.4;
/// Bins of the lag histograms the tempo is read from.
pub(super) const LAG_HIST_BINS: usize = 512;
/// A lag histogram puts the longest period in this bin ([`lag_bins_per_s`]).
const LAG_HIST_MAX_PERIOD_BIN: f64 = 500.0;
/// Lag histograms are smoothed over this many seconds of lag.
pub(super) const LAG_HIST_SMOOTHING_S: f64 = 0.15;
/// Blocks with less autocorrelation energy than this have no period candidates.
const MIN_BLOCK_ENERGY: f64 = 1e-5;
/// Blocks whose autocorrelation peaks past the lag-0 lobe total less than this share of their
/// energy have no period candidates.
const MIN_PERIODIC_SHARE: f64 = 0.01;
/// Lag-histogram peak height above the preceding valley that makes the lags periodic.
const PERIODIC_PEAK_CONTRAST: f64 = 0.35;
/// Autocorrelation peaks of a block below this are not period candidates.
const PERIOD_PEAK_THRESHOLD: f64 = 0.0081;
/// The lag window spans this many lag bins up to the longest period.
const LAG_WINDOW_LEN: usize = 1000;
/// The lag window falls to zero over this last stretch of lags, in seconds.
const LAG_WINDOW_FALL_S: f64 = 0.8;
/// The lag floor the first run starts from, in seconds.
const INITIAL_LAG_FLOOR_S: f64 = 0.6;
/// Lags (seconds) near this are favored as the beat; shorter ones are tapered off.
const REFERENCE_LAG_S: f64 = 0.75;
/// Half-width of the onset pulse kernel, in curve samples (10 ms).
const PULSE_HALF_WIDTH: f64 = 0.010 * RATE;
/// Onset pulses are drawn into the onset curve at this fraction of their weight.
const PULSE_GAIN: f64 = 0.3;
/// Smoothing width of the onset curve, in curve samples (60 ms).
const ONSET_SMOOTHING: f64 = 0.060 * RATE;
/// Comb teeth widen with the lag: the kernel spans this fraction of it on each side.
const COMB_KERNEL_FRACTION: f64 = 0.12;
/// The longest comb tooth kernel, in curve samples.
const MAX_COMB_KERNEL: usize = 256;

/// A period candidate of one analysis block as the salience autocorrelation finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct LagPeak {
    pub(super) lag_samples: f64,
    pub(super) strength: f64,
}

/// A weighted point of the onset or salience curve: an onset pulse, or a salience peak that
/// becomes a beat candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pulse {
    /// The position, in curve samples (from the start of the lead).
    pub(super) time_samples: f64,
    pub(super) weight: f64,
}

/// The result of the periodicity analysis.
#[derive(Clone, Debug)]
pub(crate) struct Periodicity {
    /// The final salience curve.
    pub(super) salience: Vec<f64>,
    /// The smoothed onset curve.
    pub(super) onsets: Vec<f64>,
    /// The period candidates of each analysis block, strongest first.
    pub(super) block_periods: Vec<Vec<LagPeak>>,
    /// Beat candidates: the peaks of the salience curve.
    pub(super) salience_peaks: Vec<Pulse>,
    /// Up to four tempi (two per refinement run), in BPM.
    pub(super) bpm_candidates: Vec<f64>,
    pub(super) span: OnsetSpan,
}

fn by_strength_desc(a: &LagPeak, b: &LagPeak) -> Ordering {
    b.strength.total_cmp(&a.strength)
}

fn by_value_desc(a: &Peak, b: &Peak) -> Ordering {
    b.val.total_cmp(&a.val)
}

/// The positive local maxima of `x` (a sample at least its left and above its right neighbor),
/// refined, as beat candidates.
fn peaks_above_zero(x: &[f64]) -> Vec<Pulse> {
    x.windows(3)
        .enumerate()
        .filter(|(_, w)| w[1] > 0.0 && w[0] <= w[1] && w[2] < w[1])
        .map(|(i, _)| {
            let (time_samples, val) = peak_position(x, i + 1);
            Pulse { time_samples, weight: val }
        })
        .collect()
}

/// Weights over lag bins: a Hann rise up to the lag floor and a Hann fall over the last
/// [`LAG_WINDOW_FALL_S`] seconds before the longest period.
fn lag_window(lag_floor: f64, max_period: f64) -> Result<Vec<f64>> {
    // `as` saturates a negative or NaN count to 0.
    let bins = |s: f64| (((s / max_period) * LAG_WINDOW_LEN as f64) as usize).max(1);
    let (rise, fall) = (bins(lag_floor), bins(LAG_WINDOW_FALL_S));
    if rise > LAG_WINDOW_LEN || fall > LAG_WINDOW_LEN {
        return Err(Error::invariant(format!("tempo: comb lag window out of range ({rise}, {fall})")));
    }
    let mut w = vec![1.0; LAG_WINDOW_LEN];
    w[..rise].copy_from_slice(&hann_with_zero(2 * rise)[..rise]);
    w[LAG_WINDOW_LEN - fall..].copy_from_slice(&hann_with_zero(2 * fall)[fall..2 * fall]);
    Ok(w)
}

/// The weights of the comb's nine teeth (index 1..=9, lags -4..=4): a squared Hann window with the
/// center tooth removed.
fn comb_weights() -> Vec<f64> {
    let mut comb = hann_with_zero(10);
    for (k, w) in comb.iter_mut().enumerate() {
        *w = if k == 5 { 0.0 } else { *w * *w };
    }
    comb
}

/// The analysis block nearest to curve sample `t`, clamped to the blocks there are.
fn block_index(t: f64, n_blocks: usize) -> Option<usize> {
    let blk = ((t - LEAD_SAMPLES as f64) * BLOCKS_PER_SAMPLE).round().max(0.0) as usize;
    Some(blk.min(n_blocks.checked_sub(1)?))
}

struct Combs<'a> {
    block_periods: &'a [Vec<LagPeak>],
    window: &'a [f64],
    /// Lag (curve samples) to lag-window bin.
    window_scale: f64,
    comb: &'a [f64],
}

impl Combs<'_> {
    /// Draws a comb into `salience` for every pulse and period candidate of its block: nine teeth
    /// one lag apart around the pulse, weighted by the pulse, the candidate's strength and the lag
    /// window.
    fn add(&self, salience: &mut [f64], pulses: &[Pulse]) {
        let n = salience.len() as f64;
        // The kernels by length, made as they are first needed.
        let mut kernels: Vec<Option<Vec<f64>>> = vec![None; MAX_COMB_KERNEL + 1];
        for g in pulses {
            let Some(blk) = block_index(g.time_samples, self.block_periods.len()) else { continue };
            for c in &self.block_periods[blk] {
                let lag = c.lag_samples;
                let ks = ((lag * COMB_KERNEL_FRACTION) as usize * 2).clamp(2, MAX_COMB_KERNEL);
                let kernel = kernels[ks].get_or_insert_with(|| hann_with_zero(ks));
                let wv = self.window.get((self.window_scale * lag).round() as usize).copied().unwrap_or(0.0);
                let weight = g.weight * c.strength * wv;
                // Teeth at lags -4..=4 around the pulse.
                for (k, &ck) in self.comb[1..10].iter().enumerate() {
                    let pos = g.time_samples + (k as f64 - 4.0) * lag;
                    if (0.0..n).contains(&pos) {
                        spread_kernel(salience, pos, weight * ck, kernel);
                    }
                }
            }
        }
    }
}

/// `x^4` keeping the sign of `x`.
fn signed_pow4(x: f64) -> f64 {
    x.powf(4.0).copysign(x)
}

/// How a salience pass analyzes its blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassKind {
    /// One long window, the autocorrelation sharpened by a signed fourth power.
    Refining,
    /// The last pass: a long and a short window, the autocorrelation unshaped.
    Final,
}

struct BlockScan<'a> {
    salience: &'a [f64],
    pass: PassKind,
    max_lag: f64,
    long_window: &'a [f64],
    short_window: &'a [f64],
}

impl BlockScan<'_> {
    /// The period candidates of block `blk`, strongest first: the peaks of the windowed salience
    /// autocorrelation past its lag-0 lobe, if the block has enough periodic energy.
    fn periods(&self, blk: usize, acf: &mut Autocorrelation) -> Result<Vec<LagPeak>> {
        let Some(summed) = self.periodic_autocorrelation(blk, acf)? else { return Ok(Vec::new()) };
        let shaped = match self.pass {
            PassKind::Refining => normalize_peak(&summed.iter().map(|&v| signed_pow4(v)).collect::<Vec<_>>()),
            PassKind::Final => summed,
        };
        let mut found: Vec<LagPeak> = shaped
            .windows(3)
            .enumerate()
            .filter(|(_, w)| w[1] > PERIOD_PEAK_THRESHOLD && w[1] >= w[0] && w[1] > w[2])
            .map(|(j, _)| {
                let (lag, val) = peak_position(&shaped, j + 1);
                LagPeak { lag_samples: lag, strength: val }
            })
            .filter(|c| c.lag_samples <= self.max_lag)
            .collect();
        found.sort_by(by_strength_desc);
        Ok(found)
    }

    /// The autocorrelation of block `blk`'s windowed salience past its lag-0 lobe, summed over the
    /// pass's windows; `None` when the block has too little energy, or too little of it periodic.
    fn periodic_autocorrelation(&self, blk: usize, acf: &mut Autocorrelation) -> Result<Option<Vec<f64>>> {
        let center = (blk as f64 * BLOCK_HOP_SAMPLES).round() as i64;
        let sizes: &[usize] = match self.pass {
            PassKind::Refining => &[BLOCK_SIZE],
            PassKind::Final => &[BLOCK_SIZE, SHORT_BLOCK_SIZE],
        };
        let mut acc = vec![0.0; BLOCK_SIZE];
        let (mut energy, mut r0_sum, mut peak_sum) = (0.0, 0.0, 0.0);
        for &size in sizes {
            let first = center + LEAD_SAMPLES - signed(size / 2);
            let win = if size == BLOCK_SIZE { self.long_window } else { self.short_window };
            let Some(segment) = usize::try_from(first).ok().and_then(|f| self.salience.get(f..f + size)) else {
                return Err(Error::invariant(format!("tempo: block {blk} outside the salience curve")));
            };
            let x: Vec<f64> = segment.iter().zip(win).map(|(s, w)| s * w).collect();
            // Energy accumulates over both window sizes, so the short window is normalized by the
            // energy of both: it refines the long one's autocorrelation at its share, not equally.
            energy += x.iter().map(|v| v * v).sum::<f64>();
            let mut r = acf.compute(&x)[..size].to_vec();
            r0_sum += r[0];
            // Zero the lag-0 lobe: every lag while the autocorrelation keeps falling.
            let lobe = r.windows(2).take_while(|w| w[1] < w[0]).count();
            r[..lobe].fill(0.0);
            let peak = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if energy > 0.0 {
                let s = 1.0 / energy;
                for v in &mut r {
                    *v *= s;
                }
            }
            for (a, v) in acc.iter_mut().zip(&r) {
                *a += v;
            }
            peak_sum += peak;
        }
        if r0_sum < MIN_BLOCK_ENERGY || peak_sum < r0_sum * MIN_PERIODIC_SHARE {
            return Ok(None);
        }
        Ok(Some(acc))
    }
}

fn block_candidates(salience: &[f64], n_blocks: usize, pass: PassKind, max_lag: f64) -> Result<Vec<Vec<LagPeak>>> {
    let long_window = hann_table(BLOCK_SIZE);
    let short_window = hann_table(SHORT_BLOCK_SIZE);
    let scan = BlockScan { salience, pass, max_lag, long_window: &long_window, short_window: &short_window };
    par::map_with(n_blocks, || Autocorrelation::new(BLOCK_SIZE), |acf, blk| scan.periods(blk, acf))
        .into_iter()
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    /// Passes 0 to 2: finds the lag floor and the first tempo candidates.
    LagFloor,
    /// Passes 0 to 4: the final salience curve, block periods and beat candidates.
    Final,
}

/// The lag histograms' bins per second of lag, for a longest period of `max_period` seconds.
pub(super) fn lag_bins_per_s(max_period: f64) -> f64 {
    LAG_HIST_MAX_PERIOD_BIN / max_period
}

/// A histogram over lags (`bins_per_s` bins per second) of all block periods, weighted by strength
/// to the fourth power.
fn lag_histogram(block_periods: &[Vec<LagPeak>], bins_per_s: f64) -> Vec<f64> {
    let mut h = vec![0.0; LAG_HIST_BINS];
    for c in block_periods.iter().flatten() {
        let lag_s = c.lag_samples * SECONDS_PER_SAMPLE;
        if let Some(slot) = h.get_mut((bins_per_s * lag_s).round() as usize) {
            *slot += c.strength.powf(4.0);
        }
    }
    h
}

/// Whether the lag histogram repeats itself: an autocorrelation peak below the lag floor stands out
/// from the valley before it.
fn is_periodic(h: &[f64], lag_floor: f64, bins_per_s: f64) -> bool {
    let smooth = smooth_one_pole(&smooth_hann(h, 10.0, FirEdge::Zero), 5.0, PoleEdge::Zero, Passes::ForwardBackward);
    let r = normalize_peak(&autocorrelation(&smooth, LAG_HIST_BINS)[..LAG_HIST_BINS]);
    let ext = extrema(&r);
    for &[valley, peak] in ext.as_chunks::<2>().0 {
        if lag_floor < peak.position / bins_per_s {
            return false;
        }
        if peak.value - valley.value >= PERIODIC_PEAK_CONTRAST {
            return true;
        }
    }
    false
}

#[derive(Debug, Default)]
struct BpmCandidates(Vec<f64>);

impl BpmCandidates {
    /// Adds `bpm` unless a candidate within 10 % of it is already there.
    fn offer(&mut self, bpm: f64) {
        let close = |&c: &f64| {
            let q = bpm / c;
            q > 0.9 && q < 1.1
        };
        if !self.0.iter().any(close) {
            self.0.push(bpm);
        }
    }
}

/// What a run reads off the lag histogram of its final block periods.
struct TempoPeaks {
    /// The lag floor for the next run (only the lag-floor run moves it).
    lag_floor: f64,
    /// The two strongest tempi, in BPM, strongest first.
    tempi: Vec<f64>,
}

/// The strongest tempi of the lag histogram, favoring lags near [`REFERENCE_LAG_S`], and (in the
/// lag-floor run) the new floor: the strongest lag, if above the current floor and not periodic.
fn tempo_peaks(block_periods: &[Vec<LagPeak>], max_period: f64, lag_floor: f64, run: Run) -> TempoPeaks {
    let bins_per_s = lag_bins_per_s(max_period);
    let h = lag_histogram(block_periods, bins_per_s);
    let periodic = run == Run::LagFloor && is_periodic(&h, lag_floor, bins_per_s);
    let lag_of = |p: &Peak| p.pos / bins_per_s;
    let h = smooth_hann(&h, bins_per_s * LAG_HIST_SMOOTHING_S, FirEdge::Zero);
    let mut peaks: Vec<Peak> = local_maxima(&h).into_iter().map(|(pos, val)| Peak { pos, val }).collect();
    let lut = raised_cosine_table();
    for p in &mut peaks {
        let lag = lag_of(p);
        if lag < REFERENCE_LAG_S {
            // The rising half of the raised-cosine table.
            let k = (lag / REFERENCE_LAG_S * (lut.len() / 2) as f64).round() as usize;
            p.val *= lut[k];
        }
    }
    let mut lag_floor = lag_floor;
    if run == Run::LagFloor && !peaks.is_empty() {
        peaks.sort_by(by_value_desc);
        let lag = peaks[0].pos.round() / bins_per_s;
        if lag_floor < lag && !periodic {
            lag_floor = lag;
        }
    }
    for p in &mut peaks {
        let r = lag_of(p) / REFERENCE_LAG_S;
        p.val *= if r <= 1.0 { r } else { 1.0 / r };
    }
    peaks.sort_by(by_value_desc);
    let tempi = peaks.iter().take(2).map(|p| 60.0 / lag_of(p)).collect();
    TempoPeaks { lag_floor, tempi }
}

/// Draws a pulse into `onset_curve` for every onset and returns the pulses.
fn onset_pulses(onsets: &[Onset], onset_curve: &mut [f64], pulse_kernel: &[f64]) -> Vec<Pulse> {
    onsets
        .iter()
        .map(|e| {
            let t = (e.time + LEAD_S) * RATE;
            spread_kernel(onset_curve, t, e.weight * PULSE_GAIN, pulse_kernel);
            Pulse { time_samples: t, weight: e.weight }
        })
        .collect()
}

/// Scales each pulse's weight by `weights` at its sample.
fn reweight_pulses(pulses: &mut [Pulse], weights: &[f64]) -> Result<()> {
    for g in pulses.iter_mut() {
        let p = usize::try_from(g.time_samples as i64).ok().and_then(|i| weights.get(i)).ok_or_else(|| {
            Error::invariant(format!("tempo: pulse at {} outside the salience curve", g.time_samples))
        })?;
        g.weight *= *p;
    }
    Ok(())
}

struct PassOutput {
    /// Clipped at zero.
    salience: Vec<f64>,
    block_periods: Vec<Vec<LagPeak>>,
}

struct FinalOutput {
    last_pass: PassOutput,
    /// The smoothed onset curve.
    onsets: Vec<f64>,
    salience_peaks: Vec<Pulse>,
    tempo: TempoPeaks,
}

struct SaliencePasses<'a> {
    onsets: &'a [Onset],
    max_period: f64,
    n_samples: usize,
    n_blocks: usize,
    max_lag: f64,
    window_scale: f64,
    comb: Vec<f64>,
    pulse_kernel: Vec<f64>,
}

impl SaliencePasses<'_> {
    fn onset_curve(&self) -> (Vec<f64>, Vec<Pulse>) {
        let mut curve = vec![0.0; self.n_samples];
        let pulses = onset_pulses(self.onsets, &mut curve, &self.pulse_kernel);
        (curve, pulses)
    }

    fn pass(&self, mut salience: Vec<f64>, kind: PassKind) -> Result<PassOutput> {
        for v in &mut salience {
            *v = v.max(0.0);
        }
        let block_periods = block_candidates(&salience, self.n_blocks, kind, self.max_lag)?;
        Ok(PassOutput { salience, block_periods })
    }

    /// Combs through the previous pass's block periods from `pulses`, peak-normalized.
    fn comb_salience(&self, window: &[f64], previous: &PassOutput, pulses: &[Pulse]) -> Vec<f64> {
        let combs =
            Combs { block_periods: &previous.block_periods, window, window_scale: self.window_scale, comb: &self.comb };
        let mut drawn = vec![0.0; self.n_samples];
        combs.add(&mut drawn, pulses);
        normalize_peak(&drawn)
    }

    /// Passes 0 to 2, which both runs make: the onset curve; combs from the onset pulses; and combs
    /// from the pulses reweighted by that salience, less their trend.
    fn first_passes(&self, window: &[f64], onset_curve: &[f64], pulses: &mut [Pulse]) -> Result<PassOutput> {
        let onset_pass = self.pass(onset_curve.to_vec(), PassKind::Refining)?;
        let pulse_pass = self.pass(self.comb_salience(window, &onset_pass, pulses), PassKind::Refining)?;
        let mut weights = normalize_peak(&pulse_pass.salience);
        for v in &mut weights {
            *v += 1.0;
        }
        reweight_pulses(pulses, &weights)?;
        self.pass(detrended(&self.comb_salience(window, &pulse_pass, pulses)), PassKind::Refining)
    }

    /// The lag-floor run, with the lag window from `lag_floor`: passes 0 to 2, giving the lag floor
    /// and tempi.
    fn lag_floor_run(&self, lag_floor: f64) -> Result<TempoPeaks> {
        let window = lag_window(lag_floor, self.max_period)?;
        let (onset_curve, mut pulses) = self.onset_curve();
        let last_pass = self.first_passes(&window, &onset_curve, &mut pulses)?;
        Ok(tempo_peaks(&last_pass.block_periods, self.max_period, lag_floor, Run::LagFloor))
    }

    /// The final run, with the lag window from `lag_floor`: passes 0 to 2, then passes 3 and 4 of
    /// combs from the previous salience's peaks, the last one final.
    fn final_run(&self, lag_floor: f64) -> Result<FinalOutput> {
        let window = lag_window(lag_floor, self.max_period)?;
        let (onset_curve, mut pulses) = self.onset_curve();
        let mut last_pass = self.first_passes(&window, &onset_curve, &mut pulses)?;
        for kind in [PassKind::Refining, PassKind::Final] {
            let peaks = peaks_above_zero(&last_pass.salience);
            last_pass = self.pass(detrended(&self.comb_salience(&window, &last_pass, &peaks)), kind)?;
        }
        let tempo = tempo_peaks(&last_pass.block_periods, self.max_period, lag_floor, Run::Final);
        let onsets = normalize_peak(&smooth_hann(&onset_curve, ONSET_SMOOTHING, FirEdge::Zero));
        let salience_peaks = peaks_above_zero(&last_pass.salience);
        Ok(FinalOutput { last_pass, onsets, salience_peaks, tempo })
    }
}

/// `salience` less its slow trend, a one-pole smoothing over one block hop.
fn detrended(salience: &[f64]) -> Vec<f64> {
    let trend = smooth_one_pole(salience, BLOCK_HOP_SAMPLES, PoleEdge::Hold, Passes::ForwardBackward);
    salience.iter().zip(&trend).map(|(a, b)| a - b).collect()
}

/// Analyzes the periodicity of `onsets` over `duration_s` seconds, with longest period
/// [`MAX_PERIOD_S`]. `None` with fewer than two onsets.
pub(crate) fn analyze_periodicity(onsets: &[Onset], duration_s: f64) -> Result<Option<Periodicity>> {
    if onsets.len() < 2 {
        return Ok(None);
    }
    let n_samples = ((duration_s + 2.0 * LEAD_S) * RATE) as i64;
    let n_blocks = ((n_samples - 2 * LEAD_SAMPLES) as f64 / BLOCK_HOP_SAMPLES) as i64;
    let (Ok(n_samples), Ok(n_blocks)) = (usize::try_from(n_samples), usize::try_from(n_blocks)) else {
        return Err(Error::invariant(format!("tempo: negative analysis size (duration {duration_s} s)")));
    };
    let first_onset = onsets.iter().map(|e| e.time).fold(f64::INFINITY, f64::min);
    let last_onset = onsets.iter().map(|e| e.time).fold(f64::NEG_INFINITY, f64::max);
    let max_lag = MAX_PERIOD_S * RATE;
    let passes = SaliencePasses {
        onsets,
        max_period: MAX_PERIOD_S,
        n_samples,
        n_blocks,
        max_lag,
        window_scale: LAG_WINDOW_LEN as f64 / max_lag,
        comb: comb_weights(),
        pulse_kernel: hann_with_zero(2 * PULSE_HALF_WIDTH.round() as usize),
    };
    let mut bpm = BpmCandidates::default();
    let first = passes.lag_floor_run(INITIAL_LAG_FLOOR_S)?;
    first.tempi.iter().for_each(|&b| bpm.offer(b));
    let last = passes.final_run(first.lag_floor)?;
    last.tempo.tempi.iter().for_each(|&b| bpm.offer(b));
    Ok(Some(Periodicity {
        salience: last.last_pass.salience,
        onsets: last.onsets,
        block_periods: last.last_pass.block_periods,
        salience_peaks: last.salience_peaks,
        bpm_candidates: bpm.0,
        span: OnsetSpan { first_onset, last_onset, duration: duration_s },
    }))
}

/// Adds `kernel` (odd length), centered on `position` and scaled by `amplitude`, onto `values`:
/// value `i` gets the kernel linearly interpolated at `i - position + (len - 1) / 2`, zero outside.
fn spread_kernel(values: &mut [f64], position: f64, amplitude: f64, kernel: &[f64]) {
    let half = signed(kernel.len() / 2);
    let tap = |k: i64| get_signed(kernel, k).copied().unwrap_or(0.0);
    // The position truncates toward zero; value `ip - half + k` gets tap `k` moved towards `k - 1`
    // by the fraction.
    let ip = position as i64;
    let frac = ip as f64 - position + 1.0;
    for k in 0..=signed(kernel.len()) {
        let Some(v) = usize::try_from(ip - half + k).ok().and_then(|i| values.get_mut(i)) else { continue };
        let (a, b) = (tap(k - 1), tap(k));
        *v += (a + (b - a) * frac) * amplitude;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::XorShift64;

    fn lerp(kernel: &[f64], u: f64) -> f64 {
        if u < 0.0 || u > (kernel.len() - 1) as f64 {
            return 0.0;
        }
        let k = (u as usize).min(kernel.len() - 2);
        let t = u - k as f64;
        kernel[k] * (1.0 - t) + kernel[k + 1] * t
    }

    #[test]
    fn spread_kernel_adds_the_interpolated_kernel_at_the_position() {
        let mut g = XorShift64::new(0x5eed_000a);
        for _ in 0..300 {
            let n = g.int(40, 120) as usize;
            let values = g.normals(n);
            let kernel = hann_with_zero(2 * g.int(1, 12) as usize);
            let half = (kernel.len() - 1) / 2;
            let position = if g.int(0, 3) == 0 {
                g.int(half as i64 + 1, (n - half - 1) as i64) as f64
            } else {
                g.uniform(0.0, (n - half - 1) as f64)
            };
            let amp = g.uniform(-2.0, 2.0);
            let mut out = values.clone();
            spread_kernel(&mut out, position, amp, &kernel);
            let added: Vec<f64> = out.iter().zip(&values).map(|(&o, &v)| o - v).collect();
            let what = format!("n {n} position {position} taps {}", kernel.len());
            for (i, &a) in added.iter().enumerate() {
                let want = amp * lerp(&kernel, i as f64 - position + half as f64);
                assert!((a - want).abs() <= 1e-5, "{what}: value {i} gets {a}, want {want}");
            }
            if position >= half as f64 {
                let area = amp * kernel.iter().sum::<f64>();
                assert!((added.iter().sum::<f64>() - area).abs() <= 1e-4, "{what}: area");
            }
        }
        let kernel = [0.0, 1.0, 2.0, 3.0, 4.0];
        let spread = |position: f64| {
            let mut values = [0.0; 6];
            spread_kernel(&mut values, position, 1.0, &kernel);
            values
        };
        assert_eq!(spread(2.0), [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]);
        assert_eq!(spread(2.5), [0.0, 0.5, 1.5, 2.5, 3.5, 2.0]);
        assert_eq!(spread(6.0), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(spread(7.0), [0.0; 6]);
        assert_eq!(spread(8.0), [0.0; 6]);
        let mut v = vec![1.0; 10];
        spread_kernel(&mut v, 5.0, 1.0, &[1.0]);
        spread_kernel(&mut [], 5.0, 1.0, &[0.0, 1.0, 0.0]);
        assert_eq!(v, [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0]);
    }

    fn blocks(n: usize, candidates: &[(f64, f64)]) -> Vec<Vec<LagPeak>> {
        let block = candidates.iter().map(|&(lag_s, strength)| LagPeak { lag_samples: lag_s * RATE, strength });
        vec![block.collect(); n]
    }

    #[test]
    fn the_lag_window_rises_to_the_lag_floor_and_falls_before_the_longest_period() {
        let w = lag_window(0.6, 2.0).unwrap();
        assert_eq!(w.len(), LAG_WINDOW_LEN);
        assert_eq!(w[0], 0.0);
        assert!(w[..300].windows(2).all(|p| p[0] < p[1]) && w[299] < 1.0);
        assert!(w[300..600].iter().all(|&v| v == 1.0));
        assert!(w[600..].windows(2).all(|p| p[0] > p[1]) && w[999] > 0.0);
        assert!(lag_window(2.5, 2.0).is_err());
    }

    #[test]
    fn a_histogram_of_evenly_spaced_lags_is_periodic_below_the_lag_floor() {
        let bins_per_s = lag_bins_per_s(2.0);
        let even =
            lag_histogram(&blocks(50, &[(0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (1.0, 1.0), (1.25, 1.0)]), bins_per_s);
        assert!(is_periodic(&even, 0.6, bins_per_s));
        assert!(is_periodic(&even, 0.3, bins_per_s));
        assert!(!is_periodic(&even, 0.1, bins_per_s));
        for lags in [&[(0.5, 1.0)][..], &[(0.5, 1.0), (0.6, 1.0)]] {
            assert!(!is_periodic(&lag_histogram(&blocks(50, lags), bins_per_s), 1.9, bins_per_s));
        }
    }

    #[test]
    fn tempo_peaks_favor_lags_near_the_reference_and_only_the_lag_floor_run_moves_the_floor() {
        let one = blocks(50, &[(0.5, 1.0)]);
        let floor_run = tempo_peaks(&one, 2.0, 0.3, Run::LagFloor);
        assert_eq!((floor_run.lag_floor, floor_run.tempi.clone()), (0.5, vec![120.0]));
        let final_run = tempo_peaks(&one, 2.0, 0.3, Run::Final);
        assert_eq!((final_run.lag_floor, final_run.tempi), (0.3, vec![120.0]));
        let two = tempo_peaks(&blocks(50, &[(0.375, 1.0), (0.75, 1.0)]), 2.0, 0.3, Run::Final);
        assert_eq!(two.tempi.len(), 2);
        assert!((two.tempi[0] - 80.0).abs() < 0.5 && (two.tempi[1] - 160.0).abs() < 1.0, "{:?}", two.tempi);
        let even = blocks(50, &[(0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (1.0, 1.0), (1.25, 1.0), (1.5, 1.0)]);
        assert_eq!(tempo_peaks(&even, 2.0, 0.3, Run::LagFloor).lag_floor, 0.3);
        assert!(tempo_peaks(&[], 2.0, 0.3, Run::LagFloor).tempi.is_empty());
    }

    fn pulse_train() -> Vec<f64> {
        let mut salience = vec![0.0; ((20.0 + 2.0 * LEAD_S) * RATE) as usize];
        let kernel = hann_with_zero(20);
        for k in 0..salience.len() / 256 {
            spread_kernel(&mut salience, (256 * k) as f64, 1.0, &kernel);
        }
        salience
    }

    #[test]
    fn a_block_of_a_pulse_train_has_its_period_and_multiples_strongest_first() {
        let salience = pulse_train();
        let (long_window, short_window) = (hann_table(BLOCK_SIZE), hann_table(SHORT_BLOCK_SIZE));
        let mut acf = Autocorrelation::new(BLOCK_SIZE);
        for pass in [PassKind::Refining, PassKind::Final] {
            let scan = BlockScan {
                salience: &salience,
                pass,
                max_lag: 1100.0,
                long_window: &long_window,
                short_window: &short_window,
            };
            let found = scan.periods(10, &mut acf).unwrap();
            let lags: Vec<f64> = found.iter().map(|c| c.lag_samples).collect();
            assert_eq!(lags.len(), 4, "{lags:?}");
            for (k, lag) in lags.iter().enumerate() {
                assert!((lag - 256.0 * (k + 1) as f64).abs() < 0.1, "{lags:?}");
            }
            assert!(found.windows(2).all(|w| w[0].strength > w[1].strength));
            assert_eq!(found[0].strength == 1.0, pass == PassKind::Refining);
        }
    }

    #[test]
    fn a_block_without_periodic_energy_has_no_periods_and_one_outside_the_curve_fails() {
        let n = ((20.0 + 2.0 * LEAD_S) * RATE) as usize;
        let (long_window, short_window) = (hann_table(BLOCK_SIZE), hann_table(SHORT_BLOCK_SIZE));
        let mut acf = Autocorrelation::new(BLOCK_SIZE);
        let scan = |salience| BlockScan {
            salience,
            pass: PassKind::Refining,
            max_lag: 1100.0,
            long_window: &long_window,
            short_window: &short_window,
        };
        let (silence, constant, pulses) = (vec![0.0; n], vec![1.0; n], pulse_train());
        assert_eq!(scan(&silence).periods(10, &mut acf).unwrap(), []);
        assert_eq!(scan(&constant).periods(10, &mut acf).unwrap(), []);
        assert!(scan(&pulses).periods(200, &mut acf).is_err());
    }
}
