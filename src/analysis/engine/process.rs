//! The analysis of one block: levels, pitch candidates and register, onsets in two bands,
//! voiced, energy, silent and sibilant segments, period tracking, and onset refinement.

use super::envelope::{LevelPeaks, amplitude_envelope, level_peaks, smoothed_rms};
use super::onsets::{
    BandOnsets, Breakpoint, FeatureWindows, HIGH_BAND_FLOOR, LOW_BAND_FLOOR, ONSET_HALF_LIFE, OnsetFunction,
    PiecewiseShelf, band_split, breakpoints, merge_bands, onset_candidates, onset_function, piecewise_shelf,
    set_energy_features, spectral_median, strength_gate, strong_attacks,
};
use super::period::{Stability, TrackedPeriods, smooth_period, stability, stable_quality, track_periods};
use super::pitch_matrix::{PitchMatrix, Register, bias_low_voices, estimate_register, pitch_matrix, rescue_register};
use super::refinement::{
    BlockSegments, MATCH_WINDOW, P95_SHARE, RefinementInput, min_match_strength, refine_separations,
};
use super::result::{GridCurves, Separation};
use super::segments::{
    Hysteresis, Segment, SeparationMatch, SibilantRegions, VoicedSegmentation, energy_segments, sibilant_regions,
    silences, voiced_segments, with_pitch_changes,
};
use super::sep_store::{SepId, SepStore, cloned};
use super::tracking::{ChainLinks, FirstTrack, Tiling, filter_by_register, first_track, tile_segments};
use crate::dsp::{
    FirEdge, GRID_RATE, Passes, PoleEdge, grid_point_at_or_before, point_at_or_before_sample, smooth_cos,
    smooth_one_pole,
};
use crate::util::index::clamp_to_len;

#[cfg(test)]
use super::oracle::{tap, tap_mask};
/// Outside tests the oracle's taps do nothing.
#[cfg(not(test))]
fn tap(_name: &'static str, _curve: &mut [f64]) {}
#[cfg(not(test))]
fn tap_mask(_name: &'static str, _mask: &mut [bool]) {}

/// Pitch frames are about 23 ms apart.
const FRAME_STEP_S: f64 = 0.023;
/// A separation starts at least this long before its attack.
const ATTACK_BACKOFF_S: f64 = 0.0025;

/// The time constant (grid points) of the RMS the level and the loud frames are read from...
const RMS_SMOOTHING: f64 = 10.0;
/// ...and of its further smoothing, whose peaks give the block's typical level.
const LEVEL_SMOOTHING: f64 = 60.0;
/// The typical level is at least this (the block is normalized to a peak of 1).
const MIN_LEVEL: f64 = 0.001;
/// Frames louder than this share of the level are searched for pitch candidates.
const LOUD_FRAME_SHARE: f64 = 0.02;
/// The band energy is silent below this share of the level, for at least [`MIN_SILENCE_S`].
const SILENCE_SHARE: f64 = 0.02;
const MIN_SILENCE_S: f64 = 0.025;
/// Points above this share of the level set the typical proportion of the bands.
const BAND_RATIO_SHARE: f64 = 0.2;
/// The band envelopes are floored at this before their log ratio is taken.
const BAND_SHARE_FLOOR: f64 = 1e-4;
/// The time constant (grid points) of the high-band share's smoothing.
const BAND_SHARE_SMOOTHING: f64 = 2.0;
/// The shelf, below the first track's pitch, of the onset curves...
const ONSET_SHELF: PiecewiseShelf = PiecewiseShelf { fade_s: 0.02, gain_db: -30.0, q: 0.8, floor: None };
/// ...and of the band envelopes the energy features are measured on.
const ENVELOPE_SHELF: PiecewiseShelf = PiecewiseShelf { floor: Some(1e-4), ..ONSET_SHELF };
/// An onset needs a positive run of its detrended curve longer than this (seconds).
const MIN_ONSET_RUN_S: f64 = 0.007;
const FEATURE_WINDOWS: FeatureWindows = FeatureWindows { max_s: 0.03, mean_s: 0.01 };
/// Strong onsets (bounding period and envelope smoothing) exceed this and [`P95_SHARE`] of p95.
const MIN_STRONG_STRENGTH: f64 = 1.0;
const SIBILANT_REGIONS: SibilantRegions = SibilantRegions { t_stable: 10.0, t_share: 5.0, min_area: 0.5, min_s: 0.015 };

/// One analysis block: normalized samples, its grid ([`GRID_RATE`] points/s) and pitch frames.
#[derive(Clone, Copy, Debug)]
pub(super) struct Block<'a> {
    pub(super) samples: &'a [f64],
    pub(super) sr: f64,
    /// Grid points of the frame curves.
    pub(super) n_points: usize,
    /// Seconds between pitch frames.
    pub(super) frame_step: f64,
    pub(super) n_frames: usize,
}

impl<'a> Block<'a> {
    fn new(samples: &'a [f64], sr: f64) -> Self {
        let frame_step = frame_step(sr);
        Block {
            samples,
            sr,
            n_points: point_at_or_before_sample(samples.len(), sr).max(1) + 1,
            frame_step,
            n_frames: (samples.len() / (frame_step * sr).round() as usize).max(1),
        }
    }

    fn dur(&self) -> f64 {
        self.samples.len() as f64 / self.sr
    }
}

/// One block's grid curves, cents and separations (times relative to the block start).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct BlockResult {
    pub(super) curves: GridCurves,
    /// The smoothed period in cents.
    pub(super) cents: Vec<f64>,
    pub(super) separations: Vec<Separation>,
    /// The onsets as they were before refinement.
    pub(super) unrefined_onsets: Vec<Separation>,
}

/// The power-of-two number of samples nearest to 23 ms (ties go up), in seconds.
fn frame_step(sr: f64) -> f64 {
    let samples = (sr * FRAME_STEP_S) as usize;
    let above = samples.max(2).next_power_of_two();
    let below = above / 2;
    (if below.abs_diff(samples) < above.abs_diff(samples) { below } else { above }) as f64 / sr
}

/// The high band's share of the energy on a log scale (0 where the bands are in their typical
/// proportion), smoothed, and that typical proportion.
fn high_band_share(energy: &[f64], env_high: &[f64], level: f64) -> (Vec<f64>, f64) {
    let threshold = level * BAND_RATIO_SHARE;
    let (mut s_total, mut s_high) = (0.0f64, 0.0f64);
    for (&e, &h) in energy.iter().zip(env_high) {
        if e > threshold {
            s_total += e;
            s_high += h;
        }
    }
    let band_ratio = if s_high > 0.0 && s_total > 0.0 { s_total / s_high } else { 1.0 };
    let inv_log = 1.0 / band_ratio.ln();
    let share: Vec<f64> = energy
        .iter()
        .zip(env_high)
        .map(|(&e, &h)| inv_log * ((band_ratio * h).max(BAND_SHARE_FLOOR) / e.max(BAND_SHARE_FLOOR)).ln())
        .collect();
    (smooth_cos(&share, BAND_SHARE_SMOOTHING, FirEdge::Odd), band_ratio)
}

/// The samples scaled to a peak magnitude of 1 (unless the peak is below the smallest normal
/// float), and the gain that undoes it.
fn normalize(samples: &[f64]) -> (Vec<f64>, f64) {
    let peak = samples.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if peak >= f64::MIN_POSITIVE {
        let inv = 1.0 / peak;
        (samples.iter().map(|&v| v * inv).collect(), peak)
    } else {
        (samples.to_vec(), 1.0)
    }
}

/// Low and high band onset functions, split at the midpoint of the spectral median and 1.5 kHz (at
/// least twice the register center, at most the median).
fn band_onset_functions(block: &Block, register: &Register, peak_times: &[f64]) -> (OnsetFunction, OnsetFunction) {
    let Block { samples, sr, n_points, .. } = *block;
    let median = spectral_median(samples, sr, peak_times);
    let mut corner = (median + 1500.0) * 0.5;
    let double_center = 2.0 * register.center;
    if corner < double_center {
        corner = double_center.min(median);
    }
    let (low_sig, high_sig) = band_split(samples, sr, corner);
    let high = onset_function(sr, HIGH_BAND_FLOOR, ONSET_HALF_LIFE, &high_sig, n_points);
    let low = onset_function(sr, LOW_BAND_FLOOR, ONSET_HALF_LIFE, &low_sig, n_points);
    (low, high)
}

/// The block's onsets and the band envelopes they were measured on.
struct OnsetSeparations {
    store: SepStore,
    separations: Vec<SepId>,
    p95: f64,
    env_high: Vec<f64>,
    /// The sum of the shelved low- and high-band envelopes.
    energy: Vec<f64>,
}

/// The onsets of both bands, gated by strength, with energy features and close pairs merged, and
/// the band envelopes they were measured on.
fn onset_separations(
    register: &Register,
    bps: &[Breakpoint],
    low: &OnsetFunction,
    high: &OnsetFunction,
) -> OnsetSeparations {
    let low_curve = piecewise_shelf(&ONSET_SHELF, &low.ratio, bps);
    let high_curve = piecewise_shelf(&ONSET_SHELF, &high.ratio, bps);
    let candidates = onset_candidates(
        register.low_cut,
        MIN_ONSET_RUN_S,
        BandOnsets { function: low, curve: &low_curve },
        BandOnsets { function: high, curve: &high_curve },
    );
    let (gated, p95) = strength_gate(candidates);
    let mut store = SepStore::new();
    let seps: Vec<SepId> = gated.into_iter().map(|s| store.alloc(s)).collect();
    set_energy_features(&FEATURE_WINDOWS, &mut store, &seps, &low.rms, &high.rms);
    let seps = merge_bands(&mut store, &seps);
    let env_low = piecewise_shelf(&ENVELOPE_SHELF, &low.rms, bps);
    let env_high = piecewise_shelf(&ENVELOPE_SHELF, &high.rms, bps);
    set_energy_features(&FEATURE_WINDOWS, &mut store, &seps, &env_low, &env_high);
    let energy: Vec<f64> = env_low.iter().zip(&env_high).map(|(&a, &b)| a + b).collect();
    OnsetSeparations { store, separations: seps, p95, env_high, energy }
}

/// Keeps the onsets that rise in some band outside silences, and scales their post-attack maxima
/// by the typical levels.
fn screen_onsets(store: &mut SepStore, seps: &mut Vec<SepId>, mask: &[bool], to_level: f64, to_level_high: f64) {
    seps.retain(|&id| {
        let sp = &mut store[id];
        // The point the energy features read the attack at. An attack still in a silence drops the
        // onset, even when the next point is active.
        let g = clamp_to_len(grid_point_at_or_before(sp.attack_time), mask.len() - 1);
        if (sp.energy_rise <= 0.0 && sp.high_band_rise <= 0.0) || !mask[g] {
            return false;
        }
        sp.post_energy_max *= to_level;
        sp.post_energy_at_high_max *= to_level_high;
        true
    });
}

/// The pitch candidates of the block's loud frames, with the register they imply.
fn candidates(block: &Block, rms: &[f64], level: f64) -> (PitchMatrix, Register) {
    let mut matrix = pitch_matrix(block, rms, level * LOUD_FRAME_SHARE);
    let register = estimate_register(&matrix);
    bias_low_voices(&mut matrix, &register);
    rescue_register(&mut matrix, &register, block);
    (matrix, register)
}

/// What the later stages of a block's analysis read: its typical level, pitch candidates,
/// register and first track.
struct BlockAnalysis<'a> {
    block: Block<'a>,
    /// The typical level (at least [`MIN_LEVEL`]).
    level: f64,
    /// The level peaks it was taken from (seconds).
    peak_times: Vec<f64>,
    matrix: PitchMatrix,
    register: Register,
    first: FirstTrack,
}

/// The block's onsets, and the energy curves and silences they were screened by.
struct Onsets {
    store: SepStore,
    /// The screened onsets, by attack time.
    separations: Vec<SepId>,
    /// Copies of them, which refinement leaves alone.
    unrefined: Vec<SepId>,
    p95: f64,
    /// The sum of the shelved low- and high-band envelopes.
    energy: Vec<f64>,
    /// The high band's share of the energy ([`high_band_share`]).
    share: Vec<f64>,
    /// Per grid point: not inside a silence.
    active: Vec<bool>,
    silent: Vec<Segment>,
}

/// The tracked pitch of a block.
struct PitchTrack {
    /// The pitched segments, tiling the block.
    pitched: Vec<Segment>,
    /// The period, smoothed between strong attacks, and its cents.
    period: Vec<f64>,
    cents: Vec<f64>,
    quality: Vec<f64>,
    stable: Vec<bool>,
    stability_curve: Vec<f64>,
    /// The quality where the pitch is stable, else 0.
    trusted: Vec<f64>,
}

impl<'a> BlockAnalysis<'a> {
    fn new(block: Block<'a>) -> Self {
        let rms = smoothed_rms(block.sr, block.samples, block.n_points, RMS_SMOOTHING);
        let LevelPeaks { level, times: peak_times } =
            level_peaks(&smooth_one_pole(&rms, LEVEL_SMOOTHING, PoleEdge::Zero, Passes::ForwardBackward));
        let level = level.max(MIN_LEVEL);
        let (matrix, register) = candidates(&block, &rms, level);
        let mut first = first_track(&block, &register, level, &matrix);
        tap("first_quality", &mut first.quality);
        BlockAnalysis { block, level, peak_times, matrix, register, first }
    }

    /// The onsets of both bands, kept where they rise outside silences.
    fn onsets(&self) -> Onsets {
        let BlockAnalysis { block, level, peak_times, register, first, .. } = self;
        let level = *level;
        let (mut low, mut high) = band_onset_functions(block, register, peak_times);
        tap("low_ratio", &mut low.ratio);
        tap("high_ratio", &mut high.ratio);
        tap("low_rms", &mut low.rms);
        tap("high_rms", &mut high.rms);
        let OnsetSeparations { mut store, mut separations, p95, mut env_high, mut energy } =
            onset_separations(register, &breakpoints(&first.spans), &low, &high);
        tap("energy", &mut energy);
        tap("env_high", &mut env_high);

        let (share, band_ratio) = high_band_share(&energy, &env_high, level);
        let (active, silent) = silences(MIN_SILENCE_S, level * SILENCE_SHARE, &energy);
        screen_onsets(&mut store, &mut separations, &active, 1.0 / level, band_ratio / level);
        let unrefined = separations.iter().map(|&id| store.alloc(store[id].clone())).collect();
        Onsets { store, separations, unrefined, p95, energy, share, active, silent }
    }

    /// Pitches the voiced segments, tiles the block with them, and tracks the period through them.
    fn track_pitch(&self, onsets: &Onsets, strong_attacks: &[f64]) -> PitchTrack {
        let BlockAnalysis { block, level, matrix, register, first, .. } = self;
        let step = block.frame_step;
        let voiced =
            voiced_segments(GRID_RATE, &voiced_settings(*level), &onsets.energy, Some(&onsets.share), &first.quality);
        let links = ChainLinks::new(&matrix.pool, &matrix.lists);
        let mut pitched = filter_by_register(step, register, voiced, &links);
        let matching = SeparationMatch {
            store: &onsets.store,
            separations: &onsets.separations,
            min_strength: min_match_strength(onsets.p95),
            window: MATCH_WINDOW,
            dur: block.dur(),
        };
        tile_segments(&Tiling { matching, step, energy: &onsets.energy }, &mut pitched, &links);
        #[cfg(test)]
        debug_dump("tiled", &pitched, &onsets.store, &first.spans);

        let TrackedPeriods { mut period, mut quality, mut cents } =
            track_periods(block, register.center, &pitched, &first.quality);
        tap("period", &mut period);
        tap("quality", &mut quality);
        tap("cents", &mut cents);
        let Stability { mut stable, curve: stability_curve } = stability(&quality, &cents, &onsets.active);
        tap_mask("stable", &mut stable);
        // Recorded only: a replayed copy would reach nothing.
        #[cfg(test)]
        tap("stability_curve", &mut stability_curve.clone());
        let trusted = stable_quality(&quality, &stable);
        let (period, cents) = smooth_period(block.sr, &period, strong_attacks);
        PitchTrack { pitched, period, cents, quality, stable, stability_curve, trusted }
    }
}

/// Moves each separation's start to at least [`ATTACK_BACKOFF_S`] before its attack (not before
/// 0).
fn back_off_starts(store: &mut SepStore, separations: &[SepId]) {
    for &id in separations {
        let sp = &mut store[id];
        let t = sp.attack_time - ATTACK_BACKOFF_S;
        if t < sp.start_time {
            sp.start_time = t.max(0.0);
        }
    }
}

/// Analyzes one block of samples at `sr` Hz.
pub(super) fn process_block(samples: &[f64], sr: f64) -> BlockResult {
    let (normalized, gain) = normalize(samples);
    let analysis = BlockAnalysis::new(Block::new(&normalized, sr));
    let block = analysis.block;
    let dur = block.dur();
    let onsets = analysis.onsets();
    let strong_min = (onsets.p95 * P95_SHARE).max(MIN_STRONG_STRENGTH);
    let strong_attacks = strong_attacks(&onsets.store, &onsets.separations, strong_min, dur);
    let track = analysis.track_pitch(&onsets, &strong_attacks);
    let envelope = amplitude_envelope(&block, gain, &track.period, &strong_attacks);
    let sibilants =
        sibilant_regions(&SIBILANT_REGIONS, &onsets.share, &track.trusted, &track.stability_curve, &onsets.active);

    let Onsets { mut store, separations: mut seps, unrefined, p95, energy, active, silent, .. } = onsets;
    let PitchTrack { pitched, period, cents, quality, stable, trusted, .. } = track;
    let energy_segs = energy_segments(&energy_hysteresis(analysis.level), &energy);
    let mut segments = BlockSegments { pitched, energy: energy_segs, sibilants, silent };
    let input = RefinementInput { dur, p95, q: &trusted, energy: &energy };
    refine_separations(&input, &mut store, &mut seps, &mut segments);
    #[cfg(test)]
    debug_dump("refined", &segments.pitched, &store, &[]);
    back_off_starts(&mut store, &seps);
    back_off_starts(&mut store, &unrefined);

    let seps = with_pitch_changes(&mut store, &seps, &segments.pitched, &cents, &trusted);
    BlockResult {
        curves: GridCurves { period, quality, stable, envelope, energy, active },
        cents,
        separations: cloned(&store, &seps),
        unrefined_onsets: cloned(&store, &unrefined),
    }
}

/// Test diagnostic: prints the segments (and first-track spans) in `NOTEBEND_DEBUG_WINDOW`
/// (`from,to` seconds of the block) when it is set.
#[cfg(test)]
fn debug_dump(what: &str, segs: &[super::segments::Segment], store: &SepStore, spans: &[super::tracking::PitchedSpan]) {
    let Ok(w) = std::env::var("NOTEBEND_DEBUG_WINDOW") else { return };
    let v: Vec<f64> = w.split(',').map(|x| x.parse().unwrap()).collect();
    let inside = |t: f64| v[0] <= t && t <= v[1];
    for s in segs.iter().filter(|s| inside(s.start) || inside(s.end)) {
        let sep =
            s.separation.map(|id| (store[id].attack_time, store[id].start_time, store[id].flags, store[id].strength));
        eprintln!(
            "{what}: seg {:.4}-{:.4} ext {:.4}-{:.4} pitch {:?} sep {:?}",
            s.start,
            s.end,
            s.ext_start,
            s.ext_end,
            s.pitch.map(|p| (p.f0.round(), p.anchor)),
            sep
        );
    }
    for p in spans.iter().filter(|p| inside(p.start) || inside(p.end)) {
        eprintln!("{what}: span {:.4}-{:.4} f0 {:.1}", p.start, p.end, p.f0);
    }
}

/// Voiced runs of the energy (less its high-band share) weighted by the first track's quality.
fn voiced_settings(level: f64) -> VoicedSegmentation {
    VoicedSegmentation {
        hysteresis: Hysteresis {
            min_dur: 0.02,
            on: 0.8,
            min_peak: 1.0,
            threshold: level * 0.05,
            t_short: 5.0,
            t_long: 60.0,
        },
        quality_factor: 0.6,
        t_presmooth: 0.0,
        t_q: 30.0,
    }
}

/// Runs of the band energy.
fn energy_hysteresis(level: f64) -> Hysteresis {
    Hysteresis { min_dur: 0.02, on: 0.9, min_peak: 1.1, threshold: level * 0.15, t_short: 5.0, t_long: 60.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::result::Band;
    use crate::analysis::engine::sep_store::new_separation;

    #[test]
    fn the_frame_step_is_the_nearest_power_of_two_of_samples() {
        // 23 ms: 1014.3 samples at 44.1 kHz, 368 at 16 kHz (nearer 256 than 512), and under 2
        // samples at 50 Hz.
        assert_eq!(frame_step(44100.0) * 44100.0, 1024.0);
        assert_eq!(frame_step(16000.0) * 16000.0, 256.0);
        assert_eq!(frame_step(96000.0) * 96000.0, 2048.0);
        assert_eq!(frame_step(50.0) * 50.0, 1.0);
        // 23 ms of 1 / 0.023 * 6 samples per second is 6 samples, as near 4 as 8: ties go up.
        assert_eq!((frame_step(6.0 / 0.023) * (6.0 / 0.023)).round(), 8.0);
    }

    #[test]
    fn an_onset_whose_attack_lies_in_a_silence_goes() {
        // Silent through point 10, active from point 11: an attack before point 11 is in the
        // silence however close to it, one at point 11 is not.
        let mask: Vec<bool> = (0..64).map(|g| g >= 11).collect();
        let mut store = SepStore::new();
        let mut seps: Vec<SepId> = [10.3, 10.6, 10.999, 11.0, 11.4]
            .iter()
            .map(|&at| {
                let mut s = new_separation(Band::Low.flag(), at / GRID_RATE, 1.0);
                s.energy_rise = 0.5;
                store.alloc(s)
            })
            .collect();
        screen_onsets(&mut store, &mut seps, &mask, 1.0, 1.0);
        let kept: Vec<f64> = seps.iter().map(|&id| store[id].attack_time * GRID_RATE).collect();
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert!((kept[0] - 11.0).abs() < 1e-9 && (kept[1] - 11.4).abs() < 1e-9, "{kept:?}");
    }
}
