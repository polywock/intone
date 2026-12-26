//! Meter: the bar length from the periodicity of harmonic change and of accents; the downbeat from
//! their phase.

use super::timeline::Timeline;
use super::tracker::events::ElementEvent;
use crate::dsp::{FirEdge, Passes, PoleEdge, autocorrelation, first_max, smooth_hann, smooth_one_pole};
use crate::error::{Error, Result};
use crate::musical::tempo::TimeSignature;
use crate::rational::Rational32;
use crate::util::index::clamped_range;

/// Sixteenths per quarter: the grid the meter is analyzed on.
const SIXTEENTHS_PER_QUARTER: usize = 4;
/// Constants of [`confidence_norm`].
const LENGTH_NORM_SCALE: f64 = 0.11;
const LENGTH_NORM_EXPONENT: f64 = 0.11;
const MAX_CONFIDENCE_NORM: f64 = 25.0;
/// High-pass time constant (sixteenths) per sixteenth of novelty width.
const HIGH_PASS_TIME_PER_SIXTEENTH: f64 = 0.7;
/// Hann smoothing width (sixteenths) of a `k`-beat novelty: `k^EXPONENT`.
const SMOOTH_WIDTH_EXPONENT: f64 = 0.7;
/// Margin an alternative bar length needs over the comb's choice (and its double).
const HARMONIC_PREFERENCE: f64 = 1.1;
/// Divides a bar's normalized harmonic sum into its confidence; below 1 is unsure.
const CONFIDENCE_SCALE: f64 = 0.08;
/// The beat after the strongest is the downbeat if it scores at least this fraction of it.
const NEXT_PHASE_FRACTION: f64 = 0.9;
/// Candidate bar lengths: 2 to `MAX_BAR - 1` beats.
const MAX_BAR: usize = 17;

/// Prior weight per bar length in beats.
const BAR_PRIOR: [f64; MAX_BAR] = [0.0, 0.0, 1.0, 1.0, 1.0, 0.4, 0.8, 0.3, 0.8, 0.3, 0.3, 0.1, 0.5, 0.1, 0.2, 0.1, 0.3];

/// Time signature (in quarters) and downbeat time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MeterEstimate {
    pub(crate) signature: TimeSignature,
    pub(crate) downbeat: f64,
}

/// Autocorrelation length: a bin per sixteenth, a power of two in 8..=4096.
fn fft_len(n_quarters: usize) -> usize {
    (SIXTEENTHS_PER_QUARTER * n_quarters.clamp(2, 1024).next_power_of_two()).min(4096)
}

/// Note counts per sixteenth and pitch class, for the first `n_sixteenths`.
fn chroma_grid(
    events: &[ElementEvent],
    timeline: &Timeline,
    t_end: f64,
    n_sixteenths: usize,
) -> Result<Vec<[f64; 12]>> {
    let mut chroma = vec![[0.0; 12]; n_sixteenths];
    // Nearest sixteenth to `t`, clamped to i32.
    let sixteenth = |t: f64| {
        let s = timeline.quarter_at(t) * SIXTEENTHS_PER_QUARTER as f64;
        s.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i64
    };
    for e in events {
        let Some(pitch) = e.pitch else { continue };
        if e.time > t_end {
            continue;
        }
        let s0 = sixteenth(e.time);
        // Notes last at least a sixteenth; reversed ones are skipped.
        let len = match sixteenth(e.time + e.duration) - s0 {
            0 => 1,
            d if d < 0 => continue,
            d => d,
        };
        let covered = clamped_range(s0, s0 + len, n_sixteenths);
        if !covered.is_empty() {
            let pc = (pitch / 100.0).round() as i64 % 12;
            let pc = usize::try_from(pc).map_err(|_| Error::invariant("meter: negative pitch class index"))?;
            for counts in &mut chroma[covered] {
                counts[pc] += 1.0;
            }
        }
    }
    Ok(chroma)
}

/// Harmonic change per sixteenth: summed over pitch classes, the absolute difference of linearly
/// weighted counts in the next and previous `w` sixteenths.
fn novelty(chroma: &[[f64; 12]], w: usize) -> Vec<f64> {
    let n = chroma.len();
    let wf = w as f64;
    let weights: Vec<f64> = (0..w).map(|j| 1.0 - j as f64 / wf).collect();
    let get = |s: usize, pc: usize| chroma.get(s).map_or(0.0, |counts| counts[pc]);
    let mut acc = vec![0.0; n];
    let (mut fwd, mut bwd) = (vec![0.0; n], vec![0.0; n]);
    for pc in 0..12 {
        fwd.fill(0.0);
        bwd.fill(0.0);
        for (j, &wj) in weights.iter().enumerate() {
            for s in 0..n {
                fwd[s] += wj * get(s + j, pc);
                bwd[s] += wj * s.checked_sub(1 + j).map_or(0.0, |before| get(before, pc));
            }
        }
        for s in 0..n {
            acc[s] += (fwd[s] - bwd[s]).abs();
        }
    }
    acc
}

/// Latest event end, capped at `limit`; 0 if no events.
fn analyzed_end(events: &[ElementEvent], limit: f64) -> f64 {
    events.iter().map(|e| (e.time + e.duration).min(limit)).fold(0.0, f64::max)
}

/// Subtracts a one-pole trend whose time constant grows with width `w`.
fn high_pass(nov: &mut [f64], w: usize) {
    if nov.is_empty() {
        return;
    }
    let trend =
        smooth_one_pole(nov, (w as f64) * HIGH_PASS_TIME_PER_SIXTEENTH, PoleEdge::Hold, Passes::ForwardBackward);
    for (v, s) in nov.iter_mut().zip(&trend) {
        *v -= s;
    }
}

/// Fades the first and last `min(w, len / 3)` values in linearly from 0.
fn taper_ends(nov: &mut [f64], w: usize) {
    let n = nov.len();
    if n <= 2 {
        return;
    }
    let taper = w.min(n / 3);
    for i in 0..taper {
        let fac = i as f64 / taper as f64;
        nov[i] *= fac;
        nov[n - 1 - i] *= fac;
    }
}

/// Per beat (first `n`): dB by which the loudest note starting within a sixteenth of it exceeds
/// the median of such loudest notes; 0 if none or quieter.
fn beat_accents(events: &[ElementEvent], timeline: &Timeline, n: usize) -> Vec<f64> {
    let mut level: Vec<Option<f64>> = vec![None; n];
    for e in events.iter().filter(|e| e.energy > 0.0) {
        let q = timeline.quarter_at(e.time);
        let beat = q.round();
        if (q - beat).abs() > 0.25 || beat < 0.0 {
            continue;
        }
        if let Some(slot) = level.get_mut(beat as usize) {
            let db = 20.0 * e.energy.log10();
            *slot = Some(slot.map_or(db, |l| l.max(db)));
        }
    }
    let mut levels: Vec<f64> = level.iter().flatten().copied().collect();
    levels.sort_unstable_by(f64::total_cmp);
    let Some(&median) = levels.get(levels.len() / 2) else { return vec![0.0; n] };
    level.iter().map(|l| l.map_or(0.0, |l| (l - median).max(0.0))).collect()
}

/// Positive excess of each lag's autocorrelation over its neighbors' mean (normalized at lag 0).
fn accent_lag_peaks(accents: &[f64]) -> Vec<f64> {
    let n = accents.len();
    let mut peaks = vec![0.0; n];
    let r0: f64 = accents.iter().map(|a| a * a).sum();
    if r0 <= 0.0 || n < 3 {
        return peaks;
    }
    let r: Vec<f64> = (0..n).map(|l| accents.iter().zip(&accents[l..]).map(|(a, b)| a * b).sum::<f64>() / r0).collect();
    for (l, w) in r.windows(3).enumerate() {
        let excess = w[1] - (w[0] + w[2]) * 0.5;
        if w[1] > 0.0 && excess > 0.0 {
            peaks[l + 1] = excess;
        }
    }
    peaks
}

/// `a / peak_a + b / peak_b`, element-wise.
fn sum_normalized(a: &[f64], b: &[f64]) -> Vec<f64> {
    let scale = |x: &[f64]| {
        let peak = x.iter().copied().fold(0.0, f64::max);
        if peak > 0.0 { 1.0 / peak } else { 0.0 }
    };
    let (sa, sb) = (scale(a), scale(b));
    a.iter().zip(b).map(|(x, y)| x * sa + y * sb).collect()
}

/// Divides `x` by `peak`, when positive.
fn normalize(x: &mut [f64], peak: f64) {
    if peak > 0.0 {
        let s = 1.0 / peak;
        for v in x.iter_mut() {
            *v *= s;
        }
    }
}

/// Adds `width_weight` times each beat's positive novelty (at its first sixteenth) to `beat`.
fn accumulate_beat_novelty(beat: &mut [f64], nov: &[f64], width_weight: f64) {
    for (q, b) in beat.iter_mut().enumerate() {
        let v = nov[SIXTEENTHS_PER_QUARTER * q];
        if v > 0.0 {
            *b += width_weight * v;
        }
    }
}

/// Comb sum per bar length below `bar_limit`: `Σ lag_comb[m · bar] / m` below `beats`.
fn harmonic_sums(lag_comb: &[f64], bar_limit: usize, beats: usize) -> [f64; MAX_BAR] {
    let mut sums = [0.0; MAX_BAR];
    for bar in (2..bar_limit).filter(|&bar| bar < beats) {
        let mut sum = 0.0;
        for (m, lag) in (bar..beats).step_by(bar).enumerate() {
            sum += lag_comb[lag] / ((m + 1) as f64);
        }
        sums[bar] = sum;
    }
    sums
}

/// Comb ratio per bar length below `bar_limit`: lag-weighted beat peakiness on multiples of the bar
/// against off them; 0 where not positive.
fn comb_ratios(lag_peaks: &[f64], bar_limit: usize) -> [f64; MAX_BAR] {
    let mut ratios = [0.0; MAX_BAR];
    for (bar, ratio) in ratios.iter_mut().enumerate().take(bar_limit).skip(2) {
        let off_scale = 1.0 / (bar - 1) as f64;
        let (mut on_lags, mut weight_sum, mut score) = (0usize, 0.0, 0.0);
        for (lag, &peak) in lag_peaks.iter().enumerate().skip(2) {
            if lag % bar == 0 {
                let weight = 1.0 / lag as f64;
                score += weight * peak;
                weight_sum += weight;
                on_lags += 1;
            } else {
                let weight = off_scale / lag as f64;
                score -= weight * peak;
                weight_sum += weight;
            }
        }
        if weight_sum > 0.0 {
            // `bar < bar_limit <= beats / 4 + 1`, so `lag = bar` is among the lags and
            // `on_lags >= 1`.
            let r = ((score / weight_sum) / bar as f64) / on_lags as f64;
            if r > 0.0 {
                *ratio = r;
            }
        }
    }
    ratios
}

/// Autocorrelation weights around a beat lag, from two sixteenths before to two after.
const COMB_TAPS: [f64; 5] = [0.5, 1.0, 1.0, 1.0, 0.5];

/// Per beat lag `l`, the [`COMB_TAPS`]-weighted autocorrelation around sixteenth lag `4 l`. Adds
/// the positive values to `lag_comb` and the excess over neighbors to `lag_peaks`.
fn comb_scores(ac: &[f64], width_weight: f64, lag_comb: &mut [f64], lag_peaks: &mut [f64]) {
    let combs: Vec<f64> = (0..lag_comb.len())
        .map(|l| {
            let lag = SIXTEENTHS_PER_QUARTER * l;
            let taps = COMB_TAPS.iter().enumerate().filter_map(|(k, w)| Some(w * ac.get((lag + k).checked_sub(2)?)?));
            taps.sum::<f64>() * (width_weight * 0.25)
        })
        .collect();
    for (total, &c) in lag_comb.iter_mut().zip(&combs) {
        if c > 0.0 {
            *total += c;
        }
    }
    for (l, w) in combs.windows(3).enumerate() {
        let excess = w[1] - (w[0] + w[2]) * 0.5;
        if w[1] > 0.0 && excess > 0.0 {
            lag_peaks[l + 1] += excess;
        }
    }
}

/// The bar-length scores of the analyzed span.
struct BarScores {
    /// Prior-weighted comb ratio per bar length, normalized.
    comb: [f64; MAX_BAR],
    harmonic: [f64; MAX_BAR],
    /// Novelty per beat summed over widths, plus accent, each at its own scale.
    beat: Vec<f64>,
}

/// Scores bar lengths below `bar_limit` over `beats` beats: chroma novelty at 2 to 16 beat
/// widths, and the accents, weighed equally.
fn bar_scores(chroma: &[[f64; 12]], accents: &[f64], fft_len: usize, bar_limit: usize) -> BarScores {
    let beats = accents.len();
    let mut lag_comb = vec![0.0; beats];
    let mut lag_peaks = vec![0.0; beats];
    let mut beat = vec![0.0; beats];
    for width in 2..MAX_BAR {
        let sixteenths = SIXTEENTHS_PER_QUARTER * width;
        let mut nov = novelty(chroma, sixteenths);
        high_pass(&mut nov, sixteenths);
        taper_ends(&mut nov, sixteenths);
        let peak = nov.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
        normalize(&mut nov, peak);
        let width_weight = 1.0 / width as f64;
        accumulate_beat_novelty(&mut beat, &nov, width_weight);
        if !nov.is_empty() {
            nov = smooth_hann(&nov, (width as f64).powf(SMOOTH_WIDTH_EXPONENT), FirEdge::Hold);
        }
        let mut ac = autocorrelation(&nov, fft_len);
        let zero_lag = ac[0];
        normalize(&mut ac[..fft_len], zero_lag);
        comb_scores(&ac[..fft_len], width_weight, &mut lag_comb, &mut lag_peaks);
    }
    let harmonic = if bar_limit >= 3 { harmonic_sums(&lag_comb, bar_limit, beats) } else { [0.0; MAX_BAR] };
    let lag_peaks = sum_normalized(&lag_peaks, &accent_lag_peaks(accents));
    let beat = sum_normalized(&beat, accents);
    let mut comb = if bar_limit >= 3 && beats >= 3 { comb_ratios(&lag_peaks, bar_limit) } else { [0.0; MAX_BAR] };
    for (c, prior) in comb.iter_mut().zip(BAR_PRIOR).take(bar_limit) {
        *c *= prior;
    }
    // The comb ratios are never negative.
    let peak = comb[..bar_limit].iter().copied().fold(0.0, f64::max);
    normalize(&mut comb[..bar_limit], peak);
    BarScores { comb, harmonic, beat }
}

/// Meter of a bar length, and its downbeat search period in beats.
struct BarMeter {
    signature: TimeSignature,
    period: usize,
}

impl BarMeter {
    const COMMON: BarMeter = BarMeter { signature: TimeSignature::COMMON, period: 4 };
}

/// Bar length below `bar_limit` that the comb ratios choose (4 if none), or the harmonic-weighted
/// one when it clearly beats it. Returns the scores chosen on.
fn choose_bar(comb: &[f64; MAX_BAR], harmonic: &[f64; MAX_BAR], bar_limit: usize) -> (usize, [f64; MAX_BAR]) {
    let bar = match first_max(&comb[..bar_limit]) {
        Some((i, v)) if v != 0.0 => i,
        _ => 4,
    };
    let weighted: [f64; MAX_BAR] = std::array::from_fn(|i| if i < bar_limit { comb[i] * harmonic[i] } else { 0.0 });
    if let Some((alt, peak)) = first_max(&weighted[..bar_limit])
        && peak != 0.0
        && alt != bar
    {
        let mut chosen = weighted[bar];
        if 2 * bar < bar_limit {
            chosen += weighted[2 * bar];
        }
        if weighted[alt] > chosen * HARMONIC_PREFERENCE {
            return (alt, weighted);
        }
    }
    (bar, *comb)
}

/// Meter of a bar of `bar` beats (at least 2). Below confidence 1 it is 3/4 or 4/4 from `scores`.
/// Two beats are 2/4 unless four or eight score as much; eight is two 4/4 bars; longer even bars
/// are halved.
///
/// Tempo-independent: a tempo-based rule would make the notated tempo jump where the tracked one
/// crosses it.
fn bar_meter(bar: usize, confidence: f64, scores: &[f64; MAX_BAR]) -> BarMeter {
    let meter = |numerator: usize, period| BarMeter {
        signature: TimeSignature::new(numerator as i32, 4).expect("the bar table's meters are positive"),
        period,
    };
    if confidence < 1.0 {
        if scores[3] > scores[2] && scores[3] > scores[4] && scores[6] > scores[8] {
            meter(3, 3)
        } else {
            BarMeter::COMMON
        }
    } else if bar == 2 {
        if scores[4] + scores[8] <= scores[2] { meter(2, 2) } else { BarMeter::COMMON }
    } else if bar == 8 {
        BarMeter::COMMON
    } else if bar < 9 || !bar.is_multiple_of(2) {
        meter(bar, bar)
    } else {
        meter(bar / 2, bar / 2)
    }
}

/// Norm a bar's harmonic sum over `beats` is divided by (see [`LENGTH_NORM_SCALE`]).
fn confidence_norm(beats: usize) -> f64 {
    let length_norm = (beats as f64 * LENGTH_NORM_SCALE).powf(LENGTH_NORM_EXPONENT);
    ((1.0 - 1.0 / length_norm) * MAX_CONFIDENCE_NORM).max(1.0)
}

/// Beat (in `-period / 2 ..= period / 2`) bars start on: the strongest folded beat novelty, or the
/// next when almost as strong.
fn downbeat_phase(beat: &[f64], period: usize) -> i32 {
    let mut hist = vec![0.0; period];
    for (k, &b) in beat.iter().enumerate() {
        hist[k % period] += b;
    }
    let Some((mut idx, _)) = first_max(&hist) else { return 0 };
    if period >= 3 {
        let j = (idx + 1) % period;
        if hist[j] > hist[idx] * NEXT_PHASE_FRACTION {
            idx = j;
        }
    }
    let (idx, period) = (idx as i32, period as i32);
    if idx > period / 2 { idx - period } else { idx }
}

/// Estimates the meter of `events` over the first `max_duration_s` seconds of `timeline`.
pub(crate) fn estimate_meter(
    events: &[ElementEvent],
    timeline: &Timeline,
    max_duration_s: f64,
) -> Result<MeterEstimate> {
    let t_end = analyzed_end(events, timeline.first_anchor().time + max_duration_s);
    // Quarters to `t_end`, rounded; `as` saturates an end before quarter 0 to none.
    let quarters = timeline.quarter_at(t_end).round() as usize;
    let fft_len = fft_len(quarters);
    // Beats analyzed; bar lengths scored are below `bar_limit`.
    let beats = quarters.min(fft_len / SIXTEENTHS_PER_QUARTER);
    let bar_limit = (beats / 4 + 1).min(MAX_BAR);
    let chroma = chroma_grid(events, timeline, t_end, SIXTEENTHS_PER_QUARTER * beats)?;
    let accents = beat_accents(events, timeline, beats);
    let BarScores { comb, harmonic, beat } = bar_scores(&chroma, &accents, fft_len, bar_limit);
    let meter = if bar_limit < 3 {
        // No bar length is scored.
        BarMeter::COMMON
    } else {
        let (bar, scores) = choose_bar(&comb, &harmonic, bar_limit);
        let confidence = (harmonic[bar] / confidence_norm(beats)) / CONFIDENCE_SCALE;
        bar_meter(bar, confidence, &scores)
    };
    let downbeat = timeline.time_at(Rational32::int(downbeat_phase(&beat, meter.period)));
    Ok(MeterEstimate { signature: meter.signature, downbeat })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::tempo::{QuarterAnchor, TempoRegion};

    #[test]
    fn fft_len_doubles_from_8_to_4096() {
        let reference = |q: usize| match q {
            q if q <= 2 => 8,
            q if q <= 4 => 16,
            q if q < 9 => 32,
            q if q < 17 => 64,
            q if q < 33 => 128,
            q if q < 65 => 256,
            q if q < 129 => 512,
            q if q < 257 => 1024,
            q if q <= 512 => 2048,
            _ => 4096,
        };
        for q in 0..3000 {
            assert_eq!(fft_len(q), reference(q), "{q}");
        }
        assert_eq!(fft_len(usize::MAX), 4096);
    }

    #[test]
    fn estimate_meter_without_a_bar_length_falls_back_to_common_time() {
        // No events: the span ends at 0 s, which is quarter -8.
        let anchors = [
            QuarterAnchor { quarter: Rational32::int(-8), time: 0.0 },
            QuarterAnchor { quarter: Rational32::ZERO, time: 4.0 },
        ];
        let region = TempoRegion { start: Rational32::int(-8), subdivision: Rational32::int(2) };
        let timeline = Timeline::new(&anchors, &[region]).unwrap();
        let m = estimate_meter(&[], &timeline, 30.0).unwrap();
        assert_eq!(m, MeterEstimate { signature: TimeSignature::COMMON, downbeat: 4.0 });
    }

    #[test]
    fn longer_spans_need_clearer_harmonic_sums() {
        // Up to 13 beats the norm is 1.
        assert_eq!((confidence_norm(4), confidence_norm(13)), (1.0, 1.0));
        assert!(confidence_norm(14) > 1.0);
        assert!((confidence_norm(16) - 1.51).abs() < 0.01, "{}", confidence_norm(16));
        let norms: Vec<f64> = [16, 64, 256, 1024].map(confidence_norm).to_vec();
        assert!(norms.windows(2).all(|w| w[0] < w[1]) && norms[3] < MAX_CONFIDENCE_NORM, "{norms:?}");
    }

    #[test]
    fn the_comb_sums_the_autocorrelation_around_each_lag() {
        let (mut lag_comb, mut lag_peaks) = (vec![0.0; 4], vec![0.0; 4]);
        // Ends before lag 3's last tap.
        comb_scores(&[1.0; 14], 4.0, &mut lag_comb, &mut lag_peaks);
        assert_eq!(lag_comb, [2.5, 4.0, 4.0, 3.5]);
        // Lag 1 exceeds the mean of lags 0 and 2 by 4 - (2.5 + 4) / 2; lag 2 by 0.25.
        assert_eq!(lag_peaks, [0.0, 0.75, 0.25, 0.0]);
    }

    #[test]
    fn the_comb_choice_gives_way_only_to_a_clearly_better_harmonic_one() {
        let mut comb = [0.0; MAX_BAR];
        (comb[3], comb[4]) = (1.0, 0.8);
        let harmonic = |h4: f64| {
            let mut h = [0.0; MAX_BAR];
            (h[3], h[4]) = (1.0, h4);
            h
        };
        // Weighted by the harmonic sums, 4 beats score 0.8 and then 1.04 against 1: not enough.
        assert_eq!(choose_bar(&comb, &harmonic(1.0), 8), (3, comb));
        assert_eq!(choose_bar(&comb, &harmonic(1.3), 8).0, 3);
        // 1.2 is more than 1.1 times 1.
        let (bar, scores) = choose_bar(&comb, &harmonic(1.5), 8);
        assert_eq!((bar, scores[3], scores[4]), (4, 1.0, 0.8 * 1.5));
        // Nothing scores: four beats.
        assert_eq!(choose_bar(&[0.0; MAX_BAR], &[0.0; MAX_BAR], 8).0, 4);
    }

    #[test]
    fn the_bar_table_gives_each_bar_length_its_meter() {
        let flat = [0.0; MAX_BAR];
        let meter = |bar: usize, scores: &[f64; MAX_BAR]| {
            let m = bar_meter(bar, 1.0, scores);
            (m.signature.numerator(), m.signature.denominator(), m.period)
        };
        // Two beats: 2/4 unless four or eight beats score.
        assert_eq!(meter(2, &flat), (2, 4, 2));
        let mut four = flat;
        four[4] = 0.5;
        assert_eq!(meter(2, &four), (4, 4, 4));
        // Three and four beats; eight are two bars of 4/4.
        assert_eq!((meter(3, &flat), meter(4, &flat), meter(8, &flat)), ((3, 4, 3), (4, 4, 4), (4, 4, 4)));
        // Other short or odd bars as they are, in quarters.
        assert_eq!((meter(5, &flat), meter(6, &flat), meter(9, &flat)), ((5, 4, 5), (6, 4, 6), (9, 4, 9)));
        // Long even bars are halved.
        assert_eq!(meter(12, &flat), (6, 4, 6));
        // Without confidence: 3/4 if the scores favor three beats, else 4/4.
        let mut three = flat;
        (three[3], three[6]) = (1.0, 0.5);
        let unsure = |scores: &[f64; MAX_BAR]| {
            let m = bar_meter(7, 0.5, scores);
            (m.signature, m.period)
        };
        assert_eq!(unsure(&three), (TimeSignature::new(3, 4).unwrap(), 3));
        assert_eq!(unsure(&flat), (TimeSignature::COMMON, 4));
    }

    /// A timeline of a quarter every half second from 0 s, over `n` quarters.
    fn steady(n: i32) -> Timeline {
        let anchors = [
            QuarterAnchor { quarter: Rational32::ZERO, time: 0.0 },
            QuarterAnchor { quarter: Rational32::int(n), time: 0.5 * f64::from(n) },
        ];
        Timeline::new(&anchors, &[TempoRegion { start: Rational32::ZERO, subdivision: Rational32::int(2) }]).unwrap()
    }

    /// A note at every beat of [`steady`], one pitch, energy `energy(beat)`.
    fn accented(n: usize, energy: impl Fn(usize) -> f64) -> Vec<ElementEvent> {
        (0..n)
            .map(|k| ElementEvent { time: 0.5 * k as f64, duration: 0.4, pitch: Some(6000.0), energy: energy(k) })
            .collect()
    }

    #[test]
    fn a_beats_accent_is_how_much_louder_than_usual_its_note_starts() {
        // Every fourth beat 6 dB louder; beat 5 has no note, and an off-beat note counts for none.
        let mut events = accented(8, |k| if k % 4 == 0 { 2.0 } else { 1.0 });
        events.remove(5);
        events.push(ElementEvent { time: 3.25, duration: 0.2, pitch: None, energy: 10.0 });
        let accents = beat_accents(&events, &steady(16), 8);
        let loud = 20.0 * 2.0f64.log10();
        let want = [loud, 0.0, 0.0, 0.0, loud, 0.0, 0.0, 0.0];
        assert!(accents.iter().zip(want).all(|(a, w)| (a - w).abs() < 1e-5), "{accents:?}");
        // Accents every four beats repeat at lags 4 and 8.
        let peaks = accent_lag_peaks(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        assert!(peaks[4] > 0.0 && peaks[8] > 0.0 && peaks[2] == 0.0, "{peaks:?}");
        assert_eq!(accent_lag_peaks(&[0.0; 6]), [0.0; 6]);
    }

    #[test]
    fn accents_alone_give_the_bar_and_its_downbeat() {
        // One pitch; every third beat louder from beat 2: 3/4, downbeat at beat -1.
        let events = accented(64, |k| if k % 3 == 2 { 2.0 } else { 1.0 });
        let timeline = steady(64);
        let m = estimate_meter(&events, &timeline, 60.0).unwrap();
        assert_eq!(m.signature, TimeSignature::new(3, 4).unwrap());
        assert!((m.downbeat - timeline.time_at(Rational32::int(-1))).abs() < 1e-9, "downbeat at {} s", m.downbeat);
        // Every fourth beat louder from beat 1: 4/4 from beat 1.
        let m = estimate_meter(&accented(64, |k| if k % 4 == 1 { 2.0 } else { 1.0 }), &timeline, 60.0).unwrap();
        assert_eq!(m.signature, TimeSignature::COMMON);
        assert!((m.downbeat - 0.5).abs() < 1e-9, "downbeat at {} s", m.downbeat);
    }

    #[test]
    fn the_downbeat_is_the_strongest_beat_of_the_folded_bar() {
        assert_eq!(downbeat_phase(&[0.1, 1.0, 0.2, 0.1, 1.0, 0.2], 3), 1);
        // The beat after the strongest when it scores more than 90 % of it.
        assert_eq!(downbeat_phase(&[1.0, 0.95, 0.0, 0.0], 4), 1);
        assert_eq!(downbeat_phase(&[1.0, 0.85, 0.0, 0.0], 4), 0);
        // But not in a bar of two.
        assert_eq!(downbeat_phase(&[1.0, 0.99], 2), 0);
        // Past half the bar, the phase counts back from the next bar.
        assert_eq!(downbeat_phase(&[0.0, 0.0, 1.0, 0.0], 4), 2);
        assert_eq!(downbeat_phase(&[0.0, 0.0, 0.0, 1.0], 4), -1);
        assert_eq!(downbeat_phase(&[], 4), 0);
    }
}
