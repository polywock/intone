//! Splits notes holding two pitches: a note with two well separated pitch plateaus is cut where
//! the pitch moves between them.

use std::collections::VecDeque;

use super::pitch::{GridMap, SemitoneRange, quality_weights};
use super::splitting::split_note;
use crate::analysis::engine::EngineResult;
use crate::analysis::slices::owner_rule_slices;
use crate::analysis::vibrato::horizontality;
use crate::analysis::{Attack, Note};
use crate::dsp::hops::slice_hop;
use crate::dsp::{FirEdge, first_max, smooth_hann};
use crate::error::Result;
use crate::util::index::signed;

/// Width of a plateau histogram bin, in cents.
const BIN_CENTS: usize = 5;
/// Smoothing of the plateau histogram, in bins.
const HIST_SMOOTHING: f64 = 10.0;
/// Share of the highest bin a second plateau must reach, and bins (65 cents) it must lie from it.
const MIN_SECOND_PLATEAU: f64 = 0.1;
const MIN_PLATEAU_DISTANCE: usize = 13;
/// Points weighted below this keep the previous point's pitch.
const MIN_SIDE_WEIGHT: f64 = 0.1;
/// Each part of a split must hold a point weighted above this.
const MIN_PART_WEIGHT: f64 = 0.5;
/// Smoothing of the side curve.
const SIDE_SMOOTH_S: f64 = 0.5;
/// Shortest note tried, and shortest part of a split.
const MIN_NOTE_S: f64 = 0.2;
const MIN_PART_S: f64 = 0.1;

#[derive(Clone, Copy, Debug)]
struct Peak {
    bin: usize,
    height: f64,
}

/// Positive local maxima of a histogram; end bins count when above their one neighbor.
fn peaks(hist: &[f64]) -> Vec<Peak> {
    let nb = hist.len();
    let mut out = Vec::new();
    if nb <= 2 {
        return out;
    }
    let mut push = |bin: usize| out.push(Peak { bin, height: hist[bin] });
    if hist[0] > 0.0 && hist[0] > hist[1] {
        push(0);
    }
    for i in 1..nb - 1 {
        if hist[i] > 0.0 && hist[i] >= hist[i - 1] && hist[i] > hist[i + 1] {
            push(i);
        }
    }
    if hist[nb - 1] > 0.0 && hist[nb - 1] > hist[nb - 2] {
        push(nb - 1);
    }
    out
}

/// The two pitch plateaus of a note, in cents, low then high.
#[derive(Clone, Copy, Debug)]
struct Plateaus {
    low: f64,
    high: f64,
}

/// Two plateaus in the weighted 5-cent histogram: its highest bin, and the highest far-enough peak.
fn two_plateaus(pitch: &[f64], w: &[f64]) -> Option<Plateaus> {
    let range = SemitoneRange::of(pitch)?;
    let mut hist = vec![0.0; range.n_bins(BIN_CENTS)];
    range.add_to_bins(&mut hist, BIN_CENTS, pitch, w);
    let hist = smooth_hann(&hist, HIST_SMOOTHING, FirEdge::Zero);
    let (top, top_height) = first_max(&hist)?;
    let peaks = peaks(&hist);
    if peaks.len() < 2 {
        return None;
    }
    let mut second: Option<(usize, f64)> = None;
    for Peak { bin, height } in peaks {
        let rel = height / top_height;
        if bin.abs_diff(top) >= MIN_PLATEAU_DISTANCE
            && rel > MIN_SECOND_PLATEAU
            && second.is_none_or(|(_, best)| best < rel)
        {
            second = Some((bin, rel));
        }
    }
    let (second, _) = second?;
    let (a, b) = if second < top { (second, top) } else { (top, second) };
    let cents_at = |bin: usize| range.base + bin as f64 * BIN_CENTS as f64;
    Some(Plateaus { low: cents_at(a), high: cents_at(b) })
}

/// Which way the pitch steps between the plateaus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    /// From the high plateau to the low one.
    Falling,
    /// From the low plateau to the high one.
    Rising,
}

/// Fractional slice where the unsmoothed `side` crosses zero in the `step`'s direction, nearest
/// `split` within `reach` slices, else `split`.
///
/// The smoothed curve's steepest point wanders with vibrato phase, so the crossing is taken
/// unsmoothed.
fn midpoint_crossing(side: &[f64], split: usize, step: Step, reach: usize) -> f64 {
    let lo = split.saturating_sub(reach);
    let hi = (split + reach).min(side.len().saturating_sub(1));
    let mut best: Option<f64> = None;
    for j in lo..hi {
        let (a, b) = (side[j], side[j + 1]);
        let crosses = match step {
            Step::Falling => a > 0.0 && b <= 0.0,
            Step::Rising => a < 0.0 && b >= 0.0,
        };
        if !crosses {
            continue;
        }
        let at = j as f64 + (a / (a - b));
        if best.is_none_or(|x| (at - split as f64).abs() < (x - split as f64).abs()) {
            best = Some(at);
        }
    }
    best.unwrap_or(split as f64)
}

/// The slice curves of one note.
struct SliceCurves {
    /// Devibrated pitch.
    pitch: Vec<f64>,
    quality: Vec<f64>,
    horizontality: Vec<f64>,
}

/// Per slice: closeness of `pitch` to the high plateau (1) or the low one (-1). Slices weighted
/// below [`MIN_SIDE_WEIGHT`] keep the previous slice's pitch.
fn side_curve(pitch: &[f64], w: &[f64], Plateaus { low, high }: Plateaus) -> Vec<f64> {
    let half = (high - low) * 0.5;
    let mut cur = low + half;
    let mut side = Vec::with_capacity(pitch.len());
    for (&v, &wk) in pitch.iter().zip(w) {
        if wk >= MIN_SIDE_WEIGHT {
            cur = v;
        }
        let (d_low, d_high) = ((cur - low).abs(), (cur - high).abs());
        side.push(if d_low >= d_high { (1.0 - d_high / half).max(0.0) } else { -(1.0 - d_low / half).max(0.0) });
    }
    side
}

/// The steepest change of `smoothed` over three slices: its middle slice and direction (the middle
/// slice of all, falling, without a change).
fn steepest_step(smoothed: &[f64]) -> (usize, Step) {
    let mut split = smoothed.len() / 2;
    let (mut steepest, mut step) = (0.0, Step::Falling);
    for (k, s) in smoothed.windows(3).enumerate() {
        let d = (s[0] - s[2]).abs();
        if d > steepest {
            (split, steepest) = (k + 1, d);
            step = if s[0] > s[2] { Step::Falling } else { Step::Rising };
        }
    }
    (split, step)
}

/// Split point (fractional slice index) between two pitch plateaus; `None` if the note is short,
/// has no two plateaus, or a part is short or barely weighted.
fn two_pitch_split_index(curves: &SliceCurves, dt: f64, duration: f64) -> Option<f64> {
    let n = curves.pitch.len();
    if n == 0 || duration <= MIN_NOTE_S {
        return None;
    }
    let g = quality_weights(&curves.quality);
    let w: Vec<f64> = curves.horizontality.iter().zip(&g).map(|(&h, &gk)| (h * gk).sqrt()).collect();
    let side = side_curve(&curves.pitch, &w, two_plateaus(&curves.pitch, &w)?);
    let smoothing = SIDE_SMOOTH_S / dt;
    let (split, step) = steepest_step(&smooth_hann(&side, smoothing, FirEdge::Hold));
    let heaviest = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let (left_max, right_max) = (heaviest(&w[..split]), heaviest(&w[split..]));
    let ok = left_max > MIN_PART_WEIGHT
        && right_max > MIN_PART_WEIGHT
        && dt * split as f64 > MIN_PART_S
        && dt * (n - split) as f64 > MIN_PART_S;
    // The split is where the pitch crosses half-way, searched as far as the smoothing reaches.
    let reach = (smoothing * 0.5).ceil() as usize;
    ok.then(|| midpoint_crossing(&side, split, step, reach))
}

/// A note still to be tried for a two-pitch split, with the slices it owns.
struct Pending {
    note: usize,
    slices: Vec<usize>,
}

/// Splits notes holding two pitches, retrying each right-hand part; sorted by start.
pub(super) fn split_two_pitch_notes(notes: &[Note], engine: &EngineResult) -> Result<Vec<Note>> {
    let sr = engine.sr;
    let hop = signed(slice_hop(sr));
    let dt = hop as f64 / sr;
    let grid = GridMap::of(engine);
    let cents = &engine.slice_cents;
    let quality = &engine.slice_quality;
    let attacks: Vec<Attack> = notes.iter().filter_map(|n| n.attack).collect();
    let starts: Vec<i64> = notes.iter().map(|n| n.start).collect();
    let owned = owner_rule_slices(&starts, cents.len(), hop);
    let (pitch, horiz) = horizontality(cents, dt);
    let mut result: Vec<Note> = notes.to_vec();
    let mut queue: VecDeque<Pending> =
        owned.into_iter().enumerate().map(|(note, slices)| Pending { note, slices }).collect();
    while let Some(Pending { note: pos, slices }) = queue.pop_front() {
        if slices.is_empty() {
            continue;
        }
        let note = &result[pos];
        let gather = |curve: &[f64]| -> Vec<f64> { slices.iter().map(|&i| curve[i]).collect() };
        let curves = SliceCurves { pitch: gather(&pitch), quality: gather(quality), horizontality: gather(&horiz) };
        let Some(split_index) = two_pitch_split_index(&curves, dt, note.len as f64 / sr) else { continue };
        // Slices are consecutive, so a fractional index maps to a fractional slice.
        let position = ((slices[0] as f64 + split_index) * hop as f64).round() as i64;
        let Some((left, mut right)) = split_note(note, position, &attacks, engine, &grid)? else { continue };
        right.split.at_pitch = true;
        let limit = right.start - hop / 2;
        let right_slices: Vec<usize> = slices.into_iter().filter(|&i| signed(i) * hop >= limit).collect();
        result[pos] = left;
        result.push(right);
        queue.push_back(Pending { note: result.len() - 1, slices: right_slices });
    }
    result.sort_by_key(|n| n.start);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_crossing_interpolates_the_crossing_nearest_the_split() {
        let side = [0.8, 0.6, 0.3, -0.1, -0.5, -0.9];
        // Between slices 2 and 3, three quarters of the way from 2's 0.3 down to 3's -0.1.
        assert!((midpoint_crossing(&side, 3, Step::Falling, 3) - 2.75).abs() < 1e-6);
        // A rising crossing is not the step's.
        assert_eq!(midpoint_crossing(&side, 3, Step::Rising, 3), 3.0);
        // Out of reach: the coarse split stands.
        assert_eq!(midpoint_crossing(&side, 5, Step::Falling, 1), 5.0);
        // Two crossings: the nearer one wins.
        let wobbly = [0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0.5, -0.5];
        assert!((midpoint_crossing(&wobbly, 5, Step::Falling, 5) - 6.5).abs() < 1e-6);
    }

    /// Slices at 55 semitones, then a 64 ms glide centred on `center` down to 54, with vibrato.
    fn two_plateau_note(center: f64, phase: f64) -> SliceCurves {
        let dt = 1024.0 / 48000.0;
        let n = 104;
        let glide = 0.064 / dt;
        let mut pitch = Vec::new();
        let mut horiz = Vec::new();
        for k in 0..n {
            let x = ((k as f64 - center) / glide + 0.5).clamp(0.0, 1.0);
            let s = x * x * (3.0 - 2.0 * x);
            let vib = 6.0 * (std::f64::consts::TAU * 5.2 * k as f64 * dt + phase).sin();
            pitch.push(5500.0 - 100.0 * s + vib);
            horiz.push(if 0.0 < x && x < 1.0 { 0.15 } else { 1.0 });
        }
        SliceCurves { pitch, quality: vec![1.0; n], horizontality: horiz }
    }

    #[test]
    fn a_two_pitch_split_lands_on_the_middle_of_the_glide() {
        // The split is where the pitch crosses half-way, within a fraction of a slice.
        let dt = 1024.0 / 48000.0;
        for center in [46.6, 47.2, 47.5, 47.9] {
            for phase in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
                let curves = two_plateau_note(center, phase);
                let split = two_pitch_split_index(&curves, dt, curves.pitch.len() as f64 * dt).unwrap();
                assert!((split - center).abs() < 0.35, "glide at {center}, phase {phase}: split at {split}");
            }
        }
    }
}
