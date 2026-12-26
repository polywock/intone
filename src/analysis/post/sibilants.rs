//! Sibilant heads and tails of notes, and breath split points, from voiced runs and spectra.

use std::ops::Range;

use super::spectra::SliceSpectra;
use crate::analysis::{Note, Sibilance};
use crate::dsp::{Extremum, GRID_RATE, Passes, PoleEdge, extrema, smooth_one_pole};
use crate::util::index::{clamped_slice, index_of};

/// Shortest voiced run, and shortest sibilant unvoiced edge.
const MIN_RUN_S: f64 = 0.02;
/// Minimum sibilance score of an unvoiced edge (a loud tail is sibilant regardless).
const MIN_SIBILANCE_SCORE: f64 = 0.2;
/// Keeps the sibilance ratio finite over silence.
const SIBILANCE_BIAS: f64 = 0.001;
/// Unvoiced edges shorter than this are scaled down, to zero at `EDGE_FADE_S`.
const SHORT_EDGE_S: f64 = 0.04;
const EDGE_FADE_S: f64 = 0.02;
/// Tail loudness (relative to the note's peak root) that makes it sibilant regardless of score.
const LOUD_TAIL: f64 = 1.0;
const LOUDNESS_ROOT: f64 = 0.25;

/// Smoothing of slice features before breath search, in slices.
const BREATH_SMOOTHING: f64 = 2.1;
/// Narrowest breath segment.
const MIN_BREATH_S: f64 = 0.15;
/// Breath splits closer than this to the note's ends are dropped.
const MIN_SPLIT_MARGIN_S: f64 = 0.08;
/// Edge level, relative to peak, above which a segment is not a separate breath.
const MAX_EDGE_LEVEL: f64 = 0.7;
/// Total-to-sibilance ratio above which a segment is tonal.
const TONAL_RATIO: f64 = 18.0;
/// Peaks scoring at most this (relative height times valley distance) are pruned.
const MAX_PRUNED_PEAK_SCORE: f64 = 10.0;
/// Peaks at or below this level score 0; valleys count as at least a share of the peak.
const MIN_PEAK_LEVEL: f64 = 0.001;
const MIN_VALLEY_SHARE: f64 = 0.1;
/// The total-to-sibilance ratio of a peak without sibilance.
const UNSIBILANT_RATIO: f64 = 100.0;
/// Exponent of the audible peak's level that the ratio is divided by.
const RATIO_LEVEL_POWER: f64 = 0.35;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VoicedRun {
    start: usize,
    len: usize,
}

impl VoicedRun {
    fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Runs of voiced grid points, dropping an isolated end run shorter than `min_points`.
fn voiced_runs(voiced: &[bool], min_points: usize) -> Vec<VoicedRun> {
    let n = voiced.len();
    let mut runs: Vec<VoicedRun> = Vec::new();
    let mut start = None;
    for (k, &v) in voiced.iter().enumerate() {
        if !v {
            if let Some(s) = start.take() {
                runs.push(VoicedRun { start: s, len: k - s });
            }
        } else if start.is_none() {
            start = Some(k);
        }
    }
    if let Some(s) = start {
        runs.push(VoicedRun { start: s, len: n - s });
    }
    if let Some(&first) = runs.first()
        && first.start == 0
        && first.len < min_points
    {
        let next_start = runs.get(1).map_or(n, |r| r.start);
        if next_start - first.end() > first.len {
            runs.remove(0);
        }
    }
    if let Some(&last) = runs.last()
        && last.end() == n
        && last.len < min_points
    {
        let prev_end = runs.len().checked_sub(2).map_or(0, |i| runs[i].end());
        if last.len < last.start - prev_end {
            runs.pop();
        }
    }
    runs
}

/// Voicing of a voiced note: first and last voiced runs, and whether its head and tail are
/// unvoiced.
#[derive(Clone, Copy, Debug)]
struct Voiced {
    first: VoicedRun,
    last: VoicedRun,
    unvoiced_head: bool,
    unvoiced_tail: bool,
}

/// A note's slices, with spectral features and voicing.
struct NoteSlices {
    start_s: f64,
    end_s: f64,
    n_slices: i64,
    n_points: usize,
    /// `None` for a note without a voiced run.
    voiced: Option<Voiced>,
    total: Vec<f64>,
    sibilance: Vec<f64>,
    /// Slice period (s).
    dt: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Head,
    Tail,
}

/// Slices compared to judge one unvoiced edge: the edge, and the voiced run beside it.
struct SideWindow {
    gap_s: f64,
    unvoiced: Range<i64>,
    voiced: Range<i64>,
}

impl NoteSlices {
    /// The slice a grid point falls in.
    fn slice_of(&self, point: usize) -> i64 {
        (point as f64 / GRID_RATE / self.dt).round() as i64
    }

    fn side_window(&self, voiced: &Voiced, side: Side) -> SideWindow {
        let count = self.n_slices;
        match side {
            Side::Head => {
                let first = voiced.first;
                let gap_s = first.start as f64 / GRID_RATE;
                let voiced_start = self.slice_of(first.start);
                SideWindow {
                    gap_s,
                    unvoiced: 0..voiced_start,
                    voiced: voiced_start..self.slice_of(first.end()).min(count),
                }
            }
            Side::Tail => {
                let last = voiced.last;
                let voiced_end = self.slice_of(last.end()).min(count);
                SideWindow {
                    gap_s: (self.n_points - last.end()) as f64 / GRID_RATE,
                    unvoiced: voiced_end..count,
                    voiced: self.slice_of(last.start).max(0)..voiced_end,
                }
            }
        }
    }

    /// The log ratio of the edge's mean sibilance to that of the voiced run's middle third,
    /// scaled down for short edges.
    fn sibilance_score(&self, w: &SideWindow) -> f64 {
        let count = self.n_slices;
        let sum = |lo: i64, hi: i64| if lo < hi { clamped_slice(&self.sibilance, lo, hi).iter().sum() } else { 0.0 };
        let edge_start = w.unvoiced.start;
        let edge_len = (w.unvoiced.end - edge_start).max(1);
        let edge_end = (edge_start + edge_len).min(count);
        let third = (w.voiced.end - w.voiced.start) / 3;
        let middle_start = w.voiced.start + third;
        let middle_len = (w.voiced.end - third - middle_start).max(1);
        let middle_end = (middle_start + middle_len).min(count);
        let unvoiced_mean = sum(edge_start, edge_end) / edge_len as f64;
        let voiced_mean = sum(middle_start, middle_end) / middle_len as f64;
        let log_ratio = ((unvoiced_mean + SIBILANCE_BIAS) / (voiced_mean + SIBILANCE_BIAS)).ln();
        if w.gap_s < SHORT_EDGE_S {
            // Unvoiced edges are longer than `MIN_RUN_S == EDGE_FADE_S`, so the fade is positive.
            let fade = (w.gap_s - EDGE_FADE_S) / EDGE_FADE_S;
            fade.sqrt() * log_ratio
        } else {
            log_ratio
        }
    }

    /// Total magnitude of the edge (less two slices at each end), relative to `total_root`.
    fn edge_loudness(&self, w: &SideWindow, total_root: f64) -> f64 {
        let (lo, hi) = (w.unvoiced.start + 2, w.unvoiced.end - 2);
        let sum: f64 = if lo < hi { clamped_slice(&self.total, lo, hi).iter().sum() } else { 0.0 };
        if total_root > f64::MIN_POSITIVE { sum / total_root } else { 0.0 }
    }
}

/// A note's slices that may have sibilant or breath parts; `None` if silent, at most one slice, or
/// voiced at both ends.
fn note_slices(note: &Note, sr: f64, voiced: &[bool], spectra: &mut SliceSpectra) -> Option<NoteSlices> {
    if note.silent {
        return None;
    }
    let dt = spectra.dt();
    let start_s = note.start as f64 / sr;
    let end_s = start_s + note.len as f64 / sr;
    let slices = (start_s / dt).round() as i64..(end_s / dt).round() as i64;
    let n_slices = slices.end - slices.start;
    if n_slices <= 1 {
        return None;
    }
    let n = voiced.len();
    let min_points = (GRID_RATE * MIN_RUN_S).round() as usize;
    let runs = voiced_runs(voiced, min_points);
    let voiced = match (runs.first(), runs.last()) {
        (Some(&first), Some(&last)) => {
            let unvoiced_head = min_points < first.start;
            let unvoiced_tail = min_points < n - last.end();
            if !(unvoiced_head || unvoiced_tail) {
                return None;
            }
            Some(Voiced { first, last, unvoiced_head, unvoiced_tail })
        }
        _ => None,
    };
    let (total, sibilance) = spectra.slices(slices);
    Some(NoteSlices { start_s, end_s, n_slices, n_points: n, voiced, total, sibilance, dt })
}

/// The sibilant head and tail of one note, from its unvoiced edges.
pub(super) fn sibilant_offsets(note: &Note, sr: f64, voiced: &[bool], spectra: &mut SliceSpectra) -> Sibilance {
    let Some(ns) = note_slices(note, sr, voiced, spectra) else { return Sibilance::None };
    let Some(voiced) = &ns.voiced else { return Sibilance::Whole };
    let peak = ns.total.iter().copied().fold(0.0, f64::max);
    let total_root = peak.powf(LOUDNESS_ROOT);
    let head = voiced.unvoiced_head && ns.sibilance_score(&ns.side_window(voiced, Side::Head)) >= MIN_SIBILANCE_SCORE;
    let tail = voiced.unvoiced_tail && {
        let w = ns.side_window(voiced, Side::Tail);
        ns.sibilance_score(&w) >= MIN_SIBILANCE_SCORE || ns.edge_loudness(&w, total_root) >= LOUD_TAIL
    };
    // An unvoiced head means the first voiced run starts after point 0.
    let head_end = head.then(|| (sr * ((voiced.first.start - 1) as f64 / GRID_RATE)).round() as i64);
    let tail_start = tail.then(|| (sr * (voiced.last.end() as f64 / GRID_RATE)).round() as i64);
    Sibilance::edges(head_end, tail_start)
}

/// Prunes the weakest peaks, with their higher valley, while the lowest score is at most
/// `MAX_PRUNED_PEAK_SCORE`. `extrema` alternate valley and peak, starting and ending on a valley.
fn prune_weak_peaks(extrema: &[Extremum]) -> Vec<Extremum> {
    debug_assert!(extrema.len() < 2 || extrema.len() % 2 == 1, "extrema end on a valley");
    let mut e = extrema.to_vec();
    while e.len() >= 4 {
        let Some((peak, score)) = weakest_peak(&e) else { break };
        if score > MAX_PRUNED_PEAK_SCORE {
            break;
        }
        let k = if e[peak - 1].value > e[peak + 1].value { peak - 1 } else { peak };
        e.drain(k..k + 2);
    }
    e
}

/// Peak (odd index) with the lowest score: the smaller side of height relative to valley times
/// distance.
fn weakest_peak(e: &[Extremum]) -> Option<(usize, f64)> {
    let value = |i: usize| e[i].value;
    let mut weakest: Option<(usize, f64)> = None;
    for l in (1..e.len() - 1).step_by(2) {
        let dl = (e[l].position - e[l - 1].position).round();
        let dr = (e[l + 1].position - e[l].position).round();
        let v = value(l);
        let (mut left_ratio, mut right_ratio) = (0.0, 0.0);
        if v > MIN_PEAK_LEVEL {
            let floor = v * MIN_VALLEY_SHARE;
            right_ratio = v / value(l + 1).max(floor);
            left_ratio = v / value(l - 1).max(floor);
        }
        let score = (left_ratio * dl).min(right_ratio * dr);
        if weakest.is_none_or(|(_, s)| score < s) {
            weakest = Some((l, score));
        }
    }
    weakest
}

/// A breath candidate between two valleys of the level curve, in slices.
#[derive(Clone, Copy, Debug)]
struct TonalSegment {
    start: i64,
    len: i64,
    tonal: bool,
}

/// The smoothed level curve and the features it is made of.
struct Levels<'a> {
    level: &'a [f64],
    total: &'a [f64],
    sibilance: &'a [f64],
}

/// Which part of a note a breath search covers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// An unvoiced note.
    Whole,
    /// The unvoiced head of a voiced note.
    Head,
    /// The unvoiced tail of a voiced note.
    Tail,
}

impl Levels<'_> {
    /// Valley-to-valley segments of the level curve that are wide enough, and whether each is
    /// tonal; `e` are extrema of the level from slice `off` on. Head segments must fall toward
    /// their end, tails rise from their start.
    fn tonal_segments(&self, e: &[Extremum], off: i64, min_width: i64, pass: Pass) -> Vec<TonalSegment> {
        let level = |i: i64| self.level[index_of(i)];
        let mut out = Vec::new();
        for w in e.windows(3).step_by(2) {
            let start = w[0].position.round() as i64 + off;
            let pk = w[1].position.round() as i64 + off;
            let end = w[2].position.round() as i64 + off;
            let width = end - start;
            let peak = level(pk);
            let audible = peak > f64::MIN_POSITIVE;
            let rejected = match pass {
                Pass::Whole => false,
                Pass::Head => audible && level(end) / peak > MAX_EDGE_LEVEL,
                Pass::Tail => audible && level(start) / peak > MAX_EDGE_LEVEL,
            };
            if min_width < width && !rejected {
                out.push(TonalSegment { start, len: width, tonal: self.is_tonal(index_of(pk)) });
            }
        }
        out
    }

    /// Whether the segment peaking at slice `p` is tonal: its total-to-sibilance ratio, scaled
    /// down by an audible peak's level, is above [`TONAL_RATIO`].
    fn is_tonal(&self, p: usize) -> bool {
        let peak = self.level[p];
        let mut r =
            if self.sibilance[p] > f64::MIN_POSITIVE { self.total[p] / self.sibilance[p] } else { UNSIBILANT_RATIO };
        if peak > f64::MIN_POSITIVE {
            r /= peak.powf(RATIO_LEVEL_POWER);
        }
        r > TONAL_RATIO
    }
}

/// Widest tonal segment, grown over tonal neighbors; and whether it is the first or last.
struct BreathRegion {
    start: i64,
    end: i64,
    first: bool,
    last: bool,
}

/// The breath region of `segs`; `None` without a tonal segment.
fn breath_region(segs: &[TonalSegment]) -> Option<BreathRegion> {
    let mut widest: Option<usize> = None;
    let mut widest_len = 0;
    for (i, s) in segs.iter().enumerate() {
        if s.tonal && widest_len < s.len {
            (widest, widest_len) = (Some(i), s.len);
        }
    }
    let best = widest?;
    let lo = if best > 0 && segs[best - 1].tonal { best - 1 } else { best };
    let hi = if segs.get(best + 1).is_some_and(|s| s.tonal) { best + 1 } else { best };
    Some(BreathRegion {
        start: segs[lo].start,
        end: segs[hi].start + segs[hi].len,
        first: lo == 0,
        last: hi == segs.len() - 1,
    })
}

impl NoteSlices {
    /// The slices each breath search covers: all of an unvoiced note, else the unvoiced head and
    /// tail.
    fn breath_passes(&self) -> Vec<(Pass, Range<i64>)> {
        let Some(voiced) = &self.voiced else { return vec![(Pass::Whole, 0..self.n_slices)] };
        let mut passes = Vec::new();
        if voiced.unvoiced_head {
            passes.push((Pass::Head, 0..self.slice_of(voiced.first.start)));
        }
        if voiced.unvoiced_tail {
            passes.push((Pass::Tail, self.slice_of(voiced.last.end())..self.n_slices));
        }
        passes
    }

    /// Sample positions at the edges of breath `region` (found by `pass`) that split the note:
    /// edges inside the searched part, and more than [`MIN_SPLIT_MARGIN_S`] from the note's ends.
    fn region_splits(&self, region: &BreathRegion, pass: Pass, sr: f64) -> Vec<i64> {
        let (split_start, split_end) = match pass {
            Pass::Whole if region.first && region.last => return Vec::new(),
            Pass::Whole => (!region.first, !region.last),
            Pass::Head => (!region.first, true),
            Pass::Tail => (true, !region.last),
        };
        let mut splits = Vec::new();
        if split_start {
            let t = self.start_s + self.dt * region.start as f64;
            if t - self.start_s > MIN_SPLIT_MARGIN_S {
                splits.push((sr * t).round() as i64);
            }
        }
        if split_end {
            let t = self.start_s + self.dt * region.end as f64;
            if self.end_s - t > MIN_SPLIT_MARGIN_S {
                splits.push((sr * t).round() as i64);
            }
        }
        splits
    }
}

/// Sample positions to split `note` at, around breaths: edges of its widest tonal region.
pub(super) fn breath_split_positions(note: &Note, sr: f64, voiced: &[bool], spectra: &mut SliceSpectra) -> Vec<i64> {
    let Some(ns) = note_slices(note, sr, voiced, spectra) else { return Vec::new() };
    let total = smooth_one_pole(&ns.total, BREATH_SMOOTHING, PoleEdge::Odd, Passes::ForwardBackward);
    let sibilance = smooth_one_pole(&ns.sibilance, BREATH_SMOOTHING, PoleEdge::Odd, Passes::ForwardBackward);
    let level: Vec<f64> = total.iter().zip(&sibilance).map(|(&t, &s)| (t * s).sqrt()).collect();
    let lv = Levels { level: &level, total: &total, sibilance: &sibilance };
    let min_width = (MIN_BREATH_S / ns.dt) as i64;
    let mut splits = Vec::new();
    for (pass, slices) in ns.breath_passes() {
        let e = prune_weak_peaks(&extrema(clamped_slice(&level, slices.start, slices.end)));
        if let Some(region) = breath_region(&lv.tonal_segments(&e, slices.start, min_width, pass)) {
            splits.extend(ns.region_splits(&region, pass, sr));
        }
    }
    splits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::notes::pitch::GridMap;
    use crate::audio::Audio;
    use crate::util::index::signed;

    const SR: f64 = 44100.0;

    #[derive(Clone, Copy)]
    enum Part {
        /// White noise of amplitude 0.3.
        Noise,
        /// White noise through a one-pole low-pass: tonal, though unvoiced.
        Breath,
        Silence,
        /// A sine of this frequency and amplitude 0.5.
        Sine(f64),
    }
    use Part::*;

    /// Audio at `SR` from parts of the given seconds.
    fn audio(parts: &[(f64, Part)]) -> Audio {
        let mut state = 12345u32;
        let mut noise = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1u32 << 24) * 2.0 - 1.0
        };
        let (mut mono, mut low) = (Vec::new(), 0.0);
        for &(secs, part) in parts {
            for n in 0..(secs * SR) as usize {
                low += 0.05 * (noise() - low);
                let sample: f64 = match part {
                    Noise => 0.3 * noise(),
                    Breath => 2.0 * low,
                    Silence => 0.0,
                    Sine(hz) => 0.5 * (std::f64::consts::TAU * hz * n as f64 / SR).sin(),
                };
                mono.push(sample as f32);
            }
        }
        Audio { sr: SR as u32, samples: mono.clone(), mono, n_channels: 1, source: "synthetic".into() }
    }

    /// Sung note over all of `audio`, voiced at grid points `voiced`.
    fn note_and_voicing(audio: &Audio, voiced: Range<usize>) -> (Note, Vec<bool>) {
        let len = signed(audio.mono.len());
        let points = (len as f64 / SR * GRID_RATE).round() as usize + 1;
        let grid = GridMap { sr: SR, points };
        let note = Note {
            start: 0,
            len,
            separation: None,
            silent: false,
            pitch_center: None,
            quick_pitch_center: None,
            anchor: 0,
            release: len,
            pitch_onset: 0,
            attack: None,
            approach: None,
            split: crate::analysis::Split::default(),
            post: crate::analysis::PostInfo::unrefined(),
        };
        let voicing = grid.span(note.start, note.end()).map(|k| voiced.contains(&k)).collect();
        (note, voicing)
    }

    #[test]
    fn a_noisy_unvoiced_edge_is_sibilant_and_a_silent_one_is_not() {
        // Noise, then voiced from grid point 80: a head ending at the last unvoiced point.
        let a = audio(&[(8000.0 / SR, Noise), (1.0 - 8000.0 / SR, Sine(220.0))]);
        let (note, voiced) = note_and_voicing(&a, 80..1000);
        let mut spectra = SliceSpectra::new(&a, SR);
        let head = Sibilance::Edges { head_end: Some(7900), tail_start: None };
        assert_eq!(sibilant_offsets(&note, SR, &voiced, &mut spectra), head);
        let a = audio(&[(8000.0 / SR, Silence), (1.0 - 8000.0 / SR, Sine(220.0))]);
        let mut spectra = SliceSpectra::new(&a, SR);
        assert_eq!(sibilant_offsets(&note, SR, &voiced, &mut spectra), Sibilance::None, "a silent head");
        // Noise after grid point 353 gives a tail from there.
        let a = audio(&[(0.8, Sine(220.0)), (0.2, Noise)]);
        let (note, voiced) = note_and_voicing(&a, 0..353);
        let mut spectra = SliceSpectra::new(&a, SR);
        let tail = Sibilance::Edges { head_end: None, tail_start: Some(35_300) };
        assert_eq!(sibilant_offsets(&note, SR, &voiced, &mut spectra), tail);
        // No voiced point: wholly sibilant; a silence has no sibilant part.
        let (note, voiced) = note_and_voicing(&a, 0..0);
        assert_eq!(sibilant_offsets(&note, SR, &voiced, &mut spectra), Sibilance::Whole);
        let silence = Note { silent: true, ..note };
        assert_eq!(sibilant_offsets(&silence, SR, &voiced, &mut spectra), Sibilance::None);
    }

    #[test]
    fn an_unvoiced_note_is_split_around_a_breath_between_sibilants() {
        // Noise, tonal breath (0.5 to 0.9 s), noise, with silences between: splits fall in the
        // silences.
        let a = audio(&[(0.4, Noise), (0.1, Silence), (0.4, Breath), (0.1, Silence), (0.4, Noise), (0.1, Silence)]);
        let (note, voiced) = note_and_voicing(&a, 0..0);
        let mut spectra = SliceSpectra::new(&a, SR);
        assert_eq!(breath_split_positions(&note, SR, &voiced, &mut spectra), [20_480, 41_472]);
        // Noise alone holds no breath.
        let a = audio(&[(1.5, Noise)]);
        let (note, voiced) = note_and_voicing(&a, 0..0);
        let mut spectra = SliceSpectra::new(&a, SR);
        assert!(breath_split_positions(&note, SR, &voiced, &mut spectra).is_empty());
    }

    #[test]
    fn voiced_runs_drop_short_isolated_end_runs() {
        let (on, off) = (true, false);
        let voiced = [on, off, off, off, on, on, on, off, off, on];
        let runs = voiced_runs(&voiced, 2);
        assert_eq!(runs, [VoicedRun { start: 4, len: 3 }]);
        // A short end run close to its neighbor stays.
        let voiced = [on, off, on, on, on, off, on];
        assert_eq!(voiced_runs(&voiced, 2).len(), 3);
    }

    #[test]
    fn breath_region_grows_over_tonal_neighbors() {
        let s = |start, len, tonal| TonalSegment { start, len, tonal };
        let segs = [s(0, 5, false), s(5, 4, true), s(9, 8, true), s(17, 3, false)];
        let r = breath_region(&segs).unwrap();
        assert_eq!((r.start, r.end, r.first, r.last), (5, 17, false, false));
        let segs = [s(0, 5, true), s(5, 9, true)];
        let r = breath_region(&segs).unwrap();
        assert_eq!((r.start, r.end, r.first, r.last), (0, 14, true, true));
        assert!(breath_region(&[s(0, 5, false)]).is_none());
    }
}
