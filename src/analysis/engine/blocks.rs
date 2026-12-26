//! Overlapping ~10 s blocks: layout, input preparation, and splicing of block results into
//! whole-signal curves, cut at the widest gap between onsets.

use super::period::UNVOICED_HZ;
use super::process::BlockResult;
use super::result::{GridCurves, Separation};
use crate::dsp::grid::clamped_point_of_sample;
use crate::dsp::hops::{hop_scale, slice_hop};
use crate::dsp::{GRID_RATE, Shelf, ShelfKind, VOICED_Q, nearest_index, point_at_or_before_sample, sample_of_point};
use crate::util::index::{clamped_range, index_of, signed};
use std::ops::Range;

/// Samples of padding (at 44.1 kHz) the input shelf filter runs in before the block.
const PAD_FRAME: f64 = 4096.0;
/// Blocks shorter than this are not analyzed.
const MIN_BLOCK: usize = 441;

/// Block length and step in samples, both whole numbers of slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockLayout {
    pub(super) length: usize,
    pub(super) step: usize,
}

/// A block's position in the signal, in samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BlockSpan {
    pub(super) start: usize,
    pub(super) len: usize,
}

impl BlockLayout {
    /// 10 s blocks (rounded up to slices) every 8.5 s.
    pub(super) fn for_rate(sr: f64) -> BlockLayout {
        let slice = slice_hop(sr);
        let hop = slice as f64;
        BlockLayout {
            length: (sr * 10.0 / hop).ceil() as usize * slice,
            step: (sr * 8.5 / hop).round() as usize * slice,
        }
    }

    /// The blocks of an `n`-sample signal, in order; the last one may be shorter.
    pub(super) fn blocks(&self, n: usize) -> Vec<BlockSpan> {
        let mut out = Vec::new();
        for k in 0..=(n / self.step) {
            let start = k * self.step;
            let len = self.length.min(n.saturating_sub(start));
            if len < MIN_BLOCK {
                break;
            }
            out.push(BlockSpan { start, len });
            if start + len >= n {
                break;
            }
        }
        out
    }
}

/// Half the padding (in samples) around a block's input.
fn input_pad(sr: f64) -> usize {
    (hop_scale(sr) * PAD_FRAME).round() as usize / 2
}

/// The block's samples, widened to the analysis precision, with a low shelf (-18 dB below 25 Hz),
/// computed with [`input_pad`] samples of context either side (zeros beyond the signal).
pub(super) fn block_input(samples: &[f32], span: BlockSpan, sr: f64) -> Vec<f64> {
    let BlockSpan { start, len: n } = span;
    let h = input_pad(sr);
    let mut buf = vec![0.0; n + 2 * h];
    let from = signed(start) - signed(h);
    // The part of the padded span inside the signal.
    let inside = clamped_range(from, signed(start + n + h), samples.len());
    if !inside.is_empty() {
        let dst = index_of(signed(inside.start) - from);
        for (d, &s) in buf[dst..dst + inside.len()].iter_mut().zip(&samples[inside]) {
            *d = f64::from(s);
        }
    }
    let shelved = Shelf { kind: ShelfKind::Low, gain_db: -18.0, corner_hz: 25.0, q: 0.7 }.apply(&buf, sr);
    shelved[h..h + n].to_vec()
}

/// Cut point of the overlap between `block` and `next`: middle of the widest gap between attacks
/// in the overlap's middle half.
fn split_point(block: &BlockResult, next: &BlockResult, next_start: usize, overlap: usize, sr: f64) -> usize {
    let lo = next_start + overlap / 4;
    let hi = lo + overlap / 2;
    // Attacks before the signal are outside the overlap too.
    let mut events: Vec<usize> =
        [&block.separations, &block.unrefined_onsets, &next.separations, &next.unrefined_onsets]
            .iter()
            .flat_map(|l| l.iter().map(|s| s.attack_time))
            .filter_map(|t| usize::try_from(nearest_index(t, sr)).ok())
            .filter(|&at| lo <= at && at < hi)
            .collect();
    events.sort_unstable();
    let points: Vec<usize> = std::iter::once(lo).chain(events).chain(std::iter::once(hi)).collect();
    let mut split = (lo + hi) / 2;
    let mut widest = 0;
    for w in points.windows(2) {
        let (a, c) = (w[0], w[1]);
        if widest < c - a {
            widest = c - a;
            split = (a + c) / 2;
        }
    }
    split
}

/// A block's result with its position in the signal.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct PlacedBlock {
    pub(super) span: BlockSpan,
    pub(super) result: BlockResult,
}

/// The whole-signal curves spliced from the blocks.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Splice {
    pub(super) curves: GridCurves,
    pub(super) slice_cents: Vec<f64>,
    pub(super) slice_quality: Vec<f64>,
    pub(super) slice_envelope: Vec<f64>,
    pub(super) separations: Vec<Separation>,
}

impl Splice {
    /// No separations, the unvoiced period at every grid point, and zeros or false elsewhere.
    fn empty(n: usize, sr: f64, n_points: usize) -> Splice {
        let n_slices = n / slice_hop(sr) + 1;
        Splice {
            curves: GridCurves {
                period: vec![sr / UNVOICED_HZ; n_points],
                quality: vec![0.0; n_points],
                stable: vec![false; n_points],
                envelope: vec![0.0; n_points],
                energy: vec![0.0; n_points],
                active: vec![false; n_points],
            },
            slice_cents: vec![0.0; n_slices],
            slice_quality: vec![0.0; n_slices],
            slice_envelope: vec![0.0; n_slices],
            separations: Vec::new(),
        }
    }

    /// Takes the separations of `b` whose attack sample lies in `samples`.
    fn take_separations(&mut self, b: &BlockResult, samples: Range<usize>, sr: f64) {
        let samples = signed(samples.start)..signed(samples.end);
        self.separations
            .extend(b.separations.iter().filter(|s| samples.contains(&nearest_index(s.attack_time, sr))).cloned());
    }

    /// Takes the signal's `slices` from block `b` (at `span`, which holds them), each read at the
    /// block's grid point nearest to it.
    fn take_slices(&mut self, b: &BlockResult, span: BlockSpan, slices: Range<usize>, sr: f64) {
        let hop = slice_hop(sr);
        let first_slice = span.start / hop;
        let last_point = b.curves.period.len() - 1;
        for slice in slices {
            let local_start = (slice - first_slice) * hop;
            let point = ((GRID_RATE / sr * local_start as f64).round() as usize).min(last_point);
            self.slice_cents[slice] = b.cents[point];
            self.slice_quality[slice] = b.curves.quality[point];
            self.slice_envelope[slice] = b.curves.envelope[point];
        }
    }

    /// Takes block `b`'s grid points (at `span`) from point `from` up to `until`, as far as the
    /// block has them. Returns the point after the last one taken.
    fn take_points(&mut self, b: &BlockResult, span: BlockSpan, from: usize, until: usize, sr: f64) -> usize {
        let last_point = signed(b.curves.period.len()) - 1;
        // The block's point nearest to signal point `point`, clamped to the block.
        let local = |point: usize| {
            let sample = sample_of_point(signed(point), sr) - signed(span.start);
            index_of(clamped_point_of_sample(sample as f64, sr, last_point))
        };
        let (src, src_end) = (local(from), local(until));
        let count = src_end.saturating_sub(src).min(self.curves.period.len() - from);
        self.curves.copy_points(&b.curves, src, from, count);
        from + count
    }
}

impl GridCurves {
    /// Copies `b`'s grid points `src..src + len` to `dst..`.
    fn copy_points(&mut self, b: &GridCurves, src: usize, dst: usize, len: usize) {
        let span = dst..dst + len;
        let from = src..src + len;
        self.period[span.clone()].copy_from_slice(&b.period[from.clone()]);
        self.quality[span.clone()].copy_from_slice(&b.quality[from.clone()]);
        self.stable[span.clone()].copy_from_slice(&b.stable[from.clone()]);
        self.envelope[span.clone()].copy_from_slice(&b.envelope[from.clone()]);
        self.energy[span.clone()].copy_from_slice(&b.energy[from.clone()]);
        self.active[span].copy_from_slice(&b.active[from]);
    }

    /// Holds the value at `end - 1` over the points from `end` on.
    fn hold_from(&mut self, end: usize) {
        fn hold<T: Copy>(v: &mut [T], end: usize) {
            let last = v[end - 1];
            v[end..].fill(last);
        }
        hold(&mut self.period, end);
        hold(&mut self.quality, end);
        hold(&mut self.stable, end);
        hold(&mut self.envelope, end);
        hold(&mut self.energy, end);
        hold(&mut self.active, end);
    }
}

/// Splices the block results (in signal order) of an `n`-sample signal. Each block contributes
/// the separations, slices and grid points up to its [`split_point`] with the next one; the last
/// block's last point holds to the end.
pub(super) fn splice(mut blocks: Vec<PlacedBlock>, n: usize, sr: f64, layout: &BlockLayout) -> Splice {
    let max_index = point_at_or_before_sample(n, sr);
    let n_points = max_index + 1;
    let mut out = Splice::empty(n, sr, n_points);
    let overlap = layout.length - layout.step;
    let slice_of = |sample: usize| sample / slice_hop(sr);
    for PlacedBlock { span, result: b } in &mut blocks {
        let offset = span.start as f64 / sr;
        for s in b.separations.iter_mut().chain(b.unrefined_onsets.iter_mut()) {
            s.attack_time += offset;
            s.start_time += offset;
        }
    }
    // Where the previous block's share ended: a sample and a grid point.
    let (mut sample, mut point) = (0usize, 0usize);
    for (bi, PlacedBlock { span, result: b }) in blocks.iter().enumerate() {
        let next = blocks.get(bi + 1);
        let split = next.map_or(n, |nb| split_point(b, &nb.result, nb.span.start, overlap, sr));
        out.take_separations(b, sample..split, sr);
        // The slices whose end lies in the block's share; the last block takes the rest.
        let slices_end = if next.is_some() { slice_of(split) } else { out.slice_cents.len() };
        out.take_slices(b, *span, slice_of(sample)..slices_end, sr);
        let until = index_of(clamped_point_of_sample(split as f64, sr, signed(max_index)));
        point = out.take_points(b, *span, point, until, sr);
        if next.is_none() && 0 < point && point < n_points {
            out.curves.hold_from(point);
        }
        sample = split;
    }
    out
}

/// Period with each unvoiced point holding the last voiced one (the first voiced one before it),
/// or the default when nothing is voiced. Voiced: stable at quality [`VOICED_Q`].
pub(super) fn fill_unvoiced(curves: &GridCurves, sr: f64) -> Vec<f64> {
    let GridCurves { period, quality, stable, .. } = curves;
    let valid = |k: usize| stable[k] && quality[k] >= VOICED_Q;
    let Some(first) = (0..period.len()).find(|&k| valid(k)) else {
        return vec![sr / UNVOICED_HZ; period.len()];
    };
    let mut held = first;
    (0..period.len())
        .map(|k| {
            if valid(k) {
                held = k;
            }
            period[held]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::result::SepFlags;
    use crate::analysis::engine::sep_store::new_separation;

    const SR: f64 = 44100.0;

    /// A block result of `n_points` points, every curve at `value`, with separations at `attacks`
    /// (seconds from the block start).
    fn result(n_points: usize, value: f64, attacks: &[f64]) -> BlockResult {
        BlockResult {
            curves: GridCurves {
                period: vec![value; n_points],
                quality: vec![value; n_points],
                stable: vec![true; n_points],
                envelope: vec![value; n_points],
                energy: vec![value; n_points],
                active: vec![true; n_points],
            },
            cents: vec![value; n_points],
            separations: attacks.iter().map(|&t| new_separation(SepFlags::PITCH_CHANGE, t, 1.0)).collect(),
            unrefined_onsets: Vec::new(),
        }
    }

    #[test]
    fn blocks_of_ten_seconds_step_by_eight_and_a_half() {
        let layout = BlockLayout::for_rate(SR);
        assert_eq!((layout.length, layout.step), (431 * 1024, 366 * 1024));
        let spans = layout.blocks(600_000);
        assert_eq!(spans, [BlockSpan { start: 0, len: 441_344 }, BlockSpan { start: 374_784, len: 225_216 }]);
        // A signal within one block is one block; one too short for any is none.
        assert_eq!(layout.blocks(400_000), [BlockSpan { start: 0, len: 400_000 }]);
        assert!(layout.blocks(MIN_BLOCK - 1).is_empty());
    }

    #[test]
    fn blocks_split_at_the_middle_of_the_widest_gap_between_attacks() {
        // The middle half of an overlap of 40000 samples from sample 100000: 110000..130000.
        let at = |samples: &[f64]| result(1, 0.0, &samples.iter().map(|s| s / SR).collect::<Vec<_>>());
        let split = |a: &BlockResult, b: &BlockResult| split_point(a, b, 100_000, 40_000, SR);
        assert_eq!(split(&at(&[]), &at(&[])), 120_000);
        // Attacks of either block count, those outside the middle half do not.
        assert_eq!(split(&at(&[112_000.0, 50_000.0]), &at(&[115_000.0, 125_000.0, 140_000.0])), 120_000);
        assert_eq!(split(&at(&[111_000.0]), &at(&[113_000.0])), 121_500);
    }

    #[test]
    fn the_splice_takes_each_block_up_to_its_split() {
        let n = 600_000;
        let layout = BlockLayout::for_rate(SR);
        let spans = layout.blocks(n);
        // No attack lies in the middle half of the overlap, so the blocks split at its middle:
        // sample 408064, grid point 4081, slice 398.
        let first = result(4414, 1.0, &[2.0, 9.8]);
        let second = result(2253, 2.0, &[0.1, 3.0]);
        let blocks =
            vec![PlacedBlock { span: spans[0], result: first }, PlacedBlock { span: spans[1], result: second }];
        let s = splice(blocks, n, SR, &layout);
        let attacks: Vec<f64> = s.separations.iter().map(|sp| sp.attack_time).collect();
        assert_eq!(attacks, [2.0, 3.0 + 374_784.0 / SR]);
        assert_eq!(s.curves.period.len(), 6001);
        assert!(s.curves.period[..4081].iter().all(|&p| p == 1.0) && s.curves.period[4081..].iter().all(|&p| p == 2.0));
        // Every slice is taken, the last one (starting at sample 599040) too.
        assert_eq!(s.slice_cents.len(), 586);
        assert!(s.slice_cents[..398].iter().all(|&c| c == 1.0) && s.slice_cents[398..].iter().all(|&c| c == 2.0));
        assert_eq!((s.curves.quality[0], s.curves.stable[0]), (1.0, true));
    }

    #[test]
    fn unvoiced_points_hold_the_last_voiced_period() {
        let curves = |quality: [f64; 5], stable: [bool; 5]| {
            let mut c = result(5, 0.0, &[]).curves;
            (c.period, c.quality, c.stable) = (vec![1.0, 2.0, 3.0, 4.0, 5.0], quality.to_vec(), stable.to_vec());
            c
        };
        let unstable_at_2 = [true, true, false, true, true];
        assert_eq!(fill_unvoiced(&curves([0.0, 0.5, 0.5, 0.5, 0.0], unstable_at_2), SR), [2.0, 2.0, 2.0, 4.0, 4.0]);
        assert_eq!(fill_unvoiced(&curves([0.0; 5], [true; 5]), SR), [(SR / UNVOICED_HZ); 5]);
    }
}
