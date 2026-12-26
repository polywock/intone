//! Splits the source into a principal signal and one sibilant signal per run of notes with kept
//! sibilants. Edge sibilants take the shelved source, wholly sibilant or silent notes the
//! unfiltered source. Sibilant signals are subtracted from the principal.

use super::channels::Channels;
use super::model::{ModelElement, SibilantSignal};
use crate::dsp::{Shelf, ShelfKind};
use crate::util::index::{clamped_range, index_of, signed};
use crate::util::par;

/// Low shelf keeping the sibilant highs of start and end sibilants: 18 dB cut below 2 kHz.
const SIBILANT_SHELF: Shelf = Shelf { kind: ShelfKind::Low, gain_db: -18.0, corner_hz: 2000.0, q: 0.8 };
/// Region fades (s): short at an edge to silence or principal, long next to a sibilant.
const FADE_SHORT_S: f64 = 0.002;
const FADE_LONG_S: f64 = 0.01;

fn fade_samples(sr: f64, seconds: f64) -> i64 {
    (sr * seconds).round() as i64
}

/// What a region takes from the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegionKind {
    /// A start or end sibilant: the shelved source, faded in and out.
    Edge,
    /// Unfiltered source; beside a neighbor's sibilant it fades from the shelved source, not silence.
    Whole { crossfade_in: bool, crossfade_out: bool },
}

/// A span of a note, in source samples, that goes to the sibilant signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Region {
    kind: RegionKind,
    start: i64,
    end: i64,
    fade_in_end: i64,
    fade_out_start: i64,
}

/// What a neighbor has at the edge it shares with a note.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NeighborEdge {
    /// No neighbor, or no sibilant at the edge.
    Plain,
    /// The neighbor is wholly sibilant.
    Whole,
    /// The neighbor's sibilant touches the edge (and the neighbor is not wholly sibilant).
    Sibilant,
}

impl NeighborEdge {
    fn of(neighbor: Option<&ModelElement>, sibilant_at_edge: impl Fn(&ModelElement) -> bool) -> NeighborEdge {
        match neighbor {
            Some(n) if n.wholly_sibilant() => NeighborEdge::Whole,
            Some(n) if sibilant_at_edge(n) => NeighborEdge::Sibilant,
            _ => NeighborEdge::Plain,
        }
    }
}

/// The sibilants next to a note: its neighbors' that touch it.
#[derive(Clone, Copy, Debug)]
struct Neighbors {
    /// The previous note's end.
    prev: NeighborEdge,
    /// The next note's start.
    next: NeighborEdge,
}

impl Neighbors {
    fn of(elements: &[ModelElement], i: usize) -> Neighbors {
        let prev = i.checked_sub(1).map(|p| &elements[p]);
        let next = elements.get(i + 1);
        Neighbors {
            prev: NeighborEdge::of(prev, |p| p.tail_sibilant_start().is_some()),
            next: NeighborEdge::of(next, |n| n.head_sibilant_end().is_some()),
        }
    }
}

/// Fade lengths in samples, of [`FADE_SHORT_S`] and [`FADE_LONG_S`].
#[derive(Clone, Copy, Debug)]
struct FadeLengths {
    short: i64,
    long: i64,
}

/// The regions of element `i` that go to its sibilant signal.
fn sibilant_regions(elements: &[ModelElement], i: usize, sr: f64) -> Vec<Region> {
    let e = &elements[i];
    let neighbors = Neighbors::of(elements, i);
    let fades = FadeLengths { short: fade_samples(sr, FADE_SHORT_S), long: fade_samples(sr, FADE_LONG_S) };
    if e.wholly_sibilant() || e.silent {
        vec![whole_region(e, neighbors, fades)]
    } else {
        edge_regions(e, neighbors, fades)
    }
}

/// The region of a wholly sibilant or silent note: all of it.
fn whole_region(e: &ModelElement, neighbors: Neighbors, fades: FadeLengths) -> Region {
    let Neighbors { prev, next } = neighbors;
    let (start, end) = (e.start, e.end());
    // Fades take at most a quarter of the note.
    let quarter = e.len / 4;
    // No fade against a wholly sibilant neighbor, a long one against a neighbor's sibilant.
    let edge_fade = |edge: NeighborEdge| {
        let fade = match edge {
            NeighborEdge::Whole => 0,
            NeighborEdge::Sibilant => fades.long,
            NeighborEdge::Plain => fades.short,
        };
        fade.min(quarter)
    };
    Region {
        kind: RegionKind::Whole {
            crossfade_in: prev == NeighborEdge::Sibilant,
            crossfade_out: next == NeighborEdge::Sibilant,
        },
        start,
        end,
        fade_in_end: start + edge_fade(prev),
        fade_out_start: end - edge_fade(next),
    }
}

/// The regions of a note's start and end sibilants, each with a long fade into the note.
fn edge_regions(e: &ModelElement, neighbors: Neighbors, fades: FadeLengths) -> Vec<Region> {
    let Neighbors { prev, next } = neighbors;
    let (start, end) = (e.start, e.end());
    // Fades take at most a quarter of the note.
    let quarter = e.len / 4;
    let mut regions = Vec::new();
    let inner_fade = fades.long.min(quarter);
    if let Some(head_end) = e.head_sibilant_end() {
        let fade_in = (if prev == NeighborEdge::Plain { fades.short } else { 0 }).min(quarter);
        let region_end = end.min(start + head_end + fades.long);
        regions.push(Region {
            kind: RegionKind::Edge,
            start,
            end: region_end,
            fade_in_end: start + fade_in,
            fade_out_start: region_end - inner_fade,
        });
    }
    if let Some(tail_start) = e.tail_sibilant_start() {
        let fade_out = (if next == NeighborEdge::Plain { fades.short } else { 0 }).min(quarter);
        let region_start = start.max(start + tail_start - fades.long);
        regions.push(Region {
            kind: RegionKind::Edge,
            start: region_start,
            end,
            fade_in_end: region_start + inner_fade,
            fade_out_start: end - fade_out,
        });
    }
    regions
}

/// The sibilant signal over `r`, from the region's source and shelved samples.
fn region_values(r: &Region, source: &[f32], filtered: &[f32]) -> Vec<f32> {
    let (crossfade_in, crossfade_out) = match r.kind {
        RegionKind::Whole { crossfade_in, crossfade_out } => (crossfade_in, crossfade_out),
        RegionKind::Edge => (false, false),
    };
    let fade_in_len = (r.fade_in_end - r.start) as f32;
    let fade_out_len = (r.end - r.fade_out_start) as f32;
    (r.start..r.end)
        .enumerate()
        .map(|(j, n)| {
            let (src, filt) = (source[j], filtered[j]);
            // Fade weight, and whether the fade is a crossfade.
            let fade = if n < r.fade_in_end && fade_in_len >= 1.0 {
                Some((j as f32 / fade_in_len, crossfade_in))
            } else if n > r.fade_out_start && fade_out_len >= 1.0 {
                Some((1.0f32 - ((n - r.fade_out_start) as f32 / fade_out_len), crossfade_out))
            } else {
                None
            };
            match (r.kind, fade) {
                (RegionKind::Edge, Some((w, _))) => w * filt,
                (RegionKind::Edge, None) => filt,
                (RegionKind::Whole { .. }, Some((w, true))) => filt + w * (src - filt),
                (RegionKind::Whole { .. }, Some((w, false))) => w * src,
                (RegionKind::Whole { .. }, None) => src,
            }
        })
        .collect()
}

/// Runs of consecutive elements whose sibilants are kept, as element indices.
fn sibilant_runs(elements: &[ModelElement]) -> Vec<Vec<usize>> {
    let mut runs = Vec::new();
    let mut first = 0;
    for chunk in elements.chunk_by(|a, b| a.sibilants_kept == b.sibilants_kept) {
        if chunk[0].sibilants_kept {
            runs.push((first..first + chunk.len()).collect());
        }
        first += chunk.len();
    }
    runs
}

/// The empty sibilant signals of `source`, one per run, and the signal of each element (if any).
fn empty_signals(source: &Channels, sr: f64, elements: &[ModelElement]) -> (Vec<SibilantSignal>, Vec<Option<usize>>) {
    let long_fade = fade_samples(sr, FADE_LONG_S);
    let mut signals: Vec<SibilantSignal> = Vec::new();
    let mut owner: Vec<Option<usize>> = vec![None; elements.len()];
    for run in sibilant_runs(elements) {
        let (first, last) = (&elements[run[0]], &elements[run[run.len() - 1]]);
        let start = first.start;
        // A run that ends in a note with only a start sibilant stops just after that sibilant.
        let end = if !last.silent && !last.wholly_sibilant() && last.tail_sibilant_start().is_none() {
            last.start + long_fade + last.head_sibilant_end().unwrap_or(0)
        } else {
            last.end()
        };
        for &i in &run {
            owner[i] = Some(signals.len());
        }
        signals.push(SibilantSignal {
            start,
            elements: run,
            channels: Channels::zeros(source.n_channels(), index_of(end - start)),
        });
    }
    (signals, owner)
}

/// Adds `values`, which start at source sample `start`, to `signal` (starting at `signal_start`)
/// where the two overlap.
fn add_overlap(signal: &mut [f32], signal_start: i64, start: i64, values: &[f32]) {
    // The overlap, in the signal's and in the values' indices.
    let at = start - signal_start;
    let into = clamped_range(at, at + signed(values.len()), signal.len());
    let from = clamped_range(-at, signed(signal.len()) - at, values.len());
    for (t, &val) in signal[into].iter_mut().zip(&values[from]) {
        *t += val;
    }
}

/// The principal signal and the sibilant signals of `source`.
pub(super) fn decompose(source: &Channels, sr: f64, elements: &[ModelElement]) -> (Channels, Vec<SibilantSignal>) {
    if !elements.iter().any(|e| e.sibilants_kept) {
        return (source.clone(), Vec::new());
    }
    let (mut signals, owner) = empty_signals(source, sr, elements);
    // The sibilant signal and the regions of each element that has one, in element order.
    let regions: Vec<(usize, Vec<Region>)> =
        owner.iter().enumerate().filter_map(|(i, own)| own.map(|s| (s, sibilant_regions(elements, i, sr)))).collect();
    let mut principal = source.clone();
    let shelved = par::map(source.n_channels(), |ch| SIBILANT_SHELF.apply_to_audio(source.channel(ch), sr));
    for (ch, shelved) in shelved.iter().enumerate() {
        let source = source.channel(ch);
        let principal = principal.channel_mut(ch);
        for (s, element_regions) in &regions {
            let signal = &mut signals[*s];
            let signal_start = signal.start;
            let signal = signal.channels.channel_mut(ch);
            for r in element_regions {
                let span = index_of(r.start)..index_of(r.end);
                let v = region_values(r, &source[span.clone()], &shelved[span.clone()]);
                add_overlap(signal, signal_start, r.start, &v);
                for (p, &val) in principal[span].iter_mut().zip(&v) {
                    *p -= val;
                }
            }
        }
    }
    (principal, signals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::Sibilance;

    fn element(start: i64, len: i64, sibilance: Sibilance, kept: bool) -> ModelElement {
        ModelElement { sibilance, sibilants_kept: kept, ..ModelElement::plain(start, len, Some(6000.0)) }
    }

    #[test]
    fn the_principal_and_sibilant_signals_add_up_to_the_source() {
        let sr = 44100.0;
        let edges = |head_end, tail_start| Sibilance::Edges { head_end, tail_start };
        // Runs of both-sibilant, wholly sibilant and head-only notes; then one whose sibilants go,
        // and a silence.
        let elements = vec![
            element(0, 4000, edges(Some(600), Some(3200)), true),
            element(4000, 3000, Sibilance::Whole, true),
            element(7000, 5000, edges(Some(900), None), true),
            element(12000, 3000, edges(Some(500), Some(2000)), false),
            ModelElement { silent: true, ..element(15000, 2000, Sibilance::None, true) },
        ];
        let n = 17000;
        let mut rng = notebend_testkit::XorShift64::new(11);
        let mut source = Channels::zeros(2, n);
        for ch in 0..2 {
            source.channel_mut(ch).iter_mut().for_each(|v| *v = rng.signed() as f32 * 0.5);
        }
        let (principal, signals) = decompose(&source, sr, &elements);
        assert_eq!(signals.iter().map(|s| s.elements.clone()).collect::<Vec<_>>(), [vec![0, 1, 2], vec![4]]);
        // The first run stops just after the head sibilant of its last note.
        let (fade, short) = (index_of(fade_samples(sr, FADE_LONG_S)), index_of(fade_samples(sr, FADE_SHORT_S)));
        assert_eq!(signals[0].channels.frames(), 7000 + 900 + fade);
        for ch in 0..2 {
            let mut sum = principal.channel(ch).to_vec();
            for s in &signals {
                let at = index_of(s.start);
                for (j, &v) in s.channels.channel(ch).iter().enumerate() {
                    sum[at + j] += v;
                }
            }
            let worst = sum.iter().zip(source.channel(ch)).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 1e-6, "channel {ch}: {worst} off the source");
        }
        // Note with sibilants off: all principal. Wholly sibilant note and silence: all sibilant,
        // inside their fades.
        assert_eq!(&principal.channel(0)[12000..15000], &source.channel(0)[12000..15000]);
        assert!(principal.channel(0)[4000 + fade..7000 - fade].iter().all(|&v| v == 0.0));
        assert!(principal.channel(0)[15000 + fade..17000 - short].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn without_kept_sibilants_the_source_is_all_principal() {
        let source = Channels::zeros(1, 100);
        let (principal, signals) = decompose(&source, 44100.0, &[element(0, 100, Sibilance::Whole, false)]);
        assert_eq!((principal.frames(), signals.len()), (100, 0));
    }
}
