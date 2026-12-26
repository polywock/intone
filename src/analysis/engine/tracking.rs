//! Pitch tracking over the candidate matrix: frame chains give voiced segments a pitch, which the
//! voice register then filters, before segments are matched to onsets and tiled over the block.

use super::pitch_matrix::{
    BINS_PER_OCTAVE, CandidateId, CandidatePool, KEEP, PitchMatrix, Register, SEMITONE_BINS, bin_of_hz, hz_of_bin,
};
use super::process::Block;
use super::segments::{
    Hysteresis, Segment, SegmentKind, SegmentPitch, SeparationMatch, VoicedSegmentation, voiced_segments,
};
use crate::dsp::{
    FirEdge, GRID_RATE, Passes, PoleEdge, grid_point, grid_time, nearest_index, smooth_cos, smooth_one_pole,
};
use crate::util::index::{clamped_range, clamped_slice, signed};

/// A candidate by position: frame and rank in that frame's list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node {
    frame: usize,
    rank: usize,
}

/// Candidates of neighboring frames link when their bins are closer than this (four semitones).
const MAX_LINK_BINS: i64 = 4 * SEMITONE_BINS as i64;
/// Winner chains shorter than this share of the longest are dropped.
const MIN_CHAIN_SHARE: f64 = 0.7;
/// A segment's pitch is anchored at a candidate better than this.
const MIN_ANCHOR_QUALITY: f64 = 0.4;
/// The pitch-synchronous loudness averages over this many periods: a little over two, so that
/// the window truncated to whole samples still spans two full periods.
const LOUDNESS_PERIODS: f64 = 2.1;

/// Top candidates per frame, each linked to the nearest-bin free candidate (within
/// [`MAX_LINK_BINS`]) of the next frame.
pub(super) struct ChainLinks<'a> {
    pool: &'a CandidatePool,
    lists: &'a [Vec<CandidateId>],
    /// `next[f][r]`: the rank in frame `f + 1` that candidate `r` of frame `f` links to.
    next: Vec<Vec<Option<usize>>>,
    /// `linked[f][r]`: whether a candidate of frame `f - 1` links to candidate `r` of frame `f`.
    linked: Vec<Vec<bool>>,
}

impl<'a> ChainLinks<'a> {
    pub(super) fn new(pool: &'a CandidatePool, lists: &'a [Vec<CandidateId>]) -> Self {
        let top = |l: &[CandidateId]| l.len().min(KEEP);
        let mut next: Vec<Vec<Option<usize>>> = lists.iter().map(|l| vec![None; top(l)]).collect();
        let mut linked: Vec<Vec<bool>> = lists.iter().map(|l| vec![false; top(l)]).collect();
        for f in 0..lists.len().saturating_sub(1) {
            let (here, there) = (&lists[f][..top(&lists[f])], &lists[f + 1][..top(&lists[f + 1])]);
            for (r, &a) in here.iter().enumerate() {
                let (mut best, mut best_d) = (None, MAX_LINK_BINS);
                for (s, &b) in there.iter().enumerate() {
                    let d = (pool[a].bin - pool[b].bin).abs();
                    if d < best_d && !linked[f + 1][s] {
                        best = Some(s);
                        best_d = d;
                    }
                }
                if let Some(s) = best {
                    next[f][r] = Some(s);
                    linked[f + 1][s] = true;
                }
            }
        }
        ChainLinks { pool, lists, next, linked }
    }

    fn id(&self, node: Node) -> CandidateId {
        self.lists[node.frame][node.rank]
    }

    fn next(&self, node: Node) -> Option<Node> {
        self.next[node.frame][node.rank].map(|rank| Node { frame: node.frame + 1, rank })
    }

    /// Whether the candidate is linked to neither neighboring frame.
    fn is_isolated(&self, node: Node) -> bool {
        self.next(node).is_none() && !self.linked[node.frame][node.rank]
    }

    /// The rank a winner chain continues with in the next frame: the winner it links to, or the
    /// runner-up when that is a one-frame detour between winners.
    fn continuation(&self, node: Node) -> Option<usize> {
        let next = self.next(node)?;
        if next.rank == 0 {
            return Some(0);
        }
        if next.rank == 1
            && let Some(n2) = self.next(next)
            && n2.rank == 0
            && let Some(n3) = self.next(n2)
            && n3.rank == 0
        {
            return Some(1);
        }
        None
    }

    /// The frames of `seg`: from the one nearest its start to the one 0.7 frames past its end.
    /// The casts saturate, so a time before the block is frame 0.
    fn frame_span(&self, seg: &Segment, step: f64) -> (usize, usize) {
        let first_frame = (seg.start / step).round() as usize;
        let end_frame = ((seg.end / step + 0.7) as usize).min(self.lists.len());
        (first_frame, end_frame)
    }

    /// The chains of frame winners over `seg`, at least [`MIN_CHAIN_SHARE`] as long as the longest
    /// closed one (or exactly as long, when that is 2 frames).
    fn winner_chains(&self, seg: &Segment, step: f64) -> Vec<Vec<Node>> {
        let (first_frame, end_frame) = self.frame_span(seg, step);
        let mut chains: Vec<Vec<Node>> = Vec::new();
        let mut current: Vec<Node> = Vec::new();
        let (mut pick, mut longest) = (0usize, 0usize);
        for f in first_frame..end_frame {
            let l = &self.lists[f];
            if l.is_empty() {
                continue;
            }
            let node = Node { frame: f, rank: pick.min(l.len() - 1) };
            current.push(node);
            let cont = self.continuation(node);
            pick = cont.unwrap_or(0);
            if cont.is_none() || f == end_frame - 1 {
                longest = longest.max(current.len());
                chains.push(std::mem::take(&mut current));
            }
        }
        // A chain left open by trailing empty frames is kept, but does not count toward the
        // longest.
        if !current.is_empty() {
            chains.push(current);
        }
        let min_len = if longest == 2 { longest } else { (longest as f64 * MIN_CHAIN_SHARE) as usize };
        chains.retain(|c| c.len() >= min_len);
        chains
    }
}

/// How a segment's pitch is read off its best chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PitchFrom {
    ChainMean,
    BestCandidate,
}

#[derive(Clone, Copy, Debug)]
struct ChosenPitch {
    /// The chain's best candidate, which anchors the pitch.
    node: Node,
    pitch: SegmentPitch,
}

/// Octave offsets in bins (an octave either way) that a chain is weighed against.
const OCTAVE_OFFSETS: [i64; 2] = [-60, 60];
/// A track follows the candidate nearest its pitch within this many bins (two semitones) from
/// one frame to the next.
const TRACK_BINS: i64 = 2 * SEMITONE_BINS as i64;

/// Candidates following `chain` moved by `offset` bins over `span`: in the chain's frames the
/// highest within [`TRACK_BINS`] of the moved bin; outward, from the last bin followed.
fn follow(links: &ChainLinks, chain: &[Node], offset: i64, span: (usize, usize)) -> Vec<Node> {
    let pool = links.pool;
    let (Some(head), Some(tail)) = (chain.first(), chain.last()) else { return Vec::new() };
    let at = |frame: usize, target: i64| {
        let l = &links.lists[frame];
        (0..l.len().min(KEEP))
            .filter(|&rank| (pool[l[rank]].bin - target).abs() <= TRACK_BINS)
            .max_by(|&a, &b| pool[l[a]].height.total_cmp(&pool[l[b]].height).then(b.cmp(&a)))
            .map(|rank| Node { frame, rank })
    };
    let mut nodes: Vec<Node> = chain.iter().filter_map(|n| at(n.frame, pool[links.id(*n)].bin + offset)).collect();
    // Outward from the chain's ends, each frame from the bin the previous one followed.
    let mut target = pool[links.id(*tail)].bin + offset;
    for frame in tail.frame + 1..span.1 {
        if let Some(n) = at(frame, target) {
            target = pool[links.id(n)].bin;
            nodes.push(n);
        }
    }
    let mut target = pool[links.id(*head)].bin + offset;
    for frame in (span.0..head.frame).rev() {
        if let Some(n) = at(frame, target) {
            target = pool[links.id(n)].bin;
            nodes.push(n);
        }
    }
    nodes.sort_unstable_by_key(|n| n.frame);
    nodes
}

/// The track of `seg` an octave from `chain` ([`follow`]) that holds more of the segment's frame
/// winners than the chain's own track, if any; on a tie, the first of [`OCTAVE_OFFSETS`].
///
/// A frame's winner is its best candidate by height (the AMDF quality tilted toward high pitches).
/// A period and its double score within that tilt, so winners alternate between octaves frame to
/// frame. Counted over the segment, they are steadier.
fn best_octave(seg: &Segment, step: f64, links: &ChainLinks, chain: &[Node]) -> Option<Vec<Node>> {
    let span = links.frame_span(seg, step);
    let winners = |nodes: &[Node]| nodes.iter().filter(|n| n.rank == 0).count();
    let own = winners(&follow(links, chain, 0, span));
    let mut best: Option<(Vec<Node>, usize)> = None;
    for offset in OCTAVE_OFFSETS {
        let nodes = follow(links, chain, offset, span);
        let votes = winners(&nodes);
        if votes > best.as_ref().map_or(own, |b| b.1) {
            best = Some((nodes, votes));
        }
    }
    best.map(|(nodes, _)| nodes)
}

/// The time constant (frames) of the quality smoothing chains are compared by.
const CHAIN_SMOOTHING: f64 = 3.0;

/// The peak of `chain`'s smoothed quality.
fn peak_quality(links: &ChainLinks, chain: &[Node]) -> f64 {
    let qs: Vec<f64> = chain.iter().map(|n| links.pool[links.id(*n)].quality).collect();
    let smoothed = smooth_one_pole(&qs, CHAIN_SMOOTHING, PoleEdge::Hold, Passes::ForwardBackward);
    smoothed.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// The only chain, or of several the first whose [`peak_quality`] is highest (and above 0).
fn best_chain<'c>(links: &ChainLinks, chains: &'c [Vec<Node>]) -> Option<&'c [Node]> {
    match chains {
        [] => None,
        [only] => Some(only),
        _ => {
            let (mut best, mut best_q) = (None, 0.0);
            for ch in chains {
                let m = peak_quality(links, ch);
                if m > best_q {
                    best_q = m;
                    best = Some(ch.as_slice());
                }
            }
            best
        }
    }
}

/// The pitch of `seg`: from the [`best_chain`], anchored at its best candidate above
/// [`MIN_ANCHOR_QUALITY`]. [`PitchFrom::BestCandidate`] also picks the octave with most frame
/// winners ([`best_octave`]).
fn segment_pitch(seg: &Segment, step: f64, links: &ChainLinks, from: PitchFrom) -> Option<ChosenPitch> {
    let pool = links.pool;
    let chains = links.winner_chains(seg, step);
    let best = best_chain(links, &chains)?;
    #[cfg(test)]
    if from == PitchFrom::BestCandidate {
        note_chains(seg, links, &chains, best);
        debug_chains(seg, step, links, &chains, best);
    }
    // The segment's octave: the chain's, or an octave either way, whichever holds most of the
    // frame winners.
    let track = match from {
        PitchFrom::ChainMean => None,
        PitchFrom::BestCandidate => best_octave(seg, step, links, best),
    };
    let quality = |n: &Node| pool[links.id(*n)].quality;
    let (mut chosen, mut max_q) = (None, MIN_ANCHOR_QUALITY);
    for n in track.as_deref().unwrap_or(best) {
        if quality(n) > max_q {
            max_q = quality(n);
            chosen = Some(*n);
        }
    }
    let node = chosen?;
    let bin = match from {
        PitchFrom::ChainMean => {
            let total: i64 = best.iter().map(|n| pool[links.id(*n)].bin).sum();
            total as f64 / best.len() as f64
        }
        PitchFrom::BestCandidate => pool[links.id(node)].bin as f64,
    };
    let f0 = hz_of_bin(bin, BINS_PER_OCTAVE);
    Some(ChosenPitch { node, pitch: SegmentPitch { f0, anchor: node.frame as f64 * step } })
}

/// Test oracle: notes the best chain of `seg` and the runner-up (mean bin, peak quality).
#[cfg(test)]
fn note_chains(seg: &Segment, links: &ChainLinks, chains: &[Vec<Node>], best: &[Node]) {
    let peak = |ch: &[Node]| peak_quality(links, ch);
    let mean_bin = |ch: &[Node]| ch.iter().map(|n| links.pool[links.id(*n)].bin as f64).sum::<f64>() / ch.len() as f64;
    let mut others: Vec<&[Node]> = chains.iter().map(Vec::as_slice).filter(|c| !std::ptr::eq(*c, best)).collect();
    others.sort_by(|a, b| peak(b).total_cmp(&peak(a)));
    super::oracle::note("chains_a", [seg.start, chains.len() as f64, mean_bin(best), peak(best)]);
    let (b2, q2) = others.first().map_or((0.0, 0.0), |c| (mean_bin(c), peak(c)));
    super::oracle::note("chains_b", [seg.start, b2, q2, best.len() as f64]);
}

/// Test diagnostic: prints the chains and the frames' candidates of a segment inside
/// `NOTEBEND_DEBUG_CHAINS` (`from,to` seconds of the block) when it is set.
#[cfg(test)]
fn debug_chains(seg: &Segment, step: f64, links: &ChainLinks, chains: &[Vec<Node>], best: &[Node]) {
    let Ok(w) = std::env::var("NOTEBEND_DEBUG_CHAINS") else { return };
    let v: Vec<f64> = w.split(',').map(|x| x.parse().unwrap()).collect();
    if seg.end < v[0] || v[1] < seg.start {
        return;
    }
    let pool = links.pool;
    eprintln!("chains: seg {:.4}-{:.4}: {} chains", seg.start, seg.end, chains.len());
    for ch in chains {
        let desc: Vec<String> = ch
            .iter()
            .map(|n| {
                let c = &pool[links.id(*n)];
                format!("{}:{}r{}q{:.2}", n.frame, c.bin, n.rank, c.quality)
            })
            .collect();
        let mark = if std::ptr::eq(ch.as_slice(), best) { "*" } else { " " };
        eprintln!("chains: {mark} {}", desc.join(" "));
    }
    let (first, end) = links.frame_span(seg, step);
    for (f, l) in links.lists.iter().enumerate().take(end).skip(first) {
        let desc: Vec<String> = l
            .iter()
            .take(KEEP)
            .map(|&id| format!("{}/h{:.3}/q{:.3}", pool[id].bin, pool[id].height, pool[id].quality))
            .collect();
        eprintln!("chains:   frame {f} ({:.3} s): {}", f as f64 * step, desc.join("  "));
    }
}

/// Per frame, the mean magnitude over [`LOUDNESS_PERIODS`] periods of the frame's best pitch (the
/// previous one in frames without candidates), smoothed.
fn pitch_synchronous_loudness(
    pool: &CandidatePool,
    lists: &[Vec<CandidateId>],
    block: &Block,
    center_hz: f64,
) -> Vec<f64> {
    let mut amp = vec![0.0; lists.len()];
    let mut b = bin_of_hz(center_hz);
    for (f, (l, a)) in lists.iter().zip(amp.iter_mut()).enumerate() {
        if let Some(&first) = l.first() {
            b = pool[first].bin;
        }
        let period = block.sr / hz_of_bin(b as f64, BINS_PER_OCTAVE);
        let half = (period * LOUDNESS_PERIODS) as i64 / 2;
        let pos = nearest_index(f as f64 * block.frame_step, block.sr);
        let w = clamped_slice(block.samples, pos - half, pos + half);
        if !w.is_empty() {
            let sum: f64 = w.iter().map(|v| v.abs()).sum();
            *a = sum / w.len() as f64;
        }
    }
    smooth_one_pole(&amp, 4.0, PoleEdge::Zero, Passes::Forward)
}

/// Linear interpolation of `values`, `step` seconds apart from time 0, onto the `n_points` of the
/// analysis grid (zeros with fewer than two values).
fn frames_to_grid(values: &[f64], step: f64, n_points: usize) -> Vec<f64> {
    let n_frames = values.len();
    let mut out = vec![0.0; n_points];
    if n_frames >= 2 {
        for (g, o) in out.iter_mut().enumerate() {
            let pos = g as f64 / GRID_RATE / step;
            // Past the second-to-last frame, the last value holds.
            let (i, frac) = if pos as usize > n_frames - 2 { (n_frames - 2, 1.0) } else { (pos as usize, pos.fract()) };
            *o = values[i] + frac * (values[i + 1] - values[i]);
        }
    }
    out
}

/// A voiced span of the first, coarse track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PitchedSpan {
    /// Seconds.
    pub(super) start: f64,
    pub(super) end: f64,
    /// Hz.
    pub(super) f0: f64,
}

/// Coarse first track: voiced spans, and the winners' quality below the register's high edge on
/// the analysis grid.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FirstTrack {
    pub(super) spans: Vec<PitchedSpan>,
    pub(super) quality: Vec<f64>,
}

/// The quality of each frame's best candidate below bin `b_up` (0 without one).
fn winner_quality(m: &PitchMatrix, b_up: i64) -> Vec<f64> {
    m.lists.iter().map(|l| l.iter().find(|&&c| m.pool[c].bin < b_up).map_or(0.0, |&c| m.pool[c].quality)).collect()
}

/// First track of `block` from its candidates `m` and its register.
pub(super) fn first_track(block: &Block, register: &Register, level: f64, m: &PitchMatrix) -> FirstTrack {
    let step = block.frame_step;
    let b_up = bin_of_hz(register.high_edge);
    let below: Vec<Vec<CandidateId>> =
        m.lists.iter().map(|l| l.iter().copied().filter(|&c| m.pool[c].bin < b_up).collect()).collect();
    let amp = pitch_synchronous_loudness(&m.pool, &below, block, register.center);
    let q = smooth_cos(&winner_quality(m, b_up), 2.0, FirEdge::Hold);
    let center = register.center;
    let min_dur = (3.0 / center).max(0.02);
    let threshold = level * 0.04;
    let settings = VoicedSegmentation {
        hysteresis: Hysteresis { min_dur, on: 0.75, min_peak: 1.0, threshold, t_short: 0.0, t_long: 8.0 },
        quality_factor: 0.6,
        t_presmooth: 0.0,
        t_q: 5.0,
    };
    let segs = voiced_segments(1.0 / step, &settings, &amp, None, &q);
    let links = ChainLinks::new(&m.pool, &below);
    // A segment without a pitch of its own takes its predecessor's (the register center at first).
    let mut prev = register.center;
    let spans = segs
        .iter()
        .map(|s| {
            prev = segment_pitch(s, step, &links, PitchFrom::ChainMean).map_or(prev, |c| c.pitch.f0);
            PitchedSpan { start: s.start, end: s.end, f0: prev }
        })
        .collect();
    FirstTrack { spans, quality: frames_to_grid(&q, step, block.n_points) }
}

/// Quality a short segment needs (out-of-register: less [`OUT_OF_REGISTER_PENALTY`]).
const CONFIDENT_QUALITY: f64 = 0.65;
/// Quality an out-of-register pitch loses per octave outside the register.
const OUT_OF_REGISTER_PENALTY: f64 = 0.1;
/// Segments shorter than this (seconds) need a confident, linked pitch to be kept.
const MIN_FREE_DUR_S: f64 = 0.05;

/// Pitches each segment and keeps those inside the register. Outside it, keeps long segments good
/// enough (re-pitched to the frame's best in-register candidate), and short ones only if confident
/// and linked.
pub(super) fn filter_by_register(
    step: f64,
    register: &Register,
    segs: Vec<Segment>,
    links: &ChainLinks,
) -> Vec<Segment> {
    let pool = links.pool;
    let b_center = bin_of_hz(register.center);
    let (b_lo, b_up) = (bin_of_hz(register.low_edge), bin_of_hz(register.high_edge));
    let in_register_pitch = |frame: usize| {
        let (mut best_q, mut best) = (0.0, None);
        for &c in &links.lists[frame] {
            let c = &pool[c];
            if c.bin < b_up && b_lo < c.bin && best_q < c.quality {
                best_q = c.quality;
                best = Some(c.bin);
            }
        }
        best.map(|bin| hz_of_bin(bin as f64, BINS_PER_OCTAVE))
    };
    // The pitch a segment is kept with, if it is kept.
    let kept_pitch = |s: &Segment| {
        let ChosenPitch { node, mut pitch } = segment_pitch(s, step, links, PitchFrom::BestCandidate)?;
        let e = &pool[links.id(node)];
        let long = s.end - s.start >= MIN_FREE_DUR_S;
        let outside = if e.bin > b_up {
            e.bin - b_center
        } else if e.bin < b_lo {
            b_center - e.bin
        } else {
            0
        };
        if outside <= 0 {
            return (long || (e.quality >= CONFIDENT_QUALITY && !links.is_isolated(node))).then_some(pitch);
        }
        if !long {
            return None;
        }
        let penalty = outside as f64 / BINS_PER_OCTAVE * OUT_OF_REGISTER_PENALTY;
        if e.quality - penalty < CONFIDENT_QUALITY {
            pitch.f0 = in_register_pitch(e.frame)?;
        }
        Some(pitch)
    };
    segs.into_iter()
        .filter_map(|mut s| {
            s.pitch = Some(kept_pitch(&s)?);
            Some(s)
        })
        .collect()
}

/// How the pitched segments are matched to onsets and extended to tile the block.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tiling<'a> {
    pub(super) matching: SeparationMatch<'a>,
    /// Seconds between pitch frames.
    pub(super) step: f64,
    pub(super) energy: &'a [f64],
}

impl Tiling<'_> {
    /// Where `cur` hands over to `next`: the start of `next`'s separation, `next`'s start when they
    /// (nearly) touch, else the energy minimum between them.
    fn handover(&self, cur: &Segment, next: &Segment) -> f64 {
        if let Some(sep) = next.separation {
            return self.matching.store[sep].start_time;
        }
        if next.start - cur.end < 0.01 {
            return next.start;
        }
        let (a, b) = (grid_point(cur.end), grid_point(next.start));
        let (mut k, mut best) = (a, f64::INFINITY);
        let points = clamped_range(a, b, self.energy.len());
        for (j, &v) in points.clone().zip(&self.energy[points]) {
            if v < best {
                best = v;
                k = signed(j);
            }
        }
        grid_time(k)
    }
}

/// Matches segment starts to separations and extends the segments to tile the block, re-pitching
/// any whose anchor no longer lies inside it.
pub(super) fn tile_segments(tiling: &Tiling, segs: &mut [Segment], links: &ChainLinks) {
    tiling.matching.assign(&mut segs.iter_mut().collect::<Vec<_>>(), SegmentKind::Pitched);
    let dur = tiling.matching.dur;
    let mut prev_end = 0.0f64;
    for i in 0..segs.len() {
        let ext_end = segs.get(i + 1).map_or(dur, |next| tiling.handover(&segs[i], next));
        let s = &mut segs[i];
        s.ext_start = prev_end;
        s.ext_end = ext_end;
        s.start = s.start.max(prev_end);
        s.end = s.end.min(ext_end);
        if s.pitch.is_none_or(|p| p.anchor < s.start || s.end < p.anchor) {
            s.pitch = segment_pitch(s, tiling.step, links, PitchFrom::BestCandidate).map(|c| c.pitch);
        }
        prev_end = ext_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::pitch_matrix::PitchCandidate;
    use crate::analysis::engine::sep_store::SepStore;
    use crate::util::Arena;

    /// A candidate matrix from per-frame lists of (bin, quality), best first.
    fn matrix(frames: &[&[(i64, f64)]]) -> PitchMatrix {
        let mut pool = Arena::new();
        let lists = frames
            .iter()
            .enumerate()
            .map(|(frame, cands)| {
                let mut alloc =
                    |&(bin, quality): &(i64, f64)| pool.alloc(PitchCandidate { frame, bin, height: quality, quality });
                cands.iter().map(&mut alloc).collect()
            })
            .collect();
        PitchMatrix { pool, lists }
    }

    fn chain_bins(m: &PitchMatrix, links: &ChainLinks, seg: &Segment) -> Vec<Vec<i64>> {
        let chains = links.winner_chains(seg, 1.0);
        chains.iter().map(|c| c.iter().map(|&n| m.pool[links.id(n)].bin).collect()).collect()
    }

    #[test]
    fn candidates_link_to_the_nearest_free_bin_of_the_next_frame() {
        let m = matrix(&[&[(100, 0.9), (200, 0.5)], &[(105, 0.9), (300, 0.5)], &[(104, 0.9)]]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        assert_eq!(links.next(Node { frame: 0, rank: 0 }), Some(Node { frame: 1, rank: 0 }));
        // 200 is 95 bins from 105 and 100 from 300: no link, and nothing links to it.
        assert_eq!(links.next(Node { frame: 0, rank: 1 }), None);
        assert!(links.is_isolated(Node { frame: 0, rank: 1 }));
        // 300 is linked from nowhere but has no next either; 105 is taken by the better 100.
        assert!(links.is_isolated(Node { frame: 1, rank: 1 }));
        assert!(!links.is_isolated(Node { frame: 2, rank: 0 }));
    }

    #[test]
    fn winner_chains_follow_the_winners_through_one_frame_detours() {
        // Winners at bin 100 for frames 0..6, but frame 3's winner jumps to 300 while its runner-up
        // stays at 101; then bin 200 for frames 6..10.
        let steady: &[(i64, f64)] = &[(100, 0.9)];
        let detour: &[(i64, f64)] = &[(300, 0.9), (101, 0.8)];
        let high: &[(i64, f64)] = &[(200, 0.9)];
        let m = matrix(&[steady, steady, steady, detour, steady, steady, high, high, high, high]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        // The segment reaches frame 9 (its end plus 0.7 frames).
        let seg = Segment::new(0.0, 9.5, SegmentKind::Pitched);
        assert_eq!(chain_bins(&m, &links, &seg), [vec![100, 100, 100, 101, 100, 100], vec![200; 4]]);
        // Chains shorter than 70% of the longest are left out.
        let m = matrix(&[steady, steady, steady, steady, steady, steady, high, high]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        assert_eq!(chain_bins(&m, &links, &Segment::new(0.0, 7.0, SegmentKind::Pitched)), [vec![100; 6]]);
    }

    #[test]
    fn a_segment_takes_the_pitch_of_its_best_chain_at_its_best_candidate() {
        let good: &[(i64, f64)] = &[(120, 0.6)];
        let best: &[(i64, f64)] = &[(120, 0.95)];
        let weak: &[(i64, f64)] = &[(240, 0.3)];
        let m = matrix(&[good, best, good, weak, weak, weak]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        let seg = Segment::new(0.0, 5.0, SegmentKind::Pitched);
        let chosen = segment_pitch(&seg, 1.0, &links, PitchFrom::BestCandidate).unwrap();
        assert_eq!(chosen.node, Node { frame: 1, rank: 0 });
        assert_eq!(chosen.pitch, SegmentPitch { f0: hz_of_bin(120.0, BINS_PER_OCTAVE), anchor: 1.0 });
        // No candidate above 0.4: no pitch.
        let m = matrix(&[weak, weak, weak]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        assert!(
            segment_pitch(&Segment::new(0.0, 2.0, SegmentKind::Pitched), 1.0, &links, PitchFrom::ChainMean).is_none()
        );
    }

    /// Five frames won an octave up and four an octave down: the octave with more winners is kept.
    #[test]
    fn a_segment_takes_the_octave_with_the_most_support_over_its_frames() {
        let upper: &[(i64, f64)] = &[(220, 0.86), (160, 0.70)];
        let lower: &[(i64, f64)] = &[(160, 0.92), (220, 0.85)];
        let m = matrix(&[upper, upper, upper, upper, upper, lower, lower, lower, lower]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        let seg = Segment::new(0.0, 8.5, SegmentKind::Pitched);
        assert_eq!(chain_bins(&m, &links, &seg), [vec![220; 5], vec![160; 4]]);
        let chosen = segment_pitch(&seg, 1.0, &links, PitchFrom::BestCandidate).unwrap();
        assert_eq!(chosen.pitch.f0, hz_of_bin(220.0, BINS_PER_OCTAVE));
        assert_eq!(m.pool[links.id(chosen.node)].bin, 220);
    }

    #[test]
    fn the_octave_with_more_frame_winners_wins_and_a_tie_keeps_the_chain() {
        let seg = Segment::new(0.0, 6.5, SegmentKind::Pitched);
        let pitch = |m: &PitchMatrix| {
            let links = ChainLinks::new(&m.pool, &m.lists);
            let c = segment_pitch(&seg, 1.0, &links, PitchFrom::BestCandidate).unwrap();
            (m.pool[links.id(c.node)].bin, c.pitch.anchor)
        };
        // Three winners on each octave: the chain whose quality peaks higher keeps its own.
        let a: &[(i64, f64)] = &[(220, 0.80), (160, 0.75)];
        let b: &[(i64, f64)] = &[(160, 0.90), (220, 0.70)];
        assert_eq!(pitch(&matrix(&[a, a, a, b, b, b])), (160, 3.0));
        // Four winners an octave above beat three of the chain, whose quality peaks higher.
        let up = |bin: i64, q: f64| [(bin, q), (bin - 60, 0.6)];
        let (u0, u1, u2, u3) = (up(214, 0.80), up(219, 0.85), up(224, 0.82), up(229, 0.81));
        assert_eq!(pitch(&matrix(&[&u0, &u1, &u2, &u3, b, b, b])), (219, 1.0));
        // A frame won an octave above, alone, does not outvote the chain.
        let lone: &[(i64, f64)] = &[(225, 0.95)];
        assert_eq!(pitch(&matrix(&[lone, b, b, b, b, b])), (160, 1.0));
        // An octave below counts the same way.
        let low: &[(i64, f64)] = &[(100, 0.85), (160, 0.80)];
        assert_eq!(pitch(&matrix(&[low, low, low, low, b, b, b])).0, 100);
    }

    #[test]
    fn segments_tile_the_block_handing_over_at_the_energy_minimum() {
        let frame: &[(i64, f64)] = &[(120, 0.9)];
        let m = matrix(&[frame; 4]);
        let links = ChainLinks::new(&m.pool, &m.lists);
        let store = SepStore::new();
        let matching = SeparationMatch { store: &store, separations: &[], min_strength: 0.7, window: 0.07, dur: 1.0 };
        // The energy is lowest at point 260 (0.59 s) between the two segments.
        let energy: Vec<f64> = (0..441).map(|g| if g == 260 { 0.1 } else { 1.0 }).collect();
        let tiling = Tiling { matching, step: 0.25, energy: &energy };
        let pitched = |start: f64, end: f64, anchor: f64| Segment {
            pitch: Some(SegmentPitch { f0: 200.0, anchor }),
            ..Segment::new(start, end, SegmentKind::Pitched)
        };
        let mut segs = [pitched(0.1, 0.5, 0.25), pitched(0.7, 0.9, 0.75)];
        tile_segments(&tiling, &mut segs, &links);
        let extents: Vec<(f64, f64)> = segs.iter().map(|s| (s.ext_start, s.ext_end)).collect();
        assert_eq!(extents, [(0.0, grid_time(260)), (grid_time(260), 1.0)]);
        // The anchors stay inside the segments, so the pitches stay.
        assert!(segs.iter().all(|s| s.pitch.is_some_and(|p| p.f0 == 200.0)));
    }
}
