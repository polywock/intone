//! Segment planning: picks the overall tempo, covers the timeline with pieces of the best-scoring
//! ranges, merges seamless joins, splits at tempo changes and trims to where there is salience.

use super::arena::{TrackerArena, UpperEnd};
use super::candidates::{LAG_HIST_BINS, LAG_HIST_SMOOTHING_S, MAX_PERIOD_S, lag_bins_per_s};
use super::courses::{BlockChoice, PeriodTracks};
use super::math::{continued_fraction, folded_ratio, ratio_closeness};
use super::types::{BLOCKS_PER_SECOND, BeatId, Peak, PeriodId, RangeId, Subdivision};
use crate::dsp::{FirEdge, first_max, first_max_by, smooth_hann};
use crate::error::{Error, Result};
use std::cmp::Ordering;

/// The overall tempo when the periods give none, in BPM.
const FALLBACK_BPM: f64 = 80.0;
/// The cover gives up after this many rounds of gap filling.
const MAX_COVER_ROUNDS: usize = 100_000;
/// Tempo changes within this many seconds of a segment's ends do not split it.
const SPLIT_MARGIN_S: f64 = 1.6;
/// Half-width (blocks) of the smoothing of beat support.
const SUPPORT_HALF_WIDTH_BLOCKS: f64 = 20.0;
/// The finest subdivision a block can vote for.
const MAX_SUBDIVISION: u8 = 12;
/// Salience maxima at or below this do not count as salient.
const MIN_SALIENCE_MAXIMUM: f64 = 0.02;

#[derive(Clone, Debug)]
pub(super) struct TempoSegment {
    pub(super) start: f64,
    pub(super) end: f64,
    pub(super) source: RangeId,
    /// `None` until the segment's blocks have voted.
    pub(super) subdivision: Option<Subdivision>,
    pub(super) beats: Vec<BeatId>,
}

impl TempoSegment {
    pub(super) fn new(start: f64, end: f64, source: RangeId) -> TempoSegment {
        TempoSegment { start, end, source, subdivision: None, beats: Vec::new() }
    }
}

/// Orders segments by beat count, most first.
pub(super) fn by_beat_count_desc(a: &TempoSegment, b: &TempoSegment) -> Ordering {
    b.beats.len().cmp(&a.beats.len())
}

#[derive(Clone, Debug)]
pub(super) struct SegmentPlan {
    pub(super) segments: Vec<TempoSegment>,
    pub(super) subdivision: Subdivision,
    /// The beat period of the overall tempo, in seconds.
    pub(super) beat_period: f64,
}

/// Each period's beat support, indexed by [`PeriodId::index`] (0 for periods of no range): the
/// smoothed sum over valid beats of its ranges' chain of period × √salience, times strength.
fn beat_support(arena: &TrackerArena, ranges: &[RangeId]) -> Vec<f64> {
    let mut beat_support = vec![0.0; arena.periods.len()];
    let mut seen: Vec<RangeId> = Vec::new();
    for &r in ranges {
        if seen.contains(&r) {
            continue;
        }
        let chain = arena.chain_of(r);
        seen.extend(&chain);
        let mut beats: Vec<BeatId> = Vec::new();
        for &r in &chain {
            for &b in arena.valid_beats(r) {
                if !beats.contains(&b) {
                    beats.push(b);
                }
            }
        }
        let course = &arena.courses[arena.ranges[chain[0]].course];
        let periods = &course.periods;
        let mut support = vec![0.0; periods.len()];
        for &b in &beats {
            let beat = &arena.beats[b];
            let Some(i) = usize::try_from(course.offset_at(beat.time)).ok().filter(|&i| i < periods.len()) else {
                continue;
            };
            support[i] += arena.periods[periods[i]].lag * beat.salience.sqrt();
        }
        let support = smooth_hann(&support, SUPPORT_HALF_WIDTH_BLOCKS, FirEdge::Zero);
        for (&p, &s) in periods.iter().zip(&support) {
            // Scaled from the normalized window's mean back to about its sum.
            beat_support[p.index()] = arena.periods[p].strength * s * SUPPORT_HALF_WIDTH_BLOCKS;
        }
    }
    beat_support
}

/// How close the tempo of `lag` (seconds) is to `bpm`, as a ratio folded into `(0, 1]`.
fn closeness_to_tempo(lag: f64, bpm: f64) -> f64 {
    let x = (60.0 / lag) / bpm;
    if x > 1.0 { 1.0 / x } else { x }
}

/// The first of `periods` with the largest positive `weight`, else the first of them.
fn heaviest(periods: &[PeriodId], weight: impl FnMut(&PeriodId) -> f64) -> PeriodId {
    first_max_by(periods.iter().copied(), weight).filter(|&(_, w)| w > 0.0).map_or(periods[0], |(p, _)| p)
}

/// The periods some range's beats cover (from its first valid beat to its extended end).
fn covered_periods(arena: &TrackerArena, ranges: &[RangeId]) -> Vec<bool> {
    let mut covered = vec![false; arena.periods.len()];
    for &r in ranges {
        let Some((first, last)) = arena.beat_span(r) else { continue };
        for &p in arena.periods_in(arena.time(first), arena.extended_end(r, last), arena.ranges[r].course) {
            covered[p.index()] = true;
        }
    }
    covered
}

/// The overall tempo: periods are weighted by their fit to the BPM candidate whose blocks fit best,
/// and read off the peak of a histogram of each block's heaviest lag ([`FALLBACK_BPM`] without).
fn choose_tempo(tracks: &PeriodTracks, beat_support: &[f64], bpm_candidates: &[f64], max_period: f64) -> f64 {
    let (arena, block_periods) = (&tracks.arena, &tracks.block_periods);
    let bpm = if bpm_candidates.is_empty() { vec![FALLBACK_BPM] } else { bpm_candidates.to_vec() };
    // Two candidate runs add at most two candidates each.
    debug_assert!(bpm.len() <= 4);
    let covered = covered_periods(arena, &tracks.ranges);
    let fit = |k: usize, p: PeriodId| {
        let period = &arena.periods[p];
        if covered[p.index()] {
            closeness_to_tempo(period.lag, bpm[k]) * (period.strength * beat_support[p.index()]).sqrt()
        } else {
            0.0
        }
    };
    let lists = || block_periods.iter().filter(|l| !l.is_empty());
    let mut k_best = 0;
    if bpm.len() >= 2 {
        let score: Vec<f64> = (0..bpm.len())
            .map(|k| {
                let mut acc = 0.0;
                for lst in lists() {
                    acc += fit(k, heaviest(lst, |&p| fit(k, p)));
                }
                acc
            })
            .collect();
        // The first best score.
        k_best = first_max(&score).map_or(0, |b| b.0);
    }
    let bins_per_s = lag_bins_per_s(max_period);
    let mut h = vec![0.0; LAG_HIST_BINS];
    for lst in lists() {
        let best = heaviest(lst, |&p| fit(k_best, p));
        if let Some(slot) = h.get_mut((bins_per_s * arena.periods[best].lag).round() as usize) {
            *slot += fit(k_best, best);
        }
    }
    let h = smooth_hann(&h, bins_per_s * LAG_HIST_SMOOTHING_S, FirEdge::Zero);
    // The first highest bin; bin 0 (an infinite tempo) gives the fallback.
    match first_max(&h) {
        Some((i, _)) if i > 0 => 60.0 / (i as f64 / bins_per_s),
        _ => FALLBACK_BPM,
    }
}

struct PeriodWeights {
    /// How well the period fits the overall tempo, relative to the heaviest period.
    weight: Vec<f64>,
    /// The period is the heaviest of its block.
    is_best: Vec<bool>,
}

/// Weights every period by its fit to `bpm_best` (squared), strength and beat support, normalized
/// to the heaviest; marks each block's heaviest period.
fn weight_by_tempo(
    arena: &TrackerArena,
    block_periods: &[Vec<PeriodId>],
    beat_support: &[f64],
    bpm_best: f64,
) -> PeriodWeights {
    let mut weight = vec![0.0; arena.periods.len()];
    for &p in block_periods.iter().flatten() {
        let period = &arena.periods[p];
        let w = closeness_to_tempo(period.lag, bpm_best);
        weight[p.index()] = w * w * (period.strength * beat_support[p.index()]).sqrt();
    }
    let max_weight = weight.iter().copied().fold(0.0, f64::max);
    let scale = if max_weight > 0.0 { 1.0 / max_weight } else { 1.0 };
    for &p in block_periods.iter().flatten() {
        weight[p.index()] *= scale;
    }
    let mut is_best = vec![false; arena.periods.len()];
    for lst in block_periods.iter().filter(|l| !l.is_empty()) {
        is_best[heaviest(lst, |&p| weight[p.index()]).index()] = true;
    }
    PeriodWeights { weight, is_best }
}

/// Where `r`'s beats extend to from its last valid beat `last` ([`TrackerArena::extended_end`]),
/// capped at `limit`.
fn clipped_end(arena: &TrackerArena, r: RangeId, last: BeatId, limit: f64) -> f64 {
    arena.extended_end(r, last).min(limit)
}

/// An interval of the timeline, in seconds.
#[derive(Clone, Copy, Debug)]
struct Span {
    start: f64,
    end: f64,
}

#[derive(Clone, Copy, Debug)]
struct CoverPiece {
    start: f64,
    end: f64,
    source: Option<RangeId>,
}

fn by_start(a: &CoverPiece, b: &CoverPiece) -> Ordering {
    a.start.total_cmp(&b.start)
}

/// The weight of `r`'s periods over the part of `gap` its beats cover: of its blocks' heaviest
/// periods, or of all its periods when it neighbors the cover. `None` without valid beats.
fn range_score(arena: &TrackerArena, weights: &PeriodWeights, r: RangeId, gap: Span, is_neighbor: bool) -> Option<f64> {
    let (first, last) = arena.beat_span(r)?;
    let lo = arena.time(first).max(gap.start);
    let hi = clipped_end(arena, r, last, gap.end);
    let periods = arena.periods_in(lo, hi, arena.ranges[r].course);
    Some(
        periods
            .iter()
            .filter(|p| is_neighbor || weights.is_best[p.index()])
            .fold(0.0, |sc, p| sc + weights.weight[p.index()]),
    )
}

type Scored = (RangeId, f64);

/// Picks the range for a gap from the best neighbor and the best other range (each with a positive
/// score): the neighbor, unless the gap does not hold its whole course and the other scores more
/// than twice as much.
fn choose_cover_range(
    arena: &TrackerArena,
    neighbors: &[RangeId],
    neighbor: Option<Scored>,
    fresh: Option<Scored>,
    gap: Span,
) -> Option<RangeId> {
    let half = fresh.map_or(0.0, |(_, score)| score * 0.5);
    // A neighbor listed twice links cover pieces on both sides, so it bridges the gap: it is taken
    // without comparing it to the others.
    let listed_twice = neighbors.len() >= 2 && neighbors[0] == neighbors[1];
    if let Some((bn, score)) = neighbor
        && !listed_twice
    {
        let c = &arena.courses[arena.ranges[bn].course];
        let keep = if c.start_time() < gap.start { c.end_time() > gap.end || score > half } else { score > half };
        if !keep {
            return fresh.map(|(r, _)| r);
        }
    }
    neighbor.or(fresh).map(|(r, _)| r)
}

/// The piece `r` covers of `gap`: its beats inside, if more than two, extended by a tenth of a
/// period at an open right end.
fn range_piece(arena: &TrackerArena, r: RangeId, gap: Span) -> Option<CoverPiece> {
    let rr = &arena.ranges[r];
    let (first, last) = arena.beat_span(r)?;
    let lo = arena.time(first).max(gap.start);
    let hi = clipped_end(arena, r, last, gap.end);
    let bt = arena.beats_between(r, lo, hi, UpperEnd::Open);
    if bt.len() <= 2 {
        return None;
    }
    let t0 = arena.time(bt[0]);
    let mut t1 = arena.time(bt[bt.len() - 1]);
    if rr.right.is_none() {
        t1 += arena.period_at(t1, rr.course) * 0.1;
    }
    Some(CoverPiece { start: t0, end: t1, source: Some(r) })
}

/// The ranges with valid beats that reach into `gap` and link to a cover piece, with at least three
/// beats in the gap; once per such piece.
fn neighbors_of(arena: &TrackerArena, ranges: &[RangeId], segments: &[CoverPiece], gap: Span) -> Vec<RangeId> {
    let mut neighbors = Vec::new();
    for &r in ranges {
        let Some((first, last)) = arena.beat_span(r) else { continue };
        let ft = arena.time(first);
        if ft >= gap.end || arena.extended_end(r, last) <= gap.start {
            continue;
        }
        for s in segments {
            let Some(rr) = s.source else { continue };
            if arena.ranges[rr].left == Some(r) || arena.ranges[rr].right == Some(r) {
                let lo = ft.max(gap.start);
                let hi = clipped_end(arena, r, last, gap.end);
                if arena.beats_between(r, lo, hi, UpperEnd::Open).len() >= 3 {
                    neighbors.push(r);
                }
            }
        }
    }
    neighbors
}

fn cover_gap(
    arena: &TrackerArena,
    weights: &PeriodWeights,
    ranges: &[RangeId],
    segments: &[CoverPiece],
    gap: Span,
) -> Option<CoverPiece> {
    let neighbors = neighbors_of(arena, ranges, segments, gap);
    let scored: Vec<(Scored, bool)> = ranges
        .iter()
        .filter_map(|&r| {
            let is_neighbor = neighbors.contains(&r);
            Some(((r, range_score(arena, weights, r, gap, is_neighbor)?), is_neighbor))
        })
        .collect();
    let best = |neighbor: bool| {
        let of_kind = scored.iter().filter(|&&(_, is_neighbor)| is_neighbor == neighbor).map(|&(s, _)| s);
        first_max_by(of_kind, |&(_, score)| score).map(|(s, _)| s).filter(|&(_, score)| score > 0.0)
    };
    range_piece(arena, choose_cover_range(arena, &neighbors, best(true), best(false), gap)?, gap)
}

/// The gaps of at least `gap_limit` between the pieces of a sorted cover (and up to `duration`),
/// except between linked ranges.
fn cover_gaps(arena: &TrackerArena, segments: &[CoverPiece], duration: f64, gap_limit: f64) -> Vec<Span> {
    let mut queue: Vec<Span> = Vec::new();
    let mut prev_end = 0.0f64;
    let mut prev_source = None;
    for (i, s) in segments.iter().enumerate() {
        let gap = s.start - prev_end;
        let linked = match (s.source, prev_source) {
            (Some(src), Some(prev)) if i != 0 => arena.ranges[src].left == Some(prev),
            _ => false,
        };
        if !linked && gap >= gap_limit {
            queue.push(Span { start: prev_end, end: s.start });
        }
        prev_end = s.end;
        prev_source = s.source;
    }
    if duration - prev_end > gap_limit {
        queue.push(Span { start: prev_end, end: duration });
    }
    queue
}

/// Covers `0..duration` with range pieces: each round places a piece (or an uncovered span) in
/// every open gap, until none is placed or no gap is left.
fn cover(
    arena: &TrackerArena,
    weights: &PeriodWeights,
    ranges: &[RangeId],
    duration: f64,
    gap_limit: f64,
) -> Result<Vec<TempoSegment>> {
    let mut segments: Vec<CoverPiece> = Vec::new();
    let mut queue = vec![Span { start: 0.0, end: duration }];
    for _round in 0..MAX_COVER_ROUNDS {
        let mut created = false;
        for &gap in &queue {
            let piece = cover_gap(arena, weights, ranges, &segments, gap);
            created |= piece.is_some();
            segments.push(piece.unwrap_or(CoverPiece { start: gap.start, end: gap.end, source: None }));
        }
        if !created {
            return Ok(finish_cover(segments));
        }
        segments.sort_by(by_start);
        queue = cover_gaps(arena, &segments, duration, gap_limit);
        if queue.is_empty() {
            return Ok(finish_cover(segments));
        }
    }
    Err(Error::invariant("tempo: segment cover does not converge"))
}

fn finish_cover(mut segments: Vec<CoverPiece>) -> Vec<TempoSegment> {
    segments.sort_by(by_start);
    segments.into_iter().filter_map(|p| p.source.map(|r| TempoSegment::new(p.start, p.end, r))).collect()
}

/// Merges neighboring segments whose ranges join seamlessly (merging the ranges too).
fn merge_joined(arena: &mut TrackerArena, segments: &mut Vec<TempoSegment>, ranges: &mut Vec<RangeId>) {
    let mut merged: Vec<TempoSegment> = Vec::with_capacity(segments.len());
    for seg in segments.drain(..) {
        if let Some(prev) = merged.last_mut()
            && let Some(rr) = arena.ranges[prev.source].right
            && arena.ranges[prev.source].joins_right
            && seg.source == rr
            && arena.merge_right(prev.source)
        {
            ranges.retain(|&x| x != rr);
            prev.end = seg.end;
            continue;
        }
        merged.push(seg);
    }
    *segments = merged;
}

/// Splits segments at tempo changes inside them (not to a unison or even multiple), at the range's
/// beat nearest the change.
fn split_at_changes(
    arena: &TrackerArena,
    segments: &mut Vec<TempoSegment>,
    change_points: &[f64],
    blocks: &[BlockChoice],
) {
    let block_at = |t: f64| usize::try_from((t * BLOCKS_PER_SECOND) as i64).ok().filter(|&b| b < blocks.len());
    let mut i = 0;
    while i < segments.len() {
        let r = segments[i].source;
        let course = arena.ranges[r].course;
        for &t in change_points {
            let lag = arena.lag_at(t, course);
            let period = lag;
            if t <= segments[i].start + SPLIT_MARGIN_S || t >= segments[i].end - SPLIT_MARGIN_S {
                continue;
            }
            let (Some(before), Some(after)) = (block_at(t - period), block_at(t + period)) else { continue };
            let (Some(a), Some(b)) = (blocks[before].period, blocks[after].period) else { continue };
            let ratio = folded_ratio(arena.periods[a].lag, arena.periods[b].lag);
            let (num, den) = continued_fraction(ratio, 8);
            if den == 1 && (num == 1 || num % 2 == 0) {
                continue;
            }
            let Some(nearest) = arena.nearest_beat(t, r) else { continue };
            let split = arena.time(nearest);
            if (split - t).abs() >= (lag * 1.5) {
                continue;
            }
            let new = TempoSegment::new(split, segments[i].end, r);
            segments[i].end = split;
            segments.insert(i + 1, new);
        }
        i += 1;
    }
}

/// Drops segments before the first and after the last salience maximum above
/// [`MIN_SALIENCE_MAXIMUM`], keeping linked chains that reach into the kept part whole.
fn drop_outer(arena: &TrackerArena, segments: &mut Vec<TempoSegment>, extrema: &[Peak], duration: f64) {
    let maxima = || extrema.iter().skip(1).step_by(2).filter(|o| o.val > MIN_SALIENCE_MAXIMUM).map(|o| o.pos);
    let t_first = maxima().next().unwrap_or(0.0);
    let t_last = maxima().next_back().unwrap_or(duration);
    let s_first = segments.iter().position(|s| s.end > t_first);
    let s_last = segments.iter().position(|s| s.end > t_last);
    let src = |k: usize| &arena.ranges[segments[k].source];
    let mut lo = 0;
    if let Some(mut k) = s_first
        && k >= 1
    {
        while k > 0 && src(k).left == Some(segments[k - 1].source) {
            k -= 1;
        }
        lo = k;
    }
    let mut hi = segments.len();
    if let Some(mut k) = s_last {
        while k + 1 < segments.len() && src(k).right == Some(segments[k + 1].source) {
            k += 1;
        }
        hi = k + 1;
    }
    segments.truncate(hi);
    segments.drain(..lo.min(segments.len()));
}

/// Votes for a beat subdivision (1 to [`MAX_SUBDIVISION`]), weighted by block confidence.
#[derive(Clone, Copy, Debug, Default)]
struct SubdivisionVotes {
    weights: [f64; MAX_SUBDIVISION as usize + 1],
    counts: [u32; MAX_SUBDIVISION as usize + 1],
}

impl SubdivisionVotes {
    fn add(&mut self, subdivision: Subdivision, confidence: f64) {
        let k = usize::from(subdivision.parts());
        self.weights[k] += confidence;
        self.counts[k] += 1;
    }

    fn weight(&self, subdivision: Subdivision) -> f64 {
        self.weights[usize::from(subdivision.parts())]
    }

    fn count(&self, subdivision: Subdivision) -> u32 {
        self.counts[usize::from(subdivision.parts())]
    }

    /// The heaviest subdivision of 2 or more (first on ties), unless undivided beats won more votes
    /// and over twice its weight.
    fn winner(&self) -> Subdivision {
        let divided = (2..=i64::from(MAX_SUBDIVISION)).filter_map(Subdivision::new);
        let heaviest = first_max_by(divided, |&s| self.weight(s)).filter(|&(_, w)| w > 0.0);
        let undivided = Subdivision::UNDIVIDED;
        match heaviest {
            Some((s, w)) if !(self.count(undivided) > self.count(s) && self.weight(undivided) * 0.5 > w) => s,
            _ => undivided,
        }
    }
}

/// The subdivision a block votes for with candidate `period`: the denominator of its chosen period
/// over it when close to `1 / n`, else 1. `None` (no vote) beyond [`MAX_SUBDIVISION`].
fn subdivision_vote(arena: &TrackerArena, block: &BlockChoice, period: PeriodId, farey: &[f64]) -> Option<Subdivision> {
    let Some(chosen) = block.period else { return Some(Subdivision::UNDIVIDED) };
    let ratio = arena.periods[chosen].lag / arena.periods[period].lag;
    let (num, den) = continued_fraction(ratio, 8);
    if num == 1 && ratio_closeness(ratio, farey) > 0.2 {
        return Subdivision::new(i64::from(den)).filter(|s| s.parts() <= MAX_SUBDIVISION);
    }
    Some(Subdivision::UNDIVIDED)
}

/// Votes each segment's subdivision over its blocks and returns the vote over all segments.
fn vote_segment_subdivisions(segments: &mut [TempoSegment], tracks: &PeriodTracks) -> Subdivision {
    let arena = &tracks.arena;
    let mut all = SubdivisionVotes::default();
    for si in 0..segments.len() {
        let course_id = arena.ranges[segments[si].source].course;
        let course = &arena.courses[course_id];
        let t1 = if si + 1 < segments.len() { segments[si + 1].start } else { segments[si].end };
        let mut votes = SubdivisionVotes::default();
        for k in arena.block_span(segments[si].start, t1, course_id) {
            let block = &tracks.blocks[course.start + k];
            if let Some(sub) = subdivision_vote(arena, block, course.periods[k], &tracks.farey) {
                votes.add(sub, block.confidence);
                all.add(sub, block.confidence);
            }
        }
        segments[si].subdivision = Some(votes.winner());
    }
    all.winner()
}

/// Plans the tempo segments over `duration` seconds; `None` when the cover finds none.
pub(super) fn plan_segments(
    tracks: &mut PeriodTracks,
    bpm_candidates: &[f64],
    duration: f64,
) -> Result<Option<SegmentPlan>> {
    let beat_support = beat_support(&tracks.arena, &tracks.ranges);
    let bpm_best = choose_tempo(tracks, &beat_support, bpm_candidates, MAX_PERIOD_S);
    let weights = weight_by_tempo(&tracks.arena, &tracks.block_periods, &beat_support, bpm_best);
    let beat_period = 60.0 / bpm_best;
    let mut segments = cover(&tracks.arena, &weights, &tracks.ranges, duration, beat_period * 1.5)?;
    if segments.is_empty() {
        return Ok(None);
    }
    merge_joined(&mut tracks.arena, &mut segments, &mut tracks.ranges);
    split_at_changes(&tracks.arena, &mut segments, &tracks.change_points, &tracks.blocks);
    drop_outer(&tracks.arena, &mut segments, &tracks.salience_extrema, duration);
    let subdivision = vote_segment_subdivisions(&mut segments, tracks);
    for s in &mut segments {
        s.beats = tracks.arena.beats_between(s.source, s.start, s.end, UpperEnd::Closed);
    }
    segments.retain(|s| s.beats.len() > 1);
    Ok(Some(SegmentPlan { segments, subdivision, beat_period }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::tempo::tracker::courses::MinRangeLength;
    use crate::musical::tempo::tracker::math::farey_table;
    use crate::musical::tempo::tracker::types::{Beat, Course, CourseId, Period};

    fn ranges(n: usize) -> (TrackerArena, Vec<RangeId>) {
        let mut arena = TrackerArena::default();
        let periods = (0..100).map(|_| arena.periods.alloc(Period::new(0.5, 1.0))).collect();
        let c = arena.courses.alloc(Course { start: 0, periods });
        let ranges = (0..n).map(|_| arena.new_range(c, None)).collect();
        (arena, ranges)
    }

    fn piece(start: f64, end: f64, source: RangeId) -> CoverPiece {
        CoverPiece { start, end, source: Some(source) }
    }

    fn spans(gaps: &[Span]) -> Vec<(f64, f64)> {
        gaps.iter().map(|g| (g.start, g.end)).collect()
    }

    #[test]
    fn cover_gaps_are_the_long_gaps_between_unlinked_pieces() {
        let (mut arena, r) = ranges(3);
        let cover = [piece(1.0, 3.0, r[0]), piece(5.0, 8.0, r[1]), piece(8.2, 9.0, r[2])];
        assert_eq!(spans(&cover_gaps(&arena, &cover, 12.0, 1.0)), [(0.0, 1.0), (3.0, 5.0), (9.0, 12.0)]);
        assert_eq!(spans(&cover_gaps(&arena, &cover, 10.0, 1.0)), [(0.0, 1.0), (3.0, 5.0)]);
        arena.link_after(r[0], r[1]);
        assert_eq!(spans(&cover_gaps(&arena, &cover, 12.0, 1.0)), [(0.0, 1.0), (9.0, 12.0)]);
    }

    fn course(arena: &mut TrackerArena, start: usize, blocks: usize, lag: f64) -> CourseId {
        let periods = (0..blocks).map(|_| arena.periods.alloc(Period::new(lag, 1.0))).collect();
        arena.courses.alloc(Course { start, periods })
    }

    fn range_with_beats(arena: &mut TrackerArena, course: CourseId, from: f64, to: f64, step: f64) -> RangeId {
        let r = arena.new_range(course, None);
        let n = ((to - from) / step).round() as usize;
        arena.ranges[r].beats = (0..n).map(|k| arena.new_beat(Beat::at(from + step * k as f64))).collect();
        r
    }

    fn segment_spans(segments: &[TempoSegment]) -> Vec<(f64, f64, RangeId)> {
        segments.iter().map(|s| (s.start, s.end, s.source)).collect()
    }

    #[test]
    fn a_neighbor_keeps_a_gap_unless_another_range_scores_over_twice_as_much() {
        let mut arena = TrackerArena::default();
        let courses = [(0, 100), (30, 20), (0, 100)].map(|(start, blocks)| course(&mut arena, start, blocks, 0.5));
        let [spanning, inside, other] = courses.map(|c| arena.new_range(c, None));
        let gap = Span { start: 5.0, end: 10.0 };
        let choose = |neighbors: &[RangeId], neighbor: Option<Scored>, fresh| {
            choose_cover_range(&arena, neighbors, neighbor, fresh, gap)
        };
        assert_eq!(choose(&[inside], Some((inside, 1.0)), None), Some(inside));
        assert_eq!(choose(&[], None, Some((other, 1.0))), Some(other));
        assert_eq!(choose(&[], None, None), None);
        assert_eq!(choose(&[inside], Some((inside, 1.0)), Some((other, 3.0))), Some(other));
        assert_eq!(choose(&[inside], Some((inside, 2.0)), Some((other, 3.0))), Some(inside));
        assert_eq!(choose(&[spanning], Some((spanning, 1.0)), Some((other, 3.0))), Some(spanning));
        assert_eq!(choose(&[inside, inside], Some((inside, 1.0)), Some((other, 3.0))), Some(inside));
    }

    fn even_weights(arena: &TrackerArena) -> PeriodWeights {
        PeriodWeights { weight: vec![1.0; arena.periods.len()], is_best: vec![true; arena.periods.len()] }
    }

    #[test]
    fn the_cover_places_the_best_range_in_each_gap_until_none_is_left() {
        let mut arena = TrackerArena::default();
        let first = course(&mut arena, 0, 50, 0.5);
        let second = course(&mut arena, 50, 50, 0.5);
        let early = range_with_beats(&mut arena, first, 0.0, 10.0, 0.5);
        let late = range_with_beats(&mut arena, second, 10.0, 20.0, 0.5);
        let weights = even_weights(&arena);
        let segments = cover(&arena, &weights, &[early, late], 20.0, 0.75).unwrap();
        assert_eq!(segment_spans(&segments), [(0.0, 9.55, early), (10.0, 19.55, late)]);
        let bare = arena.new_range(first, None);
        assert!(cover(&arena, &weights, &[bare], 20.0, 0.75).unwrap().is_empty());
    }

    #[test]
    fn segments_split_at_a_tempo_change_but_not_at_a_doubling() {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, 0, 100, 0.5);
        let r = range_with_beats(&mut arena, c, 0.0, 20.0, 0.5);
        let blocks_changing_to = |arena: &mut TrackerArena, after: f64| -> Vec<BlockChoice> {
            let (a, b) = (arena.periods.alloc(Period::new(0.5, 1.0)), arena.periods.alloc(Period::new(after, 1.0)));
            (0..100).map(|k| BlockChoice { period: Some(if k < 50 { a } else { b }), confidence: 1.0 }).collect()
        };
        let split = |arena: &TrackerArena, blocks: &[BlockChoice], change: f64| {
            let mut segments = vec![TempoSegment::new(0.0, 20.0, r)];
            split_at_changes(arena, &mut segments, &[change], blocks);
            segment_spans(&segments)
        };
        let three_halves = blocks_changing_to(&mut arena, 0.75);
        assert_eq!(split(&arena, &three_halves, 10.1), [(0.0, 10.0, r), (10.0, 20.0, r)]);
        assert_eq!(split(&arena, &three_halves, 1.0), [(0.0, 20.0, r)]);
        let double = blocks_changing_to(&mut arena, 1.0);
        assert_eq!(split(&arena, &double, 10.1), [(0.0, 20.0, r)]);
        arena.ranges[r].beats.truncate(10);
        assert_eq!(split(&arena, &three_halves, 10.1), [(0.0, 20.0, r)]);
    }

    #[test]
    fn segments_outside_the_salient_part_go_unless_linked_into_it() {
        let (mut arena, r) = ranges(4);
        let segments = || (0..4).map(|k| TempoSegment::new(2.0 * k as f64, 2.0 * (k + 1) as f64, r[k])).collect();
        let peak = |pos: f64, val: f64| Peak { pos, val };
        let extrema = [peak(0.5, 0.0), peak(3.0, 0.5), peak(4.0, 0.1), peak(5.0, 0.5), peak(6.0, 0.0), peak(7.5, 0.01)];
        let kept = |arena: &TrackerArena, extrema: &[Peak]| {
            let mut s: Vec<TempoSegment> = segments();
            drop_outer(arena, &mut s, extrema, 8.0);
            s.iter().map(|s| s.source).collect::<Vec<_>>()
        };
        assert_eq!(kept(&arena, &extrema), [r[1], r[2]]);
        assert_eq!(kept(&arena, &[]), r);
        arena.link_after(r[0], r[1]);
        assert_eq!(kept(&arena, &extrema), [r[0], r[1], r[2]]);
        arena.link_after(r[2], r[3]);
        assert_eq!(kept(&arena, &extrema), r);
    }

    fn two_tempo_tracks() -> PeriodTracks {
        let mut arena = TrackerArena::default();
        let (fast, slow) = (course(&mut arena, 0, 100, 0.5), course(&mut arena, 0, 100, 1.0));
        let ranges = vec![
            range_with_beats(&mut arena, fast, 0.0, 20.0, 0.5),
            range_with_beats(&mut arena, slow, 0.0, 20.0, 1.0),
        ];
        let block_periods =
            (0..100).map(|k| vec![arena.courses[fast].periods[k], arena.courses[slow].periods[k]]).collect();
        PeriodTracks {
            arena,
            ranges,
            blocks: vec![BlockChoice::default(); 100],
            block_periods,
            change_points: Vec::new(),
            salience_extrema: Vec::new(),
            beats: Vec::new(),
            farey: farey_table(8),
            min_length: MinRangeLength::for_input(20.0),
        }
    }

    #[test]
    fn the_tempo_follows_the_candidate_its_blocks_support_best() {
        let tracks = two_tempo_tracks();
        let n = tracks.arena.periods.len();
        assert_eq!(choose_tempo(&tracks, &vec![1.0; n], &[120.0, 60.0], 2.0), 120.0);
        let slow_support: Vec<f64> = (0..n).map(|i| if i >= 100 { 4.0 } else { 1.0 }).collect();
        assert_eq!(choose_tempo(&tracks, &slow_support, &[120.0, 60.0], 2.0), 60.0);
        let mut bare = tracks.clone();
        bare.ranges.clear();
        assert_eq!(choose_tempo(&bare, &vec![1.0; n], &[120.0, 60.0], 2.0), FALLBACK_BPM);
    }

    #[test]
    fn the_heaviest_divided_subdivision_wins_unless_undivided_beats_win_clearly() {
        let votes = |cast: &[(i64, f64)]| {
            let mut votes = SubdivisionVotes::default();
            for &(parts, confidence) in cast {
                votes.add(Subdivision::new(parts).unwrap(), confidence);
            }
            votes.winner().parts()
        };
        assert_eq!(votes(&[]), 1);
        assert_eq!(votes(&[(1, 1.0), (3, 0.6), (2, 0.5)]), 3);
        assert_eq!(votes(&[(3, 0.5), (2, 0.5)]), 2);
        assert_eq!(votes(&[(1, 0.9), (1, 0.9), (2, 1.0)]), 2);
        assert_eq!(votes(&[(1, 0.9), (1, 0.9), (2, 0.8), (2, 0.0)]), 2);
        assert_eq!(votes(&[(1, 0.9), (1, 0.9), (2, 0.8)]), 1);
    }
}
