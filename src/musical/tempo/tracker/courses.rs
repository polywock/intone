//! Tempo courses: block period candidates linked into tracks of slowly changing period, the
//! period chosen per block, where it jumps, and beat candidates weighted by salience.

use super::arena::TrackerArena;
use super::candidates::{BLOCK_HOP_SAMPLES, LEAD_SAMPLES, LagPeak, Periodicity, Pulse, RATE, SECONDS_PER_SAMPLE};
use super::math::{continued_fraction, farey_table, folded_ratio, is_unison, ratio_closeness};
use super::types::{BLOCK_S, BLOCKS_PER_SECOND, Beat, BeatId, Course, CourseId, Peak, Period, PeriodId, RangeId};
use crate::dsp::{FirEdge, Passes, PoleEdge, extrema, first_max_by, smooth_hann, smooth_one_pole};
use crate::util::index::clamped_slice;
use crate::util::{Arena, Id};

/// Periods of neighboring blocks link when they differ by less than this fraction.
const LINK_TOLERANCE: f64 = 0.03;
/// A course continues into one starting where it ends if its first period is within this ratio of
/// the predicted period.
const CONTINUATION_RATIO: f64 = 1.025;
/// Change points closer than this (seconds) merge into one.
const CHANGE_POINT_MERGE_S: f64 = 2.0;
/// No change points within this many blocks of either end.
const CHANGE_POINT_MARGIN: usize = 10;
/// A dip in confidence must span at least this many blocks to be repaired on its own.
const MIN_DIP_BLOCKS: usize = 10;
/// A block chose its period confidently above this confidence.
const CONFIDENT: f64 = 0.5;
/// Beat candidates are kept this many seconds beyond the first and last onsets.
const BEAT_MARGIN_S: f64 = 0.5;
/// Inputs shorter than this (seconds) allow shorter ranges.
const SHORT_INPUT_S: f64 = 5.0;
/// Lag (seconds) a block's salience is read over when no candidate has strength.
const FALLBACK_LAG_S: f64 = 0.5;

/// The period chosen for an analysis block and how confident the choice is (0 to 1).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BlockChoice {
    pub(super) period: Option<PeriodId>,
    pub(super) confidence: f64,
}

/// The shortest a range may be: `periods` times its period, but at least `min_s` seconds.
#[derive(Clone, Copy, Debug)]
pub(super) struct MinRangeLength {
    min_s: f64,
    periods: f64,
}

impl MinRangeLength {
    /// The minimum for an input of `duration` seconds: two periods and a fifth of a short input,
    /// else three periods and two seconds.
    pub(super) fn for_input(duration: f64) -> MinRangeLength {
        if duration < SHORT_INPUT_S {
            MinRangeLength { min_s: duration * 0.2, periods: 2.0 }
        } else {
            MinRangeLength { min_s: 2.0, periods: 3.0 }
        }
    }

    /// The minimum length for a range of period `period` (seconds).
    pub(super) fn at(&self, period: f64) -> f64 {
        (self.periods * period).max(self.min_s)
    }
}

/// The tempo courses and what the later stages read off the course tracking.
#[derive(Clone, Debug)]
pub(super) struct PeriodTracks {
    pub(super) arena: TrackerArena,
    /// One range per course to start with; the beat tracking splits them.
    pub(super) ranges: Vec<RangeId>,
    pub(super) blocks: Vec<BlockChoice>,
    pub(super) block_periods: Vec<Vec<PeriodId>>,
    /// Times where the chosen period jumps (seconds).
    pub(super) change_points: Vec<f64>,
    /// The extrema of the block salience (positions in seconds).
    pub(super) salience_extrema: Vec<Peak>,
    pub(super) beats: Vec<BeatId>,
    /// The order-8 Farey table period ratios are scored against.
    pub(super) farey: Vec<f64>,
    pub(super) min_length: MinRangeLength,
}

type NodeId = Id<Node>;
type TrackId = Id<Track>;

struct Node {
    lag: f64,
    strength: f64,
    block: usize,
    candidate: PeriodId,
    /// The node this one proposes to link to, with the link's score.
    target: Option<NodeId>,
    score: f64,
    track: Option<TrackId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrackState {
    /// Still proposing links.
    Growing,
    /// Found no link in a round; its nodes are final.
    Stopped,
    /// Joined into another track.
    Absorbed,
}

/// A proposed link from the end node of one track to the end node of another.
#[derive(Clone, Copy, Debug)]
struct Link {
    from: NodeId,
    to: NodeId,
    score: f64,
}

struct Track {
    state: TrackState,
    /// The track proposed a link this round that has not been made yet.
    linked: bool,
    nodes: Vec<NodeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Start,
    End,
}

impl Side {
    fn opposite(self) -> Side {
        match self {
            Side::Start => Side::End,
            Side::End => Side::Start,
        }
    }

    fn next_block(self, block: usize, n_blocks: usize) -> Option<usize> {
        match self {
            Side::Start => block.checked_sub(1),
            Side::End => Some(block + 1).filter(|&b| b < n_blocks),
        }
    }
}

/// Links block period candidates into tracks: each round, every active track proposes its best
/// link from either end to a track end in the neighboring block, and the best are made.
struct TrackLinker {
    nodes: Arena<Node>,
    tracks: Arena<Track>,
}

impl TrackLinker {
    fn end(&self, t: TrackId, side: Side) -> Option<NodeId> {
        let nodes = &self.tracks[t].nodes;
        match side {
            Side::Start => nodes.first().copied(),
            Side::End => nodes.last().copied(),
        }
    }

    /// Appends `t2`'s nodes to `t1` when the two tracks are adjacent; false otherwise.
    fn join(&mut self, t1: TrackId, t2: TrackId) -> bool {
        if t1 == t2 {
            return false;
        }
        let (n1, n2) = (&self.tracks[t1].nodes, &self.tracks[t2].nodes);
        let (first1, last1) = (self.nodes[n1[0]].block, self.nodes[n1[n1.len() - 1]].block);
        let (first2, last2) = (self.nodes[n2[0]].block, self.nodes[n2[n2.len() - 1]].block);
        let moved = n2.clone();
        if last2 + 1 == first1 {
            self.tracks[t1].nodes.splice(0..0, moved.iter().copied());
        } else if first2 == last1 + 1 {
            self.tracks[t1].nodes.extend(&moved);
        } else {
            return false;
        }
        for n in moved {
            self.nodes[n].track = Some(t1);
        }
        true
    }

    /// The best link from either end of `t` to a track end in the neighboring block, scored
    /// `1 - |Δlag| / (tol · lag)` times the target's strength.
    fn best_link(&self, t: TrackId, per_block: &[Vec<NodeId>], tol: f64) -> Option<Link> {
        let mut best: Option<Link> = None;
        for side in [Side::Start, Side::End] {
            let Some(from) = self.end(t, side) else { continue };
            let Some(block) = side.next_block(self.nodes[from].block, per_block.len()) else { continue };
            for &to in &per_block[block] {
                let Some(target_track) = self.nodes[to].track else { continue };
                if self.end(target_track, side.opposite()) != Some(to) {
                    continue;
                }
                let lag = self.nodes[from].lag;
                let diff = (lag - self.nodes[to].lag).abs();
                let reach = lag * tol;
                if diff >= reach {
                    continue;
                }
                let score = (1.0 - diff / reach) * self.nodes[to].strength;
                if score > best.map_or(0.0, |b| b.score) {
                    best = Some(Link { from, to, score });
                }
            }
        }
        best
    }

    /// One growing track per node, by block.
    fn seed_tracks(&mut self, per_block: &[Vec<NodeId>]) -> Vec<TrackId> {
        let mut tracks = Vec::new();
        for &n in per_block.iter().flatten() {
            let node = &mut self.nodes[n];
            node.strength = node.strength.max(f64::MIN_POSITIVE);
            let t = self.tracks.alloc(Track { state: TrackState::Growing, linked: false, nodes: vec![n] });
            self.nodes[n].track = Some(t);
            tracks.push(t);
        }
        tracks
    }

    /// Has every `active` track propose its best link, stopping those without one; returns the end
    /// nodes that proposed, best first.
    fn propose_links(&mut self, active: &[TrackId], per_block: &[Vec<NodeId>], tol: f64) -> Vec<NodeId> {
        let mut links: Vec<NodeId> = Vec::new();
        for &t in active {
            self.tracks[t].linked = false;
            if let Some(Link { from, to, score }) = self.best_link(t, per_block, tol) {
                let node = &mut self.nodes[from];
                node.target = Some(to);
                node.score = score;
                links.push(from);
                self.tracks[t].linked = true;
            } else {
                self.tracks[t].state = TrackState::Stopped;
            }
        }
        links.sort_by(|&a, &b| self.nodes[b].score.total_cmp(&self.nodes[a].score));
        links
    }

    /// Makes the proposed `links` (best first) whose track has made no link yet this round; of ten
    /// or more, only the best three quarters. A stopped track that is absorbed leaves `done`.
    fn make_links(&mut self, links: &[NodeId], done: &mut Vec<TrackId>) {
        let n = if links.len() >= 10 { links.len() / 4 * 3 } else { links.len() };
        for &link in &links[..n] {
            let Some(t1) = self.nodes[link].track else { continue };
            if !self.tracks[t1].linked {
                continue;
            }
            let Some(t2) = self.nodes[link].target.and_then(|x| self.nodes[x].track) else { continue };
            if self.join(t1, t2) {
                // A stopped track reached from a neighbor later: its nodes now belong to `t1`.
                if self.tracks[t2].state == TrackState::Stopped {
                    done.retain(|&t| t != t2);
                }
                self.tracks[t2].state = TrackState::Absorbed;
                self.tracks[t1].linked = false;
            }
        }
    }

    /// Links the nodes into tracks with relative period tolerance `tol`; returns their node lists in
    /// the order they stopped growing.
    fn link(&mut self, tol: f64, n_blocks: usize) -> Vec<Vec<NodeId>> {
        let mut per_block: Vec<Vec<NodeId>> = vec![Vec::new(); n_blocks];
        for (id, n) in self.nodes.iter() {
            per_block[n.block].push(id);
        }
        let mut active = self.seed_tracks(&per_block);
        let mut done: Vec<TrackId> = Vec::new();
        while !active.is_empty() {
            let links = self.propose_links(&active, &per_block, tol);
            self.make_links(&links, &mut done);
            let (still_active, stopped): (Vec<TrackId>, Vec<TrackId>) = active
                .iter()
                .copied()
                .filter(|&t| self.tracks[t].state != TrackState::Absorbed)
                .partition(|&t| self.tracks[t].state == TrackState::Growing);
            done.extend(stopped);
            active = still_active;
        }
        done.into_iter().map(|t| self.tracks[t].nodes.clone()).collect()
    }
}

fn beats_in_seconds(arena: &mut TrackerArena, peaks: &[Pulse]) -> Vec<BeatId> {
    peaks
        .iter()
        .map(|peak| {
            let time = (peak.time_samples - LEAD_SAMPLES as f64) * SECONDS_PER_SAMPLE;
            arena.new_beat(Beat { time, weight: peak.weight, salience: peak.weight })
        })
        .collect()
}

/// Keeps the beats within [`BEAT_MARGIN_S`] of the onset span; false when fewer than two remain.
fn clip_beats(arena: &TrackerArena, beats: &mut Vec<BeatId>, first_onset: f64, last_onset: f64) -> bool {
    if beats.len() < 2 {
        return false;
    }
    let lo = first_onset - BEAT_MARGIN_S;
    let skip = beats.iter().take_while(|&&b| arena.beats[b].time < lo).count();
    beats.drain(..skip);
    if beats.is_empty() {
        return false;
    }
    let hi = last_onset + BEAT_MARGIN_S;
    while beats.last().is_some_and(|&b| arena.beats[b].time > hi) {
        beats.pop();
    }
    beats.len() >= 2
}

/// The first other course that starts where `courses[i]` ends with the period it predicts.
fn continuation_of(arena: &TrackerArena, courses: &[CourseId], i: usize) -> Option<usize> {
    let c = &arena.courses[courses[i]];
    let n_periods = c.periods.len();
    if n_periods < 2 {
        return None;
    }
    let lag = |p: PeriodId| arena.periods[p].lag;
    let (last, prev) = (lag(c.periods[n_periods - 1]), lag(c.periods[n_periods - 2]));
    let predicted = (last - prev) + last;
    (0..courses.len()).filter(|&j| j != i).find(|&j| {
        let next = &arena.courses[courses[j]];
        !next.periods.is_empty()
            && next.start == c.start + n_periods
            && folded_ratio(lag(next.periods[0]), predicted) < CONTINUATION_RATIO
    })
}

fn join_continuing_courses(arena: &mut TrackerArena, courses: &mut Vec<CourseId>) {
    let mut i = 0;
    while i < courses.len() {
        let Some(j) = continuation_of(arena, courses, i) else {
            i += 1;
            continue;
        };
        let next = arena.courses[courses[j]].periods.clone();
        arena.courses[courses[i]].periods.extend(next);
        courses.remove(j);
        // Look at the same (grown) course again.
        if j < i {
            i -= 1;
        }
    }
}

/// Drops the courses shorter than `min_length` (at their middle period) and their periods.
fn drop_short_courses(
    arena: &TrackerArena,
    courses: &mut Vec<CourseId>,
    block_periods: &mut [Vec<PeriodId>],
    min_length: MinRangeLength,
) {
    courses.retain(|&id| {
        let c = &arena.courses[id];
        let (t0, t1) = (c.start_time(), c.end_time());
        if t1 - t0 >= min_length.at(arena.period_at((t0 + t1) * 0.5, id)) {
            return true;
        }
        for (k, p) in c.periods.iter().enumerate() {
            let list = &mut block_periods[c.start + k];
            if let Some(idx) = list.iter().position(|x| x == p) {
                list.remove(idx);
            }
        }
        false
    });
}

/// The candidate at `base` and the weakest strength over a series of multiples `k · base`.
struct SubharmonicSeries {
    first: PeriodId,
    weakest: f64,
}

/// The series of `candidates` at `base`, `2 base`, … below `count · base` (`count` ≥ 2); `None`
/// when one multiple has none.
fn subharmonic_series(
    arena: &TrackerArena,
    candidates: &[PeriodId],
    base: f64,
    count: i64,
    farey: &[f64],
) -> Option<SubharmonicSeries> {
    let at_multiple = |k: i64| {
        let multiple = base * k as f64;
        candidates.iter().copied().find(|&c| {
            let r = arena.periods[c].lag / multiple;
            is_unison(r) && ratio_closeness(r, farey) > 0.5
        })
    };
    let hits = (1..count).map(at_multiple).collect::<Option<Vec<PeriodId>>>()?;
    let weakest = hits.iter().map(|&p| arena.periods[p].strength).fold(f64::MAX, f64::min);
    Some(SubharmonicSeries { first: *hits.first()?, weakest })
}

/// The period of one block among its candidates (sorted by lag): the strongest, or the fundamental
/// of a subharmonic series under it. Confidence is the series' weakest strength relative to the
/// strongest.
fn choose_block_period(arena: &TrackerArena, candidates: &[PeriodId], farey: &[f64]) -> BlockChoice {
    // Candidates of zero strength are never chosen.
    let Some(best_index) = first_strongest(arena, candidates) else {
        return BlockChoice::default();
    };
    let best = &arena.periods[candidates[best_index]];
    let best_strength = best.strength.max(f64::MIN_POSITIVE);
    let shorter = &candidates[..best_index];
    let (mut chosen, mut weakest) = (candidates[best_index], best_strength);
    if let Some(divisions) = subharmonic_divisions(arena, shorter, best.lag, farey) {
        let series = |count: i64| subharmonic_series(arena, shorter, best.lag / count as f64, count, farey);
        if let Some(s) = series(divisions.by_strongest) {
            (chosen, weakest) = (s.first, s.weakest);
        }
        if divisions.by_shortest != divisions.by_strongest
            && let Some(s) = series(divisions.by_shortest)
        {
            (chosen, weakest) = (s.first, s.weakest);
        }
    }
    BlockChoice { period: Some(chosen), confidence: (weakest / best_strength).min(1.0) }
}

/// The index of the first strongest of `candidates`; `None` when none has any strength.
fn first_strongest(arena: &TrackerArena, candidates: &[PeriodId]) -> Option<usize> {
    first_max_by(candidates.iter().enumerate(), |&(_, &c)| arena.periods[c].strength)
        .filter(|&(_, strength)| strength > 0.0)
        .map(|((i, _), _)| i)
}

/// The subharmonic series of a block's best lag worth trying, as divisions of that lag.
struct SubharmonicDivisions {
    /// The denominator of the strongest shorter candidate's ratio to the best lag.
    by_strongest: i64,
    /// That, times the number of times the shortest candidate divides the strongest shorter one;
    /// equal to `by_strongest` when the shortest divides no further.
    by_shortest: i64,
}

/// The divisions of `lag` suggested by its `shorter` candidates: `None` unless the strongest lies
/// near a simple fraction of `lag` with denominator at least 2.
fn subharmonic_divisions(
    arena: &TrackerArena,
    shorter: &[PeriodId],
    lag: f64,
    farey: &[f64],
) -> Option<SubharmonicDivisions> {
    let near_simple = |ratio: f64| ratio_closeness(ratio, farey) > 0.1;
    let lag_of = |i: usize| arena.periods[shorter[i]].lag;
    let strongest = first_strongest(arena, shorter)?;
    let to_best = lag_of(strongest) / lag;
    let (strongest_num, strongest_den) = continued_fraction(to_best, 8);
    let by_strongest = i64::from(strongest_den);
    if !near_simple(to_best) || by_strongest < 2 {
        return None;
    }
    // `min_by` keeps the first of equal minima.
    let shortest = (0..shorter.len()).min_by(|&a, &b| lag_of(a).total_cmp(&lag_of(b)));
    let mut by_shortest = by_strongest;
    if let Some(shortest) = shortest
        && shortest != strongest
    {
        let to_strongest = lag_of(shortest) / lag_of(strongest);
        let (num, den) = continued_fraction(to_strongest, 8);
        if near_simple(to_strongest) && num == 1 {
            // At `den == strongest_num` the shortest lies at `lag / by_strongest`, the base of the
            // strongest's own series, so it divides no further.
            by_shortest = (if den == strongest_num { 1 } else { i64::from(den) }) * by_strongest;
        }
    }
    Some(SubharmonicDivisions { by_strongest, by_shortest })
}

/// A run of blocks between changes of the chosen period (to a non-unison ratio), and its most
/// confident block.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PeriodRun {
    start: usize,
    end: usize,
    /// The first most confident block, and its confidence (0 when no block of the run counts).
    peak: usize,
    peak_confidence: f64,
}

impl PeriodRun {
    /// The confident core of a dip: from the last low-confidence block before the peak (or the
    /// start) to the first after it (or the end). `None` when never confident or shorter than
    /// [`MIN_DIP_BLOCKS`].
    fn confident_core(&self, blocks: &[BlockChoice]) -> Option<(usize, usize)> {
        if self.peak_confidence <= CONFIDENT {
            return None;
        }
        let low = |t: &usize| blocks[*t].confidence <= CONFIDENT;
        let lo = (self.start + 1..=self.peak).rev().find(low).unwrap_or(self.start);
        let hi = (self.peak..self.end).find(low).unwrap_or(self.end);
        (hi - lo >= MIN_DIP_BLOCKS).then_some((lo, hi))
    }
}

/// The runs of `blocks` between period changes. A block without a period changes nothing, and
/// neither it nor the block after it counts towards a peak.
fn period_runs(arena: &TrackerArena, blocks: &[BlockChoice]) -> Vec<PeriodRun> {
    let n = blocks.len();
    let mut runs = Vec::new();
    let mut run = PeriodRun { start: 0, end: n, peak: 0, peak_confidence: 0.0 };
    for b in 1..n {
        let (Some(cur), Some(prev)) = (blocks[b].period, blocks[b - 1].period) else { continue };
        if !is_unison(arena.periods[cur].lag / arena.periods[prev].lag) {
            runs.push(PeriodRun { end: b, ..run });
            run = PeriodRun { start: b, end: n, peak: b, peak_confidence: 0.0 };
        }
        if blocks[b].confidence > run.peak_confidence {
            (run.peak, run.peak_confidence) = (b, blocks[b].confidence);
        }
    }
    runs.push(run);
    runs
}

/// Where a run's chosen period drops below the periods on both sides, gives its blocks back to a
/// neighboring course: all to the first side whose course covers the run's last block, or, around
/// a confident core, those before it to the left course and those after to the right. Runs are
/// repaired in order, so a run's left neighbor is already repaired.
fn repair_dips(arena: &TrackerArena, blocks: &mut [BlockChoice], courses: &[CourseId]) {
    let course_of = |cand: Option<PeriodId>| -> Option<CourseId> {
        let cand = cand?;
        courses.iter().copied().find(|&c| arena.courses[c].periods.contains(&cand))
    };
    let covers = |c: CourseId, block: usize| arena.courses[c].period_in_block(block).is_some();
    let refill = |blocks: &mut [BlockChoice], c: CourseId, span: std::ops::Range<usize>, confidence: f64| {
        for t in span {
            blocks[t] = BlockChoice { period: arena.courses[c].period_in_block(t), confidence };
        }
    };
    let lag = |c: PeriodId| arena.periods[c].lag;
    let runs = period_runs(arena, blocks);
    // Every run but the first and the last has a period change on either side.
    for run in runs.iter().skip(1).take(runs.len().saturating_sub(2)) {
        let (before, after) = (run.start - 1, run.end);
        let (Some(last), Some(right)) = (blocks[after - 1].period, blocks[after].period) else { continue };
        let left = blocks[before].period;
        if !(lag(last) < lag(right) && left.is_some_and(|l| lag(last) < lag(l))) {
            continue;
        }
        match run.confident_core(blocks) {
            None => {
                let side = [left, Some(right)].into_iter().find_map(|p| course_of(p).filter(|&c| covers(c, after - 1)));
                if let Some(c) = side {
                    refill(blocks, c, run.start..after, blocks[before].confidence);
                }
            }
            Some((lo, hi)) => {
                if lo > run.start
                    && let Some(c) = course_of(left)
                    && covers(c, lo - 1)
                {
                    refill(blocks, c, run.start..lo, blocks[before].confidence);
                }
                if after > hi
                    && let Some(c) = course_of(Some(right))
                    && covers(c, hi)
                {
                    refill(blocks, c, hi..after, blocks[after].confidence);
                }
            }
        }
    }
}

/// Times of the blocks where the chosen period changes to a non-unison ratio, away from both ends;
/// changes closer than [`CHANGE_POINT_MERGE_S`] merge at their midpoint.
fn change_points(arena: &TrackerArena, blocks: &[BlockChoice]) -> Vec<f64> {
    let n_blocks = blocks.len();
    let mut merged: Vec<f64> = Vec::new();
    for b in (CHANGE_POINT_MARGIN + 1)..n_blocks.saturating_sub(CHANGE_POINT_MARGIN) {
        let (Some(cur), Some(prev)) = (blocks[b].period, blocks[b - 1].period) else { continue };
        if is_unison(arena.periods[cur].lag / arena.periods[prev].lag) {
            continue;
        }
        let pos = b as f64 * BLOCK_S;
        match merged.last_mut() {
            Some(q) if pos - *q < CHANGE_POINT_MERGE_S => *q = (pos + *q) * 0.5,
            _ => merged.push(pos),
        }
    }
    merged
}

/// The lag of a block's strongest candidate ([`FALLBACK_LAG_S`] if none has strength).
fn strongest_lag(arena: &TrackerArena, candidates: &[PeriodId]) -> f64 {
    first_strongest(arena, candidates).map_or(FALLBACK_LAG_S, |i| arena.periods[candidates[i]].lag)
}

/// Per block, the salience peak over three periods of its strongest candidate, smoothed.
fn block_salience(arena: &TrackerArena, salience: &[f64], block_periods: &[Vec<PeriodId>]) -> Vec<f64> {
    let peaks: Vec<f64> = block_periods
        .iter()
        .enumerate()
        .map(|(b, list)| {
            let center = (b as f64 * BLOCK_HOP_SAMPLES) as i64;
            let width = (strongest_lag(arena, list) * 3.0 * RATE) as i64;
            let first = LEAD_SAMPLES + center - width / 2;
            clamped_slice(salience, first.max(0), first + width).iter().copied().fold(f64::MIN_POSITIVE, f64::max)
        })
        .collect();
    let smoothed = smooth_hann(&peaks, 5.0, FirEdge::Zero);
    smooth_one_pole(&smoothed, 5.0, PoleEdge::Zero, Passes::ForwardBackward)
}

/// Stores each block's candidates as periods, lags in seconds, strengths scaled to a maximum of 1.
fn periods_in_seconds(arena: &mut TrackerArena, block_periods: &[Vec<LagPeak>]) -> Vec<Vec<PeriodId>> {
    let strongest = block_periods.iter().flatten().map(|c| c.strength).fold(0.0, f64::max);
    let scale = if strongest > 0.0 { 1.0 / strongest } else { 1.0 };
    let mut period =
        |c: &LagPeak| arena.periods.alloc(Period::new(c.lag_samples * SECONDS_PER_SAMPLE, c.strength * scale));
    block_periods.iter().map(|list| list.iter().map(&mut period).collect()).collect()
}

fn track_into_courses(arena: &mut TrackerArena, block_periods: &[Vec<PeriodId>]) -> Vec<CourseId> {
    let mut linker = TrackLinker { nodes: Arena::new(), tracks: Arena::new() };
    for (b, list) in block_periods.iter().enumerate() {
        for &c in list {
            let cand = &arena.periods[c];
            linker.nodes.alloc(Node {
                lag: cand.lag,
                strength: cand.strength,
                block: b,
                candidate: c,
                target: None,
                score: 0.0,
                track: None,
            });
        }
    }
    linker
        .link(LINK_TOLERANCE, block_periods.len())
        .into_iter()
        .map(|nodes| {
            let start = linker.nodes[nodes[0]].block;
            let periods = nodes.iter().map(|&n| linker.nodes[n].candidate).collect();
            arena.courses.alloc(Course { start, periods })
        })
        .collect()
}

fn choose_block_periods(arena: &TrackerArena, block_periods: &mut [Vec<PeriodId>], farey: &[f64]) -> Vec<BlockChoice> {
    block_periods
        .iter_mut()
        .map(|list| {
            list.sort_by(|&x, &y| arena.by_lag(x, y));
            choose_block_period(arena, list, farey)
        })
        .collect()
}

/// Sets each beat's salience: its weight times the onset curve at the beat, over the block
/// salience, capped at 1, squared.
fn weigh_beat_salience(arena: &mut TrackerArena, beats: &[BeatId], onsets: &[f64], block_salience: &[f64]) {
    for &b in beats {
        let beat = &mut arena.beats[b];
        let i = (beat.time * RATE + LEAD_SAMPLES as f64).round();
        let onset = if i >= 0.0 { onsets.get(i as usize).copied() } else { None }.unwrap_or(1.0);
        // The nearest block, clamped to the blocks there are.
        let block =
            ((beat.time * BLOCKS_PER_SECOND).round().max(0.0) as usize).min(block_salience.len().saturating_sub(1));
        let v = onset * beat.weight;
        let v = match block_salience.get(block) {
            Some(&g) if g > 0.0 => v / g,
            _ => v,
        };
        let v = v.min(1.0);
        beat.salience = v * v;
    }
}

/// Tracks the tempo courses of a periodicity analysis; `None` with fewer than two beat candidates
/// in the onset span.
pub(super) fn track_courses(p: &Periodicity) -> Option<PeriodTracks> {
    let mut arena = TrackerArena::default();
    let mut beats = beats_in_seconds(&mut arena, &p.salience_peaks);
    if !clip_beats(&arena, &mut beats, p.span.first_onset, p.span.last_onset) {
        return None;
    }
    let mut block_periods = periods_in_seconds(&mut arena, &p.block_periods);
    let mut courses = track_into_courses(&mut arena, &block_periods);
    join_continuing_courses(&mut arena, &mut courses);
    let min_length = MinRangeLength::for_input(p.span.duration);
    drop_short_courses(&arena, &mut courses, &mut block_periods, min_length);
    let ranges: Vec<RangeId> = courses.iter().map(|&c| arena.new_range(c, None)).collect();
    let farey = farey_table(8);
    let mut blocks = choose_block_periods(&arena, &mut block_periods, &farey);
    repair_dips(&arena, &mut blocks, &courses);
    let change_points = change_points(&arena, &blocks);
    let salience = block_salience(&arena, &p.salience, &block_periods);
    let salience_extrema: Vec<Peak> = if blocks.len() > 2 {
        extrema(&salience).into_iter().map(|e| Peak { pos: e.position * BLOCK_S, val: e.value }).collect()
    } else {
        Vec::new()
    };
    weigh_beat_salience(&mut arena, &beats, &p.onsets, &salience);
    Some(PeriodTracks {
        arena,
        ranges,
        blocks,
        block_periods,
        change_points,
        salience_extrema,
        beats,
        farey,
        min_length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn track_linking_puts_each_period_in_one_course() {
        let mut arena = TrackerArena::default();
        let block_periods: Vec<Vec<PeriodId>> =
            [100.0, 103.0, 103.0].iter().map(|&lag| vec![arena.periods.alloc(Period::new(lag, 1.0))]).collect();
        let courses = track_into_courses(&mut arena, &block_periods);
        let periods: Vec<&[PeriodId]> = courses.iter().map(|&c| arena.courses[c].periods.as_slice()).collect();
        let all: Vec<PeriodId> = block_periods.concat();
        assert_eq!(periods, [all.as_slice()]);
    }

    fn block_period(candidates: &[(f64, f64)]) -> (Option<f64>, f64) {
        let mut arena = TrackerArena::default();
        let ids: Vec<PeriodId> =
            candidates.iter().map(|&(lag, strength)| arena.periods.alloc(Period::new(lag, strength))).collect();
        let choice = choose_block_period(&arena, &ids, &farey_table(8));
        (choice.period.map(|p| arena.periods[p].lag), choice.confidence)
    }

    #[test]
    fn a_block_without_strength_chooses_no_period() {
        assert_eq!(block_period(&[]), (None, 0.0));
        assert_eq!(block_period(&[(0.5, 0.0), (1.0, 0.0)]), (None, 0.0));
    }

    #[test]
    fn a_block_chooses_its_strongest_period_without_a_series_under_it() {
        assert_eq!(block_period(&[(1.0, 1.0), (2.0, 0.5)]), (Some(1.0), 1.0));
        assert_eq!(block_period(&[(0.67, 0.5), (1.0, 1.0)]), (Some(1.0), 1.0));
    }

    #[test]
    fn a_block_chooses_the_fundamental_of_a_subharmonic_series() {
        assert_eq!(block_period(&[(0.3, 0.5), (0.6, 1.0)]), (Some(0.3), 0.5));
        let sixths = [(0.2, 0.4), (0.4, 0.5), (0.6, 0.8), (0.8, 0.5), (1.0, 0.5), (1.2, 1.0)];
        assert_eq!(block_period(&sixths), (Some(0.2), 0.4));
        let gapped = [(0.2, 0.4), (0.4, 0.5), (0.6, 0.8), (1.0, 0.5), (1.2, 1.0)];
        assert_eq!(block_period(&gapped), (Some(0.6), 0.8));
        assert_eq!(block_period(&[(0.3, 0.5), (0.6, 0.8), (0.9, 1.0)]), (Some(0.3), 0.5));
    }

    fn dipping_blocks(
        n: usize,
        lags: [f64; 2],
        dip: std::ops::Range<usize>,
        confidence: f64,
        dip_confidence: impl Fn(usize) -> f64,
    ) -> (TrackerArena, [CourseId; 2], Vec<BlockChoice>) {
        let mut arena = TrackerArena::default();
        let courses = lags.map(|lag| {
            let periods = (0..n).map(|_| arena.periods.alloc(Period::new(lag, 1.0))).collect();
            arena.courses.alloc(Course { start: 0, periods })
        });
        let blocks = (0..n)
            .map(|b| {
                let (c, confidence) =
                    if dip.contains(&b) { (courses[1], dip_confidence(b)) } else { (courses[0], confidence) };
                BlockChoice { period: arena.courses[c].period_in_block(b), confidence }
            })
            .collect();
        (arena, courses, blocks)
    }

    fn chosen(arena: &TrackerArena, courses: &[CourseId], blocks: &[BlockChoice]) -> Vec<(Option<usize>, f64)> {
        let course_of = |p: PeriodId| courses.iter().position(|&c| arena.courses[c].periods.contains(&p));
        blocks.iter().map(|b| (b.period.and_then(course_of), b.confidence)).collect()
    }

    fn repaired(arena: &TrackerArena, courses: &[CourseId], mut blocks: Vec<BlockChoice>) -> Vec<(Option<usize>, f64)> {
        repair_dips(arena, &mut blocks, courses);
        chosen(arena, courses, &blocks)
    }

    #[test]
    fn an_unconfident_dip_goes_back_to_the_course_around_it() {
        let (arena, courses, blocks) = dipping_blocks(30, [1.0, 0.5], 10..15, 0.8, |_| 0.3);
        assert_eq!(repaired(&arena, &courses, blocks), vec![(Some(0), 0.8); 30]);
    }

    #[test]
    fn a_confident_dip_keeps_its_core() {
        let (arena, courses, blocks) =
            dipping_blocks(50, [1.0, 0.5], 10..40, 0.8, |b| if (14..36).contains(&b) { 0.9 } else { 0.3 });
        let mut want = vec![(Some(0), 0.8); 50];
        want[13] = (Some(1), 0.3);
        want[14..36].fill((Some(1), 0.9));
        assert_eq!(repaired(&arena, &courses, blocks), want);
    }

    #[test]
    fn a_short_confident_dip_goes_back_whole() {
        let (arena, courses, blocks) =
            dipping_blocks(40, [1.0, 0.5], 10..20, 0.8, |b| if (12..19).contains(&b) { 0.9 } else { 0.3 });
        assert_eq!(repaired(&arena, &courses, blocks), vec![(Some(0), 0.8); 40]);
    }

    #[test]
    fn only_a_shorter_period_between_two_changes_is_a_dip() {
        for (lags, dip) in [([0.5, 1.0], 10..20), ([1.0, 0.5], 0..10), ([1.0, 0.5], 20..30)] {
            let (arena, courses, blocks) = dipping_blocks(30, lags, dip, 0.8, |_| 0.3);
            assert_eq!(repaired(&arena, &courses, blocks.clone()), chosen(&arena, &courses, &blocks), "{lags:?}");
        }
    }

    #[test]
    fn beat_salience_is_capped_at_one_and_squared() {
        let salience = |weight: f64| {
            let mut arena = TrackerArena::default();
            let b = arena.new_beat(Beat { time: 0.0, weight, salience: 0.0 });
            weigh_beat_salience(&mut arena, &[b], &[], &[1.0]);
            arena.beats[b].salience
        };
        assert_eq!(salience(0.5), 0.25);
        assert_eq!(salience(3.0), 1.0);
        assert_eq!(salience(1.0), 1.0);
        assert_eq!(salience(-0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(salience(f64::INFINITY), 1.0);
    }

    #[test]
    fn change_points_merge_when_close_and_skip_the_ends() {
        let mut arena = TrackerArena::default();
        let n = 100usize;
        let mut course = |lag: f64| {
            let periods = (0..n).map(|_| arena.periods.alloc(Period::new(lag, 1.0))).collect();
            arena.courses.alloc(Course { start: 0, periods })
        };
        let (full, half, unison) = (course(1.0), course(0.5), course(1.001));
        let blocks: Vec<BlockChoice> = (0..n)
            .map(|b| {
                let c = match b {
                    0..5 | 30..35 | 60.. => half,
                    45..50 => unison,
                    _ => full,
                };
                BlockChoice { period: arena.courses[c].period_in_block(b), confidence: 1.0 }
            })
            .collect();
        assert_eq!(change_points(&arena, &blocks), vec![6.5, 12.0]);
    }
}
