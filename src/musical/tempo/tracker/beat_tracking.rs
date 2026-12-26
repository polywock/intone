//! Beat tracking: splits ranges where their course drifts, grows beat sequences along each period
//! from its strongest beat, settles borders, and keeps one sequence per range as its beats.

use std::collections::HashMap;

use super::arena::TrackerArena;
use super::courses::{BlockChoice, MinRangeLength, PeriodTracks};
use super::math::{continued_fraction, folded_ratio, ratio_closeness};
use super::types::{BLOCK_S, BLOCKS_PER_SECOND, BeatId, CourseId, RangeId};
use crate::dsp::{first_max, first_max_by};

/// Each range's beat sequences.
type Sequences = HashMap<RangeId, Vec<Vec<BeatId>>>;

/// The largest period change between neighboring blocks that still counts as no drift.
const MAX_PERIOD_DRIFT: f64 = 0.004;
/// Consecutive beats of a sequence are this close (relative) to the course period.
const BEAT_STEP_TOLERANCE: f64 = 0.05;
/// A sequence ends where a step leaves `[period / 1.05, period * 1.05]`.
const MAX_STEP_RATIO: f64 = 1.05;
const MIN_STEP_RATIO: f64 = 1.0 / MAX_STEP_RATIO;
/// A sequence continues its neighbors when it agrees with their border beats this well (0 to 1).
const MIN_CONTINUATION_AGREEMENT: f64 = 0.8;

/// The direction a beat sequence grows in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Direction {
    Backward,
    Forward,
}

impl Direction {
    fn sign(self) -> f64 {
        match self {
            Direction::Backward => -1.0,
            Direction::Forward => 1.0,
        }
    }
}

/// What the beat tracking reads from the course tracking.
struct TrackInfo<'a> {
    beats: &'a [BeatId],
    blocks: &'a [BlockChoice],
    farey: &'a [f64],
    min_length: MinRangeLength,
}

/// Where range `r` should split: the block of its first largest period drift above
/// [`MAX_PERIOD_DRIFT`], keeping both parts at least the minimum length. `None` without one.
fn drift_split(arena: &TrackerArena, r: RangeId, min_length: MinRangeLength) -> Option<f64> {
    let (s, e, course) = (arena.ranges[r].start, arena.ranges[r].end, arena.ranges[r].course);
    let min_len = min_length.at(arena.period_at((e + s) * 0.5, course));
    if e - s < 2.0 * min_len {
        return None;
    }
    let lags: Vec<f64> = arena.periods_in(s, e, course).iter().map(|&c| arena.periods[c].lag).collect();
    let n = lags.len();
    let mut drift = vec![0.0; n];
    for k in 1..n {
        drift[k] = folded_ratio(lags[k], lags[k - 1]) - 1.0;
    }
    if n >= 2 {
        drift[0] = drift[1];
    }
    let margin = (min_len * BLOCKS_PER_SECOND).round() as usize;
    if n <= 2 * margin {
        return None;
    }
    // The first largest drift away from both ends.
    let (j, v) = first_max(&drift[margin..n - margin])?;
    (v > MAX_PERIOD_DRIFT).then(|| s + (j + margin) as f64 * BLOCK_S)
}

/// Splits ranges (left part first) where their period drifts too fast ([`drift_split`]).
fn split_drifting(arena: &mut TrackerArena, ranges: &mut Vec<RangeId>, min_length: MinRangeLength) {
    let mut i = 0;
    while i < ranges.len() {
        let r = ranges[i];
        let Some(split) = drift_split(arena, r, min_length) else {
            i += 1;
            continue;
        };
        let (course, start) = (arena.ranges[r].course, arena.ranges[r].start);
        let new = arena.new_range(course, Some((start, split)));
        arena.ranges[r].start = split;
        ranges.insert(i, new);
        arena.link_before(r, new);
        // Look at the new left part next.
    }
}

/// The position of the first strongest beat of positive weight in `(lo, hi]` among `beats`
/// (sorted by time).
fn strongest_beat(arena: &TrackerArena, beats: &[BeatId], lo: f64, hi: f64) -> Option<usize> {
    let inside = beats
        .iter()
        .map(|&b| &arena.beats[b])
        .enumerate()
        .take_while(|(_, beat)| beat.time <= hi)
        .filter(|(_, beat)| beat.time > lo);
    first_max_by(inside, |(_, beat)| beat.weight).filter(|&(_, weight)| weight > 0.0).map(|((k, _), _)| k)
}

/// Where a range's sequences start (positions in the beat list) when its strongest beat `best` is
/// in a block whose chosen period divides the course `period` by `den` and an earlier range's
/// sequence holds `best`: the `den` beats of that sequence from it (forward if they fit, else
/// back), one sequence per phase. `None` to start from `best` alone.
fn phase_seeds(
    arena: &TrackerArena,
    ranges: &[RangeId],
    grown: &HashMap<RangeId, Vec<Vec<usize>>>,
    info: &TrackInfo<'_>,
    best: usize,
    period: f64,
) -> Option<Vec<usize>> {
    let block = usize::try_from((arena.time(info.beats[best]) * BLOCKS_PER_SECOND) as i64).ok()?;
    let chosen = info.blocks.get(block)?.period?;
    let ratio = arena.periods[chosen].lag / period;
    let (num, den) = continued_fraction(ratio, 8);
    let divides = num == 1 && den != 1 && ratio_closeness(ratio, info.farey) > 0.7;
    if !divides {
        return None;
    }
    let source = arena.range_containing(chosen, ranges)?;
    let den = usize::try_from(den).ok()?;
    let (seq, p0) = grown.get(&source)?.iter().find_map(|seq| Some((seq, seq.iter().position(|&b| b == best)?)))?;
    if p0 + den <= seq.len() {
        Some(seq[p0..p0 + den].to_vec())
    } else if p0 + 1 >= den {
        Some((0..den).map(|k| seq[p0 - k]).collect())
    } else {
        None
    }
}

/// The tempo course a sequence follows and the times it may not grow past.
#[derive(Clone, Copy, Debug)]
struct Corridor {
    course: CourseId,
    limit_left: f64,
    limit_right: f64,
}

/// Where a sequence walked by `follow_beats` stopped at the edge of its range.
#[derive(Clone, Copy, Debug)]
struct SequenceEnd {
    direction: Direction,
    last_time: f64,
    step: f64,
}

/// The beats a walk from one seed found, in walking order.
struct Walk {
    beats: Vec<usize>,
    /// Set when the walk stopped for lack of a fitting beat rather than at the corridor limit.
    end: Option<SequenceEnd>,
}

/// Walks beat sequences through the beat candidates `beats` along a corridor's course.
struct BeatWalker<'a> {
    arena: &'a TrackerArena,
    beats: &'a [BeatId],
    corridor: Corridor,
}

impl BeatWalker<'_> {
    fn time(&self, i: usize) -> f64 {
        self.arena.time(self.beats[i])
    }

    /// The beat nearest `expected` strictly within `expected ± tol`, searched from `cur` (exclusive)
    /// in `direction` until the window is left.
    fn search(&self, cur: usize, direction: Direction, expected: f64, tol: f64) -> Option<usize> {
        let (lo, hi) = (expected - tol, expected + tol);
        let (mut nearest, mut nearest_distance) = (None, f64::INFINITY);
        let mut consider = |j: usize, t: f64| {
            if t > lo && t < hi && (t - expected).abs() < nearest_distance {
                nearest_distance = (t - expected).abs();
                nearest = Some(j);
            }
        };
        match direction {
            Direction::Forward => {
                for j in cur + 1..self.beats.len() {
                    let t = self.time(j);
                    if t >= hi {
                        break;
                    }
                    consider(j, t);
                }
            }
            Direction::Backward => {
                for j in (0..cur).rev() {
                    let t = self.time(j);
                    if t <= lo {
                        break;
                    }
                    consider(j, t);
                }
            }
        }
        nearest
    }

    /// Walks from `seed` in `direction` while consecutive beats stay within 5 % of the period.
    fn follow(&self, seed: usize, direction: Direction) -> Walk {
        let Corridor { course, limit_left, limit_right } = self.corridor;
        let mut walk = Walk { beats: Vec::new(), end: None };
        let mut step = self.arena.period_at(self.time(seed), course);
        let mut cur = seed;
        let mut cur_time;
        loop {
            cur_time = self.time(cur);
            if direction == Direction::Backward && cur == 0 {
                break;
            }
            let expected = step * direction.sign() + cur_time;
            let Some(next) = self.search(cur, direction, expected, step * BEAT_STEP_TOLERANCE) else {
                break;
            };
            let next_time = self.time(next);
            let period = self.arena.period_at((next_time + cur_time) * 0.5, course);
            step = (next_time - cur_time).abs();
            if step < period * MIN_STEP_RATIO || step > period * MAX_STEP_RATIO {
                break;
            }
            let beyond = match direction {
                Direction::Forward => next_time > limit_right,
                Direction::Backward => next_time < limit_left,
            };
            if beyond {
                return walk;
            }
            walk.beats.push(next);
            cur = next;
        }
        walk.end = Some(SequenceEnd { direction, last_time: cur_time, step });
        walk
    }
}

/// Splits range `ranges[i]` half a step past where a sequence ended, if both parts keep the
/// minimum length.
fn split_at_sequence_edge(
    arena: &mut TrackerArena,
    ranges: &mut Vec<RangeId>,
    i: usize,
    end: SequenceEnd,
    min_len: f64,
) {
    let r = ranges[i];
    let SequenceEnd { direction, last_time, step } = end;
    let border = last_time + (step * 0.5) * direction.sign();
    let (rs, re, course) = (arena.ranges[r].start, arena.ranges[r].end, arena.ranges[r].course);
    if re - border > min_len && border - rs > min_len {
        match direction {
            Direction::Forward => {
                let new = arena.new_range(course, Some((border, re)));
                arena.ranges[r].end = border;
                ranges.insert(i + 1, new);
                arena.link_after(r, new);
            }
            Direction::Backward => {
                let new = arena.new_range(course, Some((rs, border)));
                arena.ranges[r].start = border;
                // Listed after `r` though it lies before it: the list is in growing order, not time.
                ranges.insert(i + 1, new);
                arena.link_before(r, new);
            }
        }
    }
}

/// Grows each range's beat sequences from its seeds. A range whose first sequence stops short of
/// its corridor is split there; new parts grow when the loop reaches them.
fn grow_sequences(arena: &mut TrackerArena, ranges: &mut Vec<RangeId>, info: &TrackInfo<'_>) -> Sequences {
    let beats = info.beats;
    // Sequences as positions in `beats` while growing.
    let mut grown: HashMap<RangeId, Vec<Vec<usize>>> = HashMap::new();
    let mut i = 0;
    while i < ranges.len() {
        let r = ranges[i];
        i += 1;
        let (s, e, course) = (arena.ranges[r].start, arena.ranges[r].end, arena.ranges[r].course);
        let q = (e - s) * 0.25;
        let Some(best) = strongest_beat(arena, beats, s + q, e - q) else { continue };
        let period = arena.period_at(arena.time(beats[best]), course);
        let min_len = info.min_length.at(period);
        let left_bound = arena.ranges[r].left.map_or(s, |l| arena.ranges[l].start);
        let right_bound = arena.ranges[r].right.map_or(e, |rt| arena.ranges[rt].end);
        let seeds = phase_seeds(arena, ranges, &grown, info, best, period).unwrap_or_else(|| vec![best]);
        let corridor = Corridor { course, limit_left: left_bound - period, limit_right: right_bound + period };
        let mut seqs: Vec<Vec<usize>> = Vec::with_capacity(seeds.len());
        for (k, &seed) in seeds.iter().enumerate() {
            let walker = BeatWalker { arena, beats, corridor };
            let (back, fwd) = (walker.follow(seed, Direction::Backward), walker.follow(seed, Direction::Forward));
            if k == 0 {
                for end in [back.end, fwd.end].into_iter().flatten() {
                    split_at_sequence_edge(arena, ranges, i - 1, end, min_len);
                }
            }
            let mut seq: Vec<usize> = back.beats.into_iter().rev().collect();
            seq.push(seed);
            seq.extend(fwd.beats);
            seqs.push(seq);
        }
        grown.insert(r, seqs);
    }
    let to_beats = |seq: Vec<usize>| seq.into_iter().map(|b| beats[b]).collect();
    grown.into_iter().map(|(r, seqs)| (r, seqs.into_iter().map(to_beats).collect())).collect()
}

/// Moves each border between linked ranges to within half a period of the sequences on both sides.
fn settle_borders(arena: &mut TrackerArena, ranges: &[RangeId], sequences: &Sequences) {
    for &r in ranges {
        let Some(right) = arena.ranges[r].right else { continue };
        let (Some(left_seqs), Some(right_seqs)) = (sequences.get(&r), sequences.get(&right)) else { continue };
        let border = arena.ranges[r].end;
        let half_period = arena.period_at(border, arena.ranges[r].course) * 0.5;
        let last_left = left_seqs.iter().filter_map(|s| s.last()).map(|&b| arena.time(b)).reduce(f64::max);
        let first_right = right_seqs.iter().filter_map(|s| s.first()).map(|&b| arena.time(b)).reduce(f64::min);
        // A side without beats leaves the border where it is.
        let from_left = last_left.map_or(border, |l| border.min(l + half_period));
        let from_right = first_right.map_or(border, |f| border.max(f - half_period));
        let settled = match (from_left != border, from_right != border) {
            (true, true) => (from_left + from_right) * 0.5,
            (true, false) => from_left,
            (false, true) => from_right,
            (false, false) => border,
        };
        arena.move_border(r, right, settled);
    }
}

/// A beat sequence's score in its range.
#[derive(Clone, Copy, Debug)]
struct SequenceScore {
    /// Salience times period strength (and lag) summed over the beats inside the range.
    score: f64,
    /// How many of its beats lie inside the range.
    beats_inside: usize,
}

/// The score of `seq` in range `r`.
fn score_sequence(arena: &TrackerArena, r: RangeId, seq: &[BeatId]) -> SequenceScore {
    let (s, e, course) = (arena.ranges[r].start, arena.ranges[r].end, arena.ranges[r].course);
    let (mut sum, mut count) = (0.0, 0usize);
    for &b in seq {
        let beat = &arena.beats[b];
        if beat.time >= s && beat.time < e {
            let period = &arena.periods[arena.period_id_at(beat.time, course)];
            sum += beat.salience * period.lag * period.strength;
            count += 1;
        }
    }
    SequenceScore { score: sum.max(f64::MIN_POSITIVE), beats_inside: count }
}

/// Scores each range's sequences ([`score_sequence`]), drops those far behind the best, and sets
/// the range's ratio (best over runner-up; one more than the largest ratio without one). Returns
/// each range's best sequence and sorts the ranges by quality.
fn rank_sequences(
    arena: &mut TrackerArena,
    ranges: &mut [RangeId],
    sequences: &mut Sequences,
) -> HashMap<RangeId, usize> {
    let mut best_of = HashMap::new();
    let mut unrivalled: Vec<RangeId> = Vec::new();
    let mut max_ratio = 0.0;
    for &r in ranges.iter() {
        if arena.ranges[r].end - arena.ranges[r].start <= 0.0 {
            continue;
        }
        let Some(seqs) = sequences.get_mut(&r).filter(|v| !v.is_empty()) else {
            arena.ranges[r].ratio = 0.0;
            continue;
        };
        let scores: Vec<SequenceScore> = seqs.iter().map(|seq| score_sequence(arena, r, seq)).collect();
        // `seqs` is not empty.
        let Some((best, best_score)) = first_max_by(0..seqs.len(), |&u| scores[u].score) else { continue };
        let max_inside = scores.iter().map(|s| s.beats_inside).max().unwrap_or(0);
        let kept =
            |u: usize| u == best || (scores[u].beats_inside + 1 >= max_inside && scores[u].score >= best_score * 0.5);
        let second = (0..seqs.len()).filter(|&u| u != best && kept(u)).map(|u| scores[u].score).fold(0.0, f64::max);
        best_of.insert(r, (0..best).filter(|&u| kept(u)).count());
        *seqs = std::mem::take(seqs).into_iter().enumerate().filter(|&(u, _)| kept(u)).map(|(_, seq)| seq).collect();
        if second > 0.0 {
            let ratio = best_score / second;
            arena.ranges[r].ratio = ratio;
            if ratio > max_ratio {
                max_ratio = ratio;
            }
        } else {
            unrivalled.push(r);
        }
    }
    for &r in &unrivalled {
        arena.ranges[r].ratio = max_ratio + 1.0;
    }
    ranges.sort_by(|&a, &b| arena.by_quality_desc(a, b));
    best_of
}

/// The distance from `t` to the nearest beat of `seq`, or to the beat one step beyond either end.
fn sequence_distance(arena: &TrackerArena, seq: &[BeatId], t: f64) -> f64 {
    let time = |i: usize| arena.time(seq[i]);
    let n = seq.len();
    let beyond = (n >= 2).then(|| [time(0) - (time(1) - time(0)), time(n - 1) + (time(n - 1) - time(n - 2))]);
    seq.iter()
        .map(|&b| arena.time(b))
        .chain(beyond.into_iter().flatten())
        .map(|pos| (pos - t).abs())
        .fold(f64::INFINITY, f64::min)
}

/// A neighbor's beats next to the shared border, which a continuing sequence should agree with.
struct BorderBeats<'a> {
    beats: &'a [BeatId],
    half_period: f64,
}

/// The right neighbor's beats from two before its first valid beat to one after it, dropping those
/// from the end that are over half a period past where `seqs` end.
fn right_border<'a>(arena: &'a TrackerArena, r: RangeId, seqs: &[Vec<BeatId>]) -> Option<BorderBeats<'a>> {
    let rr = &arena.ranges[r];
    let right = rr.right?;
    let i = arena.valid_span(right)?.start;
    let beats = &arena.ranges[right].beats;
    let mut window = &beats[i.saturating_sub(2)..=(i + 1).min(beats.len() - 1)];
    let max_last = seqs.iter().map(|s| arena.time(s[s.len() - 1])).fold(f64::NEG_INFINITY, f64::max);
    let half_period = arena.lag_at(rr.end, rr.course) * 0.5;
    while window.len() > 1 && max_last < arena.time(window[window.len() - 1]) - half_period {
        window = &window[..window.len() - 1];
    }
    Some(BorderBeats { beats: window, half_period })
}

/// The left neighbor's beats from one before its last valid beat to two after it, dropping those
/// from the start that are over half a period before where `seqs` start.
fn left_border<'a>(arena: &'a TrackerArena, r: RangeId, seqs: &[Vec<BeatId>]) -> Option<BorderBeats<'a>> {
    let rr = &arena.ranges[r];
    let left = rr.left?;
    let i = arena.valid_span(left)?.end - 1;
    let beats = &arena.ranges[left].beats;
    let mut window = &beats[i.saturating_sub(1)..=(i + 2).min(beats.len() - 1)];
    let min_first = seqs.iter().map(|s| arena.time(s[0])).fold(f64::INFINITY, f64::min);
    let half_period = arena.lag_at(rr.start, rr.course) * 0.5;
    while window.len() > 1 && min_first > arena.time(window[0]) + half_period {
        window = &window[1..];
    }
    Some(BorderBeats { beats: window, half_period })
}

/// The sequence that best continues the neighbors' beats across the borders, if it agrees well
/// enough. The right border is tried first; the left wins only if strictly better.
fn continuing_sequence(arena: &TrackerArena, r: RangeId, seqs: &[Vec<BeatId>]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for border in [right_border(arena, r, seqs), left_border(arena, r, seqs)].into_iter().flatten() {
        let half_period = border.half_period;
        let count = border.beats.len() as f64;
        // Agreement starts at 1 and loses up to 1 / count per border beat, by its distance.
        let agreement = |seq: &Vec<BeatId>| {
            border.beats.iter().fold(1.0, |agreement, &b| {
                let distance = sequence_distance(arena, seq, arena.time(b)).min(half_period);
                agreement - distance / half_period / count
            })
        };
        let Some((most_agreeing, max_agreement)) = first_max_by(0..seqs.len(), |&u| agreement(&seqs[u])) else {
            continue;
        };
        if best.is_none_or(|(_, agreement)| max_agreement > agreement) {
            best = Some((most_agreeing, max_agreement));
        }
    }
    let (sequence, agreement) = best?;
    (agreement > MIN_CONTINUATION_AGREEMENT).then_some(sequence)
}

/// Gives every range its chosen sequence as beats.
fn choose_sequences(
    arena: &mut TrackerArena,
    ranges: &[RangeId],
    sequences: &Sequences,
    best_of: &HashMap<RangeId, usize>,
) {
    for &r in ranges {
        let (Some(seqs), Some(&best)) = (sequences.get(&r), best_of.get(&r)) else { continue };
        if seqs[best].is_empty() {
            continue;
        }
        let continuing = if seqs.len() >= 2 { continuing_sequence(arena, r, seqs) } else { None };
        arena.ranges[r].beats.clone_from(&seqs[continuing.unwrap_or(best)]);
    }
}

/// Closes the gap between linked ranges: while it is at least half a period, the side whose next
/// beat into the gap is more salient (the right one on ties) extends. The border then moves to the
/// right side's first beat, or the left side's next beat if that comes first.
fn close_gaps(arena: &mut TrackerArena, ranges: &[RangeId]) {
    for &r in ranges {
        let Some(right) = arena.ranges[r].right else { continue };
        let (Some(left_span), Some(right_span)) = (arena.valid_span(r), arena.valid_span(right)) else {
            continue;
        };
        // The positions of the left side's last and the right side's first beat.
        let (mut i_left, mut i_right) = (left_span.end - 1, right_span.start);
        let (left_beats, right_beats) = (&arena.ranges[r].beats, &arena.ranges[right].beats);
        let half_period = arena.period_at(arena.time(left_beats[i_left]), arena.ranges[r].course) * 0.5;
        loop {
            let (gap_start, gap_end) = (arena.time(left_beats[i_left]), arena.time(right_beats[i_right]));
            if gap_end - gap_start < half_period {
                break;
            }
            // Salience of the next beat into the gap, if it stays half a period clear of the other side.
            let next_left = left_beats
                .get(i_left + 1)
                .map(|&b| &arena.beats[b])
                .filter(|beat| beat.time <= gap_end - half_period)
                .map(|beat| beat.salience);
            let prev_right = i_right
                .checked_sub(1)
                .map(|j| &arena.beats[right_beats[j]])
                .filter(|beat| beat.time >= gap_start + half_period)
                .map(|beat| beat.salience);
            let right_wins = match (next_left, prev_right) {
                (None, None) => break,
                (Some(a), Some(b)) => a <= b,
                (Some(_), None) => false,
                (None, Some(_)) => true,
            };
            if right_wins {
                i_right -= 1;
            } else {
                i_left += 1;
            }
        }
        let first_right = arena.time(right_beats[i_right]);
        let next_left = left_beats.get(i_left + 1).map_or(f64::INFINITY, |&b| arena.time(b));
        arena.move_border(r, right, first_right.min(next_left));
    }
}

/// Marks a range as joining its right neighbor seamlessly when both hold the same four beats around
/// the border and the period barely changes there.
fn mark_seamless_joins(arena: &mut TrackerArena, ranges: &[RangeId]) {
    for &r in ranges {
        let rr = &arena.ranges[r];
        let (Some(right), Some(span)) = (rr.right, arena.valid_span(r)) else { continue };
        let Some((first_right, _)) = arena.beat_span(right) else { continue };
        let (beats, i_last) = (&rr.beats, span.end - 1);
        let last = beats[i_last];
        if i_last < 1 || i_last + 2 >= beats.len() {
            continue;
        }
        let around = &beats[i_last - 1..=i_last + 2];
        let shared = around.iter().all(|&b| arena.nearest_beat(arena.time(b), right) == Some(b))
            && arena.nearest_beat(arena.time(around[2]), right) == Some(first_right);
        if !shared {
            continue;
        }
        let course = &arena.courses[rr.course];
        let border = course.offset_at((arena.time(last) + arena.time(first_right)) * 0.5);
        let Ok(border_block) = usize::try_from(border) else { continue };
        if border_block < 1 || border_block + 1 >= course.periods.len() {
            continue;
        }
        let lag = |block: usize| arena.periods[course.periods[block]].lag;
        if folded_ratio(lag(border_block - 1), lag(border_block + 1)) - 1.0 < MAX_PERIOD_DRIFT {
            arena.ranges[r].joins_right = true;
        }
    }
}

/// Splits, grows, chooses and settles the ranges' beat sequences and borders.
pub(super) fn track_beats(tracks: &mut PeriodTracks) {
    let PeriodTracks { arena, ranges, blocks, beats, farey, min_length, .. } = tracks;
    let info = TrackInfo {
        beats: beats.as_slice(),
        blocks: blocks.as_slice(),
        farey: farey.as_slice(),
        min_length: *min_length,
    };
    split_drifting(arena, ranges, info.min_length);
    ranges.sort_by(|&a, &b| arena.by_mid_period(a, b));
    let mut sequences = grow_sequences(arena, ranges, &info);
    settle_borders(arena, ranges, &sequences);
    let best_of = rank_sequences(arena, ranges, &mut sequences);
    choose_sequences(arena, ranges, &sequences, &best_of);
    close_gaps(arena, ranges);
    mark_seamless_joins(arena, ranges);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::tempo::tracker::math::farey_table;
    use crate::musical::tempo::tracker::types::{Beat, Course, Period};

    fn course(arena: &mut TrackerArena, lag: impl Fn(usize) -> f64) -> CourseId {
        let periods = (0..100).map(|b| arena.periods.alloc(Period::new(lag(b), 1.0))).collect();
        arena.courses.alloc(Course { start: 0, periods })
    }

    fn spans(arena: &TrackerArena, ranges: &[RangeId]) -> Vec<(f64, f64)> {
        ranges.iter().map(|&r| (arena.ranges[r].start, arena.ranges[r].end)).collect()
    }

    #[test]
    fn a_range_splits_where_its_period_jumps() {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, |b| if b < 50 { 0.5 } else { 0.51 });
        let mut ranges = vec![arena.new_range(c, None)];
        split_drifting(&mut arena, &mut ranges, MinRangeLength::for_input(20.0));
        assert_eq!(spans(&arena, &ranges), [(0.0, 10.0), (10.0, 20.0)]);
        assert_eq!(arena.ranges[ranges[0]].right, Some(ranges[1]));
        assert_eq!(arena.ranges[ranges[1]].left, Some(ranges[0]));
    }

    #[test]
    fn a_range_does_not_split_at_a_slow_drift_or_near_its_ends() {
        let mut arena = TrackerArena::default();
        let slow = course(&mut arena, |b| 0.5 * 1.001f64.powi(b as i32));
        let early = course(&mut arena, |b| if b < 5 { 0.5 } else { 0.6 });
        for c in [slow, early] {
            let mut ranges = vec![arena.new_range(c, None)];
            split_drifting(&mut arena, &mut ranges, MinRangeLength::for_input(20.0));
            assert_eq!(spans(&arena, &ranges), [(0.0, 20.0)]);
        }
    }

    fn gapped_ranges(border_left: f64, border_right: f64, salience: [f64; 2]) -> (TrackerArena, [RangeId; 2]) {
        offset_ranges(border_left, border_right, salience, 0.0)
    }

    fn offset_ranges(
        border_left: f64,
        border_right: f64,
        salience: [f64; 2],
        offset: f64,
    ) -> (TrackerArena, [RangeId; 2]) {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, |_| 0.5);
        let ranges = [arena.new_range(c, Some((0.0, border_left))), arena.new_range(c, Some((border_right, 20.0)))];
        arena.link_after(ranges[0], ranges[1]);
        for (r, (salience, offset)) in ranges.into_iter().zip(salience.into_iter().zip([0.0, offset])) {
            let time = |k: i32| 0.5 * f64::from(k) + offset;
            let beats = (0..40).map(|k| arena.new_beat(Beat { time: time(k), salience, ..Beat::default() }));
            arena.ranges[r].beats = beats.collect();
        }
        (arena, ranges)
    }

    fn border(arena: &TrackerArena, [left, right]: [RangeId; 2]) -> [f64; 4] {
        let (l, r) = (&arena.ranges[left], &arena.ranges[right]);
        let (last_left, first_right) = (arena.beat_span(left).unwrap().1, arena.beat_span(right).unwrap().0);
        [l.end, r.start, arena.time(last_left), arena.time(first_right)]
    }

    #[test]
    fn the_more_salient_side_closes_a_gap() {
        let (mut arena, ranges) = gapped_ranges(4.0, 6.0, [0.9, 0.5]);
        close_gaps(&mut arena, &ranges);
        assert_eq!(border(&arena, ranges), [6.0, 6.0, 5.5, 6.0]);
        let (mut arena, ranges) = gapped_ranges(4.0, 6.0, [0.5, 0.5]);
        close_gaps(&mut arena, &ranges);
        assert_eq!(border(&arena, ranges), [4.0, 4.0, 3.5, 4.0]);
    }

    #[test]
    fn a_beat_too_close_to_the_other_side_stays_out_of_the_range() {
        let (mut arena, ranges) = offset_ranges(4.0, 6.0, [0.9, 0.5], 0.2);
        close_gaps(&mut arena, &ranges);
        assert_eq!(border(&arena, ranges), [6.0, 6.0, 5.5, 6.2]);
        let (mut arena, ranges) = offset_ranges(4.0, 6.0, [0.5, 0.9], 0.2);
        close_gaps(&mut arena, &ranges);
        assert_eq!(border(&arena, ranges), [4.0, 4.0, 3.5, 4.2]);
    }

    fn candidates(arena: &mut TrackerArena, times: impl IntoIterator<Item = f64>) -> Vec<BeatId> {
        times.into_iter().map(|time| arena.new_beat(Beat { time, weight: 1.0, salience: 1.0 })).collect()
    }

    type SequenceTimes = Vec<Vec<f64>>;

    fn grown(times: impl IntoIterator<Item = f64>) -> (Vec<(f64, f64)>, Vec<SequenceTimes>) {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, |_| 0.5);
        let beats = candidates(&mut arena, times);
        let mut ranges = vec![arena.new_range(c, None)];
        let (blocks, farey) = (vec![BlockChoice::default(); 100], farey_table(8));
        let info =
            TrackInfo { beats: &beats, blocks: &blocks, farey: &farey, min_length: MinRangeLength::for_input(20.0) };
        let sequences = grow_sequences(&mut arena, &mut ranges, &info);
        let times_of = |seq: &Vec<BeatId>| seq.iter().map(|&b| arena.time(b)).collect();
        let seqs =
            ranges.iter().map(|r| sequences.get(r).map_or(Vec::new(), |s| s.iter().map(times_of).collect())).collect();
        (spans(&arena, &ranges), seqs)
    }

    #[test]
    fn a_sequence_follows_the_period_through_the_candidates() {
        let mut times: Vec<f64> = (0..40).map(|k| 0.5 * f64::from(k)).collect();
        times.insert(7, 3.2);
        let (spans, seqs) = grown(times);
        assert_eq!(spans, [(0.0, 20.0)]);
        assert_eq!(seqs, [vec![(0..40).map(|k| 0.5 * f64::from(k)).collect::<Vec<f64>>()]]);
    }

    #[test]
    fn a_range_splits_where_its_sequence_stops() {
        let (spans, seqs) = grown((0..24).map(|k| 0.5 * f64::from(k)));
        assert_eq!(spans, [(0.0, 11.75), (11.75, 20.0)]);
        assert_eq!(seqs, [vec![(0..24).map(|k| 0.5 * f64::from(k)).collect::<Vec<f64>>()], vec![]]);
    }

    #[test]
    fn ranking_keeps_the_close_runners_up_and_sorts_the_ranges_by_quality() {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, |_| 0.5);
        let [long, short] = [(0.0, 10.0), (10.0, 14.0)].map(|span| arena.new_range(c, Some(span)));
        let sequence = |arena: &mut TrackerArena, from: f64, n: i32, salience: f64| -> Vec<BeatId> {
            (0..n).map(|k| arena.new_beat(Beat { time: from + 0.5 * f64::from(k), weight: 1.0, salience })).collect()
        };
        let long_seqs = vec![
            sequence(&mut arena, 0.25, 20, 0.8),
            sequence(&mut arena, 0.0, 20, 1.0),
            sequence(&mut arena, 0.0, 5, 1.0),
        ];
        let short_seqs = vec![sequence(&mut arena, 10.0, 8, 1.0)];
        let mut sequences: Sequences = [(long, long_seqs.clone()), (short, short_seqs)].into_iter().collect();
        let mut ranges = vec![long, short];
        let best_of = rank_sequences(&mut arena, &mut ranges, &mut sequences);
        assert_eq!(sequences[&long], long_seqs[..2]);
        assert_eq!((best_of[&long], best_of[&short]), (1, 0));
        assert!((arena.ranges[long].ratio - 1.25).abs() < 1e-6);
        assert_eq!(arena.ranges[short].ratio, arena.ranges[long].ratio + 1.0);
        assert_eq!(ranges, [short, long]);
    }

    fn left_neighbor() -> (TrackerArena, RangeId) {
        let mut arena = TrackerArena::default();
        let c = course(&mut arena, |_| 0.5);
        let [left, r] = [(0.0, 5.0), (5.0, 10.0)].map(|span| arena.new_range(c, Some(span)));
        arena.link_after(left, r);
        arena.ranges[left].beats = candidates(&mut arena, (0..20).map(|k| 0.5 * f64::from(k)));
        (arena, r)
    }

    #[test]
    fn the_sequence_that_continues_the_neighbors_beats_is_chosen() {
        let (mut arena, r) = left_neighbor();
        let seqs = vec![
            candidates(&mut arena, (0..10).map(|k| 5.25 + 0.5 * f64::from(k))),
            candidates(&mut arena, (0..10).map(|k| 5.0 + 0.5 * f64::from(k))),
        ];
        assert_eq!(continuing_sequence(&arena, r, &seqs), Some(1));
        let seqs = vec![
            candidates(&mut arena, (0..10).map(|k| 5.15 + 0.5 * f64::from(k))),
            candidates(&mut arena, (0..10).map(|k| 5.35 + 0.5 * f64::from(k))),
        ];
        assert_eq!(continuing_sequence(&arena, r, &seqs), None);
        arena.unlink_left(r);
        assert_eq!(continuing_sequence(&arena, r, &seqs[..1]), None);
    }

    #[test]
    fn a_one_beat_gap_stays_and_the_border_moves_to_the_right_beat() {
        let (mut arena, ranges) = gapped_ranges(4.0, 3.9, [0.5, 0.9]);
        close_gaps(&mut arena, &ranges);
        assert_eq!(border(&arena, ranges), [4.0, 4.0, 3.5, 4.0]);
    }
}
