//! Refines onsets against the segmentations: pitched segments confirm or add onsets, energy and
//! sibilant segments match them, sibilants attach to neighbors, and pitched onsets absorb an
//! earlier weaker onset.

use super::result::{Attach, SepFlags};
use super::segments::{Segment, SegmentKind, SeparationMatch};
use super::sep_store::{SepId, SepStore, new_separation};
use crate::analysis::separations::skip_attacks;
use crate::dsp::{VOICED_Q, grid_point};
use crate::util::index::{clamp_to_len, clamped_slice};

/// Half-width of the window in which segment starts and onsets are matched (seconds).
pub(super) const MATCH_WINDOW: f64 = 0.07;
/// A pitched onset whose start lies this close before its attack may absorb an earlier onset.
const ATTACK_LEAD_S: f64 = 0.01;

/// The block curves refinement reads.
#[derive(Clone, Copy, Debug)]
pub(super) struct RefinementInput<'a> {
    /// The block's duration (seconds).
    pub(super) dur: f64,
    pub(super) p95: f64,
    /// The quality where the pitch is stable (0 elsewhere).
    pub(super) q: &'a [f64],
    pub(super) energy: &'a [f64],
}

/// A block's segmentations, each ordered by start.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct BlockSegments {
    pub(super) pitched: Vec<Segment>,
    pub(super) energy: Vec<Segment>,
    pub(super) sibilants: Vec<Segment>,
    pub(super) silent: Vec<Segment>,
}

/// Whether any grid point in `[a, b)` is voiced.
fn voiced(q: &[f64], a: i64, b: i64) -> bool {
    clamped_slice(q, a, b).iter().any(|&v| v > VOICED_Q)
}

/// The segments of all `lists`, ordered by start (ties in list order).
fn sorted_view(lists: Vec<&mut Vec<Segment>>) -> Vec<&mut Segment> {
    let mut view: Vec<&mut Segment> = lists.into_iter().flat_map(|l| l.iter_mut()).collect();
    view.sort_by(|a, b| a.start.total_cmp(&b.start));
    view
}

/// Evidence that keeps an onset a sibilant covers.
const CONFIRMED: SepFlags = SepFlags::PITCHED_ONSET.union(SepFlags::ENERGY_MATCH).union(SepFlags::SIBILANT);

/// The separations refinement edits, and what they need to match a segment.
struct Refiner<'a> {
    store: &'a mut SepStore,
    /// Ordered by attack time.
    separations: &'a mut Vec<SepId>,
    /// Only separations stronger than this match.
    min_strength: f64,
    /// The block's duration (seconds).
    dur: f64,
}

impl Refiner<'_> {
    /// Matching of segment starts to the separations, within [`MATCH_WINDOW`].
    fn matching(&self) -> SeparationMatch<'_> {
        SeparationMatch {
            store: self.store,
            separations: self.separations,
            min_strength: self.min_strength,
            window: MATCH_WINDOW,
            dur: self.dur,
        }
    }

    /// Drops unvoiced pitched segments, giving their extent to the previous one (or the next at
    /// the start). A voiced segment's onset is marked pitched. One without an onset gets a new
    /// pitched onset up to 70 ms before it, if the quality `q` dips since the previous segment.
    fn mark_pitched_onsets(&mut self, pitched: &mut Vec<Segment>, q: &[f64]) {
        let (store, separations) = (&mut *self.store, &mut *self.separations);
        let mut kept: Vec<Segment> = Vec::with_capacity(pitched.len());
        let mut carried_ext_start = None;
        let mut insert_at = 0;
        for mut s in pitched.drain(..) {
            if kept.is_empty()
                && let Some(t) = carried_ext_start.take()
            {
                s.ext_start = t;
            }
            if !voiced(q, grid_point(s.start), grid_point(s.end)) {
                #[cfg(test)]
                diag::log(diag::Pitched { start: s.start, end: s.end, state: diag::State::Unvoiced });
                match kept.last_mut() {
                    Some(p) => p.ext_end = s.ext_end,
                    None => carried_ext_start = Some(s.ext_start),
                }
                continue;
            }
            if let Some(id) = s.separation {
                #[cfg(test)]
                diag::log(diag::Pitched {
                    start: s.start,
                    end: s.end,
                    state: diag::State::Matched(store[id].attack_time),
                });
                store[id].flags |= SepFlags::PITCHED_ONSET;
            } else {
                let prev_end = kept.last().map_or(0.0, |p| p.end);
                let (prev_end_point, start_point) = (grid_point(prev_end), grid_point(s.start));
                let dips = clamped_slice(q, prev_end_point, start_point + 1).iter().any(|&v| v < VOICED_Q);
                #[cfg(test)]
                diag::log(diag::Pitched {
                    start: s.start,
                    end: s.end,
                    state: if dips {
                        diag::State::Created(s.ext_start.max(s.start - MATCH_WINDOW), s.start - prev_end)
                    } else {
                        diag::State::NoDip
                    },
                });
                if dips {
                    let t = s.ext_start.max(s.start - MATCH_WINDOW);
                    insert_at = skip_attacks(store, separations, insert_at, |a| a <= t);
                    let id = store.alloc(new_separation(SepFlags::PITCHED_ONSET, t, 1.0));
                    separations.insert(insert_at, id);
                    s.separation = Some(id);
                    s.ext_start = t;
                    if let Some(p) = kept.last_mut() {
                        p.ext_end = t;
                    }
                }
            }
            kept.push(s);
        }
        *pitched = kept;
    }

    /// Joins energy segments less than 30 ms apart, drops those voiced by the quality `q`, and
    /// confirms the onsets matching the rest, which then start at their onset.
    fn match_energy_segments(&mut self, pitched: &mut Vec<Segment>, energy_segs: &mut Vec<Segment>, q: &[f64]) {
        energy_segs.dedup_by(|cur, prev| {
            let close = cur.start - prev.end < 0.03;
            if close {
                prev.end = cur.end;
            }
            close
        });
        energy_segs.retain(|g| !voiced(q, grid_point(g.start), grid_point(g.end)));
        let mut combined = sorted_view(vec![pitched, energy_segs]);
        self.matching().assign(&mut combined, SegmentKind::Energy);
        for g in &mut combined {
            if g.kind == SegmentKind::Energy
                && let Some(id) = g.separation
            {
                g.start = self.store[id].attack_time;
                self.store[id].flags |= SepFlags::ENERGY_MATCH;
            }
        }
    }

    /// Confirms the onsets matching sibilants, adds one at each unmatched sibilant, and drops the
    /// unconfirmed onsets each sibilant covers.
    fn match_sibilants(&mut self, pitched: &mut Vec<Segment>, sibilants: &mut Vec<Segment>) {
        let mut combined = sorted_view(vec![pitched, sibilants]);
        self.matching().assign(&mut combined, SegmentKind::Sibilant);
        let (store, separations) = (&mut *self.store, &mut *self.separations);
        let mut pos = 0;
        for g in combined.iter_mut().filter(|g| g.kind == SegmentKind::Sibilant) {
            // An onset an earlier sibilant's cleanup dropped no longer matches: the sibilant is
            // unmatched then.
            let matched = g.separation.and_then(|id| separations.iter().position(|&s| s == id).map(|idx| (id, idx)));
            let idx = match matched {
                None => {
                    let t = g.start;
                    pos = skip_attacks(store, separations, pos, |a| a <= t);
                    let id = store.alloc(new_separation(SepFlags::SIBILANT, t, 1.0));
                    separations.insert(pos, id);
                    g.separation = Some(id);
                    pos
                }
                Some((id, idx)) => {
                    g.start = store[id].attack_time;
                    store[id].flags |= SepFlags::SIBILANT;
                    pos = idx;
                    idx
                }
            };
            let after = idx + 1;
            let end = separations[after..]
                .iter()
                .position(|&id| g.end < store[id].attack_time)
                .map_or(separations.len(), |k| after + k);
            let kept: Vec<SepId> =
                separations.drain(after..end).filter(|&id| store[id].flags.intersects(CONFIRMED)).collect();
            separations.splice(after..after, kept);
        }
    }

    /// Where a sibilant directly precedes an onset-led pitched segment (within the match window),
    /// the onset takes the sibilant's start and strength, and the sibilant's own separation is
    /// dropped. Returns which segments of `combined` were used so.
    fn sibilant_starts(&mut self, combined: &mut [&mut Segment]) -> Vec<bool> {
        let (store, separations) = (&mut *self.store, &mut *self.separations);
        let mut used = vec![false; combined.len()];
        for i in 1..combined.len() {
            let (head, tail) = combined.split_at_mut(i);
            let (prv, cur) = (&mut *head[i - 1], &mut *tail[0]);
            let (SegmentKind::Pitched, Some(cur_sep), SegmentKind::Sibilant) = (cur.kind, cur.separation, prv.kind)
            else {
                continue;
            };
            let t = prv.start;
            if store[cur_sep].attack_time - MATCH_WINDOW < t {
                let reference = prv.separation.map_or(1.0, |id| store[id].strength);
                store[cur_sep].start_time = t;
                store[cur_sep].reference_strength = reference;
                cur.ext_start = cur.ext_start.min(t);
                if let Some(own) = prv.separation
                    && own != cur_sep
                {
                    separations.retain(|&s| s != own);
                    prv.separation = None;
                }
                used[i - 1] = true;
            }
        }
        used
    }

    /// A pitched onset takes the start and strength of the best-scoring onset stronger than
    /// `min_strength` within the match window before it; onsets from that one up to it are dropped.
    fn absorb_earlier_onsets(&mut self, combined: &[&mut Segment]) {
        let (store, separations) = (&mut *self.store, &mut *self.separations);
        let mut pos = 0;
        for g in combined {
            let (SegmentKind::Pitched, Some(sp)) = (g.kind, g.separation) else { continue };
            let attack = store[sp].attack_time;
            if store[sp].start_time < attack - ATTACK_LEAD_S {
                continue;
            }
            let mut best: Option<(usize, f64)> = None;
            while pos < separations.len() {
                let id = separations[pos];
                let c = &store[id];
                if id == sp || attack <= c.attack_time {
                    break;
                }
                if attack - MATCH_WINDOW < c.attack_time && self.min_strength < c.strength {
                    let closeness = 1.0 - (attack - c.attack_time) / MATCH_WINDOW;
                    let score = closeness * c.strength * c.energy_rise;
                    if best.is_none_or(|(_, s)| s < score) {
                        best = Some((pos, score));
                    }
                }
                pos += 1;
            }
            if let Some((k, _)) = best {
                let b = separations[k];
                store[sp].start_time = store[b].start_time;
                store[sp].reference_strength = store[b].strength;
                separations.drain(k..pos);
                pos = k;
            }
        }
    }
}

/// The minimum energy over `[a, b)` (clamped to the curve), or the energy at `a` (clamped) when
/// that is empty.
fn energy_min(energy: &[f64], a: i64, b: i64) -> f64 {
    let span = clamped_slice(energy, a, b);
    if span.is_empty() {
        energy[clamp_to_len(a, energy.len() - 1)]
    } else {
        span.iter().copied().fold(f64::INFINITY, f64::min)
    }
}

/// Where a sibilant's outer thirds end and start, as fractions of its length.
const SIBILANT_THIRDS: (f64, f64) = (0.33, 0.66);

/// Attaches each unused sibilant to the neighbor with signal, or with signal on both sides the one
/// with the deeper energy minimum.
fn attach_sibilants(store: &mut SepStore, combined: &[&mut Segment], used: &[bool], energy: &[f64]) {
    for (i, g) in combined.iter().enumerate() {
        let (SegmentKind::Sibilant, Some(id)) = (g.kind, g.separation) else { continue };
        if used[i] {
            continue;
        }
        let with_signal = |s: &Segment| s.kind.carries_energy();
        let before = i.checked_sub(1).map(|j| &*combined[j]).filter(|p| with_signal(p));
        let after = combined.get(i + 1).map(|s| &**s).filter(|x| with_signal(x));
        store[id].attach = match (before, after) {
            (None, None) => Attach::Neither,
            (None, Some(_)) => Attach::Next,
            (Some(_), None) => Attach::Previous,
            (Some(p), Some(x)) => {
                let length = g.end - g.start;
                let (first_third, last_third) = SIBILANT_THIRDS;
                let min_before = energy_min(energy, grid_point(p.end), grid_point(g.start + length * first_third));
                let min_after = energy_min(energy, grid_point(g.start + length * last_third), grid_point(x.start));
                if min_after <= min_before { Attach::Previous } else { Attach::Next }
            }
        };
    }
}

/// The share of the block's 95th-percentile onset strength a separation needs to stand out.
pub(super) const P95_SHARE: f64 = 0.3;

/// Least strength a separation needs to match a segment, given the block's `p95`.
pub(super) fn min_match_strength(p95: f64) -> f64 {
    (p95 * P95_SHARE).max(0.7)
}

/// Refines `separations` (ordered by attack time) against the block's segmentations.
pub(super) fn refine_separations(
    input: &RefinementInput,
    store: &mut SepStore,
    separations: &mut Vec<SepId>,
    segments: &mut BlockSegments,
) {
    let BlockSegments { pitched, energy: energy_segs, sibilants, silent } = segments;
    let mut refiner = Refiner { store, separations, min_strength: min_match_strength(input.p95), dur: input.dur };
    refiner.mark_pitched_onsets(pitched, input.q);
    refiner.match_energy_segments(pitched, energy_segs, input.q);
    refiner.match_sibilants(pitched, sibilants);
    let mut combined = sorted_view(vec![pitched, sibilants, silent]);
    let used = refiner.sibilant_starts(&mut combined);
    refiner.absorb_earlier_onsets(&combined);
    attach_sibilants(refiner.store, &combined, &used, input.energy);
}

/// Test diagnostics: what became of each pitched segment, logged per thread while enabled.
#[cfg(test)]
pub(super) mod diag {
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(in crate::analysis::engine) enum State {
        Unvoiced,
        /// Matched to the separation attacking at this time.
        Matched(f64),
        NoDip,
        /// A pitched onset added at this time, after a gap of this many seconds.
        Created(f64, f64),
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(in crate::analysis::engine) struct Pitched {
        pub(in crate::analysis::engine) start: f64,
        pub(in crate::analysis::engine) end: f64,
        pub(in crate::analysis::engine) state: State,
    }

    thread_local! {
        static LOG: RefCell<Option<Vec<Pitched>>> = const { RefCell::new(None) };
    }

    pub(in crate::analysis::engine) fn log(p: Pitched) {
        LOG.with(|l| {
            if let Some(v) = l.borrow_mut().as_mut() {
                v.push(p);
            }
        });
    }

    /// Runs `f` with the log enabled and returns what it logged.
    pub(in crate::analysis::engine) fn logged<T>(f: impl FnOnce() -> T) -> (T, Vec<Pitched>) {
        LOG.with(|l| *l.borrow_mut() = Some(Vec::new()));
        let out = f();
        (out, LOG.with(|l| l.borrow_mut().take().unwrap_or_default()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::engine::result::{Band, Separation};
    use crate::dsp::grid_time;
    use crate::util::index::index_of;

    /// A segment of `kind` over `start..end` seconds, started by `separation`.
    fn segment(kind: SegmentKind, start: f64, end: f64, separation: Option<SepId>) -> Segment {
        Segment { separation, ..Segment::new(start, end, kind) }
    }

    /// A low-band onset at `t` seconds of `strength`, with an energy rise of 1.
    fn onset(store: &mut SepStore, t: f64, strength: f64) -> SepId {
        store.alloc(Separation { energy_rise: 1.0, ..new_separation(Band::Low.flag(), t, strength) })
    }

    fn attacks(store: &SepStore, separations: &[SepId]) -> Vec<f64> {
        separations.iter().map(|&id| store[id].attack_time).collect()
    }

    /// A refiner of `separations` in a block of 3 s, matching those stronger than 0.7.
    fn refiner<'a>(store: &'a mut SepStore, separations: &'a mut Vec<SepId>) -> Refiner<'a> {
        Refiner { store, separations, min_strength: 0.7, dur: 3.0 }
    }

    #[test]
    fn unvoiced_pitched_segments_go_and_a_quality_dip_starts_a_new_onset() {
        // Voiced over 0.1..0.3 s and 0.6..1.2 s. Of the segments, the first and the one at 0.32 s
        // are unvoiced; the one at 0.6 s (claiming back to 0.45 s) has no onset but a dip before
        // it; the one at 0.92 s has none and follows without a dip.
        let q: Vec<f64> = (0..600)
            .map(|k| {
                let t = grid_time(k);
                if (0.1..0.3).contains(&t) || (0.6..1.2).contains(&t) { 0.9 } else { 0.0 }
            })
            .collect();
        let mut store = SepStore::new();
        let (first, later) = (onset(&mut store, 0.1, 1.0), onset(&mut store, 0.7, 1.0));
        let mut separations = vec![first, later];
        let mut pitched = vec![
            segment(SegmentKind::Pitched, 0.0, 0.05, None),
            segment(SegmentKind::Pitched, 0.1, 0.3, Some(first)),
            segment(SegmentKind::Pitched, 0.32, 0.5, None),
            Segment { ext_start: 0.45, ..segment(SegmentKind::Pitched, 0.6, 0.9, None) },
            segment(SegmentKind::Pitched, 0.92, 1.2, None),
        ];
        refiner(&mut store, &mut separations).mark_pitched_onsets(&mut pitched, &q);

        assert!(store[first].flags.intersects(SepFlags::PITCHED_ONSET));
        let dip_onset = 0.6 - MATCH_WINDOW;
        assert_eq!(attacks(&store, &separations), [0.1, dip_onset, 0.7]);
        let added = separations[1];
        assert_eq!(store[added].flags, SepFlags::PITCHED_ONSET);
        let extents: Vec<(f64, f64)> = pitched.iter().map(|g| (g.ext_start, g.ext_end)).collect();
        assert_eq!(extents, [(0.0, dip_onset), (dip_onset, 0.9), (0.92, 1.2)]);
        let starts: Vec<Option<SepId>> = pitched.iter().map(|g| g.separation).collect();
        assert_eq!(starts, [Some(first), Some(added), None]);
    }

    #[test]
    fn a_sibilant_just_before_an_onset_starts_its_note() {
        // Sibilants at 1 s (with a separation of strength 2), at 2 s (without one) and at 3 s, each
        // followed by a pitched onset: 60 ms after the first two sibilants start, 200 ms after the
        // third, which is too late.
        let mut store = SepStore::new();
        let sibilant_1 = store.alloc(new_separation(SepFlags::SIBILANT, 1.0, 2.0));
        let sibilant_3 = store.alloc(new_separation(SepFlags::SIBILANT, 3.0, 1.0));
        let pitched: Vec<SepId> = [1.06, 2.06, 3.2].iter().map(|&t| onset(&mut store, t, 1.0)).collect();
        let mut separations = vec![sibilant_1, pitched[0], pitched[1], sibilant_3, pitched[2]];
        let mut segments = [
            segment(SegmentKind::Sibilant, 1.0, 1.05, Some(sibilant_1)),
            segment(SegmentKind::Pitched, 1.05, 1.5, Some(pitched[0])),
            segment(SegmentKind::Sibilant, 2.0, 2.05, None),
            segment(SegmentKind::Pitched, 2.05, 2.5, Some(pitched[1])),
            segment(SegmentKind::Sibilant, 3.0, 3.1, Some(sibilant_3)),
            segment(SegmentKind::Pitched, 3.1, 3.5, Some(pitched[2])),
        ];
        let mut combined: Vec<&mut Segment> = segments.iter_mut().collect();
        let used = refiner(&mut store, &mut separations).sibilant_starts(&mut combined);

        assert_eq!(used, [true, false, true, false, false, false]);
        let starts: Vec<(f64, f64)> =
            pitched.iter().map(|&id| (store[id].start_time, store[id].reference_strength)).collect();
        assert_eq!(starts, [(1.0, 2.0), (2.0, 1.0), (3.2, 0.0)]);
        assert_eq!(separations, [pitched[0], pitched[1], sibilant_3, pitched[2]]);
        let pitched_extents: Vec<f64> = segments.iter().skip(1).step_by(2).map(|g| g.ext_start).collect();
        assert_eq!(pitched_extents, [1.0, 2.0, 3.1]);
        assert_eq!((segments[0].separation, segments[4].separation), (None, Some(sibilant_3)));
    }

    #[test]
    fn a_pitched_onset_absorbs_the_best_scoring_onset_just_before_it() {
        let mut store = SepStore::new();
        // Before the pitched onset at 1 s: one outside the match window, two inside it (the
        // farther one stronger, and best on closeness times strength times rise), and one too weak
        // to count however close and rising.
        let outside = onset(&mut store, 0.9, 4.0);
        let best = onset(&mut store, 0.95, 4.0);
        store[best].start_time = 0.94;
        let closer = onset(&mut store, 0.98, 1.5);
        let weak = store.alloc(Separation { energy_rise: 10.0, ..new_separation(Band::Low.flag(), 0.99, 0.5) });
        let at_1 = onset(&mut store, 1.0, 1.0);
        // A pitched onset at 2 s that already starts earlier absorbs nothing; the one at 3 s absorbs
        // the onset 40 ms before it.
        let before_2 = onset(&mut store, 1.97, 3.0);
        let at_2 = onset(&mut store, 2.0, 1.0);
        store[at_2].start_time = 1.9;
        let before_3 = onset(&mut store, 2.96, 2.0);
        let at_3 = onset(&mut store, 3.0, 1.0);
        let mut separations = vec![outside, best, closer, weak, at_1, before_2, at_2, before_3, at_3];
        let mut segments = [
            segment(SegmentKind::Pitched, 1.0, 1.5, Some(at_1)),
            segment(SegmentKind::Pitched, 2.0, 2.5, Some(at_2)),
            segment(SegmentKind::Pitched, 3.0, 3.5, Some(at_3)),
        ];
        let combined: Vec<&mut Segment> = segments.iter_mut().collect();
        refiner(&mut store, &mut separations).absorb_earlier_onsets(&combined);

        assert_eq!(separations, [outside, at_1, before_2, at_2, at_3]);
        let starts: Vec<(f64, f64)> =
            [at_1, at_2, at_3].iter().map(|&id| (store[id].start_time, store[id].reference_strength)).collect();
        assert_eq!(starts, [(0.94, 4.0), (1.9, 0.0), (2.96, 2.0)]);
    }

    #[test]
    fn a_sibilant_joins_the_neighbor_with_signal_or_the_one_across_the_shallower_gap() {
        use Attach::{Neither, Next, Previous};

        // Energy 1 throughout but for a dip late in the sibilant at 1 s and one early in the
        // sibilant at 2 s.
        let mut energy = vec![1.0; 1500];
        energy[index_of(grid_point(1.25))] = 0.1;
        energy[index_of(grid_point(2.03))] = 0.1;
        let mut store = SepStore::new();
        let ids: Vec<SepId> = [0.2, 0.5, 1.0, 2.0, 2.6, 3.0]
            .iter()
            .map(|&t| store.alloc(new_separation(SepFlags::SIBILANT, t, 1.0)))
            .collect();
        let mut segments = vec![
            segment(SegmentKind::Sibilant, 0.2, 0.3, Some(ids[0])),
            segment(SegmentKind::Silence, 0.3, 0.5, None),
            segment(SegmentKind::Sibilant, 0.5, 0.6, Some(ids[1])),
            segment(SegmentKind::Pitched, 0.6, 1.0, None),
            segment(SegmentKind::Sibilant, 1.0, 1.3, Some(ids[2])),
            segment(SegmentKind::Pitched, 1.3, 2.0, None),
            segment(SegmentKind::Sibilant, 2.0, 2.3, Some(ids[3])),
            segment(SegmentKind::Energy, 2.3, 2.6, None),
            segment(SegmentKind::Sibilant, 2.6, 2.8, Some(ids[4])),
            segment(SegmentKind::Sibilant, 3.0, 3.1, Some(ids[5])),
        ];
        // The last sibilant already starts a note, so it keeps its attachment.
        store[ids[5]].attach = Attach::Previous;
        let mut used = vec![false; segments.len()];
        used[9] = true;
        let combined: Vec<&mut Segment> = segments.iter_mut().collect();
        attach_sibilants(&mut store, &combined, &used, &energy);

        let attached: Vec<Attach> = ids.iter().map(|&id| store[id].attach).collect();
        assert_eq!(attached, [Neither, Next, Previous, Next, Previous, Previous]);
    }

    #[test]
    fn match_sibilants_goes_on_past_a_dropped_onset() {
        // The onset at 1.19 s is dropped by the first sibilant's cleanup; processing goes on to the
        // later sibilants.
        let mut store = SepStore::new();
        let onset = Separation { high_band_rise: 1.0, ..new_separation(Band::Low.flag(), 1.19, 1.0) };
        let mut separations = vec![store.alloc(onset)];
        let mut sibilants = vec![
            Segment::new(1.0, 1.2, SegmentKind::Sibilant),
            Segment::new(1.25, 1.5, SegmentKind::Sibilant),
            Segment::new(2.0, 2.2, SegmentKind::Sibilant),
        ];
        refiner(&mut store, &mut separations).match_sibilants(&mut Vec::new(), &mut sibilants);
        let kept: Vec<(f64, SepFlags)> =
            separations.iter().map(|&id| (store[id].attack_time, store[id].flags)).collect();
        assert_eq!(kept, [(1.0, SepFlags::SIBILANT), (1.25, SepFlags::SIBILANT), (2.0, SepFlags::SIBILANT)]);
        assert!(sibilants.iter().all(|g| g.separation.is_some_and(|id| separations.contains(&id))));
    }
}
