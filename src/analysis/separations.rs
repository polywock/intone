//! Greedy selection of well-isolated separations, for the engine and note segmentation.

use std::ops::Index;

use crate::analysis::engine::{SepFlags, Separation};

/// First position at or after `from` in `list` (sorted by attack) whose attack fails `passed`.
pub(super) fn skip_attacks<K, S>(store: &S, list: &[K], from: usize, passed: impl Fn(f64) -> bool) -> usize
where
    K: Copy,
    S: Index<K, Output = Separation> + ?Sized,
{
    from + list[from..].partition_point(|&k| passed(store[k].attack_time))
}

/// Gap (s) at which the isolation penalty vanishes. Without an accepted predecessor, the left gap
/// is measured from `-MAX_GAP_S`.
pub(super) const MAX_GAP_S: f64 = 0.7;

/// How pitch-change separations compete in [`select_isolated`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PitchChanges {
    /// Pitch changes compete only above this strength.
    pub(super) min_strength: f64,
    /// Scale applied to pitch-change strengths before scoring.
    pub(super) weight: f64,
    /// Gap (s) an accepted pitch change must keep from its neighbors.
    pub(super) min_gap: f64,
}

/// Thresholds for [`select_isolated`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FilterParams {
    /// Minimum gap-penalized strength to accept a candidate.
    pub(super) min_score: f64,
    /// An onset competes only if it is stronger than this...
    pub(super) min_strength: f64,
    /// ...and its post-attack energy maximum, in either band, exceeds this.
    pub(super) min_post_energy: f64,
    /// Gap (s) an accepted onset must keep from its neighbors.
    pub(super) min_gap: f64,
    /// Whether pitch changes compete too, and how; `None` admits onsets only.
    pub(super) pitch_changes: Option<PitchChanges>,
}

impl FilterParams {
    /// Whether `s` competes: strong onset evidence with enough following energy, or a strong pitch
    /// change.
    fn admits(&self, s: &Separation) -> bool {
        let onset = s.flags.intersects(SepFlags::ANY_ONSET)
            && self.min_strength < s.strength
            && (self.min_post_energy < s.post_energy_max || self.min_post_energy < s.post_energy_at_high_max);
        onset || self.pitch_rule(s).is_some_and(|p| p.min_strength < s.strength)
    }

    /// The pitch-change rule for `s`: `None` for an onset, or when pitch changes do not compete.
    fn pitch_rule(&self, s: &Separation) -> Option<&PitchChanges> {
        self.pitch_changes.as_ref().filter(|_| s.flags.is_pitch_change())
    }

    fn weighted_strength(&self, s: &Separation) -> f64 {
        self.pitch_rule(s).map_or(s.strength, |p| s.strength * p.weight)
    }

    fn min_gap(&self, s: &Separation) -> f64 {
        self.pitch_rule(s).map_or(self.min_gap, |p| p.min_gap)
    }
}

/// Exponent of the gap penalty: (10 · `min_score)^0.3`, at most 1.
fn penalty_exponent(min_score: f64) -> f64 {
    (min_score * 10.0).powf(0.3).min(1.0)
}

/// Strength multiplier for a separation `gap` seconds from its nearest accepted neighbor:
/// (gap / full)^exponent, and 1 from `full` seconds on.
#[inline]
fn gap_penalty(gap: f64, full: f64, exponent: f64) -> f64 {
    (gap / full).min(1.0).powf(exponent)
}

/// Smaller of the gaps to the previous accepted attack and to the next accepted start (or the end).
#[inline]
fn neighbor_gap(start: f64, attack: f64, left_attack: Option<f64>, right_start: Option<f64>, dur: f64) -> f64 {
    let l = start - left_attack.unwrap_or(-MAX_GAP_S);
    let r = right_start.unwrap_or(dur) - attack;
    l.min(r)
}

/// Greedy selection over `candidates` starting from `chosen`: repeatedly takes the admitted
/// candidate with the highest gap-discounted strength above `min_score`, if its gap exceeds the
/// minimum. Inputs and result are ordered by attack time.
pub(super) fn select_isolated<K, S>(
    store: &S,
    candidates: impl IntoIterator<Item = K>,
    chosen: &[K],
    params: &FilterParams,
    dur: f64,
) -> Vec<K>
where
    K: Copy + PartialEq,
    S: Index<K, Output = Separation> + ?Sized,
{
    select_isolated_by(store, candidates, chosen, params, dur, |_| MAX_GAP_S)
}

/// [`select_isolated`], with the gap at which each candidate's isolation penalty vanishes given by
/// `full_gap` instead of [`MAX_GAP_S`].
pub(super) fn select_isolated_by<K, S>(
    store: &S,
    candidates: impl IntoIterator<Item = K>,
    chosen: &[K],
    params: &FilterParams,
    dur: f64,
    full_gap: impl Fn(K) -> f64,
) -> Vec<K>
where
    K: Copy + PartialEq,
    S: Index<K, Output = Separation> + ?Sized,
{
    let exponent = penalty_exponent(params.min_score);
    let mut accepted = chosen.to_vec();
    let mut pool: Vec<K> =
        candidates.into_iter().filter(|k| params.admits(&store[*k]) && !accepted.contains(k)).collect();
    while !pool.is_empty() {
        let mut pos = 0;
        let (mut best, mut best_score) = (None, params.min_score);
        for (i, &k) in pool.iter().enumerate() {
            let c = &store[k];
            pos = skip_attacks(store, &accepted, pos, |a| c.attack_time > a);
            let left = pos.checked_sub(1).map(|j| store[accepted[j]].attack_time);
            let right = accepted.get(pos).map(|&o| store[o].start_time);
            let gap = neighbor_gap(c.start_time, c.attack_time, left, right, dur);
            let score = gap_penalty(gap, full_gap(k), exponent) * params.weighted_strength(c);
            if score > best_score {
                best = Some((i, pos, gap));
                best_score = score;
            }
        }
        let Some((i, pos, gap)) = best else { break };
        let k = pool.remove(i);
        if params.min_gap(&store[k]) < gap {
            accepted.insert(pos, k);
        }
    }
    accepted
}
