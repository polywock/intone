//! Leveling: moves note amplitudes towards a common loudness, by separate strengths for notes
//! that are too loud and too quiet.

use crate::dsp::{GRID_RATE, VOICED_Q, upper_median};
use crate::render::model::RenderModel;
use crate::render::timing::ElementTimeline;

/// Least tonality a point is weighted by.
const LEVEL_MIN_TONALITY: f64 = 0.001;
/// Scales a note's voiced time into its weight (capped at 1).
const LEVEL_WEIGHT_GAIN: f64 = 20.0;
/// Targets above this many times the median amplitude are compressed.
const LEVEL_LIMIT: f64 = 5.0;
/// Leveled transitions into joined neighbors: this fraction of the shorter note, capped in seconds.
const LEVEL_TRANSITION_FRACTION: f64 = 0.5;
const LEVEL_TRANSITION_MAX_S: f64 = 0.1;

/// A note's measured loudness.
struct Measured {
    index: usize,
    level: f64,
    /// Weight (0..=1) by voiced time.
    weight: f64,
    amplitude: f64,
}

/// Levels elements `ids`: `loud` strength (0..=1) above the target, `quiet` below it.
pub(super) fn level(
    timeline: &mut ElementTimeline,
    model: &RenderModel,
    ids: &[usize],
    loud: Option<f64>,
    quiet: Option<f64>,
) {
    let mut measured: Vec<Measured> = Vec::new();
    let (mut total_weighted_sum, mut total_weight_sum) = (0.0, 0.0);
    for &k in ids {
        let (envelope, tonality) = (&model.elements[k].amplitude_envelope, &model.elements[k].tonalities);
        debug_assert_eq!(envelope.len(), tonality.len(), "the curves are slices of one grid range");
        let (weighted_sum, weight_sum) = weighted_level_sums(envelope, tonality);
        total_weighted_sum += weighted_sum;
        total_weight_sum += weight_sum;
        if weight_sum == 0.0 {
            // Empty or silent: no level to measure.
            continue;
        }
        let weight = voiced_weight(tonality, timeline.elements()[k].source().duration);
        measured.push(Measured {
            index: k,
            level: weighted_sum / weight_sum,
            weight: weight.min(1.0),
            amplitude: timeline.elements()[k].amplitude,
        });
    }
    if total_weighted_sum == 0.0 {
        // Nothing to level.
        return;
    }
    let amplitudes: Vec<f64> = measured.iter().map(|m| m.amplitude).collect();
    let median = upper_median(&amplitudes).unwrap_or(1.0);
    let limit = LEVEL_LIMIT * median;
    let global_level = (total_weighted_sum / total_weight_sum) * median;
    for m in &measured {
        let target = level_target(m, global_level, limit);
        let Some(strength) = (if target <= m.amplitude { loud } else { quiet }) else { continue };
        // The geometric mean of target and amplitude, weighted by the strength.
        timeline.elements_mut()[m.index].amplitude = target.powf(strength) * m.amplitude.powf(1.0 - strength);
        raise_join_transitions(timeline, m.index);
    }
}

/// The envelope sums weighted by relative loudness squared and tonality:
/// `(sum(envelope * weight), sum(weight))`; both 0 for an empty or silent envelope.
fn weighted_level_sums(envelope: &[f64], tonality: &[f64]) -> (f64, f64) {
    // At least the least normal `f64`, so a silent envelope divides by something.
    let peak = envelope.iter().copied().fold(f64::MIN_POSITIVE, f64::max);
    let (mut weighted_sum, mut weight_sum) = (0.0, 0.0);
    for (&amplitude, &q) in envelope.iter().zip(tonality) {
        let relative = amplitude / peak;
        let weight = (relative * relative) * q.max(LEVEL_MIN_TONALITY);
        weighted_sum += amplitude * weight;
        weight_sum += weight;
    }
    (weighted_sum, weight_sum)
}

/// The note's voiced time (seconds), weighted by its voiced share of `duration`.
fn voiced_weight(tonality: &[f64], duration: f64) -> f64 {
    let voiced_points = tonality.iter().filter(|&&q| q >= VOICED_Q).count();
    let voiced_s = voiced_points as f64 / GRID_RATE;
    voiced_s * (voiced_s / duration) * LEVEL_WEIGHT_GAIN
}

/// Amplitude bringing `m` to `global_level`; a target above `limit` is mirrored below it
/// (`limit² / target`), and neither ends below the current amplitude.
fn level_target(m: &Measured, global_level: f64, limit: f64) -> f64 {
    let mut target = global_level / m.level;
    if target > limit {
        let excess = target / limit;
        target = (target / (excess * excess)).max(m.amplitude);
    }
    if target > m.amplitude {
        let boosted = if m.weight < 1.0 { target.powf(m.weight) } else { target };
        target = boosted.max(m.amplitude);
    }
    target
}

/// Lengthens transitions between `k` and its non-sibilant neighbors (see
/// [`LEVEL_TRANSITION_FRACTION`]).
fn raise_join_transitions(timeline: &mut ElementTimeline, k: usize) {
    let n = timeline.elements().len();
    // (the element whose transition into the next is raised, the neighbor)
    let pairs = [k.checked_sub(1).map(|p| (p, p)), Some((k, k + 1))];
    for (owner, other) in pairs.into_iter().flatten() {
        let els = timeline.elements();
        if owner + 1 >= n || els[other].source().wholly_sibilant {
            continue;
        }
        let (a, b) = (els[k].duration(), els[other].duration());
        let seconds = (LEVEL_TRANSITION_FRACTION * a.min(b)).min(LEVEL_TRANSITION_MAX_S);
        // The transition is a fraction of each note, half of it on either side of the join.
        let fraction = 2.0 * seconds / (a + b);
        let transition = &mut timeline.elements_mut()[owner].amplitude_transition;
        *transition = transition.max(fraction);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::model::ModelElement;
    use crate::render::settings::NoteEdit;

    /// A timeline of back-to-back notes lasting `lens` seconds.
    fn timeline(lens: &[f64]) -> ElementTimeline {
        let sr = 1000.0;
        let mut start = 0;
        let elements = lens
            .iter()
            .map(|&s| {
                let len = (s * sr) as i64;
                start += len;
                ModelElement::plain(start - len, len, Some(6000.0))
            })
            .collect();
        let model = RenderModel::without_audio(sr, elements);
        ElementTimeline::new(&model, &vec![NoteEdit::default(); lens.len()])
    }

    #[test]
    fn join_transitions_last_half_the_shorter_note_up_to_a_tenth_of_a_second() {
        // (the notes, the lengths in seconds of the transitions of the two joins)
        for (lens, seconds) in [
            ([0.1, 0.4, 0.4], [0.05, 0.1]),
            ([0.06, 0.1, 2.0], [0.03, 0.05]),
            ([0.4, 0.4, 1.0], [0.1, 0.1]),
            ([3.0, 2.0, 3.0], [0.1, 0.1]),
        ] {
            let mut t = timeline(&lens);
            raise_join_transitions(&mut t, 1);
            for (j, want) in seconds.into_iter().enumerate() {
                // What `curves::amplitude_curve` ramps over on either side of the join.
                let length = t.elements()[j].amplitude_transition * (lens[j] + lens[j + 1]) * 0.5;
                assert!((length - want).abs() < 1e-9, "{lens:?}: join {j}: {length} s");
            }
        }
    }
}
