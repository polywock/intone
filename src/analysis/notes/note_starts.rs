//! Which of the engine's separations start notes, and which notes get an attack.

use crate::analysis::engine::{Attach, SepFlags, Separation};
use crate::analysis::separations::{FilterParams, MAX_GAP_S, PitchChanges, select_isolated, select_isolated_by};

/// Base strength and post-energy threshold of the filters.
const MIN_STRENGTH: f64 = 0.1;
/// The shortest gap (s) between two separations that start notes, which must be longer than this.
const MIN_SPACING: f64 = 0.05;
/// Gap (s) at which a re-articulated weaker onset is clear of its neighbors ([`MAX_GAP_S`]
/// otherwise). Pitch changes don't count as re-articulation.
const REARTICULATED_GAP_S: f64 = 0.5;
/// Gap (s) for a repeated note: a re-articulation whose pitch is steady and unchanged across it.
/// Spoken syllables rarely keep their pitch, so the shorter gap splits sung repeats without
/// splitting speech.
const REPEATED_NOTE_GAP_S: f64 = 0.35;

/// How a separation's onset follows what came before, as far as choosing note starts goes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Articulation {
    /// No sign of a new attack.
    #[default]
    Plain,
    /// The voice attacks again: the level dips and comes back.
    Rearticulated,
    /// A re-articulation on a steady, unchanged pitch: the same note sung again.
    RepeatedNote,
}

/// The note starts chosen after the sibilant and pitched onsets: strong onsets.
const STRONG_ONSETS: FilterParams = FilterParams {
    min_score: 0.15,
    min_strength: 0.8,
    min_post_energy: MIN_STRENGTH * 1.2,
    min_gap: MIN_SPACING,
    pitch_changes: None,
};
/// The note starts chosen last: weaker onsets, and strong pitch changes clear of their neighbors.
const WEAKER_SEPARATIONS: FilterParams = FilterParams {
    min_score: MIN_STRENGTH,
    min_strength: 0.0,
    min_post_energy: MIN_STRENGTH,
    min_gap: MIN_SPACING,
    pitch_changes: Some(PitchChanges { min_strength: MIN_STRENGTH * 4.0, weight: 0.7, min_gap: 0.1 }),
};
/// The separations whose notes get an attack: onsets at least 30 ms apart.
const ATTACK_ONSETS: FilterParams = FilterParams {
    min_score: MIN_STRENGTH,
    min_strength: 0.0,
    min_post_energy: MIN_STRENGTH,
    min_gap: 0.03,
    pitch_changes: None,
};

/// Drops sibilants attached to a neighbor: attached-previous ones go, attached-next ones take the
/// next separation with them.
fn drop_attached_sibilants(seps: &[Separation], chosen: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(chosen.len());
    let mut skip_next = false;
    for (i, &ci) in chosen.iter().enumerate() {
        if skip_next {
            skip_next = false;
            continue;
        }
        let c = &seps[ci];
        if c.flags.intersects(SepFlags::SIBILANT) {
            match c.attach {
                Attach::Next => skip_next = i + 1 < chosen.len(),
                Attach::Previous => continue,
                Attach::Neither => {}
            }
        }
        out.push(ci);
    }
    out
}

/// Separations that start notes, in time order: sibilant and pitched onsets, strong onsets, then
/// weaker onsets and pitch changes; then attached sibilants and too-close separations go. A missing
/// `articulation` counts as [`Articulation::Plain`].
pub(super) fn select_note_separations(seps: &[Separation], duration: f64, articulation: &[Articulation]) -> Vec<usize> {
    let always: Vec<usize> =
        (0..seps.len()).filter(|&i| seps[i].flags.intersects(SepFlags::SIBILANT | SepFlags::PITCHED_ONSET)).collect();
    let strong = select_isolated(seps, 0..seps.len(), &always, &STRONG_ONSETS, duration);
    let full_gap = |k: usize| {
        if !seps[k].flags.intersects(SepFlags::ANY_ONSET) {
            return MAX_GAP_S;
        }
        match articulation.get(k).copied().unwrap_or_default() {
            Articulation::Plain => MAX_GAP_S,
            Articulation::Rearticulated => REARTICULATED_GAP_S,
            Articulation::RepeatedNote => REPEATED_NOTE_GAP_S,
        }
    };
    let all = select_isolated_by(seps, 0..seps.len(), &strong, &WEAKER_SEPARATIONS, duration, full_gap);
    let mut kept: Vec<usize> = Vec::new();
    for ci in drop_attached_sibilants(seps, &all) {
        if let Some(&last) = kept.last()
            && seps[ci].start_time - seps[last].attack_time <= MIN_SPACING
        {
            continue;
        }
        kept.push(ci);
    }
    kept
}

/// The separations whose notes get an attack (see [`ATTACK_ONSETS`]).
pub(super) fn attack_separations(seps: &[Separation], duration: f64) -> Vec<usize> {
    select_isolated(seps, 0..seps.len(), &[], &ATTACK_ONSETS, duration)
}

#[cfg(test)]
mod tests {
    use super::*;
    use Articulation::{Plain, Rearticulated, RepeatedNote};

    /// Energy-matched onset of `strength` at `t` s (not chosen first).
    fn onset(t: f64, strength: f64) -> Separation {
        Separation {
            attack_time: t,
            start_time: t,
            strength,
            flags: SepFlags::ENERGY_MATCH,
            post_energy_max: 1.0,
            ..Separation::default()
        }
    }

    #[test]
    fn a_rearticulated_weaker_separation_needs_less_isolation() {
        // A weak onset (0.3) 200 ms after a strong one: 0.086 is below the minimum score, 0.12
        // above.
        let seps = [onset(1.0, 2.0), onset(1.2, 0.3)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Plain]), [0]);
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0, 1]);
        // Without a value, a separation is plain.
        assert_eq!(select_note_separations(&seps, 3.0, &[]), [0]);
        // At 100 ms the re-articulation is not enough: 0.3 x 0.1 / 0.5 = 0.06.
        let seps = [onset(1.0, 2.0), onset(1.1, 0.3)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0]);
    }

    #[test]
    fn a_pitch_change_gets_no_relief_from_the_envelope() {
        // A pitch change 150 ms after a strong onset scores 0.09: below the minimum either way.
        let change = Separation { strength: 0.6, flags: SepFlags::PITCH_CHANGE, ..onset(1.15, 0.0) };
        let seps = [onset(1.0, 2.0), change];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0]);
        // An onset of 0.42 there is relieved: 0.126 is above the minimum.
        let seps = [onset(1.0, 2.0), onset(1.15, 0.42)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Plain]), [0]);
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0, 1]);
    }

    #[test]
    fn a_rearticulation_does_not_make_a_faint_or_crowded_separation_start_a_note() {
        // Too weak even when clear of every neighbor: 0.08 is below the minimum score.
        let seps = [onset(1.0, 2.0), onset(2.0, 0.08)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0]);
        // 40 ms after a chosen one: the minimum gap holds, re-articulated or not.
        let seps = [onset(1.0, 2.0), onset(1.04, 2.0)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Rearticulated, Rearticulated]), [0]);
    }

    #[test]
    fn each_separation_is_isolated_by_its_own_evidence() {
        // The second weak onset needs its own re-articulation to follow the first.
        let seps = [onset(1.0, 2.0), onset(2.0, 0.5), onset(2.15, 0.4)];
        assert_eq!(select_note_separations(&seps, 4.0, &[Plain, Rearticulated, Plain]), [0, 1]);
        assert_eq!(select_note_separations(&seps, 4.0, &[Plain, Plain, Rearticulated]), [0, 1, 2]);
    }

    #[test]
    fn a_repeated_note_needs_less_isolation_than_a_rearticulation() {
        // A weak onset (0.3) 150 ms after a strong one: 0.064 plain, 0.09 re-articulated (both below
        // the minimum score), 0.129 as a repeated note.
        let seps = [onset(1.0, 2.0), onset(1.15, 0.3)];
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Plain]), [0]);
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, Rearticulated]), [0]);
        assert_eq!(select_note_separations(&seps, 3.0, &[Plain, RepeatedNote]), [0, 1]);
        // A pitch change is never relieved, whatever its articulation.
        let change = Separation { strength: 0.6, flags: SepFlags::PITCH_CHANGE, ..onset(1.15, 0.0) };
        assert_eq!(select_note_separations(&[onset(1.0, 2.0), change], 3.0, &[Plain, RepeatedNote]), [0]);
    }
}
