//! Which analysis slices belong to which note: the [owner rule](owner_rule_slices), and the
//! [breath rule](slices_per_note) built on it.

use super::Note;
use crate::util::index::{clamp_to_len, signed};

/// Minimum slice length (s) of each part of a breath split, else the split-off piece takes none.
const MIN_PART_S: f64 = 0.03;

/// Owner rule: slices `hop` samples apart, each owned by the last note starting at most half a
/// slice after it (slices before every note go to the first).
pub(crate) fn owner_rule_slices(starts: &[i64], n_slices: usize, hop: i64) -> Vec<Vec<usize>> {
    let shifted: Vec<i64> = starts.iter().map(|&s| s - hop / 2).collect();
    let mut owned = vec![Vec::new(); starts.len()];
    for k in 0..n_slices {
        let owner = shifted.partition_point(|&s| s <= signed(k) * hop).saturating_sub(1);
        if let Some(slices) = owned.get_mut(owner) {
            slices.push(k);
        }
    }
    owned
}

/// Slices of each of `notes`: the owner rule among notes not split at a breath, then each split-off
/// note takes slices from its start on, from its parent, if both keep at least [`MIN_PART_S`].
pub(crate) fn slices_per_note(notes: &[Note], n_slices: usize, sr: f64, hop: i64) -> Vec<Vec<usize>> {
    debug_assert!(notes.windows(2).all(|w| w[0].start < w[1].start), "notes in time order");
    let unsplit: Vec<usize> = (0..notes.len()).filter(|&k| !notes[k].split.at_breath).collect();
    let starts: Vec<i64> = unsplit.iter().map(|&k| notes[k].start).collect();
    let mut slices: Vec<Vec<usize>> = vec![Vec::new(); notes.len()];
    for (&k, owned) in unsplit.iter().zip(owner_rule_slices(&starts, n_slices, hop)) {
        slices[k] = owned;
    }
    let min_slices = (MIN_PART_S / (hop as f64 / sr)).round() as usize;
    // Breath pieces are consecutive, so a split-off piece follows its parent.
    for k in (1..notes.len()).filter(|&k| notes[k].split.at_breath) {
        let (Some(&first), Some(&last)) = (slices[k - 1].first(), slices[k - 1].last()) else { continue };
        // The parent owns a slice, so there is one.
        let first_moved = clamp_to_len((notes[k].start as f64 / hop as f64).round() as i64, n_slices - 1);
        // Parent's slices are consecutive: these are the counts either side of the split (`None`
        // when it falls outside them).
        let (Some(kept), Some(moved)) = (first_moved.checked_sub(first), (last + 1).checked_sub(first_moved)) else {
            continue;
        };
        if kept < min_slices || moved < min_slices {
            continue;
        }
        slices[k] = slices[k - 1].split_off(kept);
    }
    slices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{PostInfo, Split};

    #[test]
    fn a_slice_belongs_to_the_last_note_starting_by_half_a_slice_after_it() {
        // Slice 30 starts 6 samples before the note at 36, so it is the first note's.
        let owned = owner_rule_slices(&[14, 36], 7, 10);
        assert_eq!(owned, [vec![0, 1, 2, 3], vec![4, 5, 6]], "the first note also takes slice 0");
        // A note starting exactly half a slice after a slice owns it.
        assert_eq!(owner_rule_slices(&[0, 15], 3, 10), [vec![0], vec![1, 2]]);
        // Of two notes starting between the same two slices, only the later one owns any.
        assert_eq!(owner_rule_slices(&[0, 12, 14], 3, 10), [vec![0], vec![], vec![1, 2]]);
        assert!(owner_rule_slices(&[], 3, 10).is_empty());
    }

    #[test]
    fn a_note_split_at_a_breath_takes_its_slices_from_the_piece_before_it() {
        // Slices every 10 samples at 1 kHz, so a part needs 3 of them.
        let note = |start, at_breath| Note {
            start,
            len: 0,
            separation: None,
            silent: false,
            pitch_center: None,
            quick_pitch_center: None,
            anchor: 0,
            release: 0,
            pitch_onset: 0,
            attack: None,
            approach: None,
            split: Split { at_breath, ..Split::default() },
            post: PostInfo::unrefined(),
        };
        // The first note owns slices 0 to 9 and is split twice; the second owns 10 to 19, and the
        // piece split off it would take only 2.
        let notes = [note(0, false), note(40, true), note(70, true), note(100, false), note(180, true)];
        let slices = slices_per_note(&notes, 20, 1000.0, 10);
        let want: [Vec<usize>; 5] = [vec![0, 1, 2, 3], vec![4, 5, 6], vec![7, 8, 9], (10..20).collect(), vec![]];
        assert_eq!(slices, want);
    }
}
