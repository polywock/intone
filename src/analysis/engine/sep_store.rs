//! The per-block separation store.

use super::result::{SepFlags, Separation};
use crate::util::{Arena, Id};

/// One block's separations. Stages keep id lists into it, so they can reorder and drop without
/// moving them.
pub(super) type SepStore = Arena<Separation>;
pub(super) type SepId = Id<Separation>;

/// Copies of the separations `ids` names, in order.
pub(super) fn cloned(store: &SepStore, ids: &[SepId]) -> Vec<Separation> {
    ids.iter().map(|&i| store[i].clone()).collect()
}

/// A separation at time `t` (attack and start coincide) with no energy features yet.
pub(super) fn new_separation(flags: SepFlags, t: f64, strength: f64) -> Separation {
    Separation { attack_time: t, start_time: t, strength, flags, ..Separation::default() }
}
