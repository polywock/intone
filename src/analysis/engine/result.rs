//! The engine's output: frame curves on the analysis grid plus the note separations it found.

use serde::{Deserialize, Serialize};

/// The detectors that found or confirmed a separation, as a bit set.
///
/// Onsets start in the low and/or high band (both bits after `merge_bands`). Refinement marks
/// onsets it confirms (`PITCHED_ONSET`, `ENERGY_MATCH`, `SIBILANT`). Pitch changes carry
/// `PITCH_CHANGE` alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct SepFlags(u8);
impl SepFlags {
    const LOW_BAND: SepFlags = SepFlags(1 << 0);
    const HIGH_BAND: SepFlags = SepFlags(1 << 1);
    pub(crate) const PITCH_CHANGE: SepFlags = SepFlags(1 << 2);
    pub(crate) const PITCHED_ONSET: SepFlags = SepFlags(1 << 3);
    pub(crate) const ENERGY_MATCH: SepFlags = SepFlags(1 << 4);
    pub(crate) const SIBILANT: SepFlags = SepFlags(1 << 5);
    /// Any onset evidence: a band onset, a pitched onset or an energy match (not a sibilant or a
    /// pitch change alone).
    pub(crate) const ANY_ONSET: SepFlags =
        SepFlags::LOW_BAND.union(SepFlags::HIGH_BAND).union(SepFlags::PITCHED_ONSET).union(SepFlags::ENERGY_MATCH);

    #[cfg(all(test, feature = "cli"))]
    pub(crate) const fn bits(self) -> u8 {
        self.0
    }
    pub(crate) const fn intersects(self, other: SepFlags) -> bool {
        self.0 & other.0 != 0
    }
    pub(crate) const fn union(self, other: SepFlags) -> SepFlags {
        SepFlags(self.0 | other.0)
    }
    /// A pitch-change separation (these never carry other evidence).
    pub(crate) const fn is_pitch_change(self) -> bool {
        self.0 == SepFlags::PITCH_CHANGE.0
    }
    /// The band of an onset found in exactly one band and not otherwise confirmed.
    pub(super) const fn single_band(self) -> Option<Band> {
        match self {
            SepFlags::LOW_BAND => Some(Band::Low),
            SepFlags::HIGH_BAND => Some(Band::High),
            _ => None,
        }
    }
}

impl std::ops::BitOr for SepFlags {
    type Output = SepFlags;
    fn bitor(self, other: SepFlags) -> SepFlags {
        self.union(other)
    }
}
impl std::ops::BitOrAssign for SepFlags {
    fn bitor_assign(&mut self, other: SepFlags) {
        *self = self.union(other);
    }
}

/// One of the two frequency bands the onset detector runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Band {
    Low,
    High,
}

impl Band {
    /// The flag of an onset found in this band.
    pub(super) const fn flag(self) -> SepFlags {
        match self {
            Band::Low => SepFlags::LOW_BAND,
            Band::High => SepFlags::HIGH_BAND,
        }
    }
}

/// Which neighboring note a sibilant separation belongs to (set for sibilants no onset matched).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Attach {
    /// The sibilant ends the previous note, so the separation itself is dropped.
    Previous,
    /// The sibilant belongs to neither note.
    #[default]
    Neither,
    /// The sibilant starts the next note, so the separation that follows it is dropped.
    Next,
}

/// A candidate boundary between notes, with the evidence for it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Separation {
    /// Where the attack is (seconds).
    pub(crate) attack_time: f64,
    /// Where the new note starts (seconds; at or before the attack).
    pub(crate) start_time: f64,
    /// How clearly it stands out: onset curve peak, pitch-change swing (semitones), or 1 if
    /// refinement added it.
    pub(crate) strength: f64,
    /// The detectors that found or confirmed it.
    pub(crate) flags: SepFlags,
    /// For a sibilant no onset matched: the note it belongs to.
    pub(crate) attach: Attach,
    /// The low-band energy at the attack.
    pub(crate) energy: f64,
    /// The rise of the mean low-band energy across the attack.
    pub(crate) energy_rise: f64,
    /// The rise of the mean high-band energy across the attack.
    pub(crate) high_band_rise: f64,
    /// The post-attack maximum of the low band, relative to the block's typical level.
    pub(crate) post_energy_max: f64,
    /// The post-attack maximum of the high band, relative to the block's typical high-band level.
    pub(crate) post_energy_at_high_max: f64,
    /// The strength of the onset this one absorbed, or of the sibilant that leads into it.
    pub(crate) reference_strength: f64,
}

/// The curves the engine produces on the grid of [`GRID_RATE`](crate::dsp::GRID_RATE) points per
/// second, per block and spliced over the whole signal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct GridCurves {
    /// The tracked period (samples).
    pub(crate) period: Vec<f64>,
    /// The tracking quality (never negative).
    pub(crate) quality: Vec<f64>,
    /// Per grid point: inside a stable run of the pitch.
    pub(crate) stable: Vec<bool>,
    /// The amplitude envelope.
    pub(crate) envelope: Vec<f64>,
    /// The band energy: the sum of the shelved low- and high-band envelopes.
    pub(crate) energy: Vec<f64>,
    /// Per grid point: not inside a detected silence.
    pub(crate) active: Vec<bool>,
}

/// Analysis of a whole signal: grid curves, per-slice pitch curves (one per
/// [`slice_hop`](crate::dsp::hops::slice_hop) samples), and separations.
///
/// It is stored in the detection cache, so its field order is part of the cache layout.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct EngineResult {
    /// The analyzed sample rate in Hz.
    pub(crate) sr: f64,
    /// Number of samples analyzed.
    pub(crate) n_samples: usize,
    /// The grid curves, the period held over unvoiced points.
    pub(crate) curves: GridCurves,
    /// The period at each grid point in cents.
    pub(crate) cents: Vec<f64>,
    /// The smoothed period in cents at each slice.
    pub(crate) slice_cents: Vec<f64>,
    /// The tracking quality at each slice.
    pub(crate) slice_quality: Vec<f64>,
    /// The amplitude envelope at each slice.
    pub(crate) slice_envelope: Vec<f64>,
    /// The separations that may start notes, by attack time.
    pub(crate) separations: Vec<Separation>,
}

impl EngineResult {
    /// Quality of grid point `k` where the pitch is stable, else 0. Usable where at least
    /// [`VOICED_Q`](crate::dsp::VOICED_Q).
    pub(crate) fn stable_quality(&self, k: usize) -> f64 {
        if self.curves.stable[k] { self.curves.quality[k] } else { 0.0 }
    }
}
