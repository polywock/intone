//! Stepping along a scale: the tone nearest a pitch, and the tone a number of steps away
//! ([`ScaleLadder`]).

use super::settings::ScaleClasses;
use crate::util::index::index_of;

/// A scale's tones in every octave, as a ladder of semitones counted from a middle C.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ScaleLadder {
    /// Pitch classes as semitones above C, ascending and distinct (at least one).
    classes: [u8; 12],
    len: u8,
    /// Cents of the ladder's middle C, a [tuning anchor](crate::MusicalContext::tuning_anchor).
    anchor: f64,
}

impl ScaleLadder {
    /// The ladder of `scale` whose middle C lies at `anchor` cents.
    pub(crate) fn new(scale: &ScaleClasses, anchor: f64) -> ScaleLadder {
        let mut mask = [false; 12];
        for c in scale.classes() {
            mask[usize::from(c.semitones())] = true;
        }
        Self::from_mask(mask, anchor)
    }

    /// The enabled pitch classes in ascending order. A fixed array keeps live scale
    /// changes allocation-free. The caller has checked that at least one is enabled.
    pub(super) fn from_mask(mask: [bool; 12], anchor: f64) -> Self {
        let mut classes = [0; 12];
        let mut len = 0;
        for (i, enabled) in mask.into_iter().enumerate() {
            if enabled {
                classes[len] = i as u8;
                len += 1;
            }
        }
        debug_assert!(len > 0);
        Self { classes, len: len as u8, anchor }
    }

    /// The ladder of every semitone, whose middle C lies at `anchor` cents.
    pub(crate) fn chromatic(anchor: f64) -> ScaleLadder {
        Self::from_mask([true; 12], anchor)
    }

    /// Rung of `semitone` (from middle C) if it is a scale tone; rung 0 is the lowest tone at or
    /// above middle C.
    fn rung_of(&self, semitone: i64) -> Option<i64> {
        let classes = &self.classes[..usize::from(self.len)];
        let at = classes.iter().position(|&c| i64::from(c) == semitone.rem_euclid(12))?;
        Some(semitone.div_euclid(12) * i64::from(self.len) + at as i64)
    }

    /// The semitone (counted from middle C) of rung `rung`.
    fn semitone_of(&self, rung: i64) -> i64 {
        let n = i64::from(self.len);
        rung.div_euclid(n) * 12 + i64::from(self.classes[index_of(rung.rem_euclid(n))])
    }

    /// Cents from the tone nearest `pitch` to the tone `steps` steps away (down when negative).
    /// Measured from that tone, so a note keeps how far it is sung off it.
    pub(crate) fn step_cents(&self, pitch: f64, steps: i64) -> f64 {
        let rung = self.nearest_rung(pitch);
        100.0 * (self.semitone_of(rung + steps) - self.semitone_of(rung)) as f64
    }

    /// The scale tone nearest `pitch` (the upper one at a tie), in absolute cents.
    pub(crate) fn nearest_cents(&self, pitch: f64) -> f64 {
        self.anchor + 100.0 * self.semitone_of(self.nearest_rung(pitch)) as f64
    }

    /// The rung of the scale tone nearest `pitch` (absolute cents; the upper one at a tie).
    fn nearest_rung(&self, pitch: f64) -> i64 {
        let semitones = (pitch - self.anchor) / 100.0;
        let below = semitones.floor() as i64;
        // A tone lies within 6 semitones of the pitch; top-down order lets the upper win.
        (below - 6..=below + 7)
            .rev()
            .filter_map(|s| Some(((s as f64 - semitones).abs(), self.rung_of(s)?)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("a scale tone within an octave")
            .1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::musical::PitchClass;

    fn ladder(classes: &[i64], tuning_anchor: f64) -> ScaleLadder {
        let scale = ScaleClasses::new(classes.iter().copied().map(PitchClass::wrapping).collect()).unwrap();
        ScaleLadder::new(&scale, tuning_anchor)
    }

    #[test]
    fn steps_follow_the_scale_from_the_tone_nearest_the_pitch() {
        // A major, given out of order and with a class twice: A B C# D E F# G#.
        let a_major = ladder(&[9, 11, 1, 2, 4, 6, 8, 21], 6000.0);
        // From A3 (5700 cents): a third above is C#, a fifth E, an octave seven steps.
        let from_a = |steps| a_major.step_cents(5700.0, steps);
        assert_eq!([from_a(0), from_a(2), from_a(4), from_a(7)], [0.0, 400.0, 700.0, 1200.0]);
        assert_eq!([from_a(-1), from_a(-2), from_a(-7), from_a(-9)], [-100.0, -300.0, -1200.0, -1500.0]);
        // From C#4 the third is minor (E), from B3 too (D): the scale's own triads.
        assert_eq!(a_major.step_cents(6100.0, 2), 300.0);
        assert_eq!(a_major.step_cents(5900.0, 2), 300.0);
        // A note sung 30 cents flat, or between two tones, steps from the nearest tone.
        assert_eq!(a_major.step_cents(5670.0, 2), 400.0);
        assert_eq!(a_major.step_cents(5749.0, 2), 400.0, "nearer A than A#");
        // C4 is not in A major: B and C# are as near, and the upper one counts.
        assert_eq!(a_major.step_cents(6000.0, 1), 100.0, "from C#: D");
        assert_eq!(a_major.step_cents(5999.0, 1), 200.0, "from B: C#");
        // A tuning 40 cents sharp moves the semitones with it.
        assert_eq!(ladder(&[9, 11, 1, 2, 4, 6, 8], 6040.0).step_cents(5740.0, 2), 400.0);
        // Far from middle C, either way.
        assert_eq!(a_major.step_cents(5700.0 - 3600.0, 4), 700.0);
        assert_eq!(a_major.step_cents(5700.0 + 4800.0, -4), -700.0);
        // The nearest tone itself, in absolute cents: on the scale, and on every semitone.
        assert_eq!([a_major.nearest_cents(5670.0), a_major.nearest_cents(6010.0)], [5700.0, 6100.0]);
        assert_eq!(a_major.nearest_cents(5999.0), 5900.0, "B, a cent nearer than C#");
        let chromatic = ScaleLadder::chromatic(6000.0);
        assert_eq!([chromatic.nearest_cents(6010.0), chromatic.nearest_cents(6049.0)], [6000.0, 6000.0]);
        assert_eq!([chromatic.nearest_cents(6050.0), chromatic.nearest_cents(5949.9)], [6100.0, 5900.0], "ties go up");
        assert_eq!(ScaleLadder::chromatic(6032.0).nearest_cents(6040.0), 6032.0, "a grid 32 cents sharp");
        assert_eq!(chromatic.step_cents(6010.0, -3), -300.0);
        // A scale of one class steps by octaves.
        let only_d = ladder(&[2], 6000.0);
        assert_eq!([only_d.step_cents(6200.0, 1), only_d.step_cents(6500.0, -2)], [1200.0, -2400.0]);
    }
}
