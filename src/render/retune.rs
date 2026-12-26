//! Choosing a scale tone for a pitched voice. The pitch used to pick the tone can differ
//! from the pitch we correct, particularly when a vibrato straddles two tones.

use super::scale::ScaleLadder;
use super::settings::{RetuneMode, ToolSettings};

/// Retune controls in unit fractions, after checking their percentages.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Expression {
    mode: RetuneMode,
    preserve: f64,
    humanize: f64,
    flex: f64,
    pub(super) confidence: f64,
}

impl Expression {
    pub(super) fn from_tools(tools: &ToolSettings) -> Self {
        Self::new(
            tools.retune_mode.unwrap_or_default(),
            tools.preserve_vibrato.unwrap_or_default(),
            tools.humanize.unwrap_or_default(),
            tools.flex_tune.unwrap_or_default(),
            tools.retune_confidence.unwrap_or_default(),
        )
    }

    pub(super) fn new(mode: RetuneMode, preserve: f64, humanize: f64, flex: f64, confidence: f64) -> Self {
        Self {
            mode,
            preserve: preserve / 100.0,
            humanize: humanize / 100.0,
            flex: flex / 100.0,
            confidence: confidence / 100.0,
        }
    }

    pub(super) fn original(self) -> bool {
        self == Self { mode: RetuneMode::Classic, ..Self::default() }
    }

    pub(super) fn note_aware(self) -> bool {
        self.mode == RetuneMode::Modern
    }

    pub(super) fn needs_vibrato(self) -> bool {
        self.note_aware() || self.preserve > 0.0
    }

    /// Keep the protected vibrato out of the error before smoothing. Adding it afterwards
    /// would double the motion a slow correction already lets through.
    pub(super) fn desired(self, ladder: &ScaleLadder, target: &Target, pitch: f64, vibrato: f64) -> f64 {
        let heard = pitch - self.preserve * vibrato;
        let tone = match self.mode {
            RetuneMode::Modern => target.tone,
            RetuneMode::Classic => ladder.nearest_cents(heard),
        };
        self.correction(ladder, tone, heard)
    }

    /// Give short notes and the attack full correction, then ease into a longer time
    /// constant. Add time so that a 0 ms attack can still have a relaxed sustain.
    pub(super) fn time_s(self, base_s: f64, held_s: f64) -> f64 {
        base_s + 0.15 * self.humanize * smoothstep((held_s - 0.15) / 0.30)
    }

    /// Correction in cents before time smoothing. Use the interval on this side of the
    /// target, since the two sides can span different numbers of semitones. Ease out over
    /// the outer third of the zone to avoid a hard jump on entering or leaving a bend.
    pub(super) fn correction(self, ladder: &ScaleLadder, tone: f64, pitch: f64) -> f64 {
        let error = tone - pitch;
        if self.flex == 0.0 || error == 0.0 {
            return error;
        }
        if self.flex == 1.0 {
            return 0.0;
        }
        let direction = if pitch < tone { -1 } else { 1 };
        let radius = 0.5 * ladder.step_cents(tone, direction).abs() * (1.0 - self.flex);
        error * smoothstep(3.0 * (1.0 - error.abs() / radius))
    }

    /// At full strength, fade correction in from just above the tracker's one-third
    /// fallback quality to a strongly periodic voice. Weaker settings mix in less of this gate.
    pub(super) fn weight(self, quality: f64) -> f64 {
        1.0 - self.confidence * (1.0 - smoothstep((quality - 0.38) / 0.42))
    }
}

/// One-pole smoothing of the correction in cents, measured in output time.
pub(super) fn smooth(current: Option<f64>, wanted: f64, dt_s: f64, time_s: f64) -> f64 {
    match current {
        Some(now) if time_s > 0.0 => now + (wanted - now) * (1.0 - (-dt_s.max(0.0) / time_s).exp()),
        _ => wanted,
    }
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Once on the note, require a clearer move than when crossing tones during a slide.
/// Margins are in cents past the midpoint, even for unequal scale intervals.
const ON_NOTE_MARGIN: f64 = 20.0;
const SLIDE_MARGIN: f64 = 4.0;

/// The current tone and the tone of the note's edited center. Re-seed at each new note
/// so a soft attack can change notes without first having to clear the old margin.
pub(super) struct Target {
    center: f64,
    tone: f64,
    dwell: f64,
}

impl Target {
    pub(super) fn new(ladder: &ScaleLadder, center: f64) -> Self {
        let tone = ladder.nearest_cents(center);
        Self { center: tone, tone, dwell: 0.0 }
    }

    fn candidate(&self, ladder: &ScaleLadder, pitch: f64) -> (f64, f64) {
        let next = ladder.nearest_cents(pitch);
        (next, ((pitch - self.tone).abs() - (pitch - next).abs()) * 0.5)
    }

    pub(super) fn follow(&mut self, ladder: &ScaleLadder, pitch: f64) -> f64 {
        let (next, past_midpoint) = self.candidate(ladder, pitch);
        let margin = if self.tone == self.center { ON_NOTE_MARGIN } else { SLIDE_MARGIN };
        if past_midpoint > margin {
            self.tone = next;
        }
        self.tone
    }

    /// With no note boundaries in a live stream, establish a new center after
    /// a clear step or a smaller move sustained beyond a vibrato half-cycle.
    /// Return true when the attack of a new note should start.
    pub(super) fn follow_live(&mut self, ladder: &ScaleLadder, pitch: f64, dt: f64) -> bool {
        let (next, past_midpoint) = self.candidate(ladder, pitch);
        if past_midpoint <= SLIDE_MARGIN {
            self.dwell = 0.0;
            return false;
        }
        self.dwell += dt;
        if past_midpoint <= ON_NOTE_MARGIN && self.dwell < 0.145 {
            return false;
        }
        self.dwell = 0.0;
        self.tone = next;
        self.center = next;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pitch::PitchClass;
    use crate::settings::ScaleClasses;

    #[test]
    fn flex_uses_the_interval_on_each_side_of_the_target() {
        let scale = ScaleClasses::new([0, 2, 3].map(PitchClass::wrapping).to_vec()).unwrap();
        let ladder = ScaleLadder::new(&scale, 6000.0);
        let flex = Expression { flex: 0.5, ..Expression::default() };
        let pull = |pitch| flex.correction(&ladder, 6200.0, pitch);
        assert_eq!(pull(6170.0), 30.0);
        assert_eq!(pull(6230.0), 0.0);
        assert_eq!(pull(6150.0), 0.0);
        assert_eq!(pull(6210.0), -10.0);
        assert!((-20.0..0.0).contains(&pull(6220.0)));
        assert!(pull(6224.99).abs() < 0.01);
    }

    #[test]
    fn hysteresis_follows_the_actual_intervals_and_releases_for_a_new_note() {
        let scale = ScaleClasses::new([0, 2, 3].map(PitchClass::wrapping).to_vec()).unwrap();
        let ladder = ScaleLadder::new(&scale, 6010.0);
        let mut target = Target::new(&ladder, 6109.0);
        for c in [6111.0, 6108.0, 6129.0] {
            assert_eq!(target.follow(&ladder, c), 6010.0);
        }
        assert_eq!(target.follow(&ladder, 6140.0), 6210.0);
        assert_eq!(target.follow(&ladder, 6261.0), 6210.0);
        assert_eq!(target.follow(&ladder, 6300.0), 6310.0);
        assert_eq!(target.follow(&ladder, 5810.0), 6010.0);
        let mut new_note = Target::new(&ladder, 6112.0);
        assert_eq!(new_note.follow(&ladder, 6109.0), 6210.0);
    }
}
