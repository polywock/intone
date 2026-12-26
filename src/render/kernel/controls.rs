//! Control ramps: per-frame linear ramps of source position, rate, formant and amplitude,
//! re-targeted from the component's control functions every few milliseconds.

use super::Component;
use crate::dsp::CENTS_PER_LN;
use crate::render::point_curve::Ends;
use crate::render::scheduling::SignalPath;

/// Amplitude fade length at component edges (s).
pub(super) const FADE_S: f64 = 0.0025;
/// Control updates come every this many frames at 44.1 kHz (2.9 ms), the same time at other rates.
const UPDATE_FRAMES_AT_44K: f64 = 128.0;
/// Highest source rate (unit speed = 1) at which the period glide may run.
const GLIDE_MAX_RATE: f64 = 0.3;

/// Frames until due, counted down per frame. [`Countdown::NEVER`] still counts, but cannot reach
/// zero within `i32::MAX` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Countdown(i32);

impl Countdown {
    const DUE: Countdown = Countdown(0);
    /// Not due for the rest of the render.
    const NEVER: Countdown = Countdown(i32::MAX);

    const fn new(frames: i32) -> Self {
        Countdown(frames)
    }

    fn is_due(self) -> bool {
        self.0 == 0
    }

    fn remaining(self) -> i32 {
        self.0
    }

    fn elapse(&mut self, frames: i32) {
        self.0 = self.0.saturating_sub(frames);
    }
}

/// A value moving by `incr` per frame, re-targeted when `countdown` is due. An unseeded ramp takes
/// its first value at its first update.
#[derive(Clone, Copy, Debug)]
struct Ramp<T> {
    value: T,
    incr: T,
    countdown: Countdown,
    seeded: bool,
}

impl<T: Copy + Default> Ramp<T> {
    fn at(value: T) -> Self {
        Ramp { value, incr: T::default(), countdown: Countdown::DUE, seeded: true }
    }

    fn unseeded() -> Self {
        Ramp { seeded: false, ..Ramp::at(T::default()) }
    }

    fn seed(&mut self, value: T) {
        self.value = value;
        self.seeded = true;
    }
}

/// Where the amplitude ramp is in its edge fades.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fade {
    None,
    /// Fading in until the amplitude ramp is next re-targeted.
    In,
    /// Fading out; the render stops at zero amplitude.
    Out,
}

/// Control ramps of one voice, and the clock that re-targets them.
pub(super) struct Controls {
    src_sr: f64,
    /// Source samples per output frame at unit speed.
    rate_scale: f64,
    /// The synthesis path; the sibilant path keeps a unit pitch ratio and formant.
    path: SignalPath,
    interval: i32,
    time: Ramp<f64>,
    rate: Ramp<f64>,
    /// Formant factor and its per-frame change, re-targeted with `rate`.
    formant: f32,
    formant_incr: f32,
    amplitude: Ramp<f32>,
    /// Frames from the last update to the next.
    span: i32,
    until_update: Countdown,
    fade: Fade,
    /// Gain folded into the amplitude while the phase vocoder renders mid / side.
    mid_side_gain: f32,
}

/// Frames between control updates at `out_sr` Hz: [`UPDATE_FRAMES_AT_44K`] scaled, rounded.
fn update_interval(out_sr: f64) -> i32 {
    (out_sr * UPDATE_FRAMES_AT_44K / 44100.0).round() as i32
}

impl Controls {
    fn is_sibilant(&self) -> bool {
        self.path == SignalPath::Sibilant
    }

    /// Ramps for a voice from `src_sr` to `out_sr`; all but the source position seed at the first
    /// update.
    pub(super) fn new(src_sr: f64, out_sr: f64, path: SignalPath) -> Self {
        Controls {
            src_sr,
            rate_scale: src_sr / out_sr,
            path,
            interval: update_interval(out_sr),
            time: Ramp::at(0.0),
            rate: Ramp::unseeded(),
            formant: 0.0,
            formant_incr: 0.0,
            amplitude: Ramp::unseeded(),
            span: 0,
            until_update: Countdown::DUE,
            fade: Fade::None,
            mid_side_gain: 1.0,
        }
    }

    /// Places the source position at rest (samples).
    pub(super) fn start_at(&mut self, source_position: f64) {
        self.time.value = source_position;
        self.time.incr = 0.0;
    }

    pub(super) fn source_position(&self) -> f64 {
        self.time.value
    }

    /// How far the source position moves per output frame, in samples.
    pub(super) fn source_step(&self) -> f64 {
        self.time.incr
    }

    pub(super) fn read_rate(&self) -> f64 {
        self.rate.value
    }

    pub(super) fn formant(&self) -> f32 {
        self.formant
    }

    pub(super) fn amplitude(&self) -> f32 {
        self.amplitude.value
    }

    /// Time map and read rate both at unit speed (within fraction `tolerance`).
    pub(super) fn at_unit_speed(&self, tolerance: f64) -> bool {
        self.is_unit_rate(self.time.incr, tolerance) && self.is_unit_rate(self.rate.value, tolerance)
    }

    /// Time map at unit speed (within fraction `tolerance`).
    pub(super) fn source_at_unit_speed(&self, tolerance: f64) -> bool {
        self.is_unit_rate(self.time.incr, tolerance)
    }

    /// `rate` is unit speed (within fraction `tolerance`).
    fn is_unit_rate(&self, rate: f64, tolerance: f64) -> bool {
        (rate - self.rate_scale).abs() <= tolerance * self.rate_scale
    }

    /// The source moves slowly enough for the period glide.
    pub(super) fn glide_allowed(&self) -> bool {
        self.time.incr < GLIDE_MAX_RATE * self.rate_scale
    }

    pub(super) fn update_due(&self) -> bool {
        self.until_update.is_due()
    }

    /// Fade-out has reached silence.
    pub(super) fn faded_out(&self) -> bool {
        self.fade == Fade::Out && self.amplitude.value <= 0.0
    }

    /// Starts the amplitude at 0 and ramps it to `target` over `frames`.
    pub(super) fn fade_in(&mut self, target: f32, frames: i32) {
        self.amplitude = Ramp { incr: target / frames as f32, countdown: Countdown::new(frames), ..Ramp::at(0.0) };
        self.fade = Fade::In;
    }

    /// Ramps the amplitude to 0 over `frames`, freezing the source position ramp.
    pub(super) fn fade_out(&mut self, frames: i32) {
        self.amplitude.incr = -self.amplitude.value / frames as f32;
        self.amplitude.countdown = Countdown::NEVER;
        self.time.countdown = Countdown::NEVER;
        self.fade = Fade::Out;
    }

    /// Halves the amplitude for mid / side rendering (decoding doubles it).
    pub(super) fn enter_mid_side(&mut self) {
        self.amplitude.value *= 0.5;
        self.mid_side_gain = 0.5;
        self.amplitude.incr *= 0.5;
    }

    /// Re-targets every ramp on the next frame, except the ones a fade has frozen.
    pub(super) fn force_update(&mut self) {
        if self.fade != Fade::Out {
            self.time.countdown = Countdown::new(self.span);
        }
        self.rate.countdown = Countdown::new(self.span);
        if self.fade == Fade::None {
            self.amplitude.countdown = Countdown::new(self.span);
        }
        self.until_update = Countdown::DUE;
    }

    /// Advances every ramp by one frame and returns the new read rate.
    pub(super) fn advance(&mut self) -> f64 {
        self.time.value += self.time.incr;
        self.rate.value += self.rate.incr;
        self.formant += self.formant_incr;
        self.amplitude.value += self.amplitude.incr;
        self.until_update.elapse(1);
        self.rate.value
    }

    /// Re-targets the due ramps from `c`'s curves at performance time `time` (s); frame `step` (s).
    pub(super) fn update(&mut self, c: &Component, time: f64, step: f64) {
        let element_time = time - c.element_start;
        self.update_time(c, element_time, step);
        self.update_rate_and_formant(c, element_time, step);
        self.update_amplitude(c, element_time, step);
        let span = self
            .time
            .countdown
            .remaining()
            .min(self.rate.countdown.remaining())
            .min(self.amplitude.countdown.remaining());
        self.span = span;
        self.until_update = Countdown::new(span);
    }

    fn update_time(&mut self, c: &Component, element_time: f64, step: f64) {
        self.time.countdown.elapse(self.span);
        if !self.time.countdown.is_due() {
            return;
        }
        let target = c.time_map.ramp(element_time, step, self.interval, Ends::Extrapolate);
        self.time.countdown = Countdown::new(target.steps);
        self.time.incr =
            ((self.src_sr * target.value + c.span_start as f64) - self.time.value) / f64::from(target.steps);
    }

    fn update_rate_and_formant(&mut self, c: &Component, element_time: f64, step: f64) {
        self.rate.countdown.elapse(self.span);
        if !self.rate.countdown.is_due() {
            return;
        }
        // Source time within the note's span, in seconds.
        let span_time = (self.time.value - c.span_start as f64) / self.src_sr;
        if !self.rate.seeded {
            self.seed_rate_and_formant(c, element_time, span_time);
        }
        let (ratio, steps) = if self.is_sibilant() {
            (1.0, self.interval)
        } else if let Some(pitch_ratio) = c.pitch_ratio {
            let target = pitch_ratio.ramp(span_time, self.time.incr / self.src_sr, self.interval, Ends::Hold);
            (target.value, target.steps)
        } else {
            (self.rate.value / self.rate_scale, self.interval)
        };
        self.rate.countdown = Countdown::new(steps);
        self.rate.incr = (self.rate_scale * ratio - self.rate.value) / f64::from(steps);
        if self.is_sibilant() {
            (self.formant, self.formant_incr) = (1.0, 0.0);
            return;
        }
        let Some(formant) = c.formant else {
            self.formant_incr = 0.0;
            return;
        };
        let target = formant.ramp(element_time, step, steps, Ends::Hold);
        self.formant_incr = (formant_factor(target.value, ratio) as f32 - self.formant) / target.steps as f32;
        // Both are re-targeted at the formant curve's next corner, if that comes first.
        if target.steps < steps {
            self.rate.countdown = Countdown::new(target.steps);
        }
    }

    /// Seeds the read rate and the formant from the curves' current values.
    fn seed_rate_and_formant(&mut self, c: &Component, element_time: f64, span_time: f64) {
        let ratio = c.pitch_ratio.map_or(1.0, |curve| curve.value(span_time, Ends::Hold));
        self.rate.seed(self.rate_scale * ratio);
        self.formant = if self.is_sibilant() {
            1.0
        } else {
            formant_factor(c.formant.map_or(1.0, |curve| curve.value(element_time, Ends::Hold)), ratio) as f32
        };
    }

    fn update_amplitude(&mut self, c: &Component, element_time: f64, step: f64) {
        self.amplitude.countdown.elapse(self.span);
        if !self.amplitude.countdown.is_due() {
            return;
        }
        if !self.amplitude.seeded {
            let gain = c.amplitude.value(element_time, Ends::Hold) as f32;
            self.amplitude.seed(c.balance_gain * (self.mid_side_gain * gain));
        }
        let target = c.amplitude.ramp(element_time, step, self.interval, Ends::Hold);
        self.amplitude.countdown = Countdown::new(target.steps);
        let gain = self.mid_side_gain * target.value as f32;
        self.amplitude.incr = (c.balance_gain * gain - self.amplitude.value) / target.steps as f32;
        if self.fade == Fade::In {
            self.fade = Fade::None;
        }
    }
}

/// Formant factors within this band count as unshifted.
const FORMANT_UNITY_LOW: f64 = 0.9975;
const FORMANT_UNITY_HIGH: f64 = 1.0025;
/// Pitch shifts (cents) over which formant preservation fades in, for an unshifted formant.
const PRESERVATION_START_CENTS: f64 = 75.0;
const PRESERVATION_END_CENTS: f64 = 110.0;
const PRESERVATION_WIDTH_CENTS: f64 = PRESERVATION_END_CENTS - PRESERVATION_START_CENTS;

/// Grain formant factor `ratio^e / curve`, with `e` from [`formant_preservation`].
fn formant_factor(curve: f64, ratio: f64) -> f64 {
    let formant = 1.0 / curve;
    formant * ratio.powf(formant_preservation(ratio, formant))
}

/// Exponent `e` of `formant · ratio^e`: 1 keeps formants in place; 0 below 75 cents for an
/// unshifted formant (which then moves along), fading to 1 at 110 cents.
fn formant_preservation(ratio: f64, formant: f64) -> f64 {
    if formant <= FORMANT_UNITY_LOW || formant >= FORMANT_UNITY_HIGH {
        return 1.0;
    }
    let cents = (ratio.ln() * CENTS_PER_LN).abs();
    if cents < PRESERVATION_START_CENTS {
        0.0
    } else if cents < PRESERVATION_END_CENTS {
        (cents - PRESERVATION_START_CENTS) / PRESERVATION_WIDTH_CENTS
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formant_preservation_fades_in_between_75_and_110_cents_of_an_unshifted_formant() {
        let ratio = |cents: f64| (cents / 1200.0).exp2();
        for (cents, want) in [(0.0, 0.0), (50.0, 0.0), (74.0, 0.0), (92.5, 0.5), (110.5, 1.0), (300.0, 1.0)] {
            for c in [cents, -cents] {
                let e = formant_preservation(ratio(c), 1.0);
                assert!((e - want).abs() < 1e-3, "{c} cents: {e}");
            }
        }
        // A shifted formant is always preserved; within 0.25 % it counts as unshifted.
        assert_eq!(formant_preservation(ratio(10.0), 1.1), 1.0);
        assert_eq!(formant_preservation(ratio(10.0), 0.99), 1.0);
        assert_eq!(formant_preservation(ratio(10.0), 1.002), 0.0);
        // Factor: inverse curve times the preserved share of the ratio.
        assert_eq!(formant_factor(2.0, 1.0), 0.5);
        assert!((formant_factor(1.0, 1.5) - 1.5).abs() < 1e-6, "a fifth up keeps the formants in place");
    }
}
