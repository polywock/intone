//! Real-time tuning for one voice. Construct a [`Processor`] outside the audio callback.
//! In the callback, pass it successive blocks in order. No file analysis, allocation,
//! locking, thread creation or I/O takes place in [`Processor::process`].
//!
//! The live detector works from recent audio. It has no access to the full take's
//! note boundaries or future vibrato. Supply the key or pitch classes explicitly.
//!
//! ```
//! use notebend::live::{Processor, Settings};
//!
//! let mut settings = Settings { retune_ms: 15.0, ..Settings::default() };
//! settings.set_key("A:minor".parse()?);
//! let mut processor = Processor::new(48_000, 1, settings)?;
//! assert_eq!(processor.latency_frames(), 576);
//! let mut block = [0.0_f32; 128];
//! processor.process(&mut block)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod detector;
mod motion;
mod shifter;

use super::retune::{Expression, Target, smooth};
use super::scale::ScaleLadder;
use crate::dsp::period_cents;
use crate::pitch::Key;
use crate::settings::{MacroSettings, RetuneMode, ToolSettings};
use detector::{Detector, Estimate};
use motion::Motion;
use shifter::{Frame, Shifter};

/// Valid host rates in Hz.
pub const SAMPLE_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

/// Live tuning parameters. The default is chromatic, A440, Modern at 25 ms.
/// Set the four expression controls in percentages, as for the offline renderer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Correction time in ms, 0 to 1000. At 0, step directly between tones.
    pub retune_ms: f64,
    /// Fraction of the computed correction to apply, in percent.
    pub amount: f64,
    /// Extra shift of voiced audio in cents, independent of correction (± two octaves).
    pub transpose_cents: f64,
    /// Blend in a pair of detuned voices, in percent.
    pub ensemble: f64,
    /// Target selection strategy.
    pub mode: RetuneMode,
    /// How much detected vibrato to protect, 0 to 100 %.
    pub preserve_vibrato: f64,
    /// How much to slow correction in the sustain, 0 to 100 %.
    pub humanize: f64,
    /// How far to narrow correction zones, 0 to 100 %. At 100 % audio passes through delayed.
    pub flex_tune: f64,
    /// How much to reduce correction where pitch is uncertain, 0 to 100 %.
    pub retune_confidence: f64,
    /// Enabled pitch classes starting at C. At least one must be enabled.
    pub scale: [bool; 12],
    /// Absolute cents of middle C on the correction grid, 6000 at A440.
    pub tuning_anchor: f64,
    /// Fade to the unmodified input at the same latency. Tracking continues.
    pub bypass: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            retune_ms: 25.0,
            amount: 100.0,
            transpose_cents: 0.0,
            ensemble: 0.0,
            mode: RetuneMode::Modern,
            preserve_vibrato: 0.0,
            humanize: 0.0,
            flex_tune: 0.0,
            retune_confidence: 0.0,
            scale: [true; 12],
            tuning_anchor: MacroSettings::DEFAULT_DOCUMENT_TUNING_ANCHOR_CENTS,
            bypass: false,
        }
    }
}

impl Settings {
    /// Replace the enabled pitch classes with the scale of `key`.
    pub fn set_key(&mut self, key: Key) {
        self.scale = [false; 12];
        for pitch in key.scale() {
            self.scale[usize::from(pitch.semitones())] = true;
        }
    }

    fn expression(self) -> Result<Expression, LiveError> {
        if !self.scale.contains(&true) {
            return Err(LiveError::EmptyScale);
        }
        if !ToolSettings::RETUNE_RANGE_MS.contains(&self.retune_ms) {
            return Err(LiveError::RetuneTime);
        }
        if !MacroSettings::TUNING_ANCHOR_RANGE_CENTS.contains(&self.tuning_anchor) {
            return Err(LiveError::Anchor);
        }
        if !(-2400.0..=2400.0).contains(&self.transpose_cents) {
            return Err(LiveError::Transpose);
        }
        for (name, value) in [
            ("amount", self.amount),
            ("ensemble", self.ensemble),
            ("preserve vibrato", self.preserve_vibrato),
            ("humanize", self.humanize),
            ("flex tune", self.flex_tune),
            ("retune confidence", self.retune_confidence),
        ] {
            if !ToolSettings::STRENGTH_RANGE_PCT.contains(&value) {
                return Err(LiveError::Percent(name));
            }
        }
        Ok(Expression::new(self.mode, self.preserve_vibrato, self.humanize, self.flex_tune, self.retune_confidence))
    }
}

/// Invalid live configuration or audio. Errors allocate no memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LiveError {
    /// Unsupported host sample rate.
    #[error("live sample rate must be 8000 to 192000 Hz")]
    SampleRate,
    /// Unsupported channel layout.
    #[error("live audio must have one or two channels")]
    Channels,
    /// A partial interleaved frame.
    #[error("live block ends inside a frame")]
    PartialFrame,
    /// No target tones.
    #[error("enable at least one pitch class")]
    EmptyScale,
    /// Invalid retuning time.
    #[error("retune time must be 0 to 1000 ms")]
    RetuneTime,
    /// Invalid voice transposition.
    #[error("transposition must be within ±2400 cents")]
    Transpose,
    /// Invalid tuning anchor.
    #[error("tuning anchor must be within ±1000000 cents")]
    Anchor,
    /// A strength is outside 0 to 100 %.
    #[error("{0} must be 0 to 100 %")]
    Percent(&'static str),
}

/// A stream of mono or interleaved stereo audio with fixed input-to-output latency.
/// Use one processor per voice. A stereo pair shares its pitch and grain locations.
pub struct Processor {
    sr: f64,
    channels: usize,
    hop: usize,
    until_update: usize,
    settings: Settings,
    ladder: ScaleLadder,
    expression: Expression,
    detector: Detector,
    shifter: Shifter,
    tracking: Tracking,
    period: f64,
    ratio: f64,
    voiced: bool,
}

#[derive(Default)]
struct Tracking {
    motion: Motion,
    last: Option<f64>,
    missed: usize,
    target: Option<Target>,
    held_s: f64,
    correction: Option<f64>,
    weight: Option<f64>,
}

impl Processor {
    /// Allocate buffers for one stream. A rate or channel change needs a new processor.
    ///
    /// # Errors
    /// Returns [`LiveError`] for unsupported rates, channel counts or invalid settings.
    pub fn new(rate: u32, channels: usize, settings: Settings) -> Result<Self, LiveError> {
        if !SAMPLE_RATES.contains(&rate) {
            return Err(LiveError::SampleRate);
        }
        if !(1..=2).contains(&channels) {
            return Err(LiveError::Channels);
        }
        let expression = settings.expression()?;
        let sr = f64::from(rate);
        let hop = (0.005 * sr).round() as usize;
        Ok(Self {
            sr,
            channels,
            hop,
            until_update: hop,
            settings,
            expression,
            ladder: ScaleLadder::from_mask(settings.scale, settings.tuning_anchor),
            detector: Detector::new(sr, channels == 2),
            shifter: Shifter::new(sr),
            tracking: Tracking::default(),
            period: sr / 220.0,
            ratio: 1.0,
            voiced: false,
        })
    }

    /// Delay to report to the host, in frames per channel. Bypass keeps this delay.
    #[must_use]
    pub fn latency_frames(&self) -> usize {
        self.shifter.latency()
    }

    /// Clear all signal and note history, retaining settings. Call after a seek.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.shifter.reset();
        self.tracking = Tracking::default();
        self.until_update = self.hop;
        self.period = self.sr / 220.0;
        self.ratio = 1.0;
        self.voiced = false;
    }

    /// Update parameters between blocks without allocating or interrupting the delay line.
    ///
    /// # Errors
    /// Returns [`LiveError`] on invalid settings and leaves the previous settings in effect.
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), LiveError> {
        let expression = settings.expression()?;
        if self.settings.scale != settings.scale || self.settings.tuning_anchor != settings.tuning_anchor {
            self.ladder = ScaleLadder::from_mask(settings.scale, settings.tuning_anchor);
            self.tracking.target = None;
        }
        self.expression = expression;
        self.settings = settings;
        Ok(())
    }

    /// Last detected input pitch in Hz, or `None` over a pause or unvoiced sound.
    #[must_use]
    pub fn input_hz(&self) -> Option<f64> {
        self.voiced.then_some(self.sr / self.period)
    }

    /// Current requested pitch shift, in cents.
    #[must_use]
    pub fn correction_cents(&self) -> f64 {
        if self.active() { 1200.0 * self.ratio.log2() } else { 0.0 }
    }

    /// Approximate shift of the spectral envelope in cents from resampling
    /// within grains on wide intervals. A downstream formant shaper can undo it.
    #[must_use]
    pub fn envelope_shift_cents(&self) -> f64 {
        if self.active() { 1200.0 * shifter::read_rate(self.ratio).log2() } else { 0.0 }
    }

    fn active(&self) -> bool {
        self.voiced
            && !self.settings.bypass
            && (self.settings.transpose_cents != 0.0
                || self.settings.ensemble > 0.0
                || (self.settings.amount > 0.0 && self.settings.flex_tune < 100.0))
    }

    fn update(&mut self) {
        // A transient may temporarily favor a harmonic or a longer lag.
        // Give jumps over 3.5 semitones two hops to confirm. Release to dry
        // during the gap but retain the target through a short interruption.
        let estimate = self.detector.estimate().map(|e| (e, period_cents(self.sr, e.period)));
        let Some((Estimate { period, quality }, pitch)) = estimate.filter(|&(_, pitch)| {
            self.tracking.missed >= 2 || self.tracking.last.is_none_or(|c| (c - pitch).abs() <= 350.0)
        }) else {
            if let Some(last) = self.tracking.last {
                if self.tracking.missed < 2 {
                    self.tracking.missed += 1;
                    self.tracking.motion.observe(last);
                } else {
                    self.tracking = Tracking::default();
                }
            }
            self.voiced = false;
            return;
        };
        self.tracking.missed = 0;
        let dt = self.hop as f64 / self.sr;
        let tr = &mut self.tracking;
        if tr.last.is_some_and(|c| (c - pitch).abs() > 100.0) {
            tr.motion = Motion::default();
            tr.target = None;
            tr.held_s = 0.0;
        }
        // Keep tracking through mode changes so automating preservation or
        // switching back to Modern doesn't need another vibrato warm-up.
        let vibrato = tr.motion.observe(pitch);
        let center = pitch - vibrato;
        let target = tr.target.get_or_insert_with(|| Target::new(&self.ladder, center));
        if target.follow_live(&self.ladder, center, dt) {
            tr.held_s = 0.0;
        }
        let wanted = self.expression.desired(&self.ladder, target, pitch, vibrato);
        let time = self.expression.time_s(self.settings.retune_ms * 0.001, tr.held_s);
        let correction = smooth(tr.correction, wanted, dt, time);
        let weight = smooth(tr.weight, self.expression.weight(quality), dt, 0.008);
        tr.correction = Some(correction);
        tr.weight = Some(weight);
        tr.last = Some(pitch);
        tr.held_s += dt;
        self.period = period;
        let tuned = correction * weight * (self.settings.amount / 100.0);
        self.ratio = ((tuned + self.settings.transpose_cents) / 1200.0).exp2();
        self.voiced = true;
    }

    fn tick(&mut self, frame: Frame) -> Frame {
        let input = frame.map(|x| if x.is_finite() { x } else { 0.0 });
        self.detector.push(input);
        self.until_update -= 1;
        if self.until_update == 0 {
            self.update();
            self.until_update = self.hop;
        }
        self.shifter.tick(input, self.period, self.ratio, self.active(), self.settings.ensemble * 0.01)
    }

    /// Process any number of complete interleaved frames in place, in stream order.
    /// Samples are floating point, nominally ±1. Nonfinite input is treated as silence.
    /// To render a finite stream, append [`Self::latency_frames`] frames of silence
    /// and discard the same number of leading frames.
    ///
    /// # Errors
    /// [`LiveError::PartialFrame`] if the slice ends partway through a frame. In that
    /// case the buffer and processor are unchanged.
    pub fn process(&mut self, samples: &mut [f32]) -> Result<(), LiveError> {
        if !samples.len().is_multiple_of(self.channels) {
            return Err(LiveError::PartialFrame);
        }
        if self.channels == 1 {
            for sample in samples {
                *sample = self.tick([*sample; 2])[0];
            }
        } else {
            for frame in samples.as_chunks_mut::<2>().0 {
                *frame = self.tick(*frame);
            }
        }
        Ok(())
    }
}
