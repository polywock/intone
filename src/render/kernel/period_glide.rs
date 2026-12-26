//! The period glide: where grains would jump (repeat or skip periods), the read position glides,
//! period-synchronously, to where the time map wants it. Output samples crossfade two taps one
//! period apart, so the waveform keeps its period while the position moves.

use super::Component;
use super::buffer::{PADDING, SYNTH_BUF_LEN};
use super::grain::{GRAIN_BUF_LEN, GrainBuffers};
use super::period::halve_to_fit;
use super::voice::Voice;
use crate::render::point_curve::Ends;
use crate::util::index::{index_of, signed};

/// Extra source samples read on each side of the glide, beyond one period.
const MARGIN_SAMPLES: i64 = 10;

/// The period glide of one principal voice.
pub(super) struct PeriodGlide {
    /// The glide is running: grains are read from [`PeriodGlide::buffer`].
    active: bool,
    /// Phase of the read position within the period, in periods.
    read_phase: f64,
    /// Phase of the output within the period, in periods.
    out_phase: f64,
    position: f64,
    period: f64,
    buffers: Vec<Vec<f32>>,
}

/// One block of the glide.
#[derive(Clone, Copy, Debug)]
pub(super) struct GlideRequest {
    /// The glide starts with this block (it renders the grain's rise too).
    pub(super) fresh: bool,
    pub(super) rise: usize,
    /// The period at the read position, in samples.
    pub(super) period: f64,
    /// The source position to glide towards.
    pub(super) target: f64,
}

/// What [`PeriodGlide::render`] did; both carry the length of the grain's fall.
pub(super) enum GlideStep {
    /// The glide rendered the grain.
    Ran(usize),
    /// The glide cannot continue (too fast, or too far for the buffer) and has stopped.
    Stopped(usize),
}

/// Wraps a phase into `[0, 1)`.
#[inline]
fn wrap_phase(x: f64) -> f64 {
    x - x.floor()
}

impl PeriodGlide {
    pub(super) fn new(n_channels: usize) -> Self {
        PeriodGlide {
            active: false,
            read_phase: 0.0,
            out_phase: 0.0,
            position: 0.0,
            period: 0.0,
            buffers: vec![vec![0.0f32; SYNTH_BUF_LEN + PADDING]; n_channels],
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.active
    }

    /// The glide's output for channel `ch`, aligned with the synthesis buffer.
    pub(super) fn buffer(&self, ch: usize) -> &[f32] {
        &self.buffers[ch]
    }

    /// Drops the first `consumed` samples of every channel, like `SynthBuffer::shift`.
    pub(super) fn shift(&mut self, consumed: usize) {
        for b in &mut self.buffers {
            b.copy_within(consumed..SYNTH_BUF_LEN, 0);
            b[SYNTH_BUF_LEN - consumed..SYNTH_BUF_LEN].fill(0.0);
        }
    }

    /// Renders the next grain into [`PeriodGlide::buffer`], or stops the glide; `fresh` starts it.
    pub(super) fn render(
        &mut self,
        voice: &mut Voice,
        c: &Component,
        request: &GlideRequest,
        scratch: &mut GrainBuffers,
    ) -> GlideStep {
        let GlideRequest { fresh, rise, period, target } = *request;
        let src_sr = voice.params.src_sr;
        // The period at a position in the span, in samples.
        let period_at = |position: f64| c.period.map_or(period, |periods| periods.value(position / src_sr, Ends::Hold));
        let target_period = period_at(target - c.span_start as f64);
        if fresh {
            self.active = true;
            self.read_phase = 0.0;
            self.out_phase = 0.0;
            let start = voice.cursor.source_start();
            self.position = start as f64;
            self.period = period_at(start as f64 - c.span_start as f64);
        }
        let grain_len = period.round() as usize;
        let (from, to) = (self.position, target);
        let margin = target_period.max(self.period) as i64 + MARGIN_SAMPLES;
        // Source window: a margin before the glide to a margin after it.
        let window_start = to.min(from) as i64 - margin;
        let window_len = (to - from).abs() as i64 + 2 * margin;
        if !voice.controls.glide_allowed() || window_len > signed(GRAIN_BUF_LEN) {
            self.stop(voice);
            return GlideStep::Stopped(halve_to_fit(grain_len));
        }
        let window_len = index_of(window_len);
        for ch in 0..voice.n_channels() {
            let window = scratch.zeroed(ch, window_len);
            voice.source.read(ch, window_start, &mut window[..window_len]);
        }
        let (n_samples, write_at) = if fresh { (rise + grain_len, 0) } else { (grain_len, rise) };
        let segment = GlideSegment {
            write_at,
            n_samples,
            read_step: (to - from) / n_samples as f64,
            period_step: (target_period - self.period) / n_samples as f64,
            window_start,
        };
        self.glide(&segment, scratch);
        GlideStep::Ran(grain_len)
    }

    /// Stops the glide, resuming the grains at the source position the output has reached.
    fn stop(&mut self, voice: &mut Voice) {
        self.active = false;
        let resume_at = self.position + self.period * (self.out_phase - self.read_phase);
        voice.cursor.set_source_start(resume_at.round() as i64);
    }

    /// Renders `segment` from the source `windows`, moving the read position and period along.
    fn glide(&mut self, segment: &GlideSegment, windows: &GrainBuffers) {
        let GlideSegment { write_at, n_samples, read_step, period_step, window_start } = *segment;
        for j in 0..n_samples {
            let fraction = wrap_phase(self.out_phase - self.read_phase);
            let tap = self.position + self.period * fraction;
            let (ahead, behind) = (Tap::at(tap, window_start), Tap::at(tap - self.period, window_start));
            for (window, out) in windows.channels().zip(&mut self.buffers) {
                let (a, b) = (ahead.read(window), behind.read(window));
                out[write_at + j] = a + (b - a) * fraction as f32;
            }
            self.period += period_step;
            self.read_phase = wrap_phase(self.read_phase + read_step / self.period);
            self.out_phase = wrap_phase(self.out_phase + 1.0 / self.period);
            self.position += read_step;
        }
    }
}

/// The samples one [`PeriodGlide::render`] call writes.
#[derive(Clone, Copy, Debug)]
struct GlideSegment {
    /// First sample written in the glide buffer.
    write_at: usize,
    n_samples: usize,
    /// Change of the read position and of the period per sample.
    read_step: f64,
    period_step: f64,
    /// Source sample of the windows' first sample.
    window_start: i64,
}

/// A linearly interpolated read at a source position, relative to a window.
#[derive(Clone, Copy)]
struct Tap {
    index: usize,
    fraction: f32,
}

impl Tap {
    #[inline]
    fn at(position: f64, window_start: i64) -> Tap {
        let i = position as i64;
        Tap { index: index_of(i - window_start), fraction: (position - i as f64) as f32 }
    }

    #[inline]
    fn read(self, window: &[f32]) -> f32 {
        let a = window[self.index];
        a + (window[self.index + 1] - a) * self.fraction
    }
}
