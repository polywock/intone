//! The principal (voiced) path: period-synchronous grains. Each synthesis block is one pitch
//! period, read from the source position the time map asks for. Periods are repeated or skipped to
//! follow it, and grains are overlap-added (and formant-shifted) where the signal jumps. In a note
//! that plays unchanged the read position snaps onto the map, so later notes are not disturbed.

use super::buffer::ReadCursor;
use super::controls::FADE_S;
use super::driver::{self, Renderer};
use super::grain::{GRAIN_BUF_LEN, GrainBuffers, GrainSpec, GrainSynth, apply_half_window, formant_shifted};
use super::period_glide::{GlideRequest, GlideStep, PeriodGlide};
use super::tables::{HALF_WINDOW, tables};
use super::voice::Voice;
use super::{Component, QueueOutput, RenderParams, SourceSignal};
use crate::render::point_curve::Ends;
use crate::render::scheduling::SignalPath;
use crate::util::index::signed;

/// Assumed pitch when a component has no period curve.
const DEFAULT_PITCH_HZ: f64 = 100.0;
/// Grain ahead of the target by this many periods repeats the previous period.
const REPEAT_FRACTION: f64 = 0.4;
/// Grain behind the target by this many periods skips periods.
const SKIP_FRACTION: f64 = 1.6;
/// Fraction within which a pitch ratio or playback rate is unity.
const UNITY_TOLERANCE: f64 = 1e-5;
/// Samples within which a read position is on the time map (and a map on the identity).
const ON_TARGET_SAMPLES: f64 = 1e-4;
/// Samples within which a span starts or ends at the source signal's edge (no fade).
const SIGNAL_EDGE_SAMPLES: i64 = 2;
/// The longest grain half (rise or fall).
pub(super) const MAX_GRAIN_LEN: usize = GRAIN_BUF_LEN / 2;

/// Halves a grain length until it fits [`MAX_GRAIN_LEN`].
pub(super) fn halve_to_fit(mut len: usize) -> usize {
    while MAX_GRAIN_LEN < len {
        len /= 2;
    }
    len
}

/// Whether component `c` plays its source unchanged: in place, identity time map, unit pitch ratio.
fn plays_unchanged(c: &Component, src_sr: f64) -> bool {
    let on_target = |samples: f64| samples.abs() <= ON_TARGET_SAMPLES;
    on_target(c.element_start * src_sr - c.span_start as f64)
        && c.time_map.all_points(|x, y| on_target((y - x) * src_sr))
        && c.pitch_ratio.is_none_or(|curve| curve.all_points(|_, ratio| (ratio - 1.0).abs() <= UNITY_TOLERANCE))
}

/// When the next fade-out at the span end is due.
#[derive(Clone, Copy, Debug, PartialEq)]
enum FadeOutPoint {
    /// Not yet computed for this component.
    Unscheduled,
    /// Once the source position reaches this sample.
    At(f64),
    /// Not for this component.
    Never,
}

pub(super) struct PeriodRenderer<'s> {
    voice: Voice<'s>,
    grain_buffers: GrainBuffers,
    grain: GrainSynth,
    glide: PeriodGlide,
    /// The period of the grain being read, in source samples.
    current_period: f64,
    fade_out_point: FadeOutPoint,
    /// The current component plays unchanged ([`plays_unchanged`]).
    unchanged: bool,
    slew: Slew,
}

/// A move of the read position by less than a sample, spread evenly over the frames of a block.
#[derive(Clone, Copy, Debug, Default)]
struct Slew {
    /// Added to the read position every frame, in buffer samples.
    per_frame: f64,
    frames: i32,
}

impl Slew {
    /// Moves the read position by `by` over a block of `len` read at `rate` per frame.
    fn over_block(by: f64, len: usize, rate: f64) -> Slew {
        let frames = (len as f64 / rate).round().max(1.0) as i32;
        Slew { per_frame: by / f64::from(frames), frames }
    }

    fn advance(&mut self, cursor: &mut ReadCursor) {
        if self.frames > 0 {
            cursor.advance(self.per_frame);
            self.frames -= 1;
        }
    }
}

/// How the next grain follows the time map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stride {
    /// The read position is ahead of the target: play the previous period again.
    Repeat,
    /// Continue with the next period.
    Next,
    /// The read position is behind: skip periods.
    Skip,
    /// Unchanged note, read position whole samples off the map: jump onto it.
    Align,
}

#[derive(Clone, Copy, Debug)]
struct NextGrain {
    stride: Stride,
    period: f64,
    start: f64,
}

struct GrainPlan {
    /// Length of the grain's first half (the block now being completed).
    rise: usize,
    /// Length of its second half (the next block).
    fall: usize,
    /// Continues the previous grain in the source: a copy, no window.
    contiguous: bool,
    /// The period glide started or stopped with this grain.
    glide_switched: bool,
    /// Fundamental frequency over the grain, in Hz.
    f0: f32,
}

impl<'s> PeriodRenderer<'s> {
    pub(super) fn new(p: &RenderParams, source: SourceSignal<'s>) -> Self {
        let voice = Voice::new(p, SignalPath::Principal, source);
        let n_channels = voice.n_channels();
        PeriodRenderer {
            grain_buffers: GrainBuffers::new(n_channels),
            grain: GrainSynth::new(n_channels),
            glide: PeriodGlide::new(n_channels),
            voice,
            current_period: 0.0,
            fade_out_point: FadeOutPoint::Unscheduled,
            unchanged: false,
            slew: Slew::default(),
        }
    }

    pub(super) fn render_queue(self, queue: &[Component]) -> QueueOutput {
        driver::render_queue(self, queue)
    }

    /// How the grain that would start at source position `start` (span time `t`, period `period`)
    /// should step to stay near `target`.
    fn stride(&self, c: &Component, t: f64, start: f64, period: f64, target: f64) -> NextGrain {
        let Some(periods) = c.period else {
            return NextGrain { stride: Stride::Next, period, start };
        };
        let src_sr = self.voice.params.src_sr;
        if start + period * REPEAT_FRACTION > target {
            let previous = periods.value(t - self.current_period / src_sr, Ends::Hold);
            return NextGrain { stride: Stride::Repeat, period: previous, start };
        }
        let (mut start, mut next, mut skipped, mut t) = (start, period, false, t);
        while start + next * SKIP_FRACTION < target {
            t += next / src_sr;
            let following = periods.value(t, Ends::Hold);
            start += next;
            next = following;
            skipped = true;
        }
        NextGrain { stride: if skipped { Stride::Skip } else { Stride::Next }, period: next, start }
    }

    /// Offset (source samples) of the read position past the map, for an unchanged component at
    /// unit speed. Other components follow the map by repeats and skips alone, so an earlier edit's
    /// offset would stay for good.
    fn offset_in_unchanged(&self, start: f64) -> Option<f64> {
        let controls = &self.voice.controls;
        if !self.unchanged || !controls.at_unit_speed(UNITY_TOLERANCE) {
            return None;
        }
        let offset = start + self.voice.cursor.past_block() - controls.source_position();
        (offset.abs() > ON_TARGET_SAMPLES).then_some(offset)
    }

    /// Decides the next grain's source and length; `consumed` is the block just played.
    fn plan_grain(&mut self, c: &Component, consumed: usize) -> GrainPlan {
        let rise = self.voice.cursor.next_block_len();
        let source_position = self.voice.controls.source_position();
        // Span time (s) at the end of the rise, from the read position's whole sample.
        let t = (source_position as i64 + signed(rise) - c.span_start) as f64 / self.voice.params.src_sr;
        let period = c.period.map_or(rise as f64, |periods| periods.value(t, Ends::Hold));
        let previous_period = std::mem::replace(&mut self.current_period, period);
        let f0 = (self.voice.params.src_sr / ((previous_period + self.current_period) * 0.5)) as f32;
        let controls = &self.voice.controls;
        let target = source_position + (period / controls.read_rate()) * controls.source_step();
        let start = consumed as f64 + self.voice.cursor.source_start() as f64;
        let resume_glide = self.glide.is_active();
        let NextGrain { stride, period: next_period, start } = if resume_glide {
            NextGrain { stride: Stride::Next, period, start }
        } else if let Some(offset) = self.offset_in_unchanged(start) {
            // Jump onto the target by whole samples (crossfaded); slew the fraction over the block.
            let jump = offset.round();
            self.slew = Slew::over_block(jump - offset, rise, self.voice.controls.read_rate());
            let stride = if jump == 0.0 { Stride::Next } else { Stride::Align };
            NextGrain { stride, period, start: start - jump }
        } else {
            self.stride(c, t, start, period, target)
        };
        // A repeat or skip starts the glide instead, if the source moves slowly enough.
        let fresh =
            !resume_glide && matches!(stride, Stride::Repeat | Stride::Skip) && self.voice.controls.glide_allowed();
        let mut plan = GrainPlan { rise, fall: 0, contiguous: stride == Stride::Next, glide_switched: fresh, f0 };
        if resume_glide || fresh {
            let request = GlideRequest { fresh, rise, period: next_period, target };
            match self.glide.render(&mut self.voice, c, &request, &mut self.grain_buffers) {
                GlideStep::Ran(len) => plan.fall = len,
                GlideStep::Stopped(len) => {
                    plan.fall = len;
                    plan.glide_switched = true;
                }
            }
            if self.glide.is_active() {
                plan.contiguous = true;
            }
        } else if stride == Stride::Repeat {
            plan.fall = halve_to_fit(rise);
        } else {
            self.voice.cursor.set_source_start(start.round() as i64);
            plan.fall = halve_to_fit(next_period.round() as usize);
        }
        plan
    }

    /// Writes the grain into the buffer: a copy if it continues the previous one, else an
    /// overlap-added windowed grain.
    fn write_grain(&mut self, plan: &GrainPlan) {
        let formant = self.voice.controls.formant();
        let window_tail = formant_shifted(formant) || plan.glide_switched;
        if !window_tail && plan.contiguous && !self.voice.buffer.tail_windowed {
            self.copy_fall(plan);
        } else {
            self.overlap_add_grain(plan, formant, window_tail);
        }
        self.voice.cursor.finish_block(plan.fall);
    }

    /// Appends the grain's fall as read: the source, or the glide, goes on where the rise ends.
    fn copy_fall(&mut self, plan: &GrainPlan) {
        let voice = &mut self.voice;
        let (rise, fall) = (plan.rise, plan.fall);
        let len = rise + fall;
        for ch in 0..voice.n_channels() {
            if self.glide.is_active() {
                voice.buffer.samples_mut(ch, len)[rise..].copy_from_slice(&self.glide.buffer(ch)[rise..len]);
            } else {
                let start = voice.cursor.source_start() + signed(rise);
                voice.buffer.load(&voice.source, ch, start, rise, fall);
            }
        }
    }

    /// Reads, windows (and formant-shifts) the grain, and overlap-adds its rise onto the tail.
    /// With `window_tail` the fall is windowed and added too; otherwise it is copied.
    fn overlap_add_grain(&mut self, plan: &GrainPlan, formant: f32, window_tail: bool) {
        let voice = &mut self.voice;
        let (rise, fall) = (plan.rise, plan.fall);
        let len = rise + fall;
        for ch in 0..voice.n_channels() {
            let grain = self.grain_buffers.zeroed(ch, len);
            if self.glide.is_active() {
                grain[..len].copy_from_slice(&self.glide.buffer(ch)[..len]);
            } else {
                voice.source.read(ch, voice.cursor.source_start(), &mut grain[..len]);
            }
        }
        let spec =
            GrainSpec { rise, fall, formant, f0: plan.f0, window_fall: window_tail, src_sr: voice.params.src_sr };
        self.grain.synthesize(&mut self.grain_buffers, &spec);
        let tail_windowed = voice.buffer.tail_windowed;
        let overlap = if window_tail { len } else { rise };
        for ch in 0..voice.n_channels() {
            let grain = self.grain_buffers.channel(ch);
            let out = voice.buffer.samples_mut(ch, len);
            if !tail_windowed && rise != 0 {
                // The tail was copied raw: give it the falling half of the window first.
                apply_half_window(&mut out[..rise], &tables().hann, HALF_WINDOW);
            }
            for (o, &g) in out[..overlap].iter_mut().zip(&grain[..overlap]) {
                *o += g;
            }
            out[overlap..len].copy_from_slice(&grain[overlap..len]);
        }
        voice.buffer.tail_windowed = window_tail;
    }

    /// Schedules the span-end fade-out, unless the span runs to the source's end at unit speed.
    fn schedule_fade_out(&mut self, c: &Component) {
        const UNIT_RATE_TOLERANCE: f64 = 1e-06;
        if self.fade_out_point == FadeOutPoint::Never {
            return;
        }
        let source = &self.voice.source;
        let ends_inside = (c.span_end - source.start) < source.len - SIGNAL_EDGE_SAMPLES;
        let off_speed = !self.voice.controls.source_at_unit_speed(UNIT_RATE_TOLERANCE);
        self.fade_out_point = if ends_inside || off_speed {
            // The fade length in whole samples.
            FadeOutPoint::At(c.span_end as f64 - (self.voice.params.src_sr * FADE_S).trunc())
        } else {
            FadeOutPoint::Never
        };
    }
}

impl<'s> Renderer<'s> for PeriodRenderer<'s> {
    fn voice(&self) -> &Voice<'s> {
        &self.voice
    }

    fn voice_mut(&mut self) -> &mut Voice<'s> {
        &mut self.voice
    }

    fn start(&mut self, c: &Component, time: f64) {
        let p = self.voice.params;
        let source_position = self.voice.source_position_at(c, time);
        let into_span = source_position - c.span_start as f64;
        let (period, next_period) = match c.period {
            Some(periods) => {
                let period = periods.value(into_span / p.src_sr, Ends::Hold);
                (period, periods.value((into_span + period) / p.src_sr, Ends::Hold))
            }
            None => (p.src_sr / DEFAULT_PITCH_HZ, p.src_sr / DEFAULT_PITCH_HZ),
        };
        let (mut block_len, mut next_block_len) = (period.round() as usize, next_period.round() as usize);
        // Halved together, so that the two stay in proportion.
        while MAX_GRAIN_LEN < block_len || MAX_GRAIN_LEN < next_block_len {
            block_len /= 2;
            next_block_len /= 2;
        }
        self.voice.start(source_position, block_len, next_block_len, block_len + next_block_len + 1);
        self.current_period = next_period;
        self.unchanged = plays_unchanged(c, p.src_sr);
        if (source_position as i64 - self.voice.source.start) > SIGNAL_EDGE_SAMPLES {
            // Not at the start of the signal: fade in.
            let frames = (p.out_sr * FADE_S) as i32;
            let gain = c.amplitude.value(time - c.element_start, Ends::Hold) as f32;
            self.voice.controls.fade_in(c.balance_gain * gain, frames);
        }
    }

    fn controls_updated(&mut self, c: &Component) {
        self.schedule_fade_out(c);
    }

    fn render_block(&mut self, c: &Component) {
        let consumed = self.voice.cursor.block_len();
        self.voice.shift_out_block();
        if self.glide.is_active() {
            self.glide.shift(consumed);
        }
        let plan = self.plan_grain(c, consumed);
        self.write_grain(&plan);
    }

    fn emit_frame(&self, out: &mut QueueOutput) {
        let (i, t) = self.voice.cursor.frame_point();
        let amplitude = self.voice.controls.amplitude();
        for ch in 0..self.voice.n_channels() {
            out.push(ch, amplitude * self.voice.buffer.interpolate(ch, i, t));
        }
    }

    fn frame_done(&mut self, last: bool) {
        self.slew.advance(&mut self.voice.cursor);
        let FadeOutPoint::At(at) = self.fade_out_point else { return };
        // A span shorter than the fade (whose fade would start before the source) is not faded.
        if 0.0 <= at && at <= self.voice.controls.source_position() {
            if last {
                let controls = &mut self.voice.controls;
                let frames = ((self.voice.params.src_sr * FADE_S) / controls.source_step()) as i32;
                controls.fade_out(frames.saturating_abs());
            }
            self.fade_out_point = FadeOutPoint::Never;
        }
    }

    fn component_changed(&mut self, c: &Component) {
        self.voice.controls.force_update();
        self.fade_out_point = FadeOutPoint::Unscheduled;
        self.unchanged = plays_unchanged(c, self.voice.params.src_sr);
    }
}
