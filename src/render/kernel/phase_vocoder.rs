//! The sibilant (unvoiced) path: a phase vocoder with 4096-sample frames at 4× overlap. At unit
//! speed the signal is copied through; otherwise frames are resynthesized with phases advanced by
//! their measured per-hop increments. Bins from [`PHASE_BINS`] up are copied from the analysis.

use std::f32::consts::FRAC_PI_2;
use std::sync::OnceLock;

use super::buffer::{MAX_CHANNELS, SYNTH_BUF_LEN};
use super::driver::{self, Renderer};
use super::voice::Voice;
use super::{Component, QueueOutput, RenderParams, SourceSignal};
use crate::dsp::fft::{Complex32, FftPlan};
use crate::dsp::hann_table;
use crate::render::scheduling::SignalPath;
use crate::util::index::signed;

const N: usize = 4096;
const LOG2N: u32 = N.trailing_zeros();
const NB: usize = N / 2 + 1;
const HOP: usize = N / 4;
const OVERLAP: usize = N / HOP;
/// Bins below this are phase-vocoded; the rest are copied from the analysis.
const PHASE_BINS: usize = N / 4;

/// Gain of a bin by how many hops in a row its phase has advanced steadily.
const STABILITY_BOOST: [f32; 5] = [1.0, 1.05, 1.1, 1.15, 1.2];
const MAX_STABILITY: u8 = STABILITY_BOOST.len() as u8 - 1;
/// Below this stability, a one-hop advance counts a bin steady without a test.
const MIN_TESTED_STABILITY: u8 = 2;
/// Phase deviation from prediction that still counts as steady.
const MAX_PHASE_ERROR: f32 = FRAC_PI_2;
/// Least magnitude ratio (smaller over larger) of a steady bin.
const MIN_MAGNITUDE_RATIO: f32 = 0.5 * 0.5;
/// Bins this far below the frame's peak (-120 dB) have no phase (relative, so level-independent).
const MIN_PHASE_MAGNITUDE: f32 = 1e-6;

/// Synthesis window gain: 4× overlap-add of analysis times synthesis is unity.
const SYNTHESIS_GAIN: f32 = 2.0 / 3.0;

struct VocoderTables {
    analysis_window: Vec<f32>,
    synthesis_window: Vec<f32>,
    /// `overlap_sum[j]`: summed `analysis · synthesis` window products of the overlapping frames.
    overlap_sum: Vec<f32>,
    /// `max(1 - overlap_sum, 0)`: what a raw signal needs to complete a fading overlap-add.
    overlap_deficit: Vec<f32>,
}

fn tables() -> &'static VocoderTables {
    static TABLES: OnceLock<VocoderTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let analysis_window: Vec<f32> = hann_table(N).into_iter().map(|w| w as f32).collect();
        let synthesis_window: Vec<f32> = analysis_window.iter().map(|&w| w * SYNTHESIS_GAIN).collect();
        let mut overlap_sum = vec![0.0f32; N];
        for frame in 0..OVERLAP {
            let offset = frame * HOP;
            for i in offset..N {
                overlap_sum[i - offset] += analysis_window[i] * synthesis_window[i];
            }
        }
        let overlap_deficit = overlap_sum.iter().map(|&t| (1.0 - t).max(0.0)).collect();
        VocoderTables { analysis_window, synthesis_window, overlap_sum, overlap_deficit }
    })
}

/// A vocoded output sample, limited to full scale (resynthesis can overshoot it). NaN passes
/// through, for the encoder to write as 0.
#[inline]
fn clip(w: f32) -> f32 {
    w.clamp(-1.0, 1.0)
}

/// `(a + b, a - b)`: left / right to mid / side, and back up to a factor of 2.
#[inline]
fn sum_difference(a: f32, b: f32) -> (f32, f32) {
    (a + b, a - b)
}

/// Unit phasor of `z` (magnitude `m`); 1 when `m` is not above `floor`.
#[inline]
fn unit_phase(z: Complex32, m: f32, floor: f32) -> Complex32 {
    if m > floor { z / m } else { Complex32::ONE }
}

/// What one analysis measured, per phase-vocoded bin.
struct Analysis {
    /// Unit phasor of each bin.
    phase: Vec<Complex32>,
    magnitude: Vec<f32>,
    /// Per-hop phase rotation since the analysis before.
    phase_inc: Vec<Complex32>,
}

impl Analysis {
    fn new() -> Self {
        Analysis {
            phase: vec![Complex32::ZERO; PHASE_BINS],
            magnitude: vec![0.0; PHASE_BINS],
            phase_inc: vec![Complex32::ZERO; PHASE_BINS],
        }
    }
}

struct ChannelState {
    frame: Vec<f32>,
    spectrum: Vec<Complex32>,
    /// Bins from [`PHASE_BINS`] up of the latest analysis, copied through.
    high_bins: Vec<Complex32>,
    /// The latest analysis, and the one a hop before it.
    current: Analysis,
    prev: Analysis,
    /// The resynthesis phase of each bin.
    accumulated: Vec<Complex32>,
}

impl ChannelState {
    fn new() -> Self {
        ChannelState {
            frame: vec![0.0; N],
            spectrum: vec![Complex32::ZERO; NB],
            high_bins: vec![Complex32::ZERO; NB - PHASE_BINS],
            current: Analysis::new(),
            prev: Analysis::new(),
            accumulated: vec![Complex32::ZERO; PHASE_BINS],
        }
    }

    /// Bin `b` kept a steady magnitude and advanced its phase as predicted over the last hop.
    fn bin_is_steady(&self, b: usize) -> bool {
        let (before, now) = (self.prev.magnitude[b], self.current.magnitude[b]);
        if before < f32::MIN_POSITIVE || now < f32::MIN_POSITIVE {
            return false;
        }
        if before.min(now) / before.max(now) < MIN_MAGNITUDE_RATIO {
            return false;
        }
        let predicted = self.prev.phase[b] * self.prev.phase_inc[b];
        (self.current.phase[b] * predicted.conj()).arg().abs() <= MAX_PHASE_ERROR
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PhaseTarget {
    /// The latest analysis.
    Current,
    /// The resynthesis phase.
    Accumulated,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Passthrough,
    Vocoding,
}

/// How a vocoded block follows the one before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VocodedBlock {
    /// Vocoding starts with this block; the output left off at source sample `old_start`.
    Entered { old_start: i64 },
    /// Vocoding goes on, the block start moved by `hops` hops.
    Continued { hops: u32 },
}

pub(super) struct PhaseVocoder<'s> {
    voice: Voice<'s>,
    channels: Vec<ChannelState>,
    fft: FftPlan<f32>,
    /// Per bin, how many hops in a row its phase advanced steadily (up to [`MAX_STABILITY`]).
    stability: Vec<u8>,
    mode: Mode,
    /// The last block held signal; after a silent one the vocoder drops back to passthrough.
    had_signal: bool,
    /// Stereo is processed as mid / side (from the first vocoded block on).
    mid_side: bool,
}

impl<'s> PhaseVocoder<'s> {
    pub(super) fn new(p: &RenderParams, source: SourceSignal<'s>) -> Self {
        let voice = Voice::new(p, SignalPath::Sibilant, source);
        PhaseVocoder {
            channels: (0..voice.n_channels()).map(|_| ChannelState::new()).collect(),
            fft: FftPlan::new(LOG2N),
            stability: vec![0; PHASE_BINS],
            mode: Mode::Passthrough,
            had_signal: false,
            mid_side: false,
            voice,
        }
    }

    pub(super) fn render_queue(self, queue: &[Component]) -> QueueOutput {
        driver::render_queue(self, queue)
    }

    /// Reads `len` source samples from `start` into every channel's frame at `at`.
    fn read_frames(&mut self, start: i64, at: usize, len: usize) {
        for (ch, chan) in self.channels.iter_mut().enumerate() {
            self.voice.source.read(ch, start, &mut chan.frame[at..at + len]);
        }
        if self.mid_side {
            let [left, right] = &mut self.channels[..] else { unreachable!("mid / side needs two channels") };
            for (l, r) in left.frame[at..at + len].iter_mut().zip(&mut right.frame[at..at + len]) {
                (*l, *r) = sum_difference(*l, *r);
            }
        }
    }

    fn analyze(&mut self, start: i64, into: PhaseTarget) {
        let window = &tables().analysis_window;
        self.read_frames(start, 0, N);
        for chan in &mut self.channels {
            for (v, &w) in chan.frame.iter_mut().zip(window) {
                *v *= w;
            }
            self.fft.forward(&chan.frame, &mut chan.spectrum);
            let spectrum = &chan.spectrum;
            let peak = spectrum[1..].iter().map(|z| z.norm()).fold(0.0, f32::max);
            let floor = (MIN_PHASE_MAGNITUDE * peak).max(f32::MIN_POSITIVE);
            // The DC bin is never resynthesized.
            for b in 1..PHASE_BINS {
                let m = spectrum[b].norm();
                match into {
                    PhaseTarget::Current => {
                        chan.current.magnitude[b] = m;
                        chan.current.phase[b] = unit_phase(spectrum[b], m, floor);
                    }
                    PhaseTarget::Accumulated => chan.accumulated[b] = unit_phase(spectrum[b], m, floor),
                }
            }
        }
    }

    /// Moves the block start in whole hops to the frame centered nearest the time map's position,
    /// returning how many hops it moved (0: the frame repeats).
    fn align_to_target(&mut self, c: &Component) -> u32 {
        let controls = &self.voice.controls;
        // Source position the time map wants at the next frame's centre.
        let center =
            ((N as f64 / controls.read_rate()) * controls.source_step() * 0.5 + controls.source_position()).round();
        let target = center as i64 - signed(N / 2);
        let start = self.voice.cursor.source_start();
        let start_after = |hops: u32| start + i64::from(hops) * signed(HOP);
        let mut hops = 0;
        while (target - start_after(hops + 1)).abs() < (target - start_after(hops)).abs() {
            hops += 1;
        }
        if hops == 0 && start < c.span_start {
            // Never repeat a frame before the span.
            hops = 1;
        }
        self.voice.cursor.set_source_start(start_after(hops));
        hops
    }

    /// Copies the source through: next hop, crossfaded from any vocoded tail.
    fn passthrough_block(&mut self) {
        let start = self.voice.cursor.source_start();
        if self.voice.buffer.tail_windowed {
            let deficit = &tables().overlap_deficit;
            self.read_frames(start, 0, N);
            for (ch, chan) in self.channels.iter_mut().enumerate() {
                for (v, &d) in chan.frame[..N - HOP].iter_mut().zip(&deficit[HOP..]) {
                    *v *= d;
                }
                let out = self.voice.buffer.samples_mut(ch, N);
                for (o, &v) in out[..N - HOP].iter_mut().zip(&chan.frame) {
                    *o += v;
                }
                out[N - HOP..].copy_from_slice(&chan.frame[N - HOP..]);
            }
        } else {
            self.read_frames(start + signed(N - HOP), N - HOP, HOP);
            for (ch, chan) in self.channels.iter().enumerate() {
                self.voice.buffer.samples_mut(ch, N)[N - HOP..].copy_from_slice(&chan.frame[N - HOP..]);
            }
        }
        self.voice.buffer.tail_windowed = false;
    }

    /// Switches stereo to mid / side, converting the buffered output too.
    fn enter_mid_side(&mut self) {
        self.mid_side = true;
        self.voice.controls.enter_mid_side();
        let (left, right) = self.voice.buffer.stereo_mut(SYNTH_BUF_LEN);
        for (l, r) in left.iter_mut().zip(right) {
            (*l, *r) = sum_difference(*l, *r);
        }
    }

    /// Analyzes what `block` needs and resynthesizes the frame.
    fn vocoder_block(&mut self, block: VocodedBlock) {
        let (redo_previous, analyze_current) = match block {
            VocodedBlock::Entered { .. } => {
                if self.channels.len() == 2 {
                    self.enter_mid_side();
                }
                (true, true)
            }
            VocodedBlock::Continued { hops } => (hops >= 2, hops >= 1),
        };
        let start = self.voice.cursor.source_start();
        if redo_previous {
            // The previous analysis is stale: redo it a hop back.
            self.analyze(start - signed(HOP), PhaseTarget::Current);
        }
        if analyze_current {
            for chan in &mut self.channels {
                std::mem::swap(&mut chan.prev, &mut chan.current);
            }
            self.analyze(start, PhaseTarget::Current);
            for chan in &mut self.channels {
                chan.high_bins.copy_from_slice(&chan.spectrum[PHASE_BINS..]);
                for b in 1..PHASE_BINS {
                    chan.current.phase_inc[b] = chan.current.phase[b] * chan.prev.phase[b].conj();
                }
            }
        }
        if let VocodedBlock::Entered { old_start } = block {
            self.init_accumulated_phase(old_start);
        }
        self.update_stability(block);
        self.synthesize();
    }

    /// Starts the resynthesis phases from the frame at `old_start`, where the output left off.
    fn init_accumulated_phase(&mut self, old_start: i64) {
        let start = self.voice.cursor.source_start();
        if old_start == start {
            for chan in &mut self.channels {
                chan.accumulated.copy_from_slice(&chan.current.phase);
            }
        } else if old_start == start - signed(HOP) {
            for chan in &mut self.channels {
                chan.accumulated.copy_from_slice(&chan.prev.phase);
            }
        } else {
            self.analyze(old_start, PhaseTarget::Accumulated);
        }
    }

    /// Updates each bin's stability from the first channel (the mid channel in mid / side).
    fn update_stability(&mut self, block: VocodedBlock) {
        let hops = match block {
            VocodedBlock::Entered { .. } => {
                self.stability[1..].fill(1);
                return;
            }
            VocodedBlock::Continued { hops: 0 } => return,
            VocodedBlock::Continued { hops } => hops,
        };
        let reference = &self.channels[0];
        for (b, count) in self.stability.iter_mut().enumerate().skip(1) {
            let tested = hops != 1 || MIN_TESTED_STABILITY <= *count;
            if !tested || reference.bin_is_steady(b) {
                if *count < MAX_STABILITY {
                    *count += 1;
                }
            } else {
                *count = 0;
            }
        }
    }

    /// Resynthesizes the frame and overlap-adds it onto the synthesis buffer.
    fn synthesize(&mut self) {
        let windows = tables();
        let tail_windowed = self.voice.buffer.tail_windowed;
        for (ch, chan) in self.channels.iter_mut().enumerate() {
            let spectrum = &mut chan.spectrum;
            spectrum[0] = Complex32::ZERO;
            for b in 1..PHASE_BINS {
                let stability = self.stability[b];
                // An unsteady bin restarts from its analyzed phase.
                let analysis = &chan.current;
                let phase =
                    if stability == 0 { analysis.phase[b] } else { chan.accumulated[b] * analysis.phase_inc[b] };
                chan.accumulated[b] = phase;
                spectrum[b] = phase * (STABILITY_BOOST[usize::from(stability)] * analysis.magnitude[b]);
            }
            spectrum[PHASE_BINS..].copy_from_slice(&chan.high_bins);
            self.fft.inverse(spectrum, &mut chan.frame);
            for (v, &w) in chan.frame.iter_mut().zip(&windows.synthesis_window) {
                *v *= w;
            }
            let out = self.voice.buffer.samples_mut(ch, N);
            if !tail_windowed {
                // The tail was copied raw: fade it by the overlap the following frames will fill.
                for (o, &w) in out[..N - HOP].iter_mut().zip(&windows.overlap_sum[HOP..]) {
                    *o *= w;
                }
            }
            for (o, &v) in out.iter_mut().zip(&chan.frame) {
                *o += v;
            }
        }
        self.voice.buffer.tail_windowed = true;
    }
}

impl<'s> Renderer<'s> for PhaseVocoder<'s> {
    fn voice(&self) -> &Voice<'s> {
        &self.voice
    }

    fn voice_mut(&mut self) -> &mut Voice<'s> {
        &mut self.voice
    }

    fn start(&mut self, c: &Component, time: f64) {
        let source_position = self.voice.source_position_at(c, time);
        self.voice.start(source_position, HOP, HOP, N + 1);
        self.had_signal = self.voice.buffer.has_signal(SYNTH_BUF_LEN);
    }

    fn render_block(&mut self, c: &Component) {
        self.voice.shift_out_block();
        let old_start = self.voice.cursor.source_start();
        let hops = self.align_to_target(c);
        let was_vocoding = self.mode == Mode::Vocoding;
        if hops != 1 {
            self.mode = Mode::Vocoding;
        }
        if !self.had_signal {
            self.mode = Mode::Passthrough;
        }
        match self.mode {
            Mode::Passthrough => self.passthrough_block(),
            Mode::Vocoding if was_vocoding => self.vocoder_block(VocodedBlock::Continued { hops }),
            Mode::Vocoding => self.vocoder_block(VocodedBlock::Entered { old_start }),
        }
        self.had_signal = self.voice.buffer.has_signal(N);
        self.voice.cursor.finish_block(HOP);
    }

    fn emit_frame(&self, out: &mut QueueOutput) {
        let (i, t) = self.voice.cursor.frame_point();
        let n_channels = self.voice.n_channels();
        let mut y = [0.0f32; MAX_CHANNELS];
        for (ch, v) in y.iter_mut().enumerate().take(n_channels) {
            *v = self.voice.buffer.interpolate(ch, i, t);
        }
        if self.mid_side {
            (y[0], y[1]) = sum_difference(y[0], y[1]);
        }
        let amplitude = self.voice.controls.amplitude();
        for (ch, &v) in y.iter().enumerate().take(n_channels) {
            let w = match self.mode {
                Mode::Vocoding => clip(amplitude * v),
                Mode::Passthrough => amplitude * v,
            };
            out.push(ch, w);
        }
    }

    fn component_changed(&mut self, _c: &Component) {
        self.voice.controls.force_update();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_caps_at_one_and_passes_nan_through() {
        for (w, want) in [
            (0.5, 0.5),
            (-0.89, -0.89),
            (0.95, 0.95),
            (-0.999_99, -0.999_99),
            (1.0, 1.0),
            (1.1, 1.0),
            (-2.0, -1.0),
            (f32::INFINITY, 1.0),
            (f32::NEG_INFINITY, -1.0),
        ] {
            assert_eq!(clip(w), want, "{w}");
        }
        assert!(clip(f32::NAN).is_nan() && clip(-f32::NAN).is_nan());
    }
}
