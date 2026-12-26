//! The synthesis kernel: renders each job's queue from its source and sums the queues into
//! the output. Voiced queues use [`period::PeriodRenderer`], sibilant ones
//! [`phase_vocoder::PhaseVocoder`]; both run the [`driver`] frame loop on a [`voice::Voice`].
//!
//! Output frame 0 is source time 0 for every edit. Material an edit moves before 0 is cut there
//! under a short fade-in ([`CUT_FADE_S`]).

use crate::dsp::{Grid, cosine_ramp};
use crate::error::{Error, Result};
use crate::render::channels::Channels;
use crate::render::control::BuiltElement;
use crate::render::curves::ControlCurves;
use crate::render::model::RenderModel;
use crate::render::scheduling::{Job, JobKind, SignalPath};
use crate::util::index::{get_signed, index_of, signed};
use crate::util::par;

mod buffer;
mod controls;
mod driver;
mod function;
mod grain;
mod period;
mod period_glide;
mod phase_vocoder;
mod tables;
mod voice;

pub(crate) use buffer::MAX_CHANNELS;
use function::ControlFn;

/// Fade-in (s) where the export cuts material an edit moved before source time 0.
const CUT_FADE_S: f64 = 0.005;

/// Sample rates and output range of one render.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderParams {
    pub(crate) src_sr: f64,
    pub(crate) out_sr: f64,
    pub(crate) t0: f64,
    pub(crate) n_out: usize,
    pub(crate) n_channels: usize,
}

/// One element of a queue: its source span (samples), played from `element_start` (s).
#[derive(Clone, Debug)]
pub(crate) struct Component<'a> {
    pub(crate) element_start: f64,
    pub(crate) span_start: i64,
    pub(crate) span_end: i64,
    /// Seconds into the element → seconds into the span.
    pub(crate) time_map: ControlFn<'a>,
    /// Pitch ratio over span source time (s); `None` keeps the pitch.
    pub(crate) pitch_ratio: Option<ControlFn<'a>>,
    /// Pitch period (source samples) over span source time (s); `None` keeps the grain length.
    pub(crate) period: Option<ControlFn<'a>>,
    /// Formant shift ratio over element time; `None` keeps the formants.
    pub(crate) formant: Option<ControlFn<'a>>,
    pub(crate) amplitude: ControlFn<'a>,
    /// Gain from the principal / sibilant balance ([`balance_gain`]).
    pub(crate) balance_gain: f32,
}

/// The channels a queue reads, positioned on the source timeline.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceSignal<'a> {
    channels: &'a Channels,
    n_channels: usize,
    pub(super) start: i64,
    pub(super) len: i64,
}

impl<'a> SourceSignal<'a> {
    pub(crate) fn new(channels: &'a Channels, start: i64) -> Self {
        SourceSignal { channels, n_channels: channels.n_channels(), start, len: signed(channels.frames()) }
    }

    pub(super) fn n_channels(&self) -> usize {
        self.n_channels
    }

    /// Fills `dst` with channel `ch` from source sample `start`, zeros outside the signal.
    pub(super) fn read(&self, ch: usize, start: i64, dst: &mut [f32]) {
        assert!(ch < self.n_channels, "signal channel {ch} of {}", self.n_channels);
        let sig = self.channels.channel(ch);
        for (i, d) in (start - self.start..).zip(dst) {
            *d = get_signed(sig, i).copied().unwrap_or(0.0);
        }
    }

    fn first_channels(&self, n: usize) -> SourceSignal<'a> {
        assert!(n <= self.n_channels, "{n} channels of a signal of {}", self.n_channels);
        SourceSignal { n_channels: n, ..*self }
    }
}

/// One queue's rendered channels, from output frame `first` on.
struct QueueOutput {
    first: usize,
    values: Vec<Vec<f32>>,
}

impl QueueOutput {
    fn new(n_channels: usize, first: usize) -> Self {
        QueueOutput { first, values: vec![Vec::new(); n_channels] }
    }

    #[inline]
    fn push(&mut self, ch: usize, y: f32) {
        self.values[ch].push(y);
    }

    fn fade_in_cut(&mut self, frames: usize) {
        let x: Vec<f64> = (0..frames).map(|k| k as f64 / frames as f64).collect();
        let ramp: Vec<f32> = cosine_ramp(&x).into_iter().map(|g| g as f32).collect();
        for values in &mut self.values {
            for (y, g) in values.iter_mut().zip(&ramp) {
                *y *= g;
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.values.first().map_or(0, Vec::len)
    }

    fn add_into(&self, outs: &mut Channels) {
        for (c, values) in self.values.iter().enumerate() {
            let out = &mut outs.channel_mut(c)[self.first..self.first + values.len()];
            for (o, &y) in out.iter_mut().zip(values) {
                *o += y;
            }
        }
    }
}

/// Renders one queue into `outs`, returning its frames (tests only).
#[cfg(test)]
pub(crate) fn render_queue(
    path: SignalPath,
    params: &RenderParams,
    components: &[Component],
    signal: &SourceSignal,
    outs: &mut Channels,
) -> usize {
    let q = queue_output(path, params, components, signal);
    q.add_into(outs);
    q.len()
}

/// Renders the queue of `components` (at least one) from `signal`.
fn queue_output(
    path: SignalPath,
    params: &RenderParams,
    components: &[Component],
    signal: &SourceSignal,
) -> QueueOutput {
    let signal = signal.first_channels(params.n_channels);
    // Gapless queue: material at the export start is the last component starting at or before it.
    let skipped = components.windows(2).take_while(|w| w[1].element_start <= params.t0).count();
    let components = &components[skipped..];
    let mut q = match path {
        SignalPath::Principal => period::PeriodRenderer::new(params, signal).render_queue(components),
        SignalPath::Sibilant => phase_vocoder::PhaseVocoder::new(params, signal).render_queue(components),
    };
    // Cut at the export start (by more than half a frame): fade it in.
    if (params.t0 - components[0].element_start) * params.out_sr > 0.5 {
        q.fade_in_cut((params.out_sr * CUT_FADE_S).round() as usize);
    }
    q
}

/// The gain of a path for a principal / sibilant `balance` in `[-1, 1]`: a positive balance
/// attenuates the principal path, a negative one the sibilant path.
fn balance_gain(balance: f64, path: SignalPath) -> f32 {
    let gain = match path {
        SignalPath::Sibilant if balance < 0.0 => 1.0 + balance,
        SignalPath::Principal if balance > 0.0 => 1.0 - balance,
        _ => 1.0,
    };
    gain as f32
}

/// The kernel component of element `el` with control curves `curves`, for synthesis `path`.
pub(crate) fn component<'a>(el: &'a BuiltElement, curves: &'a ControlCurves, path: SignalPath) -> Component<'a> {
    // The sibilant path follows neither pitch nor formant.
    let (pitch_ratio, period, formant) = match path {
        SignalPath::Sibilant => (None, None, None),
        SignalPath::Principal => (
            curves.pitch_ratio.as_deref().and_then(ControlFn::sampled),
            ControlFn::sampled(&el.element().periods),
            Some(ControlFn::knots(&curves.formant)),
        ),
    };
    Component {
        element_start: el.start_time(),
        span_start: el.span_start(),
        span_end: el.span_end(),
        time_map: ControlFn::knots(&el.time_map),
        pitch_ratio,
        period,
        formant,
        amplitude: ControlFn::knots(match path {
            SignalPath::Sibilant => curves.sibilant_amplitude(),
            SignalPath::Principal => &curves.amplitude,
        }),
        balance_gain: balance_gain(el.placement.sibilant_balance(), path),
    }
}

/// The export's length in output frames, from source time 0 up to the latest element end.
///
/// Starts at source time 0, so a render lines up with its source sample for sample. Material moved
/// before 0 is cut under a fade-in; leading silence is kept.
pub(crate) fn export_len(elements: &[BuiltElement], out_sr: f64) -> Result<usize> {
    if elements.is_empty() {
        return Err(Error::input("render: no elements"));
    }
    let end_s = elements.iter().map(|el| el.start_time() + el.duration()).fold(f64::NEG_INFINITY, f64::max);
    if !end_s.is_finite() || end_s < 0.0 {
        return Err(Error::input("render: empty or invalid export range"));
    }
    // Floor with rounding tolerance: an end from sample times may fall a hair short of a frame.
    Ok(index_of(Grid::of_rate(out_sr).at_or_before(end_s)))
}

/// Renders every job (of `elements`, with their `curves`) and returns the interleaved mix.
pub(crate) fn render_jobs(
    model: &RenderModel,
    elements: &[BuiltElement],
    curves: &[ControlCurves],
    jobs: &[Job],
    out_sr: f64,
) -> Result<Vec<f32>> {
    assert_eq!(curves.len(), elements.len(), "one set of control curves per element");
    let n_out = export_len(elements, out_sr)?;
    let n_channels = model.n_channels();
    // Output frame 0 is source time 0, whatever the edits.
    let params = RenderParams { src_sr: model.sr, out_sr, t0: 0.0, n_out, n_channels };
    let mut outs = Channels::zeros(n_channels, n_out);
    let rendered = par::map(jobs.len(), |i| {
        let job = &jobs[i];
        let path = job.kind.path();
        let comps: Vec<Component> = job.elements.iter().map(|&k| component(&elements[k], &curves[k], path)).collect();
        let signal = match job.kind {
            JobKind::Sibilant { signal } => {
                let run = &model.sibilants[signal];
                SourceSignal::new(&run.channels, run.start)
            }
            JobKind::Principal => SourceSignal::new(&model.principal, 0),
        };
        queue_output(path, &params, &comps, &signal)
    });
    for queue in rendered {
        queue.add_into(&mut outs);
    }
    Ok(outs.interleaved())
}

#[cfg(test)]
mod tests;
