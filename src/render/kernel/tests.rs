//! Kernel tests: renders of a test input, and synthetic queues through both synthesis paths.

use super::*;
use crate::render::control::build_elements;
use crate::render::model::prepare;
use crate::render::point_curve::PointCurve;
use crate::render::settings::{Edits, MacroSettings, NoteEdit};
use notebend_testkit::XorShift64;

#[test]
fn a_read_rate_beyond_a_block_a_frame_renders_every_block_it_passes() {
    // Shifts past a block per frame: every block passed is rendered, within the buffer.
    let (det, ctx) = crate::testutil::pipeline("tone_a3_220hz");
    for (semitones, rate) in [(70.0, 8000), (94.0, 48000), (1e4, 48000)] {
        let edits = Edits::All(NoteEdit { pitch_cents: 100.0 * semitones, ..NoteEdit::default() });
        let out = crate::render(det, &edits, &MacroSettings::default(), Some(ctx), rate).unwrap();
        assert!(out.samples().iter().all(|v| v.is_finite()), "{semitones} semitones at {rate} Hz");
    }
}

#[test]
fn export_runs_from_source_time_0_to_the_last_note_end() {
    let (det, _) = crate::testutil::pipeline("tone_a3_220hz");
    let model = prepare(&det.audio, &det.notes, &det.engine).unwrap();
    let sr = model.sr;
    // One note moved and lengthened: `start + len` frames, and floor(end * 48 kHz) at 48 kHz.
    let mut moved = model.clone();
    moved.elements.truncate(1);
    let edits = [NoteEdit::default()];
    for start in [0, 1, 7, 100, 4410, 12345] {
        for len in 1000..1500 {
            (moved.elements[0].start, moved.elements[0].len) = (start, len);
            let elements = build_elements(&moved, &edits, None);
            let end = start + len;
            assert_eq!(export_len(&elements, sr).unwrap(), index_of(end), "{start} + {len} samples");
            let at_48k = (end as f64 * 48000.0 / sr).floor() as usize;
            assert_eq!(export_len(&elements, 48000.0).unwrap(), at_48k, "{start} + {len} samples to 48 kHz");
        }
    }
}

#[test]
fn export_length_of_placed_notes_is_exact() {
    // Notes off the sample grid: `total` samples, and at 48 kHz that many frames, rounded down.
    let (det, _) = crate::testutil::pipeline("tone_a3_220hz");
    let model = prepare(&det.audio, &det.notes, &det.engine).unwrap();
    let sr = model.sr;
    let sr_int = sr as usize;
    assert_eq!(sr_int as f64, sr);
    let mut two = model.clone();
    two.elements.truncate(2);
    let edits = [NoteEdit::default(), NoteEdit::default()];
    let mut built = build_elements(&two, &edits, None);
    let mut short_before = 0;
    for start in [-0.012_345_678_9, 0.012_345_678_9, 0.5, 1.0 / 3.0, 2.5 + 1e-7] {
        for total in (120_000usize..150_000).step_by(37) {
            let (a, b) = built.split_at_mut(1);
            let end = total as f64 / sr;
            a[0].placement.start_time = start;
            a[0].placement.duration = 0.25 * (end - start);
            b[0].placement.start_time = start + 0.5 * (end - start);
            b[0].placement.duration = end - b[0].placement.start_time;
            let t1 = b[0].placement.start_time + b[0].placement.duration;
            short_before += usize::from((t1 * sr).floor() as usize != total);
            assert_eq!(export_len(&built, sr).unwrap(), total, "{total} samples");
            let at_48k = total * 48000 / sr_int;
            assert_eq!(export_len(&built, 48000.0).unwrap(), at_48k, "{total} samples to 48 kHz");
        }
    }
    // A plain floor would drop a frame in some of these.
    assert!(short_before > 0);
}

#[test]
fn an_element_starting_in_the_last_half_frame_renders_nothing() {
    // Element starting just over half a frame past frame 100 at 8 kHz: the export ends at 100.
    let (det, _) = crate::testutil::pipeline("tone_a3_220hz");
    let mut model = prepare(&det.audio, &det.notes, &det.engine).unwrap();
    model.elements.truncate(1);
    model.sibilants.clear();
    let mut elements = build_elements(&model, &[NoteEdit::default()], None);
    elements[0].placement.start_time = 100.6 / 8000.0;
    elements[0].placement.duration = 0.05 / 8000.0;
    let y = render_elements(&model, &elements, 8000.0);
    assert_eq!(y.len(), 100 * model.n_channels());
    assert!(y.iter().all(|&v| v == 0.0));
}

/// The interleaved mix of `elements` at `out_sr`, with plain control curves.
fn render_elements(model: &RenderModel, elements: &[BuiltElement], out_sr: f64) -> Vec<f32> {
    let curves = crate::render::curves::control_curves(elements, &crate::render::curves::Shaping::default());
    let jobs = crate::render::scheduling::jobs(model, elements);
    render_jobs(model, elements, &curves, &jobs, out_sr).unwrap()
}

/// First channel at 48 kHz with placements moved by `shift` (s), and the first element's duration.
fn tone_render(shift: f64) -> (Vec<f32>, f64) {
    let (det, _) = crate::testutil::pipeline("tone_a3_220hz");
    let model = prepare(&det.audio, &det.notes, &det.engine).unwrap();
    let edits = vec![NoteEdit::default(); model.elements.len()];
    let mut elements = build_elements(&model, &edits, None);
    for el in &mut elements {
        el.placement.start_time += shift;
    }
    let y = render_elements(&model, &elements, 48000.0);
    (y.iter().step_by(model.n_channels()).copied().collect(), elements[0].duration())
}

fn rms(y: &[f32]) -> f64 {
    (y.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / y.len() as f64).sqrt()
}

#[test]
fn material_moved_before_source_time_0_is_cut_under_a_fade_in() {
    // Everything moved earlier by the silent first element and 50 ms: the export is that much
    // shorter, and the cut is faded in.
    let (unmoved, first_s) = tone_render(0.0);
    let shift_s = first_s + 0.05;
    let (moved, _) = tone_render(-shift_s);
    let shift = (shift_s * 48000.0).round() as usize;
    assert_eq!(moved.len(), unmoved.len() - shift, "the export ends with the last note");
    let fade = (CUT_FADE_S * 48000.0).round() as usize;
    let tone = rms(&unmoved[shift..shift + 20 * fade]);
    assert!(tone > 0.05, "the unmoved render has the tone at the cut: rms {tone}");
    assert_eq!(moved[0], 0.0, "the fade-in starts from 0");
    let head = rms(&moved[..fade / 4]);
    assert!(head < 0.05 * tone, "the cut is faded in: rms {head} over its first quarter, {tone} unmoved");
    let ramp = cosine_ramp(&(0..fade).map(|k| k as f64 / fade as f64).collect::<Vec<_>>());
    let peak = unmoved[shift..shift + 20 * fade].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    for (k, (&y, &g)) in moved[..fade].iter().zip(&ramp).enumerate() {
        assert!(f64::from(y.abs()) <= 1.1 * g * f64::from(peak), "frame {k}: {y} above the ramp ({g} of {peak})");
    }
    let after = |y: &[f32], at: usize| rms(&y[at + 2 * fade..at + 20 * fade]);
    let db = 20.0 * (after(&moved, 0) / after(&unmoved, shift)).log10();
    assert!(db.abs() < 0.01, "after the fade the moved render is the unmoved one: {db} dB");
    let diff = moved[2 * fade..].iter().zip(&unmoved[shift + 2 * fade..]).map(|(a, b)| (a - b).abs());
    let diff = diff.fold(0.0f32, f32::max);
    assert!(diff < 1e-5, "after the fade the moved render is the unmoved one, moved: {diff} apart");
}

/// Points of the control grid over `len_s` seconds, with one to spare at the end.
fn grid_points(len_s: f64) -> usize {
    (len_s * 441.0) as usize + 2
}

/// The identity map over `[0, len_s]`.
fn identity(len_s: f64) -> PointCurve {
    PointCurve::new(vec![0.0, len_s], vec![0.0, len_s])
}

/// 1 over `[0, len_s]`.
fn unity(len_s: f64) -> PointCurve {
    PointCurve::new(vec![0.0, len_s], vec![1.0, 1.0])
}

fn render(path: SignalPath, p: &RenderParams, comps: &[Component], sig: &SourceSignal) -> (Channels, usize) {
    let mut outs = Channels::zeros(p.n_channels, p.n_out);
    let n = render_queue(path, p, comps, sig, &mut outs);
    (outs, n)
}

fn synth_signal(rng: &mut XorShift64, n: usize, f0: f64, sr: f64) -> Vec<f32> {
    let mut phase = 0.0f64;
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let f = f0 * (1.0 + 0.03 * ((i as f64) / sr * 5.0).sin());
        phase += f / sr;
        let mut v = 0.0;
        for h in 1..6 {
            v += (std::f64::consts::TAU * phase * f64::from(h)).sin() / f64::from(h);
        }
        let env = 0.3 + 0.25 * ((i as f64) / sr * 1.7).sin();
        let noise = if (i / 3000) % 4 == 1 { rng.uniform(-0.2, 0.2) } else { 0.0 };
        y.push((v * env * 0.4 + noise) as f32);
    }
    y
}

struct SynthElement {
    start_time: f64,
    start: i64,
    count: i64,
    time_map: PointCurve,
    periods: Vec<f64>,
    pitch: Option<Vec<f64>>,
    formant: PointCurve,
    amplitude: PointCurve,
    gain: f32,
}

impl SynthElement {
    fn component(&self, path: SignalPath) -> Component<'_> {
        // The sibilant path follows neither pitch nor formant.
        let principal = path == SignalPath::Principal;
        Component {
            element_start: self.start_time,
            span_start: self.start,
            span_end: self.start + self.count,
            time_map: ControlFn::knots(&self.time_map),
            pitch_ratio: self.pitch.as_deref().filter(|_| principal).and_then(ControlFn::sampled),
            period: ControlFn::sampled(&self.periods).filter(|_| principal),
            formant: principal.then(|| ControlFn::knots(&self.formant)),
            amplitude: ControlFn::knots(&self.amplitude),
            balance_gain: self.gain,
        }
    }
}

fn sub_range(chans: &Channels, from: usize, to: usize) -> Channels {
    let mut out = Channels::zeros(chans.n_channels(), to - from);
    for c in 0..chans.n_channels() {
        out.channel_mut(c).copy_from_slice(&chans.channel(c)[from..to]);
    }
    out
}

fn synth_queue(
    rng: &mut XorShift64,
    sr: f64,
    first: i64,
    total: i64,
    n_elements: usize,
    f0: f64,
    stretch_max: f64,
) -> Vec<SynthElement> {
    let mut out = Vec::new();
    let mut t = first as f64 / sr + rng.uniform(0.0, 0.05);
    let n_elements = signed(n_elements);
    let seg = total / n_elements;
    for e in 0..n_elements {
        let start = first + seg * e;
        let count = seg;
        let len_s = count as f64 / sr;
        let stretch = if rng.chance(0.5) { 1.0 } else { rng.uniform(0.5, stretch_max) };
        let dur = len_s * stretch;
        let mid = rng.uniform(0.3, 0.7);
        let time_map = if rng.chance(0.3) {
            PointCurve::new(vec![0.0, dur], vec![0.0, len_s])
        } else {
            PointCurve::new(vec![0.0, dur * mid, dur], vec![0.0, len_s * rng.uniform(0.2, 0.8), len_s])
        };
        let n_grid = grid_points(len_s);
        let base = sr / f0;
        let periods: Vec<f64> = (0..n_grid).map(|i| base * (1.0 + 0.02 * ((i as f64) * 0.3).sin())).collect();
        let pitch = if rng.chance(0.7) {
            let r = rng.uniform(0.6, 1.7);
            Some((0..n_grid).map(|i| r * (1.0 + 0.01 * ((i as f64) * 0.2).cos())).collect())
        } else {
            None
        };
        let formant = if rng.chance(0.5) {
            PointCurve::new(vec![0.0, dur], vec![1.0, 1.0])
        } else {
            let f = rng.uniform(0.6, 1.6);
            PointCurve::new(vec![0.0, dur * 0.5, dur], vec![1.0, f, f * 0.9])
        };
        let amplitude =
            PointCurve::new(vec![0.0, dur * 0.3, dur], vec![rng.uniform(0.5, 1.2), rng.uniform(0.5, 1.5), 1.0]);
        out.push(SynthElement {
            start_time: t,
            start,
            count,
            time_map,
            periods,
            pitch,
            formant,
            amplitude,
            gain: if rng.chance(0.2) { rng.uniform(0.0, 1.0) as f32 } else { 1.0 },
        });
        t += dur;
    }
    out
}

struct SynthCase {
    what: String,
    path: SignalPath,
    params: RenderParams,
    elements: Vec<SynthElement>,
    /// The source channels and the source sample of their first frame.
    signal: Channels,
    signal_start: i64,
}

impl SynthCase {
    /// Renders the queue from `signal` (the case's own, or a stand-in of the same shape).
    fn render_from(&self, signal: &Channels) -> (Channels, usize) {
        let comps: Vec<Component> = self.elements.iter().map(|e| e.component(self.path)).collect();
        render(self.path, &self.params, &comps, &SourceSignal::new(signal, self.signal_start))
    }

    fn render(&self) -> (Channels, usize) {
        self.render_from(&self.signal)
    }

    fn scaled_signal(&self, k: f32) -> Channels {
        let mut s = self.signal.clone();
        for c in 0..s.n_channels() {
            s.channel_mut(c).iter_mut().for_each(|v| *v *= k);
        }
        s
    }
}

fn synthetic_cases(seed: u64, n_cases: usize) -> Vec<SynthCase> {
    let mut rng = XorShift64::new(seed);
    let sr = 44100.0;
    let mut cases = Vec::new();
    for case in 0..n_cases {
        let nch = if rng.chance(0.4) { 2 } else { 1 };
        let n = 44100 * 2;
        let f0 = rng.uniform(90.0, 400.0);
        let mut chans = Channels::zeros(nch, n);
        for c in 0..nch {
            chans.channel_mut(c).copy_from_slice(&synth_signal(&mut rng, n, f0, sr));
        }
        let path = if rng.chance(0.4) { SignalPath::Sibilant } else { SignalPath::Principal };
        let sibilant = path == SignalPath::Sibilant;
        let stretch_max = if rng.chance(0.5) { 4.5 } else { 1.8 };
        let (first, total) = if sibilant { (8000i64, 40000i64) } else { (rng.uniform(0.0, 3000.0) as i64, 50000i64) };
        let n_elements = 1 + (rng.next_u64() % 4) as usize;
        let elements = synth_queue(&mut rng, sr, first, total, n_elements, f0, stretch_max);
        let t0 = elements.iter().map(|e| e.start_time).fold(f64::INFINITY, f64::min) - rng.uniform(0.0, 0.2);
        let t1 = elements.last().map(|e| e.start_time + e.time_map.x().last().unwrap()).unwrap();
        let n_out = ((t1 - t0) * 48000.0 + rng.uniform(0.0, 4000.0)) as usize;
        let params = RenderParams { src_sr: sr, out_sr: 48000.0, t0, n_out, n_channels: nch };
        let (signal, signal_start) = if sibilant {
            (sub_range(&chans, index_of(first - 500), index_of(first + total + 500)), first - 500)
        } else {
            (chans, 0)
        };
        let what = format!("synthetic case {case} (seed {seed:#x}, {path:?}, {nch} ch, {n_elements} el)");
        cases.push(SynthCase { what, path, params, elements, signal, signal_start });
    }
    cases
}

fn peak(c: &Channels) -> f32 {
    c.iter().flatten().fold(0.0f32, |m, &v| m.max(v.abs()))
}

/// Properties of a synthetic queue: requested shape, finite samples, silence before its start and
/// for a silent source, determinism, and scaling with the source.
fn check_case(c: &SynthCase) {
    let what = &c.what;
    let (out, n) = c.render();
    assert_eq!((out.n_channels(), out.channel(0).len()), (c.params.n_channels, c.params.n_out), "{what}");
    assert!(n <= c.params.n_out, "{what}: {n} frames rendered of {}", c.params.n_out);
    assert!(out.iter().flatten().all(|v| v.is_finite()), "{what}: finite samples");
    assert!(peak(&out) > 0.0, "{what}: some output");
    let start = c.elements.iter().map(|e| e.start_time).fold(f64::INFINITY, f64::min);
    let lead = ((start - c.params.t0) * c.params.out_sr).floor() as usize;
    assert!(out.iter().all(|ch| ch[..lead].iter().all(|&v| v == 0.0)), "{what}: output before the queue starts");

    let (again, n_again) = c.render();
    assert!(n == n_again && again == out, "{what}: not deterministic");

    let (silent, _) = c.render_from(&c.scaled_signal(0.0));
    assert_eq!(peak(&silent), 0.0, "{what}: a silent source renders silence");

    if c.path == SignalPath::Principal {
        let (quiet, _) = c.render_from(&c.scaled_signal(0.5));
        let tol = 1e-5 * peak(&out);
        for (ch, (a, b)) in out.iter().zip(quiet.iter()).enumerate() {
            for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                assert!((0.5 * x - y).abs() <= tol, "{what}: channel {ch} frame {i}: {y} for half {x}");
            }
        }
    } else {
        // Power-of-two scales are exact, so the output scales exactly; clipped samples are skipped.
        for k in [0.5, 0.125, 2f32.powi(-7), 2f32.powi(-20)] {
            let (quiet, _) = c.render_from(&c.scaled_signal(k));
            for (ch, (a, b)) in out.iter().zip(quiet.iter()).enumerate() {
                for (i, (&x, &y)) in a.iter().zip(b).enumerate().filter(|(_, (x, _))| x.abs() < 1.0) {
                    assert!(k * x == y, "{what}: channel {ch} frame {i}: {y} for {x} times {k}");
                }
            }
        }
    }
}

#[test]
fn render_kernel_synthetic_queues() {
    synthetic_cases(0x9e37_79b9_7f4a_7c15, 40).iter().for_each(check_case);
}

#[test]
#[ignore = "many synthetic queues (slow)"]
fn render_kernel_many_synthetic_queues() {
    std::thread::scope(|s| {
        for seed in 1..=8u64 {
            s.spawn(move || {
                synthetic_cases(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1, 40).iter().for_each(check_case);
            });
        }
    });
}

#[test]
fn a_queue_renders_the_same_whatever_the_export_length() {
    // Each frame renders at its own time: a longer export leaves shared frames unchanged.
    for mut c in synthetic_cases(0x51ed_2701_aa31_9c4b, 12) {
        let (short, _) = c.render();
        let n_out = c.params.n_out;
        for extra in [1, 4096, 3 * 4096 + 123] {
            c.params.n_out = n_out + extra;
            let (long, _) = c.render();
            for (ch, (s, l)) in short.iter().zip(long.iter()).enumerate() {
                assert!(s[..] == l[..n_out], "{}: channel {ch} changes with {extra} more frames", c.what);
            }
        }
    }
}

/// Component playing `src` unchanged at `out_sr`: identity time map, unit formant and gain.
fn unity_render(path: SignalPath, src: &Channels, period: f64, sr: f64, out_sr: f64) -> Channels {
    let len_s = src.channel(0).len() as f64 / sr;
    let el = SynthElement {
        start_time: 0.0,
        start: 0,
        count: signed(src.channel(0).len()),
        time_map: identity(len_s),
        periods: vec![period; grid_points(len_s)],
        pitch: None,
        formant: unity(len_s),
        amplitude: unity(len_s),
        gain: 1.0,
    };
    let n_out = (len_s * out_sr) as usize;
    let p = RenderParams { src_sr: sr, out_sr, t0: 0.0, n_out, n_channels: src.n_channels() };
    render(path, &p, &[el.component(path)], &SourceSignal::new(src, 0)).0
}

#[test]
fn a_unity_queue_reproduces_its_source() {
    let sr = 44100.0;
    let n = 44100;
    let f0 = 200.0;
    let mut src = Channels::zeros(1, n);
    let tone: Vec<f32> = (0..n)
        .map(|i| {
            let t = std::f64::consts::TAU * f0 * i as f64 / sr;
            (0.5 * t.sin() + 0.2 * (2.0 * t).sin() + 0.1 * (3.0 * t).sin()) as f32
        })
        .collect();
    src.channel_mut(0).copy_from_slice(&tone);
    for path in [SignalPath::Principal, SignalPath::Sibilant] {
        let out = unity_render(path, &src, sr / f0, sr, sr);
        // Away from the ends, the output is the source.
        let residual = null_db(out.channel(0), &tone, n / 4..3 * n / 4);
        assert!(residual < -30.0, "{path:?}: the unity render is {residual:.1} dB from its source");
    }
}

#[test]
fn a_unity_queue_at_another_rate_keeps_the_ending_of_the_source() {
    // Unit speed at any output rate: the source's end is not faded; the last 2.5 ms match.
    let sr = 44100.0;
    let n = 22050;
    let f0 = 200.0;
    let mut src = Channels::zeros(1, n);
    for (i, v) in src.channel_mut(0).iter_mut().enumerate() {
        *v = (0.5 * (std::f64::consts::TAU * f0 * i as f64 / sr).sin()) as f32;
    }
    let rms_db = |y: &[f32]| 20.0 * rms(y).log10();
    for out_sr in [44100.0, 48000.0, 32000.0] {
        let out = unity_render(SignalPath::Principal, &src, sr / f0, sr, out_sr);
        let y = out.channel(0);
        let w = (0.0025 * out_sr) as usize;
        let (before, last) = (rms_db(&y[y.len() - 2 * w..y.len() - w]), rms_db(&y[y.len() - w..]));
        assert!((last - before).abs() < 0.5, "{out_sr} Hz: the end is {last:.1} dB, before it {before:.1} dB");
    }
}

/// The residual of `out` against `src` over `range`, relative to `src`, in dB.
fn null_db(out: &[f32], src: &[f32], range: std::ops::Range<usize>) -> f64 {
    let err: f64 = out[range.clone()].iter().zip(&src[range.clone()]).map(|(&y, &x)| f64::from(y - x).powi(2)).sum();
    let energy: f64 = src[range].iter().map(|&x| f64::from(x).powi(2)).sum();
    10.0 * (err / energy).max(1e-30).log10()
}

#[test]
fn the_principal_path_is_back_on_the_source_after_an_edited_component() {
    // Voiced source through an edited note, then an unedited one: within a few periods of it, the
    // output is the source again.
    let sr = 44100.0;
    let n = 2 * 44100;
    let f0 = 190.0;
    let period = sr / f0;
    let tone: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let w = std::f64::consts::TAU * f0 * t;
            let level = 0.6 + 0.3 * (std::f64::consts::TAU * 1.3 * t).sin();
            (level * (0.5 * w.sin() + 0.2 * (2.0 * w).sin() + 0.1 * (3.0 * w + 1.0).sin())) as f32
        })
        .collect();
    let mut src = Channels::zeros(1, n);
    src.channel_mut(0).copy_from_slice(&tone);
    // The edited note is the first 0.6 s.
    let (split_s, len_s) = (0.6, n as f64 / sr);
    let split = (split_s * sr) as usize;
    let pitch_up = (0..grid_points(split_s)).map(|i| if (132..220).contains(&i) { 1.06 } else { 1.0 }).collect();
    let pitch_down_to_the_end = (0..grid_points(split_s)).map(|i| if i >= 176 { 0.9 } else { 1.0 }).collect();
    let slow_then_fast = PointCurve::new(vec![0.0, 0.3, 0.5, split_s], vec![0.0, 0.3, 0.38, split_s]);
    // (what, the edited note's time map and pitch ratio)
    let cases = [
        ("a pitch excursion up", identity(split_s), Some(pitch_up)),
        ("a pitch shift down to the end of the note", identity(split_s), Some(pitch_down_to_the_end)),
        ("a slow-down and catch-up", slow_then_fast, None),
    ];
    for (what, time_map, pitch) in cases {
        let element = |start_time: f64, start: usize, len_s: f64, time_map, pitch| SynthElement {
            start_time,
            start: signed(start),
            count: (len_s * sr).round() as i64,
            time_map,
            periods: vec![period; grid_points(len_s)],
            pitch,
            formant: unity(len_s),
            amplitude: unity(len_s),
            gain: 1.0,
        };
        let rest = len_s - split_s;
        let unedited = element(split_s, split, rest, identity(rest), Some(vec![1.0; grid_points(rest)]));
        let elements = [element(0.0, 0, split_s, time_map, pitch), unedited];
        let p = RenderParams { src_sr: sr, out_sr: sr, t0: 0.0, n_out: n, n_channels: 1 };
        let path = SignalPath::Principal;
        let comps: Vec<Component> = elements.iter().map(|e| e.component(path)).collect();
        let out = render(path, &p, &comps, &SourceSignal::new(&src, 0)).0;
        let before = null_db(out.channel(0), &tone, 2205..(0.29 * sr) as usize);
        assert!(before < -100.0, "{what}: before it, the output is {before:.1} dB from the source");
        let realigned = split + 5 * period as usize;
        let after = null_db(out.channel(0), &tone, realigned..n - 2205);
        assert!(after < -100.0, "{what}: 5 periods into the next note, the output is {after:.1} dB from the source");
    }
}
