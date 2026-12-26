//! Stage tests per input: detection stages compose to `analysis::detect`, and each render case
//! renders the same through the stages, the queues and the library.

use super::tempo::check_tempo_map;
use crate::analysis::engine::{EngineResult, SepFlags, Separation};
use crate::analysis::{Detection, Note};
use crate::cli::{case_request, timeline_file};
use crate::musical::MusicalContext;
use crate::render::channels::Channels;
use crate::render::control::BuiltElement;
use crate::render::curves::ControlCurves;
use crate::render::kernel::{self, Component, RenderParams, SourceSignal};
use crate::render::model::RenderModel;
use crate::render::scheduling::{Job, JobKind};
use crate::render::settings::{Edits, MacroSettings, TempoSpec};
use crate::render::{EXPORT_RATE, control, curves, model, scheduling, tools};
use crate::testutil::pipeline;
use crate::util::index::signed;
use notebend_testkit::cases::{self, Input, cases_of, input};

/// The flag bits a separation may carry.
const KNOWN_FLAGS: u8 = SepFlags::ANY_ONSET.union(SepFlags::PITCH_CHANGE).union(SepFlags::SIBILANT).bits();

fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn samples_finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn check_separations(name: &str, seps: &[Separation], duration: f64) {
    for (k, s) in seps.iter().enumerate() {
        let bits = s.flags.bits();
        assert!(bits != 0 && bits & !KNOWN_FLAGS == 0, "{name}: separation {k} has flags {bits:#x}");
        let pitch_change = s.flags.intersects(SepFlags::PITCH_CHANGE);
        assert!(
            !pitch_change || s.flags.is_pitch_change(),
            "{name}: separation {k} is a pitch change with other evidence ({bits:#x})"
        );
        for t in [s.attack_time, s.start_time] {
            assert!(t.is_finite() && (-0.1..=duration + 0.1).contains(&t), "{name}: separation {k} at {t} s");
        }
        assert!(s.strength.is_finite() && s.energy.is_finite(), "{name}: separation {k} features");
    }
    assert!(seps.windows(2).all(|w| w[0].attack_time <= w[1].attack_time), "{name}: separations by attack time");
}

fn check_engine(name: &str, e: &EngineResult, det: &Detection) {
    let a = &det.audio;
    assert_eq!((e.sr, e.n_samples), (f64::from(a.sr), a.frames()), "{name}: engine geometry");
    let c = &e.curves;
    let grid = c.period.len();
    let want = e.n_samples as f64 / e.sr * crate::dsp::GRID_RATE;
    assert!((grid as f64 - want).abs() <= 2.0, "{name}: {grid} grid points for {want:.1}");
    let lens = [c.quality.len(), c.stable.len(), c.envelope.len(), c.energy.len(), c.active.len(), e.cents.len()];
    assert!(lens.iter().all(|&n| n == grid), "{name}: grid curve lengths {lens:?} vs {grid}");
    let slices = e.slice_cents.len();
    assert!(slices > 0 && e.slice_quality.len() == slices && e.slice_envelope.len() == slices, "{name}: slice curves");
    for (what, v) in [("period", &c.period), ("quality", &c.quality), ("envelope", &c.envelope), ("energy", &c.energy)]
    {
        assert!(all_finite(v), "{name}: {what} not finite");
    }
    assert!(c.period.iter().all(|&p| p > 0.0), "{name}: periods are positive");
    for (k, (&cents, &p)) in e.cents.iter().zip(&c.period).enumerate() {
        let want = 1200.0 * (e.sr / p / (440.0 * 2f64.powf(-69.0 / 12.0))).log2();
        assert!((cents - want).abs() < 0.01, "{name}: cents at {k}: {cents} vs {want}");
    }
    assert!(c.envelope.iter().chain(&c.energy).all(|&v| v >= 0.0), "{name}: levels are non-negative");
    assert!(c.quality.iter().all(|&q| q >= 0.0), "{name}: quality is non-negative");
    check_separations(name, &e.separations, e.n_samples as f64 / e.sr);
}

/// Notes tile the audio in order, with offsets inside each note and no pitch on a silence.
fn check_notes(name: &str, notes: &[Note], n_samples: usize) {
    assert!(!notes.is_empty(), "{name}: no notes");
    assert_eq!(notes[0].start, 0, "{name}: the first note starts the audio");
    assert_eq!(notes.last().unwrap().end(), signed(n_samples), "{name}: the last note ends the audio");
    for (k, w) in notes.windows(2).enumerate() {
        assert_eq!(w[0].end(), w[1].start, "{name}: note {k} ends where note {} starts", k + 1);
    }
    for (k, n) in notes.iter().enumerate() {
        assert!(n.len > 0, "{name}: note {k} is empty");
        let pitched = n.pitch_center.is_some() || n.quick_pitch_center.is_some();
        assert!(!(n.silent && pitched), "{name}: note {k} is a silence with a pitch");
        for p in [n.pitch_center, n.quick_pitch_center].into_iter().flatten() {
            assert!(p.is_finite() && (0.0..15000.0).contains(&p), "{name}: note {k} pitch {p}");
        }
        for (what, off) in [("anchor", n.anchor), ("release", n.release), ("pitch relevance", n.pitch_onset)] {
            assert!((0..=n.len).contains(&off), "{name}: note {k} {what} {off} of {}", n.len);
        }
    }
}

fn check_analysis(name: &str, det: &Detection) {
    use crate::analysis::{engine, notes, post};
    let a = &det.audio;
    assert_eq!((a.mono.len(), a.samples.len()), (a.frames(), a.frames() * a.n_channels), "{name}: audio shape");
    assert!(a.samples.iter().chain(&a.mono).all(|v| v.is_finite() && v.abs() <= 1.0), "{name}: decoded samples");
    let e = engine::analyze(&a.mono, f64::from(a.sr)).unwrap();
    let c = notes::make_notes(&e).unwrap();
    let e_bytes = bincode::serialize(&e).unwrap();
    let c_bytes = bincode::serialize(&c).unwrap();
    let d = post::refine(&c, a, &e).unwrap();
    assert_eq!(bincode::serialize(&e).unwrap(), e_bytes, "{name}: refine modified the engine result");
    assert_eq!(bincode::serialize(&c).unwrap(), c_bytes, "{name}: refine modified its input notes");
    assert!(
        bincode::serialize(&d).unwrap() == bincode::serialize(&det.notes).unwrap(),
        "{name}: the note stages differ from analysis::detect"
    );
    assert!(bincode::serialize(&e).unwrap() == bincode::serialize(&det.engine).unwrap(), "{name}: engine stage");
    check_engine(name, &e, det);
    check_notes(name, &d, e.n_samples);
}

/// Each slice belongs to at most one note, and each note's slices ascend.
fn check_slices(name: &str, what: &str, slices: &[Vec<usize>], n_notes: usize, n_slices: usize) {
    assert_eq!(slices.len(), n_notes, "{name}: {what} per note");
    let mut owner = vec![false; n_slices];
    for s in slices {
        assert!(s.windows(2).all(|w| w[0] < w[1]), "{name}: {what} ascend");
        for &i in s {
            assert!(i < n_slices && !owner[i], "{name}: {what}: slice {i} owned twice or out of range");
            owner[i] = true;
        }
    }
}

fn check_musical(inp: &Input, det: &Detection, ctx: &MusicalContext) {
    use crate::analysis::slices::{owner_rule_slices, slices_per_note};
    use crate::analysis::vibrato::horizontality;
    use crate::musical::{key, tempo, tuning};
    let name = &inp.name;
    let (notes, engine) = (&det.notes, &det.engine);
    let n_slices = engine.slice_cents.len();
    let tuning_anchor = tuning::detect_tuning(notes, engine);
    assert_eq!(tuning_anchor.to_bits(), ctx.tuning_anchor.to_bits(), "{name}: tuning anchor");
    let t = tempo::detect_tempo(notes, engine).unwrap();
    assert_eq!(t, tempo::detect_tempo(notes, engine).unwrap(), "{name}: tempo not deterministic");
    assert_eq!(t, ctx.tempo, "{name}: tempo");
    if let Some(t) = &t {
        check_tempo_map(name, t);
    }
    let k = key::detect_key(notes, engine, t.as_ref(), tuning_anchor).unwrap();
    assert_eq!(k, ctx.key, "{name}: key");
    assert!(tuning_anchor.is_finite(), "{name}: tuning anchor");

    let hop = signed(crate::dsp::hops::slice_hop(engine.sr));
    let mut starts: Vec<i64> = notes.iter().map(|n| n.start).collect();
    starts.sort_unstable();
    let owned = owner_rule_slices(&starts, n_slices, hop);
    check_slices(name, "owner rule slices", &owned, notes.len(), n_slices);
    check_slices(name, "note slices", &slices_per_note(notes, n_slices, engine.sr, hop), notes.len(), n_slices);

    let (pwv, hor) = horizontality(&engine.slice_cents, hop as f64 / engine.sr);
    assert_eq!((pwv.len(), hor.len()), (n_slices, n_slices), "{name}: horizontality per slice");
    assert!(hor.iter().all(|h| (0.0..=1.0).contains(h)), "{name}: horizontality in [0, 1]");

    if let Some(path) = &inp.given_timeline {
        let map = timeline_file(path);
        check_tempo_map(name, &map);
        key::detect_key(notes, engine, Some(&map), tuning_anchor).unwrap();
    }
}

/// Every job's queue rendered on its own and summed (in job order), interleaved.
fn summed_queues(m: &RenderModel, elements: &[BuiltElement], curves: &[ControlCurves], jobs: &[Job]) -> Vec<f32> {
    let n_out = kernel::export_len(elements, f64::from(EXPORT_RATE)).unwrap();
    let p = RenderParams { src_sr: m.sr, out_sr: f64::from(EXPORT_RATE), t0: 0.0, n_out, n_channels: m.n_channels() };
    let mut outs = Channels::zeros(m.n_channels(), n_out);
    for job in jobs {
        let comps: Vec<Component> =
            job.elements.iter().map(|&k| kernel::component(&elements[k], &curves[k], job.kind.path())).collect();
        let signal = match job.kind {
            JobKind::Sibilant { signal } => SourceSignal::new(&m.sibilants[signal].channels, m.sibilants[signal].start),
            JobKind::Principal => SourceSignal::new(&m.principal, 0),
        };
        let n = kernel::render_queue(job.kind.path(), &p, &comps, &signal, &mut outs);
        assert!(n <= n_out);
    }
    let nch = outs.n_channels();
    let mut y = vec![0.0f32; n_out * nch];
    for (c, ch) in outs.iter().enumerate() {
        for (j, &v) in ch.iter().enumerate() {
            y[j * nch + c] = v;
        }
    }
    y
}

fn check_model(name: &str, det: &Detection, m: &RenderModel) {
    let a = &det.audio;
    assert_eq!(m.sr, f64::from(a.sr), "{name}: model rate");
    assert_eq!(m.elements.len(), det.notes.len(), "{name}: one element per note");
    assert_eq!(m.n_channels(), a.n_channels, "{name}: model channels");
    assert!(m.principal.iter().all(|c| c.len() == a.frames() && samples_finite(c)), "{name}: principal signal");
    assert!(m.elements.windows(2).all(|w| w[0].start <= w[1].start), "{name}: elements by start");
    for (k, s) in m.sibilants.iter().enumerate() {
        assert!(!s.elements.is_empty() && s.elements.windows(2).all(|w| w[0] < w[1]), "{name}: sibilant run {k}");
        assert!(s.elements.iter().all(|&e| e < m.elements.len() && m.elements[e].sibilants_kept), "{name}: run {k}");
        assert!(s.channels.iter().all(samples_finite), "{name}: sibilant signal {k}");
        let end = s.start + signed(s.channels.frames());
        assert!(s.start >= 0 && end <= signed(a.frames()), "{name}: sibilant signal {k} inside the audio");
    }
}

/// One render case of an input: the detection and the edits and macros the case asks for.
struct RenderCase<'a> {
    what: String,
    det: &'a Detection,
    ctx: &'a MusicalContext,
    edits: Edits,
    macros: MacroSettings,
}

impl RenderCase<'_> {
    /// The elements of `m` with the case's edits, placed by the macro tools when it uses them.
    fn elements<'m>(&self, m: &'m RenderModel) -> Vec<BuiltElement<'m>> {
        let what = &self.what;
        let note_edits = control::expand_edits(&self.edits, m.elements.len());
        assert_eq!(note_edits.len(), m.elements.len(), "{what}: one edit per element");
        if !self.macros.tools.uses_tools() {
            return control::build_elements(m, &note_edits, None);
        }
        let resolved = tools::resolve::resolve(&self.macros, self.det, Some(self.ctx)).unwrap();
        assert!(resolved.tuning_anchor.is_finite(), "{what}: tuning anchor");
        if let Some(TempoSpec::Map(t)) = &resolved.tempo {
            check_tempo_map(what, t);
        }
        let plan = tools::plan(m, &note_edits, &resolved).unwrap();
        assert_eq!((plan.edits.len(), plan.placements.len()), (m.elements.len(), m.elements.len()), "{what}: plan");
        for p in &plan.placements {
            assert!(p.start_time.is_finite() && p.duration > 0.0, "{what}: placement {p:?}");
        }
        control::build_elements(m, &plan.edits, Some(plan.placements))
    }

    /// The jobs' output is finite and sounding, their queues summed, and what `render::render`
    /// gives.
    fn check_output(&self, m: &RenderModel, elements: &[BuiltElement], curves: &[ControlCurves], jobs: &[Job]) {
        let what = &self.what;
        let y = kernel::render_jobs(m, elements, curves, jobs, f64::from(EXPORT_RATE)).unwrap();
        let n_out = kernel::export_len(elements, f64::from(EXPORT_RATE)).unwrap();
        assert_eq!(y.len(), n_out * m.n_channels(), "{what}: output length");
        assert!(samples_finite(&y) && y.iter().any(|&v| v != 0.0), "{what}: output samples");
        assert!(y == summed_queues(m, elements, curves, jobs), "{what}: the jobs differ from their queues summed");
        let lib = crate::render::render(self.det, &self.edits, &self.macros, Some(self.ctx), EXPORT_RATE).unwrap();
        assert_eq!((lib.sr(), lib.n_channels()), (EXPORT_RATE, m.n_channels()), "{what}: library output format");
        assert!(lib.samples() == y, "{what}: the stages differ from render::render");
    }
}

/// Jobs in order, each element in one principal job and in one job of each sibilant run it is in.
fn check_jobs(what: &str, m: &RenderModel, jobs: &[Job], n_elements: usize) {
    let key = |j: &Job| (j.first(), j.kind.path());
    assert!(jobs.windows(2).all(|w| key(&w[0]) <= key(&w[1])), "{what}: job order");
    let scheduled = |kind: JobKind| {
        let mut ids: Vec<usize> = jobs.iter().filter(|j| j.kind == kind).flat_map(|j| j.elements.clone()).collect();
        ids.sort_unstable();
        ids
    };
    let all: Vec<usize> = (0..n_elements).collect();
    assert_eq!(scheduled(JobKind::Principal), all, "{what}: each element in one principal job");
    for (signal, run) in m.sibilants.iter().enumerate() {
        let queued = scheduled(JobKind::Sibilant { signal });
        assert_eq!(queued, run.elements, "{what}: each element of sibilant run {signal} in one of its jobs");
    }
}

fn check_render(name: &str, det: &Detection, ctx: &MusicalContext) {
    let m = model::prepare(&det.audio, &det.notes, &det.engine).unwrap();
    check_model(name, det, &m);
    for c in cases_of(name) {
        let (edits, macros) = case_request(c, det.notes.len());
        let case = RenderCase { what: format!("{name}/{}", c.case), det, ctx, edits, macros };
        let elements = case.elements(&m);
        assert_eq!(elements.len(), m.elements.len(), "{}: one built element per model element", case.what);
        let curves = curves::control_curves(&elements, &curves::Shaping::default());
        let jobs = scheduling::jobs(&m, &elements);
        check_jobs(&case.what, &m, &jobs, elements.len());
        case.check_output(&m, &elements, &curves, &jobs);
    }
}

fn check_input(name: &str) {
    let inp = input(name);
    let (det, ctx) = pipeline(name);
    check_analysis(name, det);
    check_musical(inp, det, ctx);
    check_render(name, det, ctx);
}

notebend_testkit::input_tests!(
    check_input;
    fast: arabella_input, tone_a3_220hz_input;
    slow: girl_humming_input, man_nonsense_input, miguel_input, squeeky_alien_input, tone_a2_110hz_input,
);

#[test]
fn every_input_and_case_is_covered() {
    let m = cases::manifest();
    let away = m.absent.iter().filter(|i| TESTED_INPUTS.contains(&i.name.as_str()));
    let mut names: Vec<&str> = m.inputs.iter().chain(away).map(|i| i.name.as_str()).collect();
    names.sort_unstable();
    let mut tested = TESTED_INPUTS.to_vec();
    tested.sort_unstable();
    assert_eq!(names, tested, "inputs of cases.json vs the stage tests");
    // No case edits a note past the first thousand.
    for c in &m.renders {
        case_request(c, 1000);
    }
}
