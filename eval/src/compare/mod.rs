//! `compare`: every metric of a candidate run against a reference run, and the threshold checks.
//!
//! **Attribution.** When an input's two notes documents differ, their renders are `attributed`:
//! whole-file metrics are reported, not held to the render thresholds. Note-local cases
//! ([`run::Case::is_note_local`]) are also measured over the spans of notes both detections agree
//! on exactly (merged, shrunk by a guard), and those are held to the thresholds. Global tools
//! (key correction, quantizing, leveling, the combined case) depend on every note, so only their
//! detections and outputs are checked.
//!
//! **Null tests** gate only phase-locked cases ([`MatrixCase::is_phase_locked`]); elsewhere the
//! perceptual metrics decide. `identity.input_*` holds the identity render to its input
//! ([`run::InputNull`]), without a reference.

use crate::audio_cmp::{self, Null, RenderCmp};
use crate::check::{Check, CheckId, RenderMetric, Scope, check, sort_checks};
use crate::detect_cmp::{self, ContextCmp, DetectionCmp, Tolerances};
use crate::intent::{self, Analysis, IntentScore};
use crate::notes::{self, Detection};
use crate::pair::{BinaryId, Pair};
use crate::run::{self, InputKind, InputRun, Layout, MatrixCase, NullTest, RunRecord};
use crate::stats::Summary;
use crate::thresholds::{Op, Thresholds};
use crate::truth::{self, TruthScore, TruthSummary};
use notebend_testkit::fsx;
use notebend_testkit::synth::GroundTruth;
use notebend_testkit::wav::{self, Audio};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

/// How the two builds' renders of one case relate, serialized by [`CaseStatus::as_str`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaseStatus {
    /// The same PCM.
    Identical,
    /// Different PCM from the same detection.
    Compared,
    /// Different PCM from different detections (see the module docs).
    Attributed,
    /// The exit codes differ.
    Failed,
    /// Both builds refused the case.
    BothFailed,
}

impl CaseStatus {
    /// The status as report.json names it.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            CaseStatus::Identical => "identical",
            CaseStatus::Compared => "compared",
            CaseStatus::Attributed => "attributed",
            CaseStatus::Failed => "failed",
            CaseStatus::BothFailed => "both_failed",
        }
    }
}

impl Serialize for CaseStatus {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

/// One render case of one input.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct CaseReport {
    /// Case name.
    pub(crate) case: String,
    /// Which kind of case it is.
    #[serde(skip)]
    pub(crate) kind: run::CaseKind,
    /// Exit codes.
    pub(crate) exit: Pair<Option<i32>>,
    /// How the two renders relate.
    pub(crate) status: CaseStatus,
    /// The render thresholds apply (to `metrics`, or to `masked` when present).
    pub(crate) enforced: bool,
    /// Whole-file metrics, when the PCM differs.
    pub(crate) metrics: Option<RenderCmp>,
    /// Metrics over the notes both detections agree on, for attributed note-local cases.
    pub(crate) masked: Option<RenderCmp>,
    /// A problem computing the metrics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    /// The intent check of the reference's output.
    pub(crate) intent_ref: Option<IntentScore>,
    /// The intent check of the candidate's output.
    pub(crate) intent_cand: Option<IntentScore>,
}

/// One input.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct InputReport {
    /// Input id.
    pub(crate) id: String,
    /// Where the input comes from.
    pub(crate) kind: InputKind,
    /// Corpus tags.
    pub(crate) tags: Vec<String>,
    /// Length, seconds (from the reference's detection).
    pub(crate) duration_s: f64,
    /// `notes` exit codes.
    pub(crate) notes_exit: Pair<Option<i32>>,
    /// Why a build's `notes` succeeded without a readable detection.
    pub(crate) notes_error: Pair<Option<String>>,
    /// The notes documents are equal.
    pub(crate) notes_identical: bool,
    /// The `--no-cache` detection printed the cached document.
    pub(crate) cache_consistent: Pair<Option<bool>>,
    /// Identity render in the input's own format vs the input ([`run::InputNull`]), if measured.
    pub(crate) input_null: Pair<Option<NullTest>>,
    /// Detection vs reference.
    pub(crate) detection: Option<DetectionCmp>,
    /// Musical context vs reference.
    pub(crate) context: Option<ContextCmp>,
    /// Per render case.
    pub(crate) renders: Vec<CaseReport>,
    /// Ground-truth scores, for synthetic inputs.
    pub(crate) truth: Option<Pair<TruthScore>>,
    /// Why a synthetic input has no ground truth: the generator no longer produces its file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) truth_unavailable: Option<String>,
}

/// The whole comparison.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Report {
    /// The reference run.
    pub(crate) reference: ReferenceRun,
    /// The candidate's binary.
    pub(crate) candidate: BinaryId,
    /// The thresholds file.
    pub(crate) thresholds_file: String,
    /// The limits used.
    pub(crate) thresholds: Thresholds,
    /// Every check passed.
    pub(crate) pass: bool,
    /// The noise floor of the two-tier verdict (its calibration runs), or `None`.
    pub(crate) noise_floor: Option<String>,
    /// Counts of differences of any size.
    pub(crate) differences: Differences,
    /// The headline: pooled agreement coverage of detection.
    pub(crate) agreement_coverage: f64,
    /// Pooled detection errors.
    pub(crate) pooled: Pooled,
    /// Ground truth, pooled.
    pub(crate) truth: Option<Pair<TruthSummary>>,
    /// Every check, failures first (worst first).
    pub(crate) checks: Vec<Check>,
    /// Per input.
    pub(crate) inputs: Vec<InputReport>,
    /// Wall times, seconds.
    pub(crate) timings: BTreeMap<String, f64>,
}

/// The reference run a report compares with.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ReferenceRun {
    /// The reference binary.
    pub(crate) binary: String,
    /// Its SHA-256.
    pub(crate) sha256: String,
    /// The run's directory (or the golden data's).
    pub(crate) dir: String,
}

/// Counts of anything not bit-identical.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct Differences {
    /// Inputs.
    pub(crate) inputs: usize,
    /// Notes documents that differ.
    pub(crate) notes: usize,
    /// Renders.
    pub(crate) renders: usize,
    /// Renders whose PCM differs.
    pub(crate) renders_differing: usize,
    /// Commands whose exit codes differ.
    pub(crate) exit_mismatches: usize,
    /// Everything that differs: notes documents, renders and exit codes.
    pub(crate) total: usize,
}

/// Detection errors pooled over every input.
#[derive(Clone, Debug, Default, Serialize)]
pub(crate) struct Pooled {
    /// Reference notes.
    pub(crate) notes: usize,
    /// Decision flips.
    pub(crate) flips: usize,
    /// Start errors, ms.
    pub(crate) onset_ms: Summary,
    /// End errors, ms.
    pub(crate) offset_ms: Summary,
    /// Pitch-centre errors, cents.
    pub(crate) pitch_cents: Summary,
    /// Sibilant boundary errors, ms.
    pub(crate) sibilant_ms: Summary,
    /// Anchor errors, ms.
    pub(crate) anchor_ms: Summary,
    /// Inputs whose key differs.
    pub(crate) key_mismatches: usize,
}

/// A notes document without `source` and `audio_sha256`, which name the file, not its detection.
fn detection_part(v: serde_json::Value) -> serde_json::Value {
    notes::strip_keys(v, &["source", "audio_sha256"])
}

/// A build's notes document ([`detection_part`]) and detection: `None` if `notes` failed, an error
/// if it succeeded without a readable detection.
fn read_detection(
    notes: &run::Outcome,
    read: impl FnOnce() -> Result<serde_json::Value, String>,
) -> Result<Option<(serde_json::Value, Detection)>, String> {
    if !notes.succeeded() {
        return Ok(None);
    }
    let v = detection_part(read()?);
    let d = Detection::parse(&v)?;
    Ok(Some((v, d)))
}

/// Analyses, shared by reference and candidate when their outputs are identical.
struct Analyses(BTreeMap<String, Arc<Analysis>>);

impl Analyses {
    fn get(&mut self, key: &str, path: &Path) -> Result<Arc<Analysis>, String> {
        if let Some(a) = self.0.get(key) {
            return Ok(a.clone());
        }
        let a = Arc::new(Analysis::of(&wav::read(path)?));
        self.0.insert(key.to_string(), a.clone());
        Ok(a)
    }
}

/// Merges touching spans, then shrinks each by `guard` seconds at both ends.
fn guarded(spans: &[(f64, f64)], guard: f64) -> Vec<(f64, f64)> {
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for &(a, b) in spans {
        match merged.last_mut() {
            Some(last) if a <= last.1 + 1e-6 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    merged.into_iter().map(|(a, b)| (a + guard, b - guard)).filter(|(a, b)| b > a).collect()
}

/// Spans of reference notes whose candidate partner is exactly equal.
fn exact_spans(r: &Detection, c: &Detection) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut j = 0;
    for a in &r.notes {
        while j < c.notes.len() && c.notes[j].start < a.start {
            j += 1;
        }
        if j < c.notes.len() && c.notes[j] == *a {
            out.push((a.start, a.end));
        }
    }
    out
}

/// Where the reference's outputs come from.
#[derive(Clone, Copy)]
pub(crate) enum RefOutputs<'a> {
    /// A run directory: its notes documents and renders.
    Run(&'a Layout),
    /// The golden data of one input: notes document, render measurements and intent scores.
    Golden(&'a crate::golden::GoldenInput),
}

/// Compares one input of the two runs.
pub(crate) fn compare_input(
    ri: &InputRun,
    ci: &InputRun,
    refs: RefOutputs<'_>,
    cl: &Layout,
    cases: &[run::Case],
    th: &Thresholds,
) -> InputReport {
    let id = &ri.input.id;
    let ref_doc = || match refs {
        RefOutputs::Run(rl) => fsx::read_json(&rl.notes(id)),
        RefOutputs::Golden(g) => g.notes.clone().ok_or_else(|| "no notes document in the golden data".to_string()),
    };
    let read =
        Pair::new(read_detection(&ri.notes, ref_doc), read_detection(&ci.notes, || fsx::read_json(&cl.notes(id))));
    let notes_error = Pair::new(read.reference.as_ref().err().cloned(), read.candidate.as_ref().err().cloned());
    let docs = read.map(|r| r.ok().flatten());
    let notes_identical = ri.notes.exit == ci.notes.exit
        && notes_error == Pair::default()
        && docs.reference.as_ref().map(|d| &d.0) == docs.candidate.as_ref().map(|d| &d.0);
    let det = docs.map(|d| d.map(|(_, d)| d));
    let both = det.reference.as_ref().zip(det.candidate.as_ref());
    let (detection, context) = both.map_or((None, None), |(r, c)| {
        (Some(detect_cmp::compare(r, c, &tolerances(th))), Some(detect_cmp::compare_context(&r.context, &c.context)))
    });
    let truth_gt = (ri.input.kind == InputKind::Synth).then(|| run::synth_truth(&ri.input));
    let truth_unavailable = truth_gt.as_ref().and_then(|t| t.as_ref().err().cloned());
    let truth_gt = truth_gt.and_then(Result::ok);
    let truth = truth_gt.as_ref().zip(both).map(|(t, (r, c))| {
        Pair::new(r, c).map(|d| truth::score(t, d, th.onset_tolerance_ms, th.pitch_tolerance_cents))
    });
    let mask =
        both.filter(|_| !notes_identical).map(|(r, c)| guarded(&exact_spans(r, c), th.attribution_guard_ms / 1000.0));

    let mut an = Analyses(BTreeMap::new());
    let input_analysis =
        if ri.input.is_wav() { an.get(&format!("input:{}", ri.input.sha256), &ri.input.path).ok() } else { None };
    let cmp =
        CaseCmp { ri, ci, refs, cl, th, det: &det, notes_identical, mask, truth: truth_gt.as_ref(), input_analysis };
    let renders = cases.iter().filter_map(|c| cmp.compare(c, &mut an)).collect();
    InputReport {
        id: id.clone(),
        kind: ri.input.kind,
        tags: ri.input.tags.clone(),
        duration_s: det.reference.as_ref().map_or(ri.input.duration_s.unwrap_or(0.0), |d| d.duration),
        notes_exit: Pair::new(ri.notes.exit, ci.notes.exit),
        notes_error,
        notes_identical,
        cache_consistent: Pair::new(ri.cache_consistent, ci.cache_consistent),
        input_null: Pair::new(ri, ci).map(|r| r.input_null.as_ref().map(|n| n.null.clone())),
        detection,
        context,
        renders,
        truth,
        truth_unavailable,
    }
}

/// The [`Analyses`] key of a render: its PCM digest. Without one it cannot be measured.
fn pcm_key(r: &run::RenderOutcome) -> Result<String, String> {
    let sha = r.pcm_sha256.as_deref().ok_or("render --json reported no pcm_sha256")?;
    Ok(format!("pcm:{sha}"))
}

/// What the render cases of one input are compared with.
struct CaseCmp<'a> {
    ri: &'a InputRun,
    ci: &'a InputRun,
    refs: RefOutputs<'a>,
    cl: &'a Layout,
    th: &'a Thresholds,
    /// Both builds' detections.
    det: &'a Pair<Option<Detection>>,
    notes_identical: bool,
    /// The spans of the notes both detections agree on, when they differ.
    mask: Option<Vec<(f64, f64)>>,
    /// Ground truth, for synthetic inputs.
    truth: Option<&'a GroundTruth>,
    input_analysis: Option<Arc<Analysis>>,
}

impl CaseCmp<'_> {
    /// The report of case `c`, if both runs have it.
    fn compare(&self, c: &run::Case, an: &mut Analyses) -> Option<CaseReport> {
        let id = &self.ri.input.id;
        let (rr, cr) = (self.ri.renders.get(&c.name)?, self.ci.renders.get(&c.name)?);
        let exit = Pair::new(rr.outcome.exit, cr.outcome.exit);
        let mut rep = CaseReport {
            case: c.name.clone(),
            kind: c.kind,
            exit,
            status: CaseStatus::BothFailed,
            enforced: false,
            metrics: None,
            masked: None,
            error: None,
            intent_ref: None,
            intent_cand: None,
        };
        if exit.differ() {
            rep.status = CaseStatus::Failed;
            return Some(rep);
        }
        if !rr.outcome.succeeded() {
            return Some(rep);
        }
        let identical =
            rr.pcm_sha256.is_some() && rr.pcm_sha256 == cr.pcm_sha256 && rr.frames == cr.frames && rr.sr == cr.sr;
        let cw = self.cl.render_wav(id, &c.name);
        let ca = pcm_key(cr).and_then(|k| an.get(&k, &cw));
        rep.status = if identical {
            CaseStatus::Identical
        } else if self.notes_identical {
            CaseStatus::Compared
        } else {
            CaseStatus::Attributed
        };
        rep.enforced = !identical && (self.notes_identical || c.is_note_local());
        let mask = self.mask.as_deref().filter(|_| rep.status == CaseStatus::Attributed && rep.enforced);
        match self.refs {
            RefOutputs::Run(rl) => {
                let rw = rl.render_wav(id, &c.name);
                let ra = pcm_key(rr).and_then(|k| an.get(&k, &rw));
                if !identical {
                    let loaded: Result<(Audio, Audio), String> = wav::read(&rw).and_then(|a| Ok((a, wav::read(&cw)?)));
                    match (&loaded, &ra, &ca) {
                        (Ok((a, b)), Ok(ya), Ok(yb)) => {
                            set_metrics(&mut rep, mask, |m| audio_cmp::compare(a, b, &ya.yin, &yb.yin, m));
                        }
                        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => rep.error = Some(e.clone()),
                    }
                }
                if let Ok(out) = &ra {
                    rep.intent_ref = self.intent(c, self.ri, rl, self.det.reference.as_ref(), out, an);
                }
            }
            RefOutputs::Golden(g) => {
                let gr = g.renders.get(&c.name);
                if !identical {
                    let loaded = wav::read(&cw);
                    match (gr, &loaded, &ca) {
                        (Some(gr), Ok(b), Ok(yb)) => {
                            set_metrics(&mut rep, mask, |m| audio_cmp::compare_measured(&gr.measured, b, &yb.yin, m));
                        }
                        (None, _, _) => rep.error = Some(format!("no golden measurements of {id} / {}", c.name)),
                        (_, Err(e), _) | (_, _, Err(e)) => rep.error = Some(e.clone()),
                    }
                }
                rep.intent_ref = gr.and_then(|g| g.intent.clone());
            }
        }
        if let Ok(out) = &ca {
            rep.intent_cand = self.intent(c, self.ci, self.cl, self.det.candidate.as_ref(), out, an);
        }
        Some(rep)
    }

    /// Intent check of `out` (case `c` of `rec`, in `l`, detection `det`), against the build's
    /// identity render, or the input for the identity case.
    fn intent(
        &self,
        c: &run::Case,
        rec: &InputRun,
        l: &Layout,
        det: Option<&Detection>,
        out: &Analysis,
        an: &mut Analyses,
    ) -> Option<IntentScore> {
        let det = det?;
        let identity = MatrixCase::Identity;
        let base = if c.kind == run::CaseKind::Matrix(identity) {
            self.input_analysis.clone()?
        } else {
            let r = rec.renders.get(identity.name()).filter(|r| r.outcome.succeeded())?;
            an.get(&pcm_key(r).ok()?, &l.render_wav(&rec.input.id, identity.name())).ok()?
        };
        Some(intent::score(c.intent(), &base, out, det, self.truth, self.th))
    }
}

/// Sets `rep`'s metrics (or error) from `measure`, and its masked metrics if there is a `mask`.
fn set_metrics(
    rep: &mut CaseReport,
    mask: Option<&[(f64, f64)]>,
    measure: impl Fn(Option<&[(f64, f64)]>) -> Result<RenderCmp, String>,
) {
    match measure(None) {
        Ok(m) => rep.metrics = Some(m),
        Err(e) => rep.error = Some(e),
    }
    if let Some(m) = mask {
        rep.masked = measure(Some(m)).ok();
    }
}

/// A reference run: its record and directory (golden data has no renders).
#[derive(Clone, Copy)]
pub(crate) struct RefRun<'a> {
    /// What ran.
    pub(crate) record: &'a RunRecord,
    /// Where.
    pub(crate) dir: &'a Path,
}

/// A build to compare: its binary, run directory, jobs, and whether its renders are kept.
pub(crate) struct Candidate<'a> {
    /// The binary.
    pub(crate) bin: &'a Path,
    /// Its run directory.
    pub(crate) dir: &'a Path,
    /// Parallel jobs.
    pub(crate) jobs: usize,
    /// Keep renders and detection cache; otherwise each render is deleted once measured.
    pub(crate) keep_wavs: bool,
}

/// Runs `cand` on `inputs` with the cases `cases_of` picks, comparing each input as soon as it is
/// done with the reference's run and outputs (looked up by input id).
pub(crate) fn run_and_compare<'r>(
    cand: &Candidate<'_>,
    inputs: &[run::InputRec],
    cases: &[run::Case],
    cases_of: impl Fn(&InputRun) -> Vec<run::Case> + Sync,
    reference: impl Fn(&str) -> (&'r InputRun, RefOutputs<'r>) + Sync,
    th: &Thresholds,
) -> Result<(RunRecord, Vec<InputReport>), String> {
    fsx::create_dir_all(cand.dir)?;
    let cl = Layout::new(cand.dir);
    let out = run::execute_then(cand.bin, cand.dir, inputs, cases, cand.jobs, cases_of, |ci, cases| {
        let (ri, refs) = reference(&ci.input.id);
        let rep = compare_input(ri, ci, refs, &cl, cases, th);
        if !cand.keep_wavs {
            cl.remove_renders(&ci.input.id, cases);
        }
        rep
    })?;
    if !cand.keep_wavs {
        let _ = std::fs::remove_dir_all(cl.cache());
    }
    Ok(out)
}

/// [`run_and_compare`] with the reference run `refr`'s render matrix and outputs.
pub(crate) fn measure(
    refr: RefRun<'_>,
    cand: &Candidate<'_>,
    inputs: &[run::InputRec],
    th: &Thresholds,
) -> Result<(RunRecord, Vec<InputReport>), String> {
    let rl = Layout::new(refr.dir);
    let cases = &refr.record.cases;
    let reference = |id: &str| (refr.record.input(id).expect("the reference's inputs"), RefOutputs::Run(&rl));
    run_and_compare(cand, inputs, cases, |_| cases.clone(), reference, th)
}

/// The flip tolerances of `th`.
pub(crate) fn tolerances(th: &Thresholds) -> Tolerances {
    Tolerances {
        onset_ms: th.flip_onset_ms,
        offset_ms: th.flip_offset_ms,
        pitch_cents: th.flip_pitch_cents,
        sibilant_ms: th.flip_sibilant_ms,
        anchor_ms: th.flip_anchor_ms,
    }
}

/// Every threshold check of `inputs`, failures first, with pooled detection errors and coverage.
fn checks(inputs: &[InputReport], th: &Thresholds, truth: Option<&Pair<TruthSummary>>) -> (Vec<Check>, Pooled, f64) {
    let mut v = Vec::new();
    let mut pooled = Pooled::default();
    let mut errors = detect_cmp::Errors::default();
    // The metrics of the enforced renders that differ, for the pooled render limits.
    let mut held: Vec<&RenderCmp> = Vec::new();
    let (mut covered, mut total) = (0.0, 0.0);
    for i in inputs {
        let s = &Scope::Input(i.id.clone());
        v.extend(notes_checks(i, s));
        v.extend(input_null_checks(&i.input_null, s, th));
        if let Some(d) = &i.detection {
            v.extend(detection_checks(d, s, th));
            pooled.notes += d.n_ref;
            pooled.flips += d.flips;
            errors.append(&d.errors);
            covered += d.coverage * i.duration_s;
            total += i.duration_s;
        }
        if let Some(c) = &i.context {
            v.extend(context_checks(c, s, th));
            pooled.key_mismatches += usize::from(!c.key_equal);
        }
        for r in &i.renders {
            let scope = Scope::Render { input: i.id.clone(), case: r.case.clone() };
            let (checks, metrics) = render_checks(r, &scope, th);
            v.extend(checks);
            held.extend(metrics);
            v.extend(intent_checks(r, &scope, th));
        }
        if let Some(t) = &i.truth {
            v.push(note_f_drop_check(Pair::new(&t.reference, &t.candidate), s, th));
        }
    }
    pooled.onset_ms = Summary::of(&errors.onset_ms);
    pooled.offset_ms = Summary::of(&errors.offset_ms);
    pooled.pitch_cents = Summary::of(&errors.pitch_cents);
    pooled.sibilant_ms = Summary::of(&errors.sibilant_ms);
    pooled.anchor_ms = Summary::of(&errors.anchor_ms);
    let coverage = if total > 0.0 { covered / total } else { 1.0 };
    v.extend(pooled_detection_checks(&pooled, coverage, th));
    v.extend(pooled_render_checks(&held, th));
    if let Some(t) = truth {
        v.extend(truth_checks(t, th));
    }
    sort_checks(&mut v);
    (v, pooled, coverage)
}

/// 1 when `failed`, else 0: the value of a check that must not fail.
fn indicator(failed: bool) -> f64 {
    f64::from(u8::from(failed))
}

/// Input `i`'s `notes` command: same exit codes, a readable detection, and a cache matching a
/// fresh one.
fn notes_checks(i: &InputReport, s: &Scope) -> Vec<Check> {
    let mut v = vec![check(CheckId::NotesExitCodeMismatch, s, indicator(i.notes_exit.differ()), Op::AtMost, 0.0, "")];
    for (build, e) in [("reference", &i.notes_error.reference), ("candidate", &i.notes_error.candidate)] {
        if let Some(e) = e {
            v.push(check(CheckId::NotesUnreadable, s, 1.0, Op::AtMost, 0.0, format!("{build}: {e}")));
        }
    }
    if let Some(cc) = i.cache_consistent.candidate {
        v.push(check(
            CheckId::NotesCacheInconsistent,
            s,
            indicator(!cc),
            Op::AtMost,
            0.0,
            "candidate: cached vs --no-cache",
        ));
    }
    v
}

/// The detection of one input vs the reference's.
fn detection_checks(d: &DetectionCmp, s: &Scope, th: &Thresholds) -> [Check; 2] {
    let budget = th.flips_per_clip.max((th.flips_per_clip_fraction * d.n_ref as f64).floor());
    let first_flip = d.flip_examples.first().cloned().unwrap_or_default();
    [
        check(CheckId::DetectionFlips, s, d.flips as f64, Op::AtMost, budget, first_flip),
        check(CheckId::DetectionCoverage, s, d.coverage, Op::AtLeast, th.coverage_min_per_clip, ""),
    ]
}

/// The musical context of one input vs the reference's.
fn context_checks(c: &ContextCmp, s: &Scope, th: &Thresholds) -> Vec<Check> {
    let mut v = vec![
        check(CheckId::ContextPresenceMismatch, s, indicator(!c.tempo_presence_equal), Op::AtMost, 0.0, ""),
        check(CheckId::ContextTuningCents, s, c.tuning_cents, Op::AtMost, th.tuning_cents_max, ""),
    ];
    if let Some(r) = c.bpm_ratio {
        v.push(check(
            CheckId::ContextBpmRatioDeviation,
            s,
            (r - 1.0).abs(),
            Op::AtMost,
            th.bpm_ratio_max_deviation,
            "",
        ));
    }
    if c.beat_ms.n > 0 {
        v.push(check(CheckId::ContextBeatMsP95, s, c.beat_ms.p95, Op::AtMost, th.beat_ms_p95, ""));
    }
    let keys = format!("{} → {}", c.key_ref.as_deref().unwrap_or("-"), c.key_cand.as_deref().unwrap_or("-"));
    v.push(check(CheckId::ContextKeyMismatch, s, indicator(!c.key_equal), Op::AtMost, 0.0, keys));
    v
}

/// One render vs the reference's, and its metrics held to the thresholds (masked if attributed).
fn render_checks<'a>(r: &'a CaseReport, scope: &Scope, th: &Thresholds) -> (Vec<Check>, Option<&'a RenderCmp>) {
    let mut v = vec![check(
        CheckId::RenderExitCodeMismatch,
        scope,
        indicator(r.status == CaseStatus::Failed),
        Op::AtMost,
        0.0,
        "",
    )];
    if let Some(err) = &r.error {
        v.push(check(CheckId::RenderUnmeasurable, scope, 1.0, Op::AtMost, 0.0, err.clone()));
    }
    let held = match (&r.masked, &r.metrics) {
        _ if !r.enforced => None,
        (Some(m), _) => Some((m, format!("over the {:.0} % of the file whose notes agree", 100.0 * m.covered))),
        (None, Some(m)) if r.status == CaseStatus::Compared => Some((m, String::new())),
        _ => None,
    };
    if let Some((m, note)) = &held {
        let n = note.as_str();
        let phase_locked = r.kind.matrix().is_some_and(MatrixCase::is_phase_locked);
        // Not measurable against golden data, which holds no samples.
        if let Some(null) = m.null.filter(|_| phase_locked) {
            v.push(check(CheckId::Render(RenderMetric::NullDb), scope, null.db, Op::AtMost, th.null_db_max, n));
            let at = format!("at {:.2} s", null.window_at_s);
            v.push(check(
                CheckId::Render(RenderMetric::NullWindowDb),
                scope,
                null.window_db,
                Op::AtMost,
                th.null_window_db_max,
                at,
            ));
        }
        v.extend([
            check(CheckId::Render(RenderMetric::LsdDbMean), scope, m.lsd_db_mean, Op::AtMost, th.lsd_db_mean_max, n),
            check(CheckId::Render(RenderMetric::LsdDbP95), scope, m.lsd_db_p95, Op::AtMost, th.lsd_db_p95_max, n),
            check(CheckId::Render(RenderMetric::F0CentsP50), scope, m.f0_cents.p50, Op::AtMost, th.f0_cents_p50_max, n),
            check(CheckId::Render(RenderMetric::F0CentsP95), scope, m.f0_cents.p95, Op::AtMost, th.f0_cents_p95_max, n),
            check(
                CheckId::Render(RenderMetric::F0VoicingMismatch),
                scope,
                m.f0_voicing_mismatch,
                Op::AtMost,
                th.f0_voicing_mismatch_max,
                n,
            ),
            check(
                CheckId::Render(RenderMetric::LoudnessLu),
                scope,
                m.loudness_diff_lu,
                Op::AtMost,
                th.loudness_lu_max,
                n,
            ),
        ]);
    }
    if let Some(m) = r.metrics.as_ref().filter(|_| r.enforced) {
        let frames = m.length_diff_frames.unsigned_abs() as f64;
        v.push(check(CheckId::Render(RenderMetric::LengthFrames), scope, frames, Op::AtMost, th.length_frames_max, ""));
    }
    (v, held.map(|(m, _)| m))
}

/// The identity render vs its input ([`run::InputNull`]), held to the null and length limits. No
/// reference needed; hard under the noise floor too. The reference's value is only reported.
fn input_null_checks(n: &Pair<Option<NullTest>>, s: &Scope, th: &Thresholds) -> Vec<Check> {
    fn db(x: f64) -> String {
        if x <= crate::stats::SILENCE_DB { "-inf dB".to_string() } else { format!("{x:.1} dB") }
    }
    let Some(cand) = &n.candidate else { return Vec::new() };
    let reference = |f: fn(&Null) -> String| match &n.reference {
        Some(Ok(r)) => format!("reference {}", f(r)),
        Some(Err(_)) => "reference unmeasurable".to_string(),
        None => "reference n/a".to_string(),
    };
    match cand {
        Ok(c) => vec![
            check(CheckId::IdentityInputNullDb, s, c.db, Op::AtMost, th.null_db_max, reference(|r| db(r.db))),
            check(
                CheckId::IdentityInputNullWindowDb,
                s,
                c.window_db,
                Op::AtMost,
                th.null_window_db_max,
                format!(
                    "at {:.2} s; {}",
                    c.window_at_s,
                    reference(|r| format!("{} at {:.2} s", db(r.window_db), r.window_at_s))
                ),
            ),
            check(
                CheckId::IdentityInputLengthFrames,
                s,
                c.length_diff_frames.unsigned_abs() as f64,
                Op::AtMost,
                th.length_frames_max,
                reference(|r| format!("{} frames", r.length_diff_frames)),
            ),
        ],
        Err(e) => vec![check(CheckId::IdentityInputUnmeasurable, s, 1.0, Op::AtMost, 0.0, e.clone())],
    }
}

/// Whether one build's identity render against its input, `n`, passes [`input_null_checks`].
pub(crate) fn input_null_passes(n: &NullTest, th: &Thresholds) -> bool {
    input_null_checks(&Pair::new(None, Some(n.clone())), &Scope::Pooled, th).iter().all(|c| c.pass)
}

/// The intent check of one render: each metric within its limit, or no worse than the reference's.
fn intent_checks(r: &CaseReport, scope: &Scope, th: &Thresholds) -> Vec<Check> {
    let Some(case) = r.kind.matrix() else { return Vec::new() };
    let Some(ci) = r.intent_cand.as_ref().and_then(IntentScore::applied) else { return Vec::new() };
    let reference = r.intent_ref.as_ref().and_then(IntentScore::applied);
    ci.metrics
        .iter()
        .map(|m| {
            let reference = reference.and_then(|x| x.metric(m.name));
            let note = match reference {
                Some(x) => format!("reference {x:.3}"),
                None => "reference n/a".into(),
            };
            let id = CheckId::Intent { case, metric: m.name };
            let mut c = check(id, scope, m.value, m.op, m.limit, note);
            if !c.pass && m.pass_relative(reference, th.worse_than_reference_eps) {
                c.pass = true;
                c.severity = 0.0;
                c.note += " (no worse than the reference)";
            }
            c
        })
        .collect()
}

/// The detection errors and decisions pooled over every input.
fn pooled_detection_checks(pooled: &Pooled, coverage: f64, th: &Thresholds) -> Vec<Check> {
    let p = &Scope::Pooled;
    let flips = format!("{} flips in {} notes", pooled.flips, pooled.notes);
    vec![
        check(CheckId::DetectionOnsetMsP50, p, pooled.onset_ms.p50, Op::AtMost, th.onset_ms_p50, ""),
        check(CheckId::DetectionOnsetMsP95, p, pooled.onset_ms.p95, Op::AtMost, th.onset_ms_p95, ""),
        check(CheckId::DetectionOffsetMsP95, p, pooled.offset_ms.p95, Op::AtMost, th.offset_ms_p95, ""),
        check(CheckId::DetectionPitchCentsP50, p, pooled.pitch_cents.p50, Op::AtMost, th.pitch_cents_p50, ""),
        check(CheckId::DetectionPitchCentsP95, p, pooled.pitch_cents.p95, Op::AtMost, th.pitch_cents_p95, ""),
        check(CheckId::DetectionCoverage, p, coverage, Op::AtLeast, th.coverage_min_pooled, "the headline"),
        check(
            CheckId::DetectionFlipsFraction,
            p,
            pooled.flips as f64 / pooled.notes.max(1) as f64,
            Op::AtMost,
            th.flips_total_fraction,
            flips,
        ),
        check(CheckId::ContextKeyMismatches, p, pooled.key_mismatches as f64, Op::AtMost, th.key_mismatches_max, ""),
    ]
}

/// Percentiles over the metrics of the held renders (`held`).
fn pooled_render_checks(held: &[&RenderCmp], th: &Thresholds) -> Vec<Check> {
    use RenderMetric::*;
    type Metric = fn(&RenderCmp) -> f64;
    if held.is_empty() {
        return Vec::new();
    }
    let limits: [(RenderMetric, Metric, u8, f64); 7] = [
        (LsdDbMean, |m| m.lsd_db_mean, 50, th.lsd_db_mean_pooled_p50),
        (LsdDbMean, |m| m.lsd_db_mean, 95, th.lsd_db_mean_pooled_p95),
        (LsdDbP95, |m| m.lsd_db_p95, 50, th.lsd_db_p95_pooled_p50),
        (F0CentsP50, |m| m.f0_cents.p50, 50, th.f0_cents_p50_pooled_p50),
        (F0CentsP95, |m| m.f0_cents.p95, 50, th.f0_cents_p95_pooled_p50),
        (F0CentsP95, |m| m.f0_cents.p95, 95, th.f0_cents_p95_pooled_p95),
        (F0VoicingMismatch, |m| m.f0_voicing_mismatch, 95, th.f0_voicing_mismatch_pooled_p95),
    ];
    let note = format!("over {} enforced renders that differ", held.len());
    limits
        .into_iter()
        .map(|(name, metric, q, limit)| {
            let values: Vec<f64> = held.iter().map(|m| metric(m)).collect();
            let value = crate::stats::percentile(&values, f64::from(q)).unwrap_or(0.0);
            check(CheckId::RenderPooled(name, q), &Scope::Pooled, value, Op::AtMost, limit, note.clone())
        })
        .collect()
}

/// The candidate's note F-measure on one synthetic input against the reference's.
pub(crate) fn note_f_drop_check(t: Pair<&TruthScore>, s: &Scope, th: &Thresholds) -> Check {
    check(
        CheckId::TruthNoteFDrop,
        s,
        t.reference.f_measure - t.candidate.f_measure,
        Op::AtMost,
        th.note_f_drop_max_per_scenario,
        format!("reference F {:.3}", t.reference.f_measure),
    )
}

/// The candidate's ground-truth scores, pooled, against the reference's.
pub(crate) fn truth_checks(t: &Pair<TruthSummary>, th: &Thresholds) -> [Check; 4] {
    let (r, c, p) = (&t.reference, &t.candidate, &Scope::Pooled);
    [
        check(
            CheckId::TruthMeanNoteFDrop,
            p,
            r.mean_f_measure - c.mean_f_measure,
            Op::AtMost,
            th.note_f_drop_max,
            format!("reference {:.3}", r.mean_f_measure),
        ),
        check(
            CheckId::TruthPitchP95Increase,
            p,
            c.pitch_cents.p95 - r.pitch_cents.p95,
            Op::AtMost,
            th.pitch_p95_increase_max,
            format!("reference {:.2} ct", r.pitch_cents.p95),
        ),
        check(
            CheckId::TruthSibilantIouDrop,
            p,
            r.mean_sibilant_iou - c.mean_sibilant_iou,
            Op::AtMost,
            th.sibilant_iou_drop_max,
            format!("reference {:.3}", r.mean_sibilant_iou),
        ),
        check(
            CheckId::TruthTuningErrorIncrease,
            p,
            c.mean_tuning_error_cents - r.mean_tuning_error_cents,
            Op::AtMost,
            th.tuning_increase_max,
            format!("reference {:.2} ct", r.mean_tuning_error_cents),
        ),
    ]
}

/// The report of `inputs`, each compared by [`compare_input`].
pub(crate) fn report(
    refr: RefRun<'_>,
    cand: &RunRecord,
    inputs: Vec<InputReport>,
    th: &Thresholds,
    thresholds_file: &Path,
) -> Report {
    let mut d = Differences { inputs: inputs.len(), ..Differences::default() };
    for i in &inputs {
        d.notes += usize::from(!i.notes_identical);
        d.exit_mismatches += usize::from(i.notes_exit.differ());
        for r in &i.renders {
            d.renders += 1;
            d.renders_differing += usize::from(matches!(r.status, CaseStatus::Compared | CaseStatus::Attributed));
            d.exit_mismatches += usize::from(r.status == CaseStatus::Failed);
        }
    }
    d.total = d.notes + d.renders_differing + d.exit_mismatches;
    let truth = {
        let t: Vec<&Pair<TruthScore>> = inputs.iter().filter_map(|i| i.truth.as_ref()).collect();
        (!t.is_empty()).then(|| {
            Pair::new(
                truth::summarize(t.iter().map(|x| &x.reference)),
                truth::summarize(t.iter().map(|x| &x.candidate)),
            )
        })
    };
    let (checks, pooled, coverage) = checks(&inputs, th, truth.as_ref());
    Report {
        reference: ReferenceRun {
            binary: refr.record.binary.display().to_string(),
            sha256: refr.record.binary_sha256.clone(),
            dir: refr.dir.display().to_string(),
        },
        candidate: BinaryId { path: cand.binary.display().to_string(), sha256: cand.binary_sha256.clone() },
        thresholds_file: thresholds_file.display().to_string(),
        thresholds: th.clone(),
        pass: checks.iter().all(|c| c.pass),
        noise_floor: None,
        differences: d,
        agreement_coverage: coverage,
        pooled,
        truth,
        checks,
        inputs,
        timings: BTreeMap::new(),
    }
}

/// Reports built by hand, for tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    /// An input of the corpus with identical notes and no renders.
    pub(crate) fn input(id: &str) -> InputReport {
        InputReport {
            id: id.into(),
            kind: InputKind::Corpus,
            tags: Vec::new(),
            duration_s: 1.0,
            notes_exit: Pair::new(Some(0), Some(0)),
            notes_error: Pair::default(),
            notes_identical: true,
            cache_consistent: Pair::new(None, None),
            input_null: Pair::new(None, None),
            detection: None,
            context: None,
            renders: Vec::new(),
            truth: None,
            truth_unavailable: None,
        }
    }

    /// A render of `case` whose PCM differs from the reference's, with `metrics`.
    pub(crate) fn render(case: MatrixCase, metrics: RenderCmp) -> CaseReport {
        CaseReport {
            case: case.name().into(),
            kind: run::CaseKind::Matrix(case),
            exit: Pair::new(Some(0), Some(0)),
            status: CaseStatus::Compared,
            enforced: true,
            metrics: Some(metrics),
            masked: None,
            error: None,
            intent_ref: None,
            intent_cand: None,
        }
    }

    /// The report of `inputs` against an unrecorded reference, with the committed thresholds.
    pub(crate) fn report(inputs: Vec<InputReport>) -> Report {
        let th = Thresholds::committed().unwrap();
        let rec = RunRecord {
            schema_version: run::RUN_SCHEMA_VERSION,
            binary: "reference".into(),
            binary_sha256: "0".repeat(64),
            version: String::new(),
            cases: Vec::new(),
            inputs: Vec::new(),
            wall_s: 0.0,
            jobs: 1,
        };
        let refr = RefRun { record: &rec, dir: Path::new("reference") };
        super::report(refr, &rec, inputs, &th, Path::new("thresholds.toml"))
    }
}

#[cfg(test)]
mod tests;
