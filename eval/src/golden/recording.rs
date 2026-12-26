//! Recording the golden data ([`record`]).

use super::{
    CASE_PREFIX, GoldenRecord, MAX_MEASURED_S, RecordedInput, RenderRec, SCHEMA_VERSION, TESTDATA, default_reference,
    measures, resolved,
};
use crate::audio_cmp;
use crate::file_name;
use crate::intent::{self, Analysis};
use crate::notes::{Detection, strip_keys};
use crate::run::{self, Case, CaseKind, InputRec, InputRun, Layout, MatrixCase, Outcome, RenderOutcome, RunRecord};
use crate::thresholds::Thresholds;
use notebend_testkit::{fsx, wav};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Runs `bin` on the test inputs into `dir` as `notebend-eval reference` does; inputs over
/// [`MAX_MEASURED_S`] are not rendered.
fn reference_run(bin: &Path, dir: &Path, inputs: &[InputRec], jobs: usize) -> Result<RunRecord, String> {
    let l = Layout::new(dir);
    let matrix = run::matrix();
    let measured = |r: &InputRun| {
        let duration = match r.input.duration_s {
            Some(d) => Some(d),
            None if r.notes.succeeded() => {
                fsx::read_json::<serde_json::Value>(&l.notes(&r.input.id)).ok().and_then(|v| v["duration_s"].as_f64())
            }
            None => None,
        };
        duration.is_some_and(|d| d <= MAX_MEASURED_S)
    };
    let cases_of = |r: &InputRun| if measured(r) { matrix.clone() } else { Vec::new() };
    Ok(run::execute_then(bin, dir, inputs, &matrix, jobs, cases_of, |_, _| ())?.0)
}

/// The `cases.json` render cases of input `name`, as golden cases (paths relative to [`TESTDATA`]).
fn manifest_cases(name: &str) -> Vec<Case> {
    let td = notebend_testkit::testdata();
    let rel = |p: &Path| format!("{TESTDATA}/{}", p.strip_prefix(&td).unwrap_or(p).display()).replace('\\', "/");
    notebend_testkit::cases::cases_of(name)
        .into_iter()
        .map(|c| {
            let mut args = Vec::new();
            if let Some(e) = &c.edits {
                args.extend(["--edits".to_string(), rel(e)]);
            }
            if c.given_timeline {
                let t = notebend_testkit::cases::input(name).given_timeline.as_ref().expect("a timeline");
                args.extend(["--given-timeline".to_string(), rel(t)]);
            }
            args.extend(c.args.iter().cloned());
            Case {
                name: format!("{CASE_PREFIX}{}", c.case),
                args,
                about: "a render case of testdata/cases/cases.json".into(),
                kind: CaseKind::Manifest { note_local: c.edits.is_some() && c.args.is_empty() && !c.given_timeline },
            }
        })
        .collect()
}

/// Writes the golden data into `out` from the reference run in `ref_dir` and the binary `bin`,
/// which also renders the `cases.json` cases. Returns a one-line summary.
///
/// # Errors
/// When the thresholds or test inputs can't be read, the reference run is missing or not `bin`'s,
/// a run fails, or `out` can't be written.
pub fn record(bin: Option<&Path>, ref_dir: Option<&Path>, out: &Path, jobs: usize) -> Result<String, String> {
    let t = Instant::now();
    let th = Thresholds::committed()?;
    let inputs = run::case_inputs()?;
    let work = out.join(".record");
    let _ = std::fs::remove_dir_all(&work);
    let (bin, refr, ref_dir) = reference_of(bin, ref_dir, &work, &inputs, jobs)?;
    let wl = Layout::new(&work);
    for d in [wl.cache(), work.join("notes"), work.join("renders")] {
        fsx::create_dir_all(&d)?;
    }
    let bin = std::path::absolute(&bin).map_err(fsx::at(&bin))?;
    let recorder = Recorder { bin: &bin, refr: &refr, ref_dir: &ref_dir, rl: Layout::new(&ref_dir), wl, th: &th };
    let results = run::par_map(&inputs, jobs, |inp| recorder.input(inp));
    let mut recs = Vec::new();
    for d in ["notes", "measures"] {
        let p = out.join(d);
        let _ = std::fs::remove_dir_all(&p);
        fsx::create_dir_all(&p)?;
    }
    let mut bytes_total = 0;
    for r in results {
        let RecordedFiles { input, notes, measures } = r?;
        fsx::write_json(&out.join("notes").join(format!("{}.json", input.name)), &notes)?;
        if let Some(b) = measures {
            let mp = out.join("measures").join(format!("{}.bin", input.name));
            bytes_total += b.len();
            fsx::write(&mp, b)?;
        }
        recs.push(input);
    }
    let g = GoldenRecord {
        schema_version: SCHEMA_VERSION,
        about: format!(
            "The frozen reference's results on the test inputs of testdata/cases/cases.json: what `notebend-eval compare` \
             measures of them (see eval/src/golden/mod.rs). Written by `notebend-eval golden` from {} and the reference run; \
             read by the golden tests (tests/golden.rs).",
            file_name(&bin)
        ),
        binary: file_name(&bin),
        binary_sha256: refr.binary_sha256.clone(),
        version: refr.version.clone(),
        matrix: refr.cases.clone(),
        inputs: recs,
    };
    fsx::write_json(&out.join("reference.json"), &g)?;
    eprintln!("eval: golden: recorded from {} (sha256 {})", g.binary, g.binary_sha256);
    let _ = std::fs::remove_dir_all(&work);
    let n: usize = g.inputs.iter().map(|i| i.renders.len()).sum();
    Ok(format!(
        "{} inputs, {n} renders, {:.1} MB of measurements, in {:.1} s; {}",
        g.inputs.len(),
        bytes_total as f64 / 1e6,
        t.elapsed().as_secs_f64(),
        out.display()
    ))
}

/// The reference run of the test inputs: the recorded run in `ref_dir` (`bin`, if given, must be
/// its binary), or a fresh run of `bin` in `work`.
fn reference_of(
    bin: Option<&Path>,
    ref_dir: Option<&Path>,
    work: &Path,
    inputs: &[InputRec],
    jobs: usize,
) -> Result<(PathBuf, RunRecord, PathBuf), String> {
    if let Some(d) = ref_dir {
        let refr = RunRecord::read(d)?;
        let bin = bin.map_or_else(|| refr.binary.clone(), Path::to_path_buf);
        if run::file_sha256(&bin)? != refr.binary_sha256 {
            return Err(format!("{}: not the binary that wrote {}", bin.display(), d.display()));
        }
        Ok((bin, refr, d.to_path_buf()))
    } else {
        let bin = bin.map_or_else(default_reference, Path::to_path_buf);
        let d = work.join("reference");
        let refr = reference_run(&bin, &d, inputs, jobs)?;
        Ok((bin, refr, d))
    }
}

/// What [`record`] writes of one input.
struct RecordedFiles {
    /// Its entry in `reference.json`.
    input: RecordedInput,
    /// Its notes document.
    notes: serde_json::Value,
    /// Its measures file, unless the input is too long to be measured.
    measures: Option<Vec<u8>>,
}

/// Records the test inputs from the reference run `refr` (in `rl`); `bin` renders the
/// `cases.json` cases in `wl`.
struct Recorder<'a> {
    bin: &'a Path,
    refr: &'a RunRecord,
    ref_dir: &'a Path,
    rl: Layout,
    wl: Layout,
    th: &'a Thresholds,
}

impl Recorder<'_> {
    /// The reference binary, run into the work directory.
    fn runner(&self) -> run::Runner<'_> {
        run::Runner { bin: self.bin, layout: &self.wl }
    }

    /// The golden data of test input `inp`.
    fn input(&self, inp: &InputRec) -> Result<RecordedFiles, String> {
        let name = inp.name().to_string();
        let ri = (self.refr.input(&inp.id))
            .ok_or_else(|| format!("{}: not in the reference run {}", inp.id, self.ref_dir.display()))?;
        if ri.input.sha256 != inp.sha256 {
            return Err(format!("{}: changed since the reference run", inp.id));
        }
        let notes = strip_keys(fsx::read_json(&self.rl.notes(&inp.id))?, &["source"]);
        let det = Detection::parse(&notes)?;
        let fresh = self.runner().notes(inp)?;
        let fresh_doc = strip_keys(fsx::read_json(&self.wl.notes(&inp.id))?, &["source", "audio_sha256"]);
        if !fresh.notes.succeeded() || fresh_doc != strip_keys(notes.clone(), &["audio_sha256"]) {
            return Err(format!("{}: the reference binary no longer detects what its run recorded", inp.id));
        }
        // The `cases.json` cases, rendered now: the recorded run has only the matrix.
        let cases = manifest_cases(&name);
        let measured_input = ri.input.duration_s.unwrap_or(det.duration) <= MAX_MEASURED_S;
        let (renders, measures) = if measured_input {
            let (renders, measures) = self.measure_renders(inp, ri, &cases, &det)?;
            (renders, Some(measures))
        } else {
            eprintln!("eval: golden: {}: longer than {MAX_MEASURED_S} s, detection only", inp.id);
            (BTreeMap::new(), None)
        };
        let input = RecordedInput {
            name,
            sha256: inp.sha256.clone(),
            sr: ri.input.sr,
            channels: ri.input.channels,
            duration_s: ri.input.duration_s,
            notes: Outcome { secs: 0.0, ..ri.notes.clone() },
            cache_consistent: ri.cache_consistent,
            cases: if measured_input { cases } else { Vec::new() },
            renders,
            input_null: ri.input_null.clone().filter(|_| measured_input).map(|mut n| {
                if let Some(r) = &mut n.render {
                    r.outcome.secs = 0.0;
                }
                n
            }),
        };
        Ok(RecordedFiles { input, notes, measures })
    }

    /// Every render of `inp` with its intent score, and the measures file of their measurements.
    fn measure_renders(
        &self,
        inp: &InputRec,
        ri: &InputRun,
        cases: &[Case],
        det: &Detection,
    ) -> Result<(BTreeMap<String, RenderRec>, Vec<u8>), String> {
        let to_render: Vec<Case> = cases.iter().map(resolved).collect();
        let extra = self.runner().renders(inp, &to_render)?;
        let all: Vec<(&Case, &RenderOutcome, PathBuf)> = self
            .refr
            .cases
            .iter()
            .filter_map(|c| Some((c, ri.renders.get(&c.name)?, self.rl.render_wav(&inp.id, &c.name))))
            .chain(cases.iter().filter_map(|c| Some((c, extra.get(&c.name)?, self.wl.render_wav(&inp.id, &c.name)))))
            .collect();
        let mut renders = BTreeMap::new();
        let mut measured = BTreeMap::new();
        let mut analyses: BTreeMap<String, Arc<Analysis>> = BTreeMap::new();
        for (c, outcome, path) in &all {
            let mut rec = RenderRec { outcome: (*outcome).clone(), lufs: None, measured: false, intent: None };
            if outcome.outcome.succeeded() {
                let audio = wav::read(path)?;
                let a = Arc::new(Analysis::of(&audio));
                let m = audio_cmp::measure(&audio, &a.yin);
                rec.lufs = m.lufs;
                rec.measured = true;
                measured.insert(c.name.clone(), m);
                analyses.insert(c.name.clone(), a);
            }
            rec.outcome.outcome.secs = 0.0;
            rec.outcome.outcome.error = rec.outcome.outcome.error.map(|e| e.chars().take(200).collect());
            renders.insert(c.name.clone(), rec);
        }
        // The reference's intent scores, as `compare` computes them.
        let input_analysis =
            inp.is_wav().then(|| wav::read(&inp.path).map(|a| Arc::new(Analysis::of(&a)))).transpose()?;
        let identity = MatrixCase::Identity.name();
        for (c, _, _) in &all {
            let Some(out) = analyses.get(&c.name) else { continue };
            let base = if c.kind == CaseKind::Matrix(MatrixCase::Identity) {
                input_analysis.clone()
            } else {
                analyses.get(identity).cloned()
            };
            if let (Some(b), Some(r)) = (base, renders.get_mut(&c.name)) {
                r.intent = Some(intent::score(c.intent(), &b, out, det, None, self.th));
            }
        }
        Ok((renders, measures::encode(&measured)))
    }
}
