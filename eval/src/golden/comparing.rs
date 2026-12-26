//! Comparing a build with the golden data ([`compare()`]).

use super::{GoldenInput, GoldenRecord, RecordedInput, default_dir, read, resolved};
use crate::check::{self, CheckId, Class, Group, Scope};
use crate::compare::{self, RefOutputs, RefRun};
use crate::run::{self, Case, InputRec, InputRun, RunRecord};
use crate::thresholds::{self, Thresholds};
use notebend_testkit::fsx;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// How [`compare()`] runs.
#[derive(Clone, Debug)]
pub struct Options {
    /// The golden data (default [`default_dir`]).
    pub golden: PathBuf,
    /// The thresholds file (default `eval/thresholds.toml`).
    pub thresholds: PathBuf,
    /// The noise-floor summary for the two-tier verdict, or `None` for the absolute limits.
    pub noise_floor: Option<PathBuf>,
    /// Only the inputs whose name contains one of these (all when empty).
    pub only: Vec<String>,
    /// Parallel jobs.
    pub jobs: usize,
    /// Keep the candidate's renders.
    pub keep_wavs: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            golden: default_dir(),
            thresholds: thresholds::default_path(),
            noise_floor: Some(crate::noise_floor::default_summary_path()),
            only: Vec::new(),
            jobs: run::available_jobs(),
            keep_wavs: false,
        }
    }
}

/// The verdict of [`compare()`].
#[derive(Clone, Debug)]
pub struct Verdict {
    /// Every check passed.
    pub pass: bool,
    /// Checks made.
    pub checks: usize,
    /// The failing checks: `check @ scope: value op limit (note)`, worst first.
    pub failures: Vec<String>,
    /// Checks that failed their absolute limit but are tolerated by the noise floor.
    pub tolerated: Vec<String>,
    /// Notes documents that differ from the reference's.
    pub notes_differing: usize,
    /// Renders whose PCM differs from the reference's.
    pub renders_differing: usize,
    /// Renders compared.
    pub renders: usize,
    /// `report.md` (and `report.json` next to it).
    pub report: PathBuf,
}

impl Verdict {
    /// A summary of the verdict, with every failure.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut s = format!(
            "golden: {}: {} checks, {} failed, {} tolerated by the noise floor; notes differ on {} inputs, {} of {} renders differ; {}",
            if self.pass { "PASS" } else { "FAIL" },
            self.checks,
            self.failures.len(),
            self.tolerated.len(),
            self.notes_differing,
            self.renders_differing,
            self.renders,
            self.report.display()
        );
        for f in &self.failures {
            s.push_str("\n  FAIL ");
            s.push_str(f);
        }
        s
    }
}

/// The class a pooled check pools, if any: note decisions, or the render metric.
fn pooled_class(check: CheckId) -> Option<Class> {
    use CheckId::*;
    match check {
        DetectionCoverage
        | DetectionOnsetMsP50
        | DetectionOnsetMsP95
        | DetectionOffsetMsP95
        | DetectionPitchCentsP50
        | DetectionPitchCentsP95
        | DetectionFlipsFraction => Some(Class::Group(Group::Notes)),
        RenderPooled(metric, _) => Some(Class::Render(metric)),
        _ => None,
    }
}

/// Pooled checks on the test subset. The limits are calibrated on the whole corpus, and one long
/// input (`girl_humming`, 138 of 180 s) dominates the subset, so a pooled value can fail here where
/// the corpus passes. A failing pooled check is recomputed without the inputs the noise floor
/// tolerates for the class it pools, and tolerated if that passes.
fn pooled_without_tolerated(
    rep: &mut compare::Report,
    inputs: &[compare::InputReport],
    report_of: impl Fn(Vec<compare::InputReport>) -> compare::Report,
) {
    let mut changed = false;
    for k in 0..rep.checks.len() {
        let c = &rep.checks[k];
        if c.pass || c.scope != Scope::Pooled {
            continue;
        }
        let Some(class) = pooled_class(c.check) else { continue };
        let excluded: std::collections::BTreeSet<String> = rep
            .checks
            .iter()
            .filter(|t| t.tolerated && t.check.classify(&t.scope).1.contains(&class))
            .filter_map(|t| t.scope.input().map(str::to_string))
            .collect();
        if excluded.is_empty() {
            continue;
        }
        let sub: Vec<compare::InputReport> = inputs.iter().filter(|i| !excluded.contains(&i.id)).cloned().collect();
        let r2 = report_of(sub);
        let Some(again) = r2.checks.iter().find(|x| x.check == c.check && x.scope == Scope::Pooled) else { continue };
        if again.pass {
            let why = format!(
                "tolerated: {:.4} without the inputs where the noise floor tolerates `{class}` ({})",
                again.value,
                excluded.iter().cloned().collect::<Vec<_>>().join(", ")
            );
            let c = &mut rep.checks[k];
            c.note = if c.note.is_empty() { why } else { format!("{}; {why}", c.note) };
            c.pass = true;
            c.tolerated = true;
            c.severity = 0.0;
            changed = true;
        }
    }
    if changed {
        check::sort_checks(&mut rep.checks);
        rep.pass = rep.checks.iter().all(|c| c.pass);
    }
}

/// Runs `bin` on the test inputs in `work` and checks it against the golden data, as `compare`
/// does but for the null tests. Writes `report.md` and `report.json` into `work`.
///
/// # Errors
/// When the thresholds, golden data or noise floor can't be read, no input is selected, a run
/// fails, or the reports can't be written.
pub fn compare(bin: &Path, work: &Path, opts: &Options) -> Result<Verdict, String> {
    let th = Thresholds::read(&opts.thresholds)?;
    let (g, golden) = read(&opts.golden)?;
    let nf = match &opts.noise_floor {
        Some(p) => crate::noise_floor::NoiseFloorSummary::read_for(
            p,
            &g.binary_sha256,
            &format!("the golden data ({})", g.binary),
        )?,
        None => None,
    };
    let inputs: Vec<InputRec> = run::case_inputs()?
        .into_iter()
        .filter(|i| opts.only.is_empty() || opts.only.iter().any(|o| i.id.contains(o.as_str())))
        .collect();
    if inputs.is_empty() {
        return Err("golden: no inputs selected".into());
    }
    let reference = reference_of_inputs(&g, golden, &inputs)?;
    let t = Instant::now();
    let (cand, reports) = run_candidate(bin, work, &reference, &th, opts)?;
    let report_of = |inputs: Vec<compare::InputReport>| {
        let refr = RefRun { record: &reference.record, dir: &opts.golden };
        let mut r = compare::report(refr, &cand, inputs, &th, &opts.thresholds);
        if let Some(nf) = &nf {
            crate::noise_floor::apply(&mut r, nf, &th);
        }
        r
    };
    let mut rep = report_of(reports.clone());
    if nf.is_some() {
        pooled_without_tolerated(&mut rep, &reports, report_of);
    }
    rep.timings.insert("candidate run and metrics".into(), t.elapsed().as_secs_f64());
    fsx::create_dir_all(work)?;
    let md = work.join("report.md");
    fsx::write(&md, crate::report::markdown(&rep))?;
    fsx::write_json(&work.join("report.json"), &rep)?;
    Ok(Verdict {
        pass: rep.pass,
        checks: rep.checks.len(),
        failures: rep.checks.iter().filter(|c| !c.pass).map(check::Check::to_string).collect(),
        tolerated: rep.checks.iter().filter(|c| c.tolerated).map(check::Check::to_string).collect(),
        notes_differing: rep.differences.notes,
        renders_differing: rep.differences.renders_differing,
        renders: rep.differences.renders,
        report: md,
    })
}

/// The reference's results on the selected test inputs.
struct GoldenReference {
    /// Its run, as `compare` reads it.
    record: RunRecord,
    /// Render cases by input id: the matrix cases the golden data has, then its `cases.json` cases.
    cases: BTreeMap<String, Vec<Case>>,
    /// The decoded golden data, by input name.
    golden: BTreeMap<String, GoldenInput>,
}

/// The reference's results on `inputs`, from the golden data `g`.
fn reference_of_inputs(
    g: &GoldenRecord,
    golden: BTreeMap<String, GoldenInput>,
    inputs: &[InputRec],
) -> Result<GoldenReference, String> {
    let recs: BTreeMap<&str, &RecordedInput> = g.inputs.iter().map(|i| (i.name.as_str(), i)).collect();
    let mut ref_runs = Vec::new();
    let mut cases = BTreeMap::new();
    for inp in inputs {
        let name = inp.name();
        let r = recs.get(name).ok_or_else(|| format!("golden: no data for {} (regenerate it)", inp.id))?;
        if r.sha256 != inp.sha256 {
            return Err(format!("golden: {} changed since the golden data was recorded", inp.id));
        }
        let matrix = g.matrix.iter().filter(|c| r.renders.contains_key(&c.name)).cloned();
        let all = matrix.chain(r.cases.iter().map(resolved)).collect();
        ref_runs.push(InputRun {
            input: inp.clone(),
            notes: r.notes.clone(),
            cache_consistent: r.cache_consistent,
            detect_secs: 0.0,
            renders: r.renders.iter().map(|(k, v)| (k.clone(), v.outcome.clone())).collect(),
            input_null: r.input_null.clone(),
        });
        cases.insert(inp.id.clone(), all);
    }
    let record = RunRecord {
        schema_version: run::RUN_SCHEMA_VERSION,
        binary: PathBuf::from(&g.binary),
        binary_sha256: g.binary_sha256.clone(),
        version: g.version.clone(),
        cases: g.matrix.clone(),
        inputs: ref_runs,
        wall_s: 0.0,
        jobs: 0,
    };
    Ok(GoldenReference { record, cases, golden })
}

/// Runs `bin` on the inputs of `reference` in `<work>/candidate` and compares each with the golden
/// data: the candidate's run record and per-input reports.
fn run_candidate(
    bin: &Path,
    work: &Path,
    reference: &GoldenReference,
    th: &Thresholds,
    opts: &Options,
) -> Result<(RunRecord, Vec<compare::InputReport>), String> {
    let cand_dir = work.join("candidate");
    let _ = std::fs::remove_dir_all(&cand_dir);
    // Every case run, the matrix's first.
    let mut all_cases = reference.record.cases.clone();
    for c in reference.cases.values().flatten() {
        if !all_cases.iter().any(|x| x.name == c.name) {
            all_cases.push(c.clone());
        }
    }
    let inputs: Vec<InputRec> = reference.record.inputs.iter().map(|r| r.input.clone()).collect();
    let empty = GoldenInput::default();
    let golden_of = |id: &str| {
        let ri = reference.record.input(id).expect("the golden data's inputs");
        (ri, RefOutputs::Golden(reference.golden.get(ri.input.name()).unwrap_or(&empty)))
    };
    let cand = compare::Candidate { bin, dir: &cand_dir, jobs: opts.jobs, keep_wavs: opts.keep_wavs };
    let cases_of = |ci: &InputRun| reference.cases[&ci.input.id].clone();
    compare::run_and_compare(&cand, &inputs, &all_cases, cases_of, golden_of, th)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::fixtures;
    use crate::detect_cmp::{DetectionCmp, Errors};
    use crate::noise_floor::{ClassEnvelope, NoiseFloorSummary, UnstableInput};

    /// An input of 100 notes, each starting `onset_ms` from the reference's, with `flips` decision
    /// flips.
    fn input(id: &str, onset_ms: f64, flips: usize) -> compare::InputReport {
        let errors = Errors { onset_ms: vec![onset_ms; 100], ..Errors::default() };
        let d =
            DetectionCmp { n_ref: 100, n_cand: 100, matched: 100, flips, coverage: 1.0, errors, ..Default::default() };
        compare::InputReport { notes_identical: false, detection: Some(d), ..fixtures::input(id) }
    }

    fn failed(rep: &compare::Report) -> Vec<String> {
        rep.checks.iter().filter(|c| !c.pass).map(|c| format!("{} @ {}", c.check, c.scope)).collect()
    }

    #[test]
    fn a_pooled_check_passes_without_the_inputs_the_noise_floor_tolerates() {
        let th = Thresholds::committed().unwrap();
        // The reference's note decisions are unstable on `corpus.a` alone.
        let unstable = UnstableInput { checks: [CheckId::DetectionFlips].into(), runs: 3 };
        let notes = ClassEnvelope {
            tier: check::Tier::Decision,
            per_run: BTreeMap::new(),
            inputs_max: 1,
            unseen_max: 0,
            unstable: [("corpus.a".to_string(), unstable)].into(),
        };
        let calibration = ["dither-1", "dither-2", "dither-3", "dither-4"].map(String::from).into();
        let classes = [(Class::Group(Group::Notes), notes)].into();
        let nf = NoiseFloorSummary { calibration, classes, ..NoiseFloorSummary::default() };
        let report_of = |inputs: Vec<compare::InputReport>| {
            let mut r = fixtures::report(inputs);
            crate::noise_floor::apply(&mut r, &nf, &th);
            r
        };
        // `corpus.a` flips 10 notes (tolerated) and moves every onset 50 ms: the pooled onset
        // errors and flips fail.
        let inputs = vec![input("corpus.a", 50.0, 10), input("corpus.b", 0.5, 0)];
        let mut rep = report_of(inputs.clone());
        let pooled =
            ["detection.onset_ms_p50 @ pooled", "detection.onset_ms_p95 @ pooled", "detection.flips_fraction @ pooled"];
        let mut before = failed(&rep);
        before.sort();
        let mut want = pooled.map(String::from).to_vec();
        want.sort();
        assert_eq!(before, want);
        pooled_without_tolerated(&mut rep, &inputs, report_of);
        assert!(rep.pass, "{:?}", failed(&rep));
        let p95 = rep.checks.iter().find(|c| c.check == CheckId::DetectionOnsetMsP95).unwrap();
        assert!(p95.tolerated, "{p95}");
        assert!(p95.note.ends_with("without the inputs where the noise floor tolerates `notes` (corpus.a)"), "{p95}");
        // Where the tolerated input is not what fails the pooled check, it still fails.
        let inputs = vec![input("corpus.a", 0.5, 10), input("corpus.b", 50.0, 0)];
        let mut rep = report_of(inputs.clone());
        pooled_without_tolerated(&mut rep, &inputs, report_of);
        assert!(failed(&rep).contains(&"detection.onset_ms_p95 @ pooled".to_string()), "{:?}", failed(&rep));
    }
}
