//! `notebend-eval truth`, and the ground-truth scores `reference` writes too.
//!
//! Every synthetic scenario is listed, scored or with the reason it is not (its `notes` failed, or
//! its document cannot be read). Against a reference, both builds are pooled over the scenarios
//! both scored; a scenario only the reference scored is a hard failure, so a candidate cannot
//! raise its mean by leaving its worst scenario out.

use crate::check::{self, Check, CheckId, Scope};
use crate::cli::TruthArgs;
use crate::notes::Detection;
use crate::pair::Pair;
use crate::thresholds::{Op, Thresholds};
use crate::truth::{self, TruthScore, TruthSummary};
use crate::{compare, report, run};
use notebend_testkit::fsx;
use serde::Serialize;
use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;

/// The ground-truth score of one synthetic scenario, or why it has none.
#[derive(Serialize)]
pub(crate) struct ScenarioScore {
    /// The scenario's name.
    scenario: String,
    /// Its score, serialized as `score` or `unscored`.
    #[serde(flatten)]
    outcome: Scored,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Scored {
    Score(Box<TruthScore>),
    /// Why there is no score.
    Unscored(String),
}

impl ScenarioScore {
    fn score(&self) -> Option<&TruthScore> {
        match &self.outcome {
            Scored::Score(s) => Some(s),
            Scored::Unscored(_) => None,
        }
    }
}

/// The ground-truth scores of every synthetic input of run `rec` in `dir`. An error when a
/// scenario's ground truth cannot be regenerated, as neither build can then be scored on it.
pub(crate) fn scores(rec: &run::RunRecord, dir: &Path, th: &Thresholds) -> Result<Vec<ScenarioScore>, String> {
    let l = run::Layout::new(dir);
    rec.inputs
        .iter()
        .filter(|i| i.input.kind == run::InputKind::Synth)
        .map(|i| {
            let t = run::synth_truth(&i.input)?;
            let outcome = match detection(i, &l) {
                Ok(d) => Scored::Score(Box::new(truth::score(&t, &d, th.onset_tolerance_ms, th.pitch_tolerance_cents))),
                Err(why) => Scored::Unscored(why),
            };
            Ok(ScenarioScore { scenario: t.scenario, outcome })
        })
        .collect()
}

/// The detection of input run `i` (in `l`).
fn detection(i: &run::InputRun, l: &run::Layout) -> Result<Detection, String> {
    if !i.notes.succeeded() {
        return Err(format!("notes exited {}", run::exit_text(i.notes.exit)));
    }
    Detection::parse(&fsx::read_json(&l.notes(&i.input.id))?)
}

/// The score of `scenario` among `scores`, if it has one.
fn score_of<'a>(scores: &'a [ScenarioScore], scenario: &str) -> Option<&'a TruthScore> {
    scores.iter().find(|x| x.scenario == scenario)?.score()
}

/// `scores` pooled over the scenarios that `keep` keeps.
fn pooled(scores: &[ScenarioScore], keep: impl Fn(&str) -> bool) -> TruthSummary {
    truth::summarize(scores.iter().filter(|s| keep(&s.scenario)).filter_map(ScenarioScore::score))
}

/// Truth checks of `cand` against `refr`, both pooled over the scenarios both scored, plus per
/// reference-scored scenario the candidate's F drop, or a failure when it has no score.
fn checks(cand: &[ScenarioScore], refr: &[ScenarioScore], th: &Thresholds) -> (Pair<TruthSummary>, Vec<Check>) {
    let both = |name: &str| score_of(cand, name).is_some() && score_of(refr, name).is_some();
    let pools = Pair::new(pooled(refr, both), pooled(cand, both));
    let mut v: Vec<Check> = compare::truth_checks(&pools, th).into();
    for r in refr {
        let Some(rs) = r.score() else { continue };
        let scope = Scope::Input(run::InputKind::Synth.id(&r.scenario));
        v.push(match cand.iter().find(|c| c.scenario == r.scenario).map(|c| &c.outcome) {
            Some(Scored::Score(cs)) => compare::note_f_drop_check(Pair::new(rs, cs), &scope, th),
            Some(Scored::Unscored(why)) => check::check(CheckId::TruthUnscored, &scope, 1.0, Op::AtMost, 0.0, why),
            None => check::check(CheckId::TruthUnscored, &scope, 1.0, Op::AtMost, 0.0, "not run"),
        });
    }
    (pools, v)
}

/// `truth.json`.
#[derive(Serialize)]
struct TruthDoc<'a> {
    summary: &'a TruthSummary,
    reference_summary: Option<&'a TruthSummary>,
    scenarios: &'a [ScenarioScore],
    reference_scenarios: Option<&'a [ScenarioScore]>,
}

/// Writes `truth.md` and `truth.json` into `out`: `scores` pooled as `sum`, and the reference's
/// scores pooled as its summary, when given.
pub(crate) fn write(
    out: &Path,
    scores: &[ScenarioScore],
    sum: &TruthSummary,
    reference: Option<(&[ScenarioScore], &TruthSummary)>,
) -> Result<(), String> {
    let rows: Vec<report::TruthRow> = scores
        .iter()
        .filter_map(|s| {
            let score = s.score()?;
            Some(report::TruthRow {
                scenario: &s.scenario,
                reference: reference.and_then(|(r, _)| score_of(r, &s.scenario)),
                score,
            })
        })
        .collect();
    let mut md = String::from("# Detection vs synthetic ground truth\n\n");
    md.push_str(&report::truth_table(&rows, reference.map(|r| r.1), sum));
    let builds = [("candidate", Some(scores)), ("reference", reference.map(|r| r.0))];
    let unscored: Vec<String> = builds
        .into_iter()
        .filter_map(|(build, s)| Some((build, s?)))
        .flat_map(|(build, s)| {
            s.iter().filter_map(move |x| match &x.outcome {
                Scored::Unscored(why) => Some(format!("* {} ({build}): {why}", x.scenario)),
                Scored::Score(_) => None,
            })
        })
        .collect();
    if !unscored.is_empty() {
        let _ = write!(md, "\nNot scored, and left out of the pooled scores:\n\n{}\n", unscored.join("\n"));
    }
    fsx::write(&out.join("truth.md"), md)?;
    let doc = TruthDoc {
        summary: sum,
        reference_summary: reference.map(|r| r.1),
        scenarios: scores,
        reference_scenarios: reference.map(|r| r.0),
    };
    fsx::write_json(&out.join("truth.json"), &doc)
}

/// Writes the scores of a run with no reference, pooled over every scenario scored.
pub(crate) fn write_alone(out: &Path, scores: &[ScenarioScore]) -> Result<TruthSummary, String> {
    let sum = pooled(scores, |_| true);
    write(out, scores, &sum, None)?;
    Ok(sum)
}

/// `truth`: scores a binary's detection against the synthetic ground truth (and the reference's).
pub(crate) fn run(args: &TruthArgs) -> Result<ExitCode, String> {
    let TruthArgs { bin, out, reference, thresholds, jobs } = args;
    let th = Thresholds::read(thresholds)?;
    fsx::create_dir_all(out)?;
    let refr = reference.as_deref().map(|d| Ok::<_, String>((run::RunRecord::read(d)?, d))).transpose()?;
    let inputs: Vec<run::InputRec> = match &refr {
        Some((r, _)) => super::reference_inputs(r)?.into_iter().filter(|i| i.kind == run::InputKind::Synth).collect(),
        None => run::synth_inputs(&run::Layout::new(out).synth_dir())?,
    };
    if inputs.is_empty() {
        return Err("no synthetic inputs".into());
    }
    let rec = run::execute(bin, out, &inputs, &[], jobs.get())?;
    let cand = scores(&rec, out, &th)?;
    let scored = cand.iter().filter(|s| s.score().is_some()).count();
    let (sum, verdict) = match &refr {
        Some((r, dir)) => {
            let ref_scores = scores(r, dir, &th)?;
            let (pools, checks) = checks(&cand, &ref_scores, &th);
            write(out, &cand, &pools.candidate, Some((&ref_scores, &pools.reference)))?;
            (pools.candidate, Some(checks))
        }
        None => (write_alone(out, &cand)?, None),
    };
    eprintln!(
        "eval: truth: {scored} of {} scenarios scored{}: note F {:.3}, onset F {:.3}, pitch p95 {:.2} ct, sibilant IoU {:.3}, tuning error {:.2} ct; {}",
        cand.len(),
        if refr.is_some() { format!(", pooled over the {} both builds scored", sum.scenarios) } else { String::new() },
        sum.mean_f_measure,
        sum.mean_onset_f_measure,
        sum.pitch_cents.p95,
        sum.mean_sibilant_iou,
        sum.mean_tuning_error_cents,
        out.join("truth.md").display()
    );
    let Some(checks) = verdict else { return Ok(ExitCode::SUCCESS) };
    let failed: Vec<&Check> = checks.iter().filter(|c| !c.pass).collect();
    for c in &failed {
        eprintln!("eval: truth: FAIL {c}");
    }
    Ok(if failed.is_empty() { ExitCode::SUCCESS } else { ExitCode::from(1) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::ScratchDir;

    fn th() -> Thresholds {
        Thresholds::committed().unwrap()
    }

    fn scored(scenario: &str, f_measure: f64) -> ScenarioScore {
        let s = TruthScore { f_measure, ..TruthScore::default() };
        ScenarioScore { scenario: scenario.into(), outcome: Scored::Score(Box::new(s)) }
    }

    fn unscored(scenario: &str) -> ScenarioScore {
        ScenarioScore { scenario: scenario.into(), outcome: Scored::Unscored("notes exited 3".into()) }
    }

    #[test]
    fn a_scenario_whose_notes_failed_is_still_listed() {
        let dir = ScratchDir::new("eval-truth-scores");
        let l = run::Layout::new(&dir);
        std::fs::create_dir_all(dir.join("notes")).unwrap();
        let mut inputs = Vec::new();
        for (name, exit) in [("bass_scale", Some(0)), ("staccato", Some(3))] {
            let (inp, _) = run::write_synth_input(&dir, &notebend_testkit::synth::scenario(name).unwrap()).unwrap();
            let doc = crate::notes::fixtures::doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(4000.0))]);
            std::fs::write(l.notes(&inp.id), serde_json::to_vec(&doc).unwrap()).unwrap();
            let notes = run::Outcome { exit, ..run::Outcome::default() };
            inputs.push(run::InputRun {
                input: inp,
                notes,
                cache_consistent: None,
                detect_secs: 0.0,
                renders: std::collections::BTreeMap::new(),
                input_null: None,
            });
        }
        let rec = run::RunRecord {
            schema_version: run::RUN_SCHEMA_VERSION,
            binary: "notebend".into(),
            binary_sha256: String::new(),
            version: String::new(),
            cases: Vec::new(),
            inputs,
            wall_s: 0.0,
            jobs: 1,
        };
        let s = scores(&rec, &dir, &th()).unwrap();
        assert_eq!(s.iter().map(|s| s.scenario.as_str()).collect::<Vec<_>>(), ["bass_scale", "staccato"]);
        assert!(s[0].score().is_some());
        let v = serde_json::to_value(&s[1]).unwrap();
        assert_eq!(v, serde_json::json!({"scenario": "staccato", "unscored": "notes exited 3"}));
        // A file the generator no longer produces has no ground truth to score either build on.
        let mut changed = rec.clone();
        changed.inputs[1].input.sha256 = "0".repeat(64);
        let e = scores(&changed, &dir, &th()).err().unwrap();
        assert!(e.ends_with("the generator no longer produces this file"), "{e}");
    }

    #[test]
    fn a_scenario_only_the_reference_scores_fails_and_leaves_both_pools() {
        // The candidate fails where the reference scores worst; left out, it would raise its mean
        // from 0.55 to 1.0.
        let reference = [scored("a", 1.0), scored("fast_run", 0.1)];
        let cand = [scored("a", 1.0), unscored("fast_run")];
        let (pools, held) = checks(&cand, &reference, &th());
        assert_eq!((pools.reference.scenarios, pools.candidate.scenarios), (1, 1));
        assert_eq!((pools.reference.mean_f_measure, pools.candidate.mean_f_measure), (1.0, 1.0));
        let failed: Vec<String> =
            held.iter().filter(|c| !c.pass).map(|c| format!("{} @ {}", c.check, c.scope)).collect();
        assert_eq!(failed, ["truth.unscored @ synth.fast_run"]);
        assert!(held.iter().any(|c| c.check == CheckId::TruthNoteFDrop && c.pass));
        assert_eq!(CheckId::TruthUnscored.classify(&Scope::Input("synth.fast_run".into())).0, check::Tier::Hard);
        // Where the reference has no score, the candidate is not held to one.
        let (pools, held) = checks(&[scored("a", 0.9), scored("b", 0.2)], &[scored("a", 0.9), unscored("b")], &th());
        assert_eq!(pools.candidate.scenarios, 1);
        assert!(held.iter().all(|c| c.pass));
    }
}
