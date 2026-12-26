//! `noise-floor`: how far the reference disagrees with itself when its input changes imperceptibly,
//! and the two-tier verdict that follows.
//!
//! **Measuring.** Each input is decoded as the reference decodes it ([`run::decode`]), perturbed,
//! written as 32-bit float WAVE and run through the reference binary with the render matrix. Each
//! run is compared with the recorded reference run by the `compare` code. Perturbations:
//!
//! * `control`: float WAVE conversion only; must match the reference exactly.
//! * `dither-<seed>`: TPDF dither at −100 dBFS RMS. The first seeds calibrate the envelope; the
//!   last are held out.
//! * `gain`: +0.001 dB (held out).
//! * `pad`: one leading sample of silence. Report only: every length shifts by one frame.
//!
//! **Using it** ([`apply`]). Hard checks (exit codes, cache, ground truth, identity render) keep
//! their limits. Decision checks are grouped by the decision they follow
//! ([`Group`](crate::check::Group)); quality checks form one class each ([`CheckId::classify`]).
//! A class is *unstable* on an input when the reference fails one of its checks there in a
//! calibration run. Failures of stable classes stand; the rest are tolerated within per-class
//! budgets ([`apply`]), whose `scale` and `add` are in `thresholds.toml`.

use crate::check::{self, Budget, Check, CheckId, Class, Scope, Tier};
use crate::compare::{self, RefRun, Report};
use crate::file_name;
use crate::pair::{BinaryId, Pair};
use crate::run::{self, InputRec};
use crate::stats;
use crate::thresholds::{Op, Thresholds};
use notebend_testkit::wav::{self, Audio};
use notebend_testkit::{XorShift64, fsx, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The version of [`NoiseFloorSummary`]'s layout.
const SUMMARY_SCHEMA_VERSION: u32 = 1;

/// An imperceptible change applied to every input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Perturbation {
    /// No change: only the conversion to float WAVE.
    Control,
    /// TPDF dither of this RMS level (dBFS), from this seed.
    Dither {
        /// Seed of the generator (mixed with each input's id).
        seed: u64,
        /// RMS level, dB relative to digital full scale.
        rms_dbfs: f64,
    },
    /// A gain, dB.
    Gain {
        /// The gain.
        db: f64,
    },
    /// Leading silence.
    Pad {
        /// Frames of silence before the first sample.
        frames: usize,
    },
}

impl Perturbation {
    /// A short name, also the run's directory.
    pub(crate) fn name(&self) -> String {
        match self {
            Perturbation::Control => "control".into(),
            Perturbation::Dither { seed, .. } => format!("dither-{seed}"),
            Perturbation::Gain { .. } => "gain".into(),
            Perturbation::Pad { .. } => "pad".into(),
        }
    }

    /// `a` changed by this perturbation; `id` seeds the dither.
    fn apply(&self, a: &Audio, id: &str) -> Audio {
        let data = match *self {
            Perturbation::Control => a.data.clone(),
            Perturbation::Dither { seed, rms_dbfs } => {
                // The sum of two uniforms in [-h, h) has variance 2h²/3: h = σ·√1.5.
                let h = 10f64.powf(rms_dbfs / 20.0) * 1.5f64.sqrt();
                let digest = sha256_hex(format!("{seed}:{id}").as_bytes());
                let mut g = XorShift64::new(u64::from_str_radix(&digest[..16], 16).unwrap_or(1));
                a.data.iter().map(|&x| (f64::from(x) + h * (g.signed() + g.signed())) as f32).collect()
            }
            Perturbation::Gain { db } => {
                let k = 10f64.powf(db / 20.0);
                a.data.iter().map(|&x| (f64::from(x) * k) as f32).collect()
            }
            Perturbation::Pad { frames } => {
                let mut v = vec![0.0; frames * usize::from(a.channels)];
                v.extend_from_slice(&a.data);
                v
            }
        };
        Audio { sr: a.sr, channels: a.channels, data }
    }
}

/// What a perturbation's run is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Role {
    /// Must be identical to the reference.
    Control,
    /// Defines the envelope.
    Calibration,
    /// Tests the envelope: must pass under it.
    Holdout,
    /// Reported, not gated.
    ReportOnly,
}

/// The decision context of one input in one run.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct InputContext {
    /// Input id.
    pub(crate) id: String,
    /// Decision flips.
    pub(crate) flips: usize,
    /// The first flip, described.
    pub(crate) first_flip: String,
    /// The reference's key and this run's, when they differ.
    pub(crate) key: Option<Pair<String>>,
    /// BPM ratio to the reference's.
    pub(crate) bpm_ratio: Option<f64>,
    /// Beat time difference at p95, ms.
    pub(crate) beat_ms_p95: f64,
    /// Tuning anchor difference, cents.
    pub(crate) tuning_cents: f64,
}

/// One perturbation's run against the recorded reference: its verdicts and the values the summary
/// is computed from.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct RunData {
    /// What the run is and its verdicts.
    #[serde(flatten)]
    pub(crate) verdict: RunVerdict,
    /// Reference notes, pooled (the denominator of the decision flips).
    pub(crate) notes: usize,
    /// Every check's value: check → scope → value.
    pub(crate) values: BTreeMap<CheckId, BTreeMap<Scope, f64>>,
    /// The checks failing the absolute limits.
    pub(crate) failed: Vec<Check>,
    /// Per class, the inputs and checks that failed.
    pub(crate) unstable: BTreeMap<Class, BTreeMap<String, BTreeSet<CheckId>>>,
    /// Inputs whose notes documents differ, with their musical context.
    pub(crate) contexts: Vec<InputContext>,
}

/// What differs between a run and the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RunDifferences {
    /// Notes documents.
    pub(crate) notes: usize,
    /// Renders whose PCM differs.
    pub(crate) renders: usize,
    /// Commands whose exit codes differ.
    pub(crate) exit_codes: usize,
}

/// Pooled decision flips of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Flips {
    /// Decision flips.
    pub(crate) flips: usize,
    /// Reference notes.
    pub(crate) notes: usize,
}

impl RunData {
    fn of(p: &Perturbation, role: Role, rep: &Report, wall_s: f64) -> RunData {
        let mut values: BTreeMap<CheckId, BTreeMap<Scope, f64>> = BTreeMap::new();
        for c in &rep.checks {
            values.entry(c.check).or_default().insert(c.scope.clone(), c.value);
        }
        let mut unstable: BTreeMap<Class, BTreeMap<String, BTreeSet<CheckId>>> = BTreeMap::new();
        for c in rep.checks.iter().filter(|c| !c.pass) {
            let Some(input) = c.scope.input() else { continue };
            for class in c.check.classify(&c.scope).1 {
                unstable.entry(class).or_default().entry(input.to_string()).or_default().insert(c.check);
            }
        }
        let contexts = rep
            .inputs
            .iter()
            .filter(|i| !i.notes_identical)
            .map(|i| {
                let c = i.context.as_ref();
                let d = i.detection.as_ref();
                InputContext {
                    id: i.id.clone(),
                    flips: d.map_or(0, |d| d.flips),
                    first_flip: d.and_then(|d| d.flip_examples.first().cloned()).unwrap_or_default(),
                    key: c.filter(|c| !c.key_equal).map(|c| {
                        Pair::new(c.key_ref.clone(), c.key_cand.clone()).map(|k| k.unwrap_or_else(|| "-".into()))
                    }),
                    bpm_ratio: c.and_then(|c| c.bpm_ratio),
                    beat_ms_p95: c.map_or(0.0, |c| c.beat_ms.p95),
                    tuning_cents: c.map_or(0.0, |c| c.tuning_cents),
                }
            })
            .collect();
        let d = &rep.differences;
        let verdict = RunVerdict {
            name: p.name(),
            role,
            perturbation: p.clone(),
            strict_pass: rep.pass,
            strict_failed: rep.checks.iter().filter(|c| !c.pass).count(),
            calibrated_pass: None,
            calibrated_failures: Vec::new(),
            differences: RunDifferences { notes: d.notes, renders: d.renders_differing, exit_codes: d.exit_mismatches },
            flips: rep.pooled.flips,
            coverage: rep.agreement_coverage,
            wall_s,
        };
        RunData {
            verdict,
            notes: rep.pooled.notes,
            values,
            failed: rep.checks.iter().filter(|c| !c.pass).cloned().collect(),
            unstable,
            contexts,
        }
    }
}

/// The distribution of one check over the calibration runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct MetricEnvelope {
    /// The side of the limit the check's values must stay on.
    pub(crate) op: Op,
    /// The absolute limit.
    pub(crate) limit: f64,
    /// Scopes it is checked at.
    pub(crate) scopes: usize,
    /// Per calibration run: scopes failing the limit (after the intent "no worse than the
    /// reference" rule).
    pub(crate) fails: BTreeMap<String, usize>,
    /// Worst value over every scope and calibration run.
    pub(crate) worst: f64,
    /// Worst over calibration runs of the 95th percentile over scopes.
    pub(crate) worst_p95: f64,
    /// Worst over calibration runs of the median over scopes.
    pub(crate) worst_p50: f64,
}

/// The noise floor of one class: where, and on how many inputs, the reference fails it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ClassEnvelope {
    /// Decision group or quality check.
    pub(crate) tier: Tier,
    /// Per calibration run: inputs where a check of the class failed.
    pub(crate) per_run: BTreeMap<String, usize>,
    /// The largest of `per_run`.
    pub(crate) inputs_max: usize,
    /// Leave-one-out: most inputs one calibration run fails that no other run does. An estimate
    /// of the inputs a fresh perturbation flips outside `unstable`.
    pub(crate) unseen_max: usize,
    /// Inputs where the class is unstable.
    pub(crate) unstable: BTreeMap<String, UnstableInput>,
}

/// An input where a class is unstable.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct UnstableInput {
    /// The checks of the class that failed there.
    pub(crate) checks: BTreeSet<CheckId>,
    /// In how many calibration runs.
    pub(crate) runs: usize,
}

/// A pooled check over the calibration runs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PooledEnvelope {
    /// The side of the limit the check's value must stay on.
    pub(crate) op: Op,
    /// The absolute limit.
    pub(crate) limit: f64,
    /// The worst value over the calibration runs.
    pub(crate) worst: f64,
}

/// The committed summary (`eval/noise_floor_summary.json`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct NoiseFloorSummary {
    /// [`SUMMARY_SCHEMA_VERSION`].
    pub(crate) schema_version: u32,
    /// What this file is.
    pub(crate) about: String,
    /// The reference binary's file name and SHA-256.
    pub(crate) reference: BinaryId,
    /// Every run's verdicts.
    pub(crate) runs: Vec<RunVerdict>,
    /// The calibration runs' names.
    pub(crate) calibration: Vec<String>,
    /// The calibration run with the most decision flips.
    pub(crate) flips_max: Flips,
    /// Per pooled check, its worst value over the calibration runs.
    pub(crate) pooled: BTreeMap<CheckId, PooledEnvelope>,
    /// Per class the reference fails in some calibration run: its noise floor.
    pub(crate) classes: BTreeMap<Class, ClassEnvelope>,
    /// Per check, its distribution over the calibration runs.
    pub(crate) metrics: BTreeMap<CheckId, MetricEnvelope>,
}

/// One run of the summary: what it is and its verdicts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RunVerdict {
    /// [`Perturbation::name`].
    pub(crate) name: String,
    /// What the run is for.
    pub(crate) role: Role,
    /// The perturbation.
    pub(crate) perturbation: Perturbation,
    /// Every check passed the absolute limits.
    pub(crate) strict_pass: bool,
    /// Checks failing the absolute limits.
    pub(crate) strict_failed: usize,
    /// The run passes the two-tier verdict.
    pub(crate) calibrated_pass: Option<bool>,
    /// Checks failing the two-tier verdict, `check @ scope`.
    pub(crate) calibrated_failures: Vec<String>,
    /// What differs from the reference.
    pub(crate) differences: RunDifferences,
    /// Pooled decision flips.
    pub(crate) flips: usize,
    /// Pooled agreement coverage.
    pub(crate) coverage: f64,
    /// Seconds for the run and its metrics.
    pub(crate) wall_s: f64,
}

impl NoiseFloorSummary {
    /// Reads `path`.
    pub(crate) fn read(path: &Path) -> Result<NoiseFloorSummary, String> {
        let s: NoiseFloorSummary = fsx::read_json(path)?;
        if s.schema_version != SUMMARY_SCHEMA_VERSION {
            return Err(format!(
                "{}: schema_version {} (expected {SUMMARY_SCHEMA_VERSION})",
                path.display(),
                s.schema_version
            ));
        }
        Ok(s)
    }

    /// The summary at `path`, if measured on a reference binary with SHA-256 `sha256`. Otherwise
    /// every check keeps its absolute limit, with a warning naming `reference`.
    pub(crate) fn read_for(path: &Path, sha256: &str, reference: &str) -> Result<Option<NoiseFloorSummary>, String> {
        let s = NoiseFloorSummary::read(path)?;
        if s.reference.sha256 == sha256 {
            return Ok(Some(s));
        }
        eprintln!(
            "eval: {} was measured on another reference binary than {reference}; every check is held to its absolute limit",
            path.display()
        );
        Ok(None)
    }
}

/// The side and limit of each check, per input and pooled (one check can be made both ways).
#[derive(Default)]
struct Limits {
    per_input: BTreeMap<CheckId, (Op, f64)>,
    pooled: BTreeMap<CheckId, (Op, f64)>,
}

impl Limits {
    /// The limits of the checks of `reports` (the first report to make a check sets it).
    fn of(reports: &[Report]) -> Limits {
        let mut l = Limits::default();
        for c in reports.iter().flat_map(|r| &r.checks) {
            let by_check = if c.scope == Scope::Pooled { &mut l.pooled } else { &mut l.per_input };
            by_check.entry(c.check).or_insert((c.op, c.limit));
        }
        l
    }
}

/// The summary of the calibration runs among `runs`, with the checks' `limits`.
fn summarize(runs: &[RunData], limits: &Limits, reference: BinaryId, about: String) -> NoiseFloorSummary {
    let cal: Vec<&RunData> = runs.iter().filter(|r| r.verdict.role == Role::Calibration).collect();
    let pooled = limits
        .pooled
        .iter()
        .filter_map(|(&check, &(op, limit))| Some((check, pooled_envelope(check, op, limit, &cal)?)))
        .collect();
    let metrics = limits
        .per_input
        .iter()
        .filter_map(|(&check, &(op, limit))| Some((check, metric_envelope(check, op, limit, &cal)?)))
        .collect();
    let unstable: BTreeSet<Class> = cal.iter().flat_map(|r| r.unstable.keys().copied()).collect();
    let classes = unstable.into_iter().map(|class| (class, class_envelope(class, &cal))).collect();
    let flips_max = cal
        .iter()
        .map(|r| Flips { flips: r.verdict.flips, notes: r.notes })
        .max_by_key(|f| f.flips)
        .unwrap_or_default();
    NoiseFloorSummary {
        schema_version: SUMMARY_SCHEMA_VERSION,
        about,
        reference,
        runs: Vec::new(),
        calibration: cal.iter().map(|r| r.verdict.name.clone()).collect(),
        flips_max,
        pooled,
        classes,
        metrics,
    }
}

/// The worst value of pooled check `check` over the calibration runs `cal`, if they make it.
fn pooled_envelope(check: CheckId, op: Op, limit: f64, cal: &[&RunData]) -> Option<PooledEnvelope> {
    let mut e: Option<PooledEnvelope> = None;
    for r in cal {
        let Some(&v) = r.values.get(&check).and_then(|m| m.get(&Scope::Pooled)) else { continue };
        let e = e.get_or_insert(PooledEnvelope { op, limit, worst: v });
        e.worst = op.worse(e.worst, v);
    }
    e
}

/// The distribution of per-input check `check` over the calibration runs `cal`.
fn metric_envelope(check: CheckId, op: Op, limit: f64, cal: &[&RunData]) -> Option<MetricEnvelope> {
    let init = match op {
        Op::AtMost => f64::NEG_INFINITY,
        Op::AtLeast => f64::INFINITY,
    };
    // The 95th percentile in the bad direction.
    let q95 = match op {
        Op::AtMost => 95.0,
        Op::AtLeast => 5.0,
    };
    let mut m =
        MetricEnvelope { op, limit, scopes: 0, fails: BTreeMap::new(), worst: init, worst_p95: init, worst_p50: init };
    for r in cal {
        let Some(by_scope) = r.values.get(&check) else { continue };
        let vals: Vec<f64> = by_scope.iter().filter(|(s, _)| **s != Scope::Pooled).map(|(_, v)| *v).collect();
        if vals.is_empty() {
            continue;
        }
        m.scopes = vals.len();
        let fails = r.failed.iter().filter(|c| c.check == check && c.scope != Scope::Pooled).count();
        m.fails.insert(r.verdict.name.clone(), fails);
        m.worst = vals.iter().fold(m.worst, |a, v| op.worse(a, *v));
        m.worst_p95 = op.worse(m.worst_p95, stats::percentile(&vals, q95).unwrap_or(0.0));
        m.worst_p50 = op.worse(m.worst_p50, stats::percentile(&vals, 50.0).unwrap_or(0.0));
    }
    (!m.fails.is_empty()).then_some(m)
}

/// The noise floor of `class` over the calibration runs `cal`.
fn class_envelope(class: Class, cal: &[&RunData]) -> ClassEnvelope {
    let sets: Vec<BTreeSet<&String>> =
        cal.iter().map(|r| r.unstable.get(&class).map(|m| m.keys().collect()).unwrap_or_default()).collect();
    let mut e = ClassEnvelope {
        tier: class.tier(),
        per_run: BTreeMap::new(),
        inputs_max: 0,
        unseen_max: 0,
        unstable: BTreeMap::new(),
    };
    for (i, r) in cal.iter().enumerate() {
        e.per_run.insert(r.verdict.name.clone(), sets[i].len());
        e.inputs_max = e.inputs_max.max(sets[i].len());
        let others: BTreeSet<&String> =
            sets.iter().enumerate().filter(|(j, _)| *j != i).flat_map(|(_, s)| s.iter().copied()).collect();
        e.unseen_max = e.unseen_max.max(sets[i].iter().filter(|x| !others.contains(*x)).count());
        for (id, checks) in r.unstable.get(&class).into_iter().flatten() {
            let entry = e.unstable.entry(id.clone()).or_default();
            entry.checks.extend(checks);
            entry.runs += 1;
        }
    }
    e
}

/// `⌊scale·x + add⌋`: the margin over a count envelope.
fn count_limit(x: f64, th: &Thresholds) -> f64 {
    (th.margin_scale * x + th.margin_add).floor()
}

/// `limit + scale·(worst − limit)`: the margin over a value envelope worse than the limit.
fn value_limit(limit: f64, worst: f64, th: &Thresholds) -> f64 {
    limit + th.margin_scale * (worst - limit)
}

/// Applies the noise floor `nf` to `rep` (see module docs). Other failing per-input checks are
/// tolerated ([`Check::tolerated`]) and counted per class in `noise_floor.<class>.*`: at most
/// `⌊scale·inputs_max + add⌋` inputs, of which at most `⌊scale·unseen_max + add⌋` where the
/// reference never failed the class. Pooled checks get the margin over a worse noise floor.
pub(crate) fn apply(rep: &mut Report, nf: &NoiseFloorSummary, th: &Thresholds) {
    let hits = tolerate(rep, nf);
    let budgets = budget_checks(nf, &hits, th);
    rep.checks.extend(budgets);
    widen_pooled(rep, nf, th);
    check::sort_checks(&mut rep.checks);
    rep.pass = rep.checks.iter().all(|c| c.pass);
    rep.noise_floor = Some(format!("{} ({})", nf.reference.path, nf.calibration.join(", ")));
}

/// Tolerates per-input failures of classes the reference fails; returns class → input → whether the
/// reference fails that class on the input.
fn tolerate(rep: &mut Report, nf: &NoiseFloorSummary) -> BTreeMap<Class, BTreeMap<String, bool>> {
    let mut hits: BTreeMap<Class, BTreeMap<String, bool>> = BTreeMap::new();
    for c in rep.checks.iter_mut().filter(|c| !c.pass) {
        let Some(input) = c.scope.input().map(str::to_string) else { continue };
        let (tier, classes) = c.check.classify(&c.scope);
        let sensitive: Vec<(Class, &ClassEnvelope)> = classes
            .into_iter()
            .filter_map(|k| nf.classes.get(&k).map(|e| (k, e)))
            .filter(|(_, e)| e.inputs_max > 0)
            .collect();
        if tier == Tier::Hard || sensitive.is_empty() {
            continue;
        }
        let mut seen = None;
        for (k, e) in sensitive {
            let known = e.unstable.get(&input).map(|x| x.runs);
            hits.entry(k).or_default().insert(input.clone(), known.is_some());
            seen = seen.max(known.map(|n| (n, k)));
        }
        c.pass = true;
        c.tolerated = true;
        c.severity = 0.0;
        let why = match seen {
            Some((n, k)) => format!(
                "tolerated: the reference fails `{k}` on this input under {n}/{} noise-floor runs",
                nf.calibration.len()
            ),
            None => "tolerated as unseen: counted against the noise floor's unseen-input budget".to_string(),
        };
        c.note = if c.note.is_empty() { why } else { format!("{}; {why}", c.note) };
    }
    hits
}

/// Budgets of each class the reference fails, against its tolerated failures `hits`.
fn budget_checks(
    nf: &NoiseFloorSummary,
    hits: &BTreeMap<Class, BTreeMap<String, bool>>,
    th: &Thresholds,
) -> Vec<Check> {
    let p = &Scope::Pooled;
    let mut v = Vec::new();
    for (&class, e) in nf.classes.iter().filter(|(_, e)| e.inputs_max > 0) {
        let h = hits.get(&class);
        let inputs: Vec<&str> = h.into_iter().flatten().map(|(i, _)| i.as_str()).collect();
        let unseen: Vec<&str> =
            h.into_iter().flatten().filter(|(_, known)| !**known).map(|(i, _)| i.as_str()).collect();
        let list = |v: &[&str]| if v.is_empty() { "none".to_string() } else { v.join(", ") };
        v.push(check::check(
            CheckId::NoiseFloor { class, budget: Budget::Inputs },
            p,
            inputs.len() as f64,
            Op::AtMost,
            count_limit(e.inputs_max as f64, th),
            format!("the reference fails it on up to {} inputs per run; here: {}", e.inputs_max, list(&inputs)),
        ));
        v.push(check::check(
            CheckId::NoiseFloor { class, budget: Budget::UnseenInputs },
            p,
            unseen.len() as f64,
            Op::AtMost,
            count_limit(e.unseen_max as f64, th),
            format!(
                "inputs where the reference never fails it (a fresh run flips up to {} such inputs); here: {}",
                e.unseen_max,
                list(&unseen)
            ),
        ));
    }
    v
}

/// Gives each failing pooled check whose noise floor is worse than its limit the margin over it.
fn widen_pooled(rep: &mut Report, nf: &NoiseFloorSummary, th: &Thresholds) {
    let notes = rep.pooled.notes.max(1) as f64;
    for c in rep.checks.iter_mut().filter(|c| c.scope == Scope::Pooled && !c.pass && !c.check.is_truth()) {
        let Some(e) = nf.pooled.get(&c.check).filter(|e| e.op.beyond(e.worst, c.limit)) else { continue };
        let limit = match c.check {
            CheckId::ContextKeyMismatches => count_limit(e.worst, th),
            CheckId::DetectionFlipsFraction => count_limit(nf.flips_max.flips as f64, th) / notes,
            _ => value_limit(c.limit, e.worst, th),
        };
        let nf_note = format!("noise floor {:.4} with margin", e.worst);
        let note = if c.note.is_empty() { nf_note } else { format!("{}; {nf_note}", c.note) };
        let tolerated = !c.op.beyond(c.value, limit);
        *c = check::check(c.check, &Scope::Pooled, c.value, c.op, limit, note);
        c.tolerated = tolerated;
    }
}

/// Perturbed float-WAVE copies of `inputs` under `dir`, with the same ids.
fn perturb_inputs(inputs: &[InputRec], p: &Perturbation, dir: &Path, jobs: usize) -> Result<Vec<InputRec>, String> {
    fsx::create_dir_all(dir)?;
    run::par_map(inputs, jobs, |inp| {
        let a = p.apply(&run::decode(inp)?, &inp.id);
        let bytes = wav::encode_f32(&a);
        let path = dir.join(format!("{}.wav", sha256_hex(inp.id.as_bytes())));
        fsx::write(&path, &bytes)?;
        Ok(InputRec { path, sha256: sha256_hex(&bytes), ..inp.clone() })
    })
    .into_iter()
    .collect()
}

/// What `noise-floor` runs.
pub(crate) struct Options {
    /// Dither seeds in all; the last `holdout` are held out.
    pub(crate) seeds: usize,
    /// Seeds held out from the calibration.
    pub(crate) holdout: usize,
    /// Dither level, dBFS RMS.
    pub(crate) rms_dbfs: f64,
    /// Also run the control, gain and pad perturbations.
    pub(crate) extras: bool,
    /// Parallel jobs.
    pub(crate) jobs: usize,
}

/// The perturbations `opts` asks for, with their roles.
fn plan(opts: &Options) -> Result<Vec<(Perturbation, Role)>, String> {
    let n_cal = opts.seeds.saturating_sub(opts.holdout);
    if n_cal == 0 {
        return Err("noise-floor: no calibration seeds (--seeds must exceed --holdout)".into());
    }
    let mut plan: Vec<(Perturbation, Role)> = Vec::new();
    if opts.extras {
        plan.push((Perturbation::Control, Role::Control));
    }
    for s in 1..=opts.seeds as u64 {
        let role = if (s as usize) <= n_cal { Role::Calibration } else { Role::Holdout };
        plan.push((Perturbation::Dither { seed: s, rms_dbfs: opts.rms_dbfs }, role));
    }
    if opts.extras {
        plan.push((Perturbation::Gain { db: 0.001 }, Role::Holdout));
        plan.push((Perturbation::Pad { frames: 1 }, Role::ReportOnly));
    }
    Ok(plan)
}

/// Runs `bin` under every perturbation, comparing each with `refr` and writing its report under
/// `out`. Returns the runs and the calibration summary.
pub(crate) fn measure(
    bin: &Path,
    refr: RefRun<'_>,
    inputs: &[InputRec],
    out: &Path,
    th: &Thresholds,
    thresholds_file: &Path,
    opts: &Options,
) -> Result<(Vec<RunData>, NoiseFloorSummary), String> {
    let plan = plan(opts)?;
    let mut runs = Vec::new();
    let mut reports: Vec<Report> = Vec::new();
    for (p, role) in &plan {
        let name = p.name();
        let dir = out.join(&name);
        let t = Instant::now();
        let pin = perturb_inputs(inputs, p, &dir.join("inputs"), opts.jobs)?;
        let cand_dir = dir.join("candidate");
        let cand = compare::Candidate { bin, dir: &cand_dir, jobs: opts.jobs, keep_wavs: false };
        let (cand, irs) = compare::measure(refr, &cand, &pin, th)?;
        let _ = std::fs::remove_dir_all(dir.join("inputs"));
        let _ = std::fs::remove_dir_all(cand_dir.join("renders"));
        let wall = t.elapsed().as_secs_f64();
        let mut rep = compare::report(refr, &cand, irs, th, thresholds_file);
        rep.timings.insert(format!("{name}: perturb, run and metrics"), wall);
        let rd = RunData::of(p, *role, &rep, wall);
        let v = &rd.verdict;
        let d = &v.differences;
        eprintln!(
            "eval: noise-floor: {name} ({role:?}): {} strict failures; notes {} / renders {} / exits {} differ; {} flips; {wall:.1} s",
            v.strict_failed, d.notes, d.renders, d.exit_codes, v.flips
        );
        runs.push(rd);
        reports.push(rep);
    }
    let limits = Limits::of(&reports);
    let reference = BinaryId { path: file_name(&refr.record.binary), sha256: refr.record.binary_sha256.clone() };
    let mut sum = summarize(&runs, &limits, reference, about(refr, plan.len()));
    for (rd, mut rep) in runs.iter_mut().zip(reports) {
        let strict = rep.clone();
        apply(&mut rep, &sum, th);
        let v = &mut rd.verdict;
        v.calibrated_pass = Some(rep.pass);
        v.calibrated_failures =
            rep.checks.iter().filter(|c| !c.pass).map(|c| format!("{} @ {}", c.check, c.scope)).collect();
        let dir = out.join(&v.name);
        fsx::create_dir_all(&dir)?;
        fsx::write(&dir.join("report.md"), crate::report::markdown(&rep))?;
        fsx::write_json(&dir.join("report.json"), &rep)?;
        fsx::write(&dir.join("report.strict.md"), crate::report::markdown(&strict))?;
        sum.runs.push(rd.verdict.clone());
    }
    Ok((runs, sum))
}

/// The summary's `about` text for `runs` perturbed runs against `refr`.
fn about(refr: RefRun<'_>, runs: usize) -> String {
    let dir = refr.dir.strip_prefix(crate::workspace()).unwrap_or(refr.dir);
    format!(
        "The reference's own noise floor: {} compared with its recorded run ({}) under {runs} imperceptible perturbations of every input. Written by `notebend-eval noise-floor`; read by `compare` for the two-tier verdict of eval/thresholds.toml ([noise_floor]).",
        file_name(&refr.record.binary),
        dir.display()
    )
}

/// The committed noise floor (`eval/noise_floor_summary.json`), for tests.
pub struct NoiseFloor(NoiseFloorSummary);

impl NoiseFloor {
    /// Reads the committed summary.
    ///
    /// # Errors
    /// When the summary can't be read or parsed.
    pub fn read() -> Result<NoiseFloor, String> {
        NoiseFloorSummary::read(&default_summary_path()).map(NoiseFloor)
    }

    /// The SHA-256 of the reference binary it was measured on.
    #[must_use]
    pub fn reference_sha256(&self) -> &str {
        &self.0.reference.sha256
    }

    /// Calibration runs in which the reference fails a key-following check on input `id`.
    #[must_use]
    pub fn key_unstable_runs(&self, id: &str) -> usize {
        let key = self.0.classes.get(&Class::Group(check::Group::Key));
        key.and_then(|e| e.unstable.get(id)).map_or(0, |u| u.runs)
    }
}

/// The summary `noise-floor` writes, and `compare` reads, by default.
pub(crate) fn default_summary_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("noise_floor_summary.json")
}

#[cfg(test)]
mod tests;
