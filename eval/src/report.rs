//! The readable reports: `report.md` of `compare` and `truth.md` of `reference` / `truth`.

use crate::audio_cmp::{NullResidual, RenderCmp};
use crate::check::{Check, CheckId};
use crate::compare::{CaseReport, CaseStatus, InputReport, Report, input_null_passes};
use crate::detect_cmp::ContextCmp;
use crate::intent::{IntentMetric, IntentScore};
use crate::pair::Pair;
use crate::run::{NullTest, exit_text};
use crate::stats::{SILENCE_DB, Summary};
use crate::truth::{TruthScore, TruthSummary};
use std::collections::BTreeMap;
use std::fmt::Write;

/// The most checks a table of `report.md` lists; `report.json` has them all.
const MAX_CHECK_ROWS: usize = 200;
/// The most renders the render table of `report.md` lists.
const MAX_RENDER_ROWS: usize = 300;

fn f(x: f64, digits: usize) -> String {
    if x <= SILENCE_DB { "-inf".into() } else { format!("{x:.digits$}") }
}

fn opt(x: Option<f64>, digits: usize) -> String {
    x.map_or("-".into(), |v| f(v, digits))
}

/// `p50 / p95 / max` of `s`, to 0.1.
fn dist(s: &Summary) -> String {
    format!("{} / {} / {}", f(s.p50, 1), f(s.p95, 1), f(s.max, 1))
}

/// The first 12 digits of a digest, as reports print it (all of it, when shorter).
fn short(sha256: &str) -> &str {
    sha256.get(..12).unwrap_or(sha256)
}

/// One row of the ground-truth table.
pub(crate) struct TruthRow<'a> {
    /// The scenario's name.
    pub(crate) scenario: &'a str,
    /// The reference's score, when given.
    pub(crate) reference: Option<&'a TruthScore>,
    /// The score.
    pub(crate) score: &'a TruthScore,
}

/// Ground-truth table: a row per scenario, then pooled scores (beside the reference's, if given).
pub(crate) fn truth_table(rows: &[TruthRow<'_>], reference: Option<&TruthSummary>, pooled: &TruthSummary) -> String {
    let mut s = String::new();
    let both = reference.is_some();
    let pair = |r: Option<String>, c: String| if both { format!("{} / {c}", r.unwrap_or_default()) } else { c };
    let _ = writeln!(
        s,
        "| scenario | notes (true / found) | note F | onset F | onset p50 ms | pitch p50 / p95 / max ct | pitch bias ct | sibilant IoU | tuning err ct | BPM ratio | key |"
    );
    let _ = writeln!(s, "|---|---|---|---|---|---|---|---|---|---|---|");
    for &TruthRow { scenario: name, reference: r, score: c } in rows {
        let _ = writeln!(
            s,
            "| {name} | {} / {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c.n_truth,
            c.n_detected,
            pair(r.map(|r| f(r.f_measure, 3)), f(c.f_measure, 3)),
            pair(r.map(|r| f(r.onset_f_measure, 3)), f(c.onset_f_measure, 3)),
            f(c.onset_ms.p50, 1),
            pair(r.map(|r| dist(&r.pitch_cents)), dist(&c.pitch_cents)),
            f(c.pitch_bias_cents, 1),
            pair(r.map(|r| opt(r.sibilant_iou, 3)), opt(c.sibilant_iou, 3)),
            pair(r.map(|r| f(r.tuning_error_cents, 1)), f(c.tuning_error_cents, 1)),
            opt(c.bpm_ratio, 3),
            c.key_correct.map_or("-", |k| if k { "yes" } else { "no" }),
        );
    }
    let (r, c) = (reference, pooled);
    let _ = writeln!(
        s,
        "| **pooled ({} scenarios)** | | {} | {} | | {} | | {} | {} | | {} |",
        c.scenarios,
        pair(r.map(|r| f(r.mean_f_measure, 3)), f(c.mean_f_measure, 3)),
        pair(r.map(|r| f(r.mean_onset_f_measure, 3)), f(c.mean_onset_f_measure, 3)),
        pair(r.map(|r| dist(&r.pitch_cents)), dist(&c.pitch_cents)),
        pair(r.map(|r| f(r.mean_sibilant_iou, 3)), f(c.mean_sibilant_iou, 3)),
        pair(r.map(|r| f(r.mean_tuning_error_cents, 2)), f(c.mean_tuning_error_cents, 2)),
        c.keys_correct,
    );
    if both {
        s.push_str("\nPairs are `reference / candidate`.\n");
    }
    s
}

/// The row of render `r` of input `id`, with metrics `m`.
fn render_row(id: &str, r: &CaseReport, m: &RenderCmp) -> String {
    let null = |db: fn(&NullResidual) -> f64| m.null.as_ref().map_or_else(|| "n/a".to_string(), |n| f(db(n), 1));
    format!(
        "| {id} / {} | {}{} | {} | {} | {} / {} | {} / {} | {} | {} | {} |",
        r.case,
        r.status.as_str(),
        if r.masked.is_some() { format!(" (masked, {:.0} %)", 100.0 * m.covered) } else { String::new() },
        null(|n| n.db),
        null(|n| n.window_db),
        f(m.lsd_db_mean, 3),
        f(m.lsd_db_p95, 3),
        f(m.f0_cents.p50, 2),
        f(m.f0_cents.p95, 2),
        f(m.f0_voicing_mismatch, 3),
        f(m.loudness_diff_lu, 3),
        m.length_diff_frames,
    )
}

/// The intent checks of one metric of one case, over the inputs.
#[derive(Default)]
struct IntentTally {
    /// Inputs where it applies.
    applicable: usize,
    /// Inputs where each build passes.
    passes: Pair<usize>,
    /// Each build's values.
    values: Pair<Vec<f64>>,
}

/// `report.md` of a comparison.
pub(crate) fn markdown(r: &Report) -> String {
    let mut s = String::new();
    write_summary(&mut s, r);
    write_failed_checks(&mut s, r);
    if let Some(nf) = &r.noise_floor {
        write_noise_floor(&mut s, r, nf);
    }
    write_detection_table(&mut s, r);
    write_render_table(&mut s, r);
    write_input_null_table(&mut s, r);
    write_intent_table(&mut s, r);
    if let Some(t) = &r.truth {
        write_truth(&mut s, r, t);
    }
    s
}

/// The verdict, what was compared, and the headline numbers.
fn write_summary(s: &mut String, r: &Report) {
    let failed = r.checks.iter().filter(|c| !c.pass).count();
    let _ = writeln!(s, "# notebend-eval report\n");
    let _ = writeln!(
        s,
        "**Verdict: {}** ({} checks, {} failed)\n",
        if r.pass { "PASS" } else { "FAIL" },
        r.checks.len(),
        failed
    );
    let (rr, c) = (&r.reference, &r.candidate);
    let _ = writeln!(s, "* Reference: `{}` (sha256 `{}`), run in `{}`", rr.binary, short(&rr.sha256), rr.dir);
    let _ = writeln!(s, "* Candidate: `{}` (sha256 `{}`)", c.path, short(&c.sha256));
    let _ = writeln!(s, "* Thresholds: `{}`", r.thresholds_file);
    let _ = writeln!(
        s,
        "* Verdict: {}\n",
        r.noise_floor.as_ref().map_or("absolute limits only".to_string(), |n| format!("two-tier, noise floor of {n}"))
    );
    let d = &r.differences;
    let _ = writeln!(s, "## Summary\n");
    let _ = writeln!(
        s,
        "* **Agreement coverage** (fraction of the timeline covered by notes that match the reference within tolerance): **{:.2} %**",
        100.0 * r.agreement_coverage
    );
    let _ = writeln!(
        s,
        "* Differences of any size: **{}** — notes documents {}/{}, renders {}/{}, exit-code mismatches {}",
        d.total, d.notes, d.inputs, d.renders_differing, d.renders, d.exit_mismatches
    );
    let p = &r.pooled;
    let _ = writeln!(
        s,
        "* Detection, pooled over {} reference notes: {} decision flips; onset p50/p95/max {}/{}/{} ms; offset p95 {} ms; pitch p50/p95/max {}/{}/{} ct; key mismatches {}",
        p.notes,
        p.flips,
        f(p.onset_ms.p50, 2),
        f(p.onset_ms.p95, 2),
        f(p.onset_ms.max, 1),
        f(p.offset_ms.p95, 2),
        f(p.pitch_cents.p50, 2),
        f(p.pitch_cents.p95, 2),
        f(p.pitch_cents.max, 1),
        p.key_mismatches
    );
    if let Some(Pair { reference: rt, candidate: ct }) = &r.truth {
        let _ = writeln!(
            s,
            "* Ground truth (synthetic): note F {:.3} (reference {:.3}); pitch p95 {:.2} ct (reference {:.2}); sibilant IoU {:.3} (reference {:.3})",
            ct.mean_f_measure,
            rt.mean_f_measure,
            ct.pitch_cents.p95,
            rt.pitch_cents.p95,
            ct.mean_sibilant_iou,
            rt.mean_sibilant_iou
        );
    }
    let unscored: Vec<&str> =
        r.inputs.iter().filter(|i| i.truth_unavailable.is_some()).map(|i| i.id.as_str()).collect();
    if !unscored.is_empty() {
        let _ = writeln!(
            s,
            "* **Ground truth not scored** on {} synthetic inputs: the generator no longer produces the files the reference was run on (re-record the reference): {}",
            unscored.len(),
            unscored.join(", ")
        );
    }
    if !r.timings.is_empty() {
        let t: Vec<String> = r.timings.iter().map(|(k, v)| format!("{k} {v:.1} s")).collect();
        let _ = writeln!(s, "* Timings: {}", t.join(", "));
    }
}

/// The failing checks, worst first.
fn write_failed_checks(s: &mut String, r: &Report) {
    let failed: Vec<&Check> = r.checks.iter().filter(|c| !c.pass).collect();
    let _ = writeln!(s, "\n## Failed checks (worst first)\n");
    if failed.is_empty() {
        let _ = writeln!(s, "None.");
    } else {
        let _ = writeln!(s, "| check | scope | value | limit | note |\n|---|---|---|---|---|");
        write_check_rows(s, &failed);
    }
}

/// One table row per check, for the first [`MAX_CHECK_ROWS`] of `checks`.
fn write_check_rows(s: &mut String, checks: &[&Check]) {
    for c in checks.iter().take(MAX_CHECK_ROWS) {
        let _ =
            writeln!(s, "| {} | {} | {} | {} {} | {} |", c.check, c.scope, f(c.value, 3), c.op, f(c.limit, 3), c.note);
    }
    if checks.len() > MAX_CHECK_ROWS {
        let _ = writeln!(s, "\n… and {} more in report.json.", checks.len() - MAX_CHECK_ROWS);
    }
}

/// The noise-floor budgets used and the checks they tolerate.
fn write_noise_floor(s: &mut String, r: &Report, nf: &str) {
    let tol: Vec<_> = r.checks.iter().filter(|c| c.tolerated).collect();
    let _ = writeln!(s, "\n## Within the reference's noise floor\n");
    let _ = writeln!(
        s,
        "Two-tier verdict against the noise floor of {nf}. These checks fail their absolute limit but are within what the reference itself does under imperceptible perturbations of its input (see `eval/thresholds.toml`, `[noise_floor]`).\n"
    );
    let _ = writeln!(s, "| budget | value | limit | note |\n|---|---|---|---|");
    for c in r.checks.iter().filter(|c| matches!(c.check, CheckId::NoiseFloor { .. }) && c.value > 0.0) {
        let _ = writeln!(s, "| {} | {} | {} {} | {} |", c.check, f(c.value, 0), c.op, f(c.limit, 0), c.note);
    }
    if tol.is_empty() {
        let _ = writeln!(s, "\nNo check needed the noise floor.");
    } else {
        let _ = writeln!(s, "\n| tolerated check | scope | value | absolute limit | note |\n|---|---|---|---|---|");
        write_check_rows(s, &tol);
    }
}

/// The inputs whose detection differs, worst first.
fn write_detection_table(s: &mut String, r: &Report) {
    let _ = writeln!(s, "\n## Detection vs reference (worst first)\n");
    let mut det: Vec<_> = r.inputs.iter().filter(|i| !i.notes_identical).collect();
    det.sort_by(|a, b| {
        let (ka, kb) = (detection_severity(a), detection_severity(b));
        kb.0.cmp(&ka.0).then(kb.1.total_cmp(&ka.1)).then(kb.2.total_cmp(&ka.2))
    });
    if det.is_empty() {
        let _ = writeln!(s, "All {} notes documents are identical to the reference's.", r.inputs.len());
        return;
    }
    let _ = writeln!(
        s,
        "| input | notes ref → cand | flips | coverage | onset p95 / max ms | offset p95 ms | pitch p95 / max ct | flags | context | first flip |\n|---|---|---|---|---|---|---|---|---|---|"
    );
    for i in det {
        let _ = writeln!(s, "{}", detection_row(i));
    }
}

/// How far `i`'s detection is from the reference's, larger first in each: flips, lost coverage,
/// then the largest move (ms and cents weigh alike: a frame is ~2 ms, the pitch step 1 ct). An
/// input without a comparison is the farthest.
fn detection_severity(i: &InputReport) -> (usize, f64, f64) {
    i.detection.as_ref().map_or((usize::MAX, 0.0, 0.0), |d| {
        (d.flips, -d.coverage, d.onset_ms.max.max(d.offset_ms.max).max(d.pitch_cents.max))
    })
}

/// The row of `i` in the detection table.
fn detection_row(i: &InputReport) -> String {
    let Some(dd) = &i.detection else {
        let e = &i.notes_exit;
        return format!("| {} | exit {} → {} | | | | | | | | |", i.id, exit_text(e.reference), exit_text(e.candidate));
    };
    let flags: Vec<String> = dd.flag_disagreements.iter().map(|(k, v)| format!("{k}×{v}")).collect();
    format!(
        "| {} | {} → {} | {} | {:.1} % | {} / {} | {} | {} / {} | {} | {} | {} |",
        i.id,
        dd.n_ref,
        dd.n_cand,
        dd.flips,
        100.0 * dd.coverage,
        f(dd.onset_ms.p95, 2),
        f(dd.onset_ms.max, 1),
        f(dd.offset_ms.p95, 2),
        f(dd.pitch_cents.p95, 2),
        f(dd.pitch_cents.max, 1),
        flags.join(" "),
        i.context.as_ref().map_or(String::new(), context_cell),
        dd.flip_examples.first().map_or("", String::as_str),
    )
}

/// How the musical context differs, in a cell of the detection table.
fn context_cell(c: &ContextCmp) -> String {
    if c.identical {
        return "same".into();
    }
    format!(
        "tuning Δ{} ct, BPM ×{}, key {}",
        f(c.tuning_cents, 2),
        opt(c.bpm_ratio, 4),
        if c.key_equal { "same".to_string() } else { format!("{:?} → {:?}", c.key_ref, c.key_cand) }
    )
}

/// Renders that differ, worst first: failures first, then by null residual (or band LSD without
/// the reference's samples).
fn write_render_table(s: &mut String, r: &Report) {
    let _ = writeln!(s, "\n## Renders vs reference (worst first)\n");
    // (failed, how far from the reference), row.
    let mut rows: Vec<((bool, f64), String)> = Vec::new();
    for i in &r.inputs {
        for c in &i.renders {
            if let Some(m) = c.masked.as_ref().or(c.metrics.as_ref()) {
                let distance = m.null.map_or(m.lsd_db_mean, |n| n.db);
                rows.push(((false, distance), render_row(&i.id, c, m)));
            } else if c.status == CaseStatus::Failed {
                rows.push((
                    (true, 0.0),
                    format!(
                        "| {} / {} | exit {} → {} | | | | | | | |",
                        i.id,
                        c.case,
                        exit_text(c.exit.reference),
                        exit_text(c.exit.candidate)
                    ),
                ));
            }
        }
    }
    rows.sort_by(|(a, _), (b, _)| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    if rows.is_empty() {
        let _ = writeln!(s, "All {} renders are bit-identical to the reference's.", r.differences.renders);
    } else {
        let _ = writeln!(
            s,
            "`attributed` renders come from inputs whose detection differs; only their masked metrics (over the notes both detections agree on) are held to the thresholds, and only for note-local cases.\n"
        );
        let _ = writeln!(
            s,
            "| input / case | status | null dB | worst 100 ms dB | LSD mean / p95 dB | f0 p50 / p95 ct | voicing mismatch | loudness Δ LU | length Δ |\n|---|---|---|---|---|---|---|---|---|"
        );
        for (_, row) in rows.iter().take(MAX_RENDER_ROWS) {
            let _ = writeln!(s, "{row}");
        }
        if rows.len() > MAX_RENDER_ROWS {
            let _ = writeln!(s, "\n… and {} more in report.json.", rows.len() - MAX_RENDER_ROWS);
        }
    }
}

/// Each build's identity render in the input's own format against the input, where either fails
/// (`identity.input_*`), worst first.
fn write_input_null_table(s: &mut String, r: &Report) {
    let nulls: Vec<&InputReport> =
        r.inputs.iter().filter(|i| i.input_null.reference.is_some() || i.input_null.candidate.is_some()).collect();
    if nulls.is_empty() {
        return;
    }
    let passes = |n: &Option<NullTest>| n.as_ref().map(|n| input_null_passes(n, &r.thresholds));
    let count = |side: &dyn Fn(&InputReport) -> &Option<NullTest>| {
        let measured: Vec<bool> = nulls.iter().filter_map(|i| passes(side(i))).collect();
        format!("{} of {}", measured.iter().filter(|p| **p).count(), measured.len())
    };
    let _ = writeln!(s, "\n## Identity render vs its input\n");
    let _ = writeln!(
        s,
        "The unedited render at the input's own rate and channels, in float samples, nulled against the input itself. Its checks (`identity.input_*`) are absolute: no reference is in the verdict and the noise floor never relaxes them. Within the limits: candidate {}, reference {} of the inputs each measured.\n",
        count(&|i| &i.input_null.candidate),
        count(&|i| &i.input_null.reference)
    );
    let mut rows: Vec<&InputReport> = nulls
        .into_iter()
        .filter(|i| passes(&i.input_null.reference) == Some(false) || passes(&i.input_null.candidate) == Some(false))
        .collect();
    if rows.is_empty() {
        let _ = writeln!(s, "Every measured identity render nulls against its input.");
        return;
    }
    let worst = |n: &Option<NullTest>| match n {
        Some(Ok(n)) => n.db,
        Some(Err(_)) => f64::INFINITY,
        None => f64::NEG_INFINITY,
    };
    rows.sort_by(|a, b| worst(&b.input_null.candidate).total_cmp(&worst(&a.input_null.candidate)));
    let cell = |n: &Option<NullTest>| match n {
        Some(Ok(n)) => {
            format!("{} / {} (at {:.2} s) / {}", f(n.db, 1), f(n.window_db, 1), n.window_at_s, n.length_diff_frames)
        }
        Some(Err(e)) => format!("unmeasurable: {e}"),
        None => "-".into(),
    };
    let _ = writeln!(
        s,
        "| input | reference null / worst 100 ms dB / length Δ | candidate null / worst 100 ms dB / length Δ |\n|---|---|---|"
    );
    for i in rows {
        let _ = writeln!(s, "| {} | {} | {} |", i.id, cell(&i.input_null.reference), cell(&i.input_null.candidate));
    }
}

/// The intent checks per case and metric, and where the reference misses its own.
fn write_intent_table(s: &mut String, r: &Report) {
    let _ = writeln!(s, "\n## Render vs intent\n");
    let _ = writeln!(
        s,
        "Each edit is checked on the output alone with the independent YIN tracker, against the same build's unedited render (or the input, for `identity`). Counts are inputs where the check applies; a candidate also passes when it is no worse than the reference by the margin in the thresholds.\n"
    );
    let _ = writeln!(
        s,
        "| case | metric | applicable | reference passes | candidate passes | reference median | candidate median |\n|---|---|---|---|---|---|---|"
    );
    let IntentTallies { by_check, reference_misses } = IntentTallies::of(r);
    for ((case, name), t) in &by_check {
        let _ = writeln!(
            s,
            "| {case} | {name} | {} | {} | {} | {} | {} |",
            t.applicable,
            t.passes.reference,
            t.passes.candidate,
            opt(crate::stats::median(&t.values.reference), 3),
            opt(crate::stats::median(&t.values.candidate), 3)
        );
    }
    if !reference_misses.is_empty() {
        let _ = writeln!(
            s,
            "\n<details><summary>Where the reference itself misses its intent ({})</summary>\n",
            reference_misses.len()
        );
        for l in &reference_misses {
            let _ = writeln!(s, "* {l}");
        }
        let _ = writeln!(s, "\n</details>");
    }
}

/// The intent checks of every render the candidate's check applies to.
struct IntentTallies<'a> {
    /// By case and metric.
    by_check: BTreeMap<(&'a str, IntentMetric), IntentTally>,
    /// The reference's metrics that miss their limit, described.
    reference_misses: Vec<String>,
}

impl<'a> IntentTallies<'a> {
    fn of(r: &'a Report) -> IntentTallies<'a> {
        let mut by_check: BTreeMap<(&str, IntentMetric), IntentTally> = BTreeMap::new();
        let mut reference_misses = Vec::new();
        for i in &r.inputs {
            for c in &i.renders {
                let (Some(a), Some(b)) = (&c.intent_ref, c.intent_cand.as_ref().and_then(IntentScore::applied)) else {
                    continue;
                };
                let reference = a.applied().map_or(&[][..], |a| &a.metrics);
                for m in &b.metrics {
                    let e = by_check.entry((&c.case, m.name)).or_default();
                    e.applicable += 1;
                    e.passes.candidate += usize::from(m.pass());
                    e.values.candidate.push(m.value);
                    let Some(x) = reference.iter().find(|x| x.name == m.name) else { continue };
                    e.passes.reference += usize::from(x.pass());
                    e.values.reference.push(x.value);
                    if !x.pass() {
                        reference_misses.push(format!(
                            "{} / {}: {} = {} (limit {} {})",
                            i.id,
                            c.case,
                            x.name,
                            f(x.value, 3),
                            x.op,
                            f(x.limit, 3)
                        ));
                    }
                }
            }
        }
        IntentTallies { by_check, reference_misses }
    }
}

/// The ground-truth table of the synthetic scenarios.
fn write_truth(s: &mut String, r: &Report, t: &Pair<TruthSummary>) {
    let _ = writeln!(s, "\n## Ground truth (synthetic scenarios)\n");
    let rows: Vec<TruthRow> = r
        .inputs
        .iter()
        .filter_map(|i| {
            let t = i.truth.as_ref()?;
            let scenario = i.kind.name_of(&i.id);
            Some(TruthRow { scenario, reference: Some(&t.reference), score: &t.candidate })
        })
        .collect();
    s.push_str(&truth_table(&rows, Some(&t.reference), &t.candidate));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::fixtures;
    use crate::run::MatrixCase;

    /// The rows of the render table, by `input / case`, in their order.
    fn render_rows(md: &str) -> Vec<String> {
        let table = md.split("## Renders vs reference").nth(1).unwrap().split("\n## ").next().unwrap();
        table
            .lines()
            .filter(|l| l.starts_with("| ") && !l.starts_with("| input / case"))
            .map(|l| l.split(" | ").next().unwrap().trim_start_matches("| ").to_string())
            .collect()
    }

    #[test]
    fn the_render_table_lists_failures_then_the_worst_renders_first() {
        // As the golden data compares them: no null residual (no reference samples).
        let golden = |lsd: f64| RenderCmp { lsd_db_mean: lsd, ..RenderCmp::default() };
        let mut a = fixtures::input("cases.a");
        a.renders = vec![
            fixtures::render(MatrixCase::PitchUp3, golden(0.2)),
            fixtures::render(MatrixCase::Drift0, golden(0.9)),
        ];
        let mut failed = fixtures::render(MatrixCase::Leveling, RenderCmp::default());
        (failed.status, failed.exit, failed.metrics) = (CaseStatus::Failed, Pair::new(Some(0), Some(5)), None);
        a.renders.push(failed);
        let rows = render_rows(&markdown(&fixtures::report(vec![a])));
        assert_eq!(rows, ["cases.a / leveling", "cases.a / drift0", "cases.a / pitch_up3"]);
    }

    #[test]
    fn synthetic_inputs_without_ground_truth_are_named() {
        let mut a = fixtures::input("synth.staccato");
        a.truth_unavailable = Some("synth.staccato: the generator no longer produces this file".into());
        let md = markdown(&fixtures::report(vec![a, fixtures::input("synth.bass_scale")]));
        assert!(md.contains("* **Ground truth not scored** on 1 synthetic inputs: the generator no longer produces the files the reference was run on (re-record the reference): synth.staccato\n"), "{md}");
        assert!(!markdown(&fixtures::report(vec![fixtures::input("synth.bass_scale")])).contains("not scored"));
    }

    #[test]
    fn a_short_digest_is_printed_whole() {
        let mut r = fixtures::report(Vec::new());
        r.candidate.sha256 = "a07c".into();
        let md = markdown(&r);
        assert!(md.contains("(sha256 `a07c`)") && md.contains("(sha256 `000000000000`)"), "{md}");
    }

    #[test]
    fn the_detection_table_lists_the_differing_inputs_worst_first() {
        use crate::detect_cmp::{ContextCmp, DetectionCmp};
        let differing = |id: &str, flips: usize| {
            let mut i = fixtures::input(id);
            i.notes_identical = false;
            i.detection = Some(DetectionCmp {
                n_ref: 10,
                n_cand: 11,
                flips,
                coverage: 0.875,
                flag_disagreements: [("breathy".to_string(), 2)].into(),
                flip_examples: vec!["first".into(), "second".into()],
                ..DetectionCmp::default()
            });
            i.context =
                Some(ContextCmp { tuning_cents: 1.5, key_ref: Some("C Major".into()), ..ContextCmp::default() });
            i
        };
        let mut failed = fixtures::input("corpus.c");
        (failed.notes_identical, failed.notes_exit) = (false, Pair::new(Some(0), Some(3)));
        let mut same_context = differing("corpus.a", 1);
        same_context.context = Some(ContextCmp { identical: true, ..ContextCmp::default() });
        let md = markdown(&fixtures::report(vec![same_context, differing("corpus.b", 4), failed]));
        let table =
            md.split("## Detection vs reference (worst first)\n\n").nth(1).unwrap().split("\n\n").next().unwrap();
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert_eq!(
            rows,
            [
                "| corpus.c | exit 0 → 3 | | | | | | | | |",
                "| corpus.b | 10 → 11 | 4 | 87.5 % | 0.00 / 0.0 | 0.00 | 0.00 / 0.0 | breathy×2 | tuning Δ1.50 ct, BPM ×-, \
                 key Some(\"C Major\") → None | first |",
                "| corpus.a | 10 → 11 | 1 | 87.5 % | 0.00 / 0.0 | 0.00 | 0.00 / 0.0 | breathy×2 | same | first |",
            ]
        );
    }

    #[test]
    fn the_intent_table_counts_passes_per_case_and_metric() {
        use crate::intent::{Applied, Metric};
        use crate::thresholds::Op;
        let scored = |values: &[(IntentMetric, f64)]| {
            let metrics = values.iter().map(|&(name, value)| Metric { name, value, limit: 5.0, op: Op::AtMost });
            Some(IntentScore::Applied(Applied { metrics: metrics.collect(), ..Applied::default() }))
        };
        let shifted = |id: &str, reference: f64, candidate: f64| {
            let mut i = fixtures::input(id);
            let mut r = fixtures::render(MatrixCase::PitchUp3, RenderCmp::default());
            r.intent_ref = scored(&[(IntentMetric::MedianErrorCents, reference), (IntentMetric::NotesWithin10ct, 1.0)]);
            r.intent_cand = scored(&[(IntentMetric::MedianErrorCents, candidate)]);
            i.renders.push(r);
            i
        };
        let mut skipped = shifted("corpus.c", 1.0, 1.0);
        skipped.renders[0].intent_cand = Some(IntentScore::Skipped("only 0.10 s voiced".into()));
        let md =
            markdown(&fixtures::report(vec![shifted("corpus.a", 1.0, 2.0), shifted("corpus.b", 7.0, 4.0), skipped]));
        let table = md.split("## Render vs intent\n").nth(1).unwrap();
        assert!(
            table.ends_with(
                "|---|---|---|---|---|---|---|\n\
                 | pitch_up3 | median_error_cents | 2 | 1 | 2 | 4.000 | 3.000 |\n\
                 \n<details><summary>Where the reference itself misses its intent (1)</summary>\n\n\
                 * corpus.b / pitch_up3: median_error_cents = 7.000 (limit <= 5.000)\n\
                 \n</details>\n"
            ),
            "{table}"
        );
    }
}
