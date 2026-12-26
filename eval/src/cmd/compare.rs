//! `notebend-eval compare`.

use crate::cli::CompareArgs;
use crate::thresholds::Thresholds;
use crate::{compare, noise_floor, report, run};
use notebend_testkit::fsx;
use std::process::ExitCode;
use std::time::Instant;

/// `compare`: runs a candidate on the reference's inputs and holds it to the thresholds.
pub(crate) fn run(args: &CompareArgs) -> Result<ExitCode, String> {
    let CompareArgs { reference, candidate_bin: cand_bin, out, thresholds, only, keep_wavs, .. } = args;
    let jobs = args.jobs.get();
    let th = Thresholds::read(thresholds)?;
    let refr = super::selected(run::RunRecord::read(reference)?, only)?;
    let nf = match (!args.strict).then_some(args.noise_floor.as_path()) {
        Some(p) if p.exists() => {
            noise_floor::NoiseFloorSummary::read_for(p, &refr.binary_sha256, &format!("{}'s", reference.display()))?
        }
        Some(p) => {
            eprintln!("eval: no {}; every check is held to its absolute limit", p.display());
            None
        }
        None => None,
    };
    let inputs = super::reference_inputs(&refr)?;
    let t = Instant::now();
    let ref_run = compare::RefRun { record: &refr, dir: reference };
    let cand_dir = out.join("candidate");
    let cand = compare::Candidate { bin: cand_bin, dir: &cand_dir, jobs, keep_wavs: *keep_wavs };
    let (cand, reports) = compare::measure(ref_run, &cand, &inputs, &th)?;
    let wall = t.elapsed().as_secs_f64();
    let mut rep = compare::report(ref_run, &cand, reports, &th, thresholds);
    if let Some(nf) = &nf {
        noise_floor::apply(&mut rep, nf, &th);
    }
    rep.timings.insert("reference run (recorded)".into(), refr.wall_s);
    rep.timings.insert("candidate run and metrics".into(), wall);
    fsx::write_json(&out.join("report.json"), &rep)?;
    fsx::write(&out.join("report.md"), report::markdown(&rep))?;
    let failed = rep.checks.iter().filter(|c| !c.pass).count();
    let unscored = rep.inputs.iter().filter(|i| i.truth_unavailable.is_some()).count();
    if unscored > 0 {
        eprintln!(
            "eval: the ground truth of {unscored} synthetic inputs is not scored: the generator no longer produces the reference's files"
        );
    }
    eprintln!(
        "eval: {}: {} checks, {failed} failed; {} differences (notes {}, renders {}, exit codes {}); coverage {:.2} %; candidate run and metrics {wall:.1} s; {}",
        if rep.pass { "PASS" } else { "FAIL" },
        rep.checks.len(),
        rep.differences.total,
        rep.differences.notes,
        rep.differences.renders_differing,
        rep.differences.exit_mismatches,
        100.0 * rep.agreement_coverage,
        out.join("report.md").display()
    );
    Ok(if rep.pass { ExitCode::SUCCESS } else { ExitCode::from(1) })
}
