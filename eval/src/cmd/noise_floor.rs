//! `notebend-eval noise-floor`.

use crate::cli::NoiseFloorArgs;
use crate::thresholds::Thresholds;
use crate::{compare, noise_floor, run};
use notebend_testkit::fsx;
use std::process::ExitCode;
use std::time::Instant;

/// `noise-floor`: measures the reference's own noise floor and writes its summary.
pub(crate) fn run(args: &NoiseFloorArgs) -> Result<ExitCode, String> {
    let NoiseFloorArgs { bin, reference, out, summary, thresholds, only, .. } = args;
    let opts = noise_floor::Options {
        seeds: args.seeds,
        holdout: args.holdout,
        rms_dbfs: args.rms_dbfs,
        extras: !args.no_extras,
        jobs: args.jobs.get(),
    };
    let record = args.record.clone().unwrap_or_else(|| reference.join("noise_floor.json"));
    let t = Instant::now();
    let th = Thresholds::read(thresholds)?;
    let refr = super::selected(run::RunRecord::read(reference)?, only)?;
    if run::file_sha256(bin)? != refr.binary_sha256 {
        return Err(format!("{}: not the binary that wrote {}", bin.display(), reference.display()));
    }
    let inputs = super::reference_inputs(&refr)?;
    fsx::create_dir_all(out)?;
    let ref_run = compare::RefRun { record: &refr, dir: reference };
    let (runs, sum) = noise_floor::measure(bin, ref_run, &inputs, out, &th, thresholds, &opts)?;
    let full = serde_json::json!({"summary": &sum, "runs": &runs});
    fsx::write_json(&record, &full)?;
    fsx::write_json(summary, &sum)?;
    let control_ok = runs
        .iter()
        .map(|r| &r.verdict)
        .filter(|r| r.role == noise_floor::Role::Control)
        .all(|r| r.differences == noise_floor::RunDifferences::default());
    let held_ok = runs
        .iter()
        .map(|r| &r.verdict)
        .filter(|r| matches!(r.role, noise_floor::Role::Calibration | noise_floor::Role::Holdout))
        .all(|r| r.calibrated_pass == Some(true));
    for r in runs.iter().map(|r| &r.verdict) {
        eprintln!(
            "eval: noise-floor: {:<10} {:<12} strict {} ({} failed), calibrated {}",
            r.name,
            format!("{:?}", r.role),
            if r.strict_pass { "PASS" } else { "FAIL" },
            r.strict_failed,
            match r.calibrated_pass {
                Some(true) => "PASS".to_string(),
                Some(false) => format!("FAIL ({})", r.calibrated_failures.join("; ")),
                None => "-".into(),
            }
        );
    }
    eprintln!(
        "eval: noise-floor: control {}, calibration and held-out runs {}; {:.1} s; {} and {}",
        if control_ok { "identical" } else { "DIFFERS" },
        if held_ok { "pass" } else { "FAIL" },
        t.elapsed().as_secs_f64(),
        summary.display(),
        record.display()
    );
    Ok(if control_ok && held_ok { ExitCode::SUCCESS } else { ExitCode::from(1) })
}
