//! `notebend-eval golden` and `golden-compare`.

use crate::cli::{GoldenArgs, GoldenCompareArgs};
use crate::{golden, noise_floor};
use std::process::ExitCode;

/// `golden`: writes the golden data from a reference build.
pub(crate) fn record(args: &GoldenArgs) -> Result<ExitCode, String> {
    let GoldenArgs { bin, reference, out, jobs } = args;
    let summary = golden::record(bin.as_deref(), reference.as_deref(), out, jobs.get())?;
    eprintln!("eval: golden: {summary}");
    Ok(ExitCode::SUCCESS)
}

/// `golden-compare`: compares a candidate with the golden data, as the golden tests do.
pub(crate) fn compare(args: &GoldenCompareArgs) -> Result<ExitCode, String> {
    let GoldenCompareArgs { candidate_bin, out, golden, strict, jobs } = args;
    let opts = golden::Options {
        golden: golden.clone(),
        noise_floor: (!strict).then(noise_floor::default_summary_path),
        jobs: jobs.get(),
        ..golden::Options::default()
    };
    let v = golden::compare(candidate_bin, out, &opts)?;
    eprintln!("eval: {}", v.summary());
    Ok(if v.pass { ExitCode::SUCCESS } else { ExitCode::from(1) })
}
