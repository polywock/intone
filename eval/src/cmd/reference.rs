//! `notebend-eval reference`.

use super::truth;
use crate::cli::ReferenceArgs;
use crate::compare;
use crate::run;
use crate::thresholds::Thresholds;
use std::process::ExitCode;
use std::time::Instant;

/// `reference`: runs the reference build over the selected inputs and the render matrix.
pub(crate) fn run(args: &ReferenceArgs) -> Result<ExitCode, String> {
    let ReferenceArgs { bin, out, select, jobs } = args;
    let t = Instant::now();
    notebend_testkit::fsx::create_dir_all(out)?;
    let l = run::Layout::new(out);
    let inputs = super::inputs(select, &l.synth_dir())?;
    let prep = t.elapsed().as_secs_f64();
    let rec = run::execute(bin, out, &inputs, &run::matrix(), jobs.get())?;
    let th = Thresholds::committed()?;
    truth::write_alone(out, &truth::scores(&rec, out, &th)?)?;
    let renders: usize = rec.inputs.iter().map(|i| i.renders.len()).sum();
    let failed = rec.inputs.iter().flat_map(|i| i.renders.values()).filter(|r| !r.outcome.succeeded()).count();
    eprintln!(
        "eval: reference: {} inputs, {renders} renders ({failed} refused) in {:.1} s (+{prep:.1} s writing the synthetic inputs); {}",
        rec.inputs.len(),
        rec.wall_s,
        out.join("run.json").display()
    );
    // What `compare` holds every candidate to, absolutely: the reference's own value is only reported.
    let nulls: Vec<(&str, &run::NullTest)> =
        rec.inputs.iter().filter_map(|i| Some((i.input.id.as_str(), &i.input_null.as_ref()?.null))).collect();
    let failing: Vec<String> = nulls
        .iter()
        .filter(|(_, n)| !compare::input_null_passes(n, &th))
        .map(|(id, n)| match n {
            Ok(n) => {
                format!("{id} ({:.1} dB, worst 100 ms {:.1} dB, length Δ {})", n.db, n.window_db, n.length_diff_frames)
            }
            Err(e) => format!("{id} ({e})"),
        })
        .collect();
    eprintln!(
        "eval: reference: the identity render nulls against its input on {} of {} inputs{}",
        nulls.len() - failing.len(),
        nulls.len(),
        if failing.is_empty() { String::new() } else { format!("; not on {}", failing.join(", ")) }
    );
    Ok(ExitCode::SUCCESS)
}
