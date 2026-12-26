//! The commands of `notebend-eval` ([`crate::cli`] parses their arguments).

pub(crate) mod compare;
pub(crate) mod golden;
pub(crate) mod noise_floor;
pub(crate) mod notes_consistency;
pub(crate) mod onset_truth;
pub(crate) mod reference;
pub(crate) mod singing_truth;
pub(crate) mod tempo_consistency;
pub(crate) mod tempo_truth;
pub(crate) mod truth;
pub(crate) mod variation;

use crate::cli::Selection;
use crate::run;
use std::path::Path;

/// The inputs `sel` selects (the synthetic ones written into `synth_dir`).
pub(crate) fn inputs(sel: &Selection, synth_dir: &Path) -> Result<Vec<run::InputRec>, String> {
    let mut v = Vec::new();
    if !sel.no_corpus {
        v.extend(run::corpus_inputs(&sel.corpus)?);
    }
    if !sel.no_cases {
        v.extend(run::case_inputs()?);
    }
    if !sel.no_synth {
        v.extend(run::synth_inputs(synth_dir)?);
    }
    if !sel.only.is_empty() {
        v.retain(|i| sel.only.iter().any(|o| i.id.contains(o.as_str())));
    }
    if v.is_empty() {
        return Err("no inputs selected".into());
    }
    Ok(v)
}

/// The reference run's inputs, after checking that every file is still there and unchanged.
fn reference_inputs(refr: &run::RunRecord) -> Result<Vec<run::InputRec>, String> {
    refr.inputs
        .iter()
        .map(|i| {
            let sha = run::file_sha256(&i.input.path)?;
            if sha != i.input.sha256 {
                return Err(format!("{}: {} changed since the reference run", i.input.id, i.input.path.display()));
            }
            Ok(i.input.clone())
        })
        .collect()
}

/// `refr` restricted to the inputs whose id contains one of `only` (all when empty).
pub(crate) fn selected(mut refr: run::RunRecord, only: &[String]) -> Result<run::RunRecord, String> {
    if !only.is_empty() {
        refr.inputs.retain(|i| only.iter().any(|o| i.input.id.contains(o.as_str())));
        if refr.inputs.is_empty() {
            return Err("no reference inputs selected".into());
        }
    }
    Ok(refr)
}
