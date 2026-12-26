//! The build's notes against hand-annotated singing, scored by `notebend_eval::accuracy` on the
//! `voiced` reading (no sibilant head or tail, as annotators start a note where voicing starts),
//! pooled over all notes. Development sets only: Molina et al. (ISMIR 2014, `$NOTEBEND_MOLINA_DIR`)
//! and the Children's Song Dataset's Korean songs (`$NOTEBEND_CSD_DIR`).
//!
//! CSD English is never scored here: it is held out for one final judgment (`eval/REFERENCE.md`).
//! The datasets are not in git; a missing one makes its test pass without checking.
//!
//! # The floors
//!
//! COnPOff, COnP and COn (F-measures at 50 ms), the merged, split and spurious shares, and the
//! octave errors, next to `reference-v1`'s values. Margins: 0.01 F-measure, 1 point per share.
//!
//! `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.

use notebend_eval::accuracy::{self, SingingDevSet, SingingScores};
use notebend_testkit::floors::Floors;
use notebend_testkit::{ScratchDir, candidate_bin};
use std::path::PathBuf;

/// The floors of one set: COnPOff, COnP and COn at least; merged, split and spurious shares and
/// octave errors at most.
struct Limits {
    conpoff: f64,
    conp: f64,
    con: f64,
    merged: f64,
    split: f64,
    spurious: f64,
    octave_errors: usize,
}

/// Molina, `reference-v1`: COnPOff 0.5286, COnP 0.7236, COn 0.7780; merged 15.41 %, split 3.85 %,
/// spurious 2.14 %; 3 octave errors.
const MOLINA: Limits =
    Limits { conpoff: 0.518, conp: 0.713, con: 0.768, merged: 0.165, split: 0.049, spurious: 0.032, octave_errors: 6 };

/// CSD Korean, `reference-v1`: COnPOff 0.5423, COnP 0.7557, COn 0.7965; merged 10.07 %, split 2.17
/// %, spurious 0.44 %; no octave error.
const CSD_KOREAN: Limits =
    Limits { conpoff: 0.532, conp: 0.745, con: 0.786, merged: 0.111, split: 0.032, spurious: 0.015, octave_errors: 3 };

/// The set's directory: `$var`, or the default the dataset code reads.
fn data_dir(set: SingingDevSet, var: &str) -> PathBuf {
    std::env::var_os(var).map_or_else(|| set.default_dir(), PathBuf::from)
}

fn check(set: SingingDevSet, var: &str, recordings: usize, l: &Limits) {
    let data = data_dir(set, var);
    if !data.is_dir() {
        eprintln!(
            "singing truth ({}): SKIPPED, nothing checked: no {} (the dataset is local; set {var} to its directory)",
            set.name(),
            data.display()
        );
        return;
    }
    let dir = ScratchDir::new("singing-truth");
    let bin = candidate_bin(env!("CARGO_BIN_EXE_notebend"));
    let s: SingingScores = accuracy::singing_truth_dev(&bin, set, &data, &dir)
        .unwrap_or_else(|e| panic!("singing truth ({}): {e}", set.name()));
    let mut f =
        Floors::new(if set == SingingDevSet::Molina { "singing truth (molina)" } else { "singing truth (csd-ko)" });
    f.check(s.recordings == recordings && s.failed == 0, || {
        format!("{} recordings ({} failed), not {recordings}", s.recordings, s.failed)
    });
    eprintln!("{}: {} annotated notes, {} transcribed", set.name(), s.n_ref, s.n_est);
    f.at_least("COnPOff", s.conpoff, l.conpoff);
    f.at_least("COnP", s.conp, l.conp);
    f.at_least("COn", s.con, l.con);
    f.at_most("merged", s.merged, l.merged);
    f.at_most("split", s.split, l.split);
    f.at_most("spurious", s.spurious, l.spurious);
    f.at_most("octave errors", s.octave_errors as f64, l.octave_errors as f64);
    f.assert();
}

#[test]
fn molina_meets_the_singing_floors() {
    check(SingingDevSet::Molina, "NOTEBEND_MOLINA_DIR", 38, &MOLINA);
}

#[test]
#[ignore = "local data, about 6 s (run with --include-ignored)"]
fn csd_korean_meets_the_singing_floors() {
    check(SingingDevSet::CsdKorean, "NOTEBEND_CSD_DIR", 100, &CSD_KOREAN);
}
