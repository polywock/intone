//! The build against the frozen reference on the test inputs, through the golden data in
//! `testdata/golden/`.
//!
//! Runs `notebend-eval compare`'s code (`notebend_eval::golden`), with its commands, thresholds
//! (`eval/thresholds.toml`) and noise-floor verdict. A build `compare` accepts passes here on every
//! platform. `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.
//!
//! By default the inputs of `cases.json` and its fast clips; `--include-ignored` adds the other
//! clips.

use notebend_eval::{NoiseFloor, golden};
use notebend_testkit::{ScratchDir, candidate_bin, cases};
use serde_json::Value;

/// Compares the build with the golden data on `names`, and checks that every recorded render of
/// them was compared.
fn compare(tag: &str, names: &[&str]) {
    let dir = ScratchDir::new(tag);
    let only: Vec<String> = names.iter().map(|n| format!("cases.{n}")).collect();
    let opts = golden::Options { only: only.clone(), ..golden::Options::default() };
    let v = golden::compare(&candidate_bin(env!("CARGO_BIN_EXE_notebend")), &dir, &opts)
        .unwrap_or_else(|e| panic!("golden: {e}"));
    eprintln!("{}", v.summary());
    assert!(v.pass, "{}\n(the full report: {})", v.summary(), v.report.display());
    // `only` selects by substring: no other input's id may contain a selected one.
    let selected = |i: &&Value| only.iter().any(|o| format!("cases.{}", i["name"].as_str().unwrap()).contains(o));
    let g = reference();
    let records: Vec<&Value> = g["inputs"].as_array().unwrap().iter().filter(selected).collect();
    assert_eq!(records.len(), names.len(), "one golden record per selected input");
    let golden_renders: usize = records.iter().map(|i| i["renders"].as_object().unwrap().len()).sum();
    assert_eq!(v.renders, golden_renders, "every recorded render was compared");
}

#[test]
fn the_build_matches_the_reference_on_the_test_inputs() {
    let m = cases::manifest();
    let names: Vec<&str> = m.inputs.iter().chain(m.clips.iter().filter(|c| c.fast)).map(|i| i.name.as_str()).collect();
    compare("golden", &names);
}

#[test]
#[ignore = "slow: the clips that are not fast (run with --include-ignored)"]
fn the_build_matches_the_reference_on_the_slow_clips() {
    let names: Vec<&str> = cases::manifest().clips.iter().filter(|c| !c.fast).map(|c| c.name.as_str()).collect();
    compare("golden-clips", &names);
}

fn reference() -> Value {
    cases::read_json(&golden::default_dir().join("reference.json"))
}

/// Covers every input and render case of `cases.json` (inputs longer than
/// [`golden::MAX_MEASURED_S`] by detection alone), from the frozen reference.
#[test]
fn the_golden_data_covers_the_test_cases() {
    let g = reference();
    let nf = NoiseFloor::read().unwrap();
    assert_eq!(
        g["binary_sha256"],
        nf.reference_sha256(),
        "the golden data and the noise floor must come from one reference binary (after promoting one, measure its noise floor: notebend-eval noise-floor)"
    );
    let m = cases::manifest();
    let inputs = g["inputs"].as_array().unwrap();
    assert_eq!(inputs.len(), m.listed().count(), "one golden record per input and clip of cases.json");
    for inp in m.all_inputs().chain(&m.absent) {
        let r =
            inputs.iter().find(|r| r["name"] == inp.name.as_str()).unwrap_or_else(|| panic!("no golden {}", inp.name));
        assert_eq!(r["sha256"], inp.sha256.as_str(), "{}: the input changed; regenerate the golden data", inp.name);
        assert_eq!(r["notes"]["exit"], 0, "{}: the reference detects it", inp.name);
        let notes = cases::read_json(&golden::default_dir().join("notes").join(format!("{}.json", inp.name)));
        let renders = r["renders"].as_object().unwrap();
        if renders.is_empty() {
            let duration = notes["duration_s"].as_f64().unwrap();
            assert!(duration > golden::MAX_MEASURED_S, "{}: {duration} s, and no renders recorded", inp.name);
            continue;
        }
        for c in cases::cases_of(&inp.name) {
            assert!(renders.contains_key(&format!("case.{}", c.case)), "{}: no golden render of {}", inp.name, c.case);
        }
        for c in notebend_eval::synth::MatrixCase::ALL {
            assert!(renders.contains_key(c.name()), "{}: no golden render of the matrix case {c}", inp.name);
        }
    }
}
