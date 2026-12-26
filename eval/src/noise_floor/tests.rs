use super::*;
use crate::audio_cmp::RenderCmp;
use crate::check::RenderMetric;

#[test]
fn dither_has_the_requested_level_and_is_seeded() {
    let a = Audio { sr: 44100, channels: 1, data: vec![0.0; 200_000] };
    let p = Perturbation::Dither { seed: 3, rms_dbfs: -100.0 };
    let b = p.apply(&a, "x");
    let rms = (b.data.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / b.data.len() as f64).sqrt();
    assert!((20.0 * rms.log10() + 100.0).abs() < 0.1, "{rms}");
    assert_eq!(p.apply(&a, "x"), b);
    assert_ne!(p.apply(&a, "y"), b);
    assert_eq!(Perturbation::Control.apply(&a, "x"), a);
    let padded = Perturbation::Pad { frames: 1 }.apply(&Audio { sr: 8000, channels: 2, data: vec![1.0; 4] }, "x");
    assert_eq!(padded.data, vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
}

/// `v` with its lists of names sorted: checks are sets.
fn with_sorted_names(mut v: serde_json::Value) -> serde_json::Value {
    match &mut v {
        serde_json::Value::Array(a) => {
            for x in a.iter_mut() {
                *x = with_sorted_names(x.take());
            }
            if a.iter().all(serde_json::Value::is_string) {
                a.sort_by(|x, y| x.as_str().cmp(&y.as_str()));
            }
        }
        serde_json::Value::Object(o) => o.values_mut().for_each(|x| *x = with_sorted_names(x.take())),
        _ => {}
    }
    v
}

/// Every check and class the committed summary names is one this build knows, and is written back
/// under the same name (object key order is ignored).
#[test]
fn the_committed_summary_is_read_and_written_by_name() {
    let path = default_summary_path();
    let committed: serde_json::Value = fsx::read_json(&path).unwrap();
    let sum = NoiseFloorSummary::read(&path).unwrap();
    assert!(sum.classes.contains_key(&Class::Group(check::Group::Key)) && !sum.metrics.is_empty());
    assert_eq!(with_sorted_names(serde_json::to_value(&sum).unwrap()), with_sorted_names(committed));
}

#[test]
fn the_identity_render_against_its_input_is_never_tolerated() {
    let th = Thresholds::committed().unwrap();
    let shifted = crate::audio_cmp::Null { length_diff_frames: 0, db: -9.4, window_db: 1.2, window_at_s: 0.7 };
    let mut input = compare::fixtures::input("corpus.x");
    input.input_null = Pair::new(Some(Ok(shifted)), Some(Ok(shifted)));
    let mut rep = compare::fixtures::report(vec![input]);
    // A noise floor under which the reference fails the null test on this input: identity checks
    // are of no class, so no noise floor can name them.
    let mut nf = NoiseFloorSummary { calibration: vec!["dither-1".into()], ..NoiseFloorSummary::default() };
    for metric in [RenderMetric::NullDb, RenderMetric::NullWindowDb] {
        let unstable = UnstableInput { checks: [CheckId::Render(metric)].into(), runs: 1 };
        let e = ClassEnvelope {
            tier: Tier::Quality,
            per_run: [("dither-1".into(), 1)].into(),
            inputs_max: 1,
            unseen_max: 1,
            unstable: [("corpus.x".into(), unstable)].into(),
        };
        nf.classes.insert(Class::Render(metric), e);
    }
    apply(&mut rep, &nf, &th);
    let failed: Vec<String> = rep.checks.iter().filter(|c| !c.pass).map(|c| c.check.to_string()).collect();
    assert_eq!(failed, ["identity.input_null_window_db", "identity.input_null_db"]);
    assert!(!rep.pass && rep.checks.iter().all(|c| !c.tolerated));
}

#[test]
fn the_summary_names_the_reference_run_it_was_measured_against() {
    let rec = run::RunRecord {
        schema_version: run::RUN_SCHEMA_VERSION,
        binary: "/x/.reference/intone-v6".into(),
        binary_sha256: String::new(),
        version: String::new(),
        cases: Vec::new(),
        inputs: Vec::new(),
        wall_s: 0.0,
        jobs: 1,
    };
    let at = |dir: &Path| about(RefRun { record: &rec, dir }, 8);
    let scratch = Path::new("/tmp/eval-noise-floor/ref");
    assert!(at(scratch).starts_with(
        "The reference's own noise floor: intone-v6 compared with its recorded run (/tmp/eval-noise-floor/ref) under 8 "
    ));
    assert!(at(&crate::workspace().join("corpus/reference")).contains("recorded run (corpus/reference)"));
}

#[test]
fn count_limits_have_the_margin() {
    let th = Thresholds::committed().unwrap();
    assert_eq!(count_limit(0.0, &th), th.margin_add.floor());
    assert!(count_limit(4.0, &th) >= 4.0);
    assert!(value_limit(1.0, 3.0, &th) >= 3.0 && value_limit(0.98, 0.96, &th) <= 0.96);
}

/// A run of role `role` in which the reference fails the key on `inputs`.
fn run_failing_key(name: &str, role: Role, inputs: &[&str]) -> RunData {
    let checks = BTreeSet::from([CheckId::ContextKeyMismatch]);
    let failing: BTreeMap<String, BTreeSet<CheckId>> = inputs.iter().map(|i| (i.to_string(), checks.clone())).collect();
    let verdict = RunVerdict {
        name: name.into(),
        role,
        perturbation: Perturbation::Dither { seed: 1, rms_dbfs: -100.0 },
        strict_pass: inputs.is_empty(),
        strict_failed: inputs.len(),
        calibrated_pass: None,
        calibrated_failures: Vec::new(),
        differences: RunDifferences::default(),
        flips: 0,
        coverage: 1.0,
        wall_s: 0.0,
    };
    RunData {
        verdict,
        notes: 0,
        values: BTreeMap::new(),
        failed: Vec::new(),
        unstable: [(Class::Group(check::Group::Key), failing)].into(),
        contexts: Vec::new(),
    }
}

#[test]
fn a_class_envelope_counts_inputs_per_run_and_those_no_other_run_fails() {
    let runs = [
        run_failing_key("dither-1", Role::Calibration, &["x", "y"]),
        run_failing_key("dither-2", Role::Calibration, &["x"]),
        run_failing_key("dither-3", Role::Calibration, &["z"]),
        run_failing_key("dither-4", Role::Calibration, &[]),
        run_failing_key("dither-5", Role::Holdout, &["w"]),
    ];
    let sum = summarize(&runs, &Limits::default(), BinaryId::default(), String::new());
    assert_eq!(sum.calibration, ["dither-1", "dither-2", "dither-3", "dither-4"]);
    let e = &sum.classes[&Class::Group(check::Group::Key)];
    assert_eq!(e.tier, Tier::Decision);
    let per_run: Vec<(&str, usize)> = e.per_run.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    assert_eq!(per_run, [("dither-1", 2), ("dither-2", 1), ("dither-3", 1), ("dither-4", 0)]);
    // Leave-one-out: `y` and `z` are each failed by one run only, `x` by two.
    assert_eq!((e.inputs_max, e.unseen_max), (2, 1));
    let unstable: Vec<(&str, usize)> = e.unstable.iter().map(|(k, v)| (k.as_str(), v.runs)).collect();
    assert_eq!(unstable, [("x", 2), ("y", 1), ("z", 1)], "the held-out run calibrates nothing");
    assert_eq!(e.unstable["x"].checks, BTreeSet::from([CheckId::ContextKeyMismatch]));
}

#[test]
fn quality_failures_are_tolerated_and_counted_against_the_budgets() {
    let th = Thresholds::committed().unwrap();
    // Each input's `pitch_up3` render is 1 LU louder than the reference's, beyond the 0.1-LU limit.
    let input = |id: &str, m: RenderCmp| {
        let mut i = compare::fixtures::input(id);
        i.renders = vec![compare::fixtures::render(run::MatrixCase::PitchUp3, m)];
        i
    };
    let loud = |id: &str| input(id, RenderCmp { loudness_diff_lu: 1.0, ..RenderCmp::default() });
    // The reference fails loudness on `corpus.a` alone (in 2 of 4 runs).
    let mut nf = NoiseFloorSummary {
        calibration: ["dither-1", "dither-2", "dither-3", "dither-4"].map(String::from).into(),
        ..NoiseFloorSummary::default()
    };
    let loudness = CheckId::Render(RenderMetric::LoudnessLu);
    let class = Class::Render(RenderMetric::LoudnessLu);
    let unstable = UnstableInput { checks: [loudness].into(), runs: 2 };
    let e = ClassEnvelope {
        tier: Tier::Quality,
        per_run: BTreeMap::new(),
        inputs_max: 1,
        unseen_max: 0,
        unstable: [("corpus.a".to_string(), unstable)].into(),
    };
    nf.classes.insert(class, e);
    let verdict = |inputs: Vec<compare::InputReport>| {
        let mut r = compare::fixtures::report(inputs);
        apply(&mut r, &nf, &th);
        r
    };

    let rep = verdict(vec![loud("corpus.a"), loud("corpus.b"), loud("corpus.c")]);
    let loudness: Vec<(String, bool, bool, String)> = rep
        .checks
        .iter()
        .filter(|c| c.check == loudness)
        .map(|c| (c.scope.input().unwrap().to_string(), c.pass, c.tolerated, c.note.clone()))
        .collect();
    assert_eq!(loudness.len(), 3);
    assert!(loudness.iter().all(|(_, pass, tolerated, _)| *pass && *tolerated));
    let note = |id: &str| loudness.iter().find(|l| l.0 == id).unwrap().3.clone();
    assert_eq!(
        note("corpus.a"),
        "tolerated: the reference fails `render.loudness_lu` on this input under 2/4 noise-floor runs"
    );
    assert_eq!(note("corpus.b"), "tolerated as unseen: counted against the noise floor's unseen-input budget");
    // Three inputs where the budget is ⌊1.25·1 + 1⌋ = 2, two unseen where it is ⌊1.25·0 + 1⌋ = 1.
    let failed: Vec<(CheckId, f64, f64)> =
        rep.checks.iter().filter(|c| !c.pass).map(|c| (c.check, c.value, c.limit)).collect();
    let budget = |budget| CheckId::NoiseFloor { class, budget };
    assert_eq!(failed, [(budget(Budget::UnseenInputs), 2.0, 1.0), (budget(Budget::Inputs), 3.0, 2.0)]);
    assert!(!rep.pass && rep.noise_floor.is_some());

    // Within both budgets the run passes; a class the reference never fails is not tolerated.
    assert!(verdict(vec![loud("corpus.a"), loud("corpus.b")]).pass);
    let spectral = input("corpus.a", RenderCmp { lsd_db_mean: 2.0 * th.lsd_db_mean_max, ..RenderCmp::default() });
    let failed: Vec<String> = verdict(vec![spectral])
        .checks
        .iter()
        .filter(|c| !c.pass && c.scope != Scope::Pooled)
        .map(|c| c.check.to_string())
        .collect();
    assert_eq!(failed, ["render.lsd_db_mean"]);
}
