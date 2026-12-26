use super::*;
use notebend_testkit::{ScratchDir, sha256_hex};

fn th() -> Thresholds {
    Thresholds::committed().unwrap()
}

/// One input's renders by both builds, in scratch runs.
struct Runs {
    _dir: ScratchDir,
    rl: Layout,
    cl: Layout,
    ri: InputRun,
    ci: InputRun,
}

impl Runs {
    fn new() -> Runs {
        let dir = ScratchDir::new("eval-compare-cases");
        let input = run::InputRec {
            id: "corpus.x".into(),
            kind: InputKind::Corpus,
            path: dir.join("x.flac"),
            sha256: String::new(),
            sr: Some(16000),
            channels: Some(1),
            duration_s: Some(0.5),
            tags: Vec::new(),
            timeline: None,
            scenario: None,
        };
        let ri = InputRun {
            input,
            notes: run::Outcome { exit: Some(0), ..run::Outcome::default() },
            cache_consistent: None,
            detect_secs: 0.0,
            renders: BTreeMap::new(),
            input_null: None,
        };
        let (rl, cl) = (Layout::new(&dir.join("reference")), Layout::new(&dir.join("candidate")));
        Runs { _dir: dir, rl, cl, ci: ri.clone(), ri }
    }

    /// Records `a` as `case`'s render by the reference or candidate; a PCM digest if `digest`.
    fn put(&mut self, candidate: bool, case: &str, a: &Audio, digest: bool) {
        let (l, r) = if candidate { (&self.cl, &mut self.ci) } else { (&self.rl, &mut self.ri) };
        let p = l.render_wav(&r.input.id, case);
        let bytes = wav::encode_f32(a);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, &bytes).unwrap();
        let outcome = run::RenderOutcome {
            outcome: run::Outcome { exit: Some(0), ..run::Outcome::default() },
            pcm_sha256: digest.then(|| sha256_hex(&bytes)),
            frames: Some(a.frames() as u64),
            sr: Some(a.sr),
            channels: Some(a.channels),
        };
        r.renders.insert(case.into(), outcome);
    }

    /// The report of `case`, with both detections `det` (equal when `notes_identical`).
    fn compare(&self, case: &str, det: &Pair<Option<Detection>>, notes_identical: bool) -> CaseReport {
        let th = th();
        let c = run::matrix().into_iter().find(|c| c.name == case).unwrap();
        let mask = (!notes_identical).then(|| vec![(0.0, 0.2)]);
        let cmp = CaseCmp {
            ri: &self.ri,
            ci: &self.ci,
            refs: RefOutputs::Run(&self.rl),
            cl: &self.cl,
            th: &th,
            det,
            notes_identical,
            mask,
            truth: None,
            input_analysis: None,
        };
        cmp.compare(&c, &mut Analyses(BTreeMap::new())).unwrap()
    }
}

/// Half a second of a 16-kHz tone following `cents(t)` (absolute cents).
fn voice(cents: impl Fn(f64) -> f64) -> Audio {
    let mut phase = 0.0;
    let data = (0..8000)
        .map(|i| {
            let x = (0.3 * f64::sin(phase)) as f32;
            phase +=
                std::f64::consts::TAU * notebend_testkit::yin::cents_to_hz(cents(f64::from(i) / 16000.0)) / 16000.0;
            x
        })
        .collect();
    Audio { sr: 16000, channels: 1, data }
}

fn tone(cents: f64) -> Audio {
    voice(|_| cents)
}

/// [`tone`]`(5700)` until 0.25 s, then 20 ct sharp; the mask of differing notes is (0, 0.2 s).
fn sharp_from_quarter() -> Audio {
    voice(|t| if t < 0.25 { 5700.0 } else { 5720.0 })
}

#[test]
fn a_notes_document_that_cannot_be_read_fails() {
    let runs = Runs::new();
    let th = th();
    let id = &runs.ri.input.id;
    let doc = crate::notes::fixtures::doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(6000.0))]);
    for (l, text) in [(&runs.rl, serde_json::to_string(&doc).unwrap()), (&runs.cl, "{\"notes\": [".to_string())] {
        std::fs::create_dir_all(l.notes(id).parent().unwrap()).unwrap();
        std::fs::write(l.notes(id), text).unwrap();
    }
    let rep = compare_input(&runs.ri, &runs.ci, RefOutputs::Run(&runs.rl), &runs.cl, &[], &th);
    let r = fixtures::report(vec![rep]);
    let failed: Vec<String> =
        r.checks.iter().filter(|c| !c.pass).map(|c| format!("{} @ {}", c.check, c.scope)).collect();
    assert_eq!(failed, ["notes.unreadable @ corpus.x"]);
}

#[test]
fn a_render_without_a_pcm_digest_is_unmeasurable() {
    // Neither candidate render has a digest: neither may stand in for the other's analysis.
    let mut runs = Runs::new();
    for (case, cents) in [("pitch_up3", 5700.0), ("pitch_down5", 5710.0)] {
        runs.put(false, case, &tone(5700.0), true);
        runs.put(true, case, &tone(cents), false);
    }
    let none = Pair::new(None, None);
    for case in ["pitch_up3", "pitch_down5"] {
        let r = runs.compare(case, &none, true);
        assert!(r.error.as_deref().is_some_and(|e| e.contains("pcm_sha256")), "{case}: {:?}", r.error);
        let th = th();
        let scope = Scope::Render { input: "corpus.x".into(), case: case.into() };
        let failed: Vec<String> =
            render_checks(&r, &scope, &th).0.iter().filter(|c| !c.pass).map(|c| c.check.to_string()).collect();
        assert_eq!(failed, ["render.unmeasurable"]);
    }
}

/// The checks of render `r`, and the metrics it holds, if any.
fn render_verdict(r: &CaseReport) -> (Vec<Check>, Option<&RenderCmp>) {
    let scope = Scope::Render { input: "corpus.x".into(), case: r.case.clone() };
    render_checks(r, &scope, &th())
}

#[test]
fn renders_are_identical_compared_attributed_or_failed() {
    let mut runs = Runs::new();
    let none = Pair::new(None, None);
    // The same PCM: nothing to measure.
    runs.put(false, "identity", &tone(5700.0), true);
    runs.put(true, "identity", &tone(5700.0), true);
    let r = runs.compare("identity", &none, true);
    assert_eq!(
        (r.status, r.enforced, r.metrics.is_none(), r.masked.is_none()),
        (CaseStatus::Identical, false, true, true)
    );
    // Different PCM from the same detection: held whole.
    let quieter = Audio { data: tone(5700.0).data.iter().map(|x| x * 0.5).collect(), ..tone(5700.0) };
    runs.put(true, "identity", &quieter, true);
    let r = runs.compare("identity", &none, true);
    assert_eq!((r.status, r.enforced, r.masked.is_none()), (CaseStatus::Compared, true, true));
    assert!((r.metrics.as_ref().unwrap().loudness_diff_lu - 6.02).abs() < 0.05, "{:?}", r.metrics);
    // From different detections: a note-local case is held over the notes both agree on, a global
    // one not at all.
    for case in ["pitch_up3", "center100_snap"] {
        runs.put(false, case, &tone(5700.0), true);
        runs.put(true, case, &sharp_from_quarter(), true);
    }
    let local = runs.compare("pitch_up3", &none, false);
    assert_eq!((local.status, local.enforced), (CaseStatus::Attributed, true));
    assert!((local.masked.as_ref().unwrap().covered - 0.4).abs() < 0.01, "{:?}", local.masked);
    let global = runs.compare("center100_snap", &none, false);
    assert_eq!((global.status, global.enforced, global.masked.is_none()), (CaseStatus::Attributed, false, true));
    assert!(global.metrics.is_some());
    // Exit codes.
    let refuse = |r: &mut InputRun, case: &str, exit: i32| {
        let outcome = run::Outcome { exit: Some(exit), ..run::Outcome::default() };
        r.renders.insert(case.into(), run::RenderOutcome { outcome, ..run::RenderOutcome::default() });
    };
    refuse(&mut runs.ci, "quantize16", 3);
    runs.put(false, "quantize16", &tone(5700.0), true);
    assert_eq!(runs.compare("quantize16", &none, true).status, CaseStatus::Failed);
    refuse(&mut runs.ri, "quantize16", 3);
    let both = runs.compare("quantize16", &none, true);
    assert_eq!((both.status, both.metrics.is_none()), (CaseStatus::BothFailed, true));
}

#[test]
fn attributed_renders_hold_their_masked_metrics_only_when_note_local() {
    let mut runs = Runs::new();
    let none = Pair::new(None, None);
    for case in ["pitch_up3", "center100_snap", "identity"] {
        runs.put(false, case, &tone(5700.0), true);
        runs.put(true, case, &sharp_from_quarter(), true);
    }
    let local = runs.compare("pitch_up3", &none, false);
    let (checks, held) = render_verdict(&local);
    assert!(std::ptr::eq(held.unwrap(), local.masked.as_ref().unwrap()), "the masked metrics are pooled");
    let f0 = checks.iter().find(|c| c.check == CheckId::Render(RenderMetric::F0CentsP50)).unwrap();
    assert_eq!((f0.pass, f0.note.as_str()), (true, "over the 40 % of the file whose notes agree"));
    let null = |c: &Check| matches!(c.check, CheckId::Render(RenderMetric::NullDb | RenderMetric::NullWindowDb));
    assert!(!checks.iter().any(null), "pitch_up3 is not phase-locked");
    // The 20 ct outside the mask fail only the whole-file metrics, which are not held.
    let whole = local.metrics.as_ref().unwrap();
    assert!(whole.f0_cents.p95 > th().f0_cents_p95_max, "{:?}", whole.f0_cents);
    let global = runs.compare("center100_snap", &none, false);
    let (checks, held) = render_verdict(&global);
    assert_eq!((checks.len(), checks[0].check, held.is_none()), (1, CheckId::RenderExitCodeMismatch, true));
    // Compared renders are held whole, a phase-locked one to the null test too.
    let compared = runs.compare("identity", &none, true);
    let (checks, held) = render_verdict(&compared);
    assert!(std::ptr::eq(held.unwrap(), compared.metrics.as_ref().unwrap()));
    let failed: Vec<CheckId> = checks.iter().filter(|c| !c.pass).map(|c| c.check).collect();
    assert_eq!(failed[..2], [CheckId::Render(RenderMetric::NullDb), CheckId::Render(RenderMetric::NullWindowDb)]);
    assert!(failed.contains(&CheckId::Render(RenderMetric::F0CentsP95)), "{failed:?}");
}

#[test]
fn exact_spans_are_the_reference_notes_with_an_equal_partner() {
    let notes = [(0.0, 0.5, None), (0.5, 0.5, Some(6000.0)), (1.0, 0.5, Some(6100.0)), (1.5, 0.5, Some(6200.0))];
    let r = Detection::parse(&crate::notes::fixtures::doc(&notes)).unwrap();
    // The candidate moves the third note's pitch and splits the last note in two.
    let cand = [
        (0.0, 0.5, None),
        (0.5, 0.5, Some(6000.0)),
        (1.0, 0.5, Some(6105.0)),
        (1.5, 0.25, Some(6200.0)),
        (1.75, 0.25, Some(6200.0)),
    ];
    let c = Detection::parse(&crate::notes::fixtures::doc(&cand)).unwrap();
    assert_eq!(exact_spans(&r, &c), [(0.0, 0.5), (0.5, 1.0)]);
    assert_eq!(exact_spans(&r, &r).len(), 4);
    assert!(exact_spans(&r, &Detection { notes: Vec::new(), ..r.clone() }).is_empty());
}

#[test]
fn guards_merge_then_shrink() {
    let g = guarded(&[(0.0, 1.0), (1.0, 2.0), (3.0, 3.05), (4.0, 5.0)], 0.05);
    assert_eq!(g, vec![(0.05, 1.95), (4.05, 4.95)]);
}

#[test]
fn truth_regressions_fail_their_checks() {
    let th = th();
    let r = TruthSummary { mean_f_measure: 0.9, ..TruthSummary::default() };
    let worse = TruthSummary { mean_f_measure: 0.9 - 2.0 * th.note_f_drop_max, ..r.clone() };
    let failed = |t: Pair<TruthSummary>| -> Vec<String> {
        truth_checks(&t, &th).iter().filter(|c| !c.pass).map(|c| c.check.to_string()).collect()
    };
    assert_eq!(failed(Pair::new(r.clone(), worse)), ["truth.mean_note_f_drop"]);
    assert!(failed(Pair::new(r.clone(), r)).is_empty());
}

#[test]
fn the_identity_render_is_held_to_its_input_whatever_the_reference_does() {
    let th = th();
    let s = &Scope::Input("corpus.x".into());
    let exact = Null {
        length_diff_frames: 0,
        db: crate::stats::SILENCE_DB,
        window_db: crate::stats::SILENCE_DB,
        window_at_s: 0.0,
    };
    let shifted = Null { length_diff_frames: 0, db: -9.4, window_db: 1.2, window_at_s: 0.7 };
    let verdict = |r: Option<NullTest>, c: Option<NullTest>| input_null_checks(&Pair::new(r, c), s, &th);
    // A reference with the same failure does not excuse the candidate.
    let v = verdict(Some(Ok(shifted)), Some(Ok(shifted)));
    assert_eq!(
        v.iter().map(|c| (c.check, c.pass)).collect::<Vec<_>>(),
        [
            (CheckId::IdentityInputNullDb, false),
            (CheckId::IdentityInputNullWindowDb, false),
            (CheckId::IdentityInputLengthFrames, true)
        ]
    );
    assert_eq!(v[0].note, "reference -9.4 dB");
    assert_eq!(v[1].note, "at 0.70 s; reference 1.2 dB at 0.70 s");
    // An exact candidate passes against a failing reference, or none recorded.
    assert!(verdict(Some(Ok(shifted)), Some(Ok(exact))).iter().all(|c| c.pass));
    let v = verdict(None, Some(Ok(Null { length_diff_frames: -1, ..exact })));
    assert_eq!((v[0].note.as_str(), v[2].pass), ("reference n/a", false));
    // An unmeasurable candidate fails; one that did not run the identity case has no check.
    let v = verdict(Some(Ok(exact)), Some(Err("the render failed with exit code 3".into())));
    assert_eq!(
        v.iter().map(|c| (c.check, c.pass, c.note.as_str())).collect::<Vec<_>>(),
        [(CheckId::IdentityInputUnmeasurable, false, "the render failed with exit code 3")]
    );
    assert!(verdict(Some(Ok(exact)), None).is_empty());
}

#[test]
fn a_tempo_only_one_build_finds_fails_its_presence_check_alone() {
    let doc = crate::notes::fixtures::doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(6000.0))]);
    let r = Detection::parse(&doc).unwrap().context;
    let c = notes::Context { tempo: None, ..r.clone() };
    let checks = context_checks(&detect_cmp::compare_context(&r, &c), &Scope::Input("corpus.x".into()), &th());
    let failed: Vec<String> = checks.iter().filter(|c| !c.pass).map(|c| c.check.to_string()).collect();
    assert_eq!(failed, ["context.presence_mismatch"], "the key both builds found is no mismatch");
    assert_eq!(checks.len(), 3, "presence, tuning and key: no tempo to compare");
}
