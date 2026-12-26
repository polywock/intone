//! The build's tempo maps against the synthetic tempo truth (`notebend_testkit::tempo_truth`),
//! scored by `notebend_eval::accuracy::tempo_truth_dev` and held to accuracy floors.
//!
//! Only the dev set is used: the held-out set is reserved for judging a future tempo change once,
//! so no test may score it (the library offers no entry for it).
//!
//! Each floor sits just under `reference-v1`'s measure (recorded next to it in [`floors`]). The
//! margin is one scenario of the set (0.02 of a share or mean; 0.2 on the scenarios with words),
//! about what one tempo decision flipping under an imperceptible change costs.
//!
//! `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.

use notebend_eval::accuracy::{self, TempoTruthScores};
use notebend_testkit::floors::Floors;
use notebend_testkit::{ScratchDir, candidate_bin};

/// Floors on one pooled row of scores.
struct Limits {
    /// Tempo right, at least.
    tempo: f64,
    /// Mean beat F-measure, at least.
    beat_f: f64,
    /// Beats right, at least.
    beats_right: f64,
    /// Downbeats right, at least.
    downbeats_right: f64,
    /// |Median beat offset|, ms, at most.
    offset_median_ms: f64,
    /// 95th percentile of |beat offset|, ms, at most.
    offset_p95_ms: f64,
}

/// The floors, with `reference-v1`'s scores they come from.
mod floors {
    use super::Limits;

    /// Every scenario. Tempo right in every section, up to a factor of 2 or 3: 0.980 (49 of 50).
    /// Mean beat F-measure at the map's beat level: 0.9815. Beats right (beat F from 0.9): 0.960
    /// (48 of 50). The beats and the bar lines right: 0.860 (43 of 50). |Median beat offset|:
    /// +4.9 ms; its 95th percentile: 14.0 ms.
    pub(super) const ALL: Limits = Limits {
        tempo: 0.96,
        beat_f: 0.96,
        beats_right: 0.94,
        downbeats_right: 0.84,
        offset_median_ms: 7.2,
        offset_p95_ms: 16.3,
    };

    /// The scenarios with words: tempo 0.800 (4 of 5), beat F 0.8585, beats right 0.800,
    /// downbeats right 0.800, |median beat offset| +7.5 ms, 95th percentile 15.1 ms.
    pub(super) const WORDS: Limits = Limits {
        tempo: 0.6,
        beat_f: 0.65,
        beats_right: 0.6,
        downbeats_right: 0.6,
        offset_median_ms: 9.9,
        offset_p95_ms: 17.4,
    };
}

fn check(f: &mut Floors, what: &str, s: &TempoTruthScores, l: &Limits) {
    f.check(s.failed == 0, || format!("{what}: {} runs failed", s.failed));
    f.at_least(&format!("{what}: tempo"), s.tempo, l.tempo);
    f.at_least(&format!("{what}: beat F"), s.beat_f, l.beat_f);
    f.at_least(&format!("{what}: beats right"), s.beats_right, l.beats_right);
    f.at_least(&format!("{what}: downbeats right"), s.downbeats_right, l.downbeats_right);
    let median = s.offset_median_ms.map_or(f64::NAN, f64::abs);
    f.at_most(&format!("{what}: |beat offset median|, ms,"), median, l.offset_median_ms);
    f.at_most(&format!("{what}: beat offset p95, ms,"), s.offset_p95_ms.unwrap_or(f64::NAN), l.offset_p95_ms);
}

#[test]
fn tempo_truth_dev_set_meets_the_accuracy_floors() {
    let dir = ScratchDir::new("tempo-truth");
    let bin = candidate_bin(env!("CARGO_BIN_EXE_notebend"));
    let r = accuracy::tempo_truth_dev(&bin, &dir).unwrap_or_else(|e| panic!("tempo truth: {e}"));
    let mut f = Floors::new("tempo truth (dev)");
    // The set was frozen on macOS on Apple silicon. Another libm renders other last bits, which the
    // floors' margins cover.
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        f.check(r.frozen, || "the dev set is not the frozen one: its scores do not compare with the floors".into());
    }
    f.check(r.all.scenarios == 50, || format!("{} scenarios, not 50", r.all.scenarios));
    check(&mut f, "all", &r.all, &floors::ALL);
    let words = r.by_kind.get("words").expect("the dev set has scenarios with words");
    f.check(words.scenarios == 5, || format!("{} scenarios with words, not 5", words.scenarios));
    check(&mut f, "words", words, &floors::WORDS);
    f.assert();
}
