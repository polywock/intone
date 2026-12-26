//! The build's note onsets against timed speech: ElevenLabs TTS whose word onsets were measured
//! acoustically (`tools/corpus/onset_truth.py`), scored by `notebend_eval::accuracy::onset_truth`.
//! Gold onsets of words that
//! start with a voiced sound, under two definitions: `energy_20` (envelope 20 dB below the word's
//! peak) and `voicing` (voicing starts).
//!
//! * [`committed_timed_speech_meets_the_onset_floors`]: the committed clips, always.
//! * [`local_onset_truth_meets_the_onset_floors`]: the full local set, when its audio is there
//!   (`$NOTEBEND_CORPUS_DIR`); otherwise it says why and passes.
//!
//! # The floors
//!
//! Recall, the |error| median and 95th percentile, and extra notes per truth word, for each
//! definition, next to `reference-v1`'s score. Margins: twice the spread between the 44.1 and
//! 48 kHz copies (a resampling), and at least 2 words of recall and 1 ms of median error.
//! Onsets moved 10 ms earlier break recall and the median under both definitions; 10 ms later,
//! the `energy_20` p95; boundaries jittered 3 to 12 ms, the medians.
//!
//! `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.

use notebend_eval::accuracy::{self, TierScores};
use notebend_testkit::floors::Floors;
use notebend_testkit::{ScratchDir, candidate_bin};
use std::path::{Path, PathBuf};

/// Floors on one definition.
struct Limits {
    /// Gold recall, at least.
    recall: f64,
    /// Median gold |error|, ms, at most.
    p50_ms: f64,
    /// 95th percentile of gold |error|, ms, at most.
    p95_ms: f64,
    /// Notes matching no truth word, per word, at most.
    extra_per_word: f64,
}

/// Floors on the committed clips, with `reference-v1`'s scores (44.1 kHz; 48 kHz in brackets).
mod committed {
    use super::Limits;

    /// `energy_20`: recall 138/140 = 0.986 (0.986), so 136 words; |error| p50 5.50 ms (5.40),
    /// p95 37.27 ms (38.52); extra notes 0.950 (0.937).
    pub(super) const ENERGY_20: Limits =
        Limits { recall: 136.0 / 140.0, p50_ms: 6.5, p95_ms: 39.8, extra_per_word: 0.975 };
    /// `voicing`: recall 130/140 = 0.929 (0.929), so 128 words; |error| p50 16.17 ms (15.70),
    /// p95 51.16 ms (52.23); extra notes 0.983 (0.971).
    pub(super) const VOICING: Limits =
        Limits { recall: 128.0 / 140.0, p50_ms: 17.2, p95_ms: 53.3, extra_per_word: 1.008 };
}

/// Floors on the full local set, both rates (`reference-v1`; 44.1 / 48 kHz in brackets).
mod local {
    use super::Limits;

    /// `energy_20`: recall 1053/1074 = 0.9804 (527/537, 526/537); |error| p50 4.8 ms (4.7, 4.8),
    /// p95 27.2 ms (27.0, 27.0); extra notes 1.14 (1.14, 1.13).
    pub(super) const ENERGY_20: Limits = Limits { recall: 0.976, p50_ms: 5.8, p95_ms: 28.2, extra_per_word: 1.16 };
    /// `voicing`: recall 1017/1072 = 0.9487 (509/536, 508/536); |error| p50 14.3 ms (14.1, 14.4),
    /// p95 47.0 ms (45.8, 47.1); extra notes 1.16 (1.16, 1.16).
    pub(super) const VOICING: Limits = Limits { recall: 0.944, p50_ms: 15.3, p95_ms: 49.6, extra_per_word: 1.18 };
}

fn check(f: &mut Floors, key: &str, t: &TierScores, l: &Limits) {
    f.at_least(&format!("{key}: gold recall"), t.gold.recall, l.recall);
    f.at_most(&format!("{key}: gold |error| p50, ms,"), t.gold.abs_p50_ms, l.p50_ms);
    f.at_most(&format!("{key}: gold |error| p95, ms,"), t.gold.abs_p95_ms, l.p95_ms);
    f.at_most(&format!("{key}: extra notes per word"), t.unmatched_per_word, l.extra_per_word);
}

/// Scores the candidate on `truth` (relative to `root`) at `rates`, holding it to `limits`.
fn score(test: &'static str, truth: &Path, root: &Path, rates: &[&str], limits: [&Limits; 2]) {
    let dir = ScratchDir::new("onset-truth");
    let bin = candidate_bin(env!("CARGO_BIN_EXE_notebend"));
    let keys = ["energy_20", "voicing"];
    let r = accuracy::onset_truth(&bin, truth, root, rates, &keys, &dir).unwrap_or_else(|e| panic!("{test}: {e}"));
    let mut f = Floors::new(test);
    for (key, limits) in keys.iter().zip(limits) {
        let t = &r.by_truth[*key];
        eprintln!(
            "{test}: {key}: gold {}/{} (acoustic {}/{}, alignment {}/{}), {:.2} notes per word",
            t.gold.hits, t.gold.n, t.acoustic.hits, t.acoustic.n, t.alignment.hits, t.alignment.n, t.notes_per_word
        );
        check(&mut f, key, t, limits);
    }
    f.assert();
}

#[test]
fn committed_timed_speech_meets_the_onset_floors() {
    let (truth, root) = accuracy::committed_onset_truth();
    score("onset truth (committed)", &truth, &root, &["44100"], [&committed::ENERGY_20, &committed::VOICING]);
}

/// The local corpus: `$NOTEBEND_CORPUS_DIR`, or the workspace's `corpus/`.
fn local_corpus() -> (PathBuf, PathBuf) {
    match std::env::var_os("NOTEBEND_CORPUS_DIR") {
        Some(dir) => (PathBuf::from(&dir).join("onset_truth.json"), PathBuf::from(dir)),
        None => accuracy::local_onset_truth(),
    }
}

#[test]
fn local_onset_truth_meets_the_onset_floors() {
    let (truth, root) = local_corpus();
    let probe = root.join("audio/onset-truth");
    if !truth.exists() || !probe.is_dir() {
        eprintln!(
            "local onset truth: SKIPPED, nothing checked: no {} or no {} (the corpus audio is local; set \
             NOTEBEND_CORPUS_DIR to a corpus directory that has it)",
            truth.display(),
            probe.display()
        );
        return;
    }
    score("onset truth (local)", &truth, &root, &["44100", "48000"], [&local::ENERGY_20, &local::VOICING]);
}
