//! The build's notes and tempo maps on the committed ElevenLabs clips under changes whose effect is
//! known, with no labels: the same music must give the same result wherever the analysis frames
//! fall. Measured by `notebend-eval notes-consistency` and `tempo-consistency` on the 25 clips
//! (`testdata/cases/cases.json`). Variations:
//!
//! * **speed**: the same samples declared at another rate;
//! * **shifts**: digital silence before, **noise leads** (-100 dBFS dither) and **trims**, each at
//!   [`LENGTHS`].
//!
//! # The floors
//!
//! Per kind of variation, next to `reference-v1`'s value and the spread (standard deviation) of
//! its single variations, the run-to-run noise of these measures: note start F-measure at ±12 ms,
//! share of paired notes more than 50 cents apart, and tempo and beats kept. A kind's mean is held
//! to its value less one spread; the single speed variation to its value less twice the shifts'
//! spread ([`margins_are_not_tighter_than_the_noise`]).
//!
//! These are stability measures, not correctness: the truth tests judge right from wrong.
//!
//! `NOTEBEND_CANDIDATE_BIN` replaces the binary under test.

use notebend_eval::accuracy::{self, NotesConsistency, TempoConsistency, TempoScores};
use notebend_testkit::floors::Floors;
use notebend_testkit::{ScratchDir, candidate_bin, cases};

/// Shift, noise-lead and trim lengths, seconds: none a multiple of 0.2 s.
const LENGTHS: [f64; 4] = [0.07, 0.31, 0.53, 0.89];

/// A floor: `reference-v1`'s value, the spread of its single variations, and the limit.
struct Floor {
    measured: f64,
    spread: f64,
    limit: f64,
}

const fn floor(measured: f64, spread: f64, limit: f64) -> Floor {
    Floor { measured, spread, limit }
}

/// The floors, by kind of variation, with `reference-v1`'s values and spreads.
mod floors {
    use super::{Floor, floor};

    /// Note start F-measure at ±12 ms, at least; the speed variation is held with the shifts'
    /// spread.
    pub(super) const START_F_12: [(&str, Floor); 4] = [
        ("speed", floor(0.8855, 0.0156, 0.854)),
        ("shifts", floor(0.8956, 0.0156, 0.880)),
        ("noise-leads", floor(0.8958, 0.0153, 0.880)),
        ("trims", floor(0.9140, 0.0095, 0.904)),
    ];
    /// The share of paired voiced notes more than 50 cents apart, at most.
    pub(super) const PITCH_APART: [(&str, Floor); 4] = [
        ("speed", floor(0.0512, 0.0067, 0.065)),
        ("shifts", floor(0.0332, 0.0067, 0.040)),
        ("noise-leads", floor(0.0338, 0.0078, 0.042)),
        ("trims", floor(0.0418, 0.0092, 0.051)),
    ];
    /// Tempo kept (within 4 %): under the speed change (10 of 24), and the mean over the shifts
    /// (13.25 of 24), at least.
    pub(super) const TEMPO_KEPT_SPEED: Floor = floor(0.4167, 0.0712, 0.27);
    pub(super) const TEMPO_KEPT_SHIFTS: Floor = floor(0.5521, 0.0712, 0.48);
    /// Beats kept (beat F from 0.9): under the speed change (5 of 24), and over the shifts
    /// (7.75 of 24), at least.
    pub(super) const BEATS_KEPT_SPEED: Floor = floor(0.2083, 0.0399, 0.128);
    pub(super) const BEATS_KEPT_SHIFTS: Floor = floor(0.3229, 0.0399, 0.28);
}
use floors::*;

/// The clips from the corpus manifest here (timed speech is in `tests/onset_truth.rs`).
fn clips() -> Vec<&'static str> {
    let named = |clips: &'static [cases::Input]| -> Vec<&'static str> {
        let from_manifest = |i: &&cases::Input| i.provenance.as_ref().is_some_and(|p| p["corpus"] == "manifest");
        clips.iter().filter(from_manifest).map(|i| i.name.as_str()).collect()
    };
    let m = cases::manifest();
    let here = named(&m.clips);
    assert_eq!(here.len() + named(&m.absent).len(), 25, "the clips from the corpus manifest");
    here
}

/// The mean and the standard deviation of `v`.
fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt())
}

fn check_notes(f: &mut Floors, n: &NotesConsistency) {
    for (kind, fl) in &START_F_12 {
        let m = n.kinds.get(*kind).unwrap_or_else(|| panic!("no {kind} variations"));
        eprintln!("notes {kind}: start F 12 ms {:.4} (spread {:.4})", m.mean.start_f_12, m.sd.start_f_12);
        f.at_least(&format!("notes {kind}: start F 12 ms"), m.mean.start_f_12, fl.limit);
    }
    for (kind, fl) in &PITCH_APART {
        let m = &n.kinds[*kind];
        eprintln!("notes {kind}: pitch > 50 ct {:.4} (spread {:.4})", m.mean.pitch_apart, m.sd.pitch_apart);
        f.at_most(&format!("notes {kind}: pitch > 50 ct"), m.mean.pitch_apart, fl.limit);
    }
}

fn check_tempo(f: &mut Floors, t: &TempoConsistency) {
    let speed = t.speed.expect("the clips have rates with a counterpart");
    f.check(speed.failed == 0 && t.shifts.iter().all(|(_, s)| s.failed == 0), || {
        format!("tempo lost, found or a run failed: speed {}, shifts {:?}", speed.failed, t.shifts)
    });
    let over = |g: fn(&TempoScores) -> f64| mean_sd(&t.shifts.iter().map(|(_, s)| g(s)).collect::<Vec<_>>());
    let (tempo, tempo_sd) = over(|s| s.tempo_kept);
    let (beats, beats_sd) = over(|s| s.beats_kept);
    eprintln!(
        "tempo: {} clips with a tempo; speed: tempo kept {:.4}, beats kept {:.4}; {} shifts: tempo kept {tempo:.4} \
         (spread {tempo_sd:.4}), beats kept {beats:.4} (spread {beats_sd:.4})",
        speed.checked,
        speed.tempo_kept,
        speed.beats_kept,
        t.shifts.len()
    );
    f.at_least("tempo kept, speed", speed.tempo_kept, TEMPO_KEPT_SPEED.limit);
    f.at_least("tempo kept, shifts", tempo, TEMPO_KEPT_SHIFTS.limit);
    f.at_least("beats kept, speed", speed.beats_kept, BEATS_KEPT_SPEED.limit);
    f.at_least("beats kept, shifts", beats, BEATS_KEPT_SHIFTS.limit);
}

#[test]
fn committed_clips_meet_the_consistency_floors() {
    let dir = ScratchDir::new("consistency");
    let bin = candidate_bin(env!("CARGO_BIN_EXE_notebend"));
    let inputs = clips();
    let mut f = Floors::new("consistency");
    let n = accuracy::notes_consistency(&bin, &inputs, &LENGTHS, &LENGTHS, &LENGTHS, &dir.join("notes"))
        .unwrap_or_else(|e| panic!("notes consistency: {e}"));
    check_notes(&mut f, &n);
    let t = accuracy::tempo_consistency(&bin, &inputs, &LENGTHS, &dir.join("tempo"))
        .unwrap_or_else(|e| panic!("tempo consistency: {e}"));
    check_tempo(&mut f, &t);
    f.assert();
}

/// Each floor leaves at least its measure's noise: one spread for a kind's mean, two for the
/// single speed variation.
#[test]
fn margins_are_not_tighter_than_the_noise() {
    let single = |kind: &str| if kind == "speed" { 2.0 } else { 1.0 };
    for (kind, fl) in &START_F_12 {
        assert!(fl.limit <= fl.measured - single(kind) * fl.spread + 1e-9, "start F {kind}");
    }
    for (kind, fl) in &PITCH_APART {
        assert!(fl.limit >= fl.measured + single(kind) * fl.spread - 1e-9, "pitch apart {kind}");
    }
    for (fl, k) in
        [(&TEMPO_KEPT_SPEED, 2.0), (&TEMPO_KEPT_SHIFTS, 1.0), (&BEATS_KEPT_SPEED, 2.0), (&BEATS_KEPT_SHIFTS, 1.0)]
    {
        assert!(fl.limit <= fl.measured - k * fl.spread + 1e-9, "{} {}", fl.measured, fl.limit);
    }
}
