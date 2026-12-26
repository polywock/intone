//! `notes-consistency`: checks a build's notes on corpus inputs against variations whose notes
//! must follow from the original's: a speed change, a lead of silence or dither, and a trim.
//! Each variation's notes are mapped back to the original's time and compared with the build's
//! detection of the unchanged audio, as [`Scores`] pools them.

use super::variation::{ORIGINAL, SPEED, Variation, led, named_lengths, notes_layout, speed_variation};
use crate::accuracy::{KindScores, NotesConsistency, NotesScores};
use crate::cli::NotesConsistencyArgs;
use crate::detect_cmp::overlap_partners;
use crate::notes::{Context, Detection};
use crate::run::{self, InputKind, InputRec};
use crate::stats::{Summary, percentile};
use crate::tempo::{self, Build, TEMPO_FACTORS, TempoMap, score};
use notebend_testkit::wav::{self, Audio};
use notebend_testkit::{XorShift64, fsx, sha256_hex};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;

/// How far after a trim's cut, seconds, the notes are compared from.
const TRIM_MARGIN_S: f64 = 0.5;
/// Start tolerances (s): tight, then loose.
const START_TOLERANCES_S: [f64; 2] = [0.012, 0.05];
/// End tolerance (s).
const END_TOLERANCE_S: f64 = 0.05;
/// Noise lead level (dBFS RMS).
const NOISE_LEAD_DBFS: f64 = -100.0;
/// Pitch difference (cents) above which paired notes differ.
const PITCH_APART_CENTS: f64 = 50.0;
/// Tolerance (cents) around an octave and a twelfth.
const OCTAVE_TOLERANCE_CENTS: f64 = 100.0;

/// Shares of `deltas` (|Δ pitch|, cents) above [`PITCH_APART_CENTS`], and within
/// [`OCTAVE_TOLERANCE_CENTS`] of an octave or a twelfth. Zeros when empty.
fn gross_pitch_shares(deltas: &[f64]) -> [f64; 3] {
    let n = deltas.len().max(1) as f64;
    let share = |f: &dyn Fn(f64) -> bool| deltas.iter().filter(|&&d| f(d)).count() as f64 / n;
    let near = |d: f64, interval: f64| (d.abs() - interval).abs() <= OCTAVE_TOLERANCE_CENTS;
    [share(&|d| d.abs() > PITCH_APART_CENTS), share(&|d| near(d, 1200.0)), share(&|d| near(d, 1900.0))]
}

/// What a variation changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Kind {
    Speed,
    Shift,
    NoiseLead,
    Trim,
}

impl Kind {
    const ALL: [Kind; 4] = [Kind::Speed, Kind::Shift, Kind::NoiseLead, Kind::Trim];

    /// The prefix of its variations' names.
    fn name(self) -> &'static str {
        match self {
            Kind::Speed => SPEED,
            Kind::Shift => "shift",
            Kind::NoiseLead => "noise-lead",
            Kind::Trim => "trim",
        }
    }

    /// The name of its mean in the reports.
    fn plural(self) -> &'static str {
        match self {
            Kind::Speed => SPEED,
            Kind::Shift => "shifts",
            Kind::NoiseLead => "noise-leads",
            Kind::Trim => "trims",
        }
    }
}

/// A variation to check.
#[derive(Clone, Debug, PartialEq)]
struct Planned {
    name: String,
    kind: Kind,
    /// The length of its lead or trim, seconds (0 for speed).
    length_s: f64,
}

impl Planned {
    /// This variation of `a` (input `id`) with its audio. Speed is absent without a counterpart
    /// rate; a trim is absent when it would leave no audio.
    fn of(&self, a: &Audio, id: &str) -> Option<(Varied, Audio)> {
        let Planned { name, kind, length_s } = self;
        let varied = match kind {
            Kind::Speed => speed_variation(a),
            Kind::Shift => Some(led(a, name, *length_s, || 0.0)),
            Kind::NoiseLead => {
                // Sum of two uniforms in [-h, h) has variance 2h²/3, so h = σ·√1.5.
                let h = 10f64.powf(NOISE_LEAD_DBFS / 20.0) * 1.5f64.sqrt();
                let digest = sha256_hex(format!("{name}:{id}").as_bytes());
                let mut g = XorShift64::new(u64::from_str_radix(&digest[..16], 16).unwrap_or(1));
                Some(led(a, name, *length_s, || (h * (g.signed() + g.signed())) as f32))
            }
            Kind::Trim => {
                let frames = (length_s * f64::from(a.sr)).round() as usize;
                (frames < a.frames()).then(|| {
                    let v = Variation { name: name.clone(), speed: 1.0, shift_s: -(frames as f64) / f64::from(a.sr) };
                    (v, Audio { data: a.data[frames * usize::from(a.channels.max(1))..].to_vec(), ..a.clone() })
                })
            }
        };
        varied.map(|(v, audio)| (Varied { v, kind: *kind }, audio))
    }
}

/// The variations to check.
#[derive(Clone, Debug, PartialEq)]
struct Plan(Vec<Planned>);

impl Plan {
    /// Speed, then shifts, noise leads and trims; an error on a repeated name.
    fn new(shifts: &[f64], noise_leads: &[f64], trims: &[f64]) -> Result<Plan, String> {
        let mut all = vec![Planned { name: SPEED.to_string(), kind: Kind::Speed, length_s: 0.0 }];
        for (kind, lengths) in [(Kind::Shift, shifts), (Kind::NoiseLead, noise_leads), (Kind::Trim, trims)] {
            let named = named_lengths(kind.name(), lengths)?;
            all.extend(named.into_iter().map(|(name, length_s)| Planned { name, kind, length_s }));
        }
        Ok(Plan(all))
    }

    fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|p| p.name.as_str())
    }

    fn of(&self, kind: Kind) -> impl Iterator<Item = &str> {
        self.0.iter().filter(move |p| p.kind == kind).map(|p| p.name.as_str())
    }
}

/// A variation of an input, with what checking it needs.
#[derive(Clone, Debug, PartialEq)]
struct Varied {
    v: Variation,
    kind: Kind,
}

impl Varied {
    /// Seconds cut from the original's start.
    fn cut_s(&self) -> f64 {
        (-self.v.shift_s).max(0.0)
    }

    /// Original time (s) notes compare from: [`TRIM_MARGIN_S`] after a trim's cut, else all.
    fn compared_from_s(&self) -> f64 {
        if self.kind == Kind::Trim { self.cut_s() + TRIM_MARGIN_S } else { f64::NEG_INFINITY }
    }

    /// How much higher the variation's pitches must be, cents.
    fn cents(&self) -> f64 {
        1200.0 * self.v.speed.log2()
    }

    /// The unchanged audio, as a variation that changes nothing.
    fn original() -> Varied {
        Varied { v: Variation { name: ORIGINAL.to_string(), speed: 1.0, shift_s: 0.0 }, kind: Kind::Shift }
    }
}

/// The variations of `plan` that `a` (input `id`) has, with their audio ([`Planned::of`]).
fn variations(a: &Audio, id: &str, plan: &Plan) -> Vec<(Varied, Audio)> {
    plan.0.iter().filter_map(|p| p.of(a, id)).collect()
}

/// A note in the original's time.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timed {
    start: f64,
    end: f64,
    silent: bool,
    wholly_sibilant: bool,
    /// Voiced pitch (cents), less the variation's change.
    pitch: Option<f64>,
}

/// The notes of `d` (variation `v`) in the original's time, clipped at its start.
fn in_original_time(d: &Detection, v: &Varied) -> Vec<Timed> {
    let start_of_original = v.cut_s();
    d.notes
        .iter()
        .map(|n| {
            let (start, end) = (v.v.original_time(n.start), v.v.original_time(n.end));
            Timed {
                start: if start < start_of_original && end > start_of_original { start_of_original } else { start },
                end,
                silent: n.silent,
                wholly_sibilant: n.wholly_sibilant,
                pitch: n.pitch.filter(|_| n.is_voiced()).map(|p| p - v.cents()),
            }
        })
        .collect()
}

/// One-to-one matches `(i, j)` of `a[i]` and `b[j]` within `tolerance`, closest first.
fn match_times(a: &[f64], b: &[f64], tolerance: f64) -> Vec<(usize, usize)> {
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    let mut j0 = 0;
    for (i, &x) in a.iter().enumerate() {
        while j0 < b.len() && b[j0] < x - tolerance {
            j0 += 1;
        }
        candidates.extend(b[j0..].iter().take_while(|&&y| y <= x + tolerance).enumerate().map(|(k, &y)| {
            let j = j0 + k;
            ((y - x).abs(), i, j)
        }));
    }
    candidates.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
    let (mut used_a, mut used_b) = (vec![false; a.len()], vec![false; b.len()]);
    let mut out = Vec::new();
    for (_, i, j) in candidates {
        if !used_a[i] && !used_b[j] {
            (used_a[i], used_b[j]) = (true, true);
            out.push((i, j));
        }
    }
    out.sort_unstable();
    out
}

/// Matched boundaries, and the boundaries of the original and of the variation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
struct Boundaries {
    matched: usize,
    original: usize,
    varied: usize,
}

impl Boundaries {
    /// Boundaries within `tolerance`; a note counts if it, or its match, starts from `from_s`.
    fn of(a: &[f64], b: &[f64], a_starts: &[f64], b_starts: &[f64], tolerance: f64, from_s: f64) -> Boundaries {
        let matches = match_times(a, b, tolerance);
        let (mut a_in, mut b_in): (Vec<bool>, Vec<bool>) =
            (a_starts.iter().map(|&s| s >= from_s).collect(), b_starts.iter().map(|&s| s >= from_s).collect());
        let mut matched = 0;
        for &(i, j) in &matches {
            if a_in[i] || b_in[j] {
                (a_in[i], b_in[j]) = (true, true);
                matched += 1;
            }
        }
        let count = |v: &[bool]| v.iter().filter(|&&x| x).count();
        Boundaries { matched, original: count(&a_in), varied: count(&b_in) }
    }

    fn sum<'a>(all: impl IntoIterator<Item = &'a Boundaries>) -> Boundaries {
        all.into_iter().fold(Boundaries::default(), |s, b| Boundaries {
            matched: s.matched + b.matched,
            original: s.original + b.original,
            varied: s.varied + b.varied,
        })
    }

    /// The F-measure: 1 when there are no boundaries at all.
    fn f(&self) -> f64 {
        let n = self.original + self.varied;
        if n == 0 { 1.0 } else { 2.0 * self.matched as f64 / n as f64 }
    }
}

/// Notes of `a` and `b` paired one to one by intersection over union above one half.
fn pairs(a: &[Timed], b: &[Timed]) -> Vec<(usize, usize)> {
    let spans = |notes: &[Timed]| -> Vec<(f64, f64)> { notes.iter().map(|n| (n.start, n.end)).collect() };
    let partners = overlap_partners(&spans(a), &spans(b));
    partners.into_iter().enumerate().filter_map(|(i, j)| Some((i, j?))).collect()
}

/// |Δ tuning| (cents, modulo a semitone) after the variation's `cents` change, and whether the key
/// is kept, transposed by the wrapped semitones (no key in both is kept).
fn tuning_and_key(was: &Context, is: &Context, cents: f64) -> (f64, bool) {
    let off = is.tuning_anchor - was.tuning_anchor - cents;
    let wrapped = (off / 100.0).round();
    let key_kept = match (&was.key, &is.key) {
        (None, None) => true,
        (Some(k), Some(l)) => transposed(k, -wrapped as i32).as_deref() == Some(l.as_str()),
        _ => false,
    };
    ((off - 100.0 * wrapped).abs(), key_kept)
}

/// Tonic names, as the notes documents write them.
const TONICS: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

/// `key` transposed by `semitones`; `None` when it is not a key name.
fn transposed(key: &str, semitones: i32) -> Option<String> {
    let (tonic, mode) = key.split_once(' ')?;
    let i = TONICS.iter().position(|&t| t == tonic)? as i32;
    Some(format!("{} {mode}", TONICS[(i + semitones).rem_euclid(12) as usize]))
}

/// Whether `is` keeps `was`'s tempo over the original's time `from_s` to `to_s`, as
/// `tempo-consistency` defines it. `None` when neither has one; a tempo lost or found is not kept.
fn tempo_kept(was: Option<&TempoMap>, is: Option<&TempoMap>, v: &Variation, from_s: f64, to_s: f64) -> Option<bool> {
    match (was, is) {
        (None, None) => None,
        (Some(was), Some(is)) => {
            let must_be = was.bpm_between(from_s, to_s) * v.speed;
            Some(tempo::bpm_matches(is.bpm_between(v.time_of(from_s), v.time_of(to_s)), must_be, &TEMPO_FACTORS[..1]))
        }
        _ => Some(false),
    }
}

/// A build's detection of one file: its notes and tempo map.
#[derive(Clone, Debug, PartialEq)]
struct Detected {
    notes: Detection,
    tempo: Option<TempoMap>,
}

impl Detected {
    fn of(v: &Value) -> Result<Detected, String> {
        Ok(Detected { notes: Detection::parse(v)?, tempo: TempoMap::parse(v)? })
    }
}

/// A build's detection of a variation against its detection of the original.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
struct Check {
    /// How the run failed; the check then counts as zero.
    failure: Option<String>,
    /// Neither detection has a sounded note in the span compared.
    no_notes: bool,
    /// Starts of the sounded notes at ±12 ms and ±50 ms; their ends at ±50 ms.
    start_12: Boundaries,
    start_50: Boundaries,
    end_50: Boundaries,
    /// Sounded notes of the original and the variation, from the compared start.
    notes: usize,
    varied_notes: usize,
    /// Paired notes, silent ones included; those whose silent and wholly-sibilant flags agree.
    pairs: usize,
    silent_agree: usize,
    sibilant_agree: usize,
    /// |Δ pitch| of the paired voiced notes, cents.
    #[serde(skip)]
    pitch_deltas: Vec<f64>,
    pitch: Summary,
    /// |Δ tuning|, cents ([`tuning_and_key`]).
    tuning_cents: Option<f64>,
    key_kept: bool,
    /// [`tempo_kept`]; `None` when neither detection has a tempo.
    tempo_kept: Option<bool>,
}

impl Check {
    /// Check of `varied` (variation `v`) against `original`, over `duration_s` seconds.
    fn of(
        original: &Result<Detected, String>,
        varied: &Result<Detected, String>,
        v: &Varied,
        duration_s: f64,
    ) -> Check {
        let from_s = v.compared_from_s();
        let sounded_from = |notes: &[Timed]| notes.iter().filter(|n| !n.silent && n.start >= from_s).count();
        let (was, is) = match (original, varied) {
            (Err(failure), _) => return Check { failure: Some(failure.clone()), ..Check::default() },
            (Ok(was), Err(failure)) => {
                let notes = sounded_from(&in_original_time(&was.notes, &Varied::original()));
                let none = Boundaries { matched: 0, original: notes, varied: 0 };
                return Check {
                    failure: Some(failure.clone()),
                    start_12: none,
                    start_50: none,
                    end_50: none,
                    notes,
                    tempo_kept: was.tempo.as_ref().map(|_| false),
                    ..Check::default()
                };
            }
            (Ok(was), Ok(is)) => (was, is),
        };
        let a = in_original_time(&was.notes, &Varied::original());
        let b = in_original_time(&is.notes, v);
        let sounded = |notes: &[Timed]| -> Vec<Timed> { notes.iter().filter(|n| !n.silent).copied().collect() };
        let (sa, sb) = (sounded(&a), sounded(&b));
        let starts = |n: &[Timed]| -> Vec<f64> { n.iter().map(|n| n.start).collect() };
        let ends = |n: &[Timed]| -> Vec<f64> { n.iter().map(|n| n.end).collect() };
        let (a_starts, b_starts) = (starts(&sa), starts(&sb));
        let boundaries =
            |x: &[f64], y: &[f64], tolerance: f64| Boundaries::of(x, y, &a_starts, &b_starts, tolerance, from_s);
        let (notes, varied_notes) = (sounded_from(&a), sounded_from(&b));
        let paired: Vec<(usize, usize)> =
            pairs(&a, &b).into_iter().filter(|&(i, j)| a[i].start >= from_s || b[j].start >= from_s).collect();
        let agree = |f: fn(&Timed) -> bool| paired.iter().filter(|&&(i, j)| f(&a[i]) == f(&b[j])).count();
        let pitch_deltas: Vec<f64> =
            paired.iter().filter_map(|&(i, j)| Some((b[j].pitch? - a[i].pitch?).abs())).collect();
        let (tuning_cents, key_kept) = tuning_and_key(&was.notes.context, &is.notes.context, v.cents());
        Check {
            failure: None,
            no_notes: notes == 0 && varied_notes == 0,
            start_12: boundaries(&a_starts, &b_starts, START_TOLERANCES_S[0]),
            start_50: boundaries(&a_starts, &b_starts, START_TOLERANCES_S[1]),
            end_50: boundaries(&ends(&sa), &ends(&sb), END_TOLERANCE_S),
            notes,
            varied_notes,
            pairs: paired.len(),
            silent_agree: agree(|n| n.silent),
            sibilant_agree: agree(|n| n.wholly_sibilant),
            pitch: Summary::of(&pitch_deltas),
            pitch_deltas,
            tuning_cents: Some(tuning_cents),
            key_kept,
            tempo_kept: tempo_kept(was.tempo.as_ref(), is.tempo.as_ref(), &v.v, v.cut_s(), duration_s),
        }
    }
}

/// Scores of one build under one variation, or their mean or spread over several.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
struct Scores {
    /// F-measures of the note starts at ±12 ms and ±50 ms, and of the ends at ±50 ms.
    start_f_12: f64,
    start_f_50: f64,
    end_f_50: f64,
    /// Median and 95th percentile of |Δ pitch|, cents.
    pitch_p50: f64,
    pitch_p95: f64,
    /// Shares of paired voiced notes more than 50 cents, an octave and a twelfth apart.
    pitch_apart: f64,
    pitch_octave: f64,
    pitch_twelfth: f64,
    /// Share of inputs with as many sounded notes.
    count_kept: f64,
    /// Share of paired notes whose silent flag, and wholly-sibilant flag, agree.
    silent_agreement: f64,
    sibilant_agreement: f64,
    /// Mean and 95th percentile of |Δ tuning|, cents.
    tuning_mean: f64,
    tuning_p95: f64,
    /// Share of inputs with the key kept.
    key_kept: f64,
    /// Share of inputs with a tempo in either detection that is kept.
    tempo_kept: f64,
    /// Inputs checked, without notes, and without a tempo.
    checked: f64,
    no_notes: f64,
    no_tempo: f64,
}

const SCORES: usize = 18;

impl Scores {
    fn to_array(self) -> [f64; SCORES] {
        [
            self.start_f_12,
            self.start_f_50,
            self.end_f_50,
            self.pitch_p50,
            self.pitch_p95,
            self.pitch_apart,
            self.pitch_octave,
            self.pitch_twelfth,
            self.count_kept,
            self.silent_agreement,
            self.sibilant_agreement,
            self.tuning_mean,
            self.tuning_p95,
            self.key_kept,
            self.tempo_kept,
            self.checked,
            self.no_notes,
            self.no_tempo,
        ]
    }

    fn from_array(a: [f64; SCORES]) -> Scores {
        let [
            start_f_12,
            start_f_50,
            end_f_50,
            pitch_p50,
            pitch_p95,
            pitch_apart,
            pitch_octave,
            pitch_twelfth,
            count_kept,
            silent_agreement,
            sibilant_agreement,
            tuning_mean,
            tuning_p95,
            key_kept,
            tempo_kept,
            checked,
            no_notes,
            no_tempo,
        ] = a;
        Scores {
            start_f_12,
            start_f_50,
            end_f_50,
            pitch_p50,
            pitch_p95,
            pitch_apart,
            pitch_octave,
            pitch_twelfth,
            count_kept,
            silent_agreement,
            sibilant_agreement,
            tuning_mean,
            tuning_p95,
            key_kept,
            tempo_kept,
            checked,
            no_notes,
            no_tempo,
        }
    }

    /// Pooled scores of `checks`; shares are over inputs with notes (tempo: with a tempo too).
    fn pooled<'a>(checks: impl IntoIterator<Item = &'a Check>) -> Scores {
        let all: Vec<&Check> = checks.into_iter().collect();
        let checks: Vec<&Check> = all.iter().copied().filter(|c| !c.no_notes).collect();
        let n = checks.len().max(1) as f64;
        let share = |f: &dyn Fn(&Check) -> bool| checks.iter().filter(|c| f(c)).count() as f64 / n;
        let sum = |f: fn(&Check) -> usize| checks.iter().map(|c| f(c)).sum::<usize>();
        let ratio = |a: usize, b: usize| if b == 0 { 1.0 } else { a as f64 / b as f64 };
        let pitch: Vec<f64> = checks.iter().flat_map(|c| c.pitch_deltas.iter().copied()).collect();
        // A failed check has no tuning: it counts as a semitone off.
        let tuning: Vec<f64> = checks.iter().map(|c| c.tuning_cents.unwrap_or(50.0)).collect();
        let with_tempo: Vec<bool> = checks.iter().filter_map(|c| c.tempo_kept).collect();
        let pairs = sum(|c| c.pairs);
        let [pitch_apart, pitch_octave, pitch_twelfth] = gross_pitch_shares(&pitch);
        Scores {
            start_f_12: Boundaries::sum(checks.iter().map(|c| &c.start_12)).f(),
            start_f_50: Boundaries::sum(checks.iter().map(|c| &c.start_50)).f(),
            end_f_50: Boundaries::sum(checks.iter().map(|c| &c.end_50)).f(),
            pitch_p50: percentile(&pitch, 50.0).unwrap_or(0.0),
            pitch_p95: percentile(&pitch, 95.0).unwrap_or(0.0),
            pitch_apart,
            pitch_octave,
            pitch_twelfth,
            count_kept: share(&|c| c.failure.is_none() && c.notes == c.varied_notes),
            silent_agreement: ratio(sum(|c| c.silent_agree), pairs),
            sibilant_agreement: ratio(sum(|c| c.sibilant_agree), pairs),
            tuning_mean: tuning.iter().sum::<f64>() / n,
            tuning_p95: percentile(&tuning, 95.0).unwrap_or(0.0),
            key_kept: share(&|c| c.key_kept),
            tempo_kept: with_tempo.iter().filter(|&&k| k).count() as f64 / with_tempo.len().max(1) as f64,
            checked: checks.len() as f64,
            no_notes: (all.len() - checks.len()) as f64,
            no_tempo: (checks.len() - with_tempo.len()) as f64,
        }
    }

    /// Field-wise mean and standard deviation of `all`.
    fn mean_and_spread(all: &[Scores]) -> (Scores, Scores) {
        let n = all.len().max(1) as f64;
        let arrays: Vec<[f64; SCORES]> = all.iter().map(|s| s.to_array()).collect();
        let mean: [f64; SCORES] = std::array::from_fn(|k| arrays.iter().map(|a| a[k]).sum::<f64>() / n);
        let sd: [f64; SCORES] = std::array::from_fn(|k| {
            if arrays.len() < 2 {
                return 0.0;
            }
            let ss = arrays.iter().map(|a| (a[k] - mean[k]).powi(2)).sum::<f64>();
            (ss / (arrays.len() - 1) as f64).sqrt()
        });
        (Scores::from_array(mean), Scores::from_array(sd))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct KindMean {
    variations: usize,
    mean: Scores,
    sd: Scores,
}

/// One build's detection of one input, and its checks.
#[derive(Serialize)]
struct InputRow {
    input: String,
    /// First word of the input name.
    group: String,
    /// Failure of the detection of the unchanged audio, if any.
    failure: Option<String>,
    /// Its sounded notes.
    notes: usize,
    /// By variation.
    checks: BTreeMap<String, Check>,
}

/// One build's results.
#[derive(Serialize)]
struct BuildReport {
    #[serde(flatten)]
    build: Build,
    /// By variation.
    pooled: BTreeMap<String, Scores>,
    /// By kind of variation.
    kinds: BTreeMap<String, KindMean>,
    /// The mean of the kinds' means.
    all_kinds: Scores,
    /// By input.
    inputs: Vec<InputRow>,
}

impl BuildReport {
    /// The report of `inputs` under the variations of `plan`.
    fn new(build: Build, inputs: Vec<InputRow>, plan: &Plan) -> BuildReport {
        let pooled: BTreeMap<String, Scores> = plan
            .names()
            .map(|name| (name.to_string(), Scores::pooled(inputs.iter().filter_map(|r| r.checks.get(name)))))
            .collect();
        let kinds: BTreeMap<String, KindMean> = Kind::ALL
            .iter()
            .map(|&kind| {
                // A variation no input has (a speed with no counterpart) is left out.
                let of_kind: Vec<Scores> =
                    plan.of(kind).map(|name| pooled[name]).filter(|p| p.checked + p.no_notes > 0.0).collect();
                let (mean, sd) = Scores::mean_and_spread(&of_kind);
                (kind.plural().to_string(), KindMean { variations: of_kind.len(), mean, sd })
            })
            .filter(|(_, m)| m.variations > 0)
            .collect();
        let means: Vec<Scores> = kinds.values().map(|m| m.mean).collect();
        let all_kinds = Scores::mean_and_spread(&means).0;
        BuildReport { build, pooled, kinds, all_kinds, inputs }
    }
}

#[derive(Serialize)]
struct ReportDoc<'a> {
    /// Recorded run whose corpus inputs were checked.
    reference: &'a Path,
    start_tolerances_s: [f64; 2],
    end_tolerance_s: f64,
    trim_margin_s: f64,
    builds: &'a [BuildReport],
}

/// Every build's row for `inp`; its audio files are under `out` only while detected.
fn check_input(inp: &InputRec, builds: &[Build], plan: &Plan, out: &Path) -> Result<Vec<InputRow>, String> {
    let audio = run::decode(inp)?;
    let file = |name: &str| out.join("audio").join(format!("{}.{name}.wav", sha256_hex(inp.id.as_bytes())));
    fsx::write(&file(ORIGINAL), wav::encode_f32(&audio))?;
    let variations: Vec<Varied> = variations(&audio, &inp.id, plan)
        .into_iter()
        .map(|(v, varied)| fsx::write(&file(&v.v.name), wav::encode_f32(&varied)).map(|()| v))
        .collect::<Result<_, String>>()?;
    let rows = builds.iter().map(|b| {
        let detect = |name: &str| -> Result<Result<Detected, String>, String> {
            let notes = notes_layout(out, &b.label, name).notes(&inp.id);
            Ok(match tempo::notes_document(&b.binary, &file(name), &notes)? {
                Ok(v) => Ok(Detected::of(&v).map_err(fsx::at(&notes))?),
                Err(failure) => Err(failure),
            })
        };
        let original = detect(ORIGINAL)?;
        let checks = variations
            .iter()
            .map(|v| Ok((v.v.name.clone(), Check::of(&original, &detect(&v.v.name)?, v, audio.duration_s()))))
            .collect::<Result<_, String>>()?;
        Ok(InputRow {
            input: inp.id.clone(),
            group: inp.name().split('-').next().unwrap_or_default().to_string(),
            failure: original.as_ref().err().cloned(),
            notes: original.as_ref().map_or(0, |d| d.notes.notes.iter().filter(|n| !n.silent).count()),
            checks,
        })
    });
    let rows = rows.collect::<Result<Vec<_>, String>>();
    for name in std::iter::once(ORIGINAL).chain(variations.iter().map(|v| v.v.name.as_str())) {
        let _ = std::fs::remove_file(file(name));
    }
    rows
}

/// Every build's report on `inputs` under `plan`, files under `out`.
fn measure(
    builds: Vec<Build>,
    inputs: &[InputRec],
    plan: &Plan,
    out: &Path,
    jobs: usize,
) -> Result<Vec<BuildReport>, String> {
    fsx::create_dir_all(&out.join("audio"))?;
    for b in &builds {
        for name in std::iter::once(ORIGINAL).chain(plan.names()) {
            let notes = notes_layout(out, &b.label, name).notes("");
            fsx::create_dir_all(notes.parent().expect("notes live in a directory"))?;
        }
    }
    let per_input: Vec<Vec<InputRow>> =
        run::par_map(inputs, jobs, |inp| check_input(inp, &builds, plan, out)).into_iter().collect::<Result<_, _>>()?;
    let mut per_build: Vec<Vec<InputRow>> = builds.iter().map(|_| Vec::new()).collect();
    for rows in per_input {
        for (of_build, row) in per_build.iter_mut().zip(rows) {
            of_build.push(row);
        }
    }
    Ok(builds.into_iter().zip(per_build).map(|(build, inputs)| BuildReport::new(build, inputs, plan)).collect())
}

impl Scores {
    /// The scores [`crate::accuracy`] gives.
    fn public(&self) -> NotesScores {
        NotesScores {
            start_f_12: self.start_f_12,
            start_f_50: self.start_f_50,
            end_f_50: self.end_f_50,
            pitch_p50: self.pitch_p50,
            pitch_p95: self.pitch_p95,
            pitch_apart: self.pitch_apart,
            pitch_octave: self.pitch_octave,
            count_kept: self.count_kept,
            key_kept: self.key_kept,
            tempo_kept: self.tempo_kept,
            checked: self.checked,
            no_notes: self.no_notes,
        }
    }
}

/// `build`'s scores on `inputs` under the given variations.
pub(crate) fn scores(
    build: Build,
    inputs: &[InputRec],
    shifts: &[f64],
    noise_leads: &[f64],
    trims: &[f64],
    out: &Path,
    jobs: usize,
) -> Result<NotesConsistency, String> {
    let plan = Plan::new(shifts, noise_leads, trims)?;
    let report = measure(vec![build], inputs, &plan, out, jobs)?.remove(0);
    Ok(NotesConsistency {
        variations: report.pooled.iter().map(|(k, s)| (k.clone(), s.public())).collect(),
        kinds: report
            .kinds
            .iter()
            .map(|(k, m)| {
                (k.clone(), KindScores { variations: m.variations, mean: m.mean.public(), sd: m.sd.public() })
            })
            .collect(),
    })
}

/// `notes-consistency`: checks every `--bin` on the corpus inputs of the recorded run.
pub(crate) fn run(args: &NotesConsistencyArgs) -> Result<ExitCode, String> {
    let NotesConsistencyArgs { bin, reference, out, only, shifts, noise_leads, trims, jobs } = args;
    let plan = Plan::new(shifts, noise_leads, trims)?;
    let refr = super::selected(run::RunRecord::read(reference)?, only)?;
    let mut inputs = super::reference_inputs(&refr)?;
    inputs.retain(|i| i.kind == InputKind::Corpus);
    if inputs.is_empty() {
        return Err(format!("{}: no corpus inputs selected", reference.display()));
    }
    let reports = measure(Build::all(bin)?, &inputs, &plan, out, jobs.get())?;
    for b in &reports {
        for (kind, m) in b.kinds.iter().map(|(k, m)| (k.as_str(), &m.mean)).chain([("all kinds", &b.all_kinds)]) {
            eprintln!(
                "eval: notes-consistency: {}: {kind}: {:.1} inputs ({:.1} without notes): start F {} / {} (12 / 50 \
                 ms), end F {}, pitch p95 {:.2} ct, pitch > 50 ct {:.2} % (octave {:.2} %, twelfth {:.2} %), count kept {}, tuning {:.2} ct, key kept {}, tempo kept {} \
                 ({:.1} without a tempo)",
                b.build.label,
                m.checked,
                m.no_notes,
                score(m.start_f_12),
                score(m.start_f_50),
                score(m.end_f_50),
                m.pitch_p95,
                m.pitch_apart * 100.0,
                m.pitch_octave * 100.0,
                m.pitch_twelfth * 100.0,
                score(m.count_kept),
                m.tuning_mean,
                score(m.key_kept),
                score(m.tempo_kept),
                m.no_tempo
            );
        }
    }
    fsx::write(&out.join("report.md"), markdown(reference, &plan, &reports))?;
    let doc = ReportDoc {
        reference,
        start_tolerances_s: START_TOLERANCES_S,
        end_tolerance_s: END_TOLERANCE_S,
        trim_margin_s: TRIM_MARGIN_S,
        builds: &reports,
    };
    fsx::write_json(&out.join("report.json"), &doc)?;
    eprintln!("eval: notes-consistency: {}", out.join("report.md").display());
    Ok(ExitCode::SUCCESS)
}

/// Columns of a table of [`Scores`].
const SCORE_COLUMNS: &str = "inputs | no notes | start F 12 ms | start F 50 ms | end F 50 ms | pitch p50 ct | pitch \
                             p95 ct | pitch > 50 ct % | octave % | twelfth % | count kept | silent agree | sibilant agree | tuning ct | tuning p95 ct | key \
                             kept | tempo kept | no tempo |";

/// `s` as a row of a table of [`SCORE_COLUMNS`].
fn score_cells(s: &Scores) -> String {
    format!(
        "{:.1} | {:.1} | {} | {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {} | {} | {} | {:.2} | {:.2} | {} | {} \
         | {:.1} |",
        s.checked,
        s.no_notes,
        score(s.start_f_12),
        score(s.start_f_50),
        score(s.end_f_50),
        s.pitch_p50,
        s.pitch_p95,
        s.pitch_apart * 100.0,
        s.pitch_octave * 100.0,
        s.pitch_twelfth * 100.0,
        score(s.count_kept),
        score(s.silent_agreement),
        score(s.sibilant_agreement),
        s.tuning_mean,
        s.tuning_p95,
        score(s.key_kept),
        score(s.tempo_kept),
        s.no_tempo
    )
}

/// `report.md`: kinds' means and spreads, each variation's pooled scores, then each input's start F.
fn markdown(reference: &Path, plan: &Plan, builds: &[BuildReport]) -> String {
    let mut s = String::from("# Note consistency on the corpus\n\n");
    let _ = writeln!(
        s,
        "{} corpus inputs of `{}`. Each build is checked against its own detection of the unchanged audio, the \
         variation's notes mapped back to the original's time.\n\n\
         * **speed**: the same samples at another rate: the pitches must change by 1200·log2(speed) cents. \
         **shift**: digital silence first. **noise-lead**: dither at {NOISE_LEAD_DBFS} dBFS first. **trim**: the \
         start cut off; only the notes from {TRIM_MARGIN_S} s after the cut are compared.\n\
         * **start F**: F-measure of the sounded notes' starts; **end F**: of their ends. **pitch**: |Δ pitch| of \
         the paired voiced notes, and the % of them more than {PITCH_APART_CENTS} ct apart, an octave apart and a \
         twelfth apart (1200 and 1900 ct within {OCTAVE_TOLERANCE_CENTS}). **count kept**: as many sounded notes. **silent / sibilant agree**: the paired \
         notes whose flag agrees. **tuning**: |Δ tuning| modulo a semitone. **tempo kept**: the map's average \
         tempo within 4 % of what it must be.\n\
         * **no notes**: inputs with no sounded note in either detection, checked on nothing; **no tempo**: inputs \
         with notes but no tempo in either detection, left out of the tempo's rate.\n",
        builds.first().map_or(0, |b| b.inputs.len()),
        reference.display(),
    );
    write_by_kind(&mut s, builds);
    let _ =
        write!(s, "\n## By variation\n\n| variation | build | {SCORE_COLUMNS}\n|---|---|{}\n", "---|".repeat(SCORES));
    for name in plan.names() {
        for b in builds {
            let _ = writeln!(s, "| {name} | {} | {}", b.build.label, score_cells(&b.pooled[name]));
        }
    }
    write_by_input(&mut s, plan, builds);
    s
}

/// Every build's mean and spread over each kind's variations, then the mean of the kinds.
fn write_by_kind(s: &mut String, builds: &[BuildReport]) {
    let _ = write!(
        s,
        "## By kind\n\nThe mean over each kind's variations, then (**± sd**) their standard deviation. **all kinds**: \
         the mean of the four.\n\n| kind | build | variations | {SCORE_COLUMNS}\n|---|---|---|{}\n",
        "---|".repeat(SCORES)
    );
    for kind in Kind::ALL.map(Kind::plural) {
        for b in builds {
            let Some(m) = b.kinds.get(kind) else { continue };
            let _ = writeln!(s, "| {kind} | {} | {} | {}", b.build.label, m.variations, score_cells(&m.mean));
            if m.variations > 1 {
                let _ = writeln!(s, "| {kind} ± sd | {} | | {}", b.build.label, score_cells(&m.sd));
            }
        }
    }
    for b in builds {
        let _ = writeln!(s, "| all kinds | {} | {} | {}", b.build.label, b.kinds.len(), score_cells(&b.all_kinds));
    }
}

/// Each input's start F at 12 ms, of the speed variation and the mean over each kind's.
fn write_by_input(s: &mut String, plan: &Plan, builds: &[BuildReport]) {
    s.push_str(
        "\n## By input\n\nThe start F at 12 ms of each input, of the speed variation and the mean over each \
         kind's.\n\n| input | build | notes | speed | shifts | noise-leads | trims |\n|---|---|---|---|---|---|---|\n",
    );
    for i in 0..builds.first().map_or(0, |b| b.inputs.len()) {
        for b in builds {
            let r = &b.inputs[i];
            let mean_f = |kind: Kind| {
                let fs: Vec<f64> = plan.of(kind).filter_map(|n| r.checks.get(n)).map(|c| c.start_12.f()).collect();
                if fs.is_empty() { "-".to_string() } else { score(fs.iter().sum::<f64>() / fs.len() as f64) }
            };
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} | {} | {} |",
                r.input,
                b.build.label,
                r.failure.as_deref().map_or(r.notes.to_string(), str::to_owned),
                mean_f(Kind::Speed),
                mean_f(Kind::Shift),
                mean_f(Kind::NoiseLead),
                mean_f(Kind::Trim)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::fixtures::doc;
    use serde_json::json;

    /// Notes tiling time from the first start to `end`; each lasts until the next.
    fn tiled(notes: &[(f64, Option<f64>)], end: f64) -> Vec<(f64, f64, Option<f64>)> {
        let ends = notes.iter().skip(1).map(|n| n.0).chain([end]);
        notes.iter().zip(ends).map(|(&(s, p), e)| (s, e - s, p)).collect()
    }

    /// [`tiled`] notes with tuning anchor and key set.
    fn document(notes: &[(f64, Option<f64>)], end: f64, anchor: f64, key: &str) -> Value {
        let mut v = doc(&tiled(notes, end));
        v["context"]["tuning_anchor"] = json!(anchor);
        v["context"]["key"] = json!(key);
        v
    }

    #[expect(clippy::unnecessary_wraps, reason = "`Check::of` takes each side as a run's `Result`")]
    fn detected(v: &Value) -> Result<Detected, String> {
        Ok(Detected::of(v).unwrap())
    }

    /// The original's notes in most tests, over 3 s: silent at 2.3 s, sibilant at 2.5 s.
    const NOTES: [(f64, Option<f64>); 7] = [
        (0.0, None),
        (0.5, Some(6000.0)),
        (1.3, Some(6200.0)),
        (1.9, Some(6400.0)),
        (2.3, None),
        (2.5, Some(6500.0)),
        (2.6, Some(6300.0)),
    ];

    fn original() -> Value {
        let mut v = document(&NOTES, 3.0, 6036.0, "C Major");
        v["notes"][5]["sibilant"]["wholly_sibilant"] = json!(true);
        v
    }

    /// [`NOTES`] with starts (but the first) mapped by `f` and pitches by `pitch`.
    fn moved(f: impl Fn(f64) -> f64, pitch: impl Fn(f64) -> f64) -> Vec<(f64, Option<f64>)> {
        NOTES.iter().map(|&(s, p)| (if s == 0.0 { 0.0 } else { f(s) }, p.map(&pitch))).collect()
    }

    fn varied(name: &str, kind: Kind, speed: f64, shift_s: f64) -> Varied {
        Varied { v: Variation { name: name.into(), speed, shift_s }, kind }
    }

    fn shift() -> Varied {
        varied("shift-0.25s", Kind::Shift, 1.0, 0.25)
    }

    /// Check of `is` against [`original`] over 3 s, its sixth note made sibilant.
    fn check(is: &Value, v: &Varied) -> Check {
        let mut is = is.clone();
        if is["notes"].as_array().unwrap().len() > 5 {
            is["notes"][5]["sibilant"]["wholly_sibilant"] = json!(true);
        }
        Check::of(&detected(&original()), &detected(&is), v, 3.0)
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn variations_are_named_and_made_in_order() {
        let plan = Plan::new(&[0.25, 1.0], &[0.5], &[0.002, 1.0]).unwrap();
        let names: Vec<&str> = plan.names().collect();
        assert_eq!(names, ["speed", "shift-0.25s", "shift-1s", "noise-lead-0.5s", "trim-0.002s", "trim-1s"]);
        assert_eq!(plan.of(Kind::Trim).collect::<Vec<_>>(), ["trim-0.002s", "trim-1s"]);
        assert!(Plan::new(&[0.25], &[0.5, 0.5], &[]).is_err());

        let a = Audio { sr: 1000, channels: 2, data: (0..2000).map(|k| 0.1 + k as f32 / 4000.0).collect() };
        let all = variations(&a, "corpus.x", &plan);
        // 1000 Hz has no counterpart, and a trim of the whole second leaves nothing.
        let names: Vec<&str> = all.iter().map(|(v, _)| v.v.name.as_str()).collect();
        assert_eq!(names, ["shift-0.25s", "shift-1s", "noise-lead-0.5s", "trim-0.002s"]);
        let (lead, noisy) = &all[2];
        assert_eq!((lead.kind, lead.v.shift_s, noisy.frames()), (Kind::NoiseLead, 0.5, 1500));
        let dither = &noisy.data[..1000];
        let rms = (dither.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / 1000.0).sqrt();
        assert!((20.0 * rms.log10() + 100.0).abs() < 1.0, "{rms}");
        assert!(dither.iter().all(|&x| x != 0.0 && f64::from(x.abs()) < 2.0 * 1.5f64.sqrt() * 1e-5));
        assert_eq!(noisy.data[1000..], a.data);
        // Same input, same dither; another input, another.
        assert_eq!(variations(&a, "corpus.x", &plan)[2].1, *noisy);
        assert_ne!(variations(&a, "corpus.y", &plan)[2].1, *noisy);
        let (trim, trimmed) = &all[3];
        assert_eq!((trim.v.shift_s, trim.cut_s(), trim.v.original_time(0.0)), (-0.002, 0.002, 0.002));
        assert!(near(trim.compared_from_s(), 0.502) && all[0].0.compared_from_s() == f64::NEG_INFINITY);
        assert_eq!(trimmed.data, a.data[4..]);

        let b = Audio { sr: 44100, channels: 1, data: vec![0.5; 100] };
        let speed = &variations(&b, "corpus.x", &plan)[0];
        assert_eq!((speed.0.kind, speed.1.sr, &speed.1.data), (Kind::Speed, 48000, &b.data));
        assert!(near(speed.0.cents(), 1200.0 * (160.0f64 / 147.0).log2()));
    }

    #[test]
    fn notes_are_mapped_back_to_the_original_time() {
        let notes = [(0.0, None), (0.2, Some(6000.0)), (0.3, None), (0.5, Some(7347.0))];
        let d = Detection::parse(&doc(&tiled(&notes, 1.0))).unwrap();
        let spans_are = |got: &[Timed], want: &[(f64, f64, Option<f64>)]| {
            got.len() == want.len()
                && got.iter().zip(want).all(|(n, w)| {
                    near(n.start, w.0) && near(n.end, w.1) && n.pitch.zip(w.2).is_none_or(|(p, q)| near(p, q))
                })
        };
        // At twice the speed, 1200 cents higher.
        let fast = in_original_time(&d, &varied("speed", Kind::Speed, 2.0, 0.0));
        let want = [(0.0, 0.4, None), (0.4, 0.6, Some(4800.0)), (0.6, 1.0, None), (1.0, 2.0, Some(6147.0))];
        assert!(spans_are(&fast, &want), "{fast:?}");
        assert!(fast[1].pitch.is_some() && fast[0].silent && fast[2].pitch.is_none());
        // After 0.25 s of lead: a note reaching back before the start is clipped there.
        let led = in_original_time(&d, &shift());
        let want = [(-0.25, -0.05, None), (0.0, 0.05, Some(6000.0)), (0.05, 0.25, None), (0.25, 0.75, Some(7347.0))];
        assert!(spans_are(&led, &want), "{led:?}");
        // A trim of 1 s: everything a second later.
        let trimmed = in_original_time(&d, &varied("trim-1s", Kind::Trim, 1.0, -1.0));
        assert!(spans_are(&trimmed[1..2], &[(1.2, 1.3, Some(6000.0))]), "{trimmed:?}");
    }

    #[test]
    fn times_match_once_closest_first() {
        assert_eq!(match_times(&[1.0, 1.02, 2.0], &[1.015, 2.06, 3.0], 0.05), [(1, 0)]);
        assert_eq!(match_times(&[1.0, 1.02, 2.0], &[1.015, 2.05, 3.0], 0.05), [(1, 0), (2, 1)]);
        assert_eq!(match_times(&[1.0, 1.1], &[1.04, 1.06], 0.05), [(0, 0), (1, 1)]);
        assert_eq!(match_times(&[], &[1.0], 0.05), []);
        let b = Boundaries::of(&[1.0, 1.02, 2.0], &[1.015, 2.05, 3.0], &[0.0; 3], &[0.0; 3], 0.05, 0.0);
        assert_eq!((b, b.f()), (Boundaries { matched: 2, original: 3, varied: 3 }, 2.0 / 3.0));
        assert_eq!(Boundaries::default().f(), 1.0);
    }

    #[test]
    fn a_boundary_counts_from_the_margin_when_it_or_its_partner_does() {
        // Starts either side of 1.5 s: the pair counts, both notes.
        let (a, b) = ([1.0, 1.49, 2.0, 2.5], [1.0, 1.51, 2.0, 3.0]);
        let both = Boundaries::of(&a, &b, &a, &b, 0.05, 1.5);
        assert_eq!(both, Boundaries { matched: 2, original: 3, varied: 3 });
        // Ends are counted by where their notes start.
        let ends = Boundaries::of(&[1.2, 1.7], &[1.2, 1.8], &[1.0, 1.49], &[1.0, 1.51], 0.05, 1.5);
        assert_eq!(ends, Boundaries { matched: 0, original: 0, varied: 1 });
        let sum = Boundaries::sum([&both, &ends]);
        assert_eq!((sum, sum.f()), (Boundaries { matched: 2, original: 3, varied: 4 }, 4.0 / 7.0));
    }

    #[test]
    fn notes_pair_by_overlap() {
        let t = |start: f64, end: f64| Timed { start, end, silent: false, wholly_sibilant: false, pitch: None };
        let a = [t(0.0, 1.0), t(1.0, 1.2), t(1.2, 3.0)];
        let b = [t(0.0, 0.9), t(0.9, 2.0), t(2.0, 3.1)];
        assert_eq!(pairs(&a, &b), [(0, 0), (2, 2)]);
        assert_eq!(pairs(&a, &[]), []);
    }

    #[test]
    fn tuning_and_key_follow_the_pitch_modulo_a_semitone() {
        let c = |anchor: f64, key: Option<&str>| Context {
            tuning_anchor: anchor,
            tuning_a440: anchor - 6000.0,
            key: key.map(String::from),
            tempo: None,
        };
        let close = |(t, k): (f64, bool), want: (f64, bool)| near(t, want.0) && k == want.1;
        assert!(close(tuning_and_key(&c(6036.0, Some("C Major")), &c(6040.0, Some("C Major")), 0.0), (4.0, true)));
        // From +49 to -49 cents is 2 cents, and the key a semitone up names the same notes.
        assert!(close(tuning_and_key(&c(6049.0, Some("B Minor")), &c(5951.0, Some("C Minor")), 0.0), (2.0, true)));
        assert!(close(tuning_and_key(&c(6049.0, Some("B Minor")), &c(5951.0, Some("B Minor")), 0.0), (2.0, false)));
        // 146.7 cents faster: the anchor wraps two semitones down, and C major becomes D major.
        let fast = |key| tuning_and_key(&c(6036.0, Some("C Major")), &c(5982.7, Some(key)), 146.7);
        assert!(close(fast("D Major"), (0.0, true)) && close(fast("C# Major"), (0.0, false)));
        assert!(close(tuning_and_key(&c(6036.0, Some("A# Minor")), &c(6036.0, None), 0.0), (0.0, false)));
        assert!(close(tuning_and_key(&c(6036.0, None), &c(6030.0, None), 0.0), (6.0, true)));
        assert_eq!(transposed("A# Minor", 3).as_deref(), Some("C# Minor"));
        assert_eq!((transposed("Bb Major", 1), transposed("C", 1)), (None, None));
    }

    #[test]
    fn notes_that_follow_the_variation_agree_everywhere() {
        let c = check(&document(&moved(|s| s + 0.25, |p| p), 3.25, 6036.0, "C Major"), &shift());
        let all = Boundaries { matched: 5, original: 5, varied: 5 };
        assert_eq!((c.failure.clone(), c.no_notes, c.start_12, c.start_50, c.end_50), (None, false, all, all, all));
        assert_eq!((c.notes, c.varied_notes, c.pairs, c.silent_agree, c.sibilant_agree), (5, 5, 7, 7, 7));
        assert_eq!(
            (c.pitch.n, c.pitch.max, c.tuning_cents, c.key_kept, c.tempo_kept),
            (4, 0.0, Some(0.0), true, Some(true))
        );

        // 160/147 times the speed and pitch; the anchor wraps two semitones down.
        let speed = 160.0 / 147.0;
        let cents = 1200.0 * f64::log2(speed);
        let mut fast = document(&moved(|s| s / speed, |p| p + cents), 3.0 / speed, 6036.0 + cents - 200.0, "D Major");
        fast["context"]["tempo"]["anchors"] = json!([["0", 0.5 / speed], ["1", 1.0 / speed], ["2", 1.5 / speed]]);
        let c = check(&fast, &varied(SPEED, Kind::Speed, speed, 0.0));
        assert_eq!((c.start_12, c.end_50, c.key_kept, c.tempo_kept), (all, all, true, Some(true)));
        assert!(c.pitch.n == 4 && c.pitch.max < 1e-9 && c.tuning_cents.unwrap() < 1e-9, "{c:?}");
    }

    #[test]
    fn notes_that_move_or_change_lose_their_scores() {
        // Note at 1.3 s 20 ms late, 1.9 s a quarter tone up, a sibilant voiced, a note at 3.15 s;
        // another key, tuning and tempo.
        let mut notes =
            moved(|s| s + 0.25 + if s == 1.3 { 0.02 } else { 0.0 }, |p| if p == 6400.0 { p + 50.0 } else { p });
        notes.push((3.15, Some(6100.0)));
        let mut is = document(&notes, 3.25, 6040.0, "G Major");
        is["context"]["tempo"]["anchors"] = json!([["0", 0.5], ["1", 1.1], ["2", 1.7]]);
        let c = Check::of(&detected(&original()), &detected(&is), &shift(), 3.0);
        assert_eq!(c.start_12, Boundaries { matched: 4, original: 5, varied: 6 });
        assert_eq!(c.start_50, Boundaries { matched: 5, original: 5, varied: 6 });
        assert_eq!(c.end_50, Boundaries { matched: 5, original: 5, varied: 6 });
        assert_eq!((c.notes, c.varied_notes, c.pairs, c.silent_agree, c.sibilant_agree), (5, 6, 7, 7, 6));
        assert_eq!((c.pitch.n, c.pitch.max), (4, 50.0));
        assert_eq!((c.tuning_cents, c.key_kept, c.tempo_kept), (Some(4.0), false, Some(false)));

        // A failed run counts as zero, and so does a lost tempo.
        let failed = Check::of(&detected(&original()), &Err("exit 1".into()), &shift(), 3.0);
        let zero = Boundaries { matched: 0, original: 5, varied: 0 };
        assert_eq!(
            (failed.failure.as_deref(), failed.start_12, failed.notes, failed.tempo_kept),
            (Some("exit 1"), zero, 5, Some(false))
        );
        let failed = Check::of(&Err("exit 2".into()), &detected(&original()), &shift(), 3.0);
        assert_eq!(failed.failure.as_deref(), Some("exit 2"));
        let mut lost = original();
        (lost["context"]["tempo"], lost["context"]["tempo_bpm"]) = (Value::Null, Value::Null);
        assert_eq!(check(&lost, &varied("shift-0s", Kind::Shift, 1.0, 0.0)).tempo_kept, Some(false));
    }

    #[test]
    fn a_trim_compares_the_notes_from_half_a_second_after_the_cut() {
        // Cut at 1.2 s: notes from 1.7 s compared.
        let trim = varied("trim-1.2s", Kind::Trim, 1.0, -1.2);
        let notes = [
            (0.0, Some(6000.0)),
            (0.1, Some(6200.0)),
            (0.72, Some(6400.0)),
            (1.1, None),
            (1.3, Some(6500.0)),
            (1.4, Some(6300.0)),
        ];
        let mut is = document(&notes, 1.8, 6036.0, "C Major");
        is["context"]["tempo"]["anchors"] = json!([["0", 0.1], ["1", 0.6], ["2", 1.1]]);
        let c = check(&is, &trim);
        // Sounded notes starting from 1.7 s: those at 1.92, 2.5 and 2.6 s.
        assert_eq!(c.start_12, Boundaries { matched: 2, original: 3, varied: 3 });
        assert_eq!(c.start_50, Boundaries { matched: 3, original: 3, varied: 3 });
        assert_eq!((c.notes, c.varied_notes, c.pairs, c.tempo_kept), (3, 3, 4, Some(true)));
        // A trim that leaves no sounded note after the margin has nothing to check.
        let late = varied("trim-2.9s", Kind::Trim, 1.0, -2.9);
        let c = check(&document(&[(0.0, None)], 0.1, 6036.0, "C Major"), &late);
        assert!(c.no_notes && c.start_12.f() == 1.0, "{c:?}");
    }

    /// Check with 10 notes and `n` varied; `start_12` matched boundaries; pitch errors `pitch`.
    fn made(start_12: usize, n: usize, pitch: &[f64], tempo_kept: Option<bool>) -> Check {
        let b = Boundaries { matched: start_12, original: 10, varied: 10 };
        Check {
            start_12: b,
            start_50: b,
            end_50: b,
            notes: 10,
            varied_notes: n,
            pairs: 10,
            silent_agree: 10,
            sibilant_agree: 9,
            pitch_deltas: pitch.to_vec(),
            pitch: Summary::of(pitch),
            tuning_cents: Some(2.0),
            key_kept: n == 10,
            tempo_kept,
            ..Check::default()
        }
    }

    #[test]
    fn gross_pitch_differences_are_shares_of_the_paired_voiced_notes() {
        let [apart, octave, twelfth] = gross_pitch_shares(&[0.0, 50.0, 50.1, 1100.0, 1300.1, 1250.0, 1899.0, 2101.0]);
        assert_eq!((apart, octave, twelfth), (6.0 / 8.0, 2.0 / 8.0, 1.0 / 8.0));
        assert_eq!(gross_pitch_shares(&[]), [0.0; 3]);
        // Pooled over paired notes, not averaged over inputs.
        let checks = [made(10, 10, &[1.0, 1200.0, 3.0], Some(true)), made(10, 10, &[1900.0], None)];
        let p = Scores::pooled(&checks);
        assert_eq!((p.pitch_apart, p.pitch_octave, p.pitch_twelfth), (0.5, 0.25, 0.25));
        // One of four voiced notes an octave off shows.
        let down = |p: f64| if p == 6200.0 { p - 1200.0 } else { p };
        let c = check(&document(&moved(|s| s + 0.25, down), 3.25, 6036.0, "C Major"), &shift());
        let p = Scores::pooled([&c]);
        assert_eq!((c.pitch.n, p.pitch_octave, p.pitch_apart, p.pitch_twelfth), (4, 0.25, 0.25, 0.0));
    }

    #[test]
    fn checks_pool_over_inputs_and_kinds() {
        let none = Check { no_notes: true, ..Check::default() };
        let checks = [made(10, 10, &[1.0, 2.0], Some(true)), made(5, 11, &[3.0], None), none.clone()];
        let p = Scores::pooled(&checks);
        assert_eq!((p.checked, p.no_notes, p.no_tempo), (2.0, 1.0, 1.0));
        assert_eq!((p.start_f_12, p.end_f_50, p.count_kept, p.key_kept, p.tempo_kept), (0.75, 0.75, 0.5, 0.5, 1.0));
        assert_eq!((p.pitch_p50, p.silent_agreement, p.sibilant_agreement, p.tuning_mean), (2.0, 1.0, 0.9, 2.0));
        assert!(near(p.pitch_p95, 2.9));
        let failed = Check { failure: Some("exit 1".into()), ..made(0, 0, &[], Some(false)) };
        let f = Scores::pooled([&failed]);
        assert_eq!((f.start_f_12, f.count_kept, f.tempo_kept), (0.0, 0.0, 0.0));
        assert_eq!(Scores::from_array(p.to_array()), p);

        let plan = Plan::new(&[0.25, 1.0], &[], &[0.5]).unwrap();
        let row = |input: &str, checks: Vec<(&str, Check)>| InputRow {
            input: input.into(),
            group: "music".into(),
            failure: None,
            notes: 10,
            checks: checks.into_iter().map(|(n, c)| (n.to_string(), c)).collect(),
        };
        let rows = vec![
            row(
                "corpus.a",
                vec![
                    ("shift-0.25s", made(10, 10, &[1.0], Some(true))),
                    ("shift-1s", made(5, 10, &[], Some(true))),
                    ("trim-0.5s", made(8, 10, &[], None)),
                ],
            ),
            row("corpus.b", vec![("shift-0.25s", made(10, 10, &[], Some(true))), ("shift-1s", none)]),
        ];
        let build = Build { label: "v10".into(), binary: "v10".into(), binary_sha256: String::new() };
        let report = BuildReport::new(build, rows, &plan);
        // The speed variation has no input: no kind.
        assert_eq!(report.kinds.keys().collect::<Vec<_>>(), ["shifts", "trims"]);
        let shifts = &report.kinds["shifts"];
        assert_eq!(
            (shifts.variations, shifts.mean.start_f_12, shifts.mean.checked, shifts.mean.no_notes),
            (2, 0.75, 1.5, 0.5)
        );
        assert!(near(shifts.sd.start_f_12, 0.125f64.sqrt()), "{:?}", shifts.sd);
        assert!(near(report.all_kinds.start_f_12, (0.75 + 0.8) / 2.0));
        let md = markdown(Path::new("ref"), &plan, &[report]);
        assert!(md.contains("| shifts | v10 | 2 | 1.5 | 0.5 | 0.750 |"), "{md}");
        assert!(md.contains("| shifts ± sd | v10 | | 0.7 | 0.7 | 0.354 |"), "{md}");
        assert!(md.contains("| all kinds | v10 | 2 | "), "{md}");
        assert!(md.contains("| trim-0.5s | v10 | 1.0 | 0.0 | 0.800 |"), "{md}");
        assert!(md.contains("| corpus.a | v10 | 10 | - | 0.750 | - | 0.800 |"), "{md}");
        assert!(md.contains("| corpus.b | v10 | 10 | - | 1.000 | - | - |"), "{md}");
    }
}
