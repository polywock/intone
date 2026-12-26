//! Framing tests: leading silence shifts the grid, so starts should move by just the silence.

use std::collections::BTreeMap;
use std::ops::AddAssign;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use super::engine::framing_diag::first_block_separations;
use super::engine::oracle::{Curves, take_notes};
use super::engine::{self, SepFlags, Separation};
use super::{Note, notes, post};
use crate::audio::Audio;
use crate::dsp::GRID_RATE;
use crate::error::Result;
use crate::util::par;

/// The tolerance of a matching start, seconds.
const TOLERANCE_S: f64 = 0.012;
/// An unmatched start this close (s) to one of the other run's moved rather than went.
const MOVED_S: f64 = 0.05;
/// Segments of the two runs starting this close (s) are the same segment.
const SAME_SEGMENT_S: f64 = 0.01;
/// Pitches this close (cents) are the same pitch.
const SAME_PITCH_CENTS: f64 = 50.0;
/// Anchors this close (s) have not moved.
const SAME_ANCHOR_S: f64 = 0.005;
/// Only starts this long (s) before the end of the first block count.
const BLOCK_END_MARGIN_S: f64 = 0.1;
/// Quality from which a diagnostic counts a point as voiced.
const VOICED: f64 = 0.5;

/// `a` with `frames` frames of digital silence before it.
fn after_silence(a: &Audio, frames: usize) -> Audio {
    let mut mono = vec![0.0; frames];
    mono.extend_from_slice(&a.mono);
    let mut samples = vec![0.0; frames * a.n_channels];
    samples.extend_from_slice(&a.samples);
    Audio { mono, samples, ..a.clone() }
}

/// Frames of silence lasting `points` grid points at `sr`.
pub(crate) fn lead_frames(points: f64, sr: f64) -> usize {
    (points * sr / GRID_RATE).round() as usize
}

/// The audio at `path`.
pub(crate) fn load(path: &Path) -> Audio {
    crate::audio::load(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The audio files listed in the file `NOTEBEND_FRAMING_INPUTS` names; `None` when it is unset.
pub(crate) fn input_paths() -> Option<Vec<PathBuf>> {
    let list = std::env::var("NOTEBEND_FRAMING_INPUTS").ok()?;
    Some(std::fs::read_to_string(list).expect("the list").lines().map(PathBuf::from).collect())
}

/// The shift `NOTEBEND_FRAMING_SHIFT` gives, in grid points, else `default`.
pub(crate) fn shift_points<T: FromStr>(default: T) -> T
where
    T::Err: std::fmt::Debug,
{
    std::env::var("NOTEBEND_FRAMING_SHIFT").map_or(default, |s| s.parse().expect("a number of points"))
}

/// Whether `NOTEBEND_FRAMING_VERBOSE` asks for details.
pub(crate) fn verbose() -> bool {
    std::env::var("NOTEBEND_FRAMING_VERBOSE").is_ok()
}

/// Which of sorted times `a` and `b` match within [`TOLERANCE_S`], one to one, closest first.
fn pairing(a: &[f64], b: &[f64]) -> (Vec<bool>, Vec<bool>) {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    let mut j0 = 0;
    for (i, &x) in a.iter().enumerate() {
        while j0 < b.len() && b[j0] < x - TOLERANCE_S {
            j0 += 1;
        }
        let near = b[j0..].iter().take_while(|&&y| y <= x + TOLERANCE_S);
        pairs.extend(near.enumerate().map(|(k, &y)| ((y - x).abs(), i, j0 + k)));
    }
    pairs.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)).then(p.2.cmp(&q.2)));
    let (mut used_a, mut used_b) = (vec![false; a.len()], vec![false; b.len()]);
    for (_, i, j) in pairs {
        if !used_a[i] && !used_b[j] {
            (used_a[i], used_b[j]) = (true, true);
        }
    }
    (used_a, used_b)
}

/// Matched starts of two runs, and how many each has.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    matched: usize,
    was: usize,
    is: usize,
}

impl Counts {
    /// The counts of sorted times `was` and `is`, matched by [`pairing`].
    fn of(was: &[f64], is: &[f64]) -> Counts {
        let matched = pairing(was, is).0.into_iter().filter(|&m| m).count();
        Counts { matched, was: was.len(), is: is.len() }
    }

    /// The F-measure; 1 when neither run has a start.
    fn f(self) -> f64 {
        let total = self.was + self.is;
        if total == 0 { 1.0 } else { 2.0 * self.matched as f64 / total as f64 }
    }
}

impl AddAssign for Counts {
    fn add_assign(&mut self, other: Counts) {
        self.matched += other.matched;
        self.was += other.was;
        self.is += other.is;
    }
}

/// Match counts of the unshifted and shifted times, by step.
type Agreement = Vec<(&'static str, Counts)>;

/// Starts of each step of detecting `a`, including the refined notes.
fn step_starts(a: &Audio) -> Result<Vec<(&'static str, Vec<f64>)>> {
    let sr = f64::from(a.sr);
    let e = engine::analyze(&a.mono, sr)?;
    let mut steps = notes::step_starts(&e)?;
    let refined = post::refine(&notes::make_notes(&e)?, a, &e)?;
    steps.push(("refined", refined.iter().filter(|n| !n.silent).map(|n| n.start as f64 / sr).collect()));
    Ok(steps)
}

/// How each step agrees with detecting `a` after `frames` of silence.
fn agreement(a: &Audio, frames: usize) -> Result<Agreement> {
    let shift_s = frames as f64 / f64::from(a.sr);
    let (was, is) = (step_starts(a)?, step_starts(&after_silence(a, frames))?);
    Ok(was
        .into_iter()
        .zip(is)
        .map(|((step, a), (_, b))| {
            // A start in the silence is the audio's start.
            let b: Vec<f64> = b.iter().map(|t| (t - shift_s).max(0.0)).collect();
            (step, Counts::of(&a, &b))
        })
        .collect())
}

/// Agreements of `all`, summed by step.
fn pooled(all: &[Agreement]) -> Agreement {
    let mut out = all[0].clone();
    for a in &all[1..] {
        for ((_, sum), (_, c)) in out.iter_mut().zip(a) {
            *sum += *c;
        }
    }
    out
}

/// Pooled agreement, by step, of `paths` under `points` grid points of silence.
fn pooled_agreement(paths: &[PathBuf], points: f64) -> Agreement {
    let all: Vec<Agreement> = par::map(paths.len(), |k| {
        let p = &paths[k];
        let a = load(p);
        let frames = lead_frames(points, f64::from(a.sr));
        agreement(&a, frames).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    });
    pooled(&all)
}

/// Per-key sums of `tallies`.
fn summed<K: Ord, V: AddAssign + Default>(tallies: impl IntoIterator<Item = BTreeMap<K, V>>) -> BTreeMap<K, V> {
    let mut total = BTreeMap::new();
    for tally in tallies {
        for (k, v) in tally {
            *total.entry(k).or_default() += v;
        }
    }
    total
}

/// How many of something, and how long they last in all (s).
#[derive(Clone, Copy, Debug, Default)]
struct Share {
    count: usize,
    seconds: f64,
}

impl Share {
    fn one(seconds: f64) -> Share {
        Share { count: 1, seconds }
    }
}

impl AddAssign for Share {
    fn add_assign(&mut self, other: Share) {
        self.count += other.count;
        self.seconds += other.seconds;
    }
}

#[test]
fn matching_is_one_to_one_and_closest_first() {
    let counts = |matched, was, is| Counts { matched, was, is };
    assert_eq!(Counts::of(&[1.0, 1.005, 2.0], &[1.004, 2.02, 3.0]).matched, 1);
    assert_eq!(Counts::of(&[1.0, 1.02], &[1.01, 1.011]).matched, 2);
    assert_eq!(Counts::of(&[], &[1.0]), counts(0, 0, 1));
    assert_eq!(counts(2, 3, 3).f(), 2.0 / 3.0);
    assert_eq!(pooled(&[vec![("a", counts(1, 2, 3))], vec![("a", counts(2, 2, 2))]]), [("a", counts(3, 4, 5))]);
}

/// Starts mostly stay put under half a grid point of silence; the floors sit just below that.
#[test]
fn notes_move_with_half_a_grid_point_of_silence() {
    let names = ["arabella", "girl_humming", "man_nonsense", "miguel", "squeeky_alien"];
    let paths: Vec<PathBuf> = names
        .iter()
        .filter(|n| !notebend_testkit::cases::is_absent(n))
        .map(|n| notebend_testkit::cases::audio_path(notebend_testkit::cases::input(n)).to_path_buf())
        .collect();
    let pooled = pooled_agreement(&paths, 0.5);
    let of = |step: &str| pooled.iter().find(|(s, _)| *s == step).map(|&(_, c)| c.f()).expect("a step");
    let text = pooled.iter().map(|&(s, c)| format!("{s} {:.3}", c.f())).collect::<Vec<_>>().join(", ");
    assert!(of("separations") >= SEPARATIONS_FLOOR && of("refined") >= NOTES_FLOOR, "{text}");
}

/// Floors of [`notes_move_with_half_a_grid_point_of_silence`].
const SEPARATIONS_FLOOR: f64 = 0.91;
const NOTES_FLOOR: f64 = 0.88;

/// Diagnostic: per-step agreement over the files in `NOTEBEND_FRAMING_INPUTS`, after the shift.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_by_step() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(0.5);
    for (step, c) in pooled_agreement(&paths, points) {
        println!("framing {points} points: {step:20} F12 {:.3} ({} / {})", c.f(), c.was, c.is);
    }
}

/// The kind of evidence a refined note starts on.
fn start_kind(n: &Note) -> &'static str {
    let Some(s) = &n.separation else { return "none" };
    let f = s.flags;
    if f.intersects(SepFlags::SIBILANT) {
        "sibilant"
    } else if f == SepFlags::PITCHED_ONSET {
        "pitched-only"
    } else if f.intersects(SepFlags::PITCHED_ONSET) {
        "pitched+band"
    } else if f.intersects(SepFlags::ENERGY_MATCH) {
        "energy"
    } else if f.is_pitch_change() {
        "pitch-change"
    } else {
        "band"
    }
}

/// Starts (s) of the refined sounding notes of `a`, with the kind of evidence each starts on.
fn refined_starts(a: &Audio) -> Vec<(f64, &'static str)> {
    let sr = f64::from(a.sr);
    let e = engine::analyze(&a.mono, sr).unwrap();
    let refined = post::refine(&notes::make_notes(&e).unwrap(), a, &e).unwrap();
    refined.iter().filter(|n| !n.silent).map(|n| (n.start as f64 / sr, start_kind(n))).collect()
}

/// Refined starts of one side and kind: all of them, the unmatched that moved, and those that went.
#[derive(Clone, Copy, Debug, Default)]
struct Mismatches {
    starts: usize,
    moved: usize,
    gone: usize,
}

impl AddAssign for Mismatches {
    fn add_assign(&mut self, other: Mismatches) {
        self.starts += other.starts;
        self.moved += other.moved;
        self.gone += other.gone;
    }
}

/// Mismatches by side and start kind.
type MismatchTally = BTreeMap<(&'static str, &'static str), Mismatches>;

/// The refined starts of the file at `path` that the shift by `points` grid points unmatched, by
/// side and kind, with a line on each.
fn mismatches(path: &Path, points: f64) -> (MismatchTally, Vec<String>) {
    let a = load(path);
    let frames = lead_frames(points, f64::from(a.sr));
    let shift_s = frames as f64 / f64::from(a.sr);
    let was = refined_starts(&a);
    let is: Vec<(f64, &'static str)> =
        refined_starts(&after_silence(&a, frames)).into_iter().map(|(t, k)| ((t - shift_s).max(0.0), k)).collect();
    let times = |starts: &[(f64, &'static str)]| -> Vec<f64> { starts.iter().map(|&(t, _)| t).collect() };
    let (ta, tb) = (times(&was), times(&is));
    let (ua, ub) = pairing(&ta, &tb);
    let mut tally = MismatchTally::new();
    let mut lines = Vec::new();
    for (side, starts, used, other) in [("was", &was, &ua, &tb), ("is", &is, &ub, &ta)] {
        for (&(t, kind), &matched) in starts.iter().zip(used) {
            let c = tally.entry((side, kind)).or_default();
            c.starts += 1;
            if matched {
                continue;
            }
            let near = other.iter().map(|&y| (y - t).abs()).fold(f64::INFINITY, f64::min);
            if near <= MOVED_S {
                c.moved += 1;
            } else {
                c.gone += 1;
            }
            lines.push(format!("{} {side} {t:.4} {kind} nearest {:.1} ms", path.display(), near * 1e3));
        }
    }
    (tally, lines)
}

/// Diagnostic: unmatched refined starts by separation kind, and whether one moved (<50 ms).
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_mismatch_kinds() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(0.5);
    let (tallies, lines): (Vec<_>, Vec<_>) =
        par::map(paths.len(), |k| mismatches(&paths[k], points)).into_iter().unzip();
    if verbose() {
        for line in lines.iter().flatten() {
            println!("{line}");
        }
    }
    for ((side, kind), c) in summed(tallies) {
        println!(
            "mismatch {points} points: {side:3} {kind:14} {:5} starts, {:4} moved (<50 ms), {:4} gone",
            c.starts, c.moved, c.gone
        );
    }
}

/// Diagnostic: detects `NOTEBEND_FRAMING_FILE`, as is and after the shift.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_FILE names an audio file"]
fn framing_debug_one() {
    let Ok(path) = std::env::var("NOTEBEND_FRAMING_FILE") else { return };
    let points: f64 = shift_points(0.5);
    let a = load(Path::new(&path));
    let frames = lead_frames(points, f64::from(a.sr));
    for (label, audio) in [("was", a.clone()), ("is", after_silence(&a, frames))] {
        eprintln!("==== {label}");
        for (t, kind) in refined_starts(&audio) {
            eprintln!("note {t:.4} {kind}");
        }
    }
}

/// A segment the first block tracked, in the unshifted time.
#[derive(Clone, Copy, Debug)]
struct Segment {
    start: f64,
    end: f64,
    /// Hz; 0 when unpitched.
    f0: f64,
    anchor: f64,
}

impl Segment {
    /// Whether `other` starts within [`SAME_SEGMENT_S`] of this one.
    fn starts_with(&self, other: &Segment) -> bool {
        (other.start - self.start).abs() <= SAME_SEGMENT_S
    }

    /// Whether the segment holds time `t`.
    fn holds(&self, t: f64) -> bool {
        self.start <= t && t < self.end
    }

    /// Cents from this segment's pitch to `other`'s; `None` unless both are pitched.
    fn cents_to(&self, other: &Segment) -> Option<f64> {
        (self.f0 > 0.0 && other.f0 > 0.0).then(|| 1200.0 * (other.f0 / self.f0).log2())
    }

    /// Whether `other`'s anchor lies within [`SAME_ANCHOR_S`] of this one's.
    fn anchor_same(&self, other: &Segment) -> bool {
        (other.anchor - self.anchor).abs() < SAME_ANCHOR_S
    }

    /// The fields in order, as the oracle records them.
    fn fields(&self) -> [f64; 4] {
        [self.start, self.end, self.f0, self.anchor]
    }
}

/// The chains a segment's tracking chose between, in the unshifted time.
#[derive(Clone, Copy, Debug)]
struct ChainChoice {
    start: f64,
    /// How many chains there were.
    chains: f64,
    /// Mean bin and peak quality of the chosen chain, then of the strongest other one.
    bin: f64,
    peak: f64,
    second_bin: f64,
    second_peak: f64,
}

impl ChainChoice {
    /// Chain count, rounded bin and peak of the chosen chain.
    fn chosen(&self) -> (f64, f64, f64) {
        (self.chains, self.bin.round(), (self.peak * 100.0).round() / 100.0)
    }

    /// Rounded bin and peak of the strongest other chain.
    fn runner_up(&self) -> (f64, f64) {
        (self.second_bin.round(), (self.second_peak * 100.0).round() / 100.0)
    }
}

/// What the first block recorded after a lead of silence, in the unshifted time.
struct BlockRun {
    /// The block's length (s), less the lead.
    duration: f64,
    curves: Curves,
    segments: Vec<Segment>,
    chains: Vec<ChainChoice>,
}

impl BlockRun {
    /// The first block of `mono` after `lead` frames of silence.
    fn of(mono: &[f32], sr: f64, lead: usize) -> BlockRun {
        take_notes();
        let (_, duration, curves) = first_block_separations(mono, sr, lead, None);
        let shift = lead as f64 / sr;
        let records = take_notes();
        let of = |kind: &'static str| records.iter().filter(move |(k, _)| *k == kind).map(|&(_, v)| v);
        let segments = of("segment")
            .map(|[start, end, f0, anchor]| Segment {
                start: start - shift,
                end: end - shift,
                f0,
                anchor: anchor - shift,
            })
            .collect();
        let chains = of("chains_a")
            .zip(of("chains_b"))
            .map(|([start, chains, bin, peak], [_, second_bin, second_peak, _])| ChainChoice {
                start: start - shift,
                chains,
                bin,
                peak,
                second_bin,
                second_peak,
            })
            .collect();
        BlockRun { duration, curves, segments, chains }
    }

    /// The first segment starting with `w` (see [`Segment::starts_with`]).
    fn segment_starting_with(&self, w: &Segment) -> Option<&Segment> {
        self.segments.iter().find(|i| i.starts_with(w))
    }

    /// The first segment holding time `t`.
    fn segment_at(&self, t: f64) -> Option<&Segment> {
        self.segments.iter().find(|s| s.holds(t))
    }

    /// The chain choice starting nearest `t`, within [`SAME_SEGMENT_S`].
    fn chain_near(&self, t: f64) -> Option<&ChainChoice> {
        self.chains
            .iter()
            .filter(|c| (c.start - t).abs() <= SAME_SEGMENT_S)
            .min_by(|x, y| (x.start - t).abs().total_cmp(&(y.start - t).abs()))
    }
}

/// The chosen starts of some separations: all of them, and the pitched-only ones.
struct ChosenStarts {
    all: Vec<f64>,
    pitched: Vec<f64>,
}

impl ChosenStarts {
    fn of(seps: &[Separation], duration: f64) -> ChosenStarts {
        let chosen = notes::chosen_separations(seps, duration);
        let start = |&c: &usize| seps[c].start_time.max(0.0);
        let all = chosen.iter().map(start).collect();
        let pitched = chosen.iter().filter(|&&c| seps[c].flags == SepFlags::PITCHED_ONSET).map(start).collect();
        ChosenStarts { all, pitched }
    }
}

/// Diagnostic: first-block chosen starts, as is and shifted, with the shifted run given the curves
/// named in `NOTEBEND_ORACLES` (sets split by `;`, names by `,`).
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_oracles() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(0.5);
    let oracles: Vec<Vec<String>> = std::env::var("NOTEBEND_ORACLES")
        .unwrap_or_default()
        .split(';')
        .map(|set| set.split(',').filter(|n| !n.is_empty()).map(String::from).collect())
        .collect();
    // Per file and oracle set: counts of all chosen starts, and of the pitched-only ones.
    let per_file: Vec<Vec<(Counts, Counts)>> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let lead = lead_frames(points, sr);
        let (seps, dur, recorded) = first_block_separations(&a.mono, sr, 0, None);
        let was = ChosenStarts::of(&seps, dur);
        oracles
            .iter()
            .map(|names| {
                let (seps, dur_is, _) = first_block_separations(&a.mono, sr, lead, Some((&recorded, names)));
                let is = ChosenStarts::of(&seps, dur_is);
                // Only the starts both blocks hold.
                let keep = |v: &[f64]| -> Vec<f64> {
                    v.iter().copied().filter(|&t| t < dur_is - BLOCK_END_MARGIN_S).collect()
                };
                let counts = |was: &[f64], is: &[f64]| Counts::of(&keep(was), &keep(is));
                (counts(&was.all, &is.all), counts(&was.pitched, &is.pitched))
            })
            .collect()
    });
    for (i, names) in oracles.iter().enumerate() {
        let (mut all, mut pitched) = (Counts::default(), Counts::default());
        for f in &per_file {
            all += f[i].0;
            pitched += f[i].1;
        }
        println!(
            "oracle {points} points [{}]: chosen F12 {:.3} ({}), pitched-only {:.3} ({})",
            names.join(","),
            all.f(),
            all.was,
            pitched.f(),
            pitched.was
        );
    }
}

/// Point-for-point differences of a curve between two runs.
#[derive(Clone, Copy, Debug, Default)]
struct CurveDiff {
    points: usize,
    /// Sum of the absolute differences.
    total: f64,
    /// Points differing by over 5 % (of at least 0.02), and by over 50.
    relative: usize,
    far: usize,
}

impl CurveDiff {
    /// Differences of `y`, `shift` points on, from `x`, over the points `counts` keeps.
    fn of(x: &[f64], y: &[f64], shift: usize, counts: impl Fn(usize) -> bool) -> CurveDiff {
        let mut diff = CurveDiff::default();
        for g in (0..x.len().min(y.len().saturating_sub(shift))).filter(|&g| counts(g)) {
            let d = (y[g + shift] - x[g]).abs();
            diff.points += 1;
            diff.total += d;
            diff.relative += usize::from(d > 0.05 * (x[g].abs() + 1e-3).max(0.02));
            diff.far += usize::from(d > 50.0);
        }
        diff
    }
}

impl AddAssign for CurveDiff {
    fn add_assign(&mut self, other: CurveDiff) {
        self.points += other.points;
        self.total += other.total;
        self.relative += other.relative;
        self.far += other.far;
    }
}

/// Diagnostic: point-for-point differences of the first block's curves, as is and shifted.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_curve_diffs() {
    let Some(paths) = input_paths() else { return };
    let points: usize = shift_points(1);
    let voiced_only = std::env::var("NOTEBEND_VOICED_ONLY").is_ok();
    let names = ["first_quality", "quality", "cents", "period", "stable", "energy", "low_ratio", "high_ratio"];
    let per_file: Vec<Vec<CurveDiff>> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let (_, _, was) = first_block_separations(&a.mono, sr, 0, None);
        let (_, _, is) = first_block_separations(&a.mono, sr, lead_frames(points as f64, sr), None);
        let voiced = |g: usize| !voiced_only || (was["quality"][g] >= VOICED && is["quality"][g + points] >= VOICED);
        names.iter().map(|n| CurveDiff::of(&was[n], &is[n], points, voiced)).collect()
    });
    for (i, n) in names.iter().enumerate() {
        let mut diff = CurveDiff::default();
        for f in &per_file {
            diff += f[i];
        }
        let points_f = diff.points as f64;
        println!(
            "curves {points} points: {n:14} mean |d| {:.4}, share differing by 5 % {:.4}, by 50 {:.4}",
            diff.total / points_f,
            diff.relative as f64 / points_f,
            diff.far as f64 / points_f
        );
    }
}

/// How the shifted run's segment `i` relates to `w`, which it starts with.
fn segment_relation(w: &Segment, i: &Segment, path: &Path) -> &'static str {
    let Some(c) = w.cents_to(i) else { return "unpitched" };
    let near = |x: f64| (c.abs() - x).abs() < SAME_PITCH_CENTS;
    match (near(0.0), w.anchor_same(i)) {
        (true, true) => "same, anchor same",
        (true, false) => "same, anchor moved",
        _ if near(1200.0) => "octave",
        _ if near(1902.0) => "twelfth",
        _ if near(2400.0) => "two octaves",
        _ => {
            if verbose() {
                println!("other {c:.0} cents: {:?} {:?} {}", w.fields(), i.fields(), path.display());
            }
            "other"
        }
    }
}

/// Diagnostic: pitch relation of segments starting within 10 ms, and whether the anchor moved.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_segment_pitches() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(1.0);
    let per_file: Vec<BTreeMap<&'static str, Share>> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let (was, is) = (BlockRun::of(&a.mono, sr, 0), BlockRun::of(&a.mono, sr, lead_frames(points, sr)));
        let mut tally = BTreeMap::new();
        for w in &was.segments {
            let kind = is.segment_starting_with(w).map_or("no segment", |i| segment_relation(w, i, &paths[k]));
            *tally.entry(kind).or_default() += Share::one(w.end - w.start);
        }
        tally
    });
    for (k, Share { count, seconds }) in summed(per_file) {
        println!("segments {points} points: {k:20} {count:5} ({seconds:.1} s)");
    }
}

/// The size of a pitch difference of `d` cents.
fn difference_size(d: f64) -> &'static str {
    if (d - 1200.0).abs() < 100.0 {
        "octave"
    } else if (d - 1902.0).abs() < 100.0 {
        "twelfth"
    } else if d < 300.0 {
        "under 300"
    } else {
        "other"
    }
}

/// How the segments holding time `t` in the two runs relate.
fn holding_segments(was: &BlockRun, is: &BlockRun, t: f64) -> &'static str {
    match (was.segment_at(t), is.segment_at(t)) {
        (Some(w), Some(i)) if w.starts_with(i) => match w.cents_to(i) {
            Some(c) if c.abs() < SAME_PITCH_CENTS => {
                if w.anchor_same(i) {
                    "same start, pitch and anchor"
                } else {
                    "same start and pitch"
                }
            }
            _ => "same start, pitch differs",
        },
        (Some(_), Some(_)) => "segments start apart",
        _ => "outside a segment",
    }
}

/// Diagnostic: voiced points off by over 50 cents after the shift, by segment relation.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_cents_differences() {
    let Some(paths) = input_paths() else { return };
    let points: usize = shift_points(1);
    let per_file: Vec<BTreeMap<&'static str, usize>> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let (was, is) = (BlockRun::of(&a.mono, sr, 0), BlockRun::of(&a.mono, sr, lead_frames(points as f64, sr)));
        let (wc, ic) = (&was.curves["cents"], &is.curves["cents"]);
        let (wq, iq) = (&was.curves["quality"], &is.curves["quality"]);
        let mut tally = BTreeMap::new();
        for g in 0..wc.len().min(ic.len().saturating_sub(points)) {
            if wq[g] < VOICED || iq[g + points] < VOICED {
                continue;
            }
            *tally.entry("voiced points").or_default() += 1;
            let d = (wc[g] - ic[g + points]).abs();
            if d <= 50.0 {
                continue;
            }
            *tally.entry(difference_size(d)).or_default() += 1;
            *tally.entry(holding_segments(&was, &is, g as f64 / GRID_RATE)).or_default() += 1;
        }
        tally
    });
    for (k, n) in summed(per_file) {
        println!("cents {points} points: {k:32} {n}");
    }
}

/// Whether two runs' chain choices for the same segment saw the same chains and chose differently.
fn chain_relation(cw: &ChainChoice, ci: &ChainChoice) -> &'static str {
    let close = |a: f64, b: f64| (a - b).abs() <= 5.0;
    if cw.chains == 1.0 && ci.chains == 1.0 {
        "one chain each, bins differ"
    } else if close(cw.bin, ci.second_bin) || close(ci.bin, cw.second_bin) {
        "choice between chains flipped"
    } else {
        "different chains"
    }
}

/// Diagnostic: segments starting together but tracked over 50 cents apart after the shift, and
/// whether the runs chose differently among the same chains or saw different ones.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_chain_choices() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(1.0);
    let per_file: Vec<BTreeMap<&'static str, Share>> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let (was, is) = (BlockRun::of(&a.mono, sr, 0), BlockRun::of(&a.mono, sr, lead_frames(points, sr)));
        let mut tally = BTreeMap::new();
        for w in &was.segments {
            let Some(i) = is.segment_starting_with(w) else { continue };
            if w.cents_to(i).is_none_or(|c| c.abs() < SAME_PITCH_CENTS) {
                continue;
            }
            let (cw, ci) = (was.chain_near(w.start), is.chain_near(i.start));
            let kind = match (cw, ci) {
                (Some(cw), Some(ci)) => chain_relation(cw, ci),
                _ => "no chain record",
            };
            if verbose() {
                println!(
                    "{} {kind}: seg {:.3}-{:.3} f0 {:.0} vs {:.0}; chains was {:?} {:?}; is {:?} {:?}",
                    paths[k].display(),
                    w.start,
                    w.end,
                    w.f0,
                    i.f0,
                    cw.map(ChainChoice::chosen),
                    cw.map(ChainChoice::runner_up),
                    ci.map(ChainChoice::chosen),
                    ci.map(ChainChoice::runner_up),
                );
            }
            *tally.entry(kind).or_default() += Share::one(w.end - w.start);
        }
        tally
    });
    for (k, Share { count, seconds }) in summed(per_file) {
        println!("chains {points} points: {k:32} {count:5} ({seconds:.1} s)");
    }
}

/// A run of stable grid points, in the unshifted time (s), with its stability curve's peak.
#[derive(Clone, Copy, Debug)]
struct StableRun {
    from: f64,
    to: f64,
    peak: f64,
}

impl StableRun {
    fn overlaps(&self, other: &StableRun) -> bool {
        other.from < self.to && self.from < other.to
    }
}

/// The stable runs of `c`, recorded after `lead_s` seconds of silence.
fn stable_runs(c: &Curves, lead_s: f64) -> Vec<StableRun> {
    let (mask, curve) = (&c["stable"], &c["stability_curve"]);
    let mut out = Vec::new();
    let mut start = None;
    for g in 0..=mask.len() {
        let on = g < mask.len() && mask[g] > 0.5;
        match (on, start) {
            (true, None) => start = Some(g),
            (false, Some(a)) => {
                let peak = curve[a..g].iter().copied().fold(0.0, f64::max);
                out.push(StableRun { from: a as f64 / GRID_RATE - lead_s, to: g as f64 / GRID_RATE - lead_s, peak });
                start = None;
            }
            _ => {}
        }
    }
    out
}

/// The runs of `mine` ending before `until` that overlap none of `other`.
fn lone_runs<'a>(mine: &'a [StableRun], other: &'a [StableRun], until: f64) -> impl Iterator<Item = &'a StableRun> {
    mine.iter().filter(move |r| r.to < until && !other.iter().any(|o| r.overlaps(o)))
}

/// Peak of the stability curve of `c`, recorded after `lead_s` seconds of silence, over `a..b`
/// seconds of the unshifted time.
fn stability_peak(c: &Curves, lead_s: f64, a: f64, b: f64) -> f64 {
    let curve = &c["stability_curve"];
    let (ga, gb) = (((a + lead_s) * GRID_RATE) as usize, ((b + lead_s) * GRID_RATE) as usize);
    curve[ga.min(curve.len())..gb.min(curve.len())].iter().copied().fold(0.0, f64::max)
}

/// Diagnostic: stable runs with no overlap in the other run, with lengths and peaks.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn framing_stable_runs() {
    let Some(paths) = input_paths() else { return };
    let points: f64 = shift_points(10.24);
    // Per file: the unshifted run's stable runs, and each lone run's length and peak.
    let per_file: Vec<(usize, Vec<(f64, f64)>)> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        let lead = lead_frames(points, sr);
        let lead_s = lead as f64 / sr;
        let (was, is) = (BlockRun::of(&a.mono, sr, 0), BlockRun::of(&a.mono, sr, lead));
        let (rw, ri) = (stable_runs(&was.curves, 0.0), stable_runs(&is.curves, lead_s));
        let until = was.duration - BLOCK_END_MARGIN_S;
        if verbose() {
            let path = paths[k].display();
            for r in lone_runs(&rw, &ri, until) {
                let there = stability_peak(&is.curves, lead_s, r.from, r.to);
                println!("lone was {:.3}-{:.3} peak {:.3}; is peak there {there:.3} {path}", r.from, r.to, r.peak);
            }
            for r in lone_runs(&ri, &rw, until) {
                let there = stability_peak(&was.curves, 0.0, r.from, r.to);
                println!("lone is  {:.3}-{:.3} peak {:.3}; was peak there {there:.3} {path}", r.from, r.to, r.peak);
            }
        }
        let lone = lone_runs(&rw, &ri, until).chain(lone_runs(&ri, &rw, until)).map(|r| (r.to - r.from, r.peak));
        (rw.len(), lone.collect())
    });
    let total: usize = per_file.iter().map(|(runs, _)| runs).sum();
    let lone: Vec<(f64, f64)> = per_file.into_iter().flat_map(|(_, lone)| lone).collect();
    println!("stable runs {points} points: {total} runs, {} without a counterpart", lone.len());
    for (lo, hi) in [(0.0, 0.03), (0.03, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 100.0)] {
        let inside: Vec<&(f64, f64)> = lone.iter().filter(|r| lo <= r.0 && r.0 < hi).collect();
        let peak = inside.iter().map(|r| r.1).sum::<f64>() / inside.len().max(1) as f64;
        println!("  length {:4.0}-{:5.0} ms: {:4} runs, mean peak {peak:.3}", lo * 1e3, hi * 1e3, inside.len());
    }
}

/// Points two pitch tracks both voice, and how many of them differ by over 50 cents, by about an
/// octave, and by about a twelfth.
#[derive(Clone, Copy, Debug, Default)]
struct CentsChanges {
    points: usize,
    over_50: usize,
    octave: usize,
    twelfth: usize,
}

impl CentsChanges {
    /// The changes from `c0` to `c1` over the points both qualities voice.
    fn of(c0: &[f64], q0: &[f64], c1: &[f64], q1: &[f64]) -> CentsChanges {
        let mut changes = CentsChanges::default();
        for i in (0..c0.len().min(c1.len())).filter(|&i| q0[i] >= VOICED && q1[i] >= VOICED) {
            let d = (c0[i] - c1[i]).abs();
            changes.points += 1;
            changes.over_50 += usize::from(d > 50.0);
            changes.octave += usize::from((d - 1200.0).abs() <= 100.0);
            changes.twelfth += usize::from((d - 1900.0).abs() <= 100.0);
        }
        changes
    }

    fn counts(self) -> [usize; 4] {
        [self.points, self.over_50, self.octave, self.twelfth]
    }
}

impl AddAssign for CentsChanges {
    fn add_assign(&mut self, other: CentsChanges) {
        self.points += other.points;
        self.over_50 += other.over_50;
        self.octave += other.octave;
        self.twelfth += other.twelfth;
    }
}

/// Diagnostic: how tracked pitch moves under TPDF dither at −100 dBFS RMS, by cents difference.
#[test]
#[ignore = "diagnostic: NOTEBEND_FRAMING_INPUTS names a list of audio files"]
fn dither_cents_differences() {
    let Some(paths) = input_paths() else { return };
    // Per file: changes on the grid, and on the slices.
    let per_file: Vec<(CentsChanges, CentsChanges)> = par::map(paths.len(), |k| {
        let a = load(&paths[k]);
        let sr = f64::from(a.sr);
        // The sum of two uniform draws of this half width has an RMS of 1e-5.
        let h = 1e-5 * 1.5f64.sqrt();
        let mut g = notebend_testkit::XorShift64::new(0x5eed + k as u64);
        let dithered: Vec<f32> = a.mono.iter().map(|&x| x + (h * (g.signed() + g.signed())) as f32).collect();
        let (e0, e1) = (engine::analyze(&a.mono, sr).unwrap(), engine::analyze(&dithered, sr).unwrap());
        let grid = CentsChanges::of(&e0.cents, &e0.curves.quality, &e1.cents, &e1.curves.quality);
        let slices = CentsChanges::of(&e0.slice_cents, &e0.slice_quality, &e1.slice_cents, &e1.slice_quality);
        (grid, slices)
    });
    let (mut grid, mut slices) = (CentsChanges::default(), CentsChanges::default());
    for (k, &(g, s)) in per_file.iter().enumerate() {
        if verbose() && g.over_50 > 0 {
            println!("{}: {:?}", paths[k].display(), [g.counts(), s.counts()].concat());
        }
        grid += g;
        slices += s;
    }
    println!(
        "dither: points {} > 50 c {} octave {} twelfth {}; slices {} > 50 c {} octave {} twelfth {}",
        grid.points,
        grid.over_50,
        grid.octave,
        grid.twelfth,
        slices.points,
        slices.over_50,
        slices.octave,
        slices.twelfth
    );
}
