//! Note transcriptions scored against a reference with mir_eval's `transcription` measures (COn,
//! COnP, COnPOff: onset, pitch and offset matches) and Molina et al.'s error categories.
//! Times are rounded to 4 decimals before comparing, as mir_eval 0.8 does.

use crate::stats::percentile;
use serde::Serialize;

/// One note: onset and offset in seconds, pitch as a fractional MIDI number.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct Note {
    pub(crate) onset: f64,
    pub(crate) offset: f64,
    pub(crate) midi: f64,
}

/// Onset tolerances (s): standard, then tight.
pub(crate) const ONSET_TOLERANCES_S: [f64; 2] = [0.05, 0.02];
/// Pitch tolerance (cents).
pub(crate) const PITCH_TOLERANCE_CENTS: f64 = 50.0;
/// The offset tolerance as a share of the reference note's length.
pub(crate) const OFFSET_RATIO: f64 = 0.2;
/// Minimum offset tolerance (s).
pub(crate) const OFFSET_MIN_S: f64 = 0.05;
/// Overlap (share of a note's length) that split or merge counterparts need.
pub(crate) const SEGMENT_OVERLAP: f64 = 0.4;

/// `x` rounded to 4 decimals, as numpy's `around(x, 4)` (half to even).
fn around4(x: f64) -> f64 {
    (x * 1e4).round_ties_even() / 1e4
}

/// The frequency of MIDI note `m`, as `mir_eval.util.midi_to_hz`.
fn hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

/// What a measure requires of a matching pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rule {
    /// The onset tolerance, seconds; `None` ignores the onset.
    pub(crate) onset_s: Option<f64>,
    pub(crate) pitch: bool,
    pub(crate) offset: bool,
}

impl Rule {
    pub(crate) const fn con(onset_s: f64) -> Rule {
        Rule { onset_s: Some(onset_s), pitch: false, offset: false }
    }
    pub(crate) const fn conp(onset_s: f64) -> Rule {
        Rule { onset_s: Some(onset_s), pitch: true, offset: false }
    }
    pub(crate) const fn conpoff(onset_s: f64) -> Rule {
        Rule { onset_s: Some(onset_s), pitch: true, offset: true }
    }

    /// Whether transcribed note `e` matches reference note `r` by this rule.
    pub(crate) fn hits(&self, r: &Note, e: &Note) -> bool {
        let onset = self.onset_s.is_none_or(|tol| around4((r.onset - e.onset).abs()) <= tol);
        let pitch = !self.pitch || cents(r, e).abs() <= PITCH_TOLERANCE_CENTS;
        let offset = !self.offset || {
            let tol = (OFFSET_RATIO * (r.offset - r.onset).abs()).max(OFFSET_MIN_S);
            around4((r.offset - e.offset).abs()) <= tol
        };
        onset && pitch && offset
    }
}

/// Maximum one-to-one matching of notes that match by `rule`: `(reference, transcribed)` pairs
/// in reference order, preferring near onsets (Kuhn's augmenting paths, nearest onset first).
pub(crate) fn matching(refs: &[Note], est: &[Note], rule: Rule) -> Vec<(usize, usize)> {
    let candidates: Vec<Vec<usize>> = refs
        .iter()
        .map(|r| {
            let mut c: Vec<usize> = (0..est.len()).filter(|&j| rule.hits(r, &est[j])).collect();
            c.sort_by(|&a, &b| (est[a].onset - r.onset).abs().total_cmp(&(est[b].onset - r.onset).abs()));
            c
        })
        .collect();
    let mut owner: Vec<Option<usize>> = vec![None; est.len()];
    for i in 0..refs.len() {
        let mut seen = vec![false; est.len()];
        augment(i, &candidates, &mut owner, &mut seen);
    }
    let mut pairs: Vec<(usize, usize)> = owner.iter().enumerate().filter_map(|(j, o)| Some(((*o)?, j))).collect();
    pairs.sort_unstable();
    pairs
}

/// Kuhn's step: finds reference note `i` a transcribed note, moving earlier owners along.
fn augment(i: usize, candidates: &[Vec<usize>], owner: &mut [Option<usize>], seen: &mut [bool]) -> bool {
    for &j in &candidates[i] {
        if seen[j] {
            continue;
        }
        seen[j] = true;
        if owner[j].is_none_or(|k| augment(k, candidates, owner, seen)) {
            owner[j] = Some(i);
            return true;
        }
    }
    false
}

/// Precision, recall and F-measure of `matched` pairs out of `n_ref` reference and `n_est` notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Prf {
    pub(crate) matched: usize,
    pub(crate) precision: f64,
    pub(crate) recall: f64,
    pub(crate) f: f64,
}

impl Prf {
    /// As mir_eval computes them: all zero when either transcription is empty.
    pub(crate) fn of(matched: usize, n_ref: usize, n_est: usize) -> Prf {
        if n_ref == 0 || n_est == 0 {
            return Prf { matched, ..Prf::default() };
        }
        let precision = matched as f64 / n_est as f64;
        let recall = matched as f64 / n_ref as f64;
        Prf { matched, precision, recall, f: f_measure(precision, recall) }
    }
}

/// mir_eval's `util.f_measure` (β = 1).
pub(crate) fn f_measure(precision: f64, recall: f64) -> f64 {
    if precision == 0.0 && recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) }
}

/// The three measures at one onset tolerance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Measures {
    pub(crate) conpoff: Prf,
    pub(crate) conp: Prf,
    pub(crate) con: Prf,
}

/// The errors of the notes matched by COnP at 50 ms: transcribed minus reference.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct NoteError {
    pub(crate) onset_ms: f64,
    pub(crate) offset_ms: f64,
    pub(crate) pitch_cents: f64,
}

/// Tolerance (cents) around an octave or a twelfth.
pub(crate) const OCTAVE_TOLERANCE_CENTS: f64 = 100.0;

/// Pitch errors of notes matched on onset (COn at 50 ms); COnP would hide octave errors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct PitchErrors {
    /// The notes matched by COn at 50 ms.
    pub(crate) matched: usize,
    /// Those whose pitch is more than [`PITCH_TOLERANCE_CENTS`] off.
    pub(crate) over_50: usize,
    /// Those an octave off (see [`OCTAVE_TOLERANCE_CENTS`]), and those below.
    pub(crate) octave: usize,
    pub(crate) octave_below: usize,
    /// Those a twelfth off, and those below.
    pub(crate) twelfth: usize,
    pub(crate) twelfth_below: usize,
}

/// The share of `x` in `n`: 0 when `n` is.
fn share(x: usize, n: usize) -> f64 {
    if n == 0 { 0.0 } else { x as f64 / n as f64 }
}

impl PitchErrors {
    /// The errors of `pairs` of reference and transcribed notes.
    pub(crate) fn of(refs: &[Note], est: &[Note], pairs: &[(usize, usize)]) -> PitchErrors {
        let mut e = PitchErrors { matched: pairs.len(), ..PitchErrors::default() };
        for &(i, j) in pairs {
            let d = cents(&refs[i], &est[j]);
            let near = |interval: f64| (d.abs() - interval).abs() <= OCTAVE_TOLERANCE_CENTS;
            e.over_50 += usize::from(d.abs() > PITCH_TOLERANCE_CENTS);
            if near(1200.0) {
                e.octave += 1;
                e.octave_below += usize::from(d < 0.0);
            }
            if near(1900.0) {
                e.twelfth += 1;
                e.twelfth_below += usize::from(d < 0.0);
            }
        }
        e
    }

    pub(crate) fn add(&mut self, o: &PitchErrors) {
        self.matched += o.matched;
        self.over_50 += o.over_50;
        self.octave += o.octave;
        self.octave_below += o.octave_below;
        self.twelfth += o.twelfth;
        self.twelfth_below += o.twelfth_below;
    }

    /// The shares of the matched notes an octave off, a twelfth off and more than 50 cents off.
    pub(crate) fn shares(&self) -> PitchShares {
        PitchShares {
            octave: share(self.octave, self.matched),
            twelfth: share(self.twelfth, self.matched),
            over_50: share(self.over_50, self.matched),
        }
    }
}

/// [`PitchErrors`] as shares of the matched notes (0 without any).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct PitchShares {
    pub(crate) octave: f64,
    pub(crate) twelfth: f64,
    pub(crate) over_50: f64,
}

/// Pitch of transcribed note `e` less that of reference note `r`, cents, from frequencies.
fn cents(r: &Note, e: &Note) -> f64 {
    1200.0 * (hz(e.midi).log2() - hz(r.midi).log2())
}

/// A summary of matched notes' errors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Errors {
    pub(crate) n: usize,
    /// Median signed onset error, ms (negative: early).
    pub(crate) onset_median_ms: Option<f64>,
    pub(crate) onset_abs_median_ms: Option<f64>,
    pub(crate) onset_abs_p95_ms: Option<f64>,
    /// Median signed offset error, ms (negative: early).
    pub(crate) offset_median_ms: Option<f64>,
    pub(crate) offset_abs_median_ms: Option<f64>,
    pub(crate) offset_abs_p95_ms: Option<f64>,
    pub(crate) pitch_abs_median_cents: Option<f64>,
}

impl Errors {
    pub(crate) fn of(e: &[NoteError]) -> Errors {
        let get = |f: fn(&NoteError) -> f64| e.iter().map(f).collect::<Vec<f64>>();
        let abs = |v: &[f64]| v.iter().map(|x| x.abs()).collect::<Vec<f64>>();
        let (on, off, pitch) = (get(|x| x.onset_ms), get(|x| x.offset_ms), get(|x| x.pitch_cents));
        Errors {
            n: e.len(),
            onset_median_ms: percentile(&on, 50.0),
            onset_abs_median_ms: percentile(&abs(&on), 50.0),
            onset_abs_p95_ms: percentile(&abs(&on), 95.0),
            offset_median_ms: percentile(&off, 50.0),
            offset_abs_median_ms: percentile(&abs(&off), 50.0),
            offset_abs_p95_ms: percentile(&abs(&off), 95.0),
            pitch_abs_median_cents: percentile(&abs(&pitch), 50.0),
        }
    }
}

/// Molina's error categories, as counts of notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Categories {
    /// Matched by pitch and offset but not onset (COnP-style, less COnPOff, at 50 ms).
    pub(crate) only_bad_onset: usize,
    /// Matched by onset and offset, not pitch.
    pub(crate) only_bad_pitch: usize,
    /// Matched by onset and pitch, not offset.
    pub(crate) only_bad_offset: usize,
    /// Reference notes split into transcribed notes, per [`segments`].
    pub(crate) split_ref: usize,
    /// The transcribed notes those are split into.
    pub(crate) split_est: usize,
    /// Transcribed notes merging reference notes (the converse of a split).
    pub(crate) merged_est: usize,
    /// The reference notes those merge.
    pub(crate) merged_ref: usize,
    /// Transcribed notes overlapping no reference note in time.
    pub(crate) spurious: usize,
    /// Reference notes overlapping no transcribed note in time.
    pub(crate) missed: usize,
}

impl Categories {
    pub(crate) fn add(&mut self, o: &Categories) {
        self.only_bad_onset += o.only_bad_onset;
        self.only_bad_pitch += o.only_bad_pitch;
        self.only_bad_offset += o.only_bad_offset;
        self.split_ref += o.split_ref;
        self.split_est += o.split_est;
        self.merged_est += o.merged_est;
        self.merged_ref += o.merged_ref;
        self.spurious += o.spurious;
        self.missed += o.missed;
    }
}

/// Categories as rates: per reference note (`_rate_ref`) or transcribed note (`_rate_est`);
/// splits and merges as transcribed notes per reference note.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Rates {
    pub(crate) only_bad_onset_rate_ref: f64,
    pub(crate) only_bad_pitch_rate_ref: f64,
    pub(crate) only_bad_offset_rate_ref: f64,
    pub(crate) split_rate_ref: f64,
    pub(crate) split_ratio: Option<f64>,
    pub(crate) merged_rate_ref: f64,
    pub(crate) merged_ratio: Option<f64>,
    pub(crate) spurious_rate_est: f64,
    pub(crate) missed_rate_ref: f64,
}

impl Rates {
    pub(crate) fn of(c: &Categories, n_ref: usize, n_est: usize) -> Rates {
        let of = |x: usize, n: usize| if n == 0 { 0.0 } else { x as f64 / n as f64 };
        let ratio = |e: usize, r: usize| (r > 0).then_some(e as f64 / r as f64);
        Rates {
            only_bad_onset_rate_ref: of(c.only_bad_onset, n_ref),
            only_bad_pitch_rate_ref: of(c.only_bad_pitch, n_ref),
            only_bad_offset_rate_ref: of(c.only_bad_offset, n_ref),
            split_rate_ref: of(c.split_ref, n_ref),
            split_ratio: ratio(c.split_est, c.split_ref),
            merged_rate_ref: of(c.merged_ref, n_ref),
            merged_ratio: ratio(c.merged_est, c.merged_ref),
            spurious_rate_est: of(c.spurious, n_est),
            missed_rate_ref: of(c.missed, n_ref),
        }
    }
}

/// How long two notes overlap, seconds.
fn overlap(a: &Note, b: &Note) -> f64 {
    (a.offset.min(b.offset) - a.onset.max(b.onset)).max(0.0)
}

fn length(n: &Note) -> f64 {
    n.offset - n.onset
}

/// The notes of `of` that `n` is segmented into: those it overlaps by at least [`SEGMENT_OVERLAP`]
/// of their length, if there are two or more and they cover that share of `n`.
fn segments(n: &Note, of: &[Note]) -> Vec<usize> {
    let parts: Vec<usize> = (0..of.len())
        .filter(|&j| {
            let o = overlap(n, &of[j]);
            o > 0.0 && o >= SEGMENT_OVERLAP * length(&of[j])
        })
        .collect();
    let covered: f64 = parts.iter().map(|&j| overlap(n, &of[j])).sum();
    if parts.len() >= 2 && covered >= SEGMENT_OVERLAP * length(n) { parts } else { Vec::new() }
}

/// Reference notes split, and the transcribed notes they are split into (merges by converse).
fn segmentation(refs: &[Note], est: &[Note]) -> (usize, usize) {
    let mut whole = 0;
    let mut parts = vec![false; est.len()];
    for r in refs {
        let s = segments(r, est);
        if !s.is_empty() {
            whole += 1;
            for j in s {
                parts[j] = true;
            }
        }
    }
    (whole, parts.iter().filter(|&&p| p).count())
}

impl Categories {
    pub(crate) fn of(refs: &[Note], est: &[Note]) -> Categories {
        let count = |rule: Rule| matching(refs, est, rule).len();
        let tol = ONSET_TOLERANCES_S[0];
        let all = count(Rule::conpoff(tol));
        let (split_ref, split_est) = segmentation(refs, est);
        let (merged_est, merged_ref) = segmentation(est, refs);
        let alone = |n: &Note, of: &[Note]| of.iter().all(|o| overlap(n, o) == 0.0);
        Categories {
            only_bad_onset: count(Rule { onset_s: None, pitch: true, offset: true }) - all,
            only_bad_pitch: count(Rule { onset_s: Some(tol), pitch: false, offset: true }) - all,
            only_bad_offset: count(Rule::conp(tol)) - all,
            split_ref,
            split_est,
            merged_est,
            merged_ref,
            spurious: est.iter().filter(|e| alone(e, refs)).count(),
            missed: refs.iter().filter(|r| alone(r, est)).count(),
        }
    }
}

/// One transcription scored against its reference.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Score {
    pub(crate) n_ref: usize,
    pub(crate) n_est: usize,
    pub(crate) at_50ms: Measures,
    pub(crate) at_20ms: Measures,
    pub(crate) errors: Errors,
    pub(crate) categories: Categories,
    pub(crate) rates: Rates,
    /// The gross pitch errors of the notes COn matches at 50 ms, and their shares.
    pub(crate) pitch_errors: PitchErrors,
    pub(crate) pitch_shares: PitchShares,
    /// The errors of each note matched by COnP at 50 ms, for pooling.
    #[serde(skip)]
    pub(crate) matched: Vec<NoteError>,
}

impl Score {
    pub(crate) fn of(refs: &[Note], est: &[Note]) -> Score {
        let (n_ref, n_est) = (refs.len(), est.len());
        let at = |tol: f64| {
            let prf = |rule: Rule| Prf::of(matching(refs, est, rule).len(), n_ref, n_est);
            Measures { conpoff: prf(Rule::conpoff(tol)), conp: prf(Rule::conp(tol)), con: prf(Rule::con(tol)) }
        };
        let matched: Vec<NoteError> = matching(refs, est, Rule::conp(ONSET_TOLERANCES_S[0]))
            .into_iter()
            .map(|(i, j)| {
                let (r, e) = (&refs[i], &est[j]);
                NoteError {
                    onset_ms: (e.onset - r.onset) * 1000.0,
                    offset_ms: (e.offset - r.offset) * 1000.0,
                    pitch_cents: (e.midi - r.midi) * 100.0,
                }
            })
            .collect();
        let categories = Categories::of(refs, est);
        let pitch_errors = PitchErrors::of(refs, est, &matching(refs, est, Rule::con(ONSET_TOLERANCES_S[0])));
        Score {
            n_ref,
            n_est,
            at_50ms: at(ONSET_TOLERANCES_S[0]),
            at_20ms: at(ONSET_TOLERANCES_S[1]),
            errors: Errors::of(&matched),
            rates: Rates::of(&categories, n_ref, n_est),
            categories,
            pitch_errors,
            pitch_shares: pitch_errors.shares(),
            matched,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(onset: f64, offset: f64, midi: f64) -> Note {
        Note { onset, offset, midi }
    }

    /// The matched counts of COnPOff, COnP and COn at 50 ms.
    fn counts(s: &Score) -> (usize, usize, usize) {
        (s.at_50ms.conpoff.matched, s.at_50ms.conp.matched, s.at_50ms.con.matched)
    }

    #[test]
    fn a_perfect_transcription_scores_one() {
        let refs = [n(0.5, 1.0, 60.0), n(1.0, 1.4, 62.0), n(2.0, 3.0, 64.5)];
        let s = Score::of(&refs, &refs);
        assert_eq!(counts(&s), (3, 3, 3));
        assert_eq!((s.at_50ms.conpoff.f, s.at_20ms.conpoff.f), (1.0, 1.0));
        assert_eq!(s.categories, Categories::default());
        assert_eq!(s.errors.onset_abs_p95_ms, Some(0.0));
    }

    #[test]
    fn an_onset_at_exactly_the_tolerance_matches_and_just_past_it_does_not() {
        let refs = [n(1.0, 2.0, 60.0)];
        // 1.05 - 1.0 is 0.05000000000000004 in binary; rounded to 4 decimals it is the tolerance.
        assert!(Rule::con(0.05).hits(&refs[0], &n(1.05, 2.0, 60.0)));
        assert!(Rule::con(0.05).hits(&refs[0], &n(0.95, 2.0, 60.0)));
        assert!(Rule::con(0.05).hits(&refs[0], &n(1.05004, 2.0, 60.0)));
        assert!(!Rule::con(0.05).hits(&refs[0], &n(1.05006, 2.0, 60.0)));
        assert!(Rule::con(0.02).hits(&refs[0], &n(1.02, 2.0, 60.0)));
        assert!(!Rule::con(0.02).hits(&refs[0], &n(1.021, 2.0, 60.0)));
        let s = Score::of(&refs, &[n(1.03, 2.0, 60.0)]);
        assert_eq!((s.at_50ms.con.matched, s.at_20ms.con.matched), (1, 0));
        assert!((s.errors.onset_median_ms.unwrap() - 30.0).abs() < 1e-9);
    }

    #[test]
    fn pitch_and_offset_tolerances() {
        let r = n(1.0, 2.0, 60.0);
        assert!(Rule::conp(0.05).hits(&r, &n(1.0, 2.0, 60.49)));
        assert!(!Rule::conp(0.05).hits(&r, &n(1.0, 2.0, 60.51)));
        assert!(Rule::conp(0.05).hits(&r, &n(1.0, 2.0, 59.51)));
        // A one-second note: the offset may be 200 ms off; a 100 ms one, 50 ms.
        assert!(Rule::conpoff(0.05).hits(&r, &n(1.0, 2.2, 60.0)));
        assert!(!Rule::conpoff(0.05).hits(&r, &n(1.0, 2.21, 60.0)));
        let short = n(1.0, 1.1, 60.0);
        assert!(Rule::conpoff(0.05).hits(&short, &n(1.0, 1.15, 60.0)));
        assert!(!Rule::conpoff(0.05).hits(&short, &n(1.0, 1.16, 60.0)));
    }

    #[test]
    fn matching_is_one_to_one_and_maximum() {
        // Two transcribed notes both within 50 ms of both references: a greedy nearest-first
        // pairing could leave one unmatched; a maximum matching pairs both.
        let refs = [n(1.00, 1.5, 60.0), n(1.06, 1.5, 60.0)];
        let est = [n(1.03, 1.5, 60.0), n(1.09, 1.5, 60.0)];
        let m = matching(&refs, &est, Rule::con(0.05));
        assert_eq!(m, vec![(0, 0), (1, 1)]);
        // Reference 0 can only take transcribed 0, which reference 1 prefers: reference 1 takes its
        // second choice.
        let refs = [n(1.00, 1.5, 60.0), n(1.04, 1.5, 60.0)];
        let est = [n(1.03, 1.5, 60.0), n(1.08, 1.5, 60.0)];
        assert_eq!(matching(&refs, &est, Rule::con(0.05)), vec![(0, 0), (1, 1)]);
        // One transcribed note cannot match two reference notes.
        let s = Score::of(&[n(1.0, 1.5, 60.0), n(1.01, 1.5, 60.0)], &[n(1.0, 1.5, 60.0)]);
        assert_eq!(s.at_50ms.con, Prf { matched: 1, precision: 1.0, recall: 0.5, f: 2.0 / 3.0 });
    }

    #[test]
    fn a_split_note() {
        // One reference note sung as three transcribed ones, the last a little long.
        let refs = [n(1.0, 2.0, 60.0), n(2.5, 3.0, 62.0)];
        let est = [n(1.0, 1.4, 60.0), n(1.4, 1.7, 60.0), n(1.7, 2.1, 60.0), n(2.5, 3.0, 62.0)];
        let s = Score::of(&refs, &est);
        let c = s.categories;
        assert_eq!((c.split_ref, c.split_est, c.merged_est, c.merged_ref), (1, 3, 0, 0));
        assert_eq!(s.rates.split_ratio, Some(3.0));
        assert_eq!(s.rates.split_rate_ref, 0.5);
        // The first part has the right onset and pitch, so COnP and COn find it, COnPOff does not.
        assert_eq!(counts(&s), (1, 2, 2));
        assert_eq!(c.only_bad_offset, 1);
        assert_eq!(s.at_50ms.conp.precision, 0.5);
        // A note that only grazes the reference note is not one of its parts.
        let est = [n(1.0, 1.5, 60.0), n(1.95, 2.5, 60.0)];
        assert_eq!(Score::of(&refs[..1], &est).categories.split_ref, 0);
    }

    #[test]
    fn a_merged_note() {
        let refs = [n(1.0, 1.5, 60.0), n(1.5, 2.0, 62.0), n(2.0, 2.4, 60.0), n(3.0, 3.5, 65.0)];
        let est = [n(1.02, 2.38, 60.2), n(3.0, 3.5, 65.0)];
        let s = Score::of(&refs, &est);
        let c = s.categories;
        assert_eq!((c.merged_est, c.merged_ref, c.split_ref), (1, 3, 0));
        assert_eq!(s.rates.merged_ratio, Some(1.0 / 3.0));
        assert_eq!(s.rates.merged_rate_ref, 0.75);
        assert_eq!(counts(&s), (1, 2, 2));
        assert_eq!((s.at_50ms.conp.precision, s.at_50ms.conp.recall), (1.0, 0.5));
    }

    #[test]
    fn spurious_missed_and_only_bad_categories() {
        let refs = [n(1.0, 2.0, 60.0), n(3.0, 4.0, 62.0), n(5.0, 6.0, 64.0), n(7.0, 8.0, 65.0)];
        let est = [
            n(1.1, 2.0, 60.0),  // bad onset only
            n(3.0, 4.0, 63.0),  // bad pitch only
            n(5.0, 5.5, 64.0),  // bad offset only
            n(8.5, 9.0, 60.0),  // spurious: overlaps nothing
            n(2.2, 2.25, 61.0), // spurious
        ];
        let s = Score::of(&refs, &est);
        let c = s.categories;
        assert_eq!((c.only_bad_onset, c.only_bad_pitch, c.only_bad_offset), (1, 1, 1));
        assert_eq!((c.spurious, c.missed), (2, 1));
        assert_eq!(counts(&s), (0, 1, 2));
        assert_eq!(s.rates.spurious_rate_est, 0.4);
    }

    #[test]
    fn octave_and_twelfth_errors_are_counted_on_the_onset_matching() {
        let refs = [
            n(1.0, 1.5, 60.0),
            n(2.0, 2.5, 60.0),
            n(3.0, 3.5, 60.0),
            n(4.0, 4.5, 60.0),
            n(5.0, 5.5, 60.0),
            n(6.0, 6.5, 60.0),
            n(7.0, 7.5, 60.0),
        ];
        let est = [
            n(1.01, 1.5, 72.0), // an octave up
            n(2.0, 2.5, 47.05), // an octave down, 95 cents flat of it
            n(3.0, 3.5, 79.0),  // a twelfth up
            n(4.0, 4.5, 60.4),  // right
            n(5.0, 5.5, 61.0),  // a semitone off
            n(6.0, 6.5, 73.5),  // between an octave and a twelfth
            n(7.2, 7.5, 72.0),  // an octave up, but its onset is too late to match
        ];
        let s = Score::of(&refs, &est);
        let e = s.pitch_errors;
        assert_eq!(e, PitchErrors { matched: 6, over_50: 5, octave: 2, octave_below: 1, twelfth: 1, twelfth_below: 0 });
        assert_eq!(s.pitch_shares, PitchShares { octave: 2.0 / 6.0, twelfth: 1.0 / 6.0, over_50: 5.0 / 6.0 });
        // 1200 cents within 100 is an octave; 1301 is not.
        let one = |midi: f64| PitchErrors::of(&refs[..1], &[n(1.0, 1.5, midi)], &[(0, 0)]);
        assert_eq!((one(72.99).octave, one(73.01).octave, one(70.99).octave, one(71.01).octave), (1, 0, 0, 1));
        assert_eq!((one(41.0).twelfth_below, one(60.49).over_50, one(60.51).over_50), (1, 0, 1));
        // A right transcription has none; no matches give shares of 0.
        assert_eq!(Score::of(&refs, &refs).pitch_shares, PitchShares::default());
        assert_eq!(Score::of(&refs, &[]).pitch_errors, PitchErrors::default());
        let mut sum = e;
        sum.add(&one(72.0));
        assert_eq!((sum.matched, sum.octave, sum.over_50), (7, 3, 6));
    }

    #[test]
    fn an_empty_transcription_scores_zero() {
        let refs = [n(1.0, 2.0, 60.0)];
        let s = Score::of(&refs, &[]);
        assert_eq!((s.at_50ms.con, s.categories.missed), (Prf::default(), 1));
        assert_eq!(s.rates.missed_rate_ref, 1.0);
        assert_eq!(Prf::of(0, 3, 4), Prf::default());
        assert_eq!(f_measure(0.0, 0.0), 0.0);
    }
}
