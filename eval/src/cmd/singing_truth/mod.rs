//! `notebend-eval singing-truth`: scores the notes of builds against hand-annotated notes of real
//! singing ([`dataset`]), with the measures of [`score`].
//!
//! Each build runs `notes --json --no-cache` on every recording; its sung notes (neither silent nor
//! wholly sibilant) are its transcription, under two conventions of where a note is:
//!
//! * **note**: from its start to its end, as reported;
//! * **voiced**: without the sibilant head and tail, where it has them. Molina's annotators put
//!   an onset where the voicing starts.
//!
//! `--baselines` adds the published systems' transcriptions that come with the dataset.
//!
//! Measures are reported per recording and pooled per group and overall, both over all notes (the
//! counts summed) and as the mean over recordings. Each later `--bin` is compared with the first
//! recording by recording: the mean difference of each F-measure, and the difference of the
//! F-measures pooled over notes, with 90 % bootstrap intervals over recordings.

mod dataset;
mod score;

use crate::cli::SingingTruthArgs;
use crate::notes::Detection;
use crate::run;
use crate::stats::{BOOTSTRAP_RESAMPLES, Interval, resamples};
use crate::tempo::{Build, FailedRun, notes_document, score, write_failed_runs};
use crate::workspace;
use dataset::{Dataset, Group, Recording};
use notebend_testkit::fsx;
use score::{Categories, Errors, Measures, NoteError, PitchErrors, PitchShares, Prf, Rates, Score};
use serde::Serialize;
use std::fmt::Write;
use std::path::PathBuf;
use std::process::ExitCode;

pub(crate) use dataset::SingingSet;

/// Where a Notebend note is taken to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Convention {
    /// From its start to its end.
    Note,
    /// Without its sibilant head and tail.
    Voiced,
}

impl Convention {
    const ALL: [Convention; 2] = [Convention::Note, Convention::Voiced];

    fn name(self) -> &'static str {
        match self {
            Convention::Note => "note",
            Convention::Voiced => "voiced",
        }
    }

    /// The sung notes of `d` under this convention; empty voiced spans are left out.
    fn notes(self, d: &Detection) -> Vec<score::Note> {
        d.voiced()
            .filter_map(|n| {
                let midi = n.pitch? / 100.0;
                let (onset, offset) = match self {
                    Convention::Note => (n.start, n.end),
                    Convention::Voiced => (n.voiced_start(), n.tail_start.unwrap_or(n.end)),
                };
                (self == Convention::Note || offset > onset).then_some(score::Note { onset, offset, midi })
            })
            .collect()
    }
}

/// One recording's scores.
#[derive(Clone, Debug, Serialize)]
struct RecordingRow {
    recording: String,
    group: Group,
    /// The transcription scored: a notes document or a note list.
    file: PathBuf,
    /// How the run failed (`"exit 1"`), if it did: the transcription is then empty.
    failure: Option<String>,
    #[serde(flatten)]
    score: Score,
}

/// Measures and rates pooled over all notes.
#[derive(Clone, Debug, Serialize)]
struct OverNotes {
    at_50ms: Measures,
    at_20ms: Measures,
    errors: Errors,
    categories: Categories,
    rates: Rates,
    /// Gross pitch errors of the notes matched on onset, and their shares.
    pitch_errors: PitchErrors,
    pitch_shares: PitchShares,
}

/// The mean over recordings of each recording's measures and rates (`matched` is the total), and
/// of the pitch-error shares over recordings with a note matched on onset.
#[derive(Clone, Debug, Serialize)]
struct OverRecordings {
    at_50ms: Measures,
    at_20ms: Measures,
    rates: Rates,
    pitch_shares: PitchShares,
}

/// The scores of some recordings together.
#[derive(Clone, Debug, Serialize)]
struct Pooled {
    recordings: usize,
    failed: usize,
    n_ref: usize,
    n_est: usize,
    over_notes: OverNotes,
    mean_over_recordings: OverRecordings,
}

/// One measure of a score.
type Measure = fn(&Score) -> Prf;

/// The measures, each by name, of a score.
const MEASURES: [(&str, Measure); 6] = [
    ("COnPOff 50 ms", |s| s.at_50ms.conpoff),
    ("COnP 50 ms", |s| s.at_50ms.conp),
    ("COn 50 ms", |s| s.at_50ms.con),
    ("COnPOff 20 ms", |s| s.at_20ms.conpoff),
    ("COnP 20 ms", |s| s.at_20ms.conp),
    ("COn 20 ms", |s| s.at_20ms.con),
];

/// One share of gross pitch errors.
type Share = fn(&PitchShares) -> f64;

/// The shares of gross pitch errors, each by name (lower is better).
const SHARES: [(&str, Share); 3] =
    [("octave errors", |s| s.octave), ("twelfth errors", |s| s.twelfth), ("pitch > 50 c", |s| s.over_50)];

/// The gross pitch errors of every score of `rows` summed.
fn pitch_errors(rows: &[&RecordingRow]) -> PitchErrors {
    let mut e = PitchErrors::default();
    for r in rows {
        e.add(&r.score.pitch_errors);
    }
    e
}

/// `f` of every score of `rows` summed into one: the counts of all the notes together.
fn summed(rows: &[&RecordingRow], f: impl Fn(&Score) -> Prf) -> Prf {
    let total = |g: fn(&Score) -> usize| rows.iter().map(|r| g(&r.score)).sum::<usize>();
    Prf::of(rows.iter().map(|r| f(&r.score).matched).sum(), total(|s| s.n_ref), total(|s| s.n_est))
}

/// `prf` of each of the three measures `at` a score's onset tolerance.
fn measures(at: fn(&Score) -> &Measures, prf: impl Fn(&dyn Fn(&Score) -> Prf) -> Prf) -> Measures {
    Measures { conpoff: prf(&|s| at(s).conpoff), conp: prf(&|s| at(s).conp), con: prf(&|s| at(s).con) }
}

impl Pooled {
    fn of(rows: &[&RecordingRow]) -> Pooled {
        let n = rows.len().max(1) as f64;
        let mean = |g: &dyn Fn(&Score) -> f64| rows.iter().map(|r| g(&r.score)).sum::<f64>() / n;
        let mean_opt = |g: &dyn Fn(&Rates) -> Option<f64>| {
            crate::stats::mean(&rows.iter().filter_map(|r| g(&r.score.rates)).collect::<Vec<f64>>())
        };
        let over_notes = |at| measures(at, |f| summed(rows, f));
        // The mean of each recording's precision, recall and F; the matches summed.
        let over_recordings = |at| {
            measures(at, |f| Prf {
                matched: summed(rows, f).matched,
                precision: mean(&|s| f(s).precision),
                recall: mean(&|s| f(s).recall),
                f: mean(&|s| f(s).f),
            })
        };
        let mut categories = Categories::default();
        for r in rows {
            categories.add(&r.score.categories);
        }
        let matched: Vec<NoteError> = rows.iter().flat_map(|r| r.score.matched.iter().copied()).collect();
        let (n_ref, n_est) = (rows.iter().map(|r| r.score.n_ref).sum(), rows.iter().map(|r| r.score.n_est).sum());
        let with_matches: Vec<&PitchShares> =
            rows.iter().filter(|r| r.score.pitch_errors.matched > 0).map(|r| &r.score.pitch_shares).collect();
        let share_mean = |f: Share| with_matches.iter().map(|s| f(s)).sum::<f64>() / with_matches.len().max(1) as f64;
        let pitch_shares = PitchShares {
            octave: share_mean(|s| s.octave),
            twelfth: share_mean(|s| s.twelfth),
            over_50: share_mean(|s| s.over_50),
        };
        let pitch_errors = pitch_errors(rows);
        let rates = Rates {
            only_bad_onset_rate_ref: mean(&|s| s.rates.only_bad_onset_rate_ref),
            only_bad_pitch_rate_ref: mean(&|s| s.rates.only_bad_pitch_rate_ref),
            only_bad_offset_rate_ref: mean(&|s| s.rates.only_bad_offset_rate_ref),
            split_rate_ref: mean(&|s| s.rates.split_rate_ref),
            split_ratio: mean_opt(&|r| r.split_ratio),
            merged_rate_ref: mean(&|s| s.rates.merged_rate_ref),
            merged_ratio: mean_opt(&|r| r.merged_ratio),
            spurious_rate_est: mean(&|s| s.rates.spurious_rate_est),
            missed_rate_ref: mean(&|s| s.rates.missed_rate_ref),
        };
        Pooled {
            recordings: rows.len(),
            failed: rows.iter().filter(|r| r.failure.is_some()).count(),
            n_ref,
            n_est,
            over_notes: OverNotes {
                at_50ms: over_notes(|s| &s.at_50ms),
                at_20ms: over_notes(|s| &s.at_20ms),
                errors: Errors::of(&matched),
                rates: Rates::of(&categories, n_ref, n_est),
                categories,
                pitch_shares: pitch_errors.shares(),
                pitch_errors,
            },
            mean_over_recordings: OverRecordings {
                at_50ms: over_recordings(|s| &s.at_50ms),
                at_20ms: over_recordings(|s| &s.at_20ms),
                rates,
                pitch_shares,
            },
        }
    }
}

/// Pooled scores per group and overall, keyed in `report.json` by [`Group::key`] and `all`.
#[derive(Clone, Debug)]
struct ByGroup {
    groups: Vec<(Group, Pooled)>,
    all: Pooled,
}

impl Serialize for ByGroup {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(self.groups.len() + 1))?;
        for (g, p) in &self.groups {
            m.serialize_entry(g.key(), p)?;
        }
        m.serialize_entry("all", &self.all)?;
        m.end()
    }
}

impl ByGroup {
    fn of(rows: &[RecordingRow], groups: &[Group]) -> ByGroup {
        let of =
            |g: Option<Group>| Pooled::of(&rows.iter().filter(|r| g.is_none_or(|g| r.group == g)).collect::<Vec<_>>());
        ByGroup { groups: groups.iter().map(|&g| (g, of(Some(g)))).collect(), all: of(None) }
    }

    /// `(name, pooled)` in report order.
    fn list(&self) -> Vec<(&'static str, &Pooled)> {
        self.groups.iter().map(|(g, p)| (g.name(), p)).chain([("all", &self.all)]).collect()
    }
}

/// A transcription's scores under one convention.
#[derive(Clone, Debug, Serialize)]
struct Scored {
    convention: Convention,
    pooled: ByGroup,
    recordings: Vec<RecordingRow>,
}

impl Scored {
    fn of(convention: Convention, recordings: Vec<RecordingRow>, groups: &[Group]) -> Scored {
        Scored { convention, pooled: ByGroup::of(&recordings, groups), recordings }
    }
}

/// A build or a published system.
#[derive(Clone, Debug, Serialize)]
struct Source {
    label: String,
    /// The build, for a Notebend binary; `None` for a published system.
    build: Option<Build>,
    /// Under each convention (a published system's notes have one).
    scored: Vec<Scored>,
}

impl Source {
    fn under(&self, c: Convention) -> Option<&Scored> {
        self.scored.iter().find(|s| s.convention == c)
    }
}

/// One measure of one build against another, recording by recording.
#[derive(Clone, Debug, Serialize)]
struct PairedMeasure {
    measure: &'static str,
    /// The mean over recordings of the build's F minus the other's.
    mean_f_difference: Interval,
    /// The build's F pooled over notes minus the other's.
    pooled_f_difference: Interval,
    /// Recordings where the build's F is higher, lower and the same.
    higher: usize,
    lower: usize,
    same: usize,
}

impl PairedMeasure {
    fn new(measure: &'static str, d: Differences) -> PairedMeasure {
        let Differences { mean, pooled, higher, lower, same } = d;
        PairedMeasure { measure, mean_f_difference: mean, pooled_f_difference: pooled, higher, lower, same }
    }

    fn differences(&self) -> Differences {
        Differences {
            mean: self.mean_f_difference,
            pooled: self.pooled_f_difference,
            higher: self.higher,
            lower: self.lower,
            same: self.same,
        }
    }
}

/// One pitch-error share of one build against another, recording by recording.
#[derive(Clone, Debug, Serialize)]
struct PairedShare {
    share: &'static str,
    /// The mean over recordings of the build's share minus the other's.
    mean_difference: Interval,
    /// The build's share pooled over notes minus the other's.
    pooled_difference: Interval,
    /// Recordings where the build's share is higher, lower and the same.
    higher: usize,
    lower: usize,
    same: usize,
}

impl PairedShare {
    fn new(share: &'static str, d: Differences) -> PairedShare {
        let Differences { mean, pooled, higher, lower, same } = d;
        PairedShare { share, mean_difference: mean, pooled_difference: pooled, higher, lower, same }
    }

    fn differences(&self) -> Differences {
        Differences {
            mean: self.mean_difference,
            pooled: self.pooled_difference,
            higher: self.higher,
            lower: self.lower,
            same: self.same,
        }
    }
}

/// A build against another.
#[derive(Clone, Debug, Serialize)]
struct Paired {
    build: String,
    against: String,
    convention: Convention,
    measures: Vec<PairedMeasure>,
    pitch_errors: Vec<PairedShare>,
}

/// A value of one build against another's, recording by recording.
#[derive(Clone, Copy, Debug)]
struct Differences {
    /// The mean over recordings of the build's value minus the other's.
    mean: Interval,
    /// The build's value over the recordings pooled minus the other's.
    pooled: Interval,
    /// Recordings where the build's value is higher, lower and the same.
    higher: usize,
    lower: usize,
    same: usize,
}

impl Differences {
    /// Differences of `b` and `a` by the per-recording value `per` and the value of pooled
    /// recordings `pooled`, each interval over `resamples`.
    fn of(
        b: &Scored,
        a: &Scored,
        resamples: &[Vec<usize>],
        per: impl Fn(&Score) -> f64,
        pooled: impl Fn(&[&RecordingRow]) -> f64,
    ) -> Differences {
        let n = a.recordings.len();
        let diffs: Vec<f64> =
            b.recordings.iter().zip(&a.recordings).map(|(x, y)| per(&x.score) - per(&y.score)).collect();
        let pooled_diff = |idx: &[usize]| {
            let (rb, ra): (Vec<&RecordingRow>, Vec<&RecordingRow>) =
                idx.iter().map(|&i| (&b.recordings[i], &a.recordings[i])).unzip();
            pooled(&rb) - pooled(&ra)
        };
        let mean = |idx: &[usize]| idx.iter().map(|&i| diffs[i]).sum::<f64>() / idx.len().max(1) as f64;
        let count = |f: fn(f64) -> bool| diffs.iter().filter(|&&d| f(d)).count();
        Differences {
            mean: Interval::of(n, resamples, mean),
            pooled: Interval::of(n, resamples, pooled_diff),
            higher: count(|d| d > 0.0),
            lower: count(|d| d < 0.0),
            same: count(|d| d == 0.0),
        }
    }
}

impl Paired {
    /// `b` against `a`, recording by recording (both score the same recordings in order).
    fn of(b: &Scored, a: &Scored, build: &str, against: &str) -> Paired {
        let resamples = resamples(a.recordings.len());
        let measures = MEASURES
            .iter()
            .map(|&(measure, f)| {
                PairedMeasure::new(measure, Differences::of(b, a, &resamples, |s| f(s).f, |rows| summed(rows, f).f))
            })
            .collect();
        let pitch_errors = SHARES
            .iter()
            .map(|&(share, f)| {
                let d =
                    Differences::of(b, a, &resamples, |s| f(&s.pitch_shares), |rows| f(&pitch_errors(rows).shares()));
                PairedShare::new(share, d)
            })
            .collect();
        Paired { build: build.into(), against: against.into(), convention: b.convention, measures, pitch_errors }
    }
}

/// One recording of `report.json`.
#[derive(Serialize)]
struct TruthRow<'a> {
    recording: &'a str,
    group: Group,
    audio: &'a PathBuf,
    /// The file of the hand-annotated notes.
    truth: &'a PathBuf,
    notes: usize,
}

#[derive(Serialize)]
struct ReportDoc<'a> {
    set: SingingSet,
    data: &'a PathBuf,
    /// [`Dataset::digest`]; scores compare only between reports with equal digests.
    dataset_digest: &'a str,
    dataset_files: usize,
    onset_tolerances_s: [f64; 2],
    pitch_tolerance_cents: f64,
    offset_ratio: f64,
    offset_min_s: f64,
    octave_tolerance_cents: f64,
    segment_overlap: f64,
    bootstrap_resamples: usize,
    recordings: Vec<TruthRow<'a>>,
    sources: &'a [Source],
    paired: &'a [Paired],
}

/// A build's transcription of every recording, under each convention.
fn transcribe(build: &Build, ds: &Dataset, out: &std::path::Path, jobs: usize) -> Result<Source, String> {
    let dir = out.join(&build.label);
    fsx::create_dir_all(&dir)?;
    let runs = run::par_map(&ds.recordings, jobs, |r| {
        let file = dir.join(format!("{}.json", r.name));
        let detection = match notes_document(&build.binary, &r.audio, &file)? {
            Ok(v) => Ok(Detection::parse(&v).map_err(fsx::at(&file))?),
            Err(failure) => Err(failure),
        };
        Ok((file, detection))
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let scored = Convention::ALL
        .iter()
        .map(|&c| {
            let rows = ds
                .recordings
                .iter()
                .zip(&runs)
                .map(|(r, (file, d))| {
                    let est = d.as_ref().map(|d| c.notes(d)).unwrap_or_default();
                    row(r, file.clone(), d.as_ref().err().cloned(), &est)
                })
                .collect();
            Scored::of(c, rows, ds.set.groups())
        })
        .collect();
    Ok(Source { label: build.label.clone(), build: Some(build.clone()), scored })
}

fn row(r: &Recording, file: PathBuf, failure: Option<String>, est: &[score::Note]) -> RecordingRow {
    RecordingRow { recording: r.name.clone(), group: r.group, file, failure, score: Score::of(&r.truth, est) }
}

/// A published system's transcription of every recording.
fn published(system: &'static str, ds: &Dataset) -> Result<Source, String> {
    let rows = ds
        .recordings
        .iter()
        .map(|r| {
            let (_, file) =
                r.baselines.iter().find(|(s, _)| *s == system).ok_or_else(|| format!("{}: no {system}", r.name))?;
            Ok(row(r, file.clone(), None, &dataset::read_notes(file)?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(Source { label: system.into(), build: None, scored: vec![Scored::of(Convention::Note, rows, ds.set.groups())] })
}

/// `singing-truth`: scores every `--bin`, and the published systems with `--baselines`.
pub(crate) fn run(args: &SingingTruthArgs) -> Result<ExitCode, String> {
    let SingingTruthArgs { bin, baselines, set, data, out, jobs } = args;
    if bin.is_empty() && !baselines {
        return Err("singing-truth: nothing to score: give --bin or --baselines".into());
    }
    if *baselines && set.baselines().is_empty() {
        return Err(format!(
            "singing-truth: --baselines: the {} set has no published systems' transcriptions",
            set.name()
        ));
    }
    let data = data.clone().unwrap_or_else(|| workspace().join(set.default_dir()));
    let ds = set.read(&data)?;
    let jobs = jobs.get();
    let mut sources = Vec::new();
    let builds = Build::all(bin)?;
    for build in &builds {
        sources.push(transcribe(build, &ds, out, jobs)?);
    }
    let paired = paired(&sources);
    if *baselines {
        for system in set.baselines() {
            sources.push(published(system, &ds)?);
        }
    }
    log_scores(&sources);
    fsx::create_dir_all(out)?;
    fsx::write(&out.join("report.md"), markdown(&ds, &sources, &paired))?;
    fsx::write_json(&out.join("report.json"), &ReportDoc::new(&ds, &sources, &paired))?;
    eprintln!("eval: singing-truth: {}", out.join("report.md").display());
    Ok(ExitCode::SUCCESS)
}

/// Each later build against the first, under each convention.
fn paired(builds: &[Source]) -> Vec<Paired> {
    let Some((first, rest)) = builds.split_first() else { return Vec::new() };
    let mut paired = Vec::new();
    for b in rest {
        for c in Convention::ALL {
            if let (Some(x), Some(y)) = (b.under(c), first.under(c)) {
                paired.push(Paired::of(x, y, &b.label, &first.label));
            }
        }
    }
    paired
}

/// The headline scores of every source, on stderr.
fn log_scores(sources: &[Source]) {
    for (s, sc) in sources.iter().flat_map(|s| s.scored.iter().map(move |sc| (s, sc))) {
        let p = &sc.pooled.all.over_notes;
        eprintln!(
            "eval: singing-truth: {} ({}): F over notes: COnPOff {}, COnP {}, COn {}; at 20 ms: COnP {}, COn {}; \
             of the COn matched: octave {} %, twelfth {} %, > 50 c {} %",
            s.label,
            sc.convention.name(),
            score(p.at_50ms.conpoff.f),
            score(p.at_50ms.conp.f),
            score(p.at_50ms.con.f),
            score(p.at_20ms.conp.f),
            score(p.at_20ms.con.f),
            pct(p.pitch_shares.octave),
            pct(p.pitch_shares.twelfth),
            pct(p.pitch_shares.over_50),
        );
    }
}

impl<'a> ReportDoc<'a> {
    fn new(ds: &'a Dataset, sources: &'a [Source], paired: &'a [Paired]) -> ReportDoc<'a> {
        ReportDoc {
            set: ds.set,
            data: &ds.dir,
            dataset_digest: &ds.digest,
            dataset_files: ds.files,
            onset_tolerances_s: score::ONSET_TOLERANCES_S,
            pitch_tolerance_cents: score::PITCH_TOLERANCE_CENTS,
            offset_ratio: score::OFFSET_RATIO,
            offset_min_s: score::OFFSET_MIN_S,
            octave_tolerance_cents: score::OCTAVE_TOLERANCE_CENTS,
            segment_overlap: score::SEGMENT_OVERLAP,
            bootstrap_resamples: BOOTSTRAP_RESAMPLES,
            recordings: ds
                .recordings
                .iter()
                .map(|r| TruthRow {
                    recording: &r.name,
                    group: r.group,
                    audio: &r.audio,
                    truth: &r.truth_file,
                    notes: r.truth.len(),
                })
                .collect(),
            sources,
            paired,
        }
    }
}

/// `build` on the development set in `data` ([`crate::accuracy::singing_truth_dev`]), under the
/// `voiced` convention, pooled over all notes.
pub(crate) fn dev_scores(
    build: &Build,
    set: SingingSet,
    data: &std::path::Path,
    out: &std::path::Path,
    jobs: usize,
) -> Result<crate::accuracy::SingingScores, String> {
    if set == SingingSet::CsdEn {
        return Err("singing-truth: CSD English is held out: score it with the command, once".into());
    }
    let source = transcribe(build, &set.read(data)?, out, jobs)?;
    let all = &source.under(Convention::Voiced).expect("a build is scored under every convention").pooled.all;
    let o = &all.over_notes;
    Ok(crate::accuracy::SingingScores {
        recordings: all.recordings,
        failed: all.failed,
        n_ref: all.n_ref,
        n_est: all.n_est,
        conpoff: o.at_50ms.conpoff.f,
        conp: o.at_50ms.conp.f,
        con: o.at_50ms.con.f,
        merged: o.rates.merged_rate_ref,
        split: o.rates.split_rate_ref,
        spurious: o.rates.spurious_rate_est,
        octave_errors: o.pitch_errors.octave,
        octave_share: o.pitch_shares.octave,
    })
}

/// `F (P / R)`.
fn prf(p: &Prf) -> String {
    format!("{} ({} / {})", score(p.f), score(p.precision), score(p.recall))
}

/// A median and a 95th percentile, ms or cents: `12 / 40`.
fn spread(median: Option<f64>, p95: Option<f64>) -> String {
    match (median, p95) {
        (Some(m), Some(p)) => format!("{m:.0} / {p:.0}"),
        _ => "-".into(),
    }
}

/// `x` as a percentage.
fn pct(x: f64) -> String {
    format!("{:.1}", x * 100.0)
}

/// An interval as `+0.012 [-0.004, +0.027]`.
fn interval(i: &Interval) -> String {
    format!("{:+.4} [{:+.4}, {:+.4}]", i.value, i.ci90[0], i.ci90[1])
}

/// `report.md`: pooled tables per convention, paired comparisons, each recording's scores, and failures.
fn markdown(ds: &Dataset, sources: &[Source], paired: &[Paired]) -> String {
    let mut s = String::new();
    write_intro(&mut s, ds);
    for c in Convention::ALL {
        write_pooled(&mut s, c, sources);
    }
    if !paired.is_empty() {
        write_paired(&mut s, paired);
    }
    write_recordings(&mut s, ds, sources);
    let failed = sources.iter().flat_map(|src| {
        src.scored[0]
            .recordings
            .iter()
            .filter_map(|r| Some(FailedRun { build: &src.label, on: &r.recording, failure: r.failure.as_deref()? }))
    });
    write_failed_runs(&mut s, failed);
    s
}

/// The title, the dataset, and what the measures and columns mean.
fn write_intro(s: &mut String, ds: &Dataset) {
    let notes: usize = ds.recordings.iter().map(|r| r.truth.len()).sum();
    let _ = writeln!(s, "# Notes vs hand-annotated singing ({})\n", ds.set.name());
    let _ = writeln!(
        s,
        "{} recordings, {notes} annotated notes, from `{}`; dataset digest `{}` ({} files).\n",
        ds.recordings.len(),
        ds.dir.display(),
        ds.digest,
        ds.files
    );
    let _ = writeln!(
        s,
        "Measures as mir_eval's `transcription` module computes them: notes paired one-to-one by a maximum \
         matching. A note's **onset** is right within {on50:.0} ms (or {on20:.0} ms), its **pitch** within \
         {pc:.0} cents, its **offset** within {ratio:.0} % of the annotated note's length or {omin:.0} ms, \
         whichever is more (time distances rounded to 0.1 ms first, as mir_eval 0.8 does, and a distance \
         equal to its tolerance matching). **COnPOff** needs all three, **COnP** onset and pitch, **COn** the onset. Cells \
         are `F (precision / recall)`.\n\n\
         * **over notes**: every recording's notes together; **mean over recordings**: the mean of each \
         recording's values.\n\
         * **onset / offset ms**: the median signed error, then the median and 95th percentile of its size \
         (`median abs / p95 abs`), over the notes COnP matches at 50 ms; **pitch c**: the median size of \
         their pitch error.\n\
         * Molina's categories, % of the annotated notes unless said otherwise: **OBOn / OBP / OBOff**, \
         matched by the other two criteria but not this one (the matching by the other two less the COnPOff \
         matching); **split**, an annotated note overlapping two or more transcribed notes by at least \
         {seg:.0} % of their length, which together cover {seg:.0} % of it (pitch ignored); **merged**, the \
         converse; **spurious**, % of the transcribed notes, overlapping no annotated note; **missed**, \
         overlapping no transcribed note.\n\
         * Gross pitch errors, of the **COn matched** notes (at 50 ms; pitch ignored, so an error that fails COnP \
         shows): **octave**, 1200 cents off within {oct:.0}, then how many of those are below and the % of the \
         matched notes; **twelfth**, 1900 cents off within {oct:.0}; **> 50 c**, more than {pc:.0} cents off.\n\
         * Notebend's notes are its sung notes (neither silent nor wholly sibilant), under two conventions: \
         **note**, from start to end as reported, and **voiced**, without the sibilant head and tail.\n",
        on50 = score::ONSET_TOLERANCES_S[0] * 1000.0,
        on20 = score::ONSET_TOLERANCES_S[1] * 1000.0,
        pc = score::PITCH_TOLERANCE_CENTS,
        ratio = score::OFFSET_RATIO * 100.0,
        omin = score::OFFSET_MIN_S * 1000.0,
        seg = score::SEGMENT_OVERLAP * 100.0,
        oct = score::OCTAVE_TOLERANCE_CENTS,
    );
}

/// The tables over notes and over recordings under `c`, by group then source; none without a
/// build scored under it. A published system's notes stand in under every convention.
fn write_pooled(s: &mut String, c: Convention, sources: &[Source]) {
    let under: Vec<(&Source, Vec<(&str, &Pooled)>)> = sources
        .iter()
        .filter_map(|src| {
            let scored = src.under(c).or_else(|| src.build.is_none().then(|| &src.scored[0]))?;
            Some((src, scored.pooled.list()))
        })
        .collect();
    if !under.iter().any(|(src, _)| src.build.is_some()) {
        return;
    }
    let groups = under[0].1.len();
    let by_group = |s: &mut String, row: fn(&str, &Source, &Pooled) -> String| {
        for g in 0..groups {
            for (src, pooled) in &under {
                let (name, p) = pooled[g];
                let _ = writeln!(s, "{}", row(name, src, p));
            }
        }
    };
    let _ = writeln!(s, "## Over notes, `{}` convention\n", c.name());
    s.push_str(
        "| group | source | ref | est | COnPOff | COnP | COn | COnPOff 20 ms | COnP 20 ms | COn 20 ms | \
         onset ms | offset ms | pitch c | OBOn | OBP | OBOff | split (ratio) | merged (ratio) | spurious | \
         missed | COn matched | octave | twelfth | > 50 c |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    by_group(s, over_notes_row);
    let _ = writeln!(s, "\n## Mean over recordings, `{}` convention\n", c.name());
    s.push_str(
        "| group | source | n | COnPOff | COnP | COn | COnPOff 20 ms | COnP 20 ms | COn 20 ms | OBOn | OBP | \
         OBOff | split | merged | spurious | missed | octave | twelfth | > 50 c |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    by_group(s, mean_over_recordings_row);
    s.push('\n');
}

/// The row of group `name` of `src` in the table over notes.
fn over_notes_row(name: &str, src: &Source, p: &Pooled) -> String {
    let o = &p.over_notes;
    let (e, r, pe) = (&o.errors, &o.rates, &o.pitch_errors);
    format!(
        "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} ({}) \
         | {} ({}) | {} | {} | {} | {} | {} | {} ({}) |",
        src.label,
        p.n_ref,
        p.n_est,
        prf(&o.at_50ms.conpoff),
        prf(&o.at_50ms.conp),
        prf(&o.at_50ms.con),
        score(o.at_20ms.conpoff.f),
        score(o.at_20ms.conp.f),
        score(o.at_20ms.con.f),
        signed_spread(e.onset_median_ms, e.onset_abs_median_ms, e.onset_abs_p95_ms),
        signed_spread(e.offset_median_ms, e.offset_abs_median_ms, e.offset_abs_p95_ms),
        e.pitch_abs_median_cents.map_or("-".into(), |x| format!("{x:.0}")),
        pct(r.only_bad_onset_rate_ref),
        pct(r.only_bad_pitch_rate_ref),
        pct(r.only_bad_offset_rate_ref),
        pct(r.split_rate_ref),
        r.split_ratio.map_or("-".into(), |x| format!("{x:.2}")),
        pct(r.merged_rate_ref),
        r.merged_ratio.map_or("-".into(), |x| format!("{x:.2}")),
        pct(r.spurious_rate_est),
        pct(r.missed_rate_ref),
        pe.matched,
        counted(pe.octave, pe.octave_below, o.pitch_shares.octave),
        counted(pe.twelfth, pe.twelfth_below, o.pitch_shares.twelfth),
        pe.over_50,
        pct(o.pitch_shares.over_50),
    )
}

/// The row of group `name` of `src` in the table of means over recordings.
fn mean_over_recordings_row(name: &str, src: &Source, p: &Pooled) -> String {
    let m = &p.mean_over_recordings;
    let r = &m.rates;
    format!(
        "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
        src.label,
        p.recordings,
        prf(&m.at_50ms.conpoff),
        prf(&m.at_50ms.conp),
        prf(&m.at_50ms.con),
        score(m.at_20ms.conpoff.f),
        score(m.at_20ms.conp.f),
        score(m.at_20ms.con.f),
        pct(r.only_bad_onset_rate_ref),
        pct(r.only_bad_pitch_rate_ref),
        pct(r.only_bad_offset_rate_ref),
        pct(r.split_rate_ref),
        pct(r.merged_rate_ref),
        pct(r.spurious_rate_est),
        pct(r.missed_rate_ref),
        pct(m.pitch_shares.octave),
        pct(m.pitch_shares.twelfth),
        pct(m.pitch_shares.over_50),
    )
}

/// The paired differences of the F-measures, then of the pitch-error shares.
fn write_paired(s: &mut String, paired: &[Paired]) {
    let _ = writeln!(
        s,
        "## Paired differences\n\nEach build's F minus the first build's, recording by recording: the mean \
         over recordings, and the difference of the F-measures over notes, each with its 90 % bootstrap \
         interval ({BOOTSTRAP_RESAMPLES} resamples of the recordings); then the recordings where the build's \
         F is higher / lower / the same.\n"
    );
    s.push_str("| build | against | convention | measure | mean ΔF [90 % CI] | over-notes ΔF [90 % CI] | higher / lower / same |\n|---|---|---|---|---|---|---|\n");
    for p in paired {
        for m in &p.measures {
            let _ = writeln!(s, "{}", paired_row(p, m.measure, &m.differences()));
        }
    }
    s.push_str(
        "\nThe shares of gross pitch errors of the notes matched on their onset (lower is better), each \
         build's minus the first build's, as above (a recording without such a note has a share of 0).\n\n\
         | build | against | convention | share | mean Δ [90 % CI] | over-notes Δ [90 % CI] | higher / lower / same \
         |\n|---|---|---|---|---|---|---|\n",
    );
    for p in paired {
        for m in &p.pitch_errors {
            let _ = writeln!(s, "{}", paired_row(p, m.share, &m.differences()));
        }
    }
    s.push('\n');
}

/// The row of measure or share `name` of `p`.
fn paired_row(p: &Paired, name: &str, d: &Differences) -> String {
    format!(
        "| {} | {} | {} | {name} | {} | {} | {} / {} / {} |",
        p.build,
        p.against,
        p.convention.name(),
        interval(&d.mean),
        interval(&d.pooled),
        d.higher,
        d.lower,
        d.same
    )
}

/// Each recording's scores under the `note` convention, by source.
fn write_recordings(s: &mut String, ds: &Dataset, sources: &[Source]) {
    s.push_str(
        "## Recordings, `note` convention\n\n| recording | source | ref | est | COnPOff F | COnP F | COn F | COnPOff 20 \
         ms | COnP 20 ms | COn 20 ms | onset ms | split | merged | spurious | missed |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for (i, r) in ds.recordings.iter().enumerate() {
        for src in sources {
            let row = &src.scored[0].recordings[i];
            let (sc, c, e) = (&row.score, &row.score.categories, &row.score.errors);
            let _ = writeln!(
                s,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                r.name,
                src.label,
                sc.n_ref,
                row.failure.clone().unwrap_or_else(|| sc.n_est.to_string()),
                score(sc.at_50ms.conpoff.f),
                score(sc.at_50ms.conp.f),
                score(sc.at_50ms.con.f),
                score(sc.at_20ms.conpoff.f),
                score(sc.at_20ms.conp.f),
                score(sc.at_20ms.con.f),
                signed_spread(e.onset_median_ms, e.onset_abs_median_ms, e.onset_abs_p95_ms),
                c.split_ref,
                c.merged_ref,
                c.spurious,
                c.missed,
            );
        }
    }
}

/// A count of errors, those below, and its share as a percentage: `12 (3 below), 1.5`.
fn counted(n: usize, below: usize, share: f64) -> String {
    format!("{n} ({below} below), {}", pct(share))
}

/// A signed median, then the median and 95th percentile of the sizes: `+5 · 12 / 40`.
fn signed_spread(median: Option<f64>, abs_median: Option<f64>, abs_p95: Option<f64>) -> String {
    match median {
        Some(m) => format!("{m:+.0} · {}", spread(abs_median, abs_p95)),
        None => "-".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::notes::fixtures::doc;
    use score::Note;

    fn rec(name: &str, group: Group, truth: Vec<Note>) -> Recording {
        Recording {
            name: name.into(),
            group,
            audio: PathBuf::new(),
            truth_file: PathBuf::new(),
            truth,
            baselines: Vec::new(),
        }
    }

    fn n(onset: f64, offset: f64, midi: f64) -> Note {
        Note { onset, offset, midi }
    }

    #[test]
    fn the_voiced_convention_leaves_out_the_sibilant_head_and_tail() {
        let mut v = doc(&[(0.0, 0.5, None), (0.5, 1.0, Some(6000.0)), (1.5, 0.5, Some(6200.0))]);
        v["notes"][1]["sibilant"]["start_sibilant_end"] = serde_json::json!(100);
        v["notes"][1]["sibilant"]["end_sibilant_start"] = serde_json::json!(900);
        v["notes"][2]["sibilant"]["wholly_sibilant"] = serde_json::json!(true);
        let d = Detection::parse(&v).unwrap();
        assert_eq!(Convention::Note.notes(&d), vec![n(0.5, 1.5, 60.0)]);
        assert_eq!(Convention::Voiced.notes(&d), vec![n(0.6, 1.4, 60.0)]);
    }

    #[test]
    fn pooling_sums_notes_and_averages_recordings() {
        let a = rec("child1", Group::Child, vec![n(1.0, 2.0, 60.0), n(2.0, 3.0, 62.0)]);
        let b = rec("amale1", Group::AdultMale, vec![n(1.0, 2.0, 60.0), n(3.0, 4.0, 62.0)]);
        let rows = vec![row(&a, PathBuf::new(), None, &a.truth), row(&b, PathBuf::new(), Some("exit 1".into()), &[])];
        let g = ByGroup::of(&rows, SingingSet::Molina.groups());
        let group = |k: Group| &g.groups.iter().find(|(x, _)| *x == k).unwrap().1;
        assert_eq!(group(Group::Child).over_notes.at_50ms.con.f, 1.0);
        assert_eq!(group(Group::AdultMale).over_notes.at_50ms.con.f, 0.0);
        assert_eq!(group(Group::AdultFemale).recordings, 0);
        assert_eq!((g.all.failed, g.all.n_ref, g.all.n_est), (1, 4, 2));
        // Over notes: 2 of 4 found, all 2 right; over recordings: the mean of 1 and 0.
        let p = g.all.over_notes.at_50ms.con;
        assert_eq!((p.matched, p.precision, p.recall), (2, 1.0, 0.5));
        assert_eq!(g.all.mean_over_recordings.at_50ms.con.f, 0.5);
        assert_eq!(g.all.mean_over_recordings.rates.missed_rate_ref, 0.5);
        assert_eq!(g.all.over_notes.categories.missed, 2);
    }

    #[test]
    fn paired_differences_bound_their_value() {
        let recs: Vec<Recording> = (0..6)
            .map(|i| rec(&format!("child{i}"), Group::Child, vec![n(1.0, 2.0, 60.0), n(3.0, 4.0, 62.0)]))
            .collect();
        let scored = |late: f64| {
            let rows = recs
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    // The second note is 30 ms late in the even recordings.
                    let shift = if i % 2 == 0 { late } else { 0.0 };
                    row(r, PathBuf::new(), None, &[n(1.0, 2.0, 60.0), n(3.0 + shift, 4.0, 62.0)])
                })
                .collect();
            Scored::of(Convention::Note, rows, SingingSet::Molina.groups())
        };
        let (a, b) = (scored(0.0), scored(0.03));
        let p = Paired::of(&b, &a, "b", "a");
        let at = |name: &str| p.measures.iter().find(|m| m.measure == name).unwrap();
        // At 50 ms nothing changes; at 20 ms half the recordings lose one of two notes.
        assert_eq!(at("COn 50 ms").mean_f_difference.value, 0.0);
        assert_eq!((at("COn 50 ms").same, at("COn 20 ms").lower), (6, 3));
        let d = at("COn 20 ms").mean_f_difference;
        assert!((d.value + 0.25).abs() < 1e-12, "{d:?}");
        assert!(d.ci90[0] <= d.value && d.value <= d.ci90[1] && d.ci90[1] < 0.0, "{d:?}");
        assert!((at("COn 20 ms").pooled_f_difference.value + 0.25).abs() < 1e-12);
    }

    #[test]
    fn octave_errors_pool_and_pair_over_recordings() {
        let recs: Vec<Recording> = (0..4)
            .map(|i| rec(&format!("child{i}"), Group::Child, vec![n(1.0, 2.0, 60.0), n(3.0, 4.0, 62.0)]))
            .collect();
        // The first build is right; the second sings the second note an octave down in recordings
        // 0 and 1, a twelfth up in 2, and finds no note in 3.
        let scored = |wrong: bool| {
            let rows = recs
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let second = match (wrong, i) {
                        (true, 0 | 1) => 50.0,
                        (true, 2) => 81.0,
                        _ => 62.0,
                    };
                    let est = if wrong && i == 3 { vec![] } else { vec![n(1.0, 2.0, 60.0), n(3.0, 4.0, second)] };
                    row(r, PathBuf::new(), None, &est)
                })
                .collect();
            Scored::of(Convention::Voiced, rows, SingingSet::Molina.groups())
        };
        let (a, b) = (scored(false), scored(true));
        let o = &b.pooled.all.over_notes;
        assert_eq!((o.pitch_errors.matched, o.pitch_errors.octave, o.pitch_errors.octave_below), (6, 2, 2));
        assert_eq!((o.pitch_errors.twelfth, o.pitch_errors.over_50), (1, 3));
        assert_eq!(o.pitch_shares, PitchShares { octave: 2.0 / 6.0, twelfth: 1.0 / 6.0, over_50: 0.5 });
        // Over the three recordings with a match: (1/2 + 1/2 + 0) / 3.
        let m = &b.pooled.all.mean_over_recordings.pitch_shares;
        assert!((m.octave - 1.0 / 3.0).abs() < 1e-12 && (m.over_50 - 0.5).abs() < 1e-12, "{m:?}");
        let p = Paired::of(&b, &a, "b", "a");
        let at = |name: &str| p.pitch_errors.iter().find(|m| m.share == name).unwrap();
        let oct = at("octave errors");
        // Per recording: +1/2, +1/2, 0, 0 (no match is a share of 0).
        assert!((oct.mean_difference.value - 0.25).abs() < 1e-12, "{oct:?}");
        assert!((oct.pooled_difference.value - 2.0 / 6.0).abs() < 1e-12, "{oct:?}");
        assert_eq!((oct.higher, oct.lower, oct.same), (2, 0, 2));
        assert!(oct.mean_difference.ci90[0] <= 0.25 && 0.25 <= oct.mean_difference.ci90[1]);
        assert_eq!((at("twelfth errors").higher, at("pitch > 50 c").higher), (1, 3));
        let md = markdown(
            &Dataset {
                set: SingingSet::Molina,
                dir: PathBuf::new(),
                digest: String::new(),
                files: 0,
                recordings: recs.clone(),
            },
            &[
                Source { label: "a".into(), build: None, scored: vec![a] },
                Source {
                    label: "b".into(),
                    build: Some(Build { label: "b".into(), binary: "b".into(), binary_sha256: String::new() }),
                    scored: vec![b],
                },
            ],
            &[p],
        );
        assert!(md.contains("| 6 | 2 (2 below), 33.3 | 1 (0 below), 16.7 | 3 (50.0) |"), "{md}");
        assert!(md.contains("| b | a | voiced | octave errors | +0.2500 ["), "{md}");
    }

    #[test]
    fn groups_are_the_sets_and_keep_their_report_keys() {
        let rows = vec![
            row(&rec("kr001a", Group::KeyA, vec![n(1.0, 2.0, 60.0)]), PathBuf::new(), None, &[n(1.0, 2.0, 60.0)]),
            row(&rec("kr001b", Group::KeyB, vec![n(1.0, 2.0, 62.0)]), PathBuf::new(), None, &[]),
        ];
        let g = ByGroup::of(&rows, SingingSet::CsdKo.groups());
        let names: Vec<&str> = g.list().iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["key a", "key b", "all"]);
        let v = serde_json::to_value(&g).unwrap();
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["key_a", "key_b", "all"]);
        assert_eq!(v["key_a"]["over_notes"]["at_50ms"]["con"]["f"], 1.0);
        assert_eq!(v["all"]["n_ref"], 2);
        let molina = serde_json::to_value(ByGroup::of(&rows, SingingSet::Molina.groups())).unwrap();
        let keys: Vec<&String> = molina.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["child", "adult_female", "adult_male", "all"]);
    }
}
