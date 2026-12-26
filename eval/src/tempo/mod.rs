//! Tempo maps of `notes --json` documents, and how their beats sit on reference beats.
//!
//! Measures from the beat-tracking literature, independent of the notated level (80 or 160 BPM
//! alike):
//!
//! * **Tempo accuracy** (Gouyon et al. 2006): within 4 % of the reference tempo, or of twice,
//!   three times, half or a third of it ([`bpm_matches`]).
//! * **Beat F-measure** (Dixon 2007): a beat matches a reference beat within ±70 ms, each beat
//!   once ([`f_measure`]).
//! * **Allowed metrical levels** (Hainsworth 2004, Davies et al. 2009): beats counted at the
//!   reference level, twice or three times as many, or every second or third beat ([`Level`]).
//!   [`Alignment`] takes the level nearest the detected tempo, not the best-scoring one.
//!
//! The off-beat (half-way between reference beats) is not an allowed level: a tracker locked to it
//! places every beat where no beat is, so [`Alignment`] scores off-beats separately. At a dense
//! level the match tolerance is ±70 ms or a quarter of the level's beat gap, whichever is less
//! ([`tolerance`]). An F-measure cannot tell beats 50 ms early from beats on time, so [`Alignment`]
//! also keeps the signed offsets ([`Timing`]).

#[cfg(test)]
mod tests;

use crate::notes::parse_fraction;
use crate::run;
use notebend_testkit::fsx;
use notebend_testkit::stats::percentile;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// How far a detected beat may lie from a reference beat, seconds.
pub(crate) const BEAT_TOLERANCE_S: f64 = 0.07;
/// How far a detected tempo may lie from the reference tempo, as a fraction of it.
pub(crate) const BPM_TOLERANCE: f64 = 0.04;
/// The tempo factors of accuracy 2; the first one alone is accuracy 1.
pub(crate) const TEMPO_FACTORS: [f64; 5] = [1.0, 2.0, 3.0, 1.0 / 2.0, 1.0 / 3.0];
/// The F-measure from which beats, or bar lines, count as right.
pub(crate) const RIGHT_F: f64 = 0.9;

/// A `notes --json` tempo map: anchors `(quarter, seconds)` and meter changes
/// `(quarter, numerator, denominator)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TempoMap {
    pub(crate) anchors: Vec<(f64, f64)>,
    pub(crate) meter: Vec<(f64, u32, u32)>,
}

impl TempoMap {
    /// The map of notes document `v`, `None` when it has no tempo.
    pub(crate) fn parse(v: &Value) -> Result<Option<TempoMap>, String> {
        let tempo = &v["context"]["tempo"];
        if tempo.is_null() {
            return Ok(None);
        }
        let quarter = |x: &Value| x.as_str().and_then(parse_fraction).ok_or_else(|| format!("bad quarter {x}"));
        let anchors = tempo["anchors"]
            .as_array()
            .ok_or("tempo without anchors")?
            .iter()
            .map(|a| Ok((quarter(&a[0])?, a[1].as_f64().ok_or("bad anchor time")?)))
            .collect::<Result<Vec<_>, String>>()?;
        if anchors.len() < 2 {
            return Err("a tempo map needs two anchors".into());
        }
        let part = |x: &Value| x.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|&n| n > 0);
        let meter = tempo["meter"]
            .as_array()
            .map(|m| {
                m.iter()
                    .map(|c| Ok((quarter(&c[0])?, part(&c[1]).ok_or("bad meter")?, part(&c[2]).ok_or("bad meter")?)))
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(Some(TempoMap { anchors, meter }))
    }

    /// The anchor segment `[i, i + 1]` holding `x` in coordinate `key`; the first or last beyond
    /// the ends.
    fn segment(&self, x: f64, key: impl Fn(&(f64, f64)) -> f64) -> ((f64, f64), (f64, f64)) {
        let i = self.anchors.partition_point(|a| key(a) <= x).clamp(1, self.anchors.len() - 1) - 1;
        (self.anchors[i], self.anchors[i + 1])
    }

    /// The time of quarter `q`, seconds.
    fn time_at(&self, q: f64) -> f64 {
        let ((q0, t0), (q1, t1)) = self.segment(q, |a| a.0);
        t0 + (q - q0) * (t1 - t0) / (q1 - q0)
    }

    /// The quarter at time `t`.
    pub(crate) fn quarter_at(&self, t: f64) -> f64 {
        let ((q0, t0), (q1, t1)) = self.segment(t, |a| a.1);
        q0 + (t - t0) * (q1 - q0) / (t1 - t0)
    }

    /// Average tempo from `t0` to `t1`, in counted beats per minute (meter at the midpoint).
    pub(crate) fn bpm_between(&self, t0: f64, t1: f64) -> f64 {
        let (q0, q1) = (self.quarter_at(t0), self.quarter_at(t1));
        let i = self.meter.partition_point(|m| m.0 <= (q0 + q1) / 2.0).saturating_sub(1);
        let beat_q = self.meter.get(i).map_or(1.0, |&(_, num, den)| counted_beats(num, den).1);
        60.0 * (q1 - q0) / beat_q / (t1 - t0)
    }

    /// The counted beats and bar lines from `t0` to `t1`, seconds. Without a meter there are no bar
    /// lines and beats are quarters. A meter of one beat to the bar has no bar lines either.
    pub(crate) fn beats(&self, t0: f64, t1: f64) -> Beats {
        let (q0, q1) = (self.quarter_at(t0), self.quarter_at(t1));
        if self.meter.is_empty() {
            let beats = (q0.ceil() as i64..=q1.floor() as i64).map(|q| self.time_at(q as f64)).collect();
            return Beats { beats, bars: Vec::new() };
        }
        let (mut beats, mut bars) = (Vec::new(), Vec::new());
        for (i, &(start, num, den)) in self.meter.iter().enumerate() {
            // The first meter reaches back, the last one on forever.
            let end = self.meter.get(i + 1).map_or(f64::INFINITY, |m| m.0);
            let from = if i == 0 { q0 } else { q0.max(start) };
            let to = q1.min(end);
            let (per_bar, beat_q) = counted_beats(num, den);
            let first = ((from - start) / beat_q).ceil() as i64;
            for k in first.. {
                let q = start + k as f64 * beat_q;
                if q >= end || q > to {
                    break;
                }
                let t = self.time_at(q);
                beats.push(t);
                if per_bar > 1 && k.rem_euclid(i64::from(per_bar)) == 0 {
                    bars.push(t);
                }
            }
        }
        Beats { beats, bars }
    }

    /// The map's first time signature, as `"n/d"`.
    pub(crate) fn first_meter(&self) -> Option<String> {
        self.meter.first().map(|&(_, n, d)| format!("{n}/{d}"))
    }
}

/// Beats and bar lines of a [`TempoMap`] stretch, seconds, in time order.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Beats {
    pub(crate) beats: Vec<f64>,
    pub(crate) bars: Vec<f64>,
}

impl Beats {
    /// Both lists with `f` applied to every time (`f` keeps their order).
    pub(crate) fn map(&self, f: impl Fn(f64) -> f64) -> Beats {
        Beats { beats: self.beats.iter().map(|&t| f(t)).collect(), bars: self.bars.iter().map(|&t| f(t)).collect() }
    }
}

/// The beats per bar of a `num / den` meter, and their length in quarters: three per beat in a
/// compound meter (6/8, 9/8, 12/8), else one per `1 / den` note.
fn counted_beats(num: u32, den: u32) -> (u32, f64) {
    let compound = den == 8 && num.is_multiple_of(3) && num > 3;
    if compound { (num / 3, 12.0 / f64::from(den)) } else { (num, 4.0 / f64::from(den)) }
}

/// The longest gap between neighbours of `times` (zero below two): how far past the reference
/// times [`Alignment::of`] reads detected ones.
pub(crate) fn longest_gap(times: &[f64]) -> f64 {
    times.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max)
}

/// The `times` from `tolerance` before the first of `around` to `tolerance` after its last.
fn spanning<'a>(times: &'a [f64], around: &[f64], tolerance: f64) -> &'a [f64] {
    let (Some(first), Some(last)) = (around.first(), around.last()) else { return &[] };
    let from = times.partition_point(|&t| t < first - tolerance);
    let to = times.partition_point(|&t| t <= last + tolerance);
    &times[from..to.max(from)]
}

/// F-measure of `detected` against `reference` (both in order): a pair matches within `tolerance`
/// seconds, each time at most once. Two empty lists agree.
pub(crate) fn f_measure(reference: &[f64], detected: &[f64], tolerance: f64) -> f64 {
    if reference.is_empty() && detected.is_empty() {
        return 1.0;
    }
    let (mut matched, mut j) = (0usize, 0usize);
    for &t in reference {
        while j < detected.len() && detected[j] < t - tolerance {
            j += 1;
        }
        if j < detected.len() && detected[j] <= t + tolerance {
            matched += 1;
            j += 1;
        }
    }
    if matched == 0 {
        return 0.0;
    }
    let (p, r) = (matched as f64 / detected.len() as f64, matched as f64 / reference.len() as f64);
    2.0 * p * r / (p + r)
}

/// The F-measure at ±70 ms of `detected` around the `reference` times.
pub(crate) fn beat_f(reference: &[f64], detected: &[f64]) -> f64 {
    f_measure(reference, spanning(detected, reference, BEAT_TOLERANCE_S), BEAT_TOLERANCE_S)
}

/// Match tolerance (seconds) for a level's `beats`: 70 ms, or a quarter of the median gap if less.
fn tolerance(beats: &[f64]) -> f64 {
    let gaps: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    percentile(&gaps, 50.0).map_or(BEAT_TOLERANCE_S, |gap| BEAT_TOLERANCE_S.min(gap / 4.0))
}

/// The F-measure of `detected` around a level's `beats`, matching within its [`tolerance`].
fn level_f(beats: &[f64], detected: &[f64]) -> f64 {
    let tolerance = tolerance(beats);
    f_measure(beats, spanning(detected, beats, tolerance), tolerance)
}

/// Whether `found` BPM is within tolerance of `reference` times one of `factors`.
pub(crate) fn bpm_matches(found: f64, reference: f64, factors: &[f64]) -> bool {
    factors.iter().any(|f| (found / (reference * f) - 1.0).abs() <= BPM_TOLERANCE)
}

/// A metrical level that beats may be counted at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub(crate) enum Level {
    /// Every third reference beat.
    #[serde(rename = "1/3")]
    Third,
    /// Every second reference beat.
    #[serde(rename = "1/2")]
    Half,
    /// The reference beats.
    #[serde(rename = "1")]
    Same,
    /// Twice the beats: the reference beats and their midpoints.
    #[serde(rename = "2")]
    Double,
    /// Three times the beats: the reference beats and two evenly spaced between each pair.
    #[serde(rename = "3")]
    Triple,
}

impl Level {
    /// The levels beats may be counted at.
    pub(crate) const BEATS: [Level; 5] = [Level::Third, Level::Half, Level::Same, Level::Double, Level::Triple];
    /// The levels bar lines may be counted at: twice, once, or half the bars. Every third bar, or
    /// three to the bar, is a wrong meter, not another reading.
    pub(crate) const BARS: [Level; 3] = [Level::Half, Level::Same, Level::Double];

    /// Beats of this level per reference beat.
    fn factor(self) -> f64 {
        match self {
            Level::Third => 1.0 / 3.0,
            Level::Half => 1.0 / 2.0,
            Level::Same => 1.0,
            Level::Double => 2.0,
            Level::Triple => 3.0,
        }
    }

    /// [`Level::factor`] as reports print it: `"1/3"` to `"3"`.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Level::Third => "1/3",
            Level::Half => "1/2",
            Level::Same => "1",
            Level::Double => "2",
            Level::Triple => "3",
        }
    }

    /// The one of `levels` nearest `ratio` beats per reference beat (on a log scale).
    fn nearest(ratio: f64, levels: &[Level]) -> Level {
        let distance = |l: &Level| (ratio / l.factor()).ln().abs();
        levels.iter().copied().min_by(|a, b| distance(a).total_cmp(&distance(b))).expect("there are levels")
    }

    /// The reference `beats` counted at this level, one list per starting beat.
    fn on_beats(self, beats: &[f64]) -> Vec<Vec<f64>> {
        match self {
            Level::Third => every(beats, 3),
            Level::Half => every(beats, 2),
            Level::Same => vec![beats.to_vec()],
            Level::Double => vec![subdivided(beats, 2)],
            Level::Triple => vec![subdivided(beats, 3)],
        }
    }

    /// Off-beats of this level: midpoints of its beats (reference beats, where it skips some).
    fn off_beats(self, beats: &[f64]) -> Vec<Vec<f64>> {
        match self {
            Level::Third => every(&midpoints(beats), 3),
            Level::Half => every(&midpoints(beats), 2),
            Level::Same => vec![midpoints(beats)],
            Level::Double => vec![midpoints(&subdivided(beats, 2))],
            Level::Triple => vec![midpoints(&subdivided(beats, 3))],
        }
    }
}

/// `times` with `n - 1` more spaced evenly between each two neighbours.
fn subdivided(times: &[f64], n: usize) -> Vec<f64> {
    let between = times.windows(2).flat_map(|w| (0..n).map(move |k| w[0] + (w[1] - w[0]) * k as f64 / n as f64));
    between.chain(times.last().copied()).collect()
}

/// The times half-way between each two neighbours of `times`.
fn midpoints(times: &[f64]) -> Vec<f64> {
    times.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
}

/// Every `n`th of `times`, from each of its first `n`.
fn every(times: &[f64], n: usize) -> Vec<Vec<f64>> {
    (0..n.min(times.len())).map(|from| times[from..].iter().copied().step_by(n).collect()).collect()
}

/// Detected beats per reference beat (both in order, at least two reference beats): the median,
/// over detected gaps among the reference beats, of reference gap over detected gap. `None` if
/// there is no such gap.
fn beats_per_beat(reference: &[f64], detected: &[f64]) -> Option<f64> {
    let (first, last) = (reference[0], reference[reference.len() - 1]);
    let among = detected.windows(2).filter(|w| w[1] > first && w[0] < last);
    let ratios: Vec<f64> = among
        .map(|w| {
            let i = reference.partition_point(|&r| r <= (w[0] + w[1]) / 2.0).clamp(1, reference.len() - 1);
            (reference[i] - reference[i - 1]) / (w[1] - w[0])
        })
        .collect();
    percentile(&ratios, 50.0)
}

/// Offsets (seconds, negative when early) of each beat's nearest detected time, if within a
/// quarter of the beat length.
fn offsets(beats: &[f64], detected: &[f64]) -> Vec<f64> {
    let beat_s = |i: usize| {
        let before = i.checked_sub(1).map(|h| beats[i] - beats[h]);
        let after = beats.get(i + 1).map(|next| next - beats[i]);
        before.into_iter().chain(after).reduce(f64::min)
    };
    let offset = |(i, &beat): (usize, &f64)| {
        let j = detected.partition_point(|&d| d < beat);
        let around = j.checked_sub(1).into_iter().chain((j < detected.len()).then_some(j));
        let nearest = around.map(|k| detected[k] - beat).min_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        (nearest.abs() <= beat_s(i)? / 4.0).then_some(nearest)
    };
    beats.iter().enumerate().filter_map(offset).collect()
}

/// How detected beats sit on reference beats, at their allowed metrical level.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct Alignment {
    /// The allowed level nearest the detected beats per reference beat ([`beats_per_beat`]).
    pub(crate) level: Level,
    /// F-measure against the level's beats ([`level_f`]), at the best starting beat.
    pub(crate) f: f64,
    /// F-measure against the level's off-beats ([`Level::off_beats`]), likewise.
    pub(crate) offbeat_f: f64,
    /// The offsets of the detected beats from the level's beats ([`offsets`]), seconds.
    #[serde(skip)]
    pub(crate) offsets_s: Vec<f64>,
}

impl Alignment {
    /// `detected` against `reference` times (both in order) at one of the allowed `levels`
    /// ([`Level::BEATS`], [`Level::BARS`]). `None` without two reference times, or without a
    /// detected gap among them.
    pub(crate) fn of(reference: &[f64], detected: &[f64], levels: &[Level]) -> Option<Alignment> {
        if reference.len() < 2 {
            return None;
        }
        let level = Level::nearest(beats_per_beat(reference, detected)?, levels);
        let (f, offsets_s) = level
            .on_beats(reference)
            .iter()
            .map(|beats| (level_f(beats, detected), offsets(beats, detected)))
            .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.len().cmp(&b.1.len())))?;
        let offbeat_f = level.off_beats(reference).iter().map(|beats| level_f(beats, detected)).fold(0.0, f64::max);
        Some(Alignment { level, f, offbeat_f, offsets_s })
    }

    /// The beats are right: on an allowed level's beats.
    pub(crate) fn is_right(&self) -> bool {
        self.f >= RIGHT_F
    }

    /// The beats are locked to the off-beat.
    pub(crate) fn is_offbeat(&self) -> bool {
        self.offbeat_f >= RIGHT_F
    }

    /// How many of `alignments` count their beats at each level.
    pub(crate) fn levels<'a>(alignments: impl IntoIterator<Item = &'a Alignment>) -> BTreeMap<Level, usize> {
        let mut levels = BTreeMap::new();
        for a in alignments {
            *levels.entry(a.level).or_default() += 1;
        }
        levels
    }
}

/// Timing of detected beats against their beats ([`Alignment::offsets_s`]).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub(crate) struct Timing {
    /// Beats with a detected beat within a quarter of a beat.
    pub(crate) beats: usize,
    /// Median offset, ms (negative: early).
    pub(crate) median_ms: f64,
    /// p95 of the offsets' sizes, ms.
    pub(crate) p95_ms: f64,
}

impl Timing {
    /// The timing of `offsets_s` (seconds), `None` without any.
    pub(crate) fn of(offsets_s: &[f64]) -> Option<Timing> {
        let sizes: Vec<f64> = offsets_s.iter().map(|o| o.abs()).collect();
        Some(Timing {
            beats: offsets_s.len(),
            median_ms: 1000.0 * percentile(offsets_s, 50.0)?,
            p95_ms: 1000.0 * percentile(&sizes, 95.0)?,
        })
    }

    /// The timing of the beats of all `alignments` together.
    pub(crate) fn pooled<'a>(alignments: impl IntoIterator<Item = &'a Alignment>) -> Option<Timing> {
        let offsets_s: Vec<f64> = alignments.into_iter().flat_map(|a| a.offsets_s.iter().copied()).collect();
        Timing::of(&offsets_s)
    }
}

/// A build under test: where it is and what a report calls it.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Build {
    /// Report label: the file name, numbered if two builds share one.
    pub(crate) label: String,
    pub(crate) binary: PathBuf,
    pub(crate) binary_sha256: String,
}

impl Build {
    /// The builds at `bins`.
    pub(crate) fn all(bins: &[PathBuf]) -> Result<Vec<Build>, String> {
        let name = |b: &PathBuf| b.file_name().map_or_else(|| b.display().to_string(), |n| n.to_string_lossy().into());
        bins.iter()
            .enumerate()
            .map(|(i, b)| {
                let shared = bins.iter().filter(|o| name(o) == name(b)).count() > 1;
                Ok(Build {
                    label: if shared { format!("{}-{}", name(b), i + 1) } else { name(b) },
                    binary: std::path::absolute(b).map_err(fsx::at(b))?,
                    binary_sha256: run::file_sha256(b)?,
                })
            })
            .collect()
    }
}

/// What a build detected in one file.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Detected {
    /// How the run failed (`"exit 1"`), if it did.
    pub(crate) failure: Option<String>,
    /// The tempo map, if the run found a tempo.
    pub(crate) map: Option<TempoMap>,
    /// The tempo the notes document reports (`context.tempo_bpm`).
    pub(crate) reported_bpm: Option<f64>,
}

impl Detected {
    /// A fresh detection of `audio` by `bin` (see [`notes_document`]).
    pub(crate) fn by(bin: &Path, audio: &Path, notes: &Path) -> Result<Detected, String> {
        let v = match notes_document(bin, audio, notes)? {
            Ok(v) => v,
            Err(failure) => return Ok(Detected { failure: Some(failure), ..Detected::default() }),
        };
        Detected::of(&v).map_err(fsx::at(notes))
    }

    /// The tempo of notes document `v`.
    pub(crate) fn of(v: &Value) -> Result<Detected, String> {
        Ok(Detected { failure: None, map: TempoMap::parse(v)?, reported_bpm: v["context"]["tempo_bpm"].as_f64() })
    }
}

/// Runs `bin` on `audio` and keeps its notes document at `notes`: the document, or how the run
/// failed (`"exit 1"`).
pub(crate) fn notes_document(bin: &Path, audio: &Path, notes: &Path) -> Result<Result<Value, String>, String> {
    let out = Command::new(bin)
        .args(["--json".as_ref(), "--no-cache".as_ref(), "notes".as_ref(), audio.as_os_str()])
        .output()
        .map_err(|e| format!("cannot run {}: {e}", bin.display()))?;
    if !out.status.success() {
        return Ok(Err(format!("exit {}", run::exit_text(out.status.code()))));
    }
    fsx::write(notes, &out.stdout)?;
    serde_json::from_slice(&out.stdout).map(Ok).map_err(fsx::at(notes))
}

/// `x` to three decimals, as the reports print scores.
pub(crate) fn score(x: f64) -> String {
    format!("{x:.3}")
}

/// `x` to three decimals, or `-`.
pub(crate) fn opt_score(x: Option<f64>) -> String {
    x.map_or("-".into(), score)
}

/// A timing as reports print it: median offset / p95 size, ms (`-12 / 80`), or `-`.
pub(crate) fn timing_text(t: Option<Timing>) -> String {
    t.map_or("-".into(), |t| format!("{:+.0} / {:.0}", t.median_ms, t.p95_ms))
}

/// Level counts ([`Alignment::levels`]) as reports print them: `1/2×: 9, 1×: 35`.
pub(crate) fn levels_text(levels: &BTreeMap<Level, usize>) -> String {
    levels.iter().map(|(l, n)| format!("{}×: {n}", l.name())).collect::<Vec<_>>().join(", ")
}

/// `yes` or `no`.
pub(crate) fn yes_no(x: bool) -> &'static str {
    if x { "yes" } else { "no" }
}

/// A run that failed, as a report's `Failed runs` section lists it.
pub(crate) struct FailedRun<'a> {
    pub(crate) build: &'a str,
    /// What it ran on: a scenario or a recording.
    pub(crate) on: &'a str,
    pub(crate) failure: &'a str,
}

/// The `Failed runs` section of a report: a line per run, or `None.`.
pub(crate) fn write_failed_runs<'a>(s: &mut String, runs: impl IntoIterator<Item = FailedRun<'a>>) {
    use std::fmt::Write;
    s.push_str("\n## Failed runs\n\n");
    let mut runs = runs.into_iter().peekable();
    if runs.peek().is_none() {
        s.push_str("None.\n");
    }
    for FailedRun { build, on, failure } in runs {
        let _ = writeln!(s, "* {build} on {on}: {failure}");
    }
}
