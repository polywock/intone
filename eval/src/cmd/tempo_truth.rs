//! `notebend-eval tempo-truth`: scores builds' tempo maps against a tempo-truth set, with the
//! measures of [`crate::tempo`]: at the level the beats are counted at, then at the notated level
//! (as written). A failed run, or one that finds no tempo, scores zero.

use crate::accuracy::{TempoTruthDev, TempoTruthScores};
use crate::cli::TempoTruthArgs;
use crate::run;
use crate::tempo::{
    self, Alignment, BEAT_TOLERANCE_S, BPM_TOLERANCE, Build, Detected, FailedRun, Level, RIGHT_F, TEMPO_FACTORS,
    TempoMap, Timing, levels_text, opt_score, score, timing_text, write_failed_runs, yes_no,
};
use notebend_testkit::fsx;
use notebend_testkit::tempo_truth::{self, Set, TempoScenario, TempoTruth};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Scores of one build on one scenario at the notated level.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
struct Notated {
    /// Every section's tempo within 4 % of the true one.
    bpm_ok: bool,
    /// Beat and downbeat F-measures at ±70 ms, against the true beats and bar lines.
    beat_f: f64,
    downbeat_f: f64,
}

/// One build's score on one scenario; the default is a run that found no tempo.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
struct Score {
    /// The map's average tempo in each true section, beats per minute (empty without a map).
    bpm: Vec<f64>,
    /// The tempo the notes document reports (`context.tempo_bpm`).
    reported_bpm: Option<f64>,
    /// The map's first time signature, as `"n/d"`.
    meter: Option<String>,
    /// Every section's tempo within 4 %, up to a factor of 2, 3, 1/2 or 1/3.
    bpm_ok_up_to_factor: bool,
    /// The map's beats against the true ones, at the level it counts them at.
    beats: Option<Alignment>,
    /// The timing of those beats.
    timing: Option<Timing>,
    /// The map's bar lines against the true ones, at the level it counts bars at.
    bars: Option<Alignment>,
    notated: Notated,
}

impl Score {
    /// The score of `map` against `truth`.
    fn of(map: &TempoMap, truth: &TempoTruth, reported_bpm: Option<f64>) -> Score {
        let last = truth.sections.len() - 1;
        let bpm: Vec<f64> = truth
            .sections
            .iter()
            .enumerate()
            .map(|(i, s)| {
                // Skips a bar beside a tempo change, where the tracker may lag.
                let bar_s = truth.meter.beats_per_bar() as f64 * 60.0 / s.bpm;
                let from = if i > 0 { s.start_s + bar_s } else { s.start_s };
                let to = if i < last { s.end_s - bar_s } else { s.end_s };
                map.bpm_between(from, to)
            })
            .collect();
        let all =
            |factors: &[f64]| bpm.iter().zip(&truth.sections).all(|(&b, s)| tempo::bpm_matches(b, s.bpm, factors));
        let (first, last) = (truth.beats[0], truth.beats[truth.beats.len() - 1]);
        let margin = tempo::longest_gap(&truth.downbeats);
        let found = map.beats(first - margin, last + margin);
        let beats = Alignment::of(&truth.beats, &found.beats, &Level::BEATS);
        // Notated music spans the first to the last true beat; bar lines past it are wrong.
        let music = map.beats(first - BEAT_TOLERANCE_S, last + BEAT_TOLERANCE_S);
        Score {
            bpm_ok_up_to_factor: all(&TEMPO_FACTORS),
            notated: Notated {
                bpm_ok: all(&TEMPO_FACTORS[..1]),
                beat_f: tempo::f_measure(&truth.beats, &music.beats, BEAT_TOLERANCE_S),
                downbeat_f: tempo::f_measure(&truth.downbeats, &music.bars, BEAT_TOLERANCE_S),
            },
            bpm,
            reported_bpm,
            meter: map.first_meter(),
            timing: beats.as_ref().and_then(|b| Timing::of(&b.offsets_s)),
            beats,
            bars: Alignment::of(&truth.downbeats, &found.bars, &Level::BARS),
        }
    }

    /// The beats are right, at an allowed level.
    fn beats_right(&self) -> bool {
        self.beats.as_ref().is_some_and(Alignment::is_right)
    }

    /// The beats and the bar lines are right, each at an allowed level.
    fn downbeats_right(&self) -> bool {
        self.beats_right() && self.bars.as_ref().is_some_and(Alignment::is_right)
    }
}

/// Pooled notated-level scores of one build.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct PooledNotated {
    /// Fraction with every section's tempo within 4 %.
    bpm_accuracy: f64,
    mean_beat_f: f64,
    mean_downbeat_f: f64,
}

/// Pooled scores of one build; a scenario whose run failed or found no tempo counts as zero.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct Pooled {
    scenarios: usize,
    /// Scenarios whose run failed.
    failed: usize,
    /// Scenarios whose run found a tempo.
    with_tempo: usize,
    /// Fraction with every section's tempo within 4 %, up to a factor of 2 or 3.
    bpm_accuracy_up_to_factor: f64,
    /// Mean beat F-measure at the level the beats are counted at.
    mean_beat_f: f64,
    /// Fraction whose beats are right; locked to the off-beat.
    beats_right: f64,
    beats_offbeat: f64,
    /// Maps counting their beats at each level.
    levels: BTreeMap<Level, usize>,
    /// The timing of every scenario's beats together.
    timing: Option<Timing>,
    /// Mean downbeat F-measure over the scenarios whose beats are right (`None` without any).
    mean_downbeat_f_given_beats: Option<f64>,
    /// Fraction whose beats and bar lines are right.
    downbeats_right: f64,
    notated: PooledNotated,
}

impl Pooled {
    fn of<'a>(runs: impl IntoIterator<Item = &'a ScenarioRow>) -> Pooled {
        let runs: Vec<&ScenarioRow> = runs.into_iter().collect();
        let scores: Vec<&Score> = runs.iter().map(|r| &r.score).collect();
        let n = scores.len().max(1) as f64;
        let share = |f: fn(&Score) -> bool| scores.iter().filter(|s| f(s)).count() as f64 / n;
        let mean = |f: fn(&Score) -> f64| scores.iter().map(|s| f(s)).sum::<f64>() / n;
        let beats = || scores.iter().filter_map(|s| s.beats.as_ref());
        let bar_f = |s: &&Score| s.bars.as_ref().map_or(0.0, |b| b.f);
        let given_beats: Vec<f64> = scores.iter().filter(|s| s.beats_right()).map(bar_f).collect();
        Pooled {
            scenarios: scores.len(),
            failed: runs.iter().filter(|r| r.failure.is_some()).count(),
            with_tempo: scores.iter().filter(|s| !s.bpm.is_empty()).count(),
            bpm_accuracy_up_to_factor: share(|s| s.bpm_ok_up_to_factor),
            mean_beat_f: mean(|s| s.beats.as_ref().map_or(0.0, |b| b.f)),
            beats_right: share(Score::beats_right),
            beats_offbeat: share(|s| s.beats.as_ref().is_some_and(Alignment::is_offbeat)),
            levels: Alignment::levels(beats()),
            timing: Timing::pooled(beats()),
            mean_downbeat_f_given_beats: crate::stats::mean(&given_beats),
            downbeats_right: share(Score::downbeats_right),
            notated: PooledNotated {
                bpm_accuracy: share(|s| s.notated.bpm_ok),
                mean_beat_f: mean(|s| s.notated.beat_f),
                mean_downbeat_f: mean(|s| s.notated.downbeat_f),
            },
        }
    }
}

/// One build's results.
#[derive(Serialize)]
struct BuildReport {
    #[serde(flatten)]
    build: Build,
    /// Over every scenario.
    pooled: Pooled,
    /// By scenario kind.
    by_kind: BTreeMap<&'static str, Pooled>,
    /// By scenario, in the set's order.
    scenarios: Vec<ScenarioRow>,
}

#[derive(Serialize)]
struct ScenarioRow {
    scenario: &'static str,
    /// How the run failed, if it did.
    failure: Option<String>,
    #[serde(flatten)]
    score: Score,
}

/// One scenario of `report.json`: its truth.
#[derive(Serialize)]
struct TruthRow {
    scenario: &'static str,
    /// [`TempoScenario::fingerprint`].
    fingerprint: String,
    tags: Vec<&'static str>,
    meter: String,
    /// Each section's `(start, end, bpm)`.
    sections: Vec<(f64, f64, f64)>,
    beats: usize,
    downbeats: usize,
}

#[derive(Serialize)]
struct ReportDoc<'a> {
    set: &'static str,
    /// [`tempo_truth::set_digest`] of the set as rendered; scores compare only with equal digests.
    set_digest: &'a str,
    /// Whether the digest is the one the set was frozen with.
    set_is_frozen: bool,
    beat_tolerance_s: f64,
    bpm_tolerance: f64,
    /// F-measure from which beats and bar lines count as right.
    right_f: f64,
    truth: Vec<TruthRow>,
    builds: &'a [BuildReport],
}

/// The scenarios of a set rendered to `<scenario>.wav` files.
struct Rendered {
    scenarios: Vec<TempoScenario>,
    wavs: Vec<PathBuf>,
    /// Each scenario's [`TempoScenario::fingerprint`].
    fingerprints: Vec<String>,
    /// [`tempo_truth::set_digest`] of the set as rendered.
    digest: String,
}

/// Renders the scenarios of `set` into `audio_dir`, warning when the digest is not the frozen one.
fn render_set(set: Set, audio_dir: &Path, jobs: usize) -> Result<Rendered, String> {
    let scenarios = set.scenarios();
    fsx::create_dir_all(audio_dir)?;
    let (wavs, fingerprints): (Vec<PathBuf>, Vec<String>) = run::par_map(&scenarios, jobs, |s| {
        let path = audio_dir.join(format!("{}.wav", s.scenario.name));
        let wav = s.wav();
        fsx::write(&path, &wav)?;
        Ok((path, s.fingerprint(&wav)))
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?
    .into_iter()
    .unzip();
    let digest = tempo_truth::set_digest(&fingerprints);
    if digest != set.frozen_digest() {
        eprintln!(
            "eval: tempo-truth: the {} set has digest {digest} here, not the frozen {}: its scores compare only with \
             reports of the same digest",
            set.name(),
            set.frozen_digest()
        );
    }
    Ok(Rendered { scenarios, wavs, fingerprints, digest })
}

/// `build`'s scores on the rendered scenarios, its notes documents written into `notes_dir`.
fn score_build(build: Build, set: &Rendered, notes_dir: &Path, jobs: usize) -> Result<BuildReport, String> {
    fsx::create_dir_all(notes_dir)?;
    let scenarios = &set.scenarios;
    let items: Vec<(&TempoScenario, &PathBuf)> = scenarios.iter().zip(&set.wavs).collect();
    let rows = run::par_map(&items, jobs, |(s, wav)| {
        let notes = notes_dir.join(format!("{}.json", s.scenario.name));
        let Detected { failure, map, reported_bpm } = Detected::by(&build.binary, wav, &notes)?;
        let score = map.map(|m| Score::of(&m, &s.truth, reported_bpm)).unwrap_or_default();
        Ok(ScenarioRow { scenario: s.scenario.name, failure, score })
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let kinds: BTreeSet<&'static str> = scenarios.iter().flat_map(|s| s.tags.iter().copied()).collect();
    let of_kind =
        |k: &'static str| scenarios.iter().zip(&rows).filter(move |(s, _)| s.tags.contains(&k)).map(|(_, r)| r);
    let by_kind = kinds.into_iter().map(|k| (k, Pooled::of(of_kind(k)))).collect();
    let pooled = Pooled::of(&rows);
    Ok(BuildReport { build, pooled, by_kind, scenarios: rows })
}

/// `tempo-truth`: scores every `--bin` on a tempo-truth set.
pub(crate) fn run(args: &TempoTruthArgs) -> Result<ExitCode, String> {
    let TempoTruthArgs { bin, set, out, jobs } = args;
    let jobs = jobs.get();
    let set = Set::from(*set);
    let rendered = render_set(set, &out.join("audio"), jobs)?;
    let mut builds = Vec::new();
    for build in Build::all(bin)? {
        let notes_dir = out.join(&build.label);
        let report = score_build(build, &rendered, &notes_dir, jobs)?;
        let pooled = &report.pooled;
        eprintln!(
            "eval: tempo-truth: {}: tempo {}, beat F {}, beats right {}, on the off-beat {}, downbeats right {}; \
             at the notated level: BPM {}, beat F {}, downbeat F {}",
            report.build.label,
            score(pooled.bpm_accuracy_up_to_factor),
            score(pooled.mean_beat_f),
            score(pooled.beats_right),
            score(pooled.beats_offbeat),
            score(pooled.downbeats_right),
            score(pooled.notated.bpm_accuracy),
            score(pooled.notated.mean_beat_f),
            score(pooled.notated.mean_downbeat_f)
        );
        builds.push(report);
    }
    let Rendered { scenarios, fingerprints, digest, .. } = rendered;
    fsx::write(&out.join("report.md"), markdown(set, &digest, &scenarios, &builds))?;
    let doc = ReportDoc {
        set: set.name(),
        set_digest: &digest,
        set_is_frozen: digest == set.frozen_digest(),
        beat_tolerance_s: BEAT_TOLERANCE_S,
        bpm_tolerance: BPM_TOLERANCE,
        right_f: RIGHT_F,
        truth: scenarios.iter().zip(fingerprints).map(|(s, fingerprint)| TruthRow::of(s, fingerprint)).collect(),
        builds: &builds,
    };
    fsx::write_json(&out.join("report.json"), &doc)?;
    eprintln!("eval: tempo-truth: {}", out.join("report.md").display());
    Ok(ExitCode::SUCCESS)
}

impl TruthRow {
    fn of(s: &TempoScenario, fingerprint: String) -> TruthRow {
        let (n, d) = s.truth.meter.signature();
        TruthRow {
            scenario: s.scenario.name,
            fingerprint,
            tags: s.tags.clone(),
            meter: format!("{n}/{d}"),
            sections: s.truth.sections.iter().map(|x| (x.start_s, x.end_s, x.bpm)).collect(),
            beats: s.truth.beats.len(),
            downbeats: s.truth.downbeats.len(),
        }
    }
}

impl Pooled {
    /// The headline scores, as [`crate::accuracy`] gives them.
    fn headline(&self) -> TempoTruthScores {
        TempoTruthScores {
            scenarios: self.scenarios,
            failed: self.failed,
            tempo: self.bpm_accuracy_up_to_factor,
            beat_f: self.mean_beat_f,
            beats_right: self.beats_right,
            downbeats_right: self.downbeats_right,
            offset_median_ms: self.timing.map(|t| t.median_ms),
            offset_p95_ms: self.timing.map(|t| t.p95_ms),
        }
    }
}

/// `build` on the **dev** set ([`crate::accuracy::tempo_truth_dev`]), audio and notes under `out`.
pub(crate) fn dev_scores(build: &Build, out: &Path, jobs: usize) -> Result<TempoTruthDev, String> {
    let set = render_set(Set::Dev, &out.join("audio"), jobs)?;
    let report = score_build(build.clone(), &set, &out.join(&build.label), jobs)?;
    Ok(TempoTruthDev {
        frozen: set.digest == Set::Dev.frozen_digest(),
        all: report.pooled.headline(),
        by_kind: report.by_kind.iter().map(|(k, p)| (k.to_string(), p.headline())).collect(),
    })
}

/// `report.md`: pooled scores of every build, by kind, each scenario's, and the failed runs.
fn markdown(set: Set, digest: &str, scenarios: &[TempoScenario], builds: &[BuildReport]) -> String {
    let mut s = format!("# Tempo vs the tempo-truth set ({})\n\n", set.name());
    let _ = writeln!(
        s,
        "{} scenarios, set digest `{digest}` ({}).\n",
        scenarios.len(),
        if digest == set.frozen_digest() { "the frozen set" } else { "NOT the frozen set" },
    );
    write_measures(&mut s);
    write_pooled(&mut s, builds);
    write_scenarios(&mut s, scenarios, builds);
    let failed = builds.iter().flat_map(|b| {
        b.scenarios
            .iter()
            .filter_map(|r| Some(FailedRun { build: &b.build.label, on: r.scenario, failure: r.failure.as_deref()? }))
    });
    write_failed_runs(&mut s, failed);
    s
}

/// What the measures of the tables mean.
fn write_measures(s: &mut String) {
    let _ = writeln!(
        s,
        "The scores up to *downbeats right* do not depend on the level a melody is notated at.\n\n\
         * **tempo**: every section's average tempo within {tol:.0} % of the true one, or of 2, 3, 1/2 or 1/3 \
         times it.\n\
         * **beat F**: F-measure against the true beats at the level the map counts them at (**level**: its \
         beats per true beat), a beat matching within ±{ms:.0} ms, or a quarter of the level's beat where that is \
         less. **beats right**: from {RIGHT_F}.\n\
         * **off-beat**: the same F-measure against the off-beats of that level, {RIGHT_F} or more: the beats lie \
         between the true ones.\n\
         * **offset ms**: the median of beat minus true beat (negative: early) / the 95th percentile of its size, \
         over the beats within a quarter of a beat of a true one.\n\
         * **downbeat F**: F-measure of the bar lines against the true ones at the level the map counts bars at \
         (the bar, half of it or two bars). \
         Pooled over the scenarios whose beats are right (**∣ beats**); **downbeats right**: beats right and this \
         from {RIGHT_F}.\n\
         * **notated**: the tempo within {tol:.0} %, and the beat and downbeat F-measures at ±{ms:.0} ms, against \
         the melody as written.\n\n\
         A run that failed or found no tempo counts as zero in every column but the offsets.\n",
        tol = BPM_TOLERANCE * 100.0,
        ms = BEAT_TOLERANCE_S * 1000.0,
    );
}

/// Every build's pooled scores, over all scenarios then by kind.
fn write_pooled(s: &mut String, builds: &[BuildReport]) {
    s.push_str(
        "## Pooled\n\n| kind | n | build | failed | no tempo | tempo | beat F | beats right | off-beat | levels | \
         offset ms | downbeat F ∣ beats | downbeats right | notated BPM | notated beat F | notated downbeat F |\n",
    );
    s.push_str("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for b in builds {
        let _ = writeln!(s, "{}", pooled_row("all", &b.build.label, &b.pooled));
    }
    // Every build scores the same scenarios, so has the same kinds.
    for kind in builds.first().into_iter().flat_map(|b| b.by_kind.keys()) {
        for b in builds {
            if let Some(p) = b.by_kind.get(kind) {
                let _ = writeln!(s, "{}", pooled_row(kind, &b.build.label, p));
            }
        }
    }
}

/// The row of build `label`'s scores `p` on the scenarios of `kind`.
fn pooled_row(kind: &str, label: &str, p: &Pooled) -> String {
    format!(
        "| {kind} | {} | {label} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
        p.scenarios,
        p.failed,
        p.scenarios - p.with_tempo,
        score(p.bpm_accuracy_up_to_factor),
        score(p.mean_beat_f),
        score(p.beats_right),
        score(p.beats_offbeat),
        levels_text(&p.levels),
        timing_text(p.timing),
        opt_score(p.mean_downbeat_f_given_beats),
        score(p.downbeats_right),
        score(p.notated.bpm_accuracy),
        score(p.notated.mean_beat_f),
        score(p.notated.mean_downbeat_f)
    )
}

/// Every build's score on each scenario.
fn write_scenarios(s: &mut String, scenarios: &[TempoScenario], builds: &[BuildReport]) {
    s.push_str(
        "\n## Scenarios\n\n| scenario | true BPM | build | BPM | meter | tempo | level | beat F | off-beat F | \
         offset ms | bar level | downbeat F | notated BPM | notated beat F | notated downbeat F |\n",
    );
    s.push_str("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (i, sc) in scenarios.iter().enumerate() {
        let truth: Vec<f64> = sc.truth.sections.iter().map(|x| x.bpm).collect();
        for b in builds {
            let _ = writeln!(s, "{}", scenario_row(sc.scenario.name, &truth, &b.build.label, &b.scenarios[i]));
        }
    }
}

/// The row of build `label` on scenario `name`, whose sections have the tempos `truth`.
fn scenario_row(name: &str, truth: &[f64], label: &str, r: &ScenarioRow) -> String {
    let tempos = |v: &[f64]| v.iter().map(|b| format!("{b:.1}")).collect::<Vec<_>>().join(" → ");
    let level = |a: &Option<Alignment>| a.as_ref().map_or("-", |a| a.level.name());
    let f = |a: &Option<Alignment>| score(a.as_ref().map_or(0.0, |a| a.f));
    let sc = &r.score;
    let found = match &r.failure {
        Some(failure) => failure.clone(),
        None if sc.bpm.is_empty() => "none".into(),
        None => tempos(&sc.bpm),
    };
    format!(
        "| {name} | {} | {label} | {found} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
        tempos(truth),
        sc.meter.as_deref().unwrap_or("-"),
        yes_no(sc.bpm_ok_up_to_factor),
        level(&sc.beats),
        f(&sc.beats),
        score(sc.beats.as_ref().map_or(0.0, |a| a.offbeat_f)),
        timing_text(sc.timing),
        level(&sc.bars),
        f(&sc.bars),
        yes_no(sc.notated.bpm_ok),
        score(sc.notated.beat_f),
        score(sc.notated.downbeat_f)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use notebend_testkit::tempo_truth::{Meter, TempoSection};

    /// A map with a quarter every `quarter_s` from `t0`, in `meter` from the first quarter.
    fn steady(t0: f64, quarter_s: f64, meter: Option<(u32, u32)>) -> TempoMap {
        TempoMap {
            anchors: vec![(0.0, t0), (8.0, t0 + 8.0 * quarter_s)],
            meter: meter.map(|(n, d)| (0.0, n, d)).into_iter().collect(),
        }
    }

    /// The truth of `bars` bars of `meter` at `bpm` from `t0`.
    fn truth(meter: Meter, bpm: f64, t0: f64, bars: usize) -> TempoTruth {
        let per_bar = meter.beats_per_bar();
        let beat_s = 60.0 / bpm;
        let bar_s = per_bar as f64 * beat_s;
        let beats: Vec<f64> = (0..bars * per_bar).map(|k| t0 + k as f64 * beat_s).collect();
        let downbeats = (0..bars).map(|k| t0 + k as f64 * bar_s).collect();
        let sections = vec![TempoSection { start_s: t0, end_s: t0 + bars as f64 * bar_s, bpm }];
        TempoTruth { meter, sections, beats, downbeats }
    }

    /// The level, F-measure and off-beat F-measure of an alignment.
    fn aligned(a: Option<&Alignment>) -> (Level, f64, f64) {
        let a = a.expect("an alignment");
        (a.level, a.f, a.offbeat_f)
    }

    fn row(score: Score) -> ScenarioRow {
        ScenarioRow { scenario: "a", failure: None, score }
    }

    #[test]
    fn a_map_on_the_truth_scores_full_marks() {
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        let s = Score::of(&steady(0.5, 0.5, Some((4, 4))), &t, Some(120.0));
        assert_eq!(s.bpm, [120.0]);
        assert_eq!((s.bpm_ok_up_to_factor, s.meter.as_deref(), s.reported_bpm), (true, Some("4/4"), Some(120.0)));
        assert_eq!(aligned(s.beats.as_ref()), (Level::Same, 1.0, 0.0));
        assert_eq!(aligned(s.bars.as_ref()), (Level::Same, 1.0, 0.0));
        assert_eq!(s.timing, Some(Timing { beats: 16, median_ms: 0.0, p95_ms: 0.0 }));
        assert_eq!(s.notated, Notated { bpm_ok: true, beat_f: 1.0, downbeat_f: 1.0 });
        assert!(s.beats_right() && s.downbeats_right());
    }

    #[test]
    fn half_and_double_tempo_are_right_beats_at_another_level() {
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        // Half the tempo in 2/4: every other beat, same bar lines.
        let s = Score::of(&steady(0.5, 1.0, Some((2, 4))), &t, None);
        assert_eq!((s.bpm.clone(), s.bpm_ok_up_to_factor, s.notated.bpm_ok), (vec![60.0], true, false));
        assert_eq!(aligned(s.beats.as_ref()), (Level::Half, 1.0, 0.0));
        assert_eq!(aligned(s.bars.as_ref()), (Level::Same, 1.0, 0.0));
        assert!((s.notated.beat_f - 2.0 * 0.5 / 1.5).abs() < 1e-12);
        assert!(s.downbeats_right());
        // Half the tempo from the second beat: beats right, bars not.
        let s = Score::of(&steady(1.0, 1.0, Some((2, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Half, 1.0, 0.0));
        assert_eq!(s.bars.as_ref().unwrap().f, 0.0);
        assert!(s.beats_right() && !s.downbeats_right());
        // Half the tempo in 4/4: bars of two true bars.
        let s = Score::of(&steady(0.5, 1.0, Some((4, 4))), &t, None);
        assert_eq!(aligned(s.bars.as_ref()), (Level::Half, 1.0, 0.0));
        assert!((s.notated.downbeat_f - 2.0 * 0.5 / 1.5).abs() < 1e-12);
        // Twice the tempo: every beat and one between each two.
        let s = Score::of(&steady(0.5, 0.25, Some((4, 4))), &t, None);
        assert_eq!((s.bpm.clone(), s.bpm_ok_up_to_factor, s.notated.bpm_ok), (vec![240.0], true, false));
        assert_eq!(aligned(s.beats.as_ref()), (Level::Double, 1.0, 0.0));
        assert_eq!(aligned(s.bars.as_ref()).0, Level::Double);
        assert!(s.downbeats_right());
        assert!(s.notated.beat_f < 0.7);
    }

    #[test]
    fn a_map_on_the_off_beat_is_not_right_at_any_level() {
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        // Off by an eighth: the tempo is right, no beat is.
        let s = Score::of(&steady(0.75, 0.5, Some((4, 4))), &t, None);
        assert_eq!((s.bpm_ok_up_to_factor, s.notated.bpm_ok), (true, true));
        assert_eq!(aligned(s.beats.as_ref()), (Level::Same, 0.0, 1.0));
        assert_eq!((s.timing, s.notated.beat_f, s.notated.downbeat_f), (None, 0.0, 0.0));
        assert!(!s.beats_right() && !s.downbeats_right());
        assert!(s.beats.unwrap().is_offbeat());
        // Half the tempo, between the beats.
        let s = Score::of(&steady(0.75, 1.0, Some((4, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Half, 0.0, 1.0));
    }

    #[test]
    fn early_beats_show_in_the_offset() {
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        // 50 ms early: every beat matches.
        let s = Score::of(&steady(0.45, 0.5, Some((4, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Same, 1.0, 0.0));
        let timing = s.timing.unwrap();
        assert!((timing.median_ms + 50.0).abs() < 1e-9 && (timing.p95_ms - 50.0).abs() < 1e-9, "{timing:?}");
        // 80 ms early: no beat matches, on the beat or off it, and the offset says why.
        let s = Score::of(&steady(0.42, 0.5, Some((4, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Same, 0.0, 0.0));
        let timing = s.timing.unwrap();
        assert!((timing.median_ms + 80.0).abs() < 1e-9 && timing.beats >= 15, "{timing:?}");
        assert!(s.bpm_ok_up_to_factor && !s.beats_right());
    }

    #[test]
    fn the_right_beats_in_the_wrong_meter_have_wrong_downbeats() {
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        let s = Score::of(&steady(0.5, 0.5, Some((3, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Same, 1.0, 0.0));
        assert!(s.bars.as_ref().unwrap().f < 0.5 && s.notated.downbeat_f < 0.5);
        assert!(s.beats_right() && !s.downbeats_right());
        // Bars of three true bars are no reading of 4/4: 6/4 at half the tempo.
        let s = Score::of(&steady(0.5, 1.0, Some((6, 4))), &t, None);
        assert_eq!(aligned(s.beats.as_ref()), (Level::Half, 1.0, 0.0));
        assert!(s.bars.as_ref().unwrap().level == Level::Half && !s.downbeats_right());
        // No meter means no bar lines; a bar line on every beat is no meter either.
        for meter in [None, Some((1, 4))] {
            let s = Score::of(&steady(0.5, 0.5, meter), &t, None);
            assert_eq!((s.beats_right(), &s.bars, s.notated.downbeat_f), (true, &None, 0.0));
        }
    }

    #[test]
    fn a_six_eight_melody_has_the_tempo_of_its_dotted_quarters() {
        // Dotted quarters at 80, quarters at 120.
        let t = truth(Meter::SixEight, 80.0, 0.5, 4);
        let s = Score::of(&steady(0.5, 0.5, Some((6, 8))), &t, None);
        assert_eq!((s.bpm.clone(), s.notated.bpm_ok), (vec![80.0], true));
        assert_eq!(
            (aligned(s.beats.as_ref()), aligned(s.bars.as_ref())),
            ((Level::Same, 1.0, 0.0), (Level::Same, 1.0, 0.0))
        );
        // Read as 3/4 with the dotted quarter as its quarter: the same beats, bars of three.
        let s = Score::of(&steady(0.5, 0.75, Some((3, 4))), &t, None);
        assert_eq!((s.notated.bpm_ok, s.notated.beat_f), (true, 1.0));
        assert!(s.beats_right() && !s.downbeats_right());
        // Read as 4/4 in its quarters: two beats in three, at no allowed level.
        let s = Score::of(&steady(0.5, 0.5, Some((4, 4))), &t, None);
        assert_eq!((s.bpm.clone(), s.bpm_ok_up_to_factor), (vec![120.0], false));
        assert!(!s.beats_right());
        // Read in eighths: three times the tempo, three beats to each true one.
        let s = Score::of(&steady(0.5, 0.25, Some((3, 4))), &t, None);
        assert_eq!((s.notated.bpm_ok, s.bpm_ok_up_to_factor), (false, true));
        assert_eq!(aligned(s.beats.as_ref()), (Level::Triple, 1.0, 0.0));
    }

    #[test]
    fn a_tempo_change_is_scored_per_section_away_from_the_change() {
        // Two bars of 4/4 at 120 (0 to 4 s), then two at 60 (4 to 12 s).
        let mut t = truth(Meter::FourFour, 120.0, 0.0, 2);
        t.sections.push(TempoSection { start_s: 4.0, end_s: 12.0, bpm: 60.0 });
        t.beats.extend((0..8).map(|k| 4.0 + f64::from(k)));
        t.downbeats.extend([4.0, 8.0]);
        let map = TempoMap { anchors: vec![(0.0, 0.0), (8.0, 4.0), (16.0, 12.0)], meter: vec![(0.0, 4, 4)] };
        let s = Score::of(&map, &t, None);
        assert_eq!(s.bpm, [120.0, 60.0]);
        assert_eq!(s.notated, Notated { bpm_ok: true, beat_f: 1.0, downbeat_f: 1.0 });
        assert!(s.downbeats_right());
        // One steady tempo over both gets neither section.
        let s = Score::of(&steady(0.0, 0.75, Some((4, 4))), &t, None);
        assert!(!s.notated.bpm_ok && !s.bpm_ok_up_to_factor);
    }

    #[test]
    fn a_failed_run_and_one_without_tempo_or_meter_count_as_zero() {
        let t = truth(Meter::ThreeFour, 90.0, 0.5, 4);
        let right = || row(Score::of(&steady(0.5, 60.0 / 90.0, Some((3, 4))), &t, None));
        let failed = ScenarioRow { failure: Some("exit 1".into()), ..row(Score::default()) };
        let p = Pooled::of([&right(), &failed]);
        assert_eq!((p.scenarios, p.failed, p.with_tempo), (2, 1, 1));
        assert_eq!(
            (p.bpm_accuracy_up_to_factor, p.mean_beat_f, p.beats_right, p.downbeats_right),
            (0.5, 0.5, 0.5, 0.5)
        );
        assert_eq!(p.notated, PooledNotated { bpm_accuracy: 0.5, mean_beat_f: 0.5, mean_downbeat_f: 0.5 });
        // The failed run has no beats to time, nor right beats to pool its downbeats over.
        assert_eq!((p.timing.unwrap().beats, p.mean_downbeat_f_given_beats), (12, Some(1.0)));
        assert_eq!(p.levels, BTreeMap::from([(Level::Same, 1)]));
        // A run that found no tempo counts alike, and is not a failed run.
        let none = Pooled::of([&right(), &row(Score::default())]);
        assert_eq!(none, Pooled { failed: 0, ..p.clone() });
        // No meter: beats but no downbeats, scored zero, not left out.
        let no_meter = row(Score::of(&steady(0.5, 60.0 / 90.0, None), &t, None));
        let p = Pooled::of([&right(), &no_meter]);
        assert_eq!((p.beats_right, p.downbeats_right, p.notated.mean_downbeat_f), (1.0, 0.5, 0.5));
        assert_eq!(p.mean_downbeat_f_given_beats, Some(0.5));
    }

    #[test]
    fn the_report_lists_the_failed_runs() {
        let scenarios = &Set::Dev.scenarios()[..1];
        let failed = ScenarioRow { failure: Some("exit 1".into()), ..row(Score::default()) };
        let build = Build { label: "v9".into(), binary: "v9".into(), binary_sha256: String::new() };
        let report = |rows: Vec<ScenarioRow>| {
            let b = BuildReport {
                build: build.clone(),
                pooled: Pooled::of(&rows),
                by_kind: BTreeMap::new(),
                scenarios: rows,
            };
            markdown(Set::Dev, Set::Dev.frozen_digest(), scenarios, &[b])
        };
        assert!(report(vec![failed]).ends_with("## Failed runs\n\n* v9 on a: exit 1\n"));
        let md = report(vec![row(Score::default())]);
        assert!(md.ends_with("## Failed runs\n\nNone.\n") && md.contains("(the frozen set)"), "{md}");
    }

    #[test]
    fn the_report_pools_by_kind_and_scores_each_scenario() {
        let scenarios = &Set::Dev.scenarios()[..2];
        let t = truth(Meter::FourFour, 120.0, 0.5, 4);
        let right = ScenarioRow {
            scenario: scenarios[0].scenario.name,
            ..row(Score::of(&steady(0.5, 0.5, Some((4, 4))), &t, Some(120.0)))
        };
        let half = ScenarioRow {
            scenario: scenarios[1].scenario.name,
            ..row(Score::of(&steady(0.5, 1.0, Some((2, 4))), &t, None))
        };
        let rows = vec![right, half];
        let build = Build { label: "v9".into(), binary: "v9".into(), binary_sha256: String::new() };
        let b = BuildReport {
            build,
            pooled: Pooled::of(&rows),
            by_kind: BTreeMap::from([("steady", Pooled::of(&rows[..1]))]),
            scenarios: rows,
        };
        let md = markdown(Set::Dev, "0000", scenarios, &[b]);
        assert!(md.contains("2 scenarios, set digest `0000` (NOT the frozen set).\n"), "{md}");
        let rows = [
            "| all | 2 | v9 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 1/2×: 1, 1×: 1 | +0 / 0 | 1.000 | 1.000 | 0.500 \
             | 0.833 | 1.000 |",
            "| steady | 1 | v9 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 1×: 1 | +0 / 0 | 1.000 | 1.000 | 1.000 | 1.000 \
             | 1.000 |",
            "| 44_quarters_060_bass | 60.0 | v9 | 120.0 | 4/4 | yes | 1 | 1.000 | 0.000 | +0 / 0 | 1 | 1.000 | yes | \
             1.000 | 1.000 |",
            "| 44_quarters_072_alto | 72.0 | v9 | 60.0 | 2/4 | yes | 1/2 | 1.000 | 0.000 | +0 / 0 | 1 | 1.000 | no | \
             0.667 | 1.000 |",
        ];
        for row in rows {
            assert!(md.lines().any(|l| l == row), "{row}\n{md}");
        }
    }
}
