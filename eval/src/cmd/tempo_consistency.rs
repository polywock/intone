//! `notebend-eval tempo-consistency`: checks a build's tempo maps on corpus inputs against what
//! must hold whatever the right beats are: under a speed change, and under leading silence.
//! Each variation is checked against the build's detection of the unchanged audio, beats mapped
//! back to its time. Necessary, not sufficient: the tempo-truth sets tell right from wrong.

use super::variation::{ORIGINAL, SPEED, Variation, led, named_lengths, notes_layout, speed_variation};
use crate::accuracy::{TempoConsistency, TempoScores};
use crate::cli::TempoConsistencyArgs;
use crate::run::{self, InputKind, InputRec};
use crate::tempo::{
    self, Alignment, BEAT_TOLERANCE_S, BPM_TOLERANCE, Build, Detected, Level, RIGHT_F, TEMPO_FACTORS, Timing,
    levels_text, score, timing_text, yes_no,
};
use notebend_testkit::wav::{self, Audio};
use notebend_testkit::{fsx, sha256_hex};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::Path;
use std::process::ExitCode;

/// Shift variations (name, silence in s); an error on a repeated name.
fn shift_variations(shifts: &[f64]) -> Result<Vec<(String, f64)>, String> {
    named_lengths("shift", shifts)
}

/// Names of the variations, speed first.
fn variation_names(shifts: &[(String, f64)]) -> Vec<String> {
    std::iter::once(SPEED.to_string()).chain(shifts.iter().map(|(n, _)| n.clone())).collect()
}

/// Variations of `a` with their audio: speed (if the rate has a counterpart), then shifts.
fn variations(a: &Audio, shifts: &[(String, f64)]) -> Vec<(Variation, Audio)> {
    let shifts = shifts.iter().map(|(name, shift_s)| led(a, name, *shift_s, || 0.0));
    speed_variation(a).into_iter().chain(shifts).collect()
}

/// A build's detection of a variation against the original's; the default cannot be compared.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
#[expect(clippy::struct_excessive_bools, reason = "independent serialized measures, one per field")]
struct Check {
    /// Why they cannot be compared: a run's failure, or `tempo lost` / `tempo found`.
    failure: Option<String>,
    /// Average tempo over the tempo it must have (1 when it follows exactly).
    tempo_ratio: Option<f64>,
    /// That ratio within 4 % of 1.
    tempo_kept: bool,
    /// That ratio within 4 % of 1, 2, 3, 1/2 or 1/3.
    tempo_kept_up_to_factor: bool,
    /// The reported tempo within 4 % of the original's reported tempo times the speed.
    reported_bpm_kept: bool,
    /// The same first time signature.
    meter_kept: bool,
    /// F-measure at ±70 ms of the beats, against the original's.
    beat_f: f64,
    /// Those beats against the original's at the level the variation counts them at.
    beats: Option<Alignment>,
    /// The timing of those beats.
    timing: Option<Timing>,
    /// F-measure at ±70 ms of the bar lines against the original's.
    downbeat_f: f64,
}

impl Check {
    /// Check of `varied` (variation `v`) against `original`; `None` when neither has a tempo.
    fn of(original: &Detected, varied: &Detected, v: &Variation, duration_s: f64) -> Option<Check> {
        let failed = |why: &str| Some(Check { failure: Some(why.to_string()), ..Check::default() });
        if let Some(failure) = original.failure.as_ref().or(varied.failure.as_ref()) {
            return failed(failure);
        }
        let (was, is) = match (&original.map, &varied.map) {
            (None, None) => return None,
            (Some(_), None) => return failed("tempo lost"),
            (None, Some(_)) => return failed("tempo found"),
            (Some(was), Some(is)) => (was, is),
        };
        let reference = was.beats(0.0, duration_s);
        let margin = tempo::longest_gap(&reference.beats).max(tempo::longest_gap(&reference.bars));
        let found = is.beats(v.time_of(-margin), v.time_of(duration_s + margin)).map(|t| v.original_time(t));
        let must_be = was.bpm_between(0.0, duration_s) * v.speed;
        let bpm = is.bpm_between(v.time_of(0.0), v.time_of(duration_s));
        let beats = Alignment::of(&reference.beats, &found.beats, &Level::BEATS);
        let reported = original.reported_bpm.zip(varied.reported_bpm);
        Some(Check {
            failure: None,
            tempo_ratio: Some(bpm / must_be),
            tempo_kept: tempo::bpm_matches(bpm, must_be, &TEMPO_FACTORS[..1]),
            tempo_kept_up_to_factor: tempo::bpm_matches(bpm, must_be, &TEMPO_FACTORS),
            reported_bpm_kept: reported
                .is_some_and(|(was, is)| tempo::bpm_matches(is, was * v.speed, &TEMPO_FACTORS[..1])),
            meter_kept: was.first_meter() == is.first_meter(),
            beat_f: tempo::beat_f(&reference.beats, &found.beats),
            timing: beats.as_ref().and_then(|b| Timing::of(&b.offsets_s)),
            beats,
            downbeat_f: tempo::beat_f(&reference.bars, &found.bars),
        })
    }
}

/// One build's detection of one input, and its checks.
#[derive(Serialize)]
struct InputRow {
    input: String,
    /// First word of the input name.
    group: String,
    /// Failure of the detection of the unchanged audio, if any.
    failure: Option<String>,
    /// Its average tempo over the recording, beats per minute.
    bpm: Option<f64>,
    /// The tempo its notes document reports (`context.tempo_bpm`).
    reported_bpm: Option<f64>,
    /// Its first time signature.
    meter: Option<String>,
    /// By variation; `null` when neither has a tempo. Speed is absent without a counterpart rate.
    checks: BTreeMap<String, Option<Check>>,
}

/// Pooled checks of one build under one variation, over the `checked` inputs.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct Pooled {
    /// Inputs with a check: a tempo in either detection, or a failed run.
    checked: usize,
    /// Inputs without a tempo in both detections.
    no_tempo: usize,
    /// Checked inputs whose detections cannot be compared ([`Check::failure`]).
    failed: usize,
    /// Fraction whose tempo follows.
    tempo_kept: f64,
    /// Fraction whose tempo follows up to a factor of 2 or 3.
    tempo_kept_up_to_factor: f64,
    /// Fraction whose reported tempo follows.
    reported_bpm_kept: f64,
    /// Fraction with the same first time signature.
    meter_kept: f64,
    mean_beat_f: f64,
    /// Fraction whose beats follow (beat F from 0.9).
    beats_kept: f64,
    /// Fraction whose beats follow at the level the variation counts them at.
    beats_kept_at_level: f64,
    /// Fraction whose beats moved to the off-beat.
    beats_offbeat: f64,
    /// Variations counting their beats at each level of the original's.
    levels: BTreeMap<Level, usize>,
    /// The timing of every input's beats together.
    timing: Option<Timing>,
    mean_downbeat_f: f64,
}

impl Pooled {
    /// Pooled checks of variation `name` in `rows`.
    fn of<'a>(rows: impl IntoIterator<Item = &'a InputRow>, name: &str) -> Pooled {
        let present: Vec<&Option<Check>> = rows.into_iter().filter_map(|r| r.checks.get(name)).collect();
        let checks: Vec<&Check> = present.iter().filter_map(|c| c.as_ref()).collect();
        let n = checks.len().max(1) as f64;
        let share = |f: fn(&Check) -> bool| checks.iter().filter(|c| f(c)).count() as f64 / n;
        let mean = |f: fn(&Check) -> f64| checks.iter().map(|c| f(c)).sum::<f64>() / n;
        let beats = || checks.iter().filter_map(|c| c.beats.as_ref());
        Pooled {
            checked: checks.len(),
            no_tempo: present.len() - checks.len(),
            failed: checks.iter().filter(|c| c.failure.is_some()).count(),
            tempo_kept: share(|c| c.tempo_kept),
            tempo_kept_up_to_factor: share(|c| c.tempo_kept_up_to_factor),
            reported_bpm_kept: share(|c| c.reported_bpm_kept),
            meter_kept: share(|c| c.meter_kept),
            mean_beat_f: mean(|c| c.beat_f),
            beats_kept: share(|c| c.beat_f >= RIGHT_F),
            beats_kept_at_level: share(|c| c.beats.as_ref().is_some_and(Alignment::is_right)),
            beats_offbeat: share(|c| c.beats.as_ref().is_some_and(Alignment::is_offbeat)),
            levels: Alignment::levels(beats()),
            timing: Timing::pooled(beats()),
            mean_downbeat_f: mean(|c| c.downbeat_f),
        }
    }
}

/// Mean over the shift variations of their [`Pooled`] checks.
#[derive(Clone, Debug, PartialEq, Serialize)]
struct ShiftMean {
    /// Shift variations averaged.
    shifts: usize,
    checked: f64,
    no_tempo: f64,
    tempo_kept: f64,
    tempo_kept_up_to_factor: f64,
    meter_kept: f64,
    mean_beat_f: f64,
    beats_kept: f64,
    mean_downbeat_f: f64,
}

impl ShiftMean {
    fn of<'a>(pooled: impl IntoIterator<Item = &'a Pooled>) -> ShiftMean {
        let pooled: Vec<&Pooled> = pooled.into_iter().collect();
        let mean = |f: fn(&Pooled) -> f64| pooled.iter().map(|p| f(p)).sum::<f64>() / pooled.len().max(1) as f64;
        ShiftMean {
            shifts: pooled.len(),
            checked: mean(|p| p.checked as f64),
            no_tempo: mean(|p| p.no_tempo as f64),
            tempo_kept: mean(|p| p.tempo_kept),
            tempo_kept_up_to_factor: mean(|p| p.tempo_kept_up_to_factor),
            meter_kept: mean(|p| p.meter_kept),
            mean_beat_f: mean(|p| p.mean_beat_f),
            beats_kept: mean(|p| p.beats_kept),
            mean_downbeat_f: mean(|p| p.mean_downbeat_f),
        }
    }
}

/// The group that pools every input.
const ALL: &str = "all";

/// One build's results.
#[derive(Serialize)]
struct BuildReport {
    #[serde(flatten)]
    build: Build,
    /// By variation, then by group ([`InputRow::group`], or `all`).
    pooled: BTreeMap<String, BTreeMap<String, Pooled>>,
    /// By group of inputs: the mean over the shift variations.
    all_shifts: BTreeMap<String, ShiftMean>,
    /// By input.
    inputs: Vec<InputRow>,
}

impl BuildReport {
    /// Report of `inputs` under the variations `names`; those in `shifts` are shifts.
    fn new(build: Build, inputs: Vec<InputRow>, names: &[String], shifts: &[(String, f64)]) -> BuildReport {
        let groups: BTreeSet<&str> = inputs.iter().map(|r| r.group.as_str()).chain([ALL]).collect();
        let of_group = |g: &str, name: &str| Pooled::of(inputs.iter().filter(|r| g == ALL || r.group == g), name);
        let pooled: BTreeMap<String, BTreeMap<String, Pooled>> = names
            .iter()
            .map(|name| (name.clone(), groups.iter().map(|&g| (g.to_string(), of_group(g, name))).collect()))
            .collect();
        let all_shifts = groups
            .iter()
            .map(|&g| (g.to_string(), ShiftMean::of(shifts.iter().map(|(name, _)| &pooled[name][g]))))
            .collect();
        BuildReport { build, pooled, all_shifts, inputs }
    }
}

#[derive(Serialize)]
struct ReportDoc<'a> {
    /// Recorded run whose corpus inputs were checked.
    reference: &'a Path,
    beat_tolerance_s: f64,
    bpm_tolerance: f64,
    /// The F-measure from which beats count as kept.
    right_f: f64,
    builds: &'a [BuildReport],
}

/// Every build's row for `inp`; its audio files are under `out` only while detected.
fn check_input(
    inp: &InputRec,
    builds: &[Build],
    shifts: &[(String, f64)],
    out: &Path,
) -> Result<Vec<InputRow>, String> {
    let audio = run::decode(inp)?;
    let file = |name: &str| out.join("audio").join(format!("{}.{name}.wav", sha256_hex(inp.id.as_bytes())));
    fsx::write(&file(ORIGINAL), wav::encode_f32(&audio))?;
    let variations: Vec<Variation> = variations(&audio, shifts)
        .into_iter()
        .map(|(v, varied)| fsx::write(&file(&v.name), wav::encode_f32(&varied)).map(|()| v))
        .collect::<Result<_, String>>()?;
    let rows = builds.iter().map(|b| {
        let detect =
            |name: &str| Detected::by(&b.binary, &file(name), &notes_layout(out, &b.label, name).notes(&inp.id));
        let original = detect(ORIGINAL)?;
        let checks = variations
            .iter()
            .map(|v| Ok((v.name.clone(), Check::of(&original, &detect(&v.name)?, v, audio.duration_s()))))
            .collect::<Result<_, String>>()?;
        Ok(InputRow {
            input: inp.id.clone(),
            group: inp.name().split('-').next().unwrap_or_default().to_string(),
            bpm: original.map.as_ref().map(|m| m.bpm_between(0.0, audio.duration_s())),
            reported_bpm: original.reported_bpm,
            meter: original.map.as_ref().and_then(tempo::TempoMap::first_meter),
            failure: original.failure,
            checks,
        })
    });
    let rows = rows.collect::<Result<Vec<_>, String>>();
    for name in std::iter::once(ORIGINAL).chain(variations.iter().map(|v| v.name.as_str())) {
        let _ = std::fs::remove_file(file(name));
    }
    rows
}

/// Every build's report on `inputs` under speed and `shifts`, files under `out`.
fn measure(
    builds: Vec<Build>,
    inputs: &[InputRec],
    shifts: &[(String, f64)],
    out: &Path,
    jobs: usize,
) -> Result<Vec<BuildReport>, String> {
    let names = variation_names(shifts);
    fsx::create_dir_all(&out.join("audio"))?;
    for b in &builds {
        for name in std::iter::once(ORIGINAL).chain(names.iter().map(String::as_str)) {
            let notes = notes_layout(out, &b.label, name).notes("");
            fsx::create_dir_all(notes.parent().expect("notes live in a directory"))?;
        }
    }
    let per_input: Vec<Vec<InputRow>> = run::par_map(inputs, jobs, |inp| check_input(inp, &builds, shifts, out))
        .into_iter()
        .collect::<Result<_, _>>()?;
    let mut per_build: Vec<Vec<InputRow>> = builds.iter().map(|_| Vec::new()).collect();
    for rows in per_input {
        for (of_build, row) in per_build.iter_mut().zip(rows) {
            of_build.push(row);
        }
    }
    Ok(builds
        .into_iter()
        .zip(per_build)
        .map(|(build, inputs)| BuildReport::new(build, inputs, &names, shifts))
        .collect())
}

impl Pooled {
    /// The scores [`crate::accuracy`] gives.
    fn public(&self) -> TempoScores {
        TempoScores {
            checked: self.checked,
            no_tempo: self.no_tempo,
            failed: self.failed,
            tempo_kept: self.tempo_kept,
            tempo_kept_up_to_factor: self.tempo_kept_up_to_factor,
            mean_beat_f: self.mean_beat_f,
            beats_kept: self.beats_kept,
        }
    }
}

/// `build` on `inputs` under a speed change and `shifts` ([`crate::accuracy::tempo_consistency`]).
pub(crate) fn scores(
    build: Build,
    inputs: &[InputRec],
    shifts: &[f64],
    out: &Path,
    jobs: usize,
) -> Result<TempoConsistency, String> {
    let shifts = shift_variations(shifts)?;
    let report = measure(vec![build], inputs, &shifts, out, jobs)?.remove(0);
    let all = |name: &str| report.pooled.get(name).map(|g| g[ALL].public());
    Ok(TempoConsistency {
        // Speed is pooled over the inputs that have it.
        speed: all(SPEED).filter(|p| p.checked + p.no_tempo > 0),
        shifts: shifts.iter().map(|(name, _)| (name.clone(), all(name).unwrap_or_default())).collect(),
    })
}

/// `tempo-consistency`: checks every `--bin` on the corpus inputs of the recorded run.
pub(crate) fn run(args: &TempoConsistencyArgs) -> Result<ExitCode, String> {
    let TempoConsistencyArgs { bin, reference, out, only, shifts, jobs } = args;
    let shifts = shift_variations(shifts)?;
    let names = variation_names(&shifts);
    let refr = super::selected(run::RunRecord::read(reference)?, only)?;
    let mut inputs = super::reference_inputs(&refr)?;
    inputs.retain(|i| i.kind == InputKind::Corpus);
    if inputs.is_empty() {
        return Err(format!("{}: no corpus inputs selected", reference.display()));
    }
    let reports = measure(Build::all(bin)?, &inputs, &shifts, out, jobs.get())?;
    for (b, name) in reports.iter().flat_map(|b| names.iter().map(move |name| (b, name))) {
        let p = &b.pooled[name][ALL];
        eprintln!(
            "eval: tempo-consistency: {}: {name}: {} inputs with a tempo: tempo kept {} (up to a factor {}), beat F \
             {}, beats kept {}",
            b.build.label,
            p.checked,
            score(p.tempo_kept),
            score(p.tempo_kept_up_to_factor),
            score(p.mean_beat_f),
            score(p.beats_kept)
        );
    }
    for b in &reports {
        let m = &b.all_shifts[ALL];
        eprintln!(
            "eval: tempo-consistency: {}: all {} shifts: {:.1} inputs with a tempo, {:.1} without: tempo kept {} (up \
             to a factor {}), beat F {}, beats kept {}",
            b.build.label,
            m.shifts,
            m.checked,
            m.no_tempo,
            score(m.tempo_kept),
            score(m.tempo_kept_up_to_factor),
            score(m.mean_beat_f),
            score(m.beats_kept)
        );
    }
    fsx::write(&out.join("report.md"), markdown(reference, &names, &reports))?;
    let doc = ReportDoc {
        reference,
        beat_tolerance_s: BEAT_TOLERANCE_S,
        bpm_tolerance: BPM_TOLERANCE,
        right_f: RIGHT_F,
        builds: &reports,
    };
    fsx::write_json(&out.join("report.json"), &doc)?;
    eprintln!("eval: tempo-consistency: {}", out.join("report.md").display());
    Ok(ExitCode::SUCCESS)
}

/// `report.md`: pooled checks of every build, their mean over shifts, then each input's, by variation.
fn markdown(reference: &Path, names: &[String], builds: &[BuildReport]) -> String {
    let mut s = String::from("# Tempo consistency on the corpus\n\n");
    let _ = writeln!(
        s,
        "{} corpus inputs of `{}`. Each build is checked against its own detection of the unchanged audio.\n\n\
         * **speed**: the same samples at another rate (44.1 kHz as 48 kHz, 48 kHz as 44.1 kHz): the tempo must \
         change by that ratio and the beats with it. **shift**: silence first: the tempo must stay and the beats \
         move by the silence.\n\
         * **tempo kept**: the map's average tempo within {tol:.0} % of what it must be; **×2/×3**: or of 2, 3, \
         1/2 or 1/3 times that. **reported BPM kept**: the same for the tempo the notes document reports, that of \
         the map's first quarter.\n\
         * **beat F**: F-measure at ±{ms:.0} ms of the beats, mapped back, against the original's; **beats kept**: \
         from {RIGHT_F}. **at level**: the same at the level the variation counts its beats at (**level**: its \
         beats per beat of the original; a beat matches within a quarter of the level's beat where that is less \
         than {ms:.0} ms). **off-beat**: its beats lie between the original's.\n\
         * **offset ms**: the median of beat minus the original's beat / the 95th percentile of its size, over the \
         beats within a quarter of a beat.\n\
         * **downbeat F**: the F-measure of the bar lines. **meter kept**: the same first time signature.\n\
         * **all shifts**: the mean of those over the shift variations.\n\n\
         An input without a tempo in both detections has nothing to check (**no tempo**): a build with more of \
         them is checked on less, not better. A check that **failed** (a run failed, or only one detection has a \
         tempo) counts as zero in every score.\n",
        builds.first().map_or(0, |b| b.inputs.len()),
        reference.display(),
        tol = BPM_TOLERANCE * 100.0,
        ms = BEAT_TOLERANCE_S * 1000.0,
    );
    let groups: BTreeSet<&str> = builds.iter().flat_map(|b| b.inputs.iter().map(|r| r.group.as_str())).collect();
    let groups: Vec<&str> = std::iter::once(ALL).chain(groups).collect();
    write_pooled(&mut s, names, &groups, builds);
    write_all_shifts(&mut s, &groups, builds);
    for name in names {
        write_inputs(&mut s, name, builds);
    }
    s
}

/// Every build's pooled checks, by variation then group (`all` first).
fn write_pooled(s: &mut String, names: &[String], groups: &[&str], builds: &[BuildReport]) {
    s.push_str(
        "## Pooled\n\nBy group of inputs: the first word of their names.\n\n| variation | group | build | checked | \
         no tempo | failed | tempo kept | ×2/×3 | reported BPM kept | meter kept | beat F | beats kept | at level | \
         off-beat | levels | offset ms | downbeat F |\n",
    );
    s.push_str("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for name in names {
        for group in groups {
            for b in builds {
                let p = &b.pooled[name][*group];
                let _ = writeln!(
                    s,
                    "| {name} | {group} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                    b.build.label,
                    p.checked,
                    p.no_tempo,
                    p.failed,
                    score(p.tempo_kept),
                    score(p.tempo_kept_up_to_factor),
                    score(p.reported_bpm_kept),
                    score(p.meter_kept),
                    score(p.mean_beat_f),
                    score(p.beats_kept),
                    score(p.beats_kept_at_level),
                    score(p.beats_offbeat),
                    levels_text(&p.levels),
                    timing_text(p.timing),
                    score(p.mean_downbeat_f)
                );
            }
        }
    }
}

/// Every build's mean over the shift variations, by group (`all` first).
fn write_all_shifts(s: &mut String, groups: &[&str], builds: &[BuildReport]) {
    s.push_str(
        "\n## All shifts\n\nThe mean over the shift variations of their pooled checks.\n\n| group | build | shifts | \
         checked | no tempo | tempo kept | ×2/×3 | meter kept | beat F | beats kept | downbeat F |\n\
         |---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for group in groups {
        for b in builds {
            let m = &b.all_shifts[*group];
            let _ = writeln!(
                s,
                "| {group} | {} | {} | {:.1} | {:.1} | {} | {} | {} | {} | {} | {} |",
                b.build.label,
                m.shifts,
                m.checked,
                m.no_tempo,
                score(m.tempo_kept),
                score(m.tempo_kept_up_to_factor),
                score(m.meter_kept),
                score(m.mean_beat_f),
                score(m.beats_kept),
                score(m.mean_downbeat_f)
            );
        }
    }
}

/// Every build's check of each input under variation `name`.
fn write_inputs(s: &mut String, name: &str, builds: &[BuildReport]) {
    let _ = write!(
        s,
        "\n## {name}\n\n| input | build | BPM | meter | tempo ratio | tempo kept | ×2/×3 | reported BPM kept | \
         meter kept | beat F | level | F at level | off-beat F | offset ms | downbeat F |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    );
    for i in 0..builds.first().map_or(0, |b| b.inputs.len()) {
        for b in builds {
            let _ = writeln!(s, "{}", input_row(&b.inputs[i], &b.build.label, name));
        }
    }
}

/// The row of build `label`'s detection `r` under variation `name`.
fn input_row(r: &InputRow, label: &str, name: &str) -> String {
    let bpm = r.bpm.map_or("-".into(), |x| format!("{x:.1}"));
    let start = format!("| {} | {label} | {bpm} | {} |", r.input, r.meter.as_deref().unwrap_or("-"));
    match r.checks.get(name) {
        None => format!("{start} no such rate | | | | | | | | | | |"),
        Some(None) => format!("{start} no tempo | | | | | | | | | | |"),
        Some(Some(Check { failure: Some(failure), .. })) => {
            format!("{start} {failure} | no | no | no | no | 0.000 | - | 0.000 | 0.000 | - | 0.000 |")
        }
        Some(Some(c)) => format!(
            "{start} {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c.tempo_ratio.map_or("-".into(), |x| format!("{x:.4}")),
            yes_no(c.tempo_kept),
            yes_no(c.tempo_kept_up_to_factor),
            yes_no(c.reported_bpm_kept),
            yes_no(c.meter_kept),
            score(c.beat_f),
            c.beats.as_ref().map_or("-", |a| a.level.name()),
            score(c.beats.as_ref().map_or(0.0, |a| a.f)),
            score(c.beats.as_ref().map_or(0.0, |a| a.offbeat_f)),
            timing_text(c.timing),
            score(c.downbeat_f)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tempo::TempoMap;

    /// Detection with a quarter every `quarter_s` from `t0`, in 4/4.
    fn steady(t0: f64, quarter_s: f64) -> Detected {
        let map = TempoMap { anchors: vec![(0.0, t0), (8.0, t0 + 8.0 * quarter_s)], meter: vec![(0.0, 4, 4)] };
        Detected { failure: None, map: Some(map), reported_bpm: Some(60.0 / quarter_s) }
    }

    const FASTER_SPEED: f64 = 160.0 / 147.0;

    fn faster() -> Variation {
        Variation { name: SPEED.into(), speed: FASTER_SPEED, shift_s: 0.0 }
    }

    fn shifted() -> Variation {
        Variation { name: "shift-0.25s".into(), speed: 1.0, shift_s: 0.25 }
    }

    /// The default shifts: 0.25 s and 1 s.
    fn default_shifts() -> Vec<(String, f64)> {
        shift_variations(&[0.25, 1.0]).unwrap()
    }

    #[test]
    fn shifts_are_named_by_their_silence_once_each() {
        let shifts = shift_variations(&[0.07, 0.25, 1.0, 1.37]).unwrap();
        let names: Vec<&str> = shifts.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["shift-0.07s", "shift-0.25s", "shift-1s", "shift-1.37s"]);
        assert_eq!(variation_names(&shifts[..2]), ["speed", "shift-0.07s", "shift-0.25s"]);
        assert!(shift_variations(&[0.5, 0.25, 0.5]).is_err());
        assert_eq!(shift_variations(&[]).unwrap(), []);
    }

    /// Check of `varied` against 120 BPM from 0.5 s, over 20 s.
    fn check(varied: &Detected, v: &Variation) -> Check {
        Check::of(&steady(0.5, 0.5), varied, v, 20.0).expect("a check")
    }

    /// Level, F-measure and off-beat F-measure of a check's alignment.
    fn aligned(c: &Check) -> (Level, f64, f64) {
        let a = c.beats.as_ref().expect("an alignment");
        (a.level, a.f, a.offbeat_f)
    }

    #[test]
    fn rates_are_swapped_between_the_44100_and_48000_families() {
        use super::super::variation::respeeded_rate;
        let rates = [44100, 48000, 22050, 96000, 32000, 16000, 88200, 11025, 12345];
        assert_eq!(
            rates.map(respeeded_rate),
            [
                Some(48000),
                Some(44100),
                Some(24000),
                Some(88200),
                Some(29400),
                Some(14700),
                Some(96000),
                Some(12000),
                None
            ]
        );
    }

    #[test]
    fn variations_keep_the_samples() {
        let a = Audio { sr: 44100, channels: 2, data: (0..2000).map(|k| k as f32 / 2000.0).collect() };
        let all = variations(&a, &default_shifts());
        assert_eq!(all.iter().map(|(v, _)| v.name.clone()).collect::<Vec<_>>(), variation_names(&default_shifts()));
        let (speed, faster) = &all[0];
        assert_eq!((faster.sr, faster.channels, &faster.data), (48000, 2, &a.data));
        assert!((speed.speed - 1.0884).abs() < 1e-4 && speed.shift_s == 0.0);
        assert!((speed.original_time(speed.time_of(3.0)) - 3.0).abs() < 1e-12 && speed.time_of(3.0) < 3.0);
        let (shift, shifted) = &all[1];
        assert_eq!((shift.speed, shift.shift_s, shift.time_of(1.0), shift.original_time(1.25)), (1.0, 0.25, 1.25, 1.0));
        assert_eq!((shifted.sr, shifted.frames()), (44100, a.frames() + 11025));
        assert!(shifted.data[..22050].iter().all(|&x| x == 0.0) && shifted.data[22050..] == a.data);
        // Shifts are whole samples; a rate with no counterpart has no speed variation.
        let odd = variations(&Audio { sr: 12345, channels: 1, data: vec![0.5; 10] }, &default_shifts());
        assert_eq!(odd.iter().map(|(v, _)| v.name.as_str()).collect::<Vec<_>>(), ["shift-0.25s", "shift-1s"]);
        assert_eq!((odd[0].0.shift_s, odd[0].1.frames()), (3086.0 / 12345.0, 3096));
    }

    #[test]
    fn a_map_that_follows_the_speed_keeps_tempo_and_beats() {
        let c = check(&steady(0.5 / FASTER_SPEED, 0.5 / FASTER_SPEED), &faster());
        assert!((c.tempo_ratio.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(
            (c.tempo_kept, c.tempo_kept_up_to_factor, c.reported_bpm_kept, c.meter_kept, c.beat_f, c.downbeat_f),
            (true, true, true, true, 1.0, 1.0)
        );
        assert_eq!(aligned(&c), (Level::Same, 1.0, 0.0));
        let t = c.timing.unwrap();
        assert!(t.beats == 41 && t.median_ms.abs() < 1e-9 && t.p95_ms < 1e-9, "{t:?}");
    }

    #[test]
    fn a_map_that_ignores_the_speed_loses_both() {
        // The same map for audio 8.84 % faster: 8.13 % too slow, the beats drifting off.
        let c = check(&steady(0.5, 0.5), &faster());
        assert!((c.tempo_ratio.unwrap() - 147.0 / 160.0).abs() < 1e-12);
        assert_eq!((c.tempo_kept, c.tempo_kept_up_to_factor, c.reported_bpm_kept), (false, false, false));
        assert!(c.beat_f < 0.5 && c.downbeat_f < 0.5, "{c:?}");
        // Right tempo at first, then the old one: the reported tempo is still right.
        let mut drifting = steady(0.5 / FASTER_SPEED, 0.5 / FASTER_SPEED);
        drifting.map.as_mut().unwrap().anchors = vec![(0.0, 0.5), (1.0, 0.5 + 0.5 / FASTER_SPEED), (41.0, 20.5)];
        let c = check(&drifting, &faster());
        assert_eq!((c.tempo_kept, c.reported_bpm_kept), (false, true));
        // Without a reported tempo there is none to keep.
        let silent = Detected { reported_bpm: None, ..steady(0.5 / FASTER_SPEED, 0.5 / FASTER_SPEED) };
        assert!(!check(&silent, &faster()).reported_bpm_kept);
    }

    #[test]
    fn a_change_of_level_keeps_the_tempo_up_to_a_factor() {
        // Half the tempo on the original's beats: bars of twice the length.
        let c = check(&steady(0.5 / FASTER_SPEED, 1.0 / FASTER_SPEED), &faster());
        assert!((c.tempo_ratio.unwrap() - 0.5).abs() < 1e-12);
        assert_eq!((c.tempo_kept, c.tempo_kept_up_to_factor, c.meter_kept), (false, true, true));
        // 20 of the 41 beats and 5 of the 10 bar lines match.
        assert!((c.beat_f - 40.0 / 61.0).abs() < 1e-9 && (c.downbeat_f - 2.0 / 3.0).abs() < 1e-9, "{c:?}");
        assert_eq!(aligned(&c), (Level::Half, 1.0, 0.0));
        // Another meter, same beats.
        let mut waltz = steady(0.5 / FASTER_SPEED, 0.5 / FASTER_SPEED);
        waltz.map.as_mut().unwrap().meter = vec![(0.0, 3, 4)];
        let c = check(&waltz, &faster());
        assert_eq!((c.tempo_kept, c.meter_kept, c.beat_f), (true, false, 1.0));
        assert!(c.downbeat_f < 0.5);
    }

    #[test]
    fn beats_must_move_with_the_silence() {
        let c = check(&steady(0.75, 0.5), &shifted());
        assert_eq!((c.tempo_ratio, c.tempo_kept, c.beat_f, c.downbeat_f), (Some(1.0), true, 1.0, 1.0));
        assert!(c.reported_bpm_kept);
        assert_eq!(c.timing.unwrap().median_ms, 0.0);
        // Beats that stay put are half a beat off at 120 BPM: on the off-beat.
        let c = check(&steady(0.5, 0.5), &shifted());
        assert_eq!((c.tempo_kept, c.beat_f, c.downbeat_f, c.timing), (true, 0.0, 0.0, None));
        assert_eq!(aligned(&c), (Level::Same, 0.0, 1.0));
        // Beats 60 ms too little still match; the offset shows it.
        let c = check(&steady(0.69, 0.5), &shifted());
        assert_eq!(c.beat_f, 1.0);
        assert!((c.timing.unwrap().median_ms + 60.0).abs() < 1e-6);
    }

    #[test]
    fn detections_that_cannot_be_compared_count_as_zero() {
        let none = Detected::default();
        let failed = Detected { failure: Some("exit 1".into()), ..Detected::default() };
        assert_eq!(Check::of(&none, &none, &shifted(), 20.0), None);
        let failure = |a: &Detected, b: &Detected| Check::of(a, b, &shifted(), 20.0).unwrap().failure.unwrap();
        assert_eq!(failure(&steady(0.5, 0.5), &none), "tempo lost");
        assert_eq!(failure(&none, &steady(0.5, 0.5)), "tempo found");
        assert_eq!(failure(&steady(0.5, 0.5), &failed), "exit 1");
        assert_eq!(failure(&failed, &none), "exit 1");
        assert_eq!(
            Check::of(&failed, &none, &shifted(), 20.0),
            Some(Check { failure: Some("exit 1".into()), ..Check::default() })
        );

        let row = |group: &str, check: Option<Option<Check>>| InputRow {
            input: "corpus.a".into(),
            group: group.into(),
            failure: None,
            bpm: None,
            reported_bpm: None,
            meter: None,
            checks: check.map(|c| ("shift-0.25s".to_string(), c)).into_iter().collect(),
        };
        let rows = [
            row("music", Some(Some(check(&steady(0.75, 0.5), &shifted())))),
            row("tts", Some(Check::of(&steady(0.5, 0.5), &none, &shifted(), 20.0))),
            row("tts", Some(None)),
            row("tts", None),
        ];
        let p = Pooled::of(&rows, "shift-0.25s");
        assert_eq!((p.checked, p.no_tempo, p.failed), (2, 1, 1));
        assert_eq!((p.tempo_kept, p.tempo_kept_up_to_factor, p.reported_bpm_kept, p.meter_kept), (0.5, 0.5, 0.5, 0.5));
        assert_eq!(
            (p.mean_beat_f, p.beats_kept, p.beats_kept_at_level, p.beats_offbeat, p.mean_downbeat_f),
            (0.5, 0.5, 0.5, 0.0, 0.5)
        );
        assert_eq!((p.levels.clone(), p.timing.unwrap().beats), (BTreeMap::from([(Level::Same, 1)]), 41));
        let empty = Pooled::of(&rows, SPEED);
        assert_eq!((empty.checked, empty.no_tempo, empty.tempo_kept, empty.timing), (0, 0, 0.0, None));

        let build = Build { label: "v9".into(), binary: "v9".into(), binary_sha256: String::new() };
        let shifts = default_shifts();
        let names = variation_names(&shifts);
        let report = BuildReport::new(build, rows.into(), &names, &shifts);
        let by_group = &report.pooled["shift-0.25s"];
        assert_eq!(by_group.keys().collect::<Vec<_>>(), ["all", "music", "tts"]);
        assert_eq!((&by_group["all"], by_group["music"].tempo_kept, by_group["tts"].tempo_kept), (&p, 1.0, 0.0));
        // The second shift has no checks: the mean still counts both variations.
        let all = &report.all_shifts["all"];
        assert_eq!((all.shifts, all.checked, all.no_tempo, all.tempo_kept, all.beats_kept), (2, 1.0, 0.5, 0.25, 0.25));
        assert_eq!(
            (all.tempo_kept_up_to_factor, all.meter_kept, all.mean_beat_f, all.mean_downbeat_f),
            (0.25, 0.25, 0.25, 0.25)
        );
        assert_eq!((report.all_shifts["music"].tempo_kept, report.all_shifts["tts"].tempo_kept), (0.5, 0.0));
        let md = markdown(Path::new("ref"), &names, &[report]);
        assert!(md.contains("| all | v9 | 2 | 1.0 | 0.5 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 |"), "{md}");
        assert!(md.contains("| music | v9 | 2 | 0.5 | 0.0 | 0.500 |"), "{md}");
        assert!(md.contains("| shift-0.25s | all | v9 | 2 | 1 | 1 | 0.500 |"), "{md}");
        assert!(
            md.contains("| shift-0.25s | tts | v9 | 1 | 1 | 1 | 0.000 |") && md.contains("| speed | music | v9 | 0 |")
        );
        assert!(md.contains("| corpus.a | v9 | - | - | tempo lost | no |") && md.contains("| - | - | no tempo |"));
        assert!(md.contains("| corpus.a | v9 | - | - | no such rate |"));
    }
}
