//! The `notebend-eval` command line: its arguments, and the dispatch to the commands ([`crate::cmd`]).

use crate::{cmd, golden, noise_floor, run, thresholds, workspace};
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::process::ExitCode;

/// Evaluation harness for Notebend builds.
#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the reference build over every input and the render matrix, and keep its outputs.
    Reference(ReferenceArgs),
    /// Run a candidate on the reference's inputs and compare every metric with the thresholds.
    Compare(CompareArgs),
    /// Score a binary's detection against the synthetic ground truth (and the reference's, when given).
    Truth(TruthArgs),
    /// Write the golden data of the test inputs (`testdata/golden/`) from a reference build: its
    /// results on the `cases.*` inputs (run now, or from a recorded run), measured, and the
    /// `cases.json` render cases rendered by it.
    Golden(GoldenArgs),
    /// Compare a candidate with the golden data, as the golden tests do.
    GoldenCompare(GoldenCompareArgs),
    /// Measure the reference's own noise floor: run it on imperceptibly perturbed copies of every
    /// input and compare each run with its recorded outputs.
    NoiseFloor(NoiseFloorArgs),
    /// Score the tempo maps of one or more binaries against a synthetic tempo-truth set.
    TempoTruth(TempoTruthArgs),
    /// Check the tempo maps of one or more binaries on the corpus inputs of a recorded run, without
    /// annotations: the tempo and the beats must follow the audio when it is played faster or
    /// slower (the same samples at another rate) and when silence is put before it.
    TempoConsistency(TempoConsistencyArgs),
    /// Check the notes of one or more binaries on the corpus inputs of a recorded run, without
    /// annotations: they must follow the audio when it is played faster or slower, when silence or
    /// faint noise is put before it, and when its start is cut off.
    NotesConsistency(NotesConsistencyArgs),
    /// Score the notes of one or more binaries, and with `--baselines` the published systems'
    /// transcriptions, against hand-annotated notes of real singing (mir_eval's note measures and
    /// Molina et al.'s error categories). Each later `--bin` is compared with the first, recording
    /// by recording.
    SingingTruth(SingingTruthArgs),
    /// Score the note onsets of one or more binaries against timed speech (an onset-truth file:
    /// `corpus/onset_truth.json`, or the subset committed with the tests). Each later `--bin` is
    /// compared with the first, truth by truth.
    OnsetTruth(OnsetTruthArgs),
}

// How many commands run at once (a subcommand's help is the doc comment of its `Cmd` variant, so
// the argument structs have none).
#[derive(Args)]
pub(crate) struct Jobs {
    /// Parallel jobs [default: half the cores].
    #[arg(long)]
    jobs: Option<usize>,
}

impl Jobs {
    /// The number of jobs: as given, or half the cores.
    pub(crate) fn get(&self) -> usize {
        self.jobs.unwrap_or_else(run::available_jobs)
    }
}

// Which inputs to use.
#[derive(Args, Clone)]
pub(crate) struct Selection {
    /// The corpus directory (with `manifest.json`).
    #[arg(long, default_value_os_t = workspace().join("corpus"))]
    pub(crate) corpus: PathBuf,
    /// Leave out the corpus clips.
    #[arg(long)]
    pub(crate) no_corpus: bool,
    /// Leave out the inputs of `testdata/cases/cases.json`.
    #[arg(long)]
    pub(crate) no_cases: bool,
    /// Leave out the synthetic scenarios.
    #[arg(long)]
    pub(crate) no_synth: bool,
    /// Only inputs whose id contains this text (repeatable), e.g. `synth.` or `corpus.music`.
    #[arg(long)]
    pub(crate) only: Vec<String>,
}

// The arguments of `reference`.
#[derive(Args)]
pub(crate) struct ReferenceArgs {
    /// The reference binary (e.g. `.reference/intone-v1`).
    #[arg(long)]
    pub(crate) bin: PathBuf,
    /// Output directory.
    #[arg(long)]
    pub(crate) out: PathBuf,
    #[command(flatten)]
    pub(crate) select: Selection,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `compare`.
#[derive(Args)]
pub(crate) struct CompareArgs {
    /// A directory written by `reference`.
    #[arg(long)]
    pub(crate) reference: PathBuf,
    /// The candidate binary.
    #[arg(long)]
    pub(crate) candidate_bin: PathBuf,
    /// Output directory: report.json, report.md and the candidate's run in `candidate/`.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// The thresholds file.
    #[arg(long, default_value_os_t = thresholds::default_path())]
    pub(crate) thresholds: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
    /// Keep the candidate's renders and its detection cache. By default each render is deleted
    /// as soon as it has been measured, so a run never holds a second full set of renders.
    #[arg(long)]
    pub(crate) keep_wavs: bool,
    /// Only the reference's inputs whose id contains this text (repeatable).
    #[arg(long)]
    pub(crate) only: Vec<String>,
    /// The reference's noise floor (`noise-floor`'s summary) for the two-tier verdict.
    #[arg(long, default_value_os_t = noise_floor::default_summary_path())]
    pub(crate) noise_floor: PathBuf,
    /// Hold every check to its absolute limit (no noise floor).
    #[arg(long)]
    pub(crate) strict: bool,
}

// The arguments of `truth`.
#[derive(Args)]
pub(crate) struct TruthArgs {
    /// The binary to score.
    #[arg(long)]
    pub(crate) bin: PathBuf,
    /// Output directory: truth.json, truth.md and the run.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// A directory written by `reference`: score its detection too, and hold the binary to it.
    #[arg(long)]
    pub(crate) reference: Option<PathBuf>,
    /// The thresholds file.
    #[arg(long, default_value_os_t = thresholds::default_path())]
    pub(crate) thresholds: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `golden`.
#[derive(Args)]
pub(crate) struct GoldenArgs {
    /// The reference binary [default: the one `--reference`'s run.json names, else
    /// `.reference/intone-v1`]. Without `--reference` it is run on the test inputs.
    #[arg(long)]
    pub(crate) bin: Option<PathBuf>,
    /// A recorded reference run (written by `reference` with the `cases.*` inputs) to take the
    /// detections and renders from, instead of running the binary.
    #[arg(long)]
    pub(crate) reference: Option<PathBuf>,
    /// Output directory.
    #[arg(long, default_value_os_t = golden::default_dir())]
    pub(crate) out: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `golden-compare`.
#[derive(Args)]
pub(crate) struct GoldenCompareArgs {
    /// The candidate binary.
    #[arg(long)]
    pub(crate) candidate_bin: PathBuf,
    /// Output directory: report.json, report.md and the candidate's run.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// The golden data.
    #[arg(long, default_value_os_t = golden::default_dir())]
    pub(crate) golden: PathBuf,
    /// Hold every check to its absolute limit (no noise floor).
    #[arg(long)]
    pub(crate) strict: bool,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `noise-floor`.
#[derive(Args)]
pub(crate) struct NoiseFloorArgs {
    /// The reference binary (the one that wrote `--reference`).
    #[arg(long)]
    pub(crate) bin: PathBuf,
    /// A directory written by `reference`; `noise_floor.json` is written into it.
    #[arg(long)]
    pub(crate) reference: PathBuf,
    /// Output directory: each perturbation's reports.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Dither seeds (the last `--holdout` of them test the calibration instead of defining it).
    #[arg(long, default_value_t = 9)]
    pub(crate) seeds: usize,
    /// Seeds held out from the calibration.
    #[arg(long, default_value_t = 2)]
    pub(crate) holdout: usize,
    /// Dither level, dBFS RMS.
    #[arg(long, default_value_t = -100.0, allow_hyphen_values = true)]
    pub(crate) rms_dbfs: f64,
    /// Leave out the control (no change), gain (+0.001 dB) and pad (1 sample) runs.
    #[arg(long)]
    pub(crate) no_extras: bool,
    /// Where to write the committed summary.
    #[arg(long, default_value_os_t = noise_floor::default_summary_path())]
    pub(crate) summary: PathBuf,
    /// Where to write the full record [default: `<reference>/noise_floor.json`].
    #[arg(long)]
    pub(crate) record: Option<PathBuf>,
    /// The thresholds file.
    #[arg(long, default_value_os_t = thresholds::default_path())]
    pub(crate) thresholds: PathBuf,
    /// Only the reference's inputs whose id contains this text (repeatable).
    #[arg(long)]
    pub(crate) only: Vec<String>,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

/// A tempo-truth set.
#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum TempoSet {
    /// The set trackers are developed on.
    Dev,
    /// The set trackers are judged on, and never tuned on.
    Holdout,
}

impl From<TempoSet> for notebend_testkit::tempo_truth::Set {
    fn from(set: TempoSet) -> Self {
        match set {
            TempoSet::Dev => Self::Dev,
            TempoSet::Holdout => Self::Holdout,
        }
    }
}

// The arguments of `tempo-truth`.
#[derive(Args)]
pub(crate) struct TempoTruthArgs {
    /// A binary to score (repeatable).
    #[arg(long, required = true)]
    pub(crate) bin: Vec<PathBuf>,
    /// The set to score on.
    #[arg(long, value_enum, default_value_t = TempoSet::Dev)]
    pub(crate) set: TempoSet,
    /// Output directory: report.md, report.json, the scenarios' audio and each binary's notes.
    #[arg(long)]
    pub(crate) out: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `tempo-consistency`.
#[derive(Args)]
pub(crate) struct TempoConsistencyArgs {
    /// A binary to check (repeatable).
    #[arg(long, required = true)]
    pub(crate) bin: Vec<PathBuf>,
    /// A directory written by `reference`: its corpus inputs are the ones checked.
    #[arg(long)]
    pub(crate) reference: PathBuf,
    /// Output directory: report.md, report.json and each binary's notes.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Only the inputs whose id contains this text (repeatable).
    #[arg(long)]
    pub(crate) only: Vec<String>,
    /// The silences to put before the audio, seconds, each its own variation (`shift-<s>s`).
    #[arg(long, value_delimiter = ',', default_value = "0.25,1", value_parser = cmd::variation::parse_seconds)]
    pub(crate) shifts: Vec<f64>,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

/// The lengths `notes-consistency` puts before the audio or cuts off by default, seconds: off every
/// analysis grid.
const NOTES_CONSISTENCY_LENGTHS: &str = "0.07,0.13,0.31,0.53,0.89,1.37";

// The arguments of `notes-consistency`.
#[derive(Args)]
pub(crate) struct NotesConsistencyArgs {
    /// A binary to check (repeatable).
    #[arg(long, required = true)]
    pub(crate) bin: Vec<PathBuf>,
    /// A directory written by `reference`: its corpus inputs are the ones checked.
    #[arg(long)]
    pub(crate) reference: PathBuf,
    /// Output directory: report.md, report.json and each binary's notes.
    #[arg(long)]
    pub(crate) out: PathBuf,
    /// Only the inputs whose id contains this text (repeatable).
    #[arg(long)]
    pub(crate) only: Vec<String>,
    /// The digital silences to put before the audio, seconds, each its own variation (`shift-<s>s`).
    #[arg(long, value_delimiter = ',', default_value = NOTES_CONSISTENCY_LENGTHS, value_parser = cmd::variation::parse_seconds)]
    pub(crate) shifts: Vec<f64>,
    /// The leads of −100 dBFS dither to put before the audio, seconds (`noise-lead-<s>s`).
    #[arg(long, value_delimiter = ',', default_value = NOTES_CONSISTENCY_LENGTHS, value_parser = cmd::variation::parse_seconds)]
    pub(crate) noise_leads: Vec<f64>,
    /// The lengths to cut off the start of the audio, seconds (`trim-<s>s`).
    #[arg(long, value_delimiter = ',', default_value = NOTES_CONSISTENCY_LENGTHS, value_parser = cmd::variation::parse_seconds)]
    pub(crate) trims: Vec<f64>,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `singing-truth`.
#[derive(Args)]
pub(crate) struct SingingTruthArgs {
    /// A binary to score (repeatable); each later one is compared with the first.
    #[arg(long)]
    pub(crate) bin: Vec<PathBuf>,
    /// Score the published systems' transcriptions that come with the set too.
    #[arg(long)]
    pub(crate) baselines: bool,
    /// The dataset.
    #[arg(long, value_enum, default_value_t = cmd::singing_truth::SingingSet::Molina)]
    pub(crate) set: cmd::singing_truth::SingingSet,
    /// The dataset's directory [default: the set's directory under `corpus/audio/singing-truth/`].
    #[arg(long)]
    pub(crate) data: Option<PathBuf>,
    /// Output directory: report.md, report.json and each binary's notes.
    #[arg(long)]
    pub(crate) out: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

// The arguments of `onset-truth`.
#[derive(Args)]
pub(crate) struct OnsetTruthArgs {
    /// A binary to score (repeatable).
    #[arg(long, required = true)]
    pub(crate) bin: Vec<PathBuf>,
    /// The onset-truth file.
    #[arg(long, default_value_os_t = workspace().join("corpus/onset_truth.json"))]
    pub(crate) truth: PathBuf,
    /// The directory its clips' files are relative to [default: the truth file's directory].
    #[arg(long)]
    pub(crate) root: Option<PathBuf>,
    /// The rates to score, of each clip's copies.
    #[arg(long, value_delimiter = ',', default_value = "44100,48000")]
    pub(crate) rates: Vec<String>,
    /// The acoustic onset definitions to score against (`energy_15`, `energy_20`, `energy_25`,
    /// `energy_30`, voicing).
    #[arg(long = "truth-keys", value_delimiter = ',', default_value = "energy_20,voicing")]
    pub(crate) truth_keys: Vec<String>,
    /// Output directory: report.json and each binary's notes.
    #[arg(long)]
    pub(crate) out: PathBuf,
    #[command(flatten)]
    pub(crate) jobs: Jobs,
}

/// Parses the arguments, runs the command and returns its exit status.
pub(crate) fn main() -> ExitCode {
    let result = match &Cli::parse().cmd {
        Cmd::Reference(args) => cmd::reference::run(args),
        Cmd::Compare(args) => cmd::compare::run(args),
        Cmd::Truth(args) => cmd::truth::run(args),
        Cmd::Golden(args) => cmd::golden::record(args),
        Cmd::GoldenCompare(args) => cmd::golden::compare(args),
        Cmd::NoiseFloor(args) => cmd::noise_floor::run(args),
        Cmd::TempoTruth(args) => cmd::tempo_truth::run(args),
        Cmd::TempoConsistency(args) => cmd::tempo_consistency::run(args),
        Cmd::NotesConsistency(args) => cmd::notes_consistency::run(args),
        Cmd::SingingTruth(args) => cmd::singing_truth::run(args),
        Cmd::OnsetTruth(args) => cmd::onset_truth::run(args),
    };
    result.unwrap_or_else(|e| {
        eprintln!("notebend-eval: {e}");
        ExitCode::from(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shifts `tempo-consistency` is given by `extra` arguments, or how parsing them fails.
    fn shifts(extra: &[&str]) -> Result<Vec<f64>, String> {
        let base = ["notebend-eval", "tempo-consistency", "--bin", "b", "--reference", "r", "--out", "o"];
        match Cli::try_parse_from(base.iter().chain(extra)) {
            Ok(Cli { cmd: Cmd::TempoConsistency(args) }) => Ok(args.shifts),
            Ok(_) => Err("another command".into()),
            Err(e) => Err(e.to_string()),
        }
    }

    #[test]
    fn tempo_consistency_shifts_default_to_a_quarter_and_one_second() {
        assert_eq!(shifts(&[]), Ok(vec![0.25, 1.0]));
        assert_eq!(shifts(&["--shifts", "0.07,0.13,1.37"]), Ok(vec![0.07, 0.13, 1.37]));
        assert_eq!(shifts(&["--shifts", "0.5", "--shifts", "2"]), Ok(vec![0.5, 2.0]));
        for bad in ["0", "-0.5", "x", "0.25,,1", "inf", "NaN"] {
            assert!(shifts(&["--shifts", bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn notes_consistency_lengths_default_to_six_off_every_grid() {
        let parse = |extra: &[&str]| {
            let base = ["notebend-eval", "notes-consistency", "--bin", "b", "--reference", "r", "--out", "o"];
            match Cli::try_parse_from(base.iter().chain(extra)) {
                Ok(Cli { cmd: Cmd::NotesConsistency(a) }) => Ok((a.shifts, a.noise_leads, a.trims)),
                Ok(_) => Err("another command".to_string()),
                Err(e) => Err(e.to_string()),
            }
        };
        let six = vec![0.07, 0.13, 0.31, 0.53, 0.89, 1.37];
        assert_eq!(parse(&[]), Ok((six.clone(), six.clone(), six.clone())));
        assert_eq!(parse(&["--trims", "2", "--noise-leads", "0.5,1"]), Ok((six, vec![0.5, 1.0], vec![2.0])));
        assert!(parse(&["--trims", "0"]).is_err());
    }
}
