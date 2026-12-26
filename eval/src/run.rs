//! Drives a Notebend binary through its CLI: inputs, the render matrix, and run directories
//! ([`Layout`] gives the paths).

use crate::audio_cmp::{self, Null};
use crate::intent::Intent;
use notebend_testkit::synth;
use notebend_testkit::wav::{self, Audio};
use notebend_testkit::{fsx, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// The version of [`RunRecord`]'s layout.
pub(crate) const RUN_SCHEMA_VERSION: u32 = 1;

/// A render case: a name and the `render` options.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "CaseRecord", into = "CaseRecord")]
pub(crate) struct Case {
    /// Also the output's file stem.
    pub(crate) name: String,
    pub(crate) args: Vec<String>,
    pub(crate) about: String,
    pub(crate) kind: CaseKind,
}

/// Where a render case comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaseKind {
    Matrix(MatrixCase),
    /// A `cases.json` case: its args name their own timeline, so none is added.
    Manifest {
        /// Edits notes one at a time.
        note_local: bool,
    },
}

impl CaseKind {
    pub(crate) fn matrix(self) -> Option<MatrixCase> {
        match self {
            CaseKind::Matrix(m) => Some(m),
            CaseKind::Manifest { .. } => None,
        }
    }
}

/// A [`Case`] as `run.json` records it: matrix cases by name alone.
#[derive(Clone, Serialize, Deserialize)]
struct CaseRecord {
    name: String,
    args: Vec<String>,
    about: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    note_local: bool,
}

impl From<CaseRecord> for Case {
    fn from(r: CaseRecord) -> Case {
        let kind = r.name.parse().map_or(CaseKind::Manifest { note_local: r.note_local }, CaseKind::Matrix);
        Case { name: r.name, args: r.args, about: r.about, kind }
    }
}

impl From<Case> for CaseRecord {
    fn from(c: Case) -> CaseRecord {
        let note_local = matches!(c.kind, CaseKind::Manifest { note_local: true });
        CaseRecord { name: c.name, args: c.args, about: c.about, note_local }
    }
}

impl Case {
    /// What the case asks for, if that can be checked on the output alone.
    pub(crate) fn intent(&self) -> Option<Intent> {
        self.kind.matrix().and_then(MatrixCase::intent)
    }

    pub(crate) fn is_note_local(&self) -> bool {
        match self.kind {
            CaseKind::Matrix(m) => m.is_note_local(),
            CaseKind::Manifest { note_local } => note_local,
        }
    }
}

/// The render matrix. `Identity` is the unedited render the intent checks compare with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MatrixCase {
    /// No edits.
    Identity,
    /// `--pitch 3`.
    PitchUp3,
    /// `--pitch -5`.
    PitchDown5,
    /// `--formant 250`.
    FormantUp250,
    /// `--modulation 0`.
    Modulation0,
    /// `--drift 0`.
    Drift0,
    /// `--pitch-center 100 --snap-to-key`.
    Center100Snap,
    /// `--quantize 1/16:100`.
    Quantize16,
    /// Full leveling.
    Leveling,
    /// Every edit but quantizing.
    Combined,
}

impl MatrixCase {
    /// Every case, in the matrix's order.
    pub const ALL: [MatrixCase; 10] = [
        MatrixCase::Identity,
        MatrixCase::PitchUp3,
        MatrixCase::PitchDown5,
        MatrixCase::FormantUp250,
        MatrixCase::Modulation0,
        MatrixCase::Drift0,
        MatrixCase::Center100Snap,
        MatrixCase::Quantize16,
        MatrixCase::Leveling,
        MatrixCase::Combined,
    ];

    /// The case's name, also its output's file stem.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            MatrixCase::Identity => "identity",
            MatrixCase::PitchUp3 => "pitch_up3",
            MatrixCase::PitchDown5 => "pitch_down5",
            MatrixCase::FormantUp250 => "formant_up250",
            MatrixCase::Modulation0 => "modulation0",
            MatrixCase::Drift0 => "drift0",
            MatrixCase::Center100Snap => "center100_snap",
            MatrixCase::Quantize16 => "quantize16",
            MatrixCase::Leveling => "leveling",
            MatrixCase::Combined => "combined",
        }
    }

    fn args(self) -> &'static [&'static str] {
        match self {
            MatrixCase::Identity => &[],
            MatrixCase::PitchUp3 => &["--pitch", "3"],
            MatrixCase::PitchDown5 => &["--pitch", "-5"],
            MatrixCase::FormantUp250 => &["--formant", "250"],
            MatrixCase::Modulation0 => &["--modulation", "0"],
            MatrixCase::Drift0 => &["--drift", "0"],
            MatrixCase::Center100Snap => &["--pitch-center", "100", "--snap-to-key"],
            MatrixCase::Quantize16 => &["--quantize", "1/16:100"],
            MatrixCase::Leveling => &["--leveling-loud", "100", "--leveling-quiet", "100"],
            MatrixCase::Combined => &[
                "--pitch",
                "-2",
                "--modulation",
                "50",
                "--drift",
                "50",
                "--formant",
                "-150",
                "--amplitude",
                "-3",
                "--pitch-center",
                "50",
                "--pitch-drift",
                "50",
                "--leveling-quiet",
                "50",
                "--attack-speed",
                "50",
                "--fade-in",
                "--fade-out",
                "--sibilant",
                "-50",
                "--rate",
                "44100",
            ],
        }
    }

    fn about(self) -> &'static str {
        match self {
            MatrixCase::Identity => "no edits: analysis and resynthesis alone",
            MatrixCase::PitchUp3 => "pitch shift up",
            MatrixCase::PitchDown5 => "pitch shift down",
            MatrixCase::FormantUp250 => "formant shift",
            MatrixCase::Modulation0 => "vibrato removal",
            MatrixCase::Drift0 => "drift removal",
            MatrixCase::Center100Snap => "pitch correction to the detected key",
            MatrixCase::Quantize16 => "time quantizing (time stretching)",
            MatrixCase::Leveling => "leveling",
            MatrixCase::Combined => {
                "every edit and tool but quantizing (which needs a tempo) at once, rendered at 44.1 kHz"
            }
        }
    }

    pub(crate) fn case(self) -> Case {
        Case {
            name: self.name().to_string(),
            args: self.args().iter().map(|&s| s.to_owned()).collect(),
            about: self.about().to_string(),
            kind: CaseKind::Matrix(self),
        }
    }

    pub(crate) fn intent(self) -> Option<Intent> {
        match self {
            MatrixCase::Identity | MatrixCase::FormantUp250 => Some(Intent::Preserve),
            MatrixCase::PitchUp3 => Some(Intent::Shift(300.0)),
            MatrixCase::PitchDown5 => Some(Intent::Shift(-500.0)),
            MatrixCase::Modulation0 => Some(Intent::NoVibrato),
            MatrixCase::Drift0 => Some(Intent::NoDrift),
            MatrixCase::Center100Snap => Some(Intent::Center),
            MatrixCase::Quantize16 => Some(Intent::Quantize),
            MatrixCase::Leveling => Some(Intent::Leveling),
            MatrixCase::Combined => None,
        }
    }

    /// Edits one note at a time, so a difference localises to the notes whose detection differs.
    /// Key correction, quantizing and leveling look at every note, so they are global.
    pub(crate) fn is_note_local(self) -> bool {
        matches!(
            self,
            MatrixCase::Identity
                | MatrixCase::PitchUp3
                | MatrixCase::PitchDown5
                | MatrixCase::FormantUp250
                | MatrixCase::Modulation0
                | MatrixCase::Drift0
        )
    }

    /// Keeps the input's phase: gains only, no pitch, time or formant resynthesis. Only these
    /// are held to the null test (resynthesis turns sub-cent analysis errors into phase drift).
    pub(crate) fn is_phase_locked(self) -> bool {
        matches!(self, MatrixCase::Identity | MatrixCase::Leveling)
    }
}

impl fmt::Display for MatrixCase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for MatrixCase {
    type Err = String;

    fn from_str(s: &str) -> Result<MatrixCase, String> {
        MatrixCase::ALL.into_iter().find(|c| c.name() == s).ok_or_else(|| format!("no render case {s:?}"))
    }
}

pub(crate) fn matrix() -> Vec<Case> {
    MatrixCase::ALL.into_iter().map(MatrixCase::case).collect()
}

/// Where an input comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum InputKind {
    /// A clip of the corpus.
    Corpus,
    /// An input of `cases.json`.
    Cases,
    /// A synthetic scenario.
    Synth,
}

impl InputKind {
    /// Id of input `name`: `<kind>.<name>`.
    pub(crate) fn id(self, name: &str) -> String {
        format!("{}.{name}", self.prefix())
    }

    /// Inverse of [`InputKind::id`].
    pub(crate) fn name_of(self, id: &str) -> &str {
        id.strip_prefix(self.prefix()).and_then(|n| n.strip_prefix('.')).unwrap_or(id)
    }

    fn prefix(self) -> &'static str {
        match self {
            InputKind::Corpus => "corpus",
            InputKind::Cases => "cases",
            InputKind::Synth => "synth",
        }
    }
}

/// An input file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct InputRec {
    /// `corpus.<id>`, `cases.<name>` or `synth.<name>`.
    pub(crate) id: String,
    pub(crate) kind: InputKind,
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    pub(crate) sr: Option<u32>,
    pub(crate) channels: Option<u16>,
    /// Length (s).
    pub(crate) duration_s: Option<f64>,
    pub(crate) tags: Vec<String>,
    /// Timeline file for `--given-timeline`.
    pub(crate) timeline: Option<PathBuf>,
    pub(crate) scenario: Option<String>,
}

impl InputRec {
    /// Name within its kind.
    pub(crate) fn name(&self) -> &str {
        self.kind.name_of(&self.id)
    }

    /// Whether the input is a WAVE file.
    pub(crate) fn is_wav(&self) -> bool {
        self.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"))
    }
}

/// How one command went.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Outcome {
    /// Exit status; `None` if it did not exit (not started, or killed by a signal).
    pub(crate) exit: Option<i32>,
    pub(crate) error: Option<String>,
    pub(crate) secs: f64,
}

impl Outcome {
    pub(crate) fn succeeded(&self) -> bool {
        self.exit == Some(0)
    }
}

/// An exit status as reports print it: the code, or `-` for none.
pub(crate) fn exit_text(exit: Option<i32>) -> String {
    exit.map_or_else(|| "-".to_string(), |c| c.to_string())
}

/// How one render went.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct RenderOutcome {
    #[serde(flatten)]
    pub(crate) outcome: Outcome,
    /// PCM SHA-256, from `render --json`.
    pub(crate) pcm_sha256: Option<String>,
    pub(crate) frames: Option<u64>,
    pub(crate) sr: Option<u32>,
    pub(crate) channels: Option<u16>,
}

/// File stem of the identity render in the input's own format.
const INPUT_NULL_RENDER: &str = "identity.native";

/// Null test result, or why there is none.
pub(crate) type NullTest = Result<Null, String>;

/// Identity render at the input's own rate and channels (the matrix's is 48 kHz), nulled against
/// the input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct InputNull {
    /// The render; `None` when the input cannot be rendered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) render: Option<RenderOutcome>,
    pub(crate) null: NullTest,
}

/// Everything run for one input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct InputRun {
    pub(crate) input: InputRec,
    pub(crate) notes: Outcome,
    /// Whether the `--no-cache` detection printed the same document.
    pub(crate) cache_consistent: Option<bool>,
    pub(crate) detect_secs: f64,
    pub(crate) renders: BTreeMap<String, RenderOutcome>,
    /// Identity null, when the identity case was rendered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) input_null: Option<InputNull>,
}

/// A whole run of one binary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct RunRecord {
    pub(crate) schema_version: u32,
    pub(crate) binary: PathBuf,
    pub(crate) binary_sha256: String,
    pub(crate) version: String,
    pub(crate) cases: Vec<Case>,
    pub(crate) inputs: Vec<InputRun>,
    pub(crate) wall_s: f64,
    pub(crate) jobs: usize,
}

impl RunRecord {
    pub(crate) fn input(&self, id: &str) -> Option<&InputRun> {
        self.inputs.iter().find(|r| r.input.id == id)
    }

    /// Reads `<dir>/run.json`.
    pub(crate) fn read(dir: &Path) -> Result<RunRecord, String> {
        let p = Layout::new(dir).record();
        let r: RunRecord = fsx::read_json(&p)?;
        if r.schema_version != RUN_SCHEMA_VERSION {
            return Err(format!(
                "{}: schema_version {} (expected {RUN_SCHEMA_VERSION})",
                p.display(),
                r.schema_version
            ));
        }
        Ok(r)
    }
}

/// Paths inside a run directory.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    root: PathBuf,
}

/// Filesystem-safe form of an input id.
fn safe(id: &str) -> String {
    id.chars().map(|c| if c.is_ascii_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect()
}

impl Layout {
    pub(crate) fn new(root: &Path) -> Layout {
        Layout { root: root.to_path_buf() }
    }
    pub(crate) fn record(&self) -> PathBuf {
        self.root.join("run.json")
    }
    pub(crate) fn cache(&self) -> PathBuf {
        self.root.join("cache")
    }
    pub(crate) fn synth_dir(&self) -> PathBuf {
        self.root.join("inputs").join("synth")
    }
    /// The notes document of input `id`.
    pub(crate) fn notes(&self, id: &str) -> PathBuf {
        self.root.join("notes").join(format!("{}.json", safe(id)))
    }
    /// Rendered WAVE of input `id` and case `case`.
    pub(crate) fn render_wav(&self, id: &str, case: &str) -> PathBuf {
        self.root.join("renders").join(safe(id)).join(format!("{case}.wav"))
    }
    /// The `render --json` document of input `id` and case `case`.
    fn render_json(&self, id: &str, case: &str) -> PathBuf {
        self.root.join("renders").join(safe(id)).join(format!("{case}.json"))
    }

    /// Deletes the rendered WAVEs of input `id`: those of `cases` and its [`InputNull`].
    pub(crate) fn remove_renders(&self, id: &str, cases: &[Case]) {
        for c in cases.iter().map(|c| c.name.as_str()).chain([INPUT_NULL_RENDER]) {
            let _ = std::fs::remove_file(self.render_wav(id, c));
        }
    }
}

fn binary_version(bin: &Path) -> Result<String, String> {
    Command::new(bin)
        .arg("--version")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .map_err(|e| format!("cannot run {}: {e}", bin.display()))
}

pub(crate) fn file_sha256(p: &Path) -> Result<String, String> {
    Ok(sha256_hex(&fsx::read(p)?))
}

#[derive(Deserialize)]
struct CorpusManifest {
    clips: Vec<CorpusClip>,
}

#[derive(Deserialize)]
struct CorpusClip {
    id: String,
    /// Audio file, relative to the corpus directory.
    file: PathBuf,
    sha256: Option<String>,
    sr: Option<u32>,
    channels: Option<u16>,
    duration_s: Option<f64>,
    #[serde(default)]
    tags: Vec<String>,
}

fn absolute(p: &Path) -> Result<PathBuf, String> {
    std::path::absolute(p).map_err(fsx::at(p))
}

/// Clips of `<corpus>/manifest.json` whose audio exists; missing ones are reported and skipped.
pub(crate) fn corpus_inputs(corpus: &Path) -> Result<Vec<InputRec>, String> {
    let mpath = corpus.join("manifest.json");
    if !mpath.exists() {
        eprintln!("eval: no {}; no corpus clips", mpath.display());
        return Ok(Vec::new());
    }
    let m: CorpusManifest = fsx::read_json(&mpath)?;
    let mut out = Vec::new();
    for c in m.clips {
        let path = corpus.join(&c.file);
        if !path.exists() {
            eprintln!("eval: corpus clip {}: {} is missing; skipped", c.id, path.display());
            continue;
        }
        let sha = file_sha256(&path)?;
        if let Some(want) = c.sha256.filter(|w| *w != sha) {
            return Err(format!("corpus clip {}: {} has sha256 {sha}, the manifest says {want}", c.id, path.display()));
        }
        out.push(InputRec {
            id: InputKind::Corpus.id(&c.id),
            kind: InputKind::Corpus,
            path: absolute(&path)?,
            sha256: sha,
            sr: c.sr,
            channels: c.channels,
            duration_s: c.duration_s,
            tags: c.tags,
            timeline: None,
            scenario: None,
        });
    }
    Ok(out)
}

/// Inputs of `cases.json`: its `inputs` and `clips`.
pub(crate) fn case_inputs() -> Result<Vec<InputRec>, String> {
    let manifest = notebend_testkit::testdata().join("cases/cases.json");
    if !manifest.exists() {
        eprintln!("eval: no {}; no test-case inputs", manifest.display());
        return Ok(Vec::new());
    }
    notebend_testkit::cases::try_manifest()?
        .all_inputs()
        .map(|i| {
            let bytes = notebend_testkit::cases::checked_audio(i)?;
            let format = (i.audio.extension().is_some_and(|e| e == "wav"))
                .then(|| wav::data_chunk(&bytes).map(|(f, data)| (f, f.frames(data))).map_err(fsx::at(&i.audio)))
                .transpose()?;
            Ok(InputRec {
                id: InputKind::Cases.id(&i.name),
                kind: InputKind::Cases,
                path: absolute(&i.audio)?,
                sha256: i.sha256.clone(),
                sr: format.map(|(f, _)| f.sr),
                channels: format.map(|(f, _)| f.channels),
                duration_s: format.map(|(f, frames)| frames as f64 / f64::from(f.sr)),
                tags: vec![if i.fast { "fast".into() } else { "slow".into() }],
                timeline: i.given_timeline.as_deref().map(absolute).transpose()?,
                scenario: None,
            })
        })
        .collect()
}

/// Writes every synthetic scenario (32-bit float WAVE and truth) under `dir`.
pub(crate) fn synth_inputs(dir: &Path) -> Result<Vec<InputRec>, String> {
    fsx::create_dir_all(dir)?;
    let scenarios = synth::scenarios();
    par_map(&scenarios, available_jobs(), |sc| {
        let (inp, s) = write_synth_input(dir, sc)?;
        let tpath = dir.join(format!("{}.truth.json", sc.name));
        let mut truth = s.truth.to_json();
        truth["description"] = serde_json::json!(sc.description);
        fsx::write_json(&tpath, &truth)?;
        Ok(inp)
    })
    .into_iter()
    .collect()
}

/// Writes scenario `sc` into `dir` as 32-bit float WAVE; returns the input and the render.
pub(crate) fn write_synth_input(dir: &Path, sc: &synth::Scenario) -> Result<(InputRec, synth::Synth), String> {
    let s = synth::render(sc);
    let bytes = wav::encode_f32(&s.audio);
    let path = dir.join(format!("{}.wav", sc.name));
    fsx::write(&path, &bytes)?;
    let inp = InputRec {
        id: InputKind::Synth.id(sc.name),
        kind: InputKind::Synth,
        path: absolute(&path)?,
        sha256: sha256_hex(&bytes),
        sr: Some(s.audio.sr),
        channels: Some(s.audio.channels),
        duration_s: Some(s.audio.duration_s()),
        tags: vec!["synthetic".into()],
        timeline: None,
        scenario: Some(sc.name.to_string()),
    };
    Ok((inp, s))
}

/// The ground truth of synthetic input `inp`, regenerated; an error if the generator changed.
pub(crate) fn synth_truth(inp: &InputRec) -> Result<synth::GroundTruth, String> {
    let name = inp.scenario.as_deref().ok_or_else(|| format!("{}: not a synthetic scenario", inp.id))?;
    let sc = synth::scenario(name).ok_or_else(|| format!("{}: no scenario {name} any more", inp.id))?;
    let s = synth::render(&sc);
    if sha256_hex(&wav::encode_f32(&s.audio)) != inp.sha256 {
        return Err(format!("{}: the generator no longer produces this file", inp.id));
    }
    Ok(s.truth)
}

/// Default job count: half the cores (Notebend is itself multi-threaded).
pub(crate) fn available_jobs() -> usize {
    std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1))
}

/// `f` over `items` on `jobs` threads, results in order.
pub(crate) fn par_map<T: Sync, R: Send>(items: &[T], jobs: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<R>>> = Mutex::new((0..items.len()).map(|_| None).collect());
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1).min(items.len().max(1)) {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= items.len() {
                        break;
                    }
                    let r = f(&items[i]);
                    results.lock().unwrap_or_else(std::sync::PoisonError::into_inner)[i] = Some(r);
                }
            });
        }
    });
    results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .into_iter()
        .map(|r| r.expect("every item ran"))
        .collect()
}

/// Runs `bin` with `args`: (outcome, stdout).
fn run(bin: &Path, args: &[std::ffi::OsString]) -> (Outcome, Vec<u8>) {
    let t = Instant::now();
    match Command::new(bin).args(args).output() {
        Ok(o) => {
            let exit = o.status.code();
            let error = (!o.status.success()).then(|| {
                let s = String::from_utf8_lossy(&o.stderr).trim().to_string();
                s.chars().take(600).collect()
            });
            (Outcome { exit, error, secs: t.elapsed().as_secs_f64() }, o.stdout)
        }
        Err(e) => {
            (Outcome { exit: None, error: Some(format!("cannot run {}: {e}", bin.display())), secs: 0.0 }, Vec::new())
        }
    }
}

fn os(v: &[&dyn AsRef<std::ffi::OsStr>]) -> Vec<std::ffi::OsString> {
    v.iter().map(|s| s.as_ref().to_os_string()).collect()
}

/// Samples of `inp` as Notebend reads them: WAVE directly, anything else via `notebend::load`.
pub(crate) fn decode(inp: &InputRec) -> Result<Audio, String> {
    if inp.is_wav() {
        return wav::read(&inp.path);
    }
    let a = notebend::load(&inp.path).map_err(|e| format!("{}: {e}", inp.id))?;
    let channels = u16::try_from(a.n_channels()).map_err(|_| format!("{}: too many channels", inp.id))?;
    Ok(Audio { sr: a.sr(), channels, data: a.samples().to_vec() })
}

/// Runs the binary's commands for one input.
pub(crate) struct Runner<'a> {
    pub(crate) bin: &'a Path,
    pub(crate) layout: &'a Layout,
}

impl Runner<'_> {
    /// Detects `inp`: `notes` through the cache, and again with `--no-cache`. No renders yet.
    pub(crate) fn notes(&self, inp: &InputRec) -> Result<InputRun, String> {
        let cache = self.layout.cache();
        let (notes, stdout) = run(self.bin, &os(&[&"--json", &"--cache-dir", &cache, &"notes", &inp.path]));
        if notes.succeeded() {
            fsx::write(&self.layout.notes(&inp.id), &stdout)?;
        }
        let (fresh, fresh_out) = run(self.bin, &os(&[&"--json", &"--no-cache", &"notes", &inp.path]));
        let cache_consistent = (notes.succeeded() && fresh.succeeded()).then(|| fresh_out == stdout);
        Ok(InputRun {
            input: inp.clone(),
            notes,
            cache_consistent,
            detect_secs: fresh.secs,
            renders: BTreeMap::new(),
            input_null: None,
        })
    }

    /// Renders of `inp` per case, from the cache [`Runner::notes`] filled. Matrix cases get the
    /// input's timeline.
    pub(crate) fn renders(&self, inp: &InputRec, cases: &[Case]) -> Result<BTreeMap<String, RenderOutcome>, String> {
        let mono = inp.channels == Some(1);
        cases
            .iter()
            .map(|c| {
                let timeline = inp.timeline.as_deref().filter(|_| c.kind.matrix().is_some());
                Ok((c.name.clone(), self.render(inp, &c.name, &c.args, mono, timeline)?))
            })
            .collect()
    }

    /// Renders `cases` into `r`, and adds the [`InputNull`] when the identity render succeeded.
    fn cases(&self, r: &mut InputRun, cases: &[Case]) -> Result<(), String> {
        r.renders.extend(self.renders(&r.input, cases)?);
        let identity = MatrixCase::Identity;
        if cases.iter().any(|c| c.kind == CaseKind::Matrix(identity))
            && r.renders.get(identity.name()).is_some_and(|o| o.outcome.succeeded())
        {
            r.input_null = Some(self.input_null(&r.input)?);
        }
        Ok(())
    }

    /// Identity render of `inp` in its own format, nulled against it.
    fn input_null(&self, inp: &InputRec) -> Result<InputNull, String> {
        let unrendered = |why: String| Ok(InputNull { render: None, null: Err(why) });
        let input = match decode(inp) {
            Ok(a) => a,
            Err(e) => return unrendered(format!("the input cannot be decoded: {e}")),
        };
        if input.channels > 2 {
            return unrendered(format!("the input has {} channels; renders are mono or stereo", input.channels));
        }
        let args = ["--rate".to_string(), input.sr.to_string()];
        let r = self.render(inp, INPUT_NULL_RENDER, &args, input.channels == 1, inp.timeline.as_deref())?;
        let null = if r.outcome.succeeded() {
            wav::read(&self.layout.render_wav(&inp.id, INPUT_NULL_RENDER)).and_then(|out| audio_cmp::null(&input, &out))
        } else {
            Err(format!("the render failed with exit code {}", exit_text(r.outcome.exit)))
        };
        Ok(InputNull { render: Some(r), null })
    }

    /// Renders `inp` with `args` from the cache, as `name`: 32-bit float, mono if `mono`.
    fn render(
        &self,
        inp: &InputRec,
        name: &str,
        args: &[String],
        mono: bool,
        timeline: Option<&Path>,
    ) -> Result<RenderOutcome, String> {
        let l = self.layout;
        let wav_path = l.render_wav(&inp.id, name);
        if let Some(d) = wav_path.parent() {
            fsx::create_dir_all(d)?;
        }
        let cache = l.cache();
        let mut cmd =
            os(&[&"--json", &"--cache-dir", &cache, &"render", &inp.path, &"-o", &wav_path, &"--bits", &"f32"]);
        if mono {
            cmd.extend(os(&[&"--channels", &"mono"]));
        }
        if let Some(t) = timeline {
            cmd.extend(os(&[&"--given-timeline", &t]));
        }
        cmd.extend(args.iter().map(std::ffi::OsString::from));
        let (outcome, stdout) = run(self.bin, &cmd);
        if !outcome.succeeded() {
            return Ok(RenderOutcome { outcome, ..RenderOutcome::default() });
        }
        fsx::write(&l.render_json(&inp.id, name), &stdout)?;
        let out: RenderJson = serde_json::from_slice(&stdout).map_err(|e| format!("{}: render --json: {e}", inp.id))?;
        Ok(RenderOutcome {
            outcome,
            pcm_sha256: out.pcm_sha256,
            frames: out.frames,
            sr: out.sr,
            channels: out.channels,
        })
    }
}

#[derive(Deserialize)]
struct RenderJson {
    pcm_sha256: Option<String>,
    frames: Option<u64>,
    sr: Option<u32>,
    channels: Option<u16>,
}

/// Runs `bin` over `inputs` and `cases` into `root`, and writes `run.json`.
pub(crate) fn execute(
    bin: &Path,
    root: &Path,
    inputs: &[InputRec],
    cases: &[Case],
    jobs: usize,
) -> Result<RunRecord, String> {
    Ok(execute_then(bin, root, inputs, cases, jobs, |_| cases.to_vec(), |_, _| ())?.0)
}

/// Like [`execute`], but each input's `then` runs in its worker, so a caller can measure and clean
/// up while others run. `cases_of` picks each input's cases.
pub(crate) fn execute_then<R: Send>(
    bin: &Path,
    root: &Path,
    inputs: &[InputRec],
    cases: &[Case],
    jobs: usize,
    cases_of: impl Fn(&InputRun) -> Vec<Case> + Sync,
    then: impl Fn(&InputRun, &[Case]) -> R + Sync,
) -> Result<(RunRecord, Vec<R>), String> {
    let t = Instant::now();
    let l = Layout::new(root);
    let bin = absolute(bin)?;
    let binary_sha256 = file_sha256(&bin)?;
    let version = binary_version(&bin)?;
    // Fresh cache: an entry from another build must not stand in for this one's detection.
    let _ = std::fs::remove_dir_all(l.cache());
    for d in [l.cache(), root.join("notes"), root.join("renders")] {
        fsx::create_dir_all(&d)?;
    }
    let done = AtomicUsize::new(0);
    let runner = Runner { bin: &bin, layout: &l };
    let runs = par_map(inputs, jobs, |inp| {
        let r = runner.notes(inp).and_then(|mut r| {
            let cases = cases_of(&r);
            runner.cases(&mut r, &cases)?;
            let x = then(&r, &cases);
            Ok((r, x))
        });
        let n = done.fetch_add(1, Ordering::SeqCst) + 1;
        eprintln!(
            "eval: [{n}/{}] {} ({})",
            inputs.len(),
            inp.id,
            bin.file_name().unwrap_or_default().to_string_lossy()
        );
        r
    });
    let (runs, results): (Vec<InputRun>, Vec<R>) =
        runs.into_iter().collect::<Result<Vec<_>, String>>()?.into_iter().unzip();
    let rec = RunRecord {
        schema_version: RUN_SCHEMA_VERSION,
        binary: bin,
        binary_sha256,
        version,
        cases: cases.to_vec(),
        inputs: runs,
        wall_s: t.elapsed().as_secs_f64(),
        jobs,
    };
    fsx::write_json(&l.record(), &rec)?;
    Ok((rec, results))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_matrix_names_are_unique_and_have_intents() {
        let m = matrix();
        let mut names: Vec<&str> = m.iter().map(|c| c.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), m.len());
        assert!(m.len() >= 8);
        for (c, k) in m.iter().zip(MatrixCase::ALL) {
            assert_eq!((c.kind, c.intent()), (CaseKind::Matrix(k), k.intent()));
            assert_eq!(k.to_string().parse(), Ok(k));
        }
        assert_eq!(m[1].intent(), Some(Intent::Shift(300.0)));
        assert!(MatrixCase::Identity.is_note_local() && !MatrixCase::Quantize16.is_note_local());
        assert!("case.x".parse::<MatrixCase>().is_err());
        let edits = r#"{"name": "case.x", "args": [], "about": "", "note_local": true}"#;
        let edits: Case = serde_json::from_str(edits).unwrap();
        assert_eq!(edits.kind, CaseKind::Manifest { note_local: true });
        assert!(edits.is_note_local() && edits.intent().is_none());
        // A case is recorded by its name, its kind read back from it.
        let json = serde_json::to_value(&m[1]).unwrap();
        assert_eq!(json, serde_json::json!({"name": "pitch_up3", "args": ["--pitch", "3"], "about": "pitch shift up"}));
        assert_eq!(serde_json::from_value::<Case>(json).unwrap(), m[1]);
        assert_eq!(serde_json::to_value(&edits).unwrap()["note_local"], true);
    }

    #[test]
    fn par_map_keeps_order() {
        let v: Vec<u32> = (0..50).collect();
        assert_eq!(par_map(&v, 4, |x| x * 2), v.iter().map(|x| x * 2).collect::<Vec<_>>());
    }

    #[test]
    fn ids_become_safe_file_names() {
        assert_eq!(safe("corpus.yt-a/b c"), "corpus.yt-a_b_c");
        let id = InputKind::Synth.id("staccato");
        assert_eq!((id.as_str(), InputKind::Synth.name_of(&id)), ("synth.staccato", "staccato"));
        assert_eq!(InputKind::Cases.name_of("synth.staccato"), "synth.staccato");
    }
}
