//! The test-case manifest, `testdata/cases/cases.json`: the test inputs and the render cases.

use crate::{fsx, sha256_hex, testdata};
use serde::Deserialize;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The version of the manifest's layout.
const SCHEMA_VERSION: u32 = 1;

/// A test input file.
#[derive(Clone, Debug)]
pub struct Input {
    /// The input's name.
    pub name: String,
    /// The audio file.
    pub audio: PathBuf,
    /// The audio file's SHA-256, as hex.
    pub sha256: String,
    /// Whether its per-input tests run by default (others are `#[ignore]`d).
    pub fast: bool,
    /// A timeline file for the input, if it has one.
    pub given_timeline: Option<PathBuf>,
    /// Provenance: generator and prompt or text, source clip, excerpt, licence note.
    pub provenance: Option<Value>,
    /// Whether its audio can't be shared, so that a checkout may be without it.
    pub local: bool,
}

/// A render case: an input and the `render` arguments to apply.
#[derive(Clone, Debug)]
pub struct Case {
    /// The [`Input::name`] it renders.
    pub input: String,
    /// The case's name, unique per input.
    pub case: String,
    /// An edits file to pass with `--edits`.
    pub edits: Option<PathBuf>,
    /// Whether to pass the input's timeline file with `--given-timeline`.
    pub given_timeline: bool,
    /// The other `render` arguments.
    pub args: Vec<String>,
}

/// The parsed manifest.
#[derive(Clone, Debug)]
pub struct Manifest {
    /// Test inputs of the unit tests (`src/`) and of every per-input test, but for [`Self::absent`].
    pub inputs: Vec<Input>,
    /// ElevenLabs clips (`testdata/README.md`), kept apart from [`Self::inputs`], but for [`Self::absent`].
    pub clips: Vec<Input>,
    /// The [local](Input::local) inputs and clips whose audio isn't in this checkout.
    pub absent: Vec<Input>,
    /// Every render case.
    pub renders: Vec<Case>,
}

/// `cases.json` as written: paths relative to `testdata/`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    schema_version: u32,
    #[serde(rename = "about")]
    _about: String,
    inputs: Vec<InputEntry>,
    #[serde(default)]
    clips: Vec<InputEntry>,
    renders: Vec<CaseEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct InputEntry {
    name: String,
    audio: PathBuf,
    sha256: String,
    fast: bool,
    given_timeline: Option<PathBuf>,
    provenance: Option<Value>,
    #[serde(default)]
    local: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseEntry {
    input: String,
    case: String,
    edits: Option<PathBuf>,
    #[serde(default)]
    given_timeline: bool,
    args: Vec<String>,
}

/// The JSON file at `path`.
///
/// # Panics
/// When it can't be read or parsed.
#[must_use]
pub fn read_json(path: &Path) -> Value {
    fsx::read_json(path).unwrap_or_else(|e| panic!("{e}"))
}

/// Reads the manifest at `path`, whose paths are relative to `root`.
fn read_manifest(path: &Path, root: &Path) -> Result<Manifest, String> {
    let m: ManifestFile = fsx::read_json(path)?;
    if m.schema_version != SCHEMA_VERSION {
        return Err(format!("{}: schema_version {} (expected {SCHEMA_VERSION})", path.display(), m.schema_version));
    }
    let mut absent = Vec::new();
    let mut inputs = |entries: Vec<InputEntry>| {
        let (away, here): (Vec<Input>, Vec<Input>) =
            entries.into_iter().map(|i| i.resolve(root)).partition(|i| i.local && !i.audio.exists());
        absent.extend(away);
        here
    };
    Ok(Manifest {
        inputs: inputs(m.inputs),
        clips: inputs(m.clips),
        absent,
        renders: m.renders.into_iter().map(|c| c.resolve(root)).collect(),
    })
}

impl InputEntry {
    /// The input, with its paths under `root`.
    fn resolve(self, root: &Path) -> Input {
        Input {
            name: self.name,
            audio: root.join(self.audio),
            sha256: self.sha256,
            fast: self.fast,
            given_timeline: self.given_timeline.map(|p| root.join(p)),
            provenance: self.provenance,
            local: self.local,
        }
    }
}

impl CaseEntry {
    /// The case, with its paths under `root`.
    fn resolve(self, root: &Path) -> Case {
        Case {
            input: self.input,
            case: self.case,
            edits: self.edits.map(|p| root.join(p)),
            given_timeline: self.given_timeline,
            args: self.args,
        }
    }
}

impl Manifest {
    /// Every test input here: [`Self::inputs`], then [`Self::clips`].
    pub fn all_inputs(&self) -> impl Iterator<Item = &Input> {
        self.inputs.iter().chain(&self.clips)
    }

    /// The names of every input and clip listed, here or not.
    pub fn listed(&self) -> impl Iterator<Item = &str> {
        self.all_inputs().chain(&self.absent).map(|i| i.name.as_str())
    }
}

/// The manifest, read once per process, or why it cannot be read.
///
/// # Errors
/// When `cases.json` can't be read or parsed, or has another schema version.
pub fn try_manifest() -> Result<&'static Manifest, String> {
    static M: OnceLock<Result<Manifest, String>> = OnceLock::new();
    M.get_or_init(|| read_manifest(&testdata().join("cases/cases.json"), &testdata())).as_ref().map_err(Clone::clone)
}

/// The manifest, read once per process.
///
/// # Panics
/// When it can't be read ([`try_manifest`]).
#[must_use]
pub fn manifest() -> &'static Manifest {
    try_manifest().unwrap_or_else(|e| panic!("{e}"))
}

/// Whether the audio of `name` isn't in this checkout as it can't be shared, which is said: a test
/// of it has nothing to check.
///
/// # Panics
/// When the manifest can't be read.
#[must_use]
pub fn is_absent(name: &str) -> bool {
    let absent = manifest().absent.iter().any(|i| i.name == name);
    if absent {
        eprintln!("{name}: SKIPPED, nothing checked: its audio can't be shared (testdata/README.md)");
    }
    absent
}

/// The input (or clip) called `name`.
///
/// # Panics
/// When the manifest can't be read or has no such input.
#[must_use]
pub fn input(name: &str) -> &'static Input {
    manifest().all_inputs().find(|i| i.name == name).unwrap_or_else(|| panic!("no input {name} in cases.json"))
}

/// The render cases of input `name`.
///
/// # Panics
/// When the manifest can't be read.
#[must_use]
pub fn cases_of(name: &str) -> Vec<&'static Case> {
    manifest().renders.iter().filter(|c| c.input == name).collect()
}

/// The input's audio path, checked present and unchanged.
///
/// # Panics
/// When the audio is missing or changed.
#[must_use]
pub fn audio_path(inp: &Input) -> &Path {
    checked_audio_path(inp).unwrap_or_else(|e| panic!("{e}"))
}

/// [`audio_path`], with a missing or changed file as an error.
///
/// # Errors
/// When the audio is missing or its SHA-256 differs from the manifest's.
pub fn checked_audio_path(inp: &Input) -> Result<&Path, String> {
    checked_audio(inp)?;
    Ok(&inp.audio)
}

/// The input's audio file, after checking that it is present and unchanged.
///
/// # Errors
/// When the audio is missing or its SHA-256 differs from the manifest's.
pub fn checked_audio(inp: &Input) -> Result<Vec<u8>, String> {
    let bytes = std::fs::read(&inp.audio)
        .map_err(|e| format!("{}: test audio {} missing: {e}", inp.name, inp.audio.display()))?;
    if sha256_hex(&bytes) != inp.sha256 {
        return Err(format!("{}: {} changed", inp.name, inp.audio.display()));
    }
    Ok(bytes)
}

/// The case's `render` arguments, with its edits and timeline files spelled out.
///
/// # Panics
/// When the manifest can't be read, or the case has a given timeline its input lacks.
#[must_use]
pub fn case_args(c: &Case) -> Vec<String> {
    let mut args = Vec::new();
    if let Some(e) = &c.edits {
        args.extend(["--edits".to_string(), e.display().to_string()]);
    }
    if c.given_timeline {
        let timeline = input(&c.input).given_timeline.as_ref().expect("the input has a given timeline");
        args.extend(["--given-timeline".to_string(), timeline.display().to_string()]);
    }
    args.extend(c.args.iter().cloned());
    args
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ScratchDir;

    #[test]
    fn a_changed_or_missing_input_is_an_error() {
        let dir = ScratchDir::new("checked-audio");
        let audio = dir.join("x.wav");
        std::fs::write(&audio, b"audio").unwrap();
        let inp = |sha256: String| Input {
            name: "x".into(),
            audio: audio.clone(),
            sha256,
            fast: true,
            given_timeline: None,
            provenance: None,
            local: false,
        };
        assert_eq!(checked_audio_path(&inp(sha256_hex(b"audio"))), Ok(audio.as_path()));
        let changed = checked_audio_path(&inp("0".repeat(64))).unwrap_err();
        assert!(changed.starts_with("x: ") && changed.ends_with("x.wav changed"), "{changed}");
        std::fs::remove_file(&audio).unwrap();
        let missing = checked_audio_path(&inp(sha256_hex(b"audio"))).unwrap_err();
        assert!(missing.contains("missing"), "{missing}");
    }

    #[test]
    fn a_malformed_manifest_is_an_error() {
        let dir = ScratchDir::new("manifest");
        let p = dir.join("cases.json");
        let entry = r#"{"name": "x", "audio": "audio/x.wav", "sha256": "00", "fast": true}"#;
        let doc = |version: u32, input: &str| {
            format!(r#"{{"schema_version": {version}, "about": "", "inputs": [{input}], "renders": []}}"#)
        };
        std::fs::write(&p, doc(1, entry)).unwrap();
        let m = read_manifest(&p, Path::new("/td")).unwrap();
        assert_eq!(
            (m.inputs[0].audio.as_path(), m.inputs[0].given_timeline.as_ref()),
            (Path::new("/td/audio/x.wav"), None)
        );
        std::fs::write(&p, doc(2, entry)).unwrap();
        assert!(read_manifest(&p, Path::new("/td")).err().unwrap().contains("schema_version 2"));
        std::fs::write(&p, doc(1, r#"{"name": "x", "audio": "a.wav", "sha256": "00"}"#)).unwrap();
        assert!(read_manifest(&p, Path::new("/td")).err().unwrap().contains("missing field `fast`"));
    }

    /// Only a missing file marked local is set aside: any other stays listed, and fails where it's read.
    #[test]
    fn a_missing_local_input_is_absent_and_any_other_is_kept() {
        let dir = ScratchDir::new("manifest-local");
        std::fs::write(dir.join("here.wav"), b"x").unwrap();
        let entry = |name: &str, local: bool| {
            format!(r#"{{"name": "{name}", "audio": "{name}.wav", "sha256": "00", "fast": true, "local": {local}}}"#)
        };
        let doc = format!(
            r#"{{"schema_version": 1, "about": "", "inputs": [{}, {}, {}], "clips": [{}], "renders": []}}"#,
            entry("here", true),
            entry("away", true),
            entry("lost", false),
            entry("clip", true)
        );
        let p = dir.join("cases.json");
        std::fs::write(&p, doc).unwrap();
        let m = read_manifest(&p, &dir).unwrap();
        assert_eq!(m.all_inputs().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["here", "lost"]);
        assert_eq!(m.listed().collect::<Vec<_>>(), ["here", "lost", "away", "clip"]);
    }
}
