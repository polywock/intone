//! The command line on each test input of `testdata/cases/cases.json`: the notes document is the
//! library's detection, and each render case renders from the cache with the PCM SHA-256 and length
//! it reports. Comparison with the frozen reference is `tests/golden.rs`'s job.
//!
//! Through the library, the unedited render of each input is its source, and an edit of one note
//! leaves the notes well after it as the unedited render has them.

use notebend::cache::{Cache, CacheKey};
use notebend::notes_doc::notes_document;
use notebend::settings::{Edits, MacroSettings, NoteEdit};
use notebend::{Detection, MusicalContext};
use notebend_eval::NullLimits;
use notebend_testkit::cases::{self, Case, Input, audio_path, case_args, cases_of, input};
use notebend_testkit::{OncePerInput, ScratchDir, sha256_hex, wav};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

/// `notebend --cache-dir <cache> --json`, for a command to be added.
fn notebend_json(cache: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_notebend"));
    c.arg("--cache-dir").arg(cache).arg("--json");
    c
}

/// The PCM data of a WAVE file.
struct Pcm {
    /// SHA-256 of the data chunk (`pcm_sha256` of `render --json`).
    sha256: String,
    channels: u16,
    frames: usize,
}

/// The PCM data of the WAVE at `path`.
fn pcm(path: &Path) -> Pcm {
    let bytes = std::fs::read(path).unwrap();
    let (fmt, data) = wav::data_chunk(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Pcm { sha256: sha256_hex(data), channels: fmt.channels, frames: fmt.frames(data) }
}

/// The command line on one input, with a cache of its own.
struct Cli<'a> {
    inp: &'a Input,
    /// The input's audio path, as passed to the command line.
    audio: String,
    dir: ScratchDir,
    cache: PathBuf,
}

impl<'a> Cli<'a> {
    fn new(inp: &'a Input) -> Cli<'a> {
        let dir = ScratchDir::new(&format!("inputs-{}", inp.name));
        let cache = dir.join("cache");
        Cli { inp, audio: audio_path(inp).display().to_string(), dir, cache }
    }

    /// The JSON document of a successful `notebend --json <args>`.
    fn run(&self, args: &[String]) -> Value {
        let o = notebend_json(&self.cache).args(args).output().unwrap();
        assert!(
            o.status.success(),
            "notebend {args:?} failed ({:?}): {}",
            o.status,
            String::from_utf8_lossy(&o.stderr)
        );
        serde_json::from_slice(&o.stdout).unwrap()
    }

    /// `detect` fills a cold cache, and `notes` gives the library's notes document from it, notes
    /// tiling the file.
    fn check_notes_document(&self, det: &Detection, ctx: &MusicalContext) {
        let (inp, audio) = (self.inp, &self.audio);
        let d = self.run(&["detect".into(), audio.clone()]);
        assert_eq!(d["cache"], "miss", "{}: cold cache", inp.name);
        let doc = self.run(&["notes".into(), audio.clone()]);
        assert_eq!(doc["schema_version"], notebend::notes_doc::NOTES_SCHEMA_VERSION);
        assert_eq!(doc["source"], *audio, "{}: notes document source", inp.name);
        let key = CacheKey::for_file(Path::new(audio)).unwrap();
        assert_eq!(key.audio_sha256(), inp.sha256, "{}: input sha256", inp.name);
        let lib = notes_document(det, ctx, key.audio_sha256(), audio, None);
        assert_eq!(serde_json::to_value(&lib).unwrap(), doc, "{}: CLI notes document != library detection", inp.name);
        let entry = Cache::new(&self.cache).read(&key).unwrap().expect("cached entry");
        assert_eq!(&entry.context, ctx, "{}: cached context", inp.name);
        let notes = doc["notes"].as_array().expect("notes");
        assert!(!notes.is_empty(), "{}: no notes", inp.name);
        let duration = doc["duration_s"].as_f64().unwrap();
        let sr = doc["sr"].as_f64().unwrap();
        let mut at = 0.0;
        for n in notes {
            assert_eq!(n["start"].as_f64().unwrap(), at, "{}: notes tile the timeline", inp.name);
            at += n["count"].as_f64().unwrap();
        }
        assert!(
            (at / sr - duration).abs() < 1.0 / sr + 1e-9,
            "{}: the notes end at {} s, the file at {duration} s",
            inp.name,
            at / sr
        );
    }

    /// Render case `c` renders from the cache and reports the PCM it wrote.
    fn check_render(&self, c: &Case, det: &Detection) {
        let what = format!("{}/{}", self.inp.name, c.case);
        let wav = self.dir.join("out.wav");
        let mut args = vec!["render".to_string(), self.audio.clone(), "-o".into(), wav.display().to_string()];
        args.extend(case_args(c));
        let r = self.run(&args);
        assert_eq!(r["cache"], "hit", "{what}: the detection comes from the cache");
        let pcm = pcm(&wav);
        assert_eq!(pcm.channels, 2, "{what}: stereo export");
        assert_eq!(r["pcm_sha256"].as_str().unwrap(), pcm.sha256, "{what}: pcm_sha256");
        assert_eq!(r["frames"].as_u64().unwrap() as usize, pcm.frames, "{what}: frames");
        let out = wav::read(&wav).unwrap();
        assert!(out.data.iter().any(|&v| v != 0.0), "{what}: silent output");
        if keeps_timing(c) {
            // Output frame 0 is source time 0: the first sound is where the source's is.
            let (src, sr) = (det.audio().mono(), det.audio().sr());
            let level = sound_level(src, sr);
            let (got, want) = (first_sound(&out.mono(), out.sr, level), first_sound(src, sr, level));
            assert!(
                (got - want).abs() <= ONSET_TOLERANCE_S,
                "{what}: the first sound at {got:.4} s, the source's at {want:.4} s"
            );
        }
    }
}

fn check_cli(inp: &Input, det: &Detection, ctx: &MusicalContext) {
    let cli = Cli::new(inp);
    cli.check_notes_document(det, ctx);
    for c in cases_of(&inp.name) {
        cli.check_render(c, det);
    }
}

/// How far (seconds) a render's first sound may be from the source's.
const ONSET_TOLERANCE_S: f64 = 0.005;

/// Whether render case `c` keeps the first sound in place: not quantizing, nor the sibilant
/// balance.
fn keeps_timing(c: &Case) -> bool {
    !case_args(c).iter().any(|a| a == "--quantize" || a == "--sibilant")
}

/// RMS of the 1 ms blocks of `x` at `sr` Hz.
fn block_rms(x: &[f32], sr: u32) -> (usize, Vec<f64>) {
    let block = (sr / 1000) as usize;
    let rms = x
        .chunks(block)
        .map(|b| (b.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / b.len() as f64).sqrt())
        .collect();
    (block, rms)
}

/// The level that counts as sound in `x`: 30 dB below its loudest 1 ms block.
fn sound_level(x: &[f32], sr: u32) -> f64 {
    block_rms(x, sr).1.into_iter().fold(0.0, f64::max) * 10f64.powf(-30.0 / 20.0)
}

/// Time (s) of the first sound in `x`: the start of the first 1 ms block whose RMS reaches `level`.
fn first_sound(x: &[f32], sr: u32, level: f64) -> f64 {
    let (block, rms) = block_rms(x, sr);
    let k = rms.iter().position(|&r| r >= level).unwrap_or(rms.len());
    (k * block) as f64 / f64::from(sr)
}

/// The library's detection of input `name`, computed once per test process.
fn pipeline(name: &str) -> &'static (Detection, MusicalContext) {
    static DETECTED: OncePerInput<(Detection, MusicalContext)> = OncePerInput::new();
    DETECTED.get_or_init(name, || {
        let audio = notebend::load(audio_path(input(name))).unwrap_or_else(|e| panic!("{name}: load: {e}"));
        let det = notebend::detect(audio).unwrap_or_else(|e| panic!("{name}: detect: {e}"));
        let ctx = notebend::analyze_context(&det).unwrap_or_else(|e| panic!("{name}: context: {e}"));
        (det, ctx)
    })
}

/// The null test of `got` against `want` (interleaved alike), as `notebend-eval` measures it.
fn null(got: &[f32], want: &[f32], channels: usize, sr: u32) -> notebend_eval::Null {
    assert_eq!(got.len(), want.len(), "null of renders of different lengths");
    let audio = |data: &[f32]| wav::Audio { sr, channels: u16::try_from(channels).unwrap(), data: data.to_vec() };
    notebend_eval::null(&audio(want), &audio(got)).unwrap()
}

/// The unedited render at the source's own rate.
fn unedited(det: &Detection, ctx: &MusicalContext) -> Vec<f32> {
    let sr = det.audio().sr();
    notebend::render(det, &Edits::default(), &MacroSettings::default(), Some(ctx), sr).unwrap().into_samples()
}

/// The unedited render must match the source within `notebend-eval`'s identity null limits.
fn check_identity(name: &str, det: &Detection, identity: &[f32]) {
    let audio = det.audio();
    assert_eq!(identity.len(), audio.samples().len(), "{name}: identity render length");
    let n = null(identity, audio.samples(), audio.n_channels(), audio.sr());
    assert!(
        NullLimits::read().unwrap().pass(&n),
        "{name}: the identity render nulls to {:.1} dB against its source, {:.1} dB in its worst window",
        n.db,
        n.window_db
    );
}

/// Notes this many after an edited one are out of its reach: pitch transitions reach the next note,
/// a moved attack the one before.
const UNREACHED_AFTER: usize = 3;
/// Level (dB) of notes out of an edit's reach, over all and over the worst 100 ms window.
const LOCAL_NULL_DB_MAX: f64 = -80.0;
const LOCAL_NULL_WINDOW_DB_MAX: f64 = -60.0;

/// A pitch shift of one note leaves the notes from [`UNREACHED_AFTER`] after it as in the unedited
/// render.
fn check_locality(name: &str, det: &Detection, ctx: &MusicalContext, identity: &[f32]) {
    let notes = det.notes();
    let Some(k) =
        (notes.len() / 3..notes.len().saturating_sub(UNREACHED_AFTER)).find(|&k| notes[k].pitch_center.is_some())
    else {
        return;
    };
    let mut edits = vec![None; k + 1];
    edits[k] = Some(NoteEdit { pitch_cents: 100.0, ..NoteEdit::default() });
    let audio = det.audio();
    let edited =
        notebend::render(det, &Edits::PerNote(edits), &MacroSettings::default(), Some(ctx), audio.sr()).unwrap();
    assert_eq!(edited.samples().len(), identity.len(), "{name}: edited render length");
    let from = notes[k + UNREACHED_AFTER].start as usize * audio.n_channels();
    let n = null(&edited.samples()[from..], &identity[from..], audio.n_channels(), audio.sr());
    assert!(
        n.db <= LOCAL_NULL_DB_MAX && n.window_db <= LOCAL_NULL_WINDOW_DB_MAX,
        "{name}: note {k} a semitone up moves the notes from {} on: they null to {:.1} dB against the \
         unedited render, {:.1} dB in their worst window",
        k + UNREACHED_AFTER,
        n.db,
        n.window_db
    );
}

fn check_input(name: &str) {
    let (det, ctx) = pipeline(name);
    let identity = unedited(det, ctx);
    check_identity(name, det, &identity);
    check_locality(name, det, ctx, &identity);
    check_cli(input(name), det, ctx);
}

notebend_testkit::input_tests!(
    check_input;
    fast: arabella_input, tone_a3_220hz_input, tts_indian_input, sfx_knocks_input;
    slow: girl_humming_input, man_nonsense_input, miguel_input, squeeky_alien_input, tone_a2_110hz_input,
        // The ElevenLabs clips (testdata/README.md): singing, speech and sound effects...
        music_acappella_female_input, music_acappella_male_input, music_legato_vocalise_input,
        music_fast_runs_input, music_vibrato_wide_input, music_stereo_church_input, music_throat_singing_input,
        music_pop_staccato_input, music_baritone_sea_shanty_input, music_humming_tune_input, tts_sings_male_input,
        tts_mandarin_input, tts_cantonese_input, tts_french_input, tts_spanish_input, tts_danish_input,
        tts_husky_input, tts_whisper_input, tts_fast_input, sfx_room_tone_input, sfx_applause_input,
        sfx_violin_input, sfx_choir_ooh_input,
        // ... and the timed speech of the onset truth (testdata/cases/onset_truth.json).
        onset_words_v2_george_input, onset_words_v3b_alice_input, onset_words_flash_alice_input,
        onset_words_fast_lily_input, onset_words_slow_alice_input, onset_phrases1_sarah_input,
        onset_phrases2_bill_input, onset_phrases3_lily_input, onset_plosives1_george_input,
        onset_plosives2_jessica_input, onset_continuous1_brian_input, onset_continuous2_sarah_input,
        onset_sung1_v3_george_input, onset_sung3_v3_jessica_input, onset_sung_v2_alice_input, onset_fr1_camille_input,
        onset_es3_diego_input, onset_de13_lukas_input, onset_it14_alice_input, onset_zh15_shanshan_input,
);

#[test]
fn manifest_is_complete() {
    let m = cases::manifest();
    let names: Vec<&str> = m.listed().collect();
    let mut tested = TESTED_INPUTS.to_vec();
    tested.sort_unstable();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, tested, "inputs of cases.json vs the tests of tests/inputs.rs");
    let unusable: Vec<String> = m.all_inputs().filter_map(|i| cases::checked_audio_path(i).err()).collect();
    assert!(unusable.is_empty(), "test audio missing or changed:\n{}", unusable.join("\n"));
    // Every local input says why, and every clip its generator, prompt or text, and licence.
    for i in m.all_inputs().chain(&m.absent).filter(|i| i.local) {
        assert!(i.provenance.as_ref().is_some_and(|p| p["licence"].is_string()), "{}: why is it local?", i.name);
    }
    for c in &m.clips {
        let p = c.provenance.as_ref().unwrap_or_else(|| panic!("{}: no provenance", c.name));
        for field in ["corpus_id", "kind", "endpoint", "excerpt", "licence"] {
            assert!(!p[field].is_null(), "{}: no provenance.{field}", c.name);
        }
        assert!(p["prompt"].is_string() || p["text"].is_string(), "{}: neither prompt nor text", c.name);
    }
    let mut seen = std::collections::HashSet::new();
    for c in &m.renders {
        assert!(names.contains(&c.input.as_str()), "{}: unknown input", c.case);
        assert!(seen.insert((&c.input, &c.case)), "{}/{}: duplicate case", c.input, c.case);
    }
    // Every edits file of `cases/edits/<input>/` is the edits of one of the input's cases.
    let edits_dir = notebend_testkit::testdata().join("cases/edits");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&edits_dir)
        .unwrap()
        .flat_map(|d| std::fs::read_dir(d.unwrap().path()).unwrap())
        .map(|f| f.unwrap().path())
        .collect();
    let mut used: Vec<PathBuf> = m.renders.iter().filter_map(|c| c.edits.clone()).collect();
    files.sort();
    used.sort();
    assert_eq!(used, files, "the cases' edits files vs {}", edits_dir.display());
}

/// Renders started together with a cold cache detect the input once, and each gives what the same
/// case gives alone afterwards.
#[test]
fn cold_cache_parallel_renders_detect_once() {
    let inp = input("arabella");
    let audio = audio_path(inp);
    let dir = ScratchDir::new("inputs-parallel");
    let cache = dir.join("cache");
    let picks =
        ["pitch_up3", "formant_down250", "pitch_center100_drift0", "attack_speed_up50", "fade_in", "pitch_down6"];
    let render = |edit: &str, out: &Path| {
        let case = cases_of("arabella").into_iter().find(|c| c.case == *edit).unwrap();
        let mut cmd = notebend_json(&cache);
        cmd.arg("render").arg(audio).arg("-o").arg(out);
        cmd.args(case_args(case));
        cmd.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
        cmd
    };
    let children: Vec<_> = picks
        .iter()
        .map(|edit| {
            let out = dir.join(format!("{edit}.wav"));
            let child = render(edit, &out).spawn().unwrap();
            (edit, out, child)
        })
        .collect();
    let mut statuses = Vec::new();
    let mut hashes = Vec::new();
    for (edit, out, child) in children {
        let o = child.wait_with_output().unwrap();
        assert!(o.status.success(), "{edit}: {}", String::from_utf8_lossy(&o.stderr));
        let v: Value = serde_json::from_slice(&o.stdout).unwrap();
        statuses.push(v["cache"].as_str().unwrap().to_string());
        hashes.push((edit, pcm(&out).sha256));
    }
    assert_eq!(statuses.iter().filter(|s| *s == "miss").count(), 1, "exactly one detection: {statuses:?}");
    assert!(statuses.iter().all(|s| ["miss", "waited", "hit"].contains(&s.as_str())), "{statuses:?}");
    let entries: Vec<_> = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(std::result::Result::ok)
        .filter(|e| e.path().is_dir())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries.len(), 1, "one published entry, no tmp dirs left: {entries:?}");
    for (edit, hash) in hashes {
        let out = dir.join("again.wav");
        let o = render(edit, &out).output().unwrap();
        assert!(o.status.success(), "{edit}: {}", String::from_utf8_lossy(&o.stderr));
        assert_eq!(pcm(&out).sha256, hash, "{edit}: parallel vs warm render");
    }
}
