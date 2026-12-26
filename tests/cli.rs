//! The command line's contract: JSON documents and their keys, error codes and exit statuses,
//! and the WAVE output formats.

use notebend_testkit::cases::{audio_path, input};
use notebend_testkit::{ScratchDir, candidate_bin, sha256_hex};
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn bin() -> Command {
    Command::new(candidate_bin(env!("CARGO_BIN_EXE_notebend")))
}
/// The binary with its detection cache in `cache`.
fn with_cache(cache: &Path) -> Command {
    let mut c = bin();
    c.arg("--cache-dir").arg(cache);
    c
}
fn keys(v: &serde_json::Value) -> Vec<&str> {
    v.as_object().unwrap_or_else(|| panic!("not an object: {v}")).keys().map(String::as_str).collect()
}
/// The JSON document on stdout of `o`, a successful run.
fn json_out(o: &Output) -> serde_json::Value {
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    serde_json::from_slice(&o.stdout).unwrap()
}
/// The `(code, exit_code)` of the JSON error document on `stderr`.
fn json_error(stderr: &[u8]) -> (String, i64) {
    let e: serde_json::Value = serde_json::from_slice(stderr).unwrap();
    assert_eq!(keys(&e), ["error"]);
    assert_eq!(keys(&e["error"]), ["code", "message", "exit_code"]);
    (e["error"]["code"].as_str().unwrap().to_string(), e["error"]["exit_code"].as_i64().unwrap())
}
fn tone() -> &'static Path {
    audio_path(input("tone_a3_220hz"))
}
fn arabella() -> &'static Path {
    audio_path(input("arabella"))
}
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

#[test]
fn usage_errors_are_json_with_exit_2() {
    let o = bin().args(["--json", "render"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    let o = bin().args(["--json", "bogus"]).output().unwrap();
    assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    let o = bin().args(["render"]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(serde_json::from_slice::<serde_json::Value>(&o.stderr).is_err());
    for both in [&["--tempo", "0,0.5", "--given-timeline", "tl.json"][..], &["--snap-to-key", "--snap-scale", "0,2"]] {
        let o = bin().args(["--json", "render", "in.wav", "-o", "out.wav"]).args(both).output().unwrap();
        assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2), "{both:?}");
    }
}

#[test]
fn an_output_without_a_file_name_is_rejected_before_detection() {
    let dir = ScratchDir::new("no-file-name");
    let cd = dir.join("c");
    let o = with_cache(&cd).args(["--json", "render"]).arg(tone()).args(["-o", ".."]).output().unwrap();
    assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    assert!(!cd.exists(), "nothing detected or cached");
}

#[test]
fn help_lists_options_with_their_units_and_defaults() {
    let o = bin().args(["render", "--help"]).output().unwrap();
    assert!(o.status.success());
    let help = String::from_utf8(o.stdout).unwrap();
    for text in ["Pitch shift of every note, in semitones", "[default: 48000]", "[default: 24]"] {
        assert!(help.contains(text), "render --help lacks {text:?}:\n{help}");
    }
    let o = bin().arg("--help").output().unwrap();
    let help = String::from_utf8(o.stdout).unwrap();
    assert!(help.contains("Exit codes:") && help.contains("[default: 1800]"), "--help:\n{help}");
}

#[test]
fn unreadable_audio_is_exit_3() {
    let o = bin().args(["--json", "notes", "/nonexistent/x.wav"]).output().unwrap();
    assert_eq!(o.status.code(), Some(3));
    assert_eq!(json_error(&o.stderr), ("audio_unreadable".into(), 3));
}

#[test]
fn undecodable_audio_is_exit_3() {
    let dir = ScratchDir::new("undecodable");
    let p = dir.join("x.mp3");
    std::fs::write(&p, b"ID3 but no frames follow").unwrap();
    let o = bin().arg("--no-cache").args(["--json", "notes"]).arg(&p).output().unwrap();
    assert_eq!(o.status.code(), Some(3));
    assert_eq!(json_error(&o.stderr), ("audio_unreadable".into(), 3));
}

#[test]
fn a_wave_file_at_0_hz_is_exit_3() {
    let dir = ScratchDir::new("zero-rate");
    let p = dir.join("x.wav");
    let mut wav = std::fs::read(tone()).unwrap();
    assert_eq!(&wav[12..16], b"fmt ");
    wav[24..28].fill(0);
    std::fs::write(&p, wav).unwrap();
    let o = bin().arg("--no-cache").args(["--json", "notes"]).arg(&p).output().unwrap();
    assert_eq!(o.status.code(), Some(3));
    assert_eq!(json_error(&o.stderr), ("audio_unreadable".into(), 3));
}

#[test]
fn a_corrupt_cache_entry_is_replaced_with_a_warning_on_stderr() {
    let dir = ScratchDir::new("corrupt-entry");
    let cd = dir.join("c");
    let o = with_cache(&cd).args(["--json", "cache", "path"]).arg(tone()).output().unwrap();
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let entry = PathBuf::from(v["entry_dir"].as_str().unwrap()).join("entry.bin");
    assert!(with_cache(&cd).arg("detect").arg(tone()).output().unwrap().status.success());
    for json in [false, true] {
        std::fs::write(&entry, b"not an entry").unwrap();
        let mut c = with_cache(&cd);
        if json {
            c.arg("--json");
        }
        let o = c.arg("notes").arg(tone()).output().unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let stderr = String::from_utf8(o.stderr).unwrap();
        if json {
            // stderr holds only JSON documents, one a line; stdout, the notes document.
            let w: serde_json::Value = serde_json::from_str(&stderr).unwrap();
            assert_eq!(keys(&w), ["warning"]);
            assert_eq!(keys(&w["warning"]), ["code", "message"]);
            assert_eq!(w["warning"]["code"], "cache_error");
            assert!(w["warning"]["message"].as_str().unwrap().contains("entry.bin"), "{w}");
            serde_json::from_slice::<serde_json::Value>(&o.stdout).unwrap();
        } else {
            assert!(
                stderr.starts_with("notebend: warning: cache: ") && stderr.ends_with("replacing the entry\n"),
                "{stderr}"
            );
        }
    }
}

#[test]
fn cache_path_reports_entries_and_clear_removes_them() {
    let dir = ScratchDir::new("cachepath");
    let cd = dir.join("c");
    let o = with_cache(&cd).args(["--json", "cache", "path"]).output().unwrap();
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(keys(&v), ["command", "root"]);
    assert_eq!(v["command"], "cache path");
    assert_eq!(v["root"], cd.display().to_string());
    let o = bin().env("NOTEBEND_CACHE_DIR", dir.join("env")).args(["cache", "path"]).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), dir.join("env").display().to_string());
    let o = bin()
        .env("NOTEBEND_CACHE_DIR", dir.join("env"))
        .arg("--cache-dir")
        .arg(&cd)
        .args(["cache", "path"])
        .output()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout).trim(), cd.display().to_string());
    let o = with_cache(&cd).args(["cache", "path", "--check"]).arg(tone()).output().unwrap();
    assert_eq!(o.status.code(), Some(8));
    let o = with_cache(&cd).args(["detect"]).arg(tone()).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = with_cache(&cd).args(["--json", "cache", "path", "--check"]).arg(tone()).output().unwrap();
    assert!(o.status.success());
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(keys(&v), ["command", "entry_dir", "key", "ready"]);
    assert_eq!(v["ready"], true);
    let o = with_cache(&cd).args(["--json", "cache", "clear"]).arg(tone()).output().unwrap();
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(keys(&v), ["command", "removed"]);
    assert_eq!((&v["command"], &v["removed"]), (&"cache clear".into(), &1.into()));
}

/// Detection cache of the tone, for a test of `notes` or `render`, and the `detect --json` document
/// that filled it.
struct Warm {
    cache: ScratchDir,
    detect: serde_json::Value,
}

impl Warm {
    fn new() -> Warm {
        let cache = ScratchDir::new("warm-cache");
        let o = with_cache(&cache).args(["--json", "detect"]).arg(tone()).output().unwrap();
        Warm { detect: json_out(&o), cache }
    }

    /// `notes --json` of the tone, with `extra` arguments.
    fn notes(&self, extra: &[&str]) -> Output {
        with_cache(&self.cache).args(["--json", "notes"]).arg(tone()).args(extra).output().unwrap()
    }

    /// The tone's notes document.
    fn notes_doc(&self) -> serde_json::Value {
        json_out(&self.notes(&[]))
    }

    /// `render --json` of the tone into `out`, with `extra` arguments.
    fn render_tone<S: AsRef<OsStr>>(&self, out: &Path, extra: impl IntoIterator<Item = S>) -> Output {
        let mut c = with_cache(&self.cache);
        c.args(["--json", "render"]).arg(tone()).arg("-o").arg(out).args(extra).output().unwrap()
    }
}

/// Tests run concurrently (nextest, or two `cargo test`s) do not share caches.
#[test]
fn another_process_leaves_a_warm_cache_alone() {
    let warm = Warm::new();
    let in_use = warm.cache.join("in-use");
    std::fs::write(&in_use, b"").unwrap();
    let o = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "detect_reports_a_cold_cache_and_keeps_its_keys"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
    assert!(in_use.exists(), "the other process emptied this one's warm cache");
}

#[test]
fn detect_reports_a_cold_cache_and_keeps_its_keys() {
    let warm = Warm::new();
    let d = &warm.detect;
    assert_eq!(d["cache"], "miss");
    assert_eq!(keys(d), ["command", "audio", "audio_sha256", "cache", "entry_dir", "n_notes", "duration_s", "timings"]);
    assert_eq!(keys(&d["timings"]), ["detect_s", "total_s"]);
}

#[test]
fn the_notes_document_keeps_its_keys() {
    let warm = Warm::new();
    let doc = warm.notes_doc();
    assert_eq!(doc["schema_version"], 4);
    assert_eq!(doc["n_notes"], warm.detect["n_notes"]);
    assert!(doc["context"]["tuning_anchor"].is_f64());
    assert_eq!(
        keys(&doc),
        ["schema_version", "source", "audio_sha256", "sr", "n_samples", "duration_s", "n_notes", "context", "notes"]
    );
    assert_eq!(keys(&doc["context"]), ["tuning_anchor", "tuning_cents_from_a440", "tempo_bpm", "key", "tempo"]);
    assert!(doc["context"]["tempo"].is_null() || keys(&doc["context"]["tempo"]) == ["anchors", "regions", "meter"]);
    let note = &doc["notes"][0];
    assert_eq!(
        keys(note),
        [
            "index",
            "start",
            "count",
            "start_s",
            "duration_s",
            "silent",
            "pitch_cents",
            "midi",
            "note",
            "cents_offset",
            "quick_pitch_cents",
            "anchor",
            "release",
            "pitch_relevance",
            "voice_onset",
            "arrival",
            "attack",
            "formants",
            "sibilant",
            "split_from_pitch",
            "split_from_breath"
        ]
    );
    assert_eq!(
        keys(&note["sibilant"]),
        [
            "start_sibilant_end",
            "end_sibilant_start",
            "suggested_start_sibilant_end",
            "wholly_sibilant",
            "has_sibilant_item",
            "start_sibilant_centroid_hz",
            "end_sibilant_centroid_hz",
            "wholly_sibilant_centroid_hz"
        ]
    );
}

/// Format version 3: formants of the voiced part, and the spectral centroid of each sibilant part
/// (null where absent).
#[test]
fn a_note_has_the_timbre_of_the_parts_it_has() {
    let warm = Warm::new();
    let sung = json_out(&with_cache(&warm.cache).args(["--json", "notes"]).arg(arabella()).output().unwrap());
    for doc in [&warm.notes_doc(), &sung] {
        let nyquist = doc["sr"].as_f64().unwrap() / 2.0;
        for n in doc["notes"].as_array().unwrap() {
            let sib = &n["sibilant"];
            let whole = sib["wholly_sibilant"] == true;
            match n["formants"].as_object() {
                Some(f) => {
                    assert!(!whole && n["silent"] == false, "{n}");
                    assert_eq!(f.keys().collect::<Vec<_>>(), ["f1_hz", "f2_hz", "f3_hz"]);
                    let hz: Vec<f64> = f.values().map(|v| v.as_f64().unwrap()).collect();
                    assert!(50.0 < hz[0] && hz[0] < hz[1] && hz[1] < hz[2] && hz[2] < 5500.0, "{n}");
                }
                None => assert!(n["formants"].is_null(), "{n}"),
            }
            for (centroid, has_part) in [
                ("start_sibilant_centroid_hz", !sib["start_sibilant_end"].is_null()),
                ("end_sibilant_centroid_hz", !sib["end_sibilant_start"].is_null()),
                ("wholly_sibilant_centroid_hz", whole),
            ] {
                match sib[centroid].as_f64() {
                    Some(hz) => {
                        assert!(has_part && (500.0..=11_000.0f64.min(nyquist)).contains(&hz), "{centroid}: {n}");
                    }
                    None => assert!(sib[centroid].is_null(), "{centroid}: {n}"),
                }
            }
        }
    }
    // A sung phrase has vowels and sibilants to measure.
    let notes = sung["notes"].as_array().unwrap();
    assert!(notes.iter().filter(|n| n["formants"].is_object()).count() * 2 > notes.len(), "few notes with formants");
    assert!(notes.iter().any(|n| n["sibilant"]["start_sibilant_centroid_hz"].is_f64()), "no head centroid");
    assert!(notes.iter().any(|n| n["sibilant"]["end_sibilant_centroid_hz"].is_f64()), "no tail centroid");
}

/// No placeholder ("C-1", 0): a note lacking a value gets null.
#[test]
fn a_note_without_a_pitch_has_null_pitch_fields() {
    for n in Warm::new().notes_doc()["notes"].as_array().unwrap() {
        let pitchless = n["pitch_cents"].is_null();
        assert!(["midi", "note", "cents_offset"].iter().all(|k| n[k].is_null() == pitchless), "{n}");
        let sib = &n["sibilant"];
        assert!(["start_sibilant_end", "suggested_start_sibilant_end"].iter().all(|k| sib[k] != 0), "{n}");
    }
}

#[test]
fn notes_selects_one_note_by_index() {
    let warm = Warm::new();
    let doc = warm.notes_doc();
    let o = warm.notes(&["1"]);
    let one: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!((one["n_notes"].clone(), one["notes"].as_array().unwrap().len()), (doc["n_notes"].clone(), 1));
    assert_eq!(one["notes"][0], doc["notes"][1]);
    let o = with_cache(&warm.cache).args(["notes"]).arg(tone()).arg("0").output().unwrap();
    assert!(o.status.success());
    let o = warm.notes(&["999"]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(json_error(&o.stderr), ("invalid_input".into(), 2));
}

#[test]
fn the_cache_entry_holds_the_notes_document() {
    let warm = Warm::new();
    let entry = PathBuf::from(warm.detect["entry_dir"].as_str().unwrap());
    assert_eq!(entry.parent(), Some(&*warm.cache));
    let nj: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(entry.join("notes.json")).unwrap()).unwrap();
    assert_eq!(nj["notes"], warm.notes_doc()["notes"]);
}

#[test]
fn render_reuses_the_detection_and_reports_what_it_wrote() {
    let dir = ScratchDir::new("render-json");
    let out = dir.join("out.wav");
    let r = json_out(&Warm::new().render_tone(&out, ["--pitch", "3", "--note", "0:formant=-300"]));
    assert_eq!(r["cache"], "hit");
    assert_eq!(
        keys(&r),
        [
            "command",
            "output",
            "frames",
            "sr",
            "bits",
            "channels",
            "duration_s",
            "pcm_sha256",
            "limited_db",
            "n_notes",
            "macros",
            "cache",
            "timings"
        ]
    );
    assert_eq!(keys(&r["timings"]), ["detect_s", "render_s", "total_s"]);
    assert_eq!((r["sr"].as_u64(), r["bits"].as_str(), r["channels"].as_u64()), (Some(48000), Some("24"), Some(2)));
    let wav = std::fs::read(&out).unwrap();
    assert_eq!(&wav[..4], b"RIFF");
    assert_eq!(wav.len(), 44 + r["frames"].as_u64().unwrap() as usize * 6);
    assert_eq!(r["pcm_sha256"].as_str().unwrap(), sha256_hex(&wav[44..]));
}

/// Integer output that would go over full scale is limited, unless asked not to be; float output
/// keeps the peaks.
#[test]
fn integer_output_is_limited_below_full_scale() {
    let dir = ScratchDir::new("render-limit");
    let warm = Warm::new();
    // 30 dB up takes the tone well over full scale.
    let render = |name: &str, extra: &[&str]| {
        let out = dir.join(name);
        let o = warm.render_tone(&out, ["--amplitude", "30"].iter().chain(extra));
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        (json_out(&o)["limited_db"].as_f64().unwrap(), std::fs::read(&out).unwrap())
    };
    let peak = |wav: &[u8]| {
        let samples = wav[44..].as_chunks::<3>().0.iter();
        samples
            .map(|&[a, b, c]| f64::from(i32::from_le_bytes([0, a, b, c]).unsigned_abs()) / 2_147_483_648.0)
            .fold(0.0, f64::max)
    };
    let (reduction, limited) = render("limited.wav", &[]);
    assert!(reduction > 1.0, "{reduction} dB");
    assert!(peak(&limited) <= 0.9661, "peak {}", peak(&limited));
    let (none, clipped) = render("clipped.wav", &["--no-limit"]);
    assert_eq!(none, 0.0);
    assert!(peak(&clipped) > 0.9999, "clipped at full scale");
    let (float, _) = render("float.wav", &["--bits", "f32"]);
    assert_eq!(float, 0.0, "float output is not limited");
}

#[test]
fn quantizing_to_a_triplet_grid_is_unsupported() {
    let dir = ScratchDir::new("render-unsupported");
    let o = Warm::new().render_tone(&dir.join("q.wav"), ["--quantize", "1/4T:100", "--tempo", "0,0.5"]);
    assert_eq!(o.status.code(), Some(5), "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(json_error(&o.stderr), ("unsupported".into(), 5));
}

#[test]
fn a_bad_timeline_is_a_usage_error_and_writes_nothing() {
    let dir = ScratchDir::new("render-timeline");
    let bad = dir.join("tl.json");
    std::fs::write(&bad, r#"{"schema_version": 1, "anchors": [{"quarter": "0", "time": 0.5}]}"#).unwrap();
    let out = dir.join("t.wav");
    let o = Warm::new()
        .render_tone(&out, [OsStr::new("--pitch-center"), "100".as_ref(), "--given-timeline".as_ref(), bad.as_ref()]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    assert!(!out.exists(), "no output on error");
}

#[test]
fn bad_edits_files_are_rejected() {
    let dir = ScratchDir::new("render-edits");
    let warm = Warm::new();
    let render_with = |edits: &str| {
        let p = dir.join("e.json");
        std::fs::write(&p, edits).unwrap();
        json_error(&warm.render_tone(&dir.join("e.wav"), [OsStr::new("--edits"), p.as_ref()]).stderr)
    };
    let unknown_note = r#"{"schema_version": 1, "notes": {"99": {"amplitude": 0.5}}}"#;
    assert_eq!(render_with(unknown_note), ("invalid_input".into(), 2));
    assert_eq!(render_with(r#"{"schema_version": 2}"#), ("usage_error".into(), 2));
}

#[test]
fn an_unwritable_output_is_an_io_error() {
    let dir = ScratchDir::new("render-io");
    let o = Warm::new().render_tone(&dir.join("missing/dir/o.wav"), std::iter::empty::<&str>());
    assert_eq!(json_error(&o.stderr), ("io_error".into(), 1));
}

#[test]
fn render_writes_every_output_format() {
    // `render` arguments, then the header they make: format tag, bits, bytes per sample, channels,
    // rate, and `bits` as `render --json` reports it.
    type Case<'a> = (&'a [&'a str], u16, u16, usize, u16, u32, &'a str);
    let dir = ScratchDir::new("formats");
    let cd = dir.join("c");
    let render = |src: &Path, out: &str, extra: &[&str]| {
        with_cache(&cd).args(["--json", "render"]).arg(src).arg("-o").arg(dir.join(out)).args(extra).output().unwrap()
    };
    let cases: [Case; 4] = [
        (&["--rate", "22050", "--bits", "16", "--channels", "mono"], 1, 16, 2, 1, 22050, "16"),
        (&["--bits", "8", "--channels", "mono"], 1, 8, 1, 1, 48000, "8"),
        (&["--rate", "96000", "--bits", "32"], 1, 32, 4, 2, 96000, "32"),
        (&["--rate", "11025", "--bits", "f32", "--channels", "stereo"], 3, 32, 4, 2, 11025, "f32"),
    ];
    for (k, (args, tag, bits, width, ch, rate, name)) in cases.into_iter().enumerate() {
        let out = format!("f{k}.wav");
        let o = render(arabella(), &out, args);
        assert!(o.status.success(), "{args:?}: {}", String::from_utf8_lossy(&o.stderr));
        let r: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        assert_eq!(
            (r["sr"].as_u64(), r["bits"].as_str(), r["channels"].as_u64()),
            (Some(u64::from(rate)), Some(name), Some(u64::from(ch)))
        );
        let wav = std::fs::read(dir.join(&out)).unwrap();
        let frames = r["frames"].as_u64().unwrap() as usize;
        let data_len = frames * ch as usize * width;
        let pad = data_len & 1;
        assert_eq!(
            (u16_at(&wav, 20), u16_at(&wav, 22), u32_at(&wav, 24), u16_at(&wav, 34)),
            (tag, ch, rate, bits),
            "{args:?}"
        );
        assert_eq!((u32_at(&wav, 28), u16_at(&wav, 32)), (rate * u32::from(ch) * width as u32, ch * width as u16));
        assert_eq!((u32_at(&wav, 4) as usize, u32_at(&wav, 40) as usize), (36 + data_len + pad, data_len));
        assert_eq!(wav.len(), 44 + data_len + pad);
    }
    let o = render(tone(), "m.wav", &["--channels", "mono"]);
    assert_eq!(o.status.code(), Some(2));
    assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    assert!(!dir.join("m.wav").exists(), "no output on error");
    for bad in [&["--bits", "12"][..], &["--rate", "7999"], &["--rate", "768001"], &["--channels", "quad"]] {
        let o = render(arabella(), "b.wav", bad);
        assert_eq!(o.status.code(), Some(2), "{bad:?}");
        assert_eq!(json_error(&o.stderr), ("usage_error".into(), 2));
    }
}

#[test]
fn retune_controls_layer_over_json_and_reject_bad_values() {
    let warm = Warm::new();
    let file = warm.cache.join("expressive.json");
    std::fs::write(
        &file,
        r#"{"schema_version":1,"macros":{
        "retune":15,"retune_mode":"classic","humanize":12,"flex_tune":20,
        "retune_confidence":80,"preserve_vibrato":90
    }}"#,
    )
    .unwrap();
    let inputs = audio_path(input("arabella"));
    let output = warm.cache.join("out.wav");
    let render = |flags: &[&str]| {
        with_cache(&warm.cache)
            .args(["--json", "render"])
            .arg(inputs)
            .arg("-o")
            .arg(&output)
            .args(flags)
            .output()
            .unwrap()
    };
    let direct = json_out(&render(&[
        "--retune",
        "15",
        "--retune-mode",
        "modern",
        "--humanize",
        "50",
        "--flex-tune",
        "20",
        "--retune-confidence",
        "80",
        "--preserve-vibrato",
        "90",
    ]));
    let layered =
        json_out(&render(&["--edits", file.to_str().unwrap(), "--humanize", "50", "--retune-mode", "modern"]));
    assert_eq!(direct["pcm_sha256"], layered["pcm_sha256"]);
    let original = json_out(&render(&["--retune", "15", "--retune-mode", "classic"]));
    assert_ne!(direct["pcm_sha256"], original["pcm_sha256"]);
    for flag in ["--preserve-vibrato", "--humanize", "--flex-tune", "--retune-confidence"] {
        for bad in ["NaN", "101"] {
            let out = warm.render_tone(&output, ["--retune", "10", flag, bad]);
            assert_eq!(json_error(&out.stderr), ("invalid_input".into(), 2), "{flag} {bad}");
        }
    }
    let invalid = render(&["--retune-mode", "other"]);
    assert_eq!(json_error(&invalid.stderr), ("usage_error".into(), 2));
}

#[test]
fn stream_reports_latency_and_writes_only_pcm() {
    let info = bin().args(["stream", "--info", "--json", "--channels", "stereo"]).output().unwrap();
    let doc = json_out(&info);
    assert_eq!(doc["format"], "f32le");
    assert_eq!(doc["latency_frames"], 576);
    assert_eq!(doc["channels"], 2);
    let bad = bin().args(["stream", "--json"]).output().unwrap();
    assert_eq!(json_error(&bad.stderr), ("usage_error".into(), 2));
    assert!(bad.stdout.is_empty());
    for flags in [["--rate", "0"], ["--retune", "1001"], ["--humanize", "NaN"], ["--key", "H"]] {
        let bad = bin().args(["stream", "--info", "--json"]).args(flags).output().unwrap();
        assert_eq!(json_error(&bad.stderr), ("usage_error".into(), 2));
    }
    let dir = ScratchDir::new("stream");
    let path = dir.join("input.raw");
    let samples: Vec<_> = (0..4800).map(|j| (std::f32::consts::TAU * 224.0 * j as f32 / 48000.0).sin()).collect();
    let pcm: Vec<_> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&path, &pcm).unwrap();
    let run = |strength: &str| {
        bin()
            .args(["stream", "--compensate", "--retune", "0", "--key", "A:minor", "--flex-tune", strength])
            .stdin(std::fs::File::open(&path).unwrap())
            .output()
            .unwrap()
    };
    let dry = run("100");
    assert!(dry.status.success() && dry.stderr.is_empty());
    assert_eq!(dry.stdout, pcm);
    let corrected = run("0");
    assert!(corrected.status.success() && corrected.stderr.is_empty());
    assert_eq!(corrected.stdout.len(), pcm.len());
    assert_ne!(corrected.stdout, pcm);
}
