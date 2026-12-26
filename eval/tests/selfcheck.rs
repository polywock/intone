//! End-to-end checks of the `notebend-eval` command line on two small synthetic scenarios: a build
//! against itself reports no difference, an audible change fails, ground-truth scoring runs, and
//! the noise floor tolerates the reference's own perturbed runs but not audible changes.
//!
//! They drive `$NOTEBEND_BIN`, or else `target/<profile>/notebend`; without a binary they fail.

use notebend_testkit::ScratchDir;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The `notebend` binary to evaluate: `$NOTEBEND_BIN`, or the nearest `notebend` above this test.
fn notebend() -> PathBuf {
    if let Some(p) = std::env::var_os("NOTEBEND_BIN") {
        let p = PathBuf::from(p);
        assert!(p.is_file(), "NOTEBEND_BIN: no file {}", p.display());
        return p;
    }
    let starts = [std::env::current_exe().ok(), Some(PathBuf::from(env!("CARGO_BIN_EXE_notebend-eval")))];
    starts
        .iter()
        .flatten()
        .flat_map(|p| p.ancestors().skip(1))
        .map(|d| d.join(format!("notebend{}", std::env::consts::EXE_SUFFIX)))
        .find(|p| p.is_file())
        .expect("no notebend binary next to the build: build it (`cargo build -p notebend`, with this test's profile) or set NOTEBEND_BIN")
}

fn eval() -> Command {
    Command::new(env!("CARGO_BIN_EXE_notebend-eval"))
}

/// `reference` on two short scenarios into `<dir>/ref`.
fn reference(bin: &Path, dir: &Path) -> PathBuf {
    let out = dir.join("ref");
    let o = eval()
        .args([
            "reference",
            "--no-corpus",
            "--no-cases",
            "--only",
            "synth.staccato",
            "--only",
            "synth.sibilant_words",
            "--jobs",
            "2",
        ])
        .arg("--bin")
        .arg(bin)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(o.status.success(), "reference: {}", String::from_utf8_lossy(&o.stderr));
    assert!(out.join("run.json").exists() && out.join("truth.md").exists());
    out
}

fn report(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap()
}

#[test]
fn a_build_compared_with_itself_has_no_difference() {
    let bin = notebend();
    let dir = ScratchDir::new("eval-self");
    let refdir = reference(&bin, &dir);
    let out = dir.join("cmp");
    let o = eval()
        .args(["compare", "--jobs", "2", "--reference"])
        .arg(&refdir)
        .arg("--candidate-bin")
        .arg(&bin)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(o.status.success(), "compare: {}", String::from_utf8_lossy(&o.stderr));
    let r = report(&out);
    assert_eq!(r["pass"], true);
    assert_eq!(r["differences"]["total"], 0, "{}", r["differences"]);
    // Each scenario through the whole render matrix.
    assert_eq!(r["differences"]["renders"], 2 * notebend_eval::synth::MatrixCase::ALL.len());
    // Equal up to rounding in the duration-weighted pooling.
    let coverage = r["agreement_coverage"].as_f64().unwrap();
    assert!((coverage - 1.0).abs() < 1e-9, "agreement coverage {coverage}");
    assert!(std::fs::read_to_string(out.join("report.md")).unwrap().contains("**Verdict: PASS**"));

    // Ground truth, held to the reference's own scores.
    let o = eval()
        .args(["truth", "--jobs", "2", "--bin"])
        .arg(&bin)
        .arg("--out")
        .arg(dir.join("truth"))
        .arg("--reference")
        .arg(&refdir)
        .output()
        .unwrap();
    assert!(o.status.success(), "truth: {}", String::from_utf8_lossy(&o.stderr));
    let t: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("truth/truth.json")).unwrap()).unwrap();
    assert_eq!(t["summary"]["scenarios"], 2);
    assert_eq!(t["summary"], t["reference_summary"]);
}

/// A fake candidate: a shell script running `bin`, with `render`'s arguments changed by `edit`, a
/// shell fragment ending in `exec`ing `$BIN` (arguments as `"$@"`).
#[cfg(unix)]
fn wrapper(dir: &Path, name: &str, bin: &Path, edit: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let p = dir.join(name);
    let script = format!(
        "#!/bin/sh\nBIN='{}'\ncase \" $* \" in *\" render \"*) ;; *) exec \"$BIN\" \"$@\";; esac\n{edit}\n",
        bin.display()
    );
    std::fs::write(&p, script).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    p
}

/// Edit of a [`wrapper`] that renders everything 0.5 dB louder.
#[cfg(unix)]
const LOUDER: &str = r#"exec "$BIN" "$@" --amplitude 0.5"#;

/// Edit of a [`wrapper`] that renders everything 5 cents sharp.
#[cfg(unix)]
const SHARP: &str = r#"# A render without --pitch gets one.
case " $* " in *" --pitch "*) ;; *) exec "$BIN" "$@" --pitch 0.05;; esac
# Else the arguments are appended to themselves one by one, the value after --pitch raised by
# 0.05 semitones, and the originals dropped.
n=$#; next=0
for a in "$@"; do
  if [ $next = 1 ]; then a=$(awk "BEGIN { print $a + 0.05 }"); next=0; fi
  [ "$a" = --pitch ] && next=1
  set -- "$@" "$a"
done
shift $n
exec "$BIN" "$@""#;

/// `compare` of `cand` with `refdir` into `out`, with noise floor `nf` (`None`: absolute limits).
#[cfg(unix)]
fn compare(refdir: &Path, cand: &Path, out: &Path, nf: Option<&Path>) -> (Option<i32>, serde_json::Value) {
    let mut c = eval();
    c.args(["compare", "--jobs", "2", "--reference"])
        .arg(refdir)
        .arg("--candidate-bin")
        .arg(cand)
        .arg("--out")
        .arg(out);
    match nf {
        Some(p) => c.arg("--noise-floor").arg(p),
        None => c.arg("--strict"),
    };
    let o = c.output().unwrap();
    assert!(matches!(o.status.code(), Some(0 | 1)), "compare: {}", String::from_utf8_lossy(&o.stderr));
    (o.status.code(), report(out))
}

#[cfg(unix)]
fn failed_checks(r: &serde_json::Value) -> Vec<String> {
    r["checks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["pass"] == false)
        .map(|c| c["check"].as_str().unwrap().to_string())
        .collect()
}

/// The noise floor against the reference itself: the control is identical, every calibration seed
/// and the held-out +0.001 dB gain pass, and audible changes still fail. The held-out dither seed
/// is not checked here: on two inputs it can tip a decision the calibration never saw.
#[test]
#[cfg(unix)]
fn the_noise_floor_passes_its_seeds_and_fails_audible_changes() {
    let bin = notebend();
    let dir = ScratchDir::new("eval-noise-floor");
    let refdir = reference(&bin, &dir);
    let nf = dir.join("noise_floor_summary.json");
    let o = eval()
        .args(["noise-floor", "--jobs", "2", "--seeds", "3", "--holdout", "1", "--bin"])
        .arg(&bin)
        .arg("--reference")
        .arg(&refdir)
        .arg("--out")
        .arg(dir.join("nf"))
        .arg("--summary")
        .arg(&nf)
        .arg("--record")
        .arg(dir.join("noise_floor.json"))
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert!(matches!(o.status.code(), Some(0 | 1)), "noise-floor: {stderr}");
    let sum: serde_json::Value = serde_json::from_slice(&std::fs::read(&nf).unwrap()).unwrap();
    let runs = sum["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 6, "control, 3 seeds, gain, pad");
    let control = runs.iter().find(|r| r["name"] == "control").unwrap();
    assert_eq!(control["differences"], serde_json::json!({"notes": 0, "renders": 0, "exit_codes": 0}));
    for r in runs.iter().filter(|r| r["role"] == "calibration" || r["name"] == "gain") {
        assert_eq!(r["calibrated_pass"], true, "{}: {}", r["name"], r["calibrated_failures"]);
    }

    // The build against itself: no difference, nothing tolerated.
    let (code, r) = compare(&refdir, &bin, &dir.join("self"), Some(&nf));
    assert_eq!(
        (code, &r["pass"], &r["differences"]["total"]),
        (Some(0), &serde_json::json!(true), &serde_json::json!(0))
    );
    assert!(r["noise_floor"].is_string());
    assert!(r["checks"].as_array().unwrap().iter().all(|c| c["tolerated"].is_null()));

    // Audible changes fail; detection is untouched.
    let louder = wrapper(&dir, "louder.sh", &bin, LOUDER);
    let sharp = wrapper(&dir, "sharp.sh", &bin, SHARP);
    let formant = wrapper(&dir, "formant.sh", &bin, "exec \"$BIN\" \"$@\" --formant 50");
    for (name, cand, expect) in [
        ("louder", &louder, "render.loudness_lu"),
        ("sharp", &sharp, "render.f0_cents_p50.pooled_p50"),
        ("formant", &formant, ""),
    ] {
        let (code, r) = compare(&refdir, cand, &dir.join(name), Some(&nf));
        let failed = failed_checks(&r);
        assert_eq!(code, Some(1), "{name}: {failed:?}");
        assert!(expect.is_empty() || failed.iter().any(|f| f == expect), "{name}: {failed:?}");
        assert_eq!(r["differences"]["notes"], 0, "{name}");
    }
}

/// A candidate rendering everything 0.5 dB louder fails the absolute limits; the detection is
/// the reference's own, so it is not blamed.
#[test]
#[cfg(unix)]
fn an_audible_change_fails() {
    let bin = notebend();
    let dir = ScratchDir::new("eval-gain");
    let refdir = reference(&bin, &dir);
    let louder = wrapper(&dir, "louder.sh", &bin, LOUDER);
    let (code, r) = compare(&refdir, &louder, &dir.join("cmp"), None);
    let failed = failed_checks(&r);
    assert_eq!((code, &r["pass"]), (Some(1), &serde_json::json!(false)), "{failed:?}");
    assert!(failed.iter().any(|f| f == "render.loudness_lu"), "{failed:?}");
    assert_eq!(r["differences"]["notes"], 0);
}
