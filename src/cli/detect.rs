//! `detect`: detect a file (or reuse its cache entry) and report.

use super::output::{Timings, print_json, print_line};
use super::{Ctx, Reuse, Stop, lookup};
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

/// The `--json` report of `detect`.
#[derive(Debug, Serialize)]
struct DetectReport {
    command: &'static str,
    audio: String,
    audio_sha256: String,
    cache: &'static str,
    entry_dir: String,
    n_notes: usize,
    duration_s: f64,
    timings: Timings,
}

/// Runs `detect`; `force` drops the cached entry first.
pub(super) fn run(ctx: &Ctx, audio: &Path, force: bool) -> Result<(), Stop> {
    let t = Instant::now();
    let found = lookup(ctx, audio, if force { Reuse::Redetect } else { Reuse::Cached })?;
    let det = &found.entry.detection;
    let duration_s = det.audio().duration_s();
    if ctx.json {
        print_json(&DetectReport {
            command: "detect",
            audio: audio.display().to_string(),
            audio_sha256: found.key.audio_sha256().to_string(),
            cache: found.status.as_str(),
            entry_dir: ctx.cache.entry_dir(&found.key).display().to_string(),
            n_notes: det.notes().len(),
            duration_s,
            timings: Timings { detect_s: found.elapsed_s, render_s: None, total_s: t.elapsed().as_secs_f64() },
        })?;
    } else {
        print_line(format_args!(
            "{} notes, {:.3} s ({}; {:.2} s)",
            det.notes().len(),
            duration_s,
            found.status.as_str(),
            found.elapsed_s
        ))?;
    }
    Ok(())
}
