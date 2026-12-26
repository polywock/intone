//! `render`: re-render a detected file with note edits and macro tools, and write it as WAVE.

use super::args::{ChannelMode, RenderArgs};
use super::output::{Timings, print_json, print_line};
use super::{CliError, Ctx, Reuse, Stop, lookup, request};
use crate::wav::{Channels, SampleFormat, Wav};
use serde::Serialize;
use std::time::Instant;

/// The `--json` report of `render`.
#[derive(Debug, Serialize)]
struct RenderReport {
    command: &'static str,
    output: String,
    frames: usize,
    sr: u32,
    bits: &'static str,
    channels: u16,
    duration_s: f64,
    pcm_sha256: String,
    /// The limiter's deepest gain reduction, dB (0 when nothing went over, or not limited).
    limited_db: f64,
    n_notes: usize,
    macros: bool,
    cache: &'static str,
    timings: Timings,
}

/// Runs `render`.
pub(super) fn run(ctx: &Ctx, a: &RenderArgs) -> Result<(), Stop> {
    let t = Instant::now();
    if a.output.file_name().is_none() {
        return Err(CliError::usage(format!("output {}: not a file name", a.output.display())).into());
    }
    let req = request::from_args(a)?;
    let found = lookup(ctx, &a.audio, Reuse::Cached)?;
    let det = &found.entry.detection;
    let channels = output_channels(a, det.audio().n_channels())?;
    let edits = req.edits.resolve(det.notes().len())?;
    let tr = Instant::now();
    let mut out = crate::render(det, &edits, &req.macros, Some(&found.entry.context), a.rate)?;
    // Integer samples would clip; float ones keep what goes over.
    let limited_db = if a.bits == SampleFormat::F32 || a.no_limit { 0.0 } else { out.limit() };
    let render_s = tr.elapsed().as_secs_f64();
    let wav = Wav::encode(&out, a.bits, channels);
    wav.write(&a.output).map_err(|e| CliError::io(format!("cannot write {}: {e}", a.output.display())))?;
    if !ctx.json {
        let (output, duration_s, cache) = (a.output.display(), out.duration_s(), found.status.as_str());
        return print_line(format_args!("wrote {output} ({duration_s:.3} s, cache {cache})"));
    }
    print_json(&RenderReport {
        command: "render",
        output: a.output.display().to_string(),
        frames: out.frames(),
        sr: out.sr(),
        bits: a.bits.as_str(),
        channels: channels.count(),
        duration_s: out.duration_s(),
        pcm_sha256: wav.data_sha256(),
        limited_db,
        n_notes: det.notes().len(),
        macros: req.macros.tools.uses_tools(),
        cache: found.status.as_str(),
        timings: Timings { detect_s: found.elapsed_s, render_s: Some(render_s), total_s: t.elapsed().as_secs_f64() },
    })
}

/// The output channels `--channels` asks for; mono output needs a mono source of `n_channels`.
fn output_channels(a: &RenderArgs, n_channels: usize) -> Result<Channels, CliError> {
    match a.channels {
        ChannelMode::Stereo => Ok(Channels::Stereo),
        ChannelMode::Mono if n_channels == 1 => Ok(Channels::Mono),
        ChannelMode::Mono => Err(CliError::usage(format!(
            "--channels mono: {} has {n_channels} channels; mono output needs a mono source",
            a.audio.display(),
        ))),
    }
}
