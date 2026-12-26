//! A binary PCM pipe. Only complete frames reach the processor, even if a read
//! breaks in the middle of a sample. Never print diagnostics on the audio stream.

use super::args::{ChannelMode, StreamArgs};
use super::output::{print_json, print_line};
use super::{CliError, Ctx, Stop};
use crate::live::{Processor, Settings};
use std::io::{Read, Write};

pub(super) fn run(ctx: &Ctx, a: &StreamArgs) -> Result<(), Stop> {
    if ctx.json && !a.info {
        return Err(CliError::usage("stream: use --json only with --info (stdout carries audio)").into());
    }
    let channels = match a.channels {
        ChannelMode::Mono => 1,
        ChannelMode::Stereo => 2,
    };
    let mut settings = Settings {
        retune_ms: a.retune,
        mode: a.expression.retune_mode.unwrap_or_default(),
        preserve_vibrato: a.expression.preserve_vibrato.unwrap_or_default(),
        humanize: a.expression.humanize.unwrap_or_default(),
        flex_tune: a.expression.flex_tune.unwrap_or_default(),
        retune_confidence: a.expression.retune_confidence.unwrap_or_default(),
        tuning_anchor: a.doc_tuning_anchor,
        ..Settings::default()
    };
    if let Some(key) = a.key {
        settings.set_key(key);
    }
    if let Some(classes) = &a.snap_scale {
        settings.scale = [false; 12];
        for pc in classes {
            settings.scale[pc.rem_euclid(12) as usize] = true;
        }
    }
    let mut processor = Processor::new(a.rate, channels, settings).map_err(|e| CliError::usage(e.to_string()))?;
    if a.info {
        let latency = processor.latency_frames();
        let ms = 1000.0 * latency as f64 / f64::from(a.rate);
        if ctx.json {
            return print_json(&serde_json::json!({
                "command": "stream", "format": "f32le", "sr": a.rate, "channels": channels,
                "latency_frames": latency, "latency_ms": ms,
            }));
        }
        return print_line(format_args!("f32le  {} Hz  {channels} ch  delay {latency} frames ({ms:.3} ms)", a.rate));
    }
    pump(&mut processor, channels, a.compensate, std::io::stdin().lock(), std::io::stdout().lock())
}

fn pump(
    processor: &mut Processor,
    channels: usize,
    compensate: bool,
    mut input: impl Read,
    mut output: impl Write,
) -> Result<(), Stop> {
    let mut bytes = [0u8; 2048];
    let mut samples = [0.0f32; 512];
    let frame_bytes = channels * 4;
    let mut tail = if compensate { processor.latency_frames() } else { 0 };
    let mut trim = tail;
    let mut pending = 0;
    let mut eof = false;
    loop {
        let n = if eof {
            let frames = tail.min(bytes.len() / frame_bytes);
            tail -= frames;
            bytes[..frames * frame_bytes].fill(0);
            frames * frame_bytes
        } else {
            match input.read(&mut bytes[pending..]) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(CliError::io(format!("cannot read stdin: {e}")).into()),
                Ok(0) if pending > 0 => return Err(CliError::usage("stream: incomplete final PCM frame").into()),
                Ok(0) => {
                    eof = true;
                    continue;
                }
                Ok(n) => pending + n,
            }
        };
        if n == 0 {
            return Ok(());
        }
        let frames = n / frame_bytes;
        let complete = frames * frame_bytes;
        let block = &mut samples[..frames * channels];
        for (x, b) in block.iter_mut().zip(bytes[..complete].as_chunks::<4>().0) {
            *x = f32::from_le_bytes(*b);
        }
        processor.process(block).map_err(|e| CliError::internal(e.to_string()))?;
        for (x, b) in block.iter().zip(bytes[..complete].as_chunks_mut::<4>().0) {
            b.copy_from_slice(&x.to_le_bytes());
        }
        let skip = trim.min(frames);
        trim -= skip;
        output
            .write_all(&bytes[skip * frame_bytes..complete])
            .and_then(|()| output.flush())
            .map_err(|e| Stop::stdout(&e))?;
        pending = n - complete;
        bytes.copy_within(complete..n, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Split samples across reads, including at EOF.
    struct Tiny<'a>(&'a [u8]);
    impl Read for Tiny<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(&mut buf[..3])
        }
    }

    #[test]
    fn even_a_short_pipe_is_compensated_and_partial_frames_fail() {
        let settings = Settings { bypass: true, ..Settings::default() };
        let mut p = Processor::new(48000, 2, settings).unwrap();
        for n in [0, 1, 128, 576, 2567] {
            p.reset();
            let input: Vec<_> = (0..n * 2).flat_map(|i| (i as f32 * 0.0001).to_le_bytes()).collect();
            let mut output = Vec::new();
            pump(&mut p, 2, true, Tiny(&input), &mut output).unwrap();
            assert_eq!(input, output, "{n} frames");
        }
        for n in 1..8 {
            assert!(pump(&mut p, 2, true, Tiny(&[0; 8][..n]), Vec::new()).is_err());
        }
    }
}
