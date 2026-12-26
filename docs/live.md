# Live tuning

Use `notebend stream` for a raw audio pipe, `notebend::live::Processor` inside an audio callback, or
[`notebend/live`](../bindings/node/README.md#as-its-sung) in a web page. All three use the same engine.
Feed it a single melodic part. A stereo pair shares one pitch estimate and the two channels
stay aligned.

## Delay and tracking

The processing delay is 12 ms, rounded to a whole sample. It is 576 frames at 48 kHz,
529 at 44.1 kHz, and 1152 at 96 kHz. Audio interface buffers and
other effects add to the delay you hear. Retune speed controls
how quickly the pitch settles and leaves this delay unchanged.

The live tracker estimates periods from recent audio, roughly 60 to 1100 Hz. It looks for
repeated pitch motion to separate vibrato from a note change. Give it a couple of cycles
to establish the pattern. A very wide first oscillation, a noisy onset or a voice doubled
with another part can lead it to a different tone. The file renderer can inspect the
whole phrase, including note boundaries and approaches. Use `notebend render` for those
edits, key detection, timing, added voices and the other file tools. Classic in the
live engine selects the nearest tone continuously. The original file renderer's sound
is available with `notebend render ... --retune-mode classic --retune MS`.

## Tune a PCM pipe

```sh
notebend stream --rate 48000 --channels mono --info --json
notebend stream --rate 48000 --channels mono --key A:minor --retune 15 --preserve-vibrato 80 --compensate < voice.f32 > tuned.f32
```

Both sides use headerless, interleaved, little-endian 32-bit float samples, nominally
between −1 and +1. Use the same format on both ends. The stream has no file decoder,
resampler, limiter, detection cache or audio device selection. A partial final frame
is an input error. To audition the live processing on a WAV file with FFmpeg, run

```sh
ffmpeg -v error -i voice.wav -ac 1 -ar 48000 -f f32le - | \
  notebend stream --compensate --retune 10 --humanize 60 --key A:minor | \
  ffmpeg -v error -f f32le -ar 48000 -ac 1 -i - -c:a pcm_f32le monitored.wav
```

| Option | Meaning |
|---|---|
| `--rate HZ` | Input and output sample rate from 8000 to 192000 Hz. Default 48000 |
| `--channels mono\|stereo` | One channel by default. Stereo alternates left, right |
| `--key TONIC:MODE` | A major or natural minor key. Omit both scale options for chromatic tuning |
| `--snap-scale PCS` | Custom pitch classes such as `0,2,4,5,7,9,11` for C major. Use either this or `--key` |
| `--doc-tuning-anchor CENTS` | Absolute cents of middle C. Default 6000 for A440 |
| `--retune MS` | 0 to 1000 ms. The stream starts at 25 ms |
| `--retune-mode MODE` | `modern` by default, or `classic` |
| `--preserve-vibrato %`, `--humanize %`, `--flex-tune %`, `--retune-confidence %` | Each accepts 0 to 100 and defaults to 0 |
| `--compensate` | For finite input, trim the initial delay and flush the same number of frames at EOF |
| `--info` | Report format and latency without reading stdin. Only this mode accepts `--json` |

An uncompensated stream writes one frame per input frame, with the initial delay
included. Pipe and device buffering can add latency. For monitoring, a direct
Rust callback avoids the extra pipe buffering.

## Embed the live processor

The crate isn't published. This is how `bindings/live` uses it.

```rust
use notebend::live::{Processor, Settings};

let mut settings = Settings { retune_ms: 15.0, preserve_vibrato: 80.0, ..Settings::default() };
settings.set_key("A:minor".parse()?);
let mut processor = Processor::new(48_000, 1, settings)?;
let delay_frames = processor.latency_frames();

// In the callback, pass each successive block in place.
let mut block = [0.0_f32; 128];
processor.process(&mut block)?;
```

Create one processor per voice outside the callback. Use blocks of any length containing
complete interleaved frames. `process`, `set_settings` and `reset` do no heap allocation.
Update settings between blocks. Invalid updates leave the previous settings intact.
Read `input_hz()` and `correction_cents()` for metering. Call `reset()` after seeking.
Allocate a new processor when the rate or channel layout changes.
