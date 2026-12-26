# Intone

Intone finds the notes in a sung recording and lets you sing them differently: change the pitch,
timing and tone of any note, tune the whole take, or add harmonies and effects that follow the
performance.

It's a command for the terminal and a library for JavaScript, each the same WebAssembly file on macOS,
Linux and Windows. The [live tuner](docs/live.md) runs in a web page.

## What it does

* **Reads a vocal.** Every note's start, length and pitch, its attack, breaths and "s" sounds, and
  the song's tuning, tempo and key.
* **Edits notes.** Shift the pitch, vibrato, tone (formants) and volume of the whole take, or of
  one note at a time.
* **Corrects.** Pitch correction onto the song's key or any scale, from gentle to the hard-tuned
  sound. Keep the singer's vibrato, ease off on sustained notes and let bends through. For
  recorded takes, pull timing onto the beat and even out loud and quiet notes.
* **Adds effects that follow the singing.** Harmonies in the song's key, a double, a voice an
  octave below, arpeggios and vibrato on held notes, a gate on the beat, and more. Consonants and
  breaths are left alone, so the effects sit on the sung notes.
* **Exports WAV** from 8 kHz to 768 kHz, 8 to 32-bit or float, mono or stereo.

It reads WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis and AIFF.

## Install

The npm package isn't published yet. Until it is, build the native command, a few times quicker on a
file it hasn't seen, with [Rust](https://www.rust-lang.org/tools/install) 1.89 or later:

```
cargo install --locked --path .
```

## Ways to use it

One Rust crate in `src/` does the work, and each of these is a thin layer over it. The crate itself isn't
published, and its API changes as they need.

| | for | |
|---|---|---|
| The `intone` command | the terminal | [below](#quick-start), and [docs/usage.md](docs/usage.md) |
| `bindings/node` | the same command and a library for Node, as one WebAssembly file; not published yet | [README](bindings/node/README.md) |
| `bindings/browser` | live tuning in a web page | [README](bindings/browser/README.md) |

## Quick start

List the notes Intone hears:

```
$ intone notes voice.mp3
tuning +36.00 ct   tempo 117.33 BPM   key A# Major
index    start s  length s  pitch         F1 Hz  F2 Hz  F3 Hz  sibilant Hz  flags
    0      0.000     0.156  B3 +41ct        464   1637   2738            -
    1      0.156     0.218  B3 +17ct        765   1626   2124        821/-  sibilant-part
    ...
```

Then render a new version:

```
intone render voice.mp3 -o out.wav --pitch 3                        # up three semitones
intone render voice.mp3 -o out.wav --note 3:pitch=-1                 # note 3 a semitone down
intone render voice.mp3 -o out.wav --pitch-center 100 --snap-to-key  # in tune, in the song's key
intone render voice.mp3 -o out.wav --retune 0 --key A:minor          # the hard-tuned sound
intone render voice.mp3 -o out.wav --quantize 1/16:100               # onto the beat
intone render voice.mp3 -o out.wav --harmony 3,5:40 --bloom 100      # harmonies on held notes
intone render voice.mp3 -o out.wav --preset choir                    # a ready-made sound
```

The first command on a file detects its notes and keeps them in a cache, so later commands on the
same file skip that step.

## Tuning a voice

Modern tuning follows the note through vibrato, even when the pitch crosses the halfway point
to the next note. For a natural starting point with a tight attack, try

```
intone render voice.mp3 -o tuned.wav --key A:minor --retune 15 --preserve-vibrato 80 --humanize 50 --flex-tune 20 --retune-confidence 75
```

Set `--retune 0` on its own for a hard lock. Add `--retune-mode classic` for Intone's original
nearest-tone sound. Robot, Machine and Trance still use Classic. See
[continuous tuning](docs/usage.md#continuous-tuning) for how the controls work together.

To tune a voice as it's sung, there's `intone stream` and `bindings/browser`, with 12 ms of
delay at 48 kHz. [Set up live tuning](docs/live.md).

## Presets

A preset is a starting point: add any option on top to change it, as in
`--preset robot --retune 30`.

| preset | sound |
|---|---|
| `robot` | flat syllables that leap from note to note |
| `machine` | the robot, metallic and a little brighter |
| `monster` | deep, with an octave-down voice under it |
| `choir` | a small ensemble on the held notes |
| `trance` | chopped on sixteenths and tightly tuned |
| `drone` | long notes frozen over a low voice, the vowel slowly turning |

## Tools

Every tool is one option with a strength, so they combine and can be dialled down.

* **Pitch:** `--pitch`, `--pitch-center`, `--snap-to-key`, `--snap-scale`, `--retune`, `--contour`,
  `--scatter`
* **Tuning expression** uses `--retune-mode`, `--preserve-vibrato`, `--humanize`, `--flex-tune`
  and `--retune-confidence`.
* **Movement:** `--modulation` (vibrato), `--drift`, `--vibrato`, `--arpeggio`, `--freeze`,
  `--pitch-transition`
* **Tone:** `--formant`, `--formant-follow`, `--voice-size`, `--vowel-guard`, `--wobble`, `--ring`
* **Added voices:** `--harmony`, `--double`, `--sub`, `--bloom`
* **Timing and level:** `--quantize`, `--gate`, `--leveling-loud`, `--leveling-quiet`,
  `--attack-speed`, `--fade-in`, `--fade-out`, `--amplitude`
* **Consonants:** `--de-ess`, `--sibilant`

`intone render --help` describes each one, and [docs/usage.md](docs/usage.md) has the full
reference: every option and its range, the edits and timeline files, JSON output, the cache and
exit codes.

## Limitations

* Intone expects one melodic voice or instrument. Drums and chords are not supported, except by
  `intone beats`, which finds the beats of a full mix.
* `render` takes mono and stereo sources only.
* Results can differ very slightly between platforms, and on some recordings that is enough to
  change the detected tempo or key.

## Development

[docs/development.md](docs/development.md) covers building, the tests and the evaluation harness
that every change to detection or rendering is measured with.

## License

MIT; see [LICENSE](LICENSE).
