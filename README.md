# Notebend

Notebend finds the notes in a sung recording and lets you change them: the pitch, timing and tone of any
note, the tuning of the whole take, or harmonies that follow the singing.

It's a command for the terminal and a library for JavaScript, on macOS, Linux and Windows.

## Quick start

See the notes it hears:

```
$ notebend notes voice.mp3
tuning -45.00 ct   tempo 87.53 BPM   key A# Minor
index    start s  length s  pitch         F1 Hz  F2 Hz  F3 Hz  sibilant Hz  flags
    0      0.000     0.156  B3 +41ct        464   1637   2738            -
    1      0.156     0.218  B3 +17ct        765   1626   2124        821/-  sibilant-part
    2      0.374     0.295  F4 -39ct        574   2728   3159       3094/-  sibilant-part
    ...
```

Then sing them differently:

```
notebend render voice.mp3 -o out.wav --note 2:pitch=-1                 # note 2 a semitone down
notebend render voice.mp3 -o out.wav --pitch 3                         # all of it up three semitones
notebend render voice.mp3 -o out.wav --pitch-center 100 --snap-to-key  # in tune, in the song's key
notebend render voice.mp3 -o out.wav --retune 0 --key A:minor          # the hard-tuned sound
notebend render voice.mp3 -o out.wav --quantize 1/16:100               # onto the beat
notebend render voice.mp3 -o out.wav --harmony 3,5:40                  # with harmonies
notebend render voice.mp3 -o out.wav --preset choir                    # a ready-made sound
```

The other presets are `robot`, `machine`, `monster`, `trance` and `drone`. Options combine, on top of a
preset too, and the first look at a file is kept, so what comes after is quick.

It reads WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis and AIFF, and writes WAV. `notebend beats song.mp3` finds
the beats of a finished song.

**[docs/usage.md](docs/usage.md) has every option,** with the JSON output and the files that hold edits.

## Install

With [Node](https://nodejs.org) 20 or later:

```
npm install -g notebend
```

Or build it for your machine alone, a few times quicker on a file it hasn't seen, with
[Rust](https://www.rust-lang.org/tools/install) 1.89 or later:

```
git clone https://github.com/polywock/notebend
cd notebend
cargo install --locked --path .
```

## In JavaScript

```js
import {notes} from 'notebend';

const take = notes([samples], 48000);       // a Float32Array for each channel
take.notes[3];                              // {from: 1.2, to: 1.9, cents: 7058}
const [tuned] = take.render({tools: {pitch_center: 100}});
```

It's one WebAssembly file, with nothing else to install. [bindings/node](bindings/node/README.md) has
the rest of what it does.

## Tuning as it's sung

`notebend stream` tunes raw audio as it arrives, 12 ms behind: see [docs/live.md](docs/live.md).
In a web page it's `import {Tuner} from 'notebend/live'`, a file of 100 KB by itself:
[how](bindings/node/README.md#as-its-sung).

## Limitations

* Notebend expects one melodic voice or instrument. Drums and chords are not supported, except by
  `notebend beats`, which finds the beats of a full mix.
* `render` takes mono and stereo sources only.
* Results can differ very slightly between platforms, and on some recordings that is enough to
  change the detected tempo or key.

## Development

[docs/development.md](docs/development.md) covers building, the tests and the evaluation harness
that every change to detection or rendering is measured with.

## License

MIT; see [LICENSE](LICENSE).
