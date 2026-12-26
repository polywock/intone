# Notebend for Node

Finds the notes in a sung recording and renders it with them changed: pitch, timing, tone, tuning,
harmonies. The same command as the native `notebend`, and a library, as WebAssembly: one file for macOS, Linux and
Windows, with nothing else to install. It needs Node 20 or later.

```
npm install -g notebend
notebend notes voice.mp3
notebend render voice.mp3 -o out.wav --note 3:pitch=-1
notebend beats song.mp3
notebend --help
```

It reads WAV, MP3, AAC / M4A, ALAC, FLAC, Ogg Vorbis and AIFF, and writes WAV.

## As a library

```js
import {notes, beats} from 'notebend';

const take = notes([samples], 48000);       // one Float32Array for each channel, one or two
take.notes[3];                              // {from: 1.2, to: 1.9, cents: 7058}
const [tuned] = take.render({
	tools: {pitch_center: 100},               // the whole take onto pitch
	edits: [[3, {pitch_cents: 42}]],          // and note 3 up by 42 cents
});
beats(mixedDown, 48000);                    // {bpm: 120, beats: [0.51, 1.01, ...], confidence: 0.9}
```

It takes decoded samples and has types. It runs where it's called, for a second or two for each minute
of singing, so give a long one to a worker.

## Beside the native command

- **The first look at a file is slower,** about 1.5 seconds for each minute of singing, as it uses one
  core. It's kept, so what comes after is as quick as the native one, a tenth of a second or so.
- **What it finds is the same** to well under a cent, but for the last bits of a sum, which can tip an
  estimate that was close, such as the tuning by a cent. `stream` gives the same samples.
- **There are no file locks,** so several processes that start on one new file each work it out. They
  come to the same.

`notebend render --help` has every option.

## Build it

With Rust and Node, from `bindings/node` in [the repository](https://github.com/polywock/notebend):

```
rustup target add wasm32-wasip1
node build.js
npm install -g .
```
