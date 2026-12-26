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

## As it's sung

`notebend/live` tunes a voice as it comes, 12 ms behind, from a file of 100 KB of its own. `Tuner` takes a block of
samples at a time and asks for nothing of a page, so it runs in an AudioWorklet:

```js
// tuner.js
import {Tuner} from 'notebend/live';

registerProcessor('tuner', class extends AudioWorkletProcessor {
	constructor({processorOptions: {module, settings}}) {
		super();
		this.tuner = new Tuner(module, sampleRate);
		this.tuner.set(settings);
		this.port.onmessage = ({data}) => this.tuner.set(data);
	}
	process([input], [output]) {
		this.tuner.process(input, output);
		return true;
	}
});
```

```js
const module = await WebAssembly.compileStreaming(fetch(liveWasm));  // the address of notebend/live.wasm
await context.audioWorklet.addModule(tunerJs);                       // and of the file above, once it's bundled
const node = new AudioWorkletNode(context, 'tuner', {
	processorOptions: {module, settings: {retune: 15, scale: [9, 11, 0, 2, 4, 5, 7]}},  // A minor
});
singer.connect(node).connect(context.destination);
node.port.postMessage({retune: 0, pitch_cents: -1200});              // changed as it plays
```

One `Tuner` is for one voice. Its settings are `retune`, `amount`, `scale`, `tuning`, `pitch_cents`, `formant_cents`,
`ensemble`, `preserve_vibrato`, `humanize`, `flex_tune` and `retune_confidence`, and
[live.d.ts](https://github.com/polywock/notebend/blob/main/bindings/node/live.d.ts) says what each does.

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
rustup target add wasm32-wasip1 wasm32-unknown-unknown
node build.js
npm install -g .
```
