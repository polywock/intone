# Notebend for Global Speed

Build from the Notebend root with Rust and Cargo. The browser uses the local
`staticCh/intone.wasm` asset. A normal Global Speed build needs no Rust tools.

```sh
rustup target add wasm32-unknown-unknown
cargo build --locked -p notebend-browser --profile web --target wasm32-unknown-unknown
install -m 644 target/wasm32-unknown-unknown/web/notebend_browser.wasm ../gs/staticCh/intone.wasm
cd ../gs
npm run dev
node --test tools/e2e/voice.test.mjs
```

Each audio node instantiates the compiled module once. Call `init(rate)` once
and wrap the byte offset it returns in a 256-element Float32Array over the
exported memory. A zero offset indicates an unsupported sample rate. Supply up
to 128 interleaved stereo frames, duplicating mono into both lanes. The call
`process(frames, retune, size, pitch, vibrato, choir)` replaces the samples
in place. Send silence through gaps to flush the delay. Dropping the instance
releases the processor and its buffers.

Retune at 75% immediately snaps to the nearest semitone. Above 75% the
available notes gradually narrow to a C major triad for exaggerated steps in
speech. Voice pitch moves the detected note by up to an octave either way.
Size separately moves the spectral envelope by up to half an octave. Positive
size lowers the resonances. Vibrato adds a 5.3 Hz pitch wobble. Choir adds two
slightly detuned copies. Each percentage ranges from 0 to 100 except size,
which ranges from -100 to 100. Pitch is in semitones.

The extension uses 44.1 kHz. Each active card adds 529 frames of live tuning
delay and 1024 frames of spectral processing delay (about 35 ms total).
Keeping this fixed avoids timing changes when switching presets. The input
should be one voice. All audible sources share the same pitch estimate.
