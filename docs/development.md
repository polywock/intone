# Developing Notebend

How Notebend is built, tested and evaluated. Changing what it detects or renders follows
[eval/REFERENCE.md](../eval/REFERENCE.md); the test data is described in
[testdata/README.md](../testdata/README.md) and the local corpus in
[corpus/README.md](../corpus/README.md).

## Building

Rust 1.89 or later (stable) builds the library and the command line. CI builds and tests macOS (Apple
silicon), Linux (x86-64) and Windows (x86-64).

```
cargo build --release --locked     # produces target/release/notebend
```

### The command for Node

`bindings/node` is this crate compiled for WebAssembly (`wasm32-wasip1`) as one file with two uses, and the
JavaScript around it. `notebend.js` is the command: its options, help and errors are all this crate's.
`index.js` is a library of `notes` and `beats` for programs that decode their own audio, over the
functions in its `src/lib.rs`. `wasi.js` answers the system calls: it knows files, streams and the
clock and nothing of Notebend. `live.js` is `notebend/live`, over `bindings/live`: the live tuner by itself, small
enough for a web page and with no system calls to answer.

```
rustup target add wasm32-wasip1 wasm32-unknown-unknown
cd bindings/node
npm run build                      # notebend.wasm and live.wasm, which aren't committed
npm test                           # paths, streams, exit codes and the library
npm pack                           # the package, as someone would install it
```

Test it as the native command is tested with
`NOTEBEND_CANDIDATE_BIN=$PWD/bindings/node/notebend.js cargo test --test cli --test golden` from the root.
`tests/inputs.rs` is for the native build, as it holds the command to this library bit for bit.

### Releasing it

Set the version in `bindings/node/package.json` and the root `Cargo.toml`, commit, and push a tag of it once
CI has passed on that commit:

```
git tag v0.2.0 && git push origin v0.2.0
```

`.github/workflows/release.yml` tests it, builds it and publishes it to npm, as the tag's version.

## Repository layout

* `src/` is the `notebend` crate: the library, and the command line in `src/cli` (the `cli` feature).
* `bindings/` has a crate for each other place it runs: `node`, and `live` for `notebend/live`. Each only passes
  samples, settings and files along. What Notebend hears or renders belongs in `src/`.
* `tests/`, `testdata/`, `testkit/`, `eval/`, `corpus/` and `tools/` are for developing it.

## Library layout

The crate root holds the pipeline functions and the values they pass on; `settings`, `tempo`,
`pitch` and `wav` group the vocabulary of one step each. `notebend::cache::Cache` is the detection
cache the command line uses, and `notebend::notes_doc::notes_document` builds the `notes --json`
document. The command line is the default `cli` feature (`notebend::cli::main`, which the binary
calls): `cargo build --lib --no-default-features` builds the library without it (and without `clap`).

### Pitch correction and live audio

`src/render/retune.rs` holds the shared targeting, vibrato protection, sustain timing,
correction zone and confidence curves. The file renderer in
`src/render/curves/pitch/retune.rs` uses the detected note centers, approach marks and
the pitch track across each note. It carries the smoothed correction across joins.
Classic without expression controls keeps the original five-time-constant history.

`src/render/live/` estimates pitch from recent waveform correlation and vibrato from
the last few cycles. It shifts a shared mono or stereo delay line using overlapping
grains aligned to the estimated period. Keep heap allocation in the constructor. The
live callback and parameter changes must work without locks, I/O or heap operations.
`src/cli/stream.rs` adapts the processor to PCM pipes. See [live tuning](live.md)
for the callback contract.

## Tests

```
cargo test --release --workspace                      # about 37 s on an M-series Mac once built
cargo test --release --workspace -- --include-ignored # everything a fresh clone can run: about 43 s
```

The suite holds the build to tolerances, not to recorded bits, so it means the same on macOS, Linux
and Windows (CI runs all of it on the three) and survives legitimate last-bit differences. Two
kinds of test guard the algorithms, and are kept apart:

* **Change detectors** (golden): any change of the output fails until the golden data is
  regenerated, which happens when a reference is promoted.
* **Accuracy floors**: a regression of a measured accuracy fails, an improvement passes. Each
  floor sits just under the frozen reference's score, which is recorded next to it with its margin.

Everything below runs from a fresh clone, on the test data in `testdata/` (about 50 MB: 7 inputs
and 45 ElevenLabs clips of singing, speech, sound effects and timed speech, with their golden
data; [testdata/README.md](../testdata/README.md)):

* **Golden comparison** (`tests/golden.rs`): the build runs on the test inputs and clips of
  `testdata/cases/cases.json` (the render matrix of `notebend-eval compare` plus the 54 render cases
  of `cases.json`), and is compared with the frozen reference's results on them, kept in
  `testdata/golden/` (notes documents, musical context, render measurements; about 18 MB). The
  comparison is the harness's own code: the measurements, thresholds and noise floor of
  `notebend-eval compare` (below), so what `compare` accepts passes, on every platform. By default
  it covers the inputs and the fast clips; `--include-ignored` adds the other clips.
* **Accuracy floors** (`tests/tempo_truth.rs`, `tests/onset_truth.rs`, `tests/consistency.rs`),
  scored by the harness's own code (`notebend_eval::accuracy`): the tempo map against the
  tempo-truth **dev** set (50 synthetic scenarios: tempo, beat F, beats and downbeats right, beat
  offsets, and the scenarios with words); note onsets against the committed timed speech (recall,
  |error| median and p95 and extra notes per word, for the onset at -20 dB and at voicing); and the
  notes and the tempo map of the committed clips under a speed change, leading silence, a noise lead
  and a trim (note start F at 12 ms, pitch pairs more than 50 cents apart, tempo and beats kept).
  The held-out sets (tempo truth, CSD English) are never run by a test.
* **Effects** (`tests/effects.rs`): each effect on a synthetic scenario, rendered through the
  library and measured against what the generator put into the signal: `--de-ess` must turn each
  "s" down by the strength asked for (6 dB at 50 %, 20 dB and more at 100 %) and leave each "sh" and
  each note within 0.1 dB; `--contour` must put each note of a scale at its share of the distance
  from the median pitch, or from a centre given (within 1 cent kept, 6.5 as a monotone, 12
  mirrored); `--formant-follow` must
  render exactly what the same formant shifts render when given note by note, move the spectral
  envelope of each note it shifts upwards that far, and keep every pitch; `--pitch-transition`
  must make a 200-cent step of the pitch shift between joined notes take its share of the usual
  time (within 15 %), and none at 0; `--vibrato` must add its depth (within 8 %) at its rate (within
  5 %) to four-second notes, nothing in their first 0.17 s, and nothing to staccato notes;
  `--arpeggio` must put every eighth-note step of three held notes on its tone of A major (within
  8 cents; a third and a fifth above, below, or up and back), and leave staccato notes alone. The
  added voices are measured in the render minus the render without them: `--harmony` must sing
  the scale's third above or below each note of a scale (within 5 cents) at its level (half is
  6 dB down) and be silent over every sibilant; `--double` must lie 1 to 15 cents above the lead
  at its level; `--sub` must sing one octave under a sustained melody (within 5 cents) and two
  under (within 15, the tracker's reach at 55 Hz), about as loud as the lead at 100 % (within
  3 dB), and keep the lead's formants (within 80 cents, where a tape slowed down an octave moves
  them 1200); `--bloom` must silence the double in notes detected as short, halve it at 50 %,
  and on four-second notes cost nothing after 0.5 s and 10 dB or more in the first 0.1 s.
  `--retune 0` must turn slides of 5 to 7 semitones into steps (at least 45 % of each slide
  within 10 cents of a semitone, against 18 % as sung; in a key given, the key's tones), put
  every note of a melody sung 35 cents sharp within 6 cents of the grid, at once and in 200 ms,
  and keep of a 5.4 Hz vibrato nothing at 0 ms, 55 to 80 % at 30 ms and 90 % or more at 200 ms.
  With a wide vibrato, Modern holds the note and Classic crosses to its neighbor.
  The tests measure the fraction of vibrato retained at different speeds, the attack
  and sustain under Humanize, and the width of the Flex Tune correction zone.
  The pitch curve tests check confidence against known reliability levels.
  `--gate 1/8:100:50` must leave the first half of each eighth within 0.5 dB and put its second
  half 40 dB or more down (8 dB at a depth of 60), and `--gate 1/8` the same with only the last
  30 % off; `--wobble 300:0.37` must raise the spectral envelope of each
  note that falls near a crest of the sine as far as the sine says (as `--formant-follow` is
  measured), lower it near a trough, and keep every pitch within 0.5 cents. `--ring 0.5` must read
  an octave under each note (within 10 cents) at its level (within 1 dB), `--ring 2` on the note
  (within 5), the same an octave under a note pitch edit, and `--ring` at 0 % change nothing.
  `--freeze 0.5` must keep the length and the first 0.4 s of each four-second note (within 1
  cent), hold the rest still (2 cents, where it moves 30 or more as sung; level within 0.5 dB),
  and end it as sung (within 3 dB).
  `--scatter 2` must move every note of an F major melody by 1 to 4 semitones onto F major, the
  same in every render, and `--scatter 2:40` about 40 % of them.
  With `--approach correct` the second half of each slide is on the semitones (median within 12
  cents); with `keep` it stays a slide (median 20 cents or more off them) into notes on their
  tones; `auto` is the one at once and the other at 50 ms.
  `--voice-size` and `--vowel-guard` must render what the formant shifts they stand for render
  when given note by note (worked out again from the notes document), and change nothing where
  there is nothing to do.
* **Live tuning** (`tests/live.rs`, `tests/live_alloc.rs`) measures the audio with an
  independent YIN tracker on synthetic tones, a vowel and the wide-vibrato music clip.
  It also checks block boundaries, channel phase, latency, resets, confidence on a noisy
  tone, parameter changes and zero heap operations in the callback.
* **Synthetic ground truth** (`tests/truth.rs`): the 20 synthetic scenarios of `testkit::synth`
  (generated, no data files), scored against their exact truth and held to absolute floors: note
  F-measure, onset and pitch errors, tuning, the key on the clear-key scenarios, the BPM on the
  rhythmic ones, and what each render does (a pitch shift lands within a few cents of the request
  and of the true f0, the identity render nulls against its input, vibrato and drift removal,
  pitch correction, quantizing toward the grid, leveling). The floors, with the scores they come
  from, are in that file's `floors` module.
* **Command line** (`tests/cli.rs`, `tests/inputs.rs`, `tests/cache.rs`): JSON documents and their
  keys, exit codes, output formats, the cache shared between processes, and on each test input the
  notes document equal to the library's detection and every render case served from the cache.
* **Unit tests** (each module's `tests`): kernels and stages checked by known values, invariants,
  round trips and agreement with straightforward reference implementations.
* **Stage tests** (`src/stage_tests/`): every stage of the pipeline and of the tempo tracker on each
  of the seven test inputs of `cases.json` (not its clips), checked for the shape and the
  invariants its consumers rely on.

A test whose input is slow is `#[ignore]`d with a reason; `--include-ignored` runs it (CI does).

**With the local corpus.** Two more accuracy tests need data that is not in git; without it they
print why they checked nothing and pass:

* `tests/onset_truth.rs` also scores the full local onset truth (`corpus/onset_truth.json`, 72
  clips at 44.1 and 48 kHz; `NOTEBEND_CORPUS_DIR` overrides the corpus directory);
* `tests/singing_truth.rs` scores hand-annotated singing on the development sets, Molina and CSD
  Korean (COnPOff, COnP, COn, merged, split and spurious notes, octave errors; the CSD one is
  `#[ignore]`d, about 6 s); the datasets are non-commercial and local
  (`corpus/audio/singing-truth/`, or `NOTEBEND_MOLINA_DIR` and `NOTEBEND_CSD_DIR`).

`NOTEBEND_CANDIDATE_BIN=<binary>` points the command-line, golden, ground-truth and accuracy tests at another
binary (a deliberately broken build, or the reference itself, which passes them all). Test helpers
shared by the unit and integration tests live in `testkit/`, a workspace member that is not
published; [testdata/README.md](../testdata/README.md) describes the test data and how to regenerate the clips, the onset
subset and the golden data.

## Evaluation harness

`eval/` (`notebend-eval`, not published) checks that a build stays measurably comparable to the frozen
reference build (tag `reference-v1`, binary `.reference/intone-v1`; [eval/REFERENCE.md](../eval/REFERENCE.md)
describes it), and that it is right where the right answer is known.
How an algorithm change is judged is in [eval/REFERENCE.md](../eval/REFERENCE.md) ("Changing an algorithm"); the local
corpus, and how to restore its missing parts, is in [corpus/README.md](../corpus/README.md).
It drives both builds through their command lines, over the corpus (`corpus/manifest.json`), the
inputs of `testdata/cases/cases.json`, and 20 synthetic singing scenarios with exact ground truth
(`testkit::synth`), each rendered with a matrix of ten edits:

```
cargo build --release
cargo run --release -p notebend-eval -- reference --bin .reference/intone-v1 --out corpus/reference
cargo run --release -p notebend-eval -- compare --reference corpus/reference \
    --candidate-bin target/release/notebend --out corpus/reports/candidate
cargo run --release -p notebend-eval -- truth --bin target/release/notebend \
    --out corpus/reports/truth --reference corpus/reference
cargo run --release -p notebend-eval -- noise-floor --bin .reference/intone-v1 \
    --reference corpus/reference --out corpus/reports/noise-floor
```

* `reference` runs `notes --json` and the render matrix and keeps every output (about 5 GB for the
  current corpus, in about 30 s), plus `truth.md`, the reference's own scores against the ground truth.
* `compare` runs the candidate on the same inputs and writes `report.md` (failures and the worst cases
  first) and `report.json`. It checks detection (notes matched by overlap: boundary, pitch and flag
  differences, decision flips, and the share of the timeline that agrees), the musical context, the
  renders (band log-spectral distance, f0 through an independent YIN tracker, loudness, length, and a
  null test where the edit keeps the phase), each edit's intent (`--pitch 3` must raise f0 by
  300 cents, `--modulation 0` must remove the vibrato, …) and the ground truth. Exit status 1 means
  a threshold failed; `eval/thresholds.toml` holds every limit with its rationale.
* `truth` scores one build's detection against the synthetic ground truth (note F-measure, pitch
  error, sibilant overlap, tuning), and with `--reference` holds it to the reference's scores.
* `noise-floor` measures how far the reference disagrees with *itself*: it runs the reference on
  copies of every input changed imperceptibly (decoded by the library, then TPDF dither at
  −100 dBFS RMS, as float WAVE; 9 seeds, the last two held out; plus a control with no change, which
  must be identical, a +0.001 dB gain, held out, and a one-sample leading pad, reported only) and
  compares each run with the recorded one by the same code as
  `compare`. It writes `noise_floor.json` (every check's value per input and run) into the
  reference directory, and the compact `eval/noise_floor_summary.json`, which is committed: the
  provenance of the two-tier verdict. It takes about 10 minutes and deletes the perturbed inputs
  and renders as it goes.
* `--only TEXT` restricts `reference`, `compare` and `noise-floor` to inputs whose id contains
  `TEXT` (`synth.`, `corpus.music`, …).

**The verdict is two-tier** (`eval/thresholds.toml` states the rule in full). Under −100 dBFS of
dither the reference itself changes the key of about 40 of the 157 inputs, the tempo map of about
30, the tuning of about 40, flips about 120 notes, and moves the f0 of renders by more than 3 cents
(p95) on about 65 inputs. Holding a candidate to zero such changes measures the reference's
fragility, not the candidate. So `compare` sorts every check into a tier:

* *hard* (exit codes, the cache, and the ground truth of the synthetic scenarios, which `compare`
  scores itself): always the absolute limit; this is the cap that keeps a regression from hiding in
  the noise floor;
* *decision* (key, tuning, the tempo map, note decisions, and the intent checks that follow the
  detected tempo or key), grouped by the decision they follow;
* *quality* (render spectra, f0, voicing, loudness, length, null tests, the other intents).

A check is held to its absolute limit where the reference never fails it under perturbation. Elsewhere a failure
is *tolerated* when the reference fails the same decision group (or quality check) on that input
under at least one calibration seed, and tolerated failures are counted per class: on no more
inputs than the reference's worst seed, ×1.25 + 1, and on no more inputs that the reference never
failed than a held-out seed finds (leave-one-out), ×1.25 + 1. Pooled counts and tails get the same
margin over their noise floor; the pooled medians of the render metrics stay absolute and tight
(they catch a general degradation: a 5-cent error moves the median f0 difference from 0.006 to
5 cents). `report.md` lists the tolerated checks and the budgets; `compare --strict` uses the
absolute limits alone, and a noise floor measured on another reference binary is ignored.

`notebend-eval golden [--bin <reference-binary>] [--reference <run-dir>]` writes the golden data of
the tests from a reference build (by default the frozen one; [testdata/README.md](../testdata/README.md) has the details), and
`notebend-eval golden-compare --candidate-bin <binary> --out <dir>` runs the golden comparison of
the tests from the command line (`--strict`: absolute limits alone).

`notebend-eval singing-truth --bin <binary> [--bin ...] [--baselines] --out <dir>` scores note
boundaries in real singing, which the synthetic truth cannot: each build's sung notes (`notes --json
--no-cache`; neither silent nor wholly sibilant) against the hand-annotated notes of Molina et al.'s
dataset (ISMIR 2014; 38 recordings of children and untrained adults, 2154 notes; CC BY-NC-ND 4.0, so
it stays local, in `corpus/audio/singing-truth/molina/ATIC_DataBase_Singing`, or `--data <dir>`).
It reports mir_eval's note measures (COnPOff, COnP and COn, at 50 ms and at 20 ms onset
tolerance, notes paired by a maximum one-to-one matching), the matched notes' onset, offset and pitch
errors, and Molina's error categories (only-bad-onset/pitch/offset, split, merged, spurious, missed),
per recording and pooled per singer group two ways (over all notes, and the mean over recordings),
with Notebend's notes taken whole and without their sibilant head and tail (the annotators put an
onset where the voicing starts). `--baselines` adds the three published systems whose
transcriptions come with the dataset; each later `--bin` is compared with the first, recording by
recording, with 90 % bootstrap intervals; `report.md` records the digest of the dataset's files.
`--set csd-ko` and `--set csd-en` score the Korean and the English half of the Children's Song
Dataset instead (Choi et al., ISMIR 2020; 50 songs each, each in two keys, by one professional
singer; CC BY-NC-SA 4.0, local in `corpus/audio/singing-truth/csd/CSD`), grouped by key. CSD was
annotated for singing synthesis: its notes touch and its pitches are the score's integer MIDI notes,
so COnP and COn are its meaningful measures and its offsets are indicative only; it has no
published systems' transcriptions, so `--baselines` is Molina's alone.
`uv run tools/corpus/singing_truth_mir_eval.py <dir>/report.json` scores every transcription of a
report again with mir_eval itself and fails on any difference over 1e-9.

`notebend-eval onset-truth --bin <binary> [--bin ...] --out <dir> [--truth FILE] [--root DIR]`
scores note onsets against timed speech (`corpus/onset_truth.json` by default, or the subset
committed with the tests, `testdata/cases/onset_truth.json` with `--root testdata --rates 44100`),
and compares each later build with the first, truth by truth: the truths only one matches, the
onsets that moved closer or farther, and the mean change of |error| with a 90 % bootstrap interval
over clips.

`cargo test -p notebend-eval` runs the harness end to end on two scenarios: a build compared with
itself must show no difference at all, a build 0.5 dB louder must fail, and a noise floor measured
on the build must pass its own perturbed runs (calibration and held out) while candidates 0.5 dB
louder, 5 cents sharp or with a 50-cent formant shift still fail.
