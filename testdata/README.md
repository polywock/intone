# Test data

About 50 MB in all: 33 MB of audio and 18 MB of golden data.

* `audio/`: the input recordings: the seven test inputs, and 45 ElevenLabs clips as FLAC
  (`audio/elevenlabs/`, `audio/onset-truth/`; [below](#the-elevenlabs-clips)). Eight of them can't be
  shared and are [local](#what-isnt-here).
  `cases/cases.json` lists each one with its SHA-256 and whether its per-input tests run by default
  (`fast`; the others are `#[ignore]`d as slow, and `--include-ignored` runs them).
* `cases/`: test cases. `cases.json` lists the `inputs`, the `clips` and the render cases (CLI
  arguments), `edits/` holds the edits files the render cases use, and `timelines/` holds
  `--given-timeline` documents. A render case is named for what it asks (`pitch_up3`,
  `leveling_loud50`, `flags_drift0` for `--drift 0` with the input's timeline); the name is also the
  stem of its edits file and of its golden render (`case.pitch_up3`). `onset_truth.json` is the
  onset truth of the timed clips.
* `golden/`: the frozen reference's results on the inputs and clips (`tests/golden.rs` compares the
  build with them).

Nothing here pins exact bits: the tests hold the build to tolerances, so they mean the same on every
platform.

## Two kinds of test

* **Change detectors**: `tests/golden.rs` compares the build with the reference's recorded results
  (below). Any change of the output fails it until the golden data is regenerated, which is done
  when a reference is promoted.
* **Accuracy floors**: `tests/truth.rs` (synthetic notes and renders), `tests/tempo_truth.rs`
  (synthetic tempo truth, dev set), `tests/onset_truth.rs` (the timed clips), `tests/consistency.rs`
  (the other clips under speed changes, shifts, noise leads and trims), and, with local data only,
  `tests/singing_truth.rs`. A regression fails them, an improvement passes; each floor sits just
  under `reference-v1`'s score, which its file records with the margin and where the margin comes
  from. Raise a floor when a promotion improves its score.

## What isn't here

Eight recordings may be used and not shared as files, so they're in `audio/local/`, which git ignores:
three inputs from Pixabay (`girl_humming`, `man_nonsense`, `squeeky_alien`) and the five sound effects
(`sfx_*`). `cases.json` marks each `local`, with its source and why. Where one is missing its tests check
nothing and say so; any other missing file fails. The golden data covers them, as it holds measurements and
no audio. The other voices, `arabella` and `miguel`, are ElevenLabs speech, signed so inside the file.

To have them again, download the Pixabay ones by the file names in `cases.json`, and see
[Regenerating the clips](#regenerating-the-clips-and-the-onset-subset) for the sound effects.

## The ElevenLabs clips

Made with the ElevenLabs API for the local corpus (`corpus/manifest.json`, `corpus/onset_truth.json`)
and copied here, but for the sound effects, so the accuracy tests run from a fresh clone. **Licence**: generated on the
repository owner's ElevenLabs plan; the owner confirmed that the plan permits committing the
output to this repository. Nothing else of the corpus may be committed: not the YouTube clips, nor
the singing datasets (non-commercial licences), nor `corpus/reference`.

They are `cases.json`'s `clips`, apart from its `inputs`: the per-input tests (`tests/inputs.rs`),
the golden data and the accuracy tests cover both, the library's own unit and stage tests (`src/`)
the seven inputs only. Each clip records its `provenance`: the corpus clip it was made from and its
SHA-256, the ElevenLabs endpoint, the prompt (music, sound effects) or the text, voice and model
(speech), any excerpt, and the licence note.

* **Singing** (10 music clips and one sung TTS clip): female and male solo voices, legato, fast
  runs, wide vibrato, staccato and a rhythmic shanty (tempo), humming, Tuvan throat singing
  (overtones over a drone) and a hymn in a reverberant church (stereo); none has accompaniment, as
  none in the corpus does. Each music clip is its first 10 s (cut sample-exact, with a 20 ms
  linear fade-out).
* **Speech** (9): Mandarin and Cantonese (tonal), French, Spanish, Danish, English with an Indian
  accent, a husky low voice, a whisper and fast speech.
* **Sound effects** (5): room tone (no pitch and no tempo), applause (noise), door knocks (no
  pitch), a violin with vibrato, a small choir (several voices).
* **Timed speech** (20): clips of `corpus/onset_truth.json`, 44.1 kHz, covering its styles (words,
  phrases, plosives, continuous speech, sung syllables), its models and voices, and French, Spanish,
  German, Italian and Mandarin: 140 gold onsets (19 more of voiced plosives, 37 alignment-derived).
  `cases/onset_truth.json` is their truth, in the schema of `corpus/onset_truth.json` with its gold
  rule unchanged: the same records, `files` holding the committed copy (its path relative to
  `testdata/`, its SHA-256 and its input name).

Rates are the clips' own (16 to 96 kHz), 24-bit like the corpus WAVs. FLAC is lossless and has no
encoder delay: Notebend detects every whole clip exactly as its corpus WAV, so the onset truth
holds to the sample.

| clip | kind | source | rate, channels | duration | size | excerpt |
|---|---|---|---|---|---|---|
| `music_acappella_female` | music | `/v1/music` | 44.1 kHz | 10.00 s | 885 KB | first 10 s |
| `music_acappella_male` | music | `/v1/music` | 48 kHz | 10.00 s | 865 KB | first 10 s |
| `music_legato_vocalise` | music | `/v1/music` | 96 kHz | 10.00 s | 1067 KB | first 10 s |
| `music_fast_runs` | music | `/v1/music` | 48 kHz | 10.00 s | 932 KB | first 10 s |
| `music_vibrato_wide` | music | `/v1/music` | 48 kHz | 10.00 s | 817 KB | first 10 s |
| `music_stereo_church` | music | `/v1/music` | 48 kHz, stereo | 10.00 s | 1722 KB | first 10 s |
| `music_throat_singing` | music | `/v1/music` | 44.1 kHz | 10.00 s | 577 KB | first 10 s |
| `music_pop_staccato` | music | `/v1/music` | 48 kHz | 10.00 s | 885 KB | first 10 s |
| `music_baritone_sea_shanty` | music | `/v1/music` | 48 kHz | 10.00 s | 947 KB | first 10 s |
| `music_humming_tune` | music | `/v1/music` | 22.05 kHz | 10.00 s | 397 KB | first 10 s |
| `tts_sings_male` | tts | `/v1/text-to-speech`, eleven_v3 | 48 kHz | 7.60 s | 592 KB | whole |
| `tts_mandarin` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 7.89 s | 557 KB | whole |
| `tts_cantonese` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 22.05 kHz | 4.46 s | 207 KB | whole |
| `tts_french` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 3.53 s | 280 KB | whole |
| `tts_spanish` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 4.55 s | 349 KB | whole |
| `tts_danish` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 48 kHz | 4.50 s | 360 KB | whole |
| `tts_indian` (fast) | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 16 kHz | 4.23 s | 158 KB | whole |
| `tts_husky` | tts | `/v1/text-to-speech`, eleven_multilingual_v2 | 32 kHz | 5.06 s | 301 KB | whole |
| `tts_whisper` | tts | `/v1/text-to-speech`, eleven_v3 | 44.1 kHz | 7.84 s | 647 KB | whole |
| `tts_fast` | tts | `/v1/text-to-speech`, eleven_flash_v2_5 | 48 kHz | 10.12 s | 780 KB | whole |
| `sfx_room_tone` | sfx | `/v1/sound-generation` | 44.1 kHz | 5.00 s | 297 KB | whole |
| `sfx_applause` | sfx | `/v1/sound-generation` | 44.1 kHz | 5.00 s | 435 KB | whole |
| `sfx_knocks` (fast) | sfx | `/v1/sound-generation` | 44.1 kHz | 5.00 s | 254 KB | whole |
| `sfx_violin` | sfx | `/v1/sound-generation` | 48 kHz | 8.00 s | 698 KB | whole |
| `sfx_choir_ooh` | sfx | `/v1/sound-generation` | 48 kHz | 6.00 s | 477 KB | whole |
| `onset_words_v2_george` | timed speech (words, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 8.62 s | 549 KB | whole |
| `onset_words_v3b_alice` | timed speech (words, en) | `/v1/text-to-speech`, eleven_v3 | 44.1 kHz | 8.76 s | 600 KB | whole |
| `onset_words_flash_alice` | timed speech (words, en) | `/v1/text-to-speech`, eleven_flash_v2_5 | 44.1 kHz | 6.85 s | 475 KB | whole |
| `onset_words_fast_lily` | timed speech (words, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 9.96 s | 623 KB | whole |
| `onset_words_slow_alice` | timed speech (words, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 8.80 s | 600 KB | whole |
| `onset_phrases1_sarah` | timed speech (phrases, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 9.50 s | 610 KB | whole |
| `onset_phrases2_bill` | timed speech (phrases, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 11.54 s | 704 KB | whole |
| `onset_phrases3_lily` | timed speech (phrases, en) | `/v1/text-to-speech`, eleven_v3 | 44.1 kHz | 10.92 s | 763 KB | whole |
| `onset_plosives1_george` | timed speech (plosives, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 8.15 s | 526 KB | whole |
| `onset_plosives2_jessica` | timed speech (plosives, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 10.01 s | 616 KB | whole |
| `onset_continuous1_brian` | timed speech (continuous, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 7.46 s | 503 KB | whole |
| `onset_continuous2_sarah` | timed speech (continuous, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 8.29 s | 621 KB | whole |
| `onset_sung1_v3_george` | timed speech (sung, en) | `/v1/text-to-speech`, eleven_v3 | 44.1 kHz | 8.76 s | 555 KB | whole |
| `onset_sung3_v3_jessica` | timed speech (sung, en) | `/v1/text-to-speech`, eleven_v3 | 44.1 kHz | 10.28 s | 717 KB | whole |
| `onset_sung_v2_alice` | timed speech (sung, en) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 9.13 s | 564 KB | whole |
| `onset_fr1_camille` | timed speech (words, fr) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 10.33 s | 648 KB | whole |
| `onset_es3_diego` | timed speech (words, es) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 8.38 s | 476 KB | whole |
| `onset_de13_lukas` | timed speech (words, de) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 7.83 s | 500 KB | whole |
| `onset_it14_alice` | timed speech (words, it) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 9.96 s | 685 KB | whole |
| `onset_zh15_shanshan` | timed speech (words, zh) | `/v1/text-to-speech`, eleven_multilingual_v2 | 44.1 kHz | 7.27 s | 413 KB | whole |

`tts_indian` and `sfx_knocks` are fast: their per-input tests and their golden comparison run by
default, the other clips' with `--include-ignored`.

### Regenerating the clips and the onset subset

From the local corpus (its audio is gitignored), with `flac` installed:

```
uv run tools/corpus/testdata_clips.py
```

It writes the FLACs, the `clips` of `cases.json` and `cases/onset_truth.json`; its lists say which
clips. The FLAC bytes depend on the `flac` version (its vendor string), so a new version changes
the SHA-256s: regenerate the golden data afterwards. Run on the corpus it was made from, it
reproduces the committed files byte for byte.

## The golden data

The frozen reference build (`.reference/intone-v1`, tag `reference-v1`; see `eval/REFERENCE.md`)
run on the inputs and clips of `cases.json`, reduced to what the evaluation harness measures
(`eval/src/golden/`):

* `golden/reference.json`: the reference binary's digest and version, `compare`'s render matrix, and
  per input the outcome of every command (exit codes, the cache check, PCM digests, lengths,
  formats), the integrated loudness of each render and the reference's own intent scores;
* `golden/notes/<input>.json`: the reference's `notes --json` documents (notes and musical context:
  key, tuning, tempo map), without the `source` path. They are in the reference's layout (schema 2);
* `golden/measures/<input>.bin`: per render, the YIN f0 track and the 1/3-octave band energies of
  every STFT frame (the measurements of `compare`'s f0 and band log-spectral distance checks), as
  delta-coded varints: band energies in 1/32-dB steps, f0 to 0.001 cent, times to 10 us.

The renders are `compare`'s matrix (ten cases) plus every render case of `cases.json`; an input
longer than 60 s (`girl_humming`) keeps its detection only. About 18 MB in all (562 renders of 52
inputs), no audio.

`tests/golden.rs` runs the build on the inputs and clips as `notebend-eval compare` runs a candidate
and applies `compare`'s checks with its thresholds (`eval/thresholds.toml`) and noise floor
(`eval/noise_floor_summary.json`). By default it covers the seven inputs and the fast clips (about
4 s); the other clips are an `#[ignore]`d test of their own (about 5 s more). The noise floor covers
the inputs and the clips, which are part of the recorded reference run (`corpus/reference`, as
`cases.*`) it was measured on. What needs the reference's samples is left out: the null tests of the phase-locked renders against
the reference's, and the bin-level LSD diagnostic. The identity render is still nulled against its
own input (`identity.input_*`), which needs no reference. And since `compare`'s pooled limits are
calibrated on the whole corpus, a pooled check that fails on these seven inputs is computed again
without the inputs where the noise floor tolerates the decision it pools (see
`golden::pooled_without_tolerated`).

The golden data changes only with the reference, the inputs or the render cases. One command
regenerates it, from any reference build. Record it on macOS on Apple silicon, where the committed
data was recorded: the binary differs between platforms in the last bits (`eval/REFERENCE.md`).

```
cargo run --release -p notebend-eval -- golden [--bin <reference-binary>] [--reference <run-dir>]
```

* with neither option, it runs the frozen reference, `.reference/intone-v1`, on the test inputs;
* `--bin <binary>` runs another reference build instead (say, a promoted build);
* `--reference <run-dir>` takes the detections and renders from a recorded reference run (written
  by `notebend-eval reference`, with the `cases.*` inputs, e.g. `corpus/reference`); its binary is
  the one its `run.json` names, unless `--bin` names it (it must be the same binary). The run must
  have every input and clip, as `corpus/reference` does.

The binary also renders the `cases.json` cases (a reference run does not have them) and must still
detect what a recorded run holds. `golden/reference.json` records which binary produced the data:
its file name, SHA-256 and `--version`, as `run.json` and `eval/noise_floor_summary.json` do. The
noise floor applies only when it was measured on that same binary; after promoting a new reference,
measure it again (`notebend-eval noise-floor`), or the golden comparison, like `compare`, holds every
check to its absolute limit (and `tests/golden.rs` reports the mismatch). Both ways of recording
the frozen reference give byte-identical files.

A build is compared with the golden data by `cargo test --release --test golden`, or by
`notebend-eval golden-compare --candidate-bin <binary> --out <dir>` (report in `<dir>/report.md`).
