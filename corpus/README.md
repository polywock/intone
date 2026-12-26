# The evaluation corpus

`notebend-eval` measures builds on this corpus. Only the two manifests are in git:
- `manifest.json`: the corpus recordings;
- `onset_truth.json`: the timed speech and its word onsets.

Everything else is local and gitignored, and may be missing from a checkout. The tests in `tests/` don't need any of it: they run on the committed clips in `testdata/`, and the tests that need local data skip with a notice when it is absent.

## Layout

| Path | What | Needed by |
|---|---|---|
| `audio/elevenlabs/` | music, speech and sound effects generated with the ElevenLabs API | `compare`, `noise-floor`, `notes-consistency`, `tempo-consistency` |
| `audio/youtube/` | Creative Commons BY vocal excerpts (kept local: never committed) | the same |
| `audio/onset-truth/{44100,48000,raw}/` | timed ElevenLabs speech at both rates, and its raw API output | `onset-truth` |
| `audio/singing-truth/molina/ATIC_DataBase_Singing/` | Molina et al. (ISMIR 2014): 38 hand-annotated recordings, CC BY-NC-ND 4.0 | `singing-truth --set molina`, `tests/singing_truth.rs` |
| `audio/singing-truth/csd/CSD/` | Children's Song Dataset (ISMIR 2020): 200 hand-annotated recordings, CC BY-NC-SA 4.0 | `singing-truth --set csd-ko` (development) and `--set csd-en` (**held out**) |
| `reference/` | the current reference build's recorded run over the corpus; the consistency checks take their input list from it | `compare`, `noise-floor`, `notes-consistency`, `tempo-consistency`, `golden --reference` |
| `reports/` | scratch output of the commands | nothing |

The singing datasets are non-commercial. Use them only for local evaluation, and never commit or redistribute them.

## Restoring a missing part

**Restore these before changing an algorithm.**
- `compare` needs `reference/`.
- A note-detection change needs both singing datasets, because CSD English is the only held-out singing set (see `eval/REFERENCE.md`).

| Missing | Restore with |
|---|---|
| `reference/` | `cargo run --release -p notebend-eval -- reference --bin .reference/notebend-vN --out corpus/reference`, with `N` the current reference (`eval/REFERENCE.md`); about 20 s. Record it in place, never elsewhere and then moved: its `run.json` holds absolute paths. |
| `audio/elevenlabs/`, `audio/onset-truth/` | `uv run tools/corpus/elevenlabs.py` and `uv run tools/corpus/onset_truth.py` regenerate whatever is missing. Both spend ElevenLabs credits: try `--dry-run` first. They need `ELEVENLABS_API_KEY` in `.env`, which is never committed. Regenerated clips are new audio, so the manifests' digests change, and a reference run recorded before no longer matches. |
| `audio/youtube/` | `uv run tools/corpus/youtube.py` fetches the excerpts again. |
| Molina | Download `ATIC_DataBase_Singing.zip` from the University of Málaga repository (record "Framework for automatic singing transcription: Database and Software", DOI 10.24310/riuma.28486), and unzip its `ATIC_DataBase_Singing/Audios` and `Groundtruth_And_SotaTranscriptions` into `audio/singing-truth/molina/ATIC_DataBase_Singing/`. |
| CSD | Download `CSD.zip` from Zenodo (https://zenodo.org/records/4916302). Zenodo may refuse automated downloads with a 403, so use a browser. Unzip its `CSD/` folder into `audio/singing-truth/csd/`, so that `CSD/english` and `CSD/korean` sit there; only `wav/` and `csv/` are read. |

`singing-truth` records a digest of the dataset files it read. A report made from a different copy of a dataset says so.
