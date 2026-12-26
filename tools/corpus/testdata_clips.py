"""Makes the ElevenLabs clips committed with the tests (`testdata/audio/elevenlabs/`,
`testdata/audio/onset-truth/`) from the local corpus, and registers them: the `clips` of
`testdata/cases/cases.json`, and the onset truth of the timed ones, `testdata/cases/onset_truth.json`.

* The corpus clips of `corpus/manifest.json` listed below: a music clip longer than 10.5 s is cut to
  its first 10 s (sample-exact, 24-bit like its source, with a 20 ms linear fade-out); the others
  are whole.
* The timed speech of `corpus/onset_truth.json` listed below: its 44.1 kHz copy, whole; the subset
  keeps the clips' records as they are, with `files` holding that copy alone (its path relative to
  `testdata/`, the FLAC's SHA-256, and its input name in `cases.json`).

Every file is FLAC (`flac -8`, lossless: Notebend detects a whole clip exactly as its corpus WAV).
The FLAC bytes, and so the SHA-256s in `cases.json`, depend on the `flac` version (its vendor
string); after regenerating, regenerate the golden data too (`testdata/README.md`).

    uv run tools/corpus/testdata_clips.py [--corpus corpus] [--testdata testdata]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import wave
from pathlib import Path

from common import CORPUS, ROOT

EXCERPT_S = 10.0
FADE_S = 0.02
LICENCE = ("Generated with the ElevenLabs API on the repository owner's plan; the owner confirmed that the plan "
           "permits committing the output to this repository.")
LOCAL_LICENCE = ("Generated with the ElevenLabs API on the repository owner's plan. The terms for sound effects don't "
                 "allow sharing the file by itself, so it stays out of the repository.")

MUSIC = ["music-acappella-female", "music-acappella-male", "music-legato-vocalise", "music-fast-runs",
         "music-vibrato-wide", "music-stereo-church", "music-throat-singing", "music-pop-staccato",
         "music-baritone-sea-shanty", "music-humming-tune"]
TTS = ["tts-sings-male", "tts-mandarin", "tts-cantonese", "tts-french", "tts-spanish", "tts-danish",
       "tts-indian", "tts-husky", "tts-whisper", "tts-fast"]
SFX = ["sfx-room-tone", "sfx-applause", "sfx-knocks", "sfx-violin", "sfx-choir-ooh"]
TIMED = ["words-v2-george", "words-v3b-alice", "words-flash-alice", "words-fast-lily", "words-slow-alice",
         "phrases1-sarah", "phrases2-bill", "phrases3-lily", "plosives1-george", "plosives2-jessica",
         "continuous1-brian", "continuous2-sarah", "sung1-v3-george", "sung3-v3-jessica", "sung-v2-alice",
         "fr1-camille", "es3-diego", "de13-lukas", "it14-alice", "zh15-shanshan"]
# Clips whose per-input tests run by default (the short ones).
FAST = {"tts_indian", "sfx_knocks"}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def excerpt(src: Path, dst: Path) -> dict:
    """The first EXCERPT_S seconds of `src` (24-bit WAV) into `dst`, with a linear fade over the last
    FADE_S."""
    with wave.open(str(src)) as w:
        p = w.getparams()
        assert p.sampwidth == 3, f"{src}: not 24-bit"
        n = int(round(EXCERPT_S * p.framerate))
        raw = w.readframes(n)
    ch = p.nchannels
    fade = int(round(FADE_S * p.framerate))
    frames = len(raw) // (3 * ch)
    assert frames == n, f"{src}: shorter than {EXCERPT_S} s"
    out = bytearray(raw)
    for k in range(frames - fade, frames):
        g = (frames - 1 - k) / fade
        for c in range(ch):
            o = 3 * (k * ch + c)
            v = int.from_bytes(raw[o:o + 3], "little", signed=True)
            out[o:o + 3] = int(round(v * g)).to_bytes(3, "little", signed=True)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(3)
        w.setframerate(p.framerate)
        w.writeframes(bytes(out))
    return {"start_s": 0.0, "duration_s": EXCERPT_S, "frames": n, "fade_out_s": FADE_S}


def flac(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["flac", "-s", "-8", "-f", "--no-padding", "-o", str(dst), str(src)], check=True,
                   stderr=subprocess.DEVNULL)
    subprocess.run(["flac", "-s", "-t", str(dst)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--testdata", type=Path, default=ROOT / "testdata")
    args = ap.parse_args()
    corpus, td = args.corpus, args.testdata
    manifest = {c["id"]: c for c in json.loads((corpus / "manifest.json").read_text())["clips"]}
    truth = json.loads((corpus / "onset_truth.json").read_text())
    timed = {c["id"]: c for c in truth["clips"]}
    clips, subset = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for cid in MUSIC + TTS + SFX:
            c = manifest[cid]
            assert c["kind"].startswith("elevenlabs-"), f"{cid}: not an ElevenLabs clip"
            src = corpus / c["file"]
            assert sha256(src) == c["sha256"], f"{cid}: {src} changed"
            cut = None
            if c["duration_s"] > EXCERPT_S + 0.5:
                cut = excerpt(src, Path(tmp) / f"{cid}.wav")
                src = Path(tmp) / f"{cid}.wav"
            local = c["kind"] == "elevenlabs-sfx"
            dst = td / "audio" / ("local" if local else "elevenlabs") / f"{cid}.flac"
            flac(src, dst)
            s = c["source"]
            prov = {"corpus": "manifest", "corpus_id": cid, "kind": c["kind"], "endpoint": s["api"]}
            prov.update({k: s[k] for k in ("prompt", "text", "voice_id", "model", "length_ms", "duration_s") if k in s})
            prov.update({"tags": c["tags"], "corpus_sha256": c["sha256"], "excerpt": cut or "the whole clip",
                         "licence": LOCAL_LICENCE if local else LICENCE})
            name = cid.replace("-", "_")
            clips.append({"name": name, "audio": str(dst.relative_to(td)), "sha256": sha256(dst),
                          "fast": name in FAST, "provenance": prov, **({"local": True} if local else {})})
        for cid in TIMED:
            t = timed[cid]
            f = t["files"]["44100"]
            src = corpus / f["file"]
            assert sha256(src) == f["sha256"], f"{cid}: {src} changed"
            dst = td / "audio" / "onset-truth" / f"{cid}.flac"
            flac(src, dst)
            name = "onset_" + cid.replace("-", "_")
            prov = {"corpus": "onset_truth", "corpus_id": cid, "kind": "elevenlabs-tts", "endpoint": t["source"]["api"],
                    "text": t["text"], "voice": t["voice"], "voice_id": t["voice_id"], "model": t["model"],
                    "language": t["language"], "style": t["style"], "speed": t["speed"],
                    "output_format": t["source"]["output_format"], "seed": t["source"]["seed"],
                    "made": "the raw 48 kHz PCM padded by 0.5 s and resampled to 44.1 kHz, 24-bit "
                            "(tools/corpus/onset_truth.py)",
                    "corpus_file": f["file"], "corpus_sha256": f["sha256"], "excerpt": "the whole clip",
                    "licence": LICENCE}
            digest = sha256(dst)
            clips.append({"name": name, "audio": str(dst.relative_to(td)), "sha256": digest,
                          "fast": name in FAST, "provenance": prov})
            subset.append({**t, "files": {"44100": {**f, "file": str(dst.relative_to(td)), "sha256": digest,
                                                    "input": name}}})
    cases_path = td / "cases" / "cases.json"
    cases = json.loads(cases_path.read_text())
    cases["clips"] = clips
    cases_path.write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n")
    doc = {"schema_version": truth["schema_version"],
           "description": "A subset of corpus/onset_truth.json for the permanent tests (tests/onset_truth.rs), in its "
                          "schema: the same clips and words, with `files` holding the 44.1 kHz copy only, committed "
                          "as FLAC (`file` relative to testdata/, `sha256` of the FLAC, `input` its name in "
                          "cases.json). Regenerate it with the clips (testdata/README.md). " + truth["description"],
           "truth_definition": truth["truth_definition"], "clips": subset}
    (td / "cases" / "onset_truth.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(clips)} clips ({len(subset)} timed) in {td}")


if __name__ == "__main__":
    main()
