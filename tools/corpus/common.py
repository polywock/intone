"""Shared helpers for the evaluation corpus: manifest I/O, ffmpeg conversion, hashing, and the
records of the onset ground truth (`onset_truth.py` writes them, `notebend-eval onset-truth` reads them).

The corpus lives in `corpus/`. `corpus/manifest.json` is committed and records, for every clip, where
it came from (URL and license, or the generation prompt), how it was cut and converted, and the
SHA-256 of the resulting WAV. The audio itself goes to `corpus/audio/`, which is gitignored and
can be rebuilt by re-running the fetch scripts.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "corpus"
AUDIO = CORPUS / "audio"
MANIFEST = CORPUS / "manifest.json"
ONSET_TRUTH = CORPUS / "onset_truth.json"

# Initial sound classes whose first voiced sound is the word's onset. Every Chinese syllable
# starts with one (`onset_truth.initial_class`).
SONORANT_INITIALS = frozenset({"vowel", "nasal", "liquid", "glide", "sonorant_zh"})


class AcousticOnset(TypedDict):
    """The measured onset of a silence-separated island of sound, seconds from the file's start:
    where the 3 ms envelope first reaches 15 to 30 dB below the island's peak, and where YIN
    voicing starts."""
    island_start: float
    island_end: float
    peak_db: float
    energy_15: float | None
    energy_20: float
    energy_25: float | None
    energy_30: float | None
    voicing: float | None


class _AlignedWord(TypedDict):
    word: str
    char: int
    index: int
    initial: str
    after_punct: bool
    align_start: float
    align_end: float
    acoustic: AcousticOnset | None


class TruthWord(_AlignedWord, total=False):
    """One word of an onset-truth clip: its alignment, and once the truth is chosen, its truth
    time (`truth`, `None` when the alignment is rejected) and where it comes from."""
    norm_align_start: float
    context: str
    truth: float | None
    truth_source: str
    category: str


def is_gold(w: TruthWord) -> bool:
    """An acoustic onset of a word whose first voiced sound starts it."""
    return w["truth_source"] == "acoustic" and w["initial"] in SONORANT_INITIALS


def load_manifest() -> dict:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    return {"schema_version": 1, "clips": []}


def save_manifest(m: dict) -> None:
    m["clips"].sort(key=lambda c: c["id"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")


def upsert(m: dict, clip: dict) -> None:
    m["clips"] = [c for c in m["clips"] if c["id"] != clip["id"]]
    m["clips"].append(clip)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_wav(src: Path, dst: Path, *, sr: int, channels: int, start: float | None = None,
           duration: float | None = None, gain_db: float = 0.0, fade_s: float = 0.02) -> None:
    """Converts `src` to 24-bit PCM WAV at `sr` Hz with `channels` channels, optionally cutting
    `[start, start + duration)` and applying a short fade at both ends so cuts don't click."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    if start is not None:
        args += ["-ss", f"{start:.3f}"]
    if duration is not None:
        args += ["-t", f"{duration:.3f}"]
    args += ["-i", str(src)]
    filters = []
    if gain_db:
        filters.append(f"volume={gain_db}dB")
    if duration is not None and fade_s > 0:
        filters.append(f"afade=t=in:d={fade_s}")
        filters.append(f"afade=t=out:st={max(duration - fade_s, 0):.3f}:d={fade_s}")
    if filters:
        args += ["-af", ",".join(filters)]
    args += ["-ar", str(sr), "-ac", str(channels), "-c:a", "pcm_s24le", str(dst)]
    subprocess.run(args, check=True)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels:format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    return {"sr": int(s["sample_rate"]), "channels": int(s["channels"]),
            "duration_s": round(float(d["format"]["duration"]), 3)}


def record(m: dict, clip_id: str, path: Path, kind: str, source: dict, tags: list[str]) -> dict:
    info = probe(path)
    clip = {"id": clip_id, "kind": kind, "file": str(path.relative_to(CORPUS)), "sha256": sha256(path),
            **info, "tags": sorted(set(tags)), "source": source}
    upsert(m, clip)
    return clip
