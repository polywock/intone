# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Fetches Creative Commons vocal excerpts from YouTube into the evaluation corpus.

Only videos whose YouTube metadata says "Creative Commons" are used; each contributes one short
excerpt, and the manifest records URL, uploader, title and license for attribution.

    uv run tools/corpus/youtube.py            # fetch everything missing
    uv run tools/corpus/youtube.py --dry-run  # list what would be fetched
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import urllib.parse
from pathlib import Path

from common import AUDIO, load_manifest, record, save_manifest, to_wav

CC_FILTER = "EgIwAQ%3D%3D"  # YouTube search filter: Creative Commons
EXCERPT_S = 30.0
# The yt-dlp command; override with YTDLP="uvx yt-dlp@latest" when the installed one is stale.
YTDLP = shlex.split(os.environ.get("YTDLP", "yt-dlp"))

# Videos with a wrong Creative Commons label (re-uploads of commercial recordings).
BLOCKLIST = {"98W1ju1hyG8", "Kg3oWPQcL_o"}

# (tag, query, how many clips, output sample rate, channels)
QUERIES = [
    ("solo-female", "female a cappella solo singing", 4, 44100, 1),
    ("solo-male", "male a cappella solo singing", 4, 48000, 1),
    ("humming", "humming melody", 2, 44100, 1),
    ("classical", "opera aria a cappella soprano", 2, 48000, 2),
    ("folk", "traditional folk song unaccompanied singing", 3, 44100, 2),
    ("scales", "vocal warm up scales singing", 2, 48000, 1),
    ("vibrato", "singing vibrato exercise", 1, 96000, 1),
    ("child", "children singing a cappella", 1, 32000, 1),
    ("whistling", "whistling a tune", 1, 22050, 1),
    ("rap", "acapella rap verse", 1, 44100, 1),
    ("speech", "spoken word poetry reading", 1, 44100, 1),
    ("choir", "choir a cappella", 1, 48000, 2),
    ("beatbox", "beatbox solo", 1, 44100, 1),
]


def search(query: str, n: int) -> list[dict]:
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}&sp={CC_FILTER}"
    out = subprocess.run([*YTDLP, "--flat-playlist", "-J", "--playlist-end", str(n * 4), url],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out).get("entries", [])


def details(video_id: str) -> dict:
    out = subprocess.run([*YTDLP, "--skip-download", "-J", f"https://www.youtube.com/watch?v={video_id}"],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def download(video_id: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    existing = list(cache.glob(f"{video_id}.*"))
    if existing:
        return existing[0]
    subprocess.run([*YTDLP, "-q", "-f", "bestaudio", "-o", str(cache / "%(id)s.%(ext)s"),
                    f"https://www.youtube.com/watch?v={video_id}"], check=True)
    return next(cache.glob(f"{video_id}.*"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    m = load_manifest()
    used = {c["source"].get("video_id") for c in m["clips"] if c["kind"] == "youtube"}
    for tag, query, n, sr, channels in QUERIES:
        have = sum(1 for c in m["clips"] if c["kind"] == "youtube" and tag in c["tags"])
        for entry in search(query, n):
            if have >= n:
                break
            vid, dur = entry.get("id"), entry.get("duration") or 0
            if vid in used or not (45 <= dur <= 900):
                continue
            if vid in BLOCKLIST:
                continue
            try:
                info = details(vid)
            except subprocess.CalledProcessError:
                print(f"{vid}: metadata unavailable, skipped")
                continue
            license_ = info.get("license") or ""
            if "Creative Commons" not in license_:
                continue
            start = round(max(15.0, 0.3 * dur), 1)
            clip_id = f"yt-{tag}-{vid}"
            print(f"{clip_id}: {info.get('title', '')[:60]!r} ({license_})")
            if args.dry_run:
                used.add(vid)
                have += 1
                continue
            try:
                src = download(vid, AUDIO / ".cache")
            except subprocess.CalledProcessError:
                print(f"{clip_id}: download failed, skipped")
                continue
            dst = AUDIO / "youtube" / f"{clip_id}.wav"
            to_wav(src, dst, sr=sr, channels=channels, start=start, duration=EXCERPT_S)
            record(m, clip_id, dst, "youtube", {
                "video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                "title": info.get("title"), "uploader": info.get("uploader"), "license": license_,
                "excerpt_start_s": start, "excerpt_s": EXCERPT_S, "query": query,
            }, [tag])
            save_manifest(m)
            used.add(vid)
            have += 1
    save_manifest(m)


if __name__ == "__main__":
    main()
