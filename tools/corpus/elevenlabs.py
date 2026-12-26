# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Generates speech, sound effects and short sung clips with the ElevenLabs API for the corpus.

Reads ELEVENLABS_API_KEY from the environment or from `.env` at the repo root. Each generated clip
is recorded in the manifest with its prompt, voice and model, so the set can be regenerated.
Already-present clips are skipped, so re-running only spends credits on missing ones.

    uv run tools/corpus/elevenlabs.py            # generate everything missing
    uv run tools/corpus/elevenlabs.py --dry-run  # list what would be generated and its cost
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from typing import NamedTuple

from common import AUDIO, ROOT, load_manifest, record, save_manifest, to_wav

API = "https://api.elevenlabs.io"

# (id, voice_id, model, text, output sample rate, tags)
SPEECH = [
    ("tts-sibilants", "FGY2WhTYpPnrIDTdsKH5", "eleven_multilingual_v2",
     "She sells sea shells by the seashore; the shells she sells are surely seashells. "
     "Six sick sheikhs sat stitching sixty silk sheets.", 44100, ["sibilant", "speech", "female"]),
    ("tts-whisper", "EXAVITQu4vr4xnSDxMaL", "eleven_v3",
     "[whispers] Stay very still, and listen to the soft hiss of the wind through the tall grass. "
     "Shh. Can you hear it?", 44100, ["whisper", "sibilant", "speech", "female"]),
    ("tts-fast", "7EzWGsX10sAS4c9m9cPf", "eleven_flash_v2_5",
     "Okay, quick recap: ship the build, fix the cache, test on three machines, write it up, and "
     "send it out before lunch, because after lunch everybody disappears.", 48000, ["fast", "speech", "male"]),
    ("tts-deep-slow", "qAZH0aMXY8tw1QufPN0D", "eleven_multilingual_v2",
     "Deep in the valley... the old river moves slowly... past stones that have waited a thousand years.",
     44100, ["low", "slow", "speech", "male"]),
    ("tts-mandarin", "ByhETIclHirOlWnWKhHc", "eleven_multilingual_v2",
     "妈妈骑马，马慢，妈妈骂马。四是四，十是十，十四是十四，四十是四十。", 44100, ["tonal", "speech", "female"]),
    ("tts-cantonese", "n4xdXKggn5lFcXFYE4TA", "eleven_multilingual_v2",
     "今日天氣好好，我哋一齊去公園散步，好唔好呀？", 22050, ["tonal", "speech", "female"]),
    ("tts-french", "QbsdzCokdlo98elkq4Pc", "eleven_multilingual_v2",
     "Les chaussettes de l'archiduchesse sont-elles sèches, archisèches ?", 44100, ["speech", "female"]),
    ("tts-danish", "6YKajEZO7fjiakslxwff", "eleven_multilingual_v2",
     "Rødgrød med fløde er en klassisk dansk dessert, og den er svær at udtale.", 48000, ["speech", "female"]),
    ("tts-spanish", "hLWSpwRIXvafYWP2GPET", "eleven_multilingual_v2",
     "Tres tristes tigres tragaban trigo en un trigal, en tres tristes trastos.", 44100, ["speech", "male"]),
    ("tts-child", "Pt5YrLNyu6d2s3s4CVMg", "eleven_multilingual_v2",
     "Look, look! A rainbow! It goes all the way up and then all the way down!", 44100, ["high", "speech", "female"]),
    ("tts-excited", "r1KmysJdVYZjJCm4mL3b", "eleven_v3",
     "[excited] We did it! We actually did it! [laughs] I can't believe it worked on the first try!",
     44100, ["laugh", "speech", "female"]),
    ("tts-breaths", "CwhRBWXzGAHq8TQ4Fs17", "eleven_v3",
     "[sighs] Long day. [exhales] Okay. [breathes in deeply] Let's start again, slowly this time.",
     44100, ["breath", "speech", "male"]),
    ("tts-sings-female", "EXAVITQu4vr4xnSDxMaL", "eleven_v3",
     "[sings] Twinkle, twinkle, little star, how I wonder what you are. Up above the world so high, "
     "like a diamond in the sky.", 44100, ["sung", "female"]),
    ("tts-sings-male", "JBFqnCBsd6RMkjVDRZzb", "eleven_v3",
     "[sings] Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily, "
     "life is but a dream.", 48000, ["sung", "male"]),
    ("tts-announcer", "wBXNqKUATyqu0RtYt25i", "eleven_multilingual_v2",
     "Good evening, and welcome to the late show, live from the city that never sleeps!", 44100,
     ["speech", "male"]),
    ("tts-husky", "EkK5I93UQWFDigLMpZcX", "eleven_multilingual_v2",
     "It was raining the night she walked in, and I knew right then this case was trouble.", 32000,
     ["low", "speech", "male"]),
    ("tts-nigerian", "PSIwmc50KeuW20kehlBE", "eleven_multilingual_v2",
     "My grandmother used to tell us stories under the mango tree until the stars came out.", 44100,
     ["speech", "female"]),
    ("tts-indian", "w2VczpnpJO48HDyBg1xV", "eleven_multilingual_v2",
     "Please make sure every sensor is calibrated before the system starts its measurement cycle.", 16000,
     ["speech", "male"]),
    ("tts-old-british", "RILOU7YmBhvwJGDGjNmP", "eleven_multilingual_v2",
     "When I was a girl, the summers were longer, and the sea was always, always cold.", 44100,
     ["speech", "female", "old"]),
    ("tts-pauses", "aMSt68OGf4xUZAnLpTU8", "eleven_v3",
     "First... [pause] second. [long pause] And third, which is the one that matters.", 48000,
     ["silence", "speech", "female"]),
]

# (id, prompt, duration_s, output sample rate, tags)
EFFECTS = [
    ("sfx-humming", "a single woman humming a slow gentle melody, close microphone, dry room", 8.0, 44100,
     ["humming", "female"]),
    ("sfx-whistle", "a man whistling a cheerful simple tune, dry", 8.0, 44100, ["whistling"]),
    ("sfx-breathing", "slow human breathing in and out, close microphone", 6.0, 44100, ["breath"]),
    ("sfx-choir-ooh", "a small choir singing a sustained ooh chord", 6.0, 48000, ["choir", "polyphonic"]),
    ("sfx-violin", "a solo violin playing a slow legato melody with vibrato, dry", 8.0, 48000,
     ["instrument", "vibrato"]),
    ("sfx-flute", "a solo flute playing a short melody, dry studio", 8.0, 44100, ["instrument"]),
    ("sfx-birdsong", "a single songbird singing in the morning", 6.0, 44100, ["animal", "high"]),
    ("sfx-cat", "a cat meowing several times", 5.0, 44100, ["animal"]),
    ("sfx-wind", "steady wind noise outdoors", 6.0, 44100, ["noise"]),
    ("sfx-applause", "a small audience applauding", 5.0, 44100, ["noise", "percussive"]),
    ("sfx-knocks", "knocking on a wooden door three times, pause, three times again", 5.0, 44100,
     ["percussive"]),
    ("sfx-room-tone", "quiet empty room tone, almost silent", 5.0, 44100, ["silence", "noise"]),
]

# (id, prompt, length_ms, output sample rate, tags)
MUSIC = [
    ("music-acappella-female", "solo female vocalist singing a slow folk melody a cappella, no instruments, "
     "no backing vocals, dry close microphone", 20000, 44100, ["sung", "female", "solo"]),
    ("music-acappella-male", "solo male baritone singing a lullaby a cappella, no instruments, dry", 20000,
     48000, ["sung", "male", "solo"]),
] + [
    (f"music-{cid}", f"{desc}, a cappella solo voice only, no instruments, no backing vocals, no harmony, "
     "dry close microphone", ms, sr, ["sung", "solo", *tags])
    for cid, desc, ms, sr, tags in [
        ("soprano-aria", "operatic soprano singing a slow lyrical aria with high sustained notes", 30000, 48000,
         ["female", "classical", "high"]),
        ("mezzo-art-song", "mezzo-soprano singing a gentle art song", 30000, 44100, ["female", "classical"]),
        ("tenor-ballad", "tenor singing a tender pop ballad with long phrases", 30000, 44100, ["male"]),
        ("bass-spiritual", "deep bass voice singing a slow spiritual, very low notes", 30000, 44100,
         ["male", "low"]),
        ("baritone-sea-shanty", "baritone singing a rhythmic sea shanty, strong steady beat", 30000, 48000,
         ["male", "rhythmic"]),
        ("alto-jazz-scat", "female alto jazz singer scat singing fast improvised phrases", 25000, 44100,
         ["female", "fast"]),
        ("gospel-melisma", "female gospel singer with powerful belting and long melismatic runs", 30000, 48000,
         ["female", "melisma", "belting"]),
        ("rnb-runs", "male r&b singer with smooth falsetto and quick vocal runs", 30000, 44100,
         ["male", "falsetto", "melisma"]),
        ("country-yodel", "country singer yodeling with fast breaks between chest and head voice", 25000, 44100,
         ["male", "yodel", "leaps"]),
        ("raga-alap", "Indian classical vocalist singing a slow raga alap with meend glides and gamakas",
         30000, 48000, ["male", "microtonal", "glides"]),
        ("maqam-taqsim", "Arabic vocal improvisation in maqam bayati with quarter tones and ornaments", 30000,
         44100, ["male", "microtonal"]),
        ("chinese-opera", "Peking opera female voice singing a high nasal melody", 25000, 44100,
         ["female", "high"]),
        ("throat-singing", "Tuvan throat singing with a low drone and whistling overtones", 25000, 44100,
         ["male", "overtone", "polyphonic"]),
        ("lullaby-whisper", "soft breathy female voice singing a quiet lullaby, almost whispered", 25000, 44100,
         ["female", "breathy", "soft"]),
        ("child-nursery", "a young child singing a simple nursery rhyme", 20000, 44100, ["child", "high"]),
        ("pop-staccato", "female pop singer with short staccato syllables and rhythmic phrasing", 25000, 48000,
         ["female", "staccato", "rhythmic"]),
        ("legato-vocalise", "soprano singing a wordless legato vocalise on ah", 25000, 96000,
         ["female", "classical", "legato"]),
        ("vibrato-wide", "operatic tenor with very wide slow vibrato on sustained notes", 25000, 48000,
         ["male", "vibrato"]),
        ("straight-tone", "early music soprano singing with pure straight tone and no vibrato", 25000, 44100,
         ["female", "straight"]),
        ("octave-leaps", "singer performing a melody with many octave leaps up and down", 25000, 44100,
         ["female", "leaps"]),
        ("fast-runs", "classical baroque coloratura with very fast runs", 25000, 48000,
         ["female", "fast", "melisma"]),
        ("folk-irish-sean-nos", "Irish sean-nós singer, unaccompanied, heavily ornamented", 30000, 44100,
         ["male", "ornamented"]),
        ("blues-growl", "male blues singer with gritty growled tone", 25000, 44100, ["male", "rough"]),
        ("rock-belt", "female rock singer belting high powerful notes", 25000, 44100, ["female", "belting"]),
        ("humming-tune", "a person humming a gentle tune with closed mouth", 20000, 22050, ["humming"]),
        ("sibilant-lyrics", "female singer singing lyrics full of s and sh sounds, slow tempo", 25000, 44100,
         ["female", "sibilant"]),
        ("breathy-pop", "breathy intimate male pop vocal with audible breaths between phrases", 25000, 44100,
         ["male", "breath"]),
        ("stereo-church", "solo soprano singing a hymn in a reverberant church", 30000, 48000,
         ["female", "reverb"]),
    ]
]


def api_key() -> str:
    if key := os.environ.get("ELEVENLABS_API_KEY"):
        return key
    env = ROOT / ".env"
    lines = env.read_text().splitlines() if env.is_file() else []
    for line in lines:
        if line.startswith("ELEVENLABS_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit("ELEVENLABS_API_KEY is not set")


class Job(NamedTuple):
    """One clip to generate: the API path and request body, and what the manifest records."""
    id: str
    kind: str
    path: str
    body: dict
    sr: int
    tags: list[str]
    source: dict


def post(path: str, body: dict, key: str, accept: str | None = "audio/mpeg", attempts: int = 6) -> bytes:
    """POSTs `body`, retrying with backoff while the API reports rate limiting (HTTP 429). The
    request asks for `accept` (nothing in particular when `None`)."""
    for attempt in range(attempts):
        try:
            return _post_once(path, body, key, accept)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(15 * 2**attempt)
    raise AssertionError("unreachable")


def _post_once(path: str, body: dict, key: str, accept: str | None) -> bytes:
    headers = {"xi-api-key": key, "Content-Type": "application/json"}
    if accept is not None:
        headers["Accept"] = accept
    req = urllib.request.Request(API + path, data=json.dumps(body).encode(), method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-music", action="store_true")
    args = ap.parse_args()
    m = load_manifest()
    have = {c["id"] for c in m["clips"]}
    jobs = []
    for cid, voice, model, text, sr, tags in SPEECH:
        jobs.append(Job(cid, "tts", f"/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
                        {"text": text, "model_id": model}, sr, tags, {"voice_id": voice, "model": model, "text": text}))
    for cid, prompt, dur, sr, tags in EFFECTS:
        jobs.append(Job(cid, "sfx", "/v1/sound-generation?output_format=mp3_44100_128",
                        {"text": prompt, "duration_seconds": dur, "prompt_influence": 0.6}, sr, tags,
                        {"prompt": prompt, "duration_s": dur}))
    if not args.skip_music:
        for cid, prompt, ms, sr, tags in MUSIC:
            jobs.append(Job(cid, "music", "/v1/music?output_format=mp3_44100_128",
                            {"prompt": prompt, "music_length_ms": ms}, sr, tags, {"prompt": prompt, "length_ms": ms}))
    todo = [j for j in jobs if j.id not in have]
    chars = sum(len(j.body["text"]) for j in todo if j.kind == "tts")
    print(f"{len(todo)} clips to generate ({chars} TTS characters)")
    if args.dry_run:
        for j in todo:
            print(" ", j.id)
        return
    key = api_key()
    cache = AUDIO / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    for cid, kind, path, body, sr, tags, source in todo:
        mp3 = cache / f"{cid}.mp3"
        if not mp3.exists():
            try:
                mp3.write_bytes(post(path, body, key))
            except urllib.error.HTTPError as e:
                print(f"{cid}: HTTP {e.code}: {e.read()[:200]!r}")
                continue
        dst = AUDIO / "elevenlabs" / f"{cid}.wav"
        to_wav(mp3, dst, sr=sr, channels=2 if "reverb" in tags else 1, fade_s=0.0)
        record(m, cid, dst, f"elevenlabs-{kind}", {"api": path.split("?")[0], **source}, tags)
        save_manifest(m)
        print(f"{cid}: ok")
    save_manifest(m)


if __name__ == "__main__":
    main()
