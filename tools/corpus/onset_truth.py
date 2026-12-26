# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Builds an onset ground-truth set from timestamped ElevenLabs speech, for `notebend-eval onset-truth`.

Each clip is a short text designed so that a word's first voiced sound is its first letter: words
that start with a vowel, nasal, liquid or glide, mostly separated by pauses, plus some harder
material (voiced plosives, phrases, sung syllables, continuous speech). ElevenLabs'
`/with-timestamps` endpoint returns a per-character alignment; that alignment only says which
window to look in. The truth onset of a word after silence is measured acoustically in that window
(an energy rise checked against YIN voicing), because the alignment is quantised to 512-sample
steps and biased per voice and model (see `--report`). Words without a clean silence before them
(connected speech) keep the bias-corrected alignment time and are tagged `context: connected`.

Audio is requested as lossless `pcm_48000` and padded with 0.5 s of digital silence at each end, so
the first word has a silence before it. Every clip is written at 44.1 kHz (resampled with ffmpeg)
and at 48 kHz (the native stream); truth times are in seconds from the start of the padded file and
hold for both. Raw responses are cached in `corpus/audio/onset-truth/raw/`, so re-running only
spends credits on missing clips.

    uv run tools/corpus/onset_truth.py              # generate missing clips, rebuild the manifest
    uv run tools/corpus/onset_truth.py --dry-run    # list the clips that would be generated
    uv run tools/corpus/onset_truth.py --report     # alignment-vs-acoustic validation tables

Writes `corpus/onset_truth.json`. Does not touch `corpus/manifest.json`.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import urllib.error
import wave
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from common import (AUDIO, CORPUS, ONSET_TRUTH, SONORANT_INITIALS, AcousticOnset, TruthWord, is_gold, probe,
                    sha256, to_wav)
from elevenlabs import api_key, post

OUT = AUDIO / "onset-truth"
RAW = OUT / "raw"
NATIVE_SR = 48000
PAD_S = 0.5
RATES = (44100, 48000)

# Voices: (name, voice_id, sex, register).
VOICES = {
    "george": ("JBFqnCBsd6RMkjVDRZzb", "male", "mid"),
    "brian": ("nPczCjzI2devNBz1zQrb", "male", "low"),
    "flint": ("qAZH0aMXY8tw1QufPN0D", "male", "low"),
    "bill": ("pqHfZKP75CvOlQylNhV4", "male", "mid"),
    "sarah": ("EXAVITQu4vr4xnSDxMaL", "female", "mid"),
    "alice": ("Xb7hH8MSUJpSbSDYk0k2", "female", "mid"),
    "jessica": ("cgSgspJ2msm6clMCkdW9", "female", "high"),
    "lily": ("Pt5YrLNyu6d2s3s4CVMg", "female", "child"),
    "emmaline": ("nDJIICjR9zfJExIFeSCN", "female", "child"),
    "camille": ("hFgOzpmS0CMtL2to8sAl", "female", "mid"),
    "diego": ("hLWSpwRIXvafYWP2GPET", "male", "mid"),
    "lukas": ("6NPDr9Vi2EfxqmZNbpnD", "male", "low"),
    "amalie": ("6YKajEZO7fjiakslxwff", "female", "mid"),
    "raquel": ("CS2gH5fPqUCmkVNpHsy4", "female", "mid"),
    "shanshan": ("ByhETIclHirOlWnWKhHc", "female", "mid"),
}

V2, V3, FLASH = "eleven_multilingual_v2", "eleven_v3", "eleven_flash_v2_5"

EN_WORDS = [
    "Mama. Lily. Winter. Over. Morning. Yellow. Ember. River. Only. Name.",
    "Low. Mellow. Neon. Anyone. Lemon. Ulna. Wander. Easy. Marrow. Rain.",
    "Noon. Molly. Yarn. Willow. Alone. Linen. Many. Arrow. Oil. Mile.",
    "Ocean. Lunar. Mirror. Rally. Yoga. Wool. Image. Narrow. Elm. Muddle.",
    "Ear... Owl... Arm... Eel... Oak... Inn... Maze... Loom... Ray... Wing...",
    "Moon... Nail... Leaf... Ring... Wave... Yawn... Apple... Eagle... Ivy... Umbrella...",
]
EN_PHRASES = [
    "Many men... Only one... Lay low... All over... Morning rain... Never mind.",
    "Run now! ... Wait, Molly. ... Yes, really. ... Let me in. ... Oh no. ... Well, maybe.",
    "Over the rainbow. ... Under the moon. ... Along the river. ... Inside a mirror. ... Away we go.",
]
SUNG_V3 = [
    "[sings] La... la... la... la... Na... na... na... na... Ooh... Aah... Mmm...",
    "[sings slowly] Loo... Lay... Lee... Low... Moo... May... Me... Mo...",
    "[sings] Ooh... Aah... Oh... Ee... Ya... Ya... Wo... Wo...",
]
SUNG_V2 = [
    "Laaa... Laaa... Laaa... Ooooh... Aaaah... Mmmm... Naaa... Naaa...",
]
PLOSIVES = [
    "Baby. Dinner. Garden. Bubble. Doodle. Giggle. Bundle. Daisy. Golden. Banana.",
    "Bear... Deer... Goat... Bird... Dog... Goose... Bee... Duck... Gull... Bat...",
]
CONTINUOUS = [
    ("Mary and Lenny were running along the lonely river, and on Monday morning they will marry "
     "in a lovely meadow near the old mill."),
    ("In early autumn, our neighbours wander over in the evening, and we all linger on the lawn, "
     "remembering many warm summer nights."),
]
OTHER = [  # (language, voice, text)
    ("fr", "camille", "Amour. Lune. Monde. Rouge. Ami. Neige. Ombre. Lait. Mer. Univers."),
    ("fr", "camille", "Un matin... La neige... Mon ami... Le monde... Une rose..."),
    ("es", "diego", "Luna. Mano. Agua. Ojo. Nube. Miel. Río. Llama. Mar. Uno."),
    ("es", "diego", "Mañana... Ella mira... Nunca más... La luna... Ahora mismo..."),
    ("de", "lukas", "Mond. Lampe. Abend. Nebel. Regen. Insel. Ende. Morgen. Linie. Ofen."),
    ("it", "alice", "Mamma. Luna. Amore. Nome. Rana. Oro. Mela. Uva. Lana. Neve."),
    ("pt", "raquel", "Lua. Mar. Amor. Noite. Ilha. Olho. Mel. Lago. Uva. Neve."),
    ("da", "amalie", "Mor. Lys. Ånd. Nat. Æble. Is. Mælk. Olie. Lam. Uge."),
    ("zh", "shanshan", "妈。你。来。月。牛。二。我。一。美。绿。鱼。门。"),
    ("zh", "shanshan", "妈妈。美丽。你们。眼泪。晚安。牛奶。"),
    ("es", "diego", "Lluvia. Nieve. Amigo. Mundo. Rosa. Ola. Mesa. Isla. Lago. Noche. Oro. Malva."),
    ("fr", "camille", "Lumière. Neuf. Œil. Rêve. Nuit. Mur. Ile. Lac. Midi. Rire. Aile. Arbre."),
    ("de", "lukas", "Mutter. Nase. Abend. Leben. Ruhe. Ufer. Mann. Licht. Igel. Nacht. Rose. Eule."),
    ("it", "alice", "Mare. Nebbia. Isola. Lago. Ruota. Uomo. Mano. Luce. Ombra. Notte. Riso. Ala."),
    ("zh", "shanshan", "猫。年。冷。羊。五。热。蓝。马。米。王。云。脸。"),
]
EN_MORE = [
    "Window. Lemonade. Animal. Neighbour. Mountain. Yesterday. Orange. Rocket. Wonder. Island.",
    "Melody. Lullaby. Morning. Engine. Yellow. Mellow. Ordinary. Number. Lantern. Waterfall.",
]


class Clip(NamedTuple):
    id: str
    voice: str
    model: str
    text: str
    speed: float
    lang: str
    style: str


CLIPS: list[Clip] = []


def _add(cid: str, voice: str, model: str, text: str, speed: float = 1.0, lang: str = "en",
         style: str = "words") -> None:
    CLIPS.append(Clip(cid, voice, model, text, speed, lang, style))


for i, v in enumerate(["george", "sarah", "brian", "lily", "alice", "flint"]):
    _add(f"words-v2-{v}", v, V2, EN_WORDS[i])
for i, v in enumerate(["jessica", "emmaline", "bill", "george"]):
    _add(f"words-v3-{v}", v, V3, EN_WORDS[(i + 2) % 6])
for i, v in enumerate(["brian", "sarah", "alice"]):
    _add(f"words-flash-{v}", v, FLASH, EN_WORDS[(i + 4) % 6])
for i, v in enumerate(["george", "jessica", "lily"]):
    _add(f"words-fast-{v}", v, V2, EN_WORDS[(i + 1) % 6], speed=1.2)
for i, v in enumerate(["flint", "alice", "emmaline"]):
    _add(f"words-slow-{v}", v, V2, EN_WORDS[(i + 3) % 6], speed=0.75)
for i, v in enumerate(["jessica", "emmaline", "bill", "camille"]):
    _add(f"words-v2b-{v}", v, V2, EN_MORE[i % 2])
for i, v in enumerate(["george", "jessica", "lily", "flint", "emmaline", "bill"]):
    _add(f"words-flash-b-{v}", v, FLASH, (EN_MORE + EN_WORDS)[i % 8])
for i, v in enumerate(["alice", "sarah", "flint", "lily"]):
    _add(f"words-v3b-{v}", v, V3, EN_MORE[i % 2])
for i, v in enumerate(["sarah", "brian"]):
    _add(f"words-slow-b-{v}", v, V2, EN_MORE[i % 2], speed=0.8)
for i, text in enumerate(EN_PHRASES):
    for v in (["sarah", "brian"], ["bill", "jessica"], ["george", "lily"])[i]:
        _add(f"phrases{i + 1}-{v}", v, V2 if v in ("sarah", "bill", "george") else V3, text, style="phrases")
for i, text in enumerate(SUNG_V3):
    for v in (["sarah", "george"], ["lily", "brian"], ["jessica", "emmaline"])[i]:
        _add(f"sung{i + 1}-v3-{v}", v, V3, text, style="sung")
for v in ("alice", "flint"):
    _add(f"sung-v2-{v}", v, V2, SUNG_V2[0], style="sung")
for i, text in enumerate(PLOSIVES):
    for v in (["george", "sarah"], ["brian", "jessica"])[i]:
        _add(f"plosives{i + 1}-{v}", v, V2, text, style="plosives")
for i, text in enumerate(CONTINUOUS):
    for v in (["alice", "brian"], ["sarah", "flint"])[i]:
        _add(f"continuous{i + 1}-{v}", v, V2, text, style="continuous")
for i, (lang, v, text) in enumerate(OTHER):
    _add(f"{lang}{i + 1}-{v}", v, V2, text, lang=lang, style="words" if "..." not in text else "phrases")


# ---------------------------------------------------------------------------------------------
# Generation


def generate(clip: Clip, key: str) -> dict:
    body = {"text": clip.text, "model_id": clip.model, "seed": 1234}
    if clip.speed != 1.0:
        body["voice_settings"] = {"speed": clip.speed, "stability": 0.5, "similarity_boost": 0.75}
    path = f"/v1/text-to-speech/{VOICES[clip.voice][0]}/with-timestamps?output_format=pcm_{NATIVE_SR}"
    d = json.loads(post(path, body, key, accept=None))
    pcm = base64.b64decode(d.pop("audio_base64"))
    (RAW / f"{clip.id}.pcm").write_bytes(pcm)
    d["request"] = {"path": path.split("?")[0], "output_format": f"pcm_{NATIVE_SR}", **body}
    (RAW / f"{clip.id}.json").write_text(json.dumps(d, ensure_ascii=False))
    return d


def write_wavs(cid: str) -> dict[int, Path]:
    """Pads the raw 16-bit mono stream with silence and writes it at every rate in RATES."""
    tmp = RAW / f"{cid}.padded.wav"
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(NATIVE_SR)
        w.writeframes(padded_raw(cid).tobytes())
    out = {}
    for sr in RATES:
        dst = OUT / str(sr) / f"{cid}.wav"
        if not dst.exists():
            to_wav(tmp, dst, sr=sr, channels=1, fade_s=0.0)
        out[sr] = dst
    tmp.unlink()
    return out


# ---------------------------------------------------------------------------------------------
# Text: words and their initial sound class

VOWELS = set("aeiouåæøéèêëáíóúüöäàâîôûœ")
SILENT_H = {"fr", "es", "it", "pt"}


def initial_class(word: str, lang: str) -> str:
    if lang == "zh":
        return "sonorant_zh"  # every zh syllable here starts with m, n, l, y, w, er or a vowel
    w = word.lower()
    if w[0] == "h" and lang in SILENT_H:
        w = w[1:] or "h"
    c = w[0]
    if c in VOWELS:
        return "vowel"
    if c in "mn":
        return "nasal"
    if c in "lr":
        return "liquid"
    if c in "wy":
        return "glide"
    if c in "bdg":
        return "voiced_plosive"
    if c in "vz":
        return "voiced_fricative"
    return "unvoiced"


def tokens(text: str, lang: str) -> list[tuple[int, str, bool]]:
    """Returns (char index, token, follows punctuation) for each word outside [tags]. A zh
    character is its own token."""
    out = []
    masked = re.sub(r"\[[^\]]*\]", lambda m: " " * len(m.group()), text)
    pat = r"[一-鿿]" if lang == "zh" else r"[^\W\d_]+(?:'[^\W\d_]+)?"
    for m in re.finditer(pat, masked):
        before = masked[:m.start()].rstrip()
        out.append((m.start(), m.group(), before == "" or before[-1] in ".!?,;:。，…"))
    return out


# ---------------------------------------------------------------------------------------------
# Acoustic onsets

def padded_raw(cid: str) -> np.ndarray:
    """The clip's native 48 kHz stream with its silence padding, as floats: the 48 kHz file's
    samples exactly."""
    pcm = np.frombuffer((RAW / f"{cid}.pcm").read_bytes(), dtype="<i2")
    pad = np.zeros(int(PAD_S * NATIVE_SR), dtype="<i2")
    return np.concatenate([pad, pcm, pad])


def envelope_db(x: np.ndarray, sr: int, win_s: float, hop: int) -> np.ndarray:
    """Power in dB of a centred window of `win_s`, one value per `hop` samples (frame k is centred
    on sample k*hop)."""
    half = max(1, int(win_s * sr / 2))
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    centres = np.arange(0, len(x), hop)
    lo = np.clip(centres - half, 0, len(x))
    hi = np.clip(centres + half, 0, len(x))
    p = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return 10 * np.log10(p + 1e-14)


def yin_voiced(x: np.ndarray, sr: int, hop: int, win_s: float = 0.025, thr: float = 0.2,
               fmin: float = 60.0, fmax: float = 900.0) -> np.ndarray:
    """Per-frame voicing (frame k centred on sample k*hop) from YIN's cumulative mean normalised
    difference: voiced where its minimum over plausible lags is below `thr`."""
    w = int(win_s * sr)
    tmax = int(sr / fmin)
    tmin = int(sr / fmax)
    xp = np.concatenate([np.zeros(w // 2 + tmax), x, np.zeros(w + tmax)])
    nfft = 1 << int(np.ceil(np.log2(w + tmax)))
    energy = envelope_db(x, sr, win_s, hop)
    out = np.zeros(len(energy), dtype=bool)
    idx = np.nonzero(energy > -75)[0]
    taus = np.arange(tmax + 1)
    for c0 in range(0, len(idx), 512):
        ks = idx[c0:c0 + 512]
        # Frame k is centred on sample k*hop; its window starts at xp index k*hop + tmax.
        seg = np.stack([xp[k * hop + tmax:k * hop + tmax + w + tmax] for k in ks])
        cross = np.fft.irfft(np.conj(np.fft.rfft(seg[:, :w], nfft)) * np.fft.rfft(seg, nfft),
                             nfft)[:, :tmax + 1]  # sum_j a[j] * seg[j + tau]
        sq = np.concatenate([np.zeros((len(ks), 1)), np.cumsum(seg * seg, axis=1)], axis=1)
        d = (sq[:, w:w + 1] - sq[:, :1]) + (sq[:, taus + w] - sq[:, taus]) - 2 * cross
        cum = np.cumsum(d[:, 1:], axis=1) / np.arange(1, tmax + 1)
        cmnd = d[:, 1:] / np.maximum(cum, 1e-12)  # cmnd[:, t - 1] is lag t
        out[ks] = cmnd[:, tmin - 1:tmax].min(axis=1) < thr
    return out


class Acoustic:
    """Energy envelopes, voicing and silence-separated islands of one clip, on a 0.5 ms grid."""

    SILENCE_DB = 45   # below the clip's peak: silence
    WORD_DB = 30      # an island whose peak is further below the clip's peak is not a word
    MIN_GAP_S = 0.06  # islands closer than this are one island
    MIN_LEN_S = 0.05

    def __init__(self, x: np.ndarray, sr: int):
        self.x, self.sr = x, sr
        self.hop = self.sr // 2000
        self.dt = self.hop / self.sr
        self.fine = envelope_db(self.x, self.sr, 0.003, self.hop)    # onset crossing
        self.smooth = envelope_db(self.x, self.sr, 0.020, self.hop)  # levels and islands
        self.voiced = yin_voiced(self.x, self.sr, self.hop)
        self.peak = float(self.smooth.max())

    def islands(self) -> list[AcousticOnset]:
        """Stretches where the 20 ms envelope is within SILENCE_DB of the clip's peak, separated
        by at least MIN_GAP_S of silence, with each one's measured onset."""
        act = np.concatenate([[0], (self.smooth >= self.peak - self.SILENCE_DB).astype(int), [0]])
        d = np.diff(act)
        runs: list[list[int]] = []
        for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            if runs and (s - runs[-1][1]) * self.dt < self.MIN_GAP_S:
                runs[-1][1] = e
            else:
                runs.append([int(s), int(e)])
        out = []
        for s, e in runs:
            if (e - s) * self.dt < self.MIN_LEN_S or self.smooth[s:e].max() < self.peak - self.WORD_DB:
                continue
            on = self.measure(s, e)
            if on:
                out.append(on)
        return out

    def measure(self, s: int, e: int) -> AcousticOnset | None:
        """The onset of the island [s, e): where the 3 ms envelope first reaches `thr` dB below
        the island's peak over its first 250 ms (energy_<thr>), and where YIN voicing starts."""
        pk_end = min(e, s + int(0.25 / self.dt))
        peak = float(self.smooth[s:pk_end].max())
        lo = max(0, s - int(0.02 / self.dt))
        res = {"island_start": round(s * self.dt, 5), "island_end": round(e * self.dt, 5),
               "peak_db": round(peak, 1)}
        for thr in (15, 20, 25, 30):
            above = np.nonzero(self.fine[lo:pk_end] >= peak - thr)[0]
            res[f"energy_{thr}"] = round((lo + int(above[0])) * self.dt, 5) if len(above) else None
        if res["energy_20"] is None:
            return None
        v = np.nonzero(self.voiced[lo:min(e, pk_end + int(0.1 / self.dt))])[0]
        res["voicing"] = round((lo + int(v[0])) * self.dt, 5) if len(v) else None
        return res


def match_islands(align: list[float], after_punct: list[bool], onsets: list[float]) -> list[int | None]:
    """Assigns islands to words in order (dynamic programming), minimising the distance between a
    word's aligned start and its island's onset. A word after punctuation is expected to open an
    island, so leaving it unmatched costs more than leaving a word inside a phrase unmatched."""
    n, k = len(align), len(onsets)
    skip_island = 0.4
    inf = float("inf")
    cost = np.full((n + 1, k + 1), inf)
    back = np.zeros((n + 1, k + 1), dtype=int)  # 0 match, 1 skip word, 2 skip island
    cost[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(k + 1):
            if i == 0 and j == 0:
                continue
            best, how = inf, 0
            if i and j:
                dist = abs(align[i - 1] - onsets[j - 1])
                if dist <= 1.0:
                    c = cost[i - 1, j - 1] + dist + (0.0 if after_punct[i - 1] else 0.1)
                    if c < best:
                        best, how = c, 0
            if i:
                c = cost[i - 1, j] + (0.6 if after_punct[i - 1] else 0.05)
                if c < best:
                    best, how = c, 1
            if j:
                c = cost[i, j - 1] + skip_island
                if c < best:
                    best, how = c, 2
            cost[i, j], back[i, j] = best, how
    out: list[int | None] = [None] * n
    i, j = n, k
    while i or j:
        how = back[i, j]
        if how == 0:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif how == 1:
            i -= 1
        else:
            j -= 1
    return out


# ---------------------------------------------------------------------------------------------
# Truth


def clip_truth(clip: Clip, resp: dict) -> tuple[list[TruthWord], int]:
    cid, text, lang = clip.id, clip.text, clip.lang
    al = resp["alignment"]
    if "".join(al["characters"]) != text:
        raise SystemExit(f"{cid}: alignment characters do not match the text")
    starts = np.array(al["character_start_times_seconds"]) + PAD_S
    ends = np.array(al["character_end_times_seconds"]) + PAD_S
    toks = tokens(text, lang)
    ac = Acoustic(padded_raw(cid).astype(np.float64) / 32768.0, NATIVE_SR)
    isl = ac.islands()
    assign = match_islands([float(starts[t[0]]) for t in toks], [t[2] for t in toks],
                           [i["energy_20"] for i in isl])
    out = []
    for j, (ci, word, after_punct) in enumerate(toks):
        out.append({
            "word": word, "char": ci, "index": j,
            "initial": initial_class(word, lang),
            "after_punct": after_punct,
            "align_start": round(float(starts[ci]), 5),
            "align_end": round(float(ends[ci + len(word) - 1]), 5),
            "acoustic": isl[assign[j]] if assign[j] is not None else None,
        })
    return out, len(isl)


def interp_offset(anchors: list[tuple[float, float]], t: float) -> float:
    """(alignment - acoustic) at aligned time `t`, linearly interpolated between the clip's
    anchors (held constant outside them)."""
    xs = np.array([a for a, _ in anchors])
    ys = np.array([d for _, d in anchors])
    return float(np.interp(t, xs, ys))


# Keep a clip's connected-word truths only if its anchors predict each other (LOO median abs error)
# this well; looser alignment is not truth.
MAX_LOO_MAD_S = 0.04


def finalize(clips: list[dict]) -> None:
    """Chooses each word's truth time. A word that opens a silence-separated island takes the
    island's acoustic onset (`energy_20`): `context: isolated`, `truth_source: acoustic`. Other
    words take their aligned start corrected by the (alignment - acoustic) offset interpolated
    between the clip's isolated words: `context: connected`, `truth_source: alignment_interp`;
    they are dropped (`truth: null`) when the clip's alignment fails the leave-one-out check."""
    for c in clips:
        anchors = sorted((w["align_start"], w["align_start"] - w["acoustic"]["energy_20"])
                         for w in c["words"] if w["acoustic"])
        loo = []
        for i, (t, d) in enumerate(anchors):
            rest = anchors[:i] + anchors[i + 1:]
            if rest:
                loo.append(abs(interp_offset(rest, t) - d))
        c["alignment_check"] = {"anchors": len(anchors),
                                "loo_median_abs_error_s": round(float(np.median(loo)), 5) if loo else None}
        ok = bool(loo) and float(np.median(loo)) <= MAX_LOO_MAD_S
        for w in c["words"]:
            a = w["acoustic"]
            if a:
                w["context"], w["truth"], w["truth_source"] = "isolated", a["energy_20"], "acoustic"
            else:
                w["context"] = "connected"
                if ok:
                    w["truth"] = round(w["align_start"] - interp_offset(anchors, w["align_start"]), 5)
                    w["truth_source"] = "alignment_interp"
                else:
                    w["truth"], w["truth_source"] = None, "alignment_rejected"
            w["category"] = category(c["style"], w)


def category(style: str, w: TruthWord) -> str:
    ini = "sonorant" if w["initial"] in SONORANT_INITIALS else w["initial"]
    return f"{style}/{ini}/{w['context']}"


def describe(v: list[float]) -> str:
    a = np.array(v) * 1000
    if len(a) == 0:
        return "n=0"
    q = np.percentile(a, [5, 25, 50, 75, 95])
    return (f"n={len(a):4d}  mean {a.mean():+6.1f}  median {q[2]:+6.1f}  sd {a.std():5.1f}  "
            f"IQR {q[3] - q[1]:5.1f}  p5..p95 {q[0]:+6.1f}..{q[4]:+6.1f} ms")


def report(m: dict) -> None:
    clips = m["clips"]
    print("== alignment - acoustic onset (energy -20 dB), sonorant-initial isolated words ==")
    print("   (|d| > 150 ms counted as alignment failures and left out of the statistics)")
    by: dict[str, list[float]] = defaultdict(list)
    for c in clips:
        for w in c["words"]:
            if not is_gold(w):
                continue
            d = w["align_start"] - w["truth"]
            for k in ("ALL", f"model {c['model']}", f"voice {c['voice']}", f"{c['voice']} | {c['model']}",
                      f"speed {c['speed']}", f"lang {c['language']}", f"style {c['style']}",
                      f"initial {w['initial']}"):
                by[k].append(d)
            if w.get("norm_align_start") is not None:
                by["normalized_alignment ALL"].append(w["norm_align_start"] - w["truth"])
                by[f"normalized_alignment {c['model']}"].append(w["norm_align_start"] - w["truth"])
    order = lambda k: (k != "ALL", not k.startswith("model"), not k.startswith("normalized"), k)
    for k in sorted(by, key=order):
        v = [x for x in by[k] if abs(x) <= 0.15]
        print(f"  {k:36s} {describe(v)}  ({len(by[k]) - len(v)} failures)")
    print("\n== connected-word truth: leave-one-out error of the interpolated alignment offset ==")
    loo: dict[str, list[float]] = defaultdict(list)
    for c in clips:
        anchors = sorted((w["align_start"], w["align_start"] - w["truth"]) for w in c["words"]
                         if w["truth_source"] == "acoustic")
        for i, (t, d) in enumerate(anchors):
            rest = anchors[:i] + anchors[i + 1:]
            if rest:
                e = interp_offset(rest, t) - d
                loo["ALL"].append(e)
                loo[f"model {c['model']}"].append(e)
    for k in sorted(loo, key=order):
        print(f"  {k:36s} {describe(loo[k])}")
    rej = [c["id"] for c in clips if (c["alignment_check"]["loo_median_abs_error_s"] or 1) > MAX_LOO_MAD_S]
    print(f"  clips whose connected words are dropped (LOO median |err| > {MAX_LOO_MAD_S * 1000:.0f} ms): "
          f"{len(rej)}: {', '.join(rej)}")
    print("\n== acoustic onset definitions relative to energy -20 dB (gold truths) ==")
    rel: dict[str, list[float]] = defaultdict(list)
    for c in clips:
        for w in c["words"]:
            if is_gold(w):
                a = w["acoustic"]
                for k in ("energy_15", "energy_25", "energy_30", "voicing", "island_start"):
                    if a.get(k) is not None:
                        rel[k].append(a[k] - a["energy_20"])
                        rel[f"{k} | {w['initial']}"].append(a[k] - a["energy_20"])
    for k in sorted(rel):
        print(f"  {k:36s} {describe(rel[k])}")
    print("\n== truth counts ==")
    cnt: dict[str, int] = defaultdict(int)
    for c in clips:
        for w in c["words"]:
            cnt[w["category"]] += 1
            cnt[f"source {w['truth_source']}"] += 1
            cnt["gold (acoustic, sonorant)"] += is_gold(w)
    for k in sorted(cnt):
        print(f"  {k:40s} {cnt[k]}")
    print(f"  clips {len(clips)}, words {sum(len(c['words']) for c in clips)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", action="store_true", help="print the truth-validation tables and exit")
    ap.add_argument("--only", nargs="*", help="clip ids to (re)generate")
    args = ap.parse_args()
    if args.report:
        report(json.loads(ONSET_TRUTH.read_text()))
        return
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [c for c in CLIPS if not (RAW / f"{c.id}.json").exists() or (args.only and c.id in args.only)]
    print(f"{len(CLIPS)} clips, {len(todo)} to generate ({sum(len(c.text) for c in todo)} characters)")
    if args.dry_run:
        for c in todo:
            print(" ", c.id, c.model, repr(c.text[:60]))
        return
    key = api_key() if todo else ""
    for c in todo:
        try:
            generate(c, key)
            print(f"{c.id}: generated")
        except urllib.error.HTTPError as e:
            print(f"{c.id}: HTTP {e.code}: {e.read()[:300]!r}")
    clips = []
    for c in CLIPS:
        cid, voice, model, text, speed, lang, style = c
        if not (RAW / f"{cid}.json").exists():
            continue
        resp = json.loads((RAW / f"{cid}.json").read_text())
        wavs = write_wavs(cid)
        words, n_islands = clip_truth(c, resp)
        norm = resp.get("normalized_alignment")
        if norm and "".join(norm["characters"]).strip() == text.strip():
            off = len("".join(norm["characters"])) - len("".join(norm["characters"]).lstrip())
            for w in words:
                w["norm_align_start"] = round(norm["character_start_times_seconds"][w["char"] + off] + PAD_S, 5)
        vid, sex, register = VOICES[voice]
        clips.append({
            "id": cid, "text": text, "language": lang, "style": style, "speed": speed,
            "voice": voice, "voice_id": vid, "sex": sex, "register": register, "model": model,
            "source": {"api": resp["request"]["path"], "output_format": resp["request"]["output_format"],
                       "seed": resp["request"].get("seed"), "raw_sha256": sha256(RAW / f"{cid}.pcm"),
                       "pad_s": PAD_S},
            "files": {str(sr): {"file": str(p.relative_to(CORPUS)), "sha256": sha256(p), **probe(p)}
                      for sr, p in wavs.items()},
            "islands": n_islands,
            "words": words,
        })
        print(f"{cid}: {sum(1 for w in words if w['acoustic'])}/{len(words)} words open one of "
              f"{n_islands} islands")
    finalize(clips)
    m = {"schema_version": 1,
         "description": "Onset ground truth from timestamped ElevenLabs TTS; see tools/corpus/onset_truth.py. "
                        "`truth` is seconds from the start of each file (identical at every rate).",
         "truth_definition": "acoustic: the word opens an island of sound preceded by >= 60 ms of silence "
                             "(20 ms envelope 45 dB below the clip's peak); truth is the first 0.5 ms frame where "
                             "the 3 ms power envelope reaches 20 dB below the island's peak over its first 250 ms. "
                             "alignment_interp: ElevenLabs alignment start minus the (alignment - acoustic) offset "
                             "interpolated between the clip's acoustic onsets.",
         "clips": clips}
    ONSET_TRUTH.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {ONSET_TRUTH.relative_to(CORPUS.parent)}: {len(clips)} clips, "
          f"{sum(len(c['words']) for c in clips)} words")


if __name__ == "__main__":
    main()
