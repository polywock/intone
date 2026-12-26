# /// script
# requires-python = ">=3.10"
# dependencies = ["mir_eval==0.8.2", "numpy"]
# ///
"""Cross-checks `notebend-eval singing-truth` against mir_eval itself.

Reads a `report.json` written by `singing-truth`, scores every source's transcription of every
recording again with `mir_eval.transcription` (from the files the report names: the annotated notes,
Notebend's notes documents, the published systems' note lists), and compares precision, recall and
F of COnPOff, COnP and COn at both onset tolerances with the report's. Exit status 1 when any
differs by more than `--tolerance` (1e-9). mir_eval is pinned: how it rounds time distances before
comparing them with a tolerance (`transcription.N_DECIMALS`, 4) is part of what is checked.

The gross pitch errors of the notes matched on their onset (`pitch_errors`: octave, twelfth, more
than 50 cents off) are counted again on mir_eval's own onset matching (`match_note_onsets`). Of the
maximum matchings, mir_eval may find another than notebend-eval's, so these are printed, pooled per
source, next to the report's, and only the matched counts are checked (they are COn's).

The annotated notes are read independently of notebend-eval: Molina's `<name>.GroundTruth.txt`
note lists, or CSD's `<name>.csv` (`start,end,pitch,syllable`, the pitch an integer MIDI note) with
Python's csv module.

Notebend's sung notes are read as `singing-truth` reads them: neither silent nor wholly sibilant,
times `start / sr` and `start / sr + count / sr`, the pitch `pitch_cents / 100` as a MIDI number;
under the `voiced` convention from the end of the sibilant head to the start of the sibilant tail,
an empty span left out.

    uv run tools/corpus/singing_truth_mir_eval.py corpus/reports/singing-truth/report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mir_eval
import numpy as np

TOLERANCES = {"at_50ms": 0.05, "at_20ms": 0.02}


def read_note_list(path: Path) -> np.ndarray:
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return np.array([[float(x) for x in r] for r in rows], dtype=float).reshape(-1, 3)


def read_csd_csv(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["start"]), float(r["end"]), int(r["pitch"])] for r in rows], dtype=float).reshape(-1, 3)


def read_truth(path: Path) -> np.ndarray:
    return read_csd_csv(path) if path.suffix == ".csv" else read_note_list(path)


def notebend_notes(path: Path, convention: str) -> np.ndarray:
    doc = json.loads(path.read_text())
    sr = float(doc["sr"])
    out = []
    for n in doc["notes"]:
        sib = n["sibilant"]
        if n["silent"] or n["pitch_cents"] is None or sib["wholly_sibilant"]:
            continue
        s0 = n["start"] / sr
        start, end = s0, s0 + n["count"] / sr
        if convention == "voiced":
            head, tail = sib["start_sibilant_end"], sib["end_sibilant_start"]
            if head is not None:
                start = s0 + head / sr
            if tail is not None:
                end = s0 + tail / sr
            if not end > start:
                continue
        out.append([start, end, n["pitch_cents"] / 100.0])
    return np.array(out, dtype=float).reshape(-1, 3)


def gross_pitch_errors(ref: np.ndarray, est: np.ndarray) -> dict[str, int]:
    """The notes mir_eval matches on their onset at 50 ms, and those of them more than 50 cents, an
    octave (1200 +- 100) and a twelfth (1900 +- 100) off."""
    out = {"matched": 0, "over_50": 0, "octave": 0, "twelfth": 0}
    if not len(ref) or not len(est):
        return out
    pairs = mir_eval.transcription.match_note_onsets(ref[:, :2], est[:, :2], onset_tolerance=0.05)
    for i, j in pairs:
        d = abs(1200.0 * (np.log2(mir_eval.util.midi_to_hz(est[j, 2])) - np.log2(mir_eval.util.midi_to_hz(ref[i, 2]))))
        out["matched"] += 1
        out["over_50"] += int(d > 50.0)
        out["octave"] += int(abs(d - 1200.0) <= 100.0)
        out["twelfth"] += int(abs(d - 1900.0) <= 100.0)
    return out


def measures(ref: np.ndarray, est: np.ndarray) -> dict[str, dict[str, tuple[float, float, float]]]:
    ri, rp = ref[:, :2], mir_eval.util.midi_to_hz(ref[:, 2])
    ei, ep = est[:, :2], mir_eval.util.midi_to_hz(est[:, 2])
    t = mir_eval.transcription
    out = {}
    for key, tol in TOLERANCES.items():
        out[key] = {
            "conpoff": t.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=tol, offset_ratio=0.2,
                                                     offset_min_tolerance=0.05)[:3],
            "conp": t.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=tol, offset_ratio=None)[:3],
            "con": t.onset_precision_recall_f1(ri, ei, onset_tolerance=tol) if len(est) and len(ref) else (0.0,) * 3,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", type=Path)
    ap.add_argument("--tolerance", type=float, default=1e-9)
    args = ap.parse_args()
    rep = json.loads(args.report.read_text())
    refs = {r["recording"]: read_truth(Path(r["truth"])) for r in rep["recordings"]}
    print(f"set {rep['set']}: {len(refs)} recordings, {sum(len(x) for x in refs.values())} annotated notes")
    worst = 0.0
    compared = 0
    failures = []
    for src in rep["sources"]:
        for scored in src["scored"]:
            conv = scored["convention"]
            src_worst = 0.0
            gross = {"matched": 0, "over_50": 0, "octave": 0, "twelfth": 0}
            reported = dict(gross)
            for row in scored["recordings"]:
                ref = refs[row["recording"]]
                f = Path(row["file"])
                if row["failure"] is not None:
                    est = np.zeros((0, 3))
                elif src["build"] is None:
                    est = read_note_list(f)
                else:
                    est = notebend_notes(f, conv)
                if len(est) != row["n_est"] or len(ref) != row["n_ref"]:
                    failures.append(f"{src['label']} {conv} {row['recording']}: {len(est)}/{len(ref)} notes, "
                                    f"report {row['n_est']}/{row['n_ref']}")
                    continue
                m = measures(ref, est)
                if "pitch_errors" in row:
                    g = gross_pitch_errors(ref, est)
                    for k in gross:
                        gross[k] += g[k]
                        reported[k] += row["pitch_errors"][k]
                    if g["matched"] != row["pitch_errors"]["matched"]:
                        failures.append(f"{src['label']} {conv} {row['recording']} COn matched: "
                                        f"{row['pitch_errors']['matched']} vs mir_eval {g['matched']}")
                for key in TOLERANCES:
                    for measure in ("conpoff", "conp", "con"):
                        ours = row[key][measure]
                        for name, theirs in zip(("precision", "recall", "f"), m[key][measure]):
                            d = abs(ours[name] - float(theirs))
                            compared += 1
                            src_worst = max(src_worst, d)
                            if d > args.tolerance:
                                failures.append(f"{src['label']} {conv} {row['recording']} {key} {measure} {name}: "
                                                f"{ours[name]!r} vs mir_eval {float(theirs)!r}")
            worst = max(worst, src_worst)
            print(f"{src['label']:>24} {conv:>6}: {len(scored['recordings'])} recordings, "
                  f"largest difference {src_worst:.3g}")
            if reported["matched"]:
                print(f"{'':>24} {'':>6}  gross pitch errors of {reported['matched']} COn matched, report / mir_eval's "
                      f"matching: " + ", ".join(f"{k} {reported[k]} / {gross[k]}" for k in ("octave", "twelfth", "over_50")))
    print(f"{compared} values compared with mir_eval {mir_eval.__version__}, largest difference {worst:.3g}")
    for f in failures:
        print("DIFFERS:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
