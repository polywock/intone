"""Tests of the word matching and truth tiers of `onset_truth.py`.

    uv run --with pytest --with numpy pytest tools/corpus
"""

from __future__ import annotations

from common import TruthWord, is_gold
from onset_truth import category, match_islands


def word(initial: str, source: str, truth: float | None, acoustic: bool = True) -> TruthWord:
    a = {"island_start": 0.0, "island_end": 0.0, "peak_db": 0.0, "energy_15": None, "energy_20": truth,
         "energy_25": None, "energy_30": truth, "voicing": None}
    return {"word": "w", "char": 0, "index": 0, "initial": initial, "after_punct": True, "align_start": 0.0,
            "align_end": 0.0, "acoustic": a if acoustic else None, "context": "isolated", "truth": truth,
            "truth_source": source}


def test_match_islands_follows_word_order_and_skips_what_does_not_fit():
    # Three words after pauses and three islands, the middle word with no island near it.
    assert match_islands([0.5, 2.0, 3.0], [True, True, True], [0.52, 3.04, 4.5]) == [0, None, 1]
    # An extra island before the words is skipped rather than shifting every match.
    assert match_islands([1.0, 2.0], [True, True], [0.1, 1.01, 2.02]) == [1, 2]
    # Order is kept: a later word cannot take an earlier island.
    assert match_islands([1.0, 1.2], [True, False], [1.18]) == [0, None]
    # A word more than 1 s from every island stays unmatched.
    assert match_islands([5.0], [True], [1.0]) == [None]


def test_the_gold_tier_is_the_sonorant_initial_acoustic_onsets():
    assert is_gold(word("vowel", "acoustic", 1.0)) and is_gold(word("sonorant_zh", "acoustic", 1.0))
    assert not is_gold(word("voiced_plosive", "acoustic", 1.0))
    assert not is_gold(word("vowel", "alignment_interp", 1.0, acoustic=False))
    assert category("words", word("sonorant_zh", "acoustic", 1.0)) == "words/sonorant/isolated"

