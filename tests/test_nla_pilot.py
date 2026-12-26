"""The pure helpers of the NLA pilot script (scripts/nla_pilot.py, #8917)."""

import importlib.util
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("nla_pilot_lib", _SCRIPTS / "nla_pilot_lib.py")
pilot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pilot)


def test_doc_set_is_stable_and_covers_three_sets():
    ids = [f"doc{i}" for i in range(500)]
    sets = [pilot.doc_set(i) for i in ids]
    assert sets == [pilot.doc_set(i) for i in ids]
    assert set(sets) == {"held", "av", "ar"}
    assert 0.05 < sets.count("held") / len(sets) < 0.15


def test_take_fraction_keeps_whole_documents_and_nests():
    rows = [{"doc_id": f"d{i // 3}", "n": i} for i in range(30)]
    half = pilot.take_fraction(rows, 0.5)
    quarter = pilot.take_fraction(rows, 0.25)
    assert len({r["doc_id"] for r in half}) == 5
    assert len(half) == 15
    assert {r["n"] for r in quarter} <= {r["n"] for r in half}
    assert len(pilot.take_fraction(rows, 0.0)) == 3  # at least one document


def test_fve_of_mean_is_zero_and_of_truth_is_one():
    target = [[1.0, 0.0], [3.0, 2.0]]
    assert pilot.fve(target, target) == 1.0
    assert pilot.fve([[2.0, 1.0], [2.0, 1.0]], target) == 0.0
    assert pilot.fve([[0.0, 0.0], [0.0, 0.0]], target) < 0.0


def test_overlap_counts_content_words_of_the_first_text():
    assert pilot.overlap("legal claim here", "a legal claim") == 2 / 3
    assert pilot.overlap("the and of", "the") == 0.0
    assert pilot.content_words("The pole fires on a claim") == {"pole", "fires", "claim"}
