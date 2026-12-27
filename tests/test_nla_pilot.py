"""The pure helpers of the NLA pilot script (scripts/nla_pilot.py, #8917)."""

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("nla_pilot_lib", _SCRIPTS / "nla_pilot_lib.py")
pilot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pilot)

_CLI_SPEC = importlib.util.spec_from_file_location("nla_pilot", _SCRIPTS / "nla_pilot.py")
pilot_cli = importlib.util.module_from_spec(_CLI_SPEC)
_CLI_SPEC.loader.exec_module(pilot_cli)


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


def test_read_rows_combines_multiple_sources_and_skips_empty_lines(tmp_path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    first.write_text(
        json.dumps({"doc_id": "d0", "explanation": "ok", "model": "sonnet"})
        + "\n\n"
        + json.dumps({"doc_id": "d1", "explanation": None, "model": "sonnet"})
        + "\n"
    )
    second.write_text(json.dumps({"doc_id": "d2", "explanation": "ok2", "model": "haiku"}) + "\n")
    grouped = pilot.read_rows((first, second))
    kept = [r for rows in grouped.values() for r in rows]
    assert {r["doc_id"] for r in kept} == {"d0", "d2"}
    assert {r["model"] for r in kept} == {"sonnet", "haiku"}


def test_model_groups_and_record_custom_out(tmp_path):
    rows = [{"model": "sonnet"}, {"model": "haiku"}, {"model": "sonnet"}, {}]
    assert pilot.model_groups(rows) == {"sonnet": [0, 2], "haiku": [1], "unknown": [3]}
    out = tmp_path / "run"
    pilot.record("ar.1.0", {"fve": 0.5}, out=out)
    pilot.record("av.1.0", {"loss": 3.1}, out=out)
    assert json.loads((out / "results.json").read_text()) == {
        "ar.1.0": {"fve": 0.5},
        "av.1.0": {"loss": 3.1},
    }


def test_sources_falls_back_to_default(tmp_path):
    assert pilot_cli._sources(()) == (pilot.DEFAULT_SOURCE,)
    custom = (tmp_path / "x.jsonl",)
    assert pilot_cli._sources(custom) == custom
