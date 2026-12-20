"""The helpers of scripts/kept_patching.py (#14907)."""

import sys
from pathlib import Path
from types import SimpleNamespace as N

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import kept_patching as kp  # noqa: E402


def _claim():
    cfs = [N(prompt="d b", expect="kept"), N(prompt="a e", expect="changed"),
           N(prompt="d b c", expect="kept"), N(prompt="a c", expect="kept")]  # fmt: skip
    return N(prompt="a b", corrupted="a c", counterfactuals=cfs)


def test_sources_keep_the_corrupted_prompt_first_and_drop_other_lengths_and_repeats():
    probes = N(
        prompts=[
            N(prompt="a b", expect="kept"),
            N(prompt="g b", expect="changed"),
            N(prompt="f b", expect="kept"),
            N(prompt="d b", expect="kept"),
        ]
    )
    got = kp.sources(_claim(), probes, lambda t: len(t.split()))
    assert got == [("corrupted", "a c"), ("kept", "d b"), ("probe_kept", "f b")]


def _rows(*changes, source="kept"):
    rows = [{"source": "corrupted", "set": "route", "change": 2.0}]
    return rows + [{"source": source, "set": "route", "change": c} for c in changes]


def test_summary_compares_absolute_ratios_with_one_half():
    assert kp.summary(_rows(0.2, -1.0))["large"] is True
    s = kp.summary(_rows(0.2, -0.98))
    assert s["ratios"] == [0.1, -0.49] and s["max_ratio"] == 0.49 and s["large"] is False
    assert kp.summary(_rows(1.0))["large"] is True


def test_summary_with_no_kept_prompt_is_not_large():
    s = kp.summary(_rows(5.0, source="probe_kept"))
    assert s["kept"] == [] and s["max_ratio"] is None and s["large"] is False
    assert kp.summary(_rows(5.0, source="probe_kept"), "probe_kept")["large"] is True


def test_null_rank_counts_strictly_smaller_absolute_changes():
    rows = [{"prompt": "x", "set": "route", "change": -2.0},
            {"prompt": "x", "set": "null", "change": 2.0},
            {"prompt": "x", "set": "null", "change": -1.0},
            {"prompt": "y", "set": "null", "change": 0.0}]  # fmt: skip
    assert kp.null_rank(rows, "x") == 0.5


def test_carry_needs_a_gap_of_at_least_the_floor():
    assert kp.carry({"change": -0.6, "own_gap": -0.3}) == 2.0
    assert kp.carry({"change": 0.1, "own_gap": 0.29}) is None
    assert kp.carry({"change": 1.0, "own_gap": 0.5}, floor=0.6) is None
