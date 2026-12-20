"""The summary of the check's base rate (scripts/manifold_base_rate_stats.py, #8531)."""

import json

import pytest

from scripts import manifold_base_rate_stats as bs


def _family(p=0.5, **more) -> dict:
    """One family's fields of a result row.

    Args:
        p: The shuffle p-value.
        more: Fields that differ from the defaults.
    """
    return {"score": 0.9, "p": p, "matched_p": 0.5, "residual_p": 0.5, "active": 0, "noise": False,
            "shown": False, "control_passes": 0, "control_shown": 0, **more}  # fmt: skip


def _row(layer: int, group="registry", stored=None, arc=(0.5, 0.5), **families) -> dict:
    """A result row.

    Args:
        layer: The layer.
        group: The set of poles.
        stored: The stored scores and p-values.
        arc: The number words' score and p-value as a circle.
        families: Families that differ from the default.
    """
    return {"model": "m", "seed": None, "set": group, "unit": f"L{layer}/N1-positive",
            "stored": stored, "arc": {"weekdays": list(arc), "months": list(arc)},
            "families": {f: families.get(f, _family()) for f in bs.FAMILIES}}  # fmt: skip


def test_rate_resamples_layers_and_not_rows():
    rows = [_row(0)] * 50 + [_row(1)] * 50
    middle, low, high = bs.rate(rows, lambda r: r["unit"].startswith("L0"))
    assert (middle, low, high) == (0.5, 0.0, 1.0)  # two layers: an interval over rows is narrow
    assert bs.rate([], lambda r: 1.0) is None


def test_family_summary_counts_passes_noise_and_survivors():
    hit = _family(0.01, matched_p=0.01, shown=True, control_passes=bs.SETS, control_shown=bs.SETS)
    lost = _family(0.01, shown=True, noise=True)
    rows = [_row(0, numbers=hit), _row(0, numbers=lost), _row(0), _row(0)]
    got = bs.family_summary(rows, "numbers")
    assert got["tests"] == 4
    assert [got[k][0] for k in ("p", "control_p", "matched_p", "residual_p")] == [
        0.5,
        0.25,
        0.25,
        0,
    ]
    assert (got["noise_tests"], got["noise_passes"]) == (1, 1)
    assert (got["shown"], got["control_shown"]) == (2, 1.0)
    assert (got["shown_matched"], got["shown_residual"]) == (1, 0)


def test_arc_summary_compares_the_passes_only():
    high = _family(0.01, score=0.95)
    rows = [_row(0, arc=(0.8, 0.01), weekdays=high), _row(0, arc=(0.99, 0.6))]
    got = bs.arc_summary(rows, "weekdays")
    assert (got["p"][0], got["numbers_p"][0]) == (0.5, 0.5)
    assert (got["numbers_95th"], got["passes"], got["passes_above"]) == (0.8, 1, 1)
    none = bs.arc_summary([_row(0)], "months")
    assert none["passes_above"] == 0 and none["median_score"] is none["numbers_95th"] is None


def test_summary_replays_the_stored_tests_and_splits_the_sets():
    stored = {"weekdays": [0.9, 0.5], "months": [0.9, 0.04]}  # no numbers: the pair is left out
    rows = [_row(0, stored=stored), _row(1, "random"), _row(2, "untrained"), _row(3, "untrained")]
    got = bs.summarise(rows)
    assert got["replayed"] == {"tests": 2, "close": 1, "same_call": 1}
    assert [got["sets"][s]["months"]["tests"] for s in got["sets"]] == [1, 1, 2]
    assert list(got["registry_by_model"]) == ["m"]


@pytest.mark.parametrize("fresh", [True, False])
def test_check_fails_on_a_stale_summary(tmp_path, monkeypatch, fresh):
    monkeypatch.setattr(bs, "ROWS", tmp_path / "rows.jsonl")
    monkeypatch.setattr(bs, "OUT", tmp_path / "rows.json")
    bs.ROWS.write_text(json.dumps(_row(0)) + "\n")
    monkeypatch.setattr("sys.argv", ["stats"])
    bs.main()
    monkeypatch.setattr("sys.argv", ["stats", "--check"])
    if fresh:
        bs.main()
    else:
        bs.OUT.write_text("{}")
        with pytest.raises(SystemExit, match="stale"):
            bs.main()
