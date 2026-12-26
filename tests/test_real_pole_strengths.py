"""The pooling and the split behind docs/analyses/real-pole-strengths.md (#9046)."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import real_pole_strengths as rps  # noqa: E402


def histogram(counts: dict[int, int], top: float = 3.0) -> dict:
    """A 30-bin histogram with ``counts`` by bin index."""
    return {
        "bin_edges": [top * i / rps.BINS for i in range(rps.BINS + 1)],
        "counts": [counts.get(i, 0) for i in range(rps.BINS)],
    }


def test_shares_sum_to_one_and_split_the_straddling_bin_by_width():
    shares = rps.pole_shares(histogram({0: 90, 7: 10}))  # bin 7 is 0.2333-0.2667
    assert sum(shares) == pytest.approx(1.0)
    cut = rps.GRID.index(rps.THRESHOLD)
    assert sum(shares[cut:]) == pytest.approx(10 * (0.2667 - 0.25) / (1 / 30) / 100, abs=1e-3)


@pytest.mark.parametrize(
    "bad", [histogram({}), histogram({0: 5}, top=0.0), {"bin_edges": [0, 1], "counts": [5]}]
)
def test_a_pole_without_spread_or_with_other_bins_gives_none(bad):
    assert rps.pole_shares(bad) is None


def test_summarise_counts_each_pole_once_and_reads_the_quantiles():
    heavy = rps.pole_shares(histogram({0: 1000, 20: 1000}))  # active at 0.667-0.7
    light = rps.pole_shares(histogram({0: 1, 20: 1}))
    row = rps.summarise([heavy, light])
    assert row["active_share"] == pytest.approx(0.5)  # not weighted by the token counts
    assert 20 / 30 < row["active"]["q50"] < 21 / 30
    assert 0 < row["background"]["q50"] < 1 / 30
    assert row["background_above_0.1"] == 0


def test_quantile_of_nothing_is_none():
    assert rps.quantile([0.0] * (len(rps.GRID) - 1), 0.5) is None


def test_interval_brackets_the_median_and_is_repeatable():
    poles = [rps.pole_shares(histogram({0: 10, 10 + i % 5: 5})) for i in range(20)]
    low, high = rps.interval(poles, random.Random(1))
    assert low <= rps.summarise(poles)["active"]["q50"] <= high
    assert (low, high) == tuple(rps.interval(poles, random.Random(1)))


def test_load_skips_first_token_floor_and_missing_histograms(tmp_path):
    folder = tmp_path / "wiki/experiments/m--x/L0"
    folder.mkdir(parents=True)
    records = {
        "a.json": {"submission": {"activation_histogram": histogram({0: 5, 12: 5})}},
        "b.json": {
            "submission": {"activation_histogram": histogram({0: 5}), "first_token_floor": True}
        },
        "c.json": {"submission": {"activation_histogram": None}},
        "d.json": {"verdict": {}},
    }
    for name, record in records.items():
        (folder / name).write_text(json.dumps(record))
    assert {m: len(p) for m, p in rps.load(tmp_path).items()} == {"m--x": 1}


def test_split_and_model_poles_keep_only_poles_with_both_parts(tmp_path):
    shares = rps.pole_shares(histogram({0: 90, 20: 10}))
    background, active = rps.split(shares)
    assert sum(background) == pytest.approx(0.9)
    assert sum(active) == pytest.approx(0.1)
    folder = tmp_path / "wiki/experiments/m/L0"
    folder.mkdir(parents=True)
    for name, counts in (("both", {0: 90, 20: 10}), ("flat", {0: 5}), ("floor", {0: 9, 20: 1})):
        record = {"submission": {"activation_histogram": histogram(counts)}}
        record["submission"]["first_token_floor"] = name == "floor"
        (folder / f"{name}.json").write_text(json.dumps(record))
    assert list(rps.model_poles(tmp_path, "m")) == ["m/L0/both.json"]
