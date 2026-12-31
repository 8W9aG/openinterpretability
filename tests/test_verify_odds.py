"""The chance that a unit's next experiment verifies, from the registry's history (#7393)."""

from collections import Counter
from types import SimpleNamespace

import pytest

from openinterpretability.planning import verify_odds
from openinterpretability.planning.verify_odds import VerifyOdds, before, family


@pytest.mark.parametrize(
    "slug, fam",
    [
        ("m/L4/N1167-positive", "neuron"),
        ("m/L4/N1167-negative", "neuron"),
        ("m/L2/H5", "head"),
        ("m/L2/Hx", "other"),
        ("m/L3/S0a1b", "other"),
        ("m/L3/res/F12", "other"),
        ("m/L3/N12", "other"),
    ],
)
def test_family(slug, fam):
    assert family(slug) == fam


@pytest.mark.parametrize(
    "history, stratum",
    [
        ([], "first"),
        ([("NEEDS_REVISION", verify_odds.NEAR)], "near"),
        ([("NEEDS_REVISION", verify_odds.NEAR - 0.01)], "far"),
        ([("NEEDS_REVISION", 0.9), ("REJECTED", None)], "far"),  # the last attempt counts
    ],
)
def test_before(history, stratum):
    assert before(history) == stratum


def test_counts_stop_at_the_first_verified():
    states = {
        "m/L1/N1-positive": SimpleNamespace(
            history=[
                ("NEEDS_REVISION", 0.5),
                ("NEEDS_REVISION", 0.85),
                ("VERIFIED", 1.0),
                ("NEEDS_REVISION", 0.2),
            ]  # fmt: skip
        ),
        "m/L1/H1": SimpleNamespace(history=[("VERIFIED", 0.9)]),
    }
    odds = VerifyOdds.from_states(states)
    assert odds.attempts == Counter(
        {("neuron", "first"): 1, ("neuron", "far"): 1, ("neuron", "near"): 1, ("head", "first"): 1}
    )
    assert odds.verified == Counter({("neuron", "near"): 1, ("head", "first"): 1})


def test_rates_are_smoothed_toward_the_family():
    odds = VerifyOdds(
        verified=Counter({("neuron", "near"): 3, ("head", "first"): 1}),
        attempts=Counter({("neuron", "near"): 3, ("neuron", "far"): 7, ("head", "first"): 4}),
    )
    weight = verify_odds.PRIOR_WEIGHT
    assert odds.rate("neuron", "near") == pytest.approx((3 + weight * 0.3) / (3 + weight))
    assert odds.rate("neuron", "far") == pytest.approx(weight * 0.3 / (7 + weight))
    assert odds.rate("neuron", "first") == pytest.approx(0.3)  # no data: the family's rate
    assert odds.rate("head", "first") == pytest.approx((1 + weight * 0.25) / (4 + weight))


def test_the_chance_reads_the_units_history_and_has_a_floor():
    odds = VerifyOdds(
        verified=Counter({("head", "near"): 9}),
        attempts=Counter({("head", "near"): 10, ("head", "far"): 90}),
    )
    near = SimpleNamespace(history=[("NEEDS_REVISION", 0.9)])
    assert odds.chance("m/L1/H2", near) == odds.rate("head", "near")
    assert odds.chance("m/L1/H2", SimpleNamespace(history=[("REJECTED", 0.1)])) == \
        verify_odds.FLOOR  # fmt: skip
    assert odds.chance("m/L1/H2", None) == max(verify_odds.FLOOR, odds.rate("head", "first"))
    assert odds.chance("m/L1/N2-positive", None) == 0.5  # a family with no data
