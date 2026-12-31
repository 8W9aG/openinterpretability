"""The replay of the pilot's draws under two ranking rules (scripts/replay_draws.py, #7393)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from replay_draws import Unit, _units, outcome, simulate  # noqa: E402

from openinterpretability.planning.verify_odds import VerifyOdds  # noqa: E402

HARD, EASY = "m/L1/N1-positive", "m/L2/N2-positive"


def _world():
    """A hard target first in the plan's order, and an easy one with almost the same gain."""
    hard = Unit(HARD, 0.30, [["NEEDS_REVISION", 0.3, True]] * 5)
    easy = Unit(EASY, 0.29, [["VERIFIED", 1.0, True]])
    return [hard, easy]


def coverage(verified):
    return 0.3 * (HARD in verified) + 0.29 * (EASY in verified)


# Before the run, far misses rarely verified and first attempts often did.
FAR = {f"m/L0/N{i}-positive": [("NEEDS_REVISION", 0.2), ("NEEDS_REVISION", 0.2)] for i in range(20)}
PRIOR = FAR | {f"m/L0/N{i}-negative": [("VERIFIED", 1.0)] for i in range(10)}


def test_the_first_rule_retries_the_hard_target_before_moving_on():
    n, trace = simulate(_world(), "first", coverage, 0.29, PRIOR, random.Random(0))
    assert n == 6 and trace == [0.0] * 5 + [0.29]  # five misses, then the easy one


def test_expected_gain_moves_on_after_a_far_miss():
    n, trace = simulate(_world(), "expected", coverage, 0.29, PRIOR, random.Random(0))
    assert n == 2 and trace == [0.0, 0.29]


def test_the_replay_gives_up_at_the_limit_or_when_no_target_is_left():
    units = [Unit(HARD, 0.3, [["NEEDS_REVISION", 0.3, True]] * 5)]
    assert simulate(units, "first", coverage, 0.3, PRIOR, random.Random(0)) == (None, [0.0] * 5)
    units = [Unit(HARD, 0.3, [["NEEDS_REVISION", 0.3, True]] * 9)]
    n, trace = simulate(units, "first", coverage, 0.3, PRIOR, random.Random(0), max_attempts=9,
                        limit=3)  # fmt: skip
    assert n is None and len(trace) == 3


def test_an_attempt_past_the_pilots_draws_from_the_odds():
    unit = Unit(HARD, 0.3, [["NEEDS_REVISION", 0.3, True]])
    assert outcome(unit, VerifyOdds(), random.Random(0)) == ("NEEDS_REVISION", 0.3, True)
    unit.attempts = 1  # past the pilot's one attempt: a chance of 0.5 with no data
    drawn = [outcome(unit, VerifyOdds(), random.Random(seed))[0] for seed in range(200)]
    assert 60 < drawn.count("VERIFIED") < 140
    assert set(drawn) == {"VERIFIED", "NEEDS_REVISION"}


def test_an_attempt_on_the_other_pole_spends_an_attempt_but_not_the_history():
    world = {"targets": [{"slug": HARD, "gain": 0.3}]}
    rows = [
        {"slug": HARD, "status": "NEEDS_REVISION", "accuracy": 0.4},
        {"slug": HARD.replace("positive", "negative"), "status": "VERIFIED", "accuracy": 1.0},
        {"slug": HARD, "status": None, "accuracy": None},  # a draft with no record
        {"slug": "m/L9/N9-positive", "status": "VERIFIED", "accuracy": 1.0},  # not a target
    ]
    (unit,) = _units(world, rows, {HARD: [("REJECTED", 0.1)]})
    assert unit.history == [("REJECTED", 0.1)]
    assert unit.observed == [["NEEDS_REVISION", 0.4, True], ["VERIFIED", 1.0, False],
                             ["NONE", None, False]]  # fmt: skip
    units = [unit]
    n, _ = simulate(units, "first", lambda v: float(HARD in v), 1.0, {}, random.Random(1),
                    limit=3)  # fmt: skip
    assert n is None and unit.attempts == 3 and not unit.verified  # the other pole's VERIFIED


def test_pilot_histories_keep_the_draws_with_a_record_in_order():
    from replay_draws import pilot_histories

    rows = [
        {"slug": HARD, "status": "NEEDS_REVISION", "accuracy": 0.4},
        {"slug": EASY, "status": None, "accuracy": None},
        {"slug": HARD, "status": "VERIFIED", "accuracy": 0.9},
    ]
    assert pilot_histories(rows) == {HARD: [("NEEDS_REVISION", 0.4), ("VERIFIED", 0.9)]}


def test_fixed_odds_dont_learn_from_the_replay():
    # The prior says far misses always verify next time; the replay's own misses don't count.
    prior = {f"m/L0/N{i}-positive": [("NEEDS_REVISION", 0.2), ("VERIFIED", 1.0)] for i in range(9)}
    hard = Unit(HARD, 0.30, [["NEEDS_REVISION", 0.3, True]] * 5)
    easy = Unit(EASY, 0.29, [["VERIFIED", 1.0, True]])
    n, _ = simulate([hard, easy], "expected", coverage, 0.29, prior, random.Random(0),
                    learn=False)  # fmt: skip
    assert n == 6  # the hard target keeps its high odds through all five misses
