"""The replay of the pilot's draws under two ranking rules (scripts/replay_draws.py, #7393)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from replay_draws import (  # noqa: E402
    Unit,
    _run_rows,
    _target_slug,
    _units,
    joint_coverage,
    outcome,
    simulate,
)
from verdict_oracle import eventual_chances  # noqa: E402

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


def test_run_rows_read_slot_logs_in_attempt_order(tmp_path):
    slot = tmp_path / "slot-1.out"
    slot.write_text(
        "\n".join(
            [
                "loop[1]: experiment 2/10: L5/N743+, attempt 2",
                "loop[1]: drew opposite_pole m/L5/N743-negative on m in 1 s",
                "RESULT: m/L5/N743-negative stopped-default-on "
                "https://github.com/o/r/pull/7936 open",
                "loop[1]: experiment 1/10: L5/N743+, attempt 1",
                "loop[1]: drew explore m/L5/N743-positive on m in 1 s",
                "RESULT: m/L5/N743-positive NEEDS_REVISION "
                "https://github.com/o/r/pull/7935 open",
                "loop[1]: experiment 1/10: L2/H3, attempt 1",
                "RESULT: m/L2/H3 stopped (default-on) open",
            ]
        )
        + "\n"
    )
    rows = _run_rows(tmp_path)
    assert [(row["slug"], row["attempt"], row["status"], row["pr"]) for row in rows] == [
        ("m/L5/N743-positive", 1, "NEEDS_REVISION", 7935),
        ("m/L2/H3", 1, None, None),
        ("m/L5/N743-negative", 2, None, 7936),
    ]
    assert rows[2]["target"] == "m/L5/N743-positive"
    assert _target_slug("m/L2/H3", "L2/H3") == "m/L2/H3"
    assert _target_slug("m/L5/N743-negative", "L5/N743−") == "m/L5/N743-negative"


def test_units_follow_the_target_field_for_an_opposite_pole():
    world = {"targets": [{"slug": "m/L1/N1-positive", "gain": 0.1}]}
    rows = [
        {"slug": "m/L1/N1-negative", "target": "m/L1/N1-positive",
         "status": "VERIFIED", "accuracy": 1.0},
        {"slug": "m/L1/N1-positive", "target": "m/L1/N1-positive",
         "status": "NEEDS_REVISION", "accuracy": 0.5},
        {"slug": "m/L9/N9-positive", "target": "m/L9/N9-positive",
         "status": "VERIFIED", "accuracy": 1.0},
    ]
    (unit,) = _units(world, rows, {})
    assert unit.observed == [["VERIFIED", 1.0, False], ["NEEDS_REVISION", 0.5, True]]


def test_joint_coverage_returns_the_lowest_prompt_and_caches():
    calls = []

    class Fake:
        def __init__(self, found):
            self.found = found

        def raw(self, sets):
            calls.append(sets[0][0] if sets[0] else None)
            return [self.found(sets[0][0] if sets[0] else None)]

    first = Fake(lambda unit: 0.5 if unit == (1, 1, "positive") else 0.1)
    second = Fake(lambda unit: 0.3 if unit == (1, 1, "positive") else None)
    world = {
        "targets": [
            {"slug": "a", "units": [[1, 1, "positive"]], "prompts": [0, 1]},
            {"slug": "b", "units": [[2, 2, "head"]], "prompts": [0]},
        ]
    }
    coverage = joint_coverage(world, [first, second])
    assert coverage(frozenset()) == 0.0  # the second prompt has no coverage
    assert coverage(frozenset({"a"})) == 0.3  # the lowest prompt's coverage
    calls.clear()
    assert coverage(frozenset({"a"})) == 0.3
    assert calls == []  # the verified set is cached


def test_eventual_oracle_sets_the_chance_until_the_pass():
    rows = [
        {"slug": "u", "status": "NEEDS_REVISION", "accuracy": 0.4},
        {"slug": "u", "status": "VERIFIED", "accuracy": 1.0},
        {"slug": "v", "status": "REJECTED", "accuracy": 0.2},
        {"slug": "w", "status": None, "accuracy": None},
    ]
    found = eventual_chances(rows)
    assert [chance[0] for chance in found["u"]] == [0.999, 0.999]
    assert [chance[0] for chance in found["v"]] == [0.001]
    assert "w" not in found
