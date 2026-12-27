"""``scripts/cohen_kappa.py``: Cohen's kappa with its error, maximum and interval (#7412)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import cohen_kappa as ck  # noqa: E402
import registry_stats  # noqa: E402
import reviewer_crossover  # noqa: E402

# Cohen (1960), Table 2: 200 items, three categories.
TABLE_2 = {(1, 1): 88, (1, 2): 14, (1, 3): 18, (2, 1): 10, (2, 2): 40, (2, 3): 10,
           (3, 1): 2, (3, 2): 6, (3, 3): 12}  # fmt: skip


def test_the_helper_gives_cohens_table_2():
    row = ck.kappa_of_table(TABLE_2)
    assert row["n"] == 200 and row["method"] == "normal"
    assert row["kappa"] == pytest.approx(0.492, abs=6e-4)
    assert row["se"] == pytest.approx(0.055, abs=5e-4)
    assert row["kappa_max"] == pytest.approx(0.831, abs=6e-4)
    assert row["ci95"] == pytest.approx([0.384, 0.600], abs=1e-3)


def test_kappa_is_one_for_agreement_zero_at_chance_and_negative_below_it():
    assert ck.cohen_kappa(["a", "b", "c"], ["a", "b", "c"])["kappa"] == 1.0
    assert ck.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])["kappa"] == 0.0
    assert ck.cohen_kappa([True, False], [False, True])["kappa"] == -1.0


def test_one_label_everywhere_is_full_agreement_with_no_interval():
    row = ck.cohen_kappa(["a"] * 3, ["a"] * 3)
    assert row == {"n": 3, "kappa": 1.0, "se": None, "kappa_max": 1.0, "ci95": None,
                   "method": None}  # fmt: skip


def test_the_interval_is_a_bootstrap_below_100_items():
    table = {("y", "y"): 30, ("y", "n"): 10, ("n", "y"): 10, ("n", "n"): 49}
    small = ck.kappa_of_table(table)
    assert small["n"] == 99 and small["method"] == "bootstrap"
    low, high = small["ci95"]
    assert low < small["kappa"] < high
    # The order of the pairs does not change the seeded draws.
    assert ck.kappa_of_table(dict(reversed(table.items()))) == small
    large = ck.kappa_of_table(table | {("n", "n"): 50})
    assert large["method"] == "normal"
    assert large["ci95"] == pytest.approx([low, high], abs=0.03)


def test_the_normal_interval_stays_within_the_range_of_kappa():
    row = ck.kappa_of_table({("y", "y"): 50, ("n", "n"): 50, ("y", "n"): 1})
    assert row["ci95"][1] == 1.0
    row = ck.kappa_of_table({("y", "n"): 50, ("n", "y"): 50, ("y", "y"): 1})
    assert row["ci95"][0] == -1.0


def test_bad_input_raises():
    with pytest.raises(ValueError, match="at least one item"):
        ck.kappa_of_table({})
    with pytest.raises(ValueError):
        ck.cohen_kappa(["a"], ["a", "b"])


def test_registry_replications_hold_the_kappa_of_verified_or_not():
    def reading(slug, status):
        return {"slug": slug, "explanation": "e", "status": status, "reviewer_agent_model": "m"}

    readings = [reading("a", "VERIFIED"), reading("a", "VERIFIED"),
                reading("b", "REJECTED"), reading("b", "NEEDS_REVISION")]  # fmt: skip
    rows = {r["arm"]: r for r in registry_stats.replications(readings)}
    # NEEDS_REVISION and REJECTED both count as not VERIFIED.
    assert rows["all"]["verified_kappa"]["kappa"] == 1.0
    assert rows["all"]["verified_kappa"]["n"] == 2
    assert rows["other_reviewer"]["verified_kappa"] is None


def test_the_committed_registry_kappas_match_their_counts():
    path = ROOT / "docs" / "analyses" / "registry-stats.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    found = [r for r in rows if r["table"] == "replications"]
    assert len(found) == 3
    for row in found:
        table = {tuple(k.split("->")): v for k, v in row["transitions"].items()}
        assert row["verified_kappa"] == registry_stats.verified_kappa(table)


def _crossover_rows(calls):
    arms = (reviewer_crossover.ORIGINAL,) + reviewer_crossover.ARMS
    return [{"arms": {a: {"outcome": call, "balanced_accuracy": 0.5} for a in arms}}
            for call in calls]  # fmt: skip


def test_the_crossover_table_gives_each_kappa_its_interval():
    text = reviewer_crossover.agreement_table(_crossover_rows(["VERIFIED", "REJECTED"] * 10))
    assert "| original vs sonnet | 20/20 | 20/20 | 1.00 | 1.00 to 1.00 | 0.00 | 1.00 |" in text
    text = reviewer_crossover.agreement_table(_crossover_rows(["REJECTED"] * 3))
    assert "| original vs sonnet | 3/3 | 3/3 | 1.00 | — | — | 1.00 | 0.000 |" in text
