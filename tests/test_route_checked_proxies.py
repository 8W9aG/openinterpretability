"""Tests of ``scripts/proxy_checks.py`` and ``scripts/route_checked_proxies.py`` (#5240, exp. 3)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "route_checked_proxies.py"
_SPEC = importlib.util.spec_from_file_location("route_checked_proxies", _PATH)
rcp = importlib.util.module_from_spec(_SPEC)
sys.modules.setdefault("route_checked_proxies", rcp)
_SPEC.loader.exec_module(rcp)
pc = sys.modules["proxy_checks"]


def test_split_wordings_is_seeded_disjoint_and_sized():
    """The split puts ``k`` wordings in the test half and the rest in the fit half, each run."""
    names = [f"w{i}" for i in range(13)]
    fit, test = pc.split_wordings(names)
    assert len(test) == pc.TEST_WORDINGS and len(fit) == 13 - pc.TEST_WORDINGS
    assert not set(fit) & set(test) and sorted(fit + test) == sorted(names)
    assert pc.split_wordings(list(reversed(names))) == (fit, test)


def test_pool_rows_caps_each_group_and_keeps_only_wrong_fit_rows():
    """Each copy group gives at most ``per_group`` wrong fit rows, and every single stays."""
    rows = [{"group": g, "kind": "wrong_copy", "wording": w, "i": i}
            for g in pc.COPY_GROUPS for w in ("fit", "test") for i in range(5)]  # fmt: skip
    rows += [{"group": "new_first", "kind": "right_copy", "wording": "fit", "i": 9}]
    rows += [{"group": "single", "kind": k, "wording": "single", "i": i}
             for i, k in enumerate(["single_wrong", "single_right", "single_wrong"])]  # fmt: skip
    pool = pc.pool_rows(rows, {"fit"}, per_group=3)
    for g in pc.COPY_GROUPS:
        got = [r for r in pool if r["group"] == g]
        assert len(got) == 3
        assert all(r["wording"] == "fit" and r["kind"] == "wrong_copy" for r in got)
    assert [r["i"] for r in pool if r["group"] == "single"] == [0, 2]
    assert pool == pc.pool_rows(rows, {"fit"}, per_group=3)


def test_consensus_counts_each_route_once_and_breaks_ties_by_name():
    """A unit repeated in one route counts once, and equal counts sort by name."""
    assert pc.consensus([["b", "b", "c"], ["a"], ["c"]], k=3) == ["c", "a", "b"]
    assert pc.consensus([], k=2) == []


def test_overlap_is_jaccard_and_zero_for_an_empty_route():
    """The overlap is the Jaccard index, and 0 when a route is empty."""
    assert pc.overlap(["a", "b"], ["a", "b"]) == 1.0
    assert pc.overlap(["a"], ["b"]) == 0.0
    assert pc.overlap(["a"], []) == 0.0


def test_null_cut_is_low_for_many_units_and_seeded():
    """Random routes from many units barely overlap, so the cut is low; the same seed repeats."""
    routes = [[f"u{i}-{j}" for j in range(20)] for i in range(50)]
    cut = pc.null_cut(routes, k=20, draws=500)
    assert 0.0 <= cut < 0.1
    assert cut == pc.null_cut(routes, k=20, draws=500)
    assert pc.null_cut([["a", "b"]], k=5, draws=5) == 1.0  # k is capped at the units


def test_same_failure_needs_a_copied_unit_that_is_the_top_token():
    """Only a proxy whose base answer is its copied unit fails in the original's way."""
    assert pc.same_failure({"copied": " legs"}, " legs")
    assert not pc.same_failure({"copied": " legs"}, " wheels")
    assert not pc.same_failure({"copied": None}, " legs")
    assert not pc.same_failure({}, " legs")


def test_draw_takes_all_when_short_and_a_seeded_sample_otherwise():
    """A draw keeps every row when there are too few, else samples ``n`` without repeats."""
    assert pc.draw([3, 1], 5, 0) == [3, 1]
    got = pc.draw(list(range(20)), 6, 7)
    assert len(got) == len(set(got)) == 6 and got == pc.draw(list(range(20)), 6, 7)
    assert pc.draw(list(range(6)), 6, 0) == list(range(6))


def test_group_rows_reports_overlap_each_check_and_each_arm_share():
    """Each group row gives its candidates, mean overlap, each check's pass share and arm shares."""
    rows = pc.group_rows(["a", "b", "a", "b"], [0.1, 0.5, 0.3, 0.0],
                          {"passed": [True, True, False, False]},
                          {"checked": [0, 1, 0], "unchecked": []})  # fmt: skip
    assert rows == [
        {"table": "group", "group": "a", "candidates": 2, "overlap": 0.2, "passed": 0.5,
         "checked": pytest.approx(0.6667), "unchecked": 0.0},
        {"table": "group", "group": "b", "candidates": 2, "overlap": 0.25, "passed": 0.5,
         "checked": pytest.approx(0.3333), "unchecked": 0.0},
    ]  # fmt: skip


def test_floor_cut_is_a_low_quantile_of_the_originals_and_zero_for_none():
    """The strict cut is the STRICT_QUANTILE of the originals' overlaps, in any order."""
    scores = [i / 20 for i in range(20, 0, -1)]
    assert pc.floor_cut(scores) == sorted(scores)[int(pc.STRICT_QUANTILE * 20)]
    assert pc.floor_cut(scores, quantile=0.0) == min(scores)
    assert pc.floor_cut([]) == 0.0


def test_arm_row_pools_seeds_and_reports_interference():
    """The row's shares pool the seeds; ``n`` is per seed; interference is the broken share."""
    row = rcp.arm_row("checked", {"s": [True, True, False, False]}, [True, False, False, False],
                      0.0123456789, 2)  # fmt: skip
    assert row["table"] == "arm" and row["arm"] == "checked" and row["seeds"] == 2
    assert row["s"]["fixed"] == 0.5 and row["s"]["n"] == 2
    assert 0.0 <= row["s"]["low"] <= 0.5 <= row["s"]["high"] <= 1.0
    assert row["right_broken"] == 0.25 and row["corpus_kl"] == 0.012346
    assert rcp.arm_row("x", {}, [], 0.0, 1)["right_broken"] == 0.0


class _Corr:
    """A corrector that adds a learned bias to every state."""

    def __init__(self, hidden: int):
        """Start the bias at zero, with ``hidden`` entries."""
        import torch

        self.w = torch.zeros(hidden, requires_grad=True)

    def term(self, x):
        """The bias, broadcast to the states ``x``."""
        return x * 0 + self.w

    def parameters(self):
        """The bias, the only weight."""
        return [self.w]


def test_cached_fit_with_retain_and_no_stop_runs_every_step_and_keeps_retain_near_base():
    """With no stop rule the fit runs every step, and the retain term holds the rest down."""
    import torch

    states = torch.tensor([[1.0, 0.0, 0.0]] * 4)
    fit = (states, torch.tensor([1] * 4), torch.tensor([0] * 4))
    retain = torch.tensor([[0.0, 0.0, 1.0]] * 30)
    windows = torch.zeros(20, 3, 3)
    free, held = _Corr(3), _Corr(3)
    losses = pc.cached_fit(free, lambda x: x, fit, None, windows, 12, 0.0, 0.0, 0.1, None)
    pc.cached_fit(held, lambda x: x, fit, retain, windows, 12, 10.0, 1.0, 0.1, None)
    assert len(losses) == 12
    assert losses[-1] < losses[0]
    assert float(held.w.abs().sum()) < float(free.w.abs().sum())
