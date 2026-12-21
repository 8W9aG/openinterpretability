"""Tests for scripts/arc_easy_eval_study.py helpers (#5238)."""

from __future__ import annotations

from openinterpretability.capability.definitions import Question
from scripts import arc_easy_eval_study as study
from tests.test_interference import _runner


def test_route_traffic_and_retain_rate():
    sites = {(0, "mlp.W_out"): [(slice(0, 1), 0.2), (slice(1, 2), 0.6)]}
    assert study._route_traffic([], sites) == 0.0
    assert study._route_traffic(["L0-N0"], None) == 0.0
    assert study._route_traffic(["L0-N0", "L0-N1"], sites) == 0.4
    assert study._route_traffic(["L9-N99"], sites) == 0.0

    matrix = {"merged": {"a": True, "b": False}}
    assert study._retain_rate(matrix, "merged", ["a", "b"]) == 0.5
    assert study._retain_rate(matrix, "merged", []) == 1.0
    assert study._retain_rate(matrix, "missing", ["a"]) == 1.0


def test_pick_wrong_option():
    runner = _runner(0)
    q = Question("a b", ("c", "d", "e"), right=0)
    wrong = study._pick_wrong_option(runner.model, runner.tokenizer, q)
    assert wrong in ("d", "e")
