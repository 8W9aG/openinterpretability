"""The helpers of scripts/traffic_rome.py and scripts/traffic_rome_stats.py (#6963)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import traffic_rome as tr  # noqa: E402
import traffic_rome_stats as trs  # noqa: E402


def test_norm_score_is_the_norm_of_lambda_times_the_weighted_loading():
    lam, u, traffic = torch.tensor([3.0, 4.0]), torch.tensor([1.0, -2.0]), torch.tensor([1.0, 0.5])
    assert tr.norm_score(lam, u, traffic) == pytest.approx(5 * (1 + 1))


def test_aligned_move_is_the_first_order_change_of_a_reading():
    grad = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    lam, u = torch.tensor([1.0, 1.0]), torch.tensor([1.0, -1.0])
    # a step along the edit moves the reading by ⟨G, Λuᵀ⟩
    assert tr.aligned_move(lam, u, grad) == pytest.approx(float((grad * torch.outer(lam, u)).sum()))
    assert tr.aligned_move(lam, torch.zeros(2), grad) == 0.0


def test_flips_by_edit_reads_only_summary_rows():
    rows = [{"table": "pole", "condition": "rome", "fact": 0},
            {"table": "summary", "condition": "rome", "fact": 0, "flipped": ["a", "b"]},
            {"table": "summary", "condition": "random", "fact": 0, "flipped": []}]  # fmt: skip
    assert tr.flips_by_edit(rows) == {("rome", 0): {"a", "b"}, ("random", 0): set()}


def test_layer_traffic_is_in_neuron_order_and_ignores_other_rows():
    rows = [{"table": "site", "kind": "mlp", "layer": 2, "index": 1, "traffic": 5.0},
            {"table": "site", "kind": "mlp", "layer": 2, "index": 0, "traffic": 3.0},
            {"table": "site", "kind": "head", "layer": 2, "index": 0, "traffic": 9.0},
            {"table": "site", "kind": "mlp", "layer": 3, "index": 0, "traffic": 7.0},
            {"table": "use", "slug": "x"}]  # fmt: skip
    assert tr.layer_traffic(rows, 2).tolist() == [3.0, 5.0]


def test_auroc_orders_flipped_poles_above_the_rest():
    assert trs.auroc([3, 1, 2, 0], [True, False, True, False]) == 1.0
    assert trs.auroc([0, 1, 2, 3], [True, True, False, False]) == 0.0
    assert trs.auroc([1, 1], [True, False]) == 0.5
    assert trs.auroc([1, 2], [False, False]) is None


def _rows():
    edits = [{"table": "rome_edit", "condition": c, "fact": i, "norm_score": float(i),
              "aligned_score": float(i), "flips": i + (c == "random")}
             for c in ("rome", "random") for i in range(5)]  # fmt: skip
    poles = [{"table": "rome_pole", "condition": c, "fact": 0, "slug": s, "layer": 3,
              "use": 0.5, "move": m, "flipped": m > 1}
             for c in ("rome", "random") for s, m in (("a", 0.0), ("b", 2.0))]  # fmt: skip
    return edits + poles


def test_stats_gives_one_row_for_both_kinds_and_one_for_each():
    rows = trs.stats(_rows())
    assert [r["condition"] for r in rows] == ["both", "rome", "random"]
    both = rows[0]
    assert both["edits"] == 10 and both["poles"] == 4
    assert both["aligned_score"]["rho"] > 0.9
    assert both["auroc_move"] == 1.0
    assert both["auroc_layer"] == 0.5
    assert rows[1]["flips"] == 10 and rows[2]["flips"] == 15
