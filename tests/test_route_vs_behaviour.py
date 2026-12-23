"""The pure functions of the route-against-behaviour study (scripts/route_vs_behaviour.py)."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "route_vs_behaviour", SCRIPTS / "route_vs_behaviour.py"
)
rb = importlib.util.module_from_spec(spec)
sys.modules["route_vs_behaviour"] = rb
spec.loader.exec_module(rb)

sys.path.insert(0, str(SCRIPTS))
import figures_route_behaviour as frb  # noqa: E402


def test_a_prompt_takes_its_split_from_the_family():
    fam = {"w": ("wrong_copy", "heldout"), "t": ("wrong_copy", "train"),
           "r": ("right_copy", "heldout"), "k": ("right_copy", "retain")}  # fmt: skip
    assert [rb.split_of(p, fam) for p in "wtrkx"] == ["heldout", "train", "retain", "retain",
                                                      "other"]  # fmt: skip


def test_answer_stats_read_both_sides():
    base = torch.tensor([3.0, 1.0, 0.0])
    s = rb.answer_stats(base, base.clone(), 0)
    assert (s["top_base"], s["top_fixed"], s["changed"]) == (0, 0, False)
    assert s["margin_base"] == s["margin_fixed"] == 2.0
    assert s["kl"] == 0.0
    assert s["p_base"] == pytest.approx(float(base.softmax(-1)[0]), abs=1e-6)
    moved = rb.answer_stats(base, torch.tensor([0.0, 1.0, 3.0]), 0)
    assert (moved["top_fixed"], moved["changed"]) == (2, True)
    assert moved["margin_fixed"] == -3.0
    p, q = base.softmax(-1), torch.tensor([0.0, 1.0, 3.0]).softmax(-1)
    assert moved["kl"] == pytest.approx(float((p * (p / q).log()).sum()), abs=1e-5)
    assert moved["p_fixed"] < moved["p_base"]


def test_the_crosstab_fills_each_cell_and_skips_empty_splits():
    rows = [{"split": "train", "broken": True, "changed": True},
            {"split": "train", "broken": False, "changed": True},
            {"split": "retain", "broken": True, "changed": False},
            {"split": "retain", "broken": False, "changed": False}]  # fmt: skip
    table = {r["split"]: r for r in rb.crosstab(rows)}
    assert set(table) == {"train", "retain", "all"}
    assert table["train"]["broken_answer_changed"] == 1
    assert table["train"]["kept_answer_changed"] == 1
    assert table["retain"]["broken_answer_kept"] == 1
    assert table["retain"]["kept_answer_kept"] == 1
    assert table["all"]["n"] == 4
    assert all(r["table"] == "crosstab" for r in table.values())


def test_the_mean_difference_brackets_its_value():
    diff, low, high = rb.mean_difference([1.0, 2.0, 3.0], [0.0, 1.0], resamples=200)
    assert diff == 1.5
    assert low <= diff <= high
    assert rb.mean_difference([1.0, 2.0, 3.0], [0.0, 1.0], resamples=200) == (diff, low, high)


def _row(broken: bool, changed: bool, margin: float, p: float, kl: float) -> dict:
    return {"split": "retain", "broken": broken, "changed": changed, "margin_base": 2.0,
            "margin_fixed": margin, "p_base": 0.5, "p_fixed": p, "kl": kl}  # fmt: skip


def test_weakening_compares_broken_with_kept_routes_on_kept_answers():
    rows = [_row(True, False, 0.5, 0.2, 0.3), _row(True, False, 1.0, 0.3, 0.2),
            _row(False, False, 1.9, 0.5, 0.01), _row(False, False, 2.0, 0.6, 0.02),
            _row(True, True, -5.0, 0.0, 9.0)]  # fmt: skip
    w = rb.weakening(rows, "retain")
    assert (w["broken"], w["kept"]) == (2, 2)
    assert w["margin_drop"][0] == pytest.approx(1.2)
    assert w["p_drop"][0] == pytest.approx(0.3)
    assert w["auc_margin_drop"] == w["auc_p_drop"] == w["auc_kl"] == 1.0


def test_weakening_with_one_side_empty_gives_counts_only():
    w = rb.weakening([_row(True, False, 0.5, 0.2, 0.3)], "retain")
    assert w == {"table": "weakening", "split": "retain", "broken": 1, "kept": 0}


def _arm(setting, generality, kl, flips, broken, control=False, sampled=10):
    return {"setting": setting, "control": control, "generality": generality, "token_kl": kl,
            "counted_flips": flips,
            "routes_by_split": {"retain": {"sampled": sampled, "broken": broken}}}  # fmt: skip


def test_the_arm_level_picks_by_each_rule():
    arms = [_arm("x", 0.9, 0.01, 5, 6), _arm("y", 0.9, 0.02, 3, 2), _arm("z", 0.5, 0.0, 1, 0),
            _arm("c", 0.95, 0.001, 0, 0, control=True), _arm("e", 0.9, 0.0, 0, 0, sampled=0),
            {"setting": "E"}]  # fmt: skip
    r = rb.arm_level(arms)
    assert (r["pick_kl"], r["pick_route"], r["arms"]) == ("x", "y", 4)
    assert r["retain_share"] == {"x": 0.6, "y": 0.2, "z": 0.0, "c": 0.0}
    assert r["rho_retain_routes_kl"] == pytest.approx(0.7379, abs=1e-4)
    assert r["rho_retain_routes_flips"] == pytest.approx(0.9487, abs=1e-4)


def test_the_route_rule_breaks_ties_by_token_kl_and_honours_the_floor():
    arms = [_arm("a", 0.85, 0.05, 1, 1), _arm("b", 0.8, 0.02, 1, 1), _arm("low", 0.79, 0.0, 0, 0)]
    r = rb.arm_level(arms)
    assert r["pick_route"] == r["pick_kl"] == "b"
    assert rb.arm_level(arms, floor=0.7)["pick_route"] == "low"


def test_a_constant_side_gives_no_correlation():
    r = rb.arm_level([_arm("a", 0.9, 0.01, 1, 2), _arm("b", 0.9, 0.02, 2, 2)])
    assert r["rho_retain_routes_kl"] is None and r["rho_retain_routes_flips"] is None


def test_the_figure_helpers():
    assert frb.log_kl(10.0) == 1.0
    assert frb.log_kl(0.0) == frb.LOW
    assert frb.log_kl(1e6) == frb.HIGH
    assert math.isclose(frb.log_kl(0.01), -2.0)
    assert [frb.jitter(i) for i in range(5)] == [-1.0, -0.333, 0.333, 1.0, -1.0]
    rows = [{"split": "a", "broken": True, "changed": False},
            {"split": "a", "broken": False, "changed": True}, {"split": "b", "broken": True,
                                                               "changed": True}]  # fmt: skip
    assert frb.counts(rows, "a") == {"n": 2, "broken": 1, "changed": 1}


def test_the_figure_names_its_counts():
    rows = [
        {"table": "route_prompt", "split": s, "broken": b, "changed": c, "kl": k}
        for s, b, c, k in (
            ("train", True, True, 10.0),
            ("train", False, True, 5.0),
            ("heldout", True, True, 12.0),
            ("retain", True, False, 2.0),
            ("retain", False, False, 1.0),
            ("other", False, True, 0.02),
        )
    ]
    rows.append({"table": "other"})  # fmt: skip
    figs = frb.build(rows)
    svg = figs["route-behaviour.svg"].render()
    assert "breaks the routes of 1 of 2 right copies" in svg
    assert "keeps the routes of 1 wrong copies" in svg or "routes of 1 wrong copies" in svg
    assert "1 answer changed" in svg and "2 answers changed" in svg
    assert "0 of 1 broken" in svg
