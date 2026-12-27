"""Which flips return, and what makes later edits larger (#15703)."""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rome_growth_stats as gs  # noqa: E402
import rome_returns as rr  # noqa: E402

# Each pole's keeps after 1, 2 and 3 edits, its base specificity and that at each checkpoint.
POLES = {
    "steady": ([True, True, True], 1.0, [1.0, 1.0, 1.0]),
    "back": ([False, True, True], 0.9, [0.75, 0.9, 0.9]),
    "back2": ([True, False, True], 0.95, [0.9, 0.7, 0.9]),
    "gone": ([True, True, False], 0.95, [0.9, 0.9, 0.1]),
    "gone2": ([False, False, False], 0.85, [0.2, 0.1, 0.0]),
}


def _readings(specificity):
    return {"specificity": specificity, "sensitivity": 1.0}


def _run(editor="rome", kinds=("rome", "random")):
    rows = [
        {"table": "base", "slug": s, "readings": _readings(b)} for s, (_, b, _) in POLES.items()
    ]
    for kind in kinds:
        for i, n in enumerate((0, 1, 2, 3)):
            rows.append({"table": "checkpoint", "condition": kind, "edits": n, "edit_layer": 2,
                         "order_seed": 7})  # fmt: skip
            for slug, (keeps, base, seen) in POLES.items():
                rows.append({"table": "pole", "condition": kind, "edits": n, "layer": 3,
                             "slug": slug, "base_passes": True, "keeps": n == 0 or keeps[i - 1],
                             "changed": _readings(base if n == 0 else seen[i - 1])})  # fmt: skip
    return rows


def test_first_failures_give_the_checkpoint_and_the_depth():
    got = rr.first_failures(_run(), "rome")
    assert {s: n for s, (n, _) in got.items()} == {"back": 1, "back2": 2, "gone": 3, "gone2": 1}
    assert got["back"][1] == pytest.approx(-0.05) and got["gone2"][1] == pytest.approx(-0.6)


def test_returns_counts_the_groups_and_scores_the_margins():
    row = rr.returns(_run(), "rome")
    assert row["counts"] == {"never": 1, "returns": 2, "for good": 2}
    assert (row["kind"], row["order_seed"], row["poles"]) == ("edits", 7, 5)
    assert row["auroc_flip"] == 1.0  # the pole that never flips has the largest margin
    assert row["auroc_depth"] == 1.0  # both returns fell less far at first than both losses
    assert row["auroc_return"] == pytest.approx(0.625)  # one tie
    assert row["first_rho"] > 0 and 0 < row["shuffled_returns"] < 5


def test_matched_scores_compare_poles_that_fail_together():
    row = rr.returns(_run(), "rome")
    # Only "back" and "gone2" first fail at one checkpoint. "back" fell less and started higher.
    assert row["matched_depth"] == row["matched_return"] == 1.0
    # First failures at 1 and 2 edits return, and those at 3 and 1 do not: 2 of 4 pairs and a tie.
    assert row["auroc_early"] == 0.625
    assert rr.matched_auroc([(1, 2.0)], [(2, 1.0)]) is None


def test_an_empty_group_has_no_score():
    rows = [r for r in _run() if r.get("slug") != "steady"]
    row = rr.returns(rows, "random")
    assert row["kind"] == "random" and row["auroc_flip"] is None
    assert row["median_margin"]["never"] is None


def test_the_shuffle_keeps_each_checkpoints_count():
    assert rr.shuffled_returns({"a": [True, True], "b": [True, True]}, draws=3) == 0
    # One pole fails first and the other passes later: half of the shuffles make a return.
    got = rr.shuffled_returns({"a": [False, True], "b": [True, False]}, draws=2000)
    assert got == pytest.approx(0.5, abs=0.05)


def test_quarters_pool_the_runs():
    rows = rr.pooled([_run(), _run()])
    assert [r["poles"] for r in rows] == [1, 1, 1, 2] and rows[0]["sequences"] == 2
    assert rows[0]["return_share"] == 0.0  # gone2, nearest its gate
    only = rr.pooled([[r for r in _run() if r.get("slug", "steady") == "steady"]])
    assert only[-1]["flip_share"] == 0.0 and only[-1]["return_share"] is None


def test_returns_main_prints_each_run_and_the_quarters(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _run()))
    got = CliRunner().invoke(rr.main, [str(path)])
    tables = [json.loads(line)["table"] for line in got.output.splitlines()]
    assert tables == ["returns"] * 2 + ["overall"] * 2 + ["quarter"] * 4
    overall = json.loads(got.output.splitlines()[2])
    assert overall["matched_depth"] == {"mean": 1.0, "range": [1.0, 1.0], "of": 1, "above_half": 1}
    assert rr.overall([{s: None for s in rr.SCORES}], "edits") == {
        "table": "overall", "kind": "edits", "sequences": 1}  # fmt: skip


def _growth(order, late):
    return [{"table": "growth", "arm": arm, "order_seed": order, "index": i, "key_gain": 0.5,
             "resid_norm": 2.0 * k, "edit_norm": 1.0 * k, "out_norm": 3.0 * k, "clamped": i > 0,
             "hit": i < 2}
            for arm in gs.ARMS for i in reversed(range(8))
            for k in [late if i >= 5 and arm == "sequence" else 1.0]]  # fmt: skip


def test_growth_is_split_between_the_residual_and_the_key(tmp_path):
    rows = {(r["order_seed"], r["arm"]): r for r in gs.growth(_growth(1, 4.0) + _growth(2, 9.0))}
    row = rows[(1, "sequence")]
    assert (row["edit_norm_ratio"], row["resid_norm_ratio"], row["key_gain_ratio"]) == (4, 4, 1)
    assert (row["early_mean"], row["late_mean"], row["clamped"], row["edits"]) == (1, 4, 7, 8)
    assert rows[(2, "alone")]["edit_norm_ratio"] == 1 and row["hits"] == 2
    means = {r["arm"]: r for r in gs.across(list(rows.values()))}
    assert means["sequence"]["edit_norm"]["mean"] == 6.0  # the geometric mean of 4 and 9
    low, high = means["sequence"]["edit_norm"]["ci95"]
    assert low < 6 < high
    assert "ci95" not in gs.across(gs.growth(_growth(1, 4.0)))[0]["edit_norm"]
    path = tmp_path / "g.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _growth(1, 4.0)))
    out = CliRunner().invoke(gs.main, [str(path)]).output.splitlines()
    assert [json.loads(line)["table"] for line in out] == ["growth"] * 3 + ["across"] * 3
