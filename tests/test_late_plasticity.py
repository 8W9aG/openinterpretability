"""``scripts/late_plasticity.py``: do the late checkpoints learn new text slower? (#6524)."""

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "late_plasticity", Path(__file__).parents[1] / "scripts" / "late_plasticity.py"
)
lp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lp)


def test_cut_drops_the_partial_window():
    assert lp.cut(list(range(7)), 3) == [[0, 1, 2], [3, 4, 5]]
    assert lp.cut([1, 2], 3) == []


def test_a_seed_fixes_the_order_and_a_batch_never_mixes_shuffles():
    first = lp.batches(5, seed=0, size=2, updates=6)
    assert first == lp.batches(5, seed=0, size=2, updates=6)
    assert first != lp.batches(5, seed=1, size=2, updates=6)
    assert all(len(b) == 2 and len(set(b)) == 2 for b in first)
    assert len({i for b in first[:2] for i in b}) == 4  # no window twice in one shuffle


def test_the_fall_is_a_share_of_the_start_and_negative_when_loss_rises():
    assert lp.fall({0: 4.0, 10: 3.0}, 10) == 0.25
    assert lp.fall({0: 4.0, 10: 5.0}, 10) == -0.25


def _rows(step, lr, losses):
    return [
        {"table": "run", "step": step, "seed": seed, "lr": lr, "update": u, "loss": loss}
        for seed, curve in enumerate(losses)
        for u, loss in zip((0, *lp.SPEED_AT), curve, strict=True)
    ]


def test_summary_gives_the_mean_fall_its_spread_and_the_rank():
    rows = _rows(4000, 1e-5, [(4.0, 3.9, 3.8, 3.6), (4.0, 3.9, 3.7, 3.4)])
    rows += _rows(4000, 1e-6, [(4.0, 4.0, 4.0, 4.0), (4.0, 4.0, 4.0, 4.0)])
    out = lp.summarise(rows, {(4000, 5): 1273.0, (16000, 5): 1193.0})
    assert [(r["step"], r["lr"]) for r in out] == [(4000, 1e-6), (4000, 1e-5)]
    low, high = out
    assert high["seeds"] == 2 and high["loss_start"] == 4.0
    assert high[f"fall_{lp.SPEED_AT[-1]}"] == pytest.approx(0.125)
    assert high[f"fall_{lp.SPEED_AT[-1]}_sd"] == pytest.approx(0.0353553, abs=1e-5)
    assert high["erank_L5"] == 1273.0 and "erank_L5" in low
    assert low[f"fall_{lp.SPEED_AT[0]}"] == 0.0


def test_a_single_seed_has_no_spread_and_other_steps_ranks_stay_out():
    rows = _rows(4000, 1e-5, [(4.0, 3.9, 3.8, 3.6)])
    (row,) = lp.summarise(rows, {(16000, 5): 1.0})
    assert row[f"fall_{lp.SPEED_AT[0]}_sd"] == 0.0
    assert "erank_L5" not in row


def test_read_ranks_reads_only_layer_rows(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(
        json.dumps({"table": "layer", "step": 0, "layer": 2, "erank": 5.0})
        + "\n"
        + json.dumps({"table": "other", "step": 0, "layer": 3, "erank": 9.0})
        + "\n"
    )
    assert lp.read_ranks(path) == {(0, 2): 5.0}


def test_a_warmup_rises_linearly_then_holds():
    assert [lp.ramp(u, 4) for u in (1, 2, 4, 9)] == [0.25, 0.5, 1.0, 1.0]
    assert lp.ramp(1, 0) == 1.0


def test_the_summary_keeps_warmup_runs_apart():
    rows = [
        {"table": "run", "step": 1, "seed": 0, "lr": 1e-5, "warmup": w, "update": u, "loss": loss}
        for w, ls in ((0, (4.0, 5.0, 6.0, 7.0)), (3, (4.0, 3.0, 2.0, 1.0)))
        for u, loss in zip((0, 10, 40, 120), ls, strict=True)
    ]
    out = lp.summarise(rows, {})
    assert [(r["warmup"], r["fall_120"]) for r in out] == [(0, -0.75), (3, 0.75)]
