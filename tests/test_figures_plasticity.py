"""``scripts/figures_plasticity.py``: the plasticity figure (#6524)."""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
_SPEC = importlib.util.spec_from_file_location(
    "figures_plasticity", Path(__file__).parents[1] / "scripts" / "figures_plasticity.py"
)
fp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fp)


def _rows():
    rows = []
    for step, drop in ((4_000, 0.01), (143_000, -0.1)):
        for lr in (1e-6, 1e-5, 1e-4):
            for seed in (0, 1):
                for u in (0, 10, 120):
                    loss = 4.0 * (1 - drop * (u > 0))
                    rows.append({"table": "run", "step": step, "seed": seed, "lr": lr,
                                 "update": u, "loss": loss})  # fmt: skip
    return rows


def test_a_curve_is_the_percent_fall_from_each_checkpoints_own_start():
    got = fp.curves(_rows(), 1e-5)
    assert got[4_000][0] == (0, 0.0)
    assert got[4_000][-1][1] == pytest.approx(1.0)
    assert got[143_000][-1][1] == pytest.approx(-10.0)


def test_the_figure_draws_a_line_for_each_checkpoint():
    fig = fp.figure(_rows())
    assert "4k" in str(fig.__dict__) and "143k" in str(fig.__dict__)
    assert "a rise in held-out loss on the original corpus" in str(fig.__dict__)
