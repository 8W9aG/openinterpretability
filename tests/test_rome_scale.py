"""Distance per edit and prediction across editors."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import rome_scale as scale  # noqa: E402


def test_fit_recovers_power_and_scores_zero_keeps():
    rows = [dict(distance=d, edits=1, keeps_above=k, poles_above=16)
            for d, k in ((1, 8), (2, 1), (3, 0))]  # fmt: skip
    groups = {"train": rows, "held": [dict(rows[0], keeps_above=0)]}
    assert scale.score(groups, "held", [0, 1]) == pytest.approx((math.log(2), 1, 8))
    assert scale.exposure(rows[1], 0) == 2


def test_comparison_counts_every_order_and_excludes_layer_three(capsys):
    scale.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 12
    assert all(line.split()[2] == "33" for line in lines)
    assert lines[0].startswith("False rome 33 ")
    assert lines[-1].startswith("True memit 33 ")
