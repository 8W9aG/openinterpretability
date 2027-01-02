"""``scripts/development_benchmarks.py``: capability scores across checkpoints (#16473)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import development_benchmarks as bench  # noqa: E402


def test_score_row_counts_right_answers():
    row = bench.score_row("m", 10, "lambada-openai", "1011")
    assert row == {
        "table": "benchmark", "model": "m", "step": 10, "benchmark": "lambada-openai",
        "items": 4, "right": 3, "score": 0.75,
    }  # fmt: skip


@pytest.mark.parametrize("marks", ["", "10x"])
def test_score_row_rejects_bad_marks(marks):
    with pytest.raises(ValueError, match="marks must be a non-empty string"):
        bench.score_row("m", 0, "b", marks)


def test_steps_include_both_grids():
    assert 16_000 in bench.STEPS and 72_000 in bench.STEPS and 143_000 in bench.STEPS
    assert len(bench.STEPS) == 28
