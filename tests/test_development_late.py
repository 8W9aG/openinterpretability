"""The late checkpoints of papers/neuron-development, 8,000 steps apart (#4156)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_development_late as late  # noqa: E402

STEPS = (64000, 72000, 80000, 128000, 143000)
HOLD, NEAR, DEEP = (0.9, 0.9), (0.75, 0.9), (0.05, 1.0)


def _rows(pole, rates, sign="positive"):
    """``pole`` rows at :data:`STEPS`, each with (specificity, sensitivity) from ``rates``."""
    return [{"table": "pole", "slug": f"M/L1/N{pole}-{sign}", "step": st,
             "specificity": sp, "sensitivity": se, "holds": (sp, se) == HOLD,
             "r_prev": None if st == STEPS[0] else 0.9 + pole / 100, "r_final": 0.8 + i / 50}
            for i, (st, (sp, se)) in enumerate(zip(STEPS, rates, strict=True))]  # fmt: skip


def test_breaks_keeps_poles_that_hold_on_the_main_grid_and_fail_between():
    rows = [
        *_rows(1, [HOLD, NEAR, DEEP, HOLD, HOLD]),  # breaks at 72k and 80k
        *_rows(2, [HOLD, HOLD, HOLD, HOLD, HOLD]),  # never fails
        *_rows(3, [NEAR, NEAR, HOLD, HOLD, HOLD]),  # fails at 64k, on the main grid too
        *_rows(4, [HOLD, HOLD, HOLD, NEAR, HOLD]),  # fails at 128k, on the main grid too
        {"table": "loss", "step": 64000, "loss": 3.5},
    ]
    assert late.breaks(rows) == [{"slug": "M/L1/N1-positive", "fails": [(72000, 1), (80000, 15)]}]


def test_failures_count_one_probe_short_apart_from_more():
    rows = [*_rows(1, [NEAR, DEEP, HOLD, HOLD, HOLD]),
            *_rows(2, [DEEP, NEAR, HOLD, NEAR, HOLD])]  # fmt: skip
    assert late.failures(rows) == [(64000, 1, 1), (72000, 1, 1), (80000, 0, 0),
                                   (128000, 1, 0), (143000, 0, 0)]  # fmt: skip


def test_the_figure_counts_the_poles_and_the_breaks():
    rows = [*_rows(1, [HOLD, NEAR, HOLD, HOLD, HOLD]),
            *_rows(2, [HOLD, HOLD, HOLD, HOLD, HOLD]),
            *_rows(3, [HOLD, HOLD, HOLD, HOLD, HOLD], sign="negative")]  # fmt: skip
    svg = late.figure(rows).render()
    assert "Left: 2 positive poles" in svg
    assert "Right: of 3 explanations" in svg
    assert "1 explanations that hold at steps 64,000, 128,000" in svg
    assert ">0</text>" in svg  # the final step's empty bar is labelled
