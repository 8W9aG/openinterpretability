"""The comparison of two training runs in papers/neuron-development (#5713)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_development_seeds as seeds  # noqa: E402

STEPS = (8000, 16000, 32000, 64000, 143000)


def _rows(pole, finals, holds, sign="positive"):
    """``pole`` rows at :data:`STEPS`, with correlations ``finals`` and verdicts ``holds``."""
    return [{"table": "pole", "slug": f"M/L1/N{pole}-{sign}", "step": st, "r_final": r,
             "r_prev": None, "specificity": 0.9, "sensitivity": 0.9, "holds": h}
            for st, r, h in zip(STEPS, finals, holds, strict=True)]  # fmt: skip


def _loss():
    """Loss rows at :data:`STEPS` that fall to 3.5."""
    return [{"table": "loss", "step": st, "loss": 4.0 - i / 8} for i, st in enumerate(STEPS)]


RUN = [
    *_rows(1, [0.5, 0.85, 0.9, 0.95, 1.0], [True] * 5),  # holds from 8k, formed at 16k
    *_rows(2, [0.1, 0.4, 0.6, 0.8, 1.0], [False, True, True, False, True]),  # holds from 143k
    *_rows(3, [0.2, 0.3, 0.5, 0.7, 1.0], [False, False, True, True, True]),  # holds from 32k
    *_rows(4, [None] * 5, [True] * 5, sign="negative"),  # no correlation, holds from 8k
    *_loss(),
]


def test_first_reach_takes_the_first_step_at_the_level_and_skips_negative_poles():
    assert seeds.first_reach(RUN) == {"M/L1/N1-positive": 16000, "M/L1/N2-positive": 64000,
                                      "M/L1/N3-positive": 143000}  # fmt: skip


def test_first_reach_is_none_for_a_pole_that_never_reaches_the_level():
    assert seeds.first_reach(_rows(5, [0.1, 0.2, 0.3, 0.4, 0.5], [True] * 5)) == {
        "M/L1/N5-positive": None
    }


def test_summary_counts_the_run_as_the_paper_does():
    assert seeds.summary(RUN) == {
        "poles": 4, "positive": 3, "r_settled": (0.3, 0.4, 0.85), "hold_early": 2,
        "hold_32k": 1, "hold_late": 1, "reach_median": 64000, "reached": 3,
        "loss_settled": 3.88, "loss_final": 3.5,
    }  # fmt: skip


def test_summary_counts_a_pole_that_never_holds_as_late():
    rows = [*_rows(1, [0.5, 0.85, 0.9, 0.95, 1.0], [True, True, True, True, False]), *_loss()]
    assert seeds.summary(rows)["hold_late"] == 1


def test_the_figure_names_both_runs_and_their_pole_counts():
    svg = seeds.figure(RUN, RUN[:5] + _loss()).render()
    assert "original run (4 poles)" in svg
    assert "PolyPythias seed 1 (1 poles)" in svg
    # One ring per checkpoint of seed 1 only, and one more in the left panel's key.
    assert svg.count("ink ring") == len(STEPS) + 1
    assert svg.count(">seed 1<") == 2  # each panel's key names the run
