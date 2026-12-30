"""Tests for OLMo 2 1B development figure and summary (#12508)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_development_olmo as olmo  # noqa: E402

STEPS = (0, 320000, 960000, 1907359, 1931211)


def _rows(pole, finals, holds):
    return [
        {
            "table": "pole",
            "slug": f"allenai--OLMo-2-0425-1B/L0/N{pole}-positive",
            "step": st,
            "r_final": r,
            "r_prev": None,
            "specificity": 0.9,
            "sensitivity": 0.8,
            "holds": h,
        }
        for st, r, h in zip(STEPS, finals, holds, strict=True)
    ]


def _loss():
    return [
        {"table": "loss", "step": st, "loss": loss}
        for st, loss in zip(STEPS, (11.9, 3.34, 3.29, 3.23, 3.15), strict=True)
    ]


RUN = [
    *_rows(1, [0.0, 0.4, 0.7, 0.9, 1.0], [False, False, True, True, True]),
    *_rows(2, [0.0, 0.2, 0.5, 0.7, 1.0], [False, False, False, False, True]),
    *_loss(),
]


def test_frac_scales_steps_and_handles_zero_total():
    assert olmo._frac(50, 100) == 50.0
    assert olmo._frac(50, 0) == 0.0


def test_summary_counts_stage1_and_stage2_poles():
    got = olmo.summary(RUN)
    assert got == {
        "poles": 2,
        "positive": 2,
        "stage1_step": 1907359,
        "final_step": 1931211,
        "r_stage1_end": (0.7, 0.8, 0.9),
        "hold_by_stage1_end": 1,
        "hold_final_only": 1,
        "reach_by_stage1_end": 1,
        "loss_stage1_end": 3.23,
        "loss_final": 3.15,
    }


def test_figure_renders_both_models_and_stage1_marker():
    pythia = [
        {
            "table": "pole",
            "slug": "EleutherAI--pythia-70m/L0/N1-positive",
            "step": st,
            "r_final": r,
            "r_prev": None,
            "specificity": 0.9,
            "sensitivity": 0.8,
            "holds": st >= 16000,
        }
        for st, r in ((0, 0.0), (16000, 0.6), (143000, 1.0))
    ] + [
        {"table": "loss", "step": 0, "loss": 11.1},
        {"table": "loss", "step": 16000, "loss": 3.62},
        {"table": "loss", "step": 143000, "loss": 3.59},
    ]
    svg = olmo.figure(pythia, RUN).render()
    assert "OLMo 2 1B (2)" in svg
    assert "Pythia-70m (1)" in svg
    assert "Stage 1 end" in svg
    # 5 checkpoints per panel + 1 legend ring per panel = 12 rings.
    assert svg.count("ink ring") == 2 * (len(STEPS) + 1)
