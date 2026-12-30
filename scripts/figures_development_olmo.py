"""Figure 10 of papers/neuron-development: OLMo 2 1B beside Pythia-70m (#12508).

Pythia-70m's poles are in ``results.jsonl`` (143,000 steps). OLMo 2 1B's poles are in
``results.olmo2.jsonl`` (1,931,211 steps across Stage 1 and Stage 2). Both runs align by
fraction of training steps so their trajectories can be compared directly:

    uv run python scripts/figures_development_olmo.py
"""

import json
from pathlib import Path

from figure_svg import Figure, Panel
from figures_development import (
    DASH,
    _bands,
    _positive,
    _quartiles,
    holds_from,
)

PAPER = Path(__file__).parents[1] / "papers" / "neuron-development"
TICKS = (0, 25, 50, 75, 100)
FORMED = 0.8  # correlation with the final form that counts as formed (paper, Table 2)


def _frac(step: int, total: int) -> float:
    """Training progress as a percentage of ``total`` steps.

    Args:
        step: Checkpoint step number.
        total: Final checkpoint step number in the run.
    """
    return 100.0 * step / total if total else 0.0


def summary(rows: list[dict]) -> dict:
    """Key trajectory measures of an OLMo 2 1B run from its result rows.

    Args:
        rows: Result rows containing ``pole`` and ``loss`` tables.

    Returns:
        Dictionary of pole counts, quartile correlations at Stage 1's end, holding counts,
        median adjacent correlation across equal late Stage 1 intervals, and Stage 1 / Stage 2
        losses.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    positive = _positive(poles)
    losses = {r["step"]: r["loss"] for r in rows if r["table"] == "loss"}
    steps = sorted(losses)
    final_step = steps[-1]
    # Compare Stage 1's end (second-to-last checkpoint) against the Stage 2 final checkpoint.
    stage1_step = steps[-2] if len(steps) >= 2 else final_step
    at_stage1 = [
        r["r_final"] for r in positive if r["step"] == stage1_step and r["r_final"] is not None
    ]
    start = holds_from(poles)
    reached = [
        next(
            (
                r["step"]
                for r in sorted((x for x in positive if x["slug"] == slug), key=lambda x: x["step"])
                if r["r_final"] is not None and r["r_final"] >= FORMED
            ),
            None,
        )
        for slug in sorted({r["slug"] for r in positive})
    ]
    return {
        "poles": len({r["slug"] for r in poles}),
        "positive": len({r["slug"] for r in positive}),
        "stage1_step": stage1_step,
        "final_step": final_step,
        "r_stage1_end": tuple(round(v, 2) for v in _quartiles(at_stage1)) if at_stage1 else None,
        "hold_by_stage1_end": sum(s is not None and s <= stage1_step for s in start.values()),
        "hold_final_only": sum(s is None or s > stage1_step for s in start.values()),
        "reach_by_stage1_end": sum(s is not None and s <= stage1_step for s in reached),
        "loss_stage1_end": round(losses[stage1_step], 2),
        "loss_final": round(losses[final_step], 2),
    }


def _panels(fig: Figure, stage1_pct: float) -> tuple[Panel, Panel]:
    """Two side-by-side panels over fraction of training steps (0% to 100%).

    Args:
        fig: Figure to add the two panels to.
        stage1_pct: Percentage position of the last Stage 1 checkpoint.
    """
    span = (-2.0, 102.0)
    left = Panel(fig, (64, fig.body_top + 28, 300, 240), span, (-0.1, 1.0))
    right = Panel(fig, (436, fig.body_top + 28, 300, 240), span, (0.0, 1.0))
    heads = ("Correlation with the final form", "Share whose explanation holds from here on")
    for panel, head in zip((left, right), heads, strict=True):
        panel.head(head)
        for tick in TICKS:
            fig.line(panel.x(tick), panel.top, panel.x(tick), panel.top + panel.height, "grid")
            fig.text(panel.x(tick), panel.top + panel.height + 15, f"{tick}%", "small", "middle")
        panel.x_title("fraction of training steps")
        panel.grid_y((0.0, 0.5, 1.0), places=1)
        panel.vertical(stage1_pct, "dip")
    fig.text(left.x(stage1_pct) - 6, left.y(0.06), "Stage 1 end", "small", "end")
    fig.text(right.x(stage1_pct) - 6, right.y(0.50), "Stage 1 end", "small", "end")
    return left, right


def _step_curve(
    panel: Panel, start: dict[str, int | None], steps: list[int], total: int, css: str, rings: bool
) -> None:
    """Plot the share of explanations holding without a break from each checkpoint on.

    Args:
        panel: Panel to draw on.
        start: Mapping from pole slug to the first step from which it holds without a break.
        steps: Ordered checkpoint steps of the run.
        total: Final checkpoint step of the run.
        css: CSS class for the curve.
        rings: Whether to mark each checkpoint with an open ring.
    """
    n = len(start)
    share = [sum(st is not None and st <= s for st in start.values()) / n for s in steps]
    xs, ys = [], []
    for i, s in enumerate(steps):
        fx = _frac(s, total)
        if i:
            xs.append(fx)
            ys.append(share[i - 1])
        xs.append(fx)
        ys.append(share[i])
    panel.curve(xs, ys, css)
    if rings:
        for s, y in zip(steps, share, strict=True):
            panel.figure.dot(panel.x(_frac(s, total)), panel.y(y), 3, "ink ring")


def _draw_legend(panel: Panel, x0: float, x1: float, y_top: float, n_o: int, p_count: int) -> None:
    """Draw the two-entry OLMo 2 1B / Pythia-70m key on ``panel``.

    Args:
        panel: Panel to place the key on.
        x0: Left x coordinate of the sample stroke (in training-percentage units).
        x1: Right x coordinate of the sample stroke.
        y_top: Vertical position of the top legend entry.
        n_o: OLMo 2 1B pole count shown in the label.
        p_count: Pythia-70m pole count shown in the label.
    """
    panel.curve([x0, x1], [y_top, y_top], "curve")
    panel.figure.dot(panel.x((x0 + x1) / 2), panel.y(y_top), 3, "ink ring")
    panel.figure.text(panel.x(x1 + 3), panel.y(y_top) + 4, f"OLMo 2 1B ({n_o})", "small")
    panel.curve([x0, x1], [y_top - 0.11, y_top - 0.11], "line sneutral dash")
    panel.figure.text(
        panel.x(x1 + 3), panel.y(y_top - 0.11) + 4, f"Pythia-70m ({p_count})", "small"
    )


def figure(pythia: list[dict], olmo: list[dict]) -> Figure:
    """Compare OLMo 2 1B and Pythia-70m by fraction of training steps.

    Args:
        pythia: Result rows of the main Pythia-70m run (``results.jsonl``).
        olmo: Result rows of the OLMo 2 1B run (``results.olmo2.jsonl``).
    """
    p_poles = [r for r in pythia if r["table"] == "pole"]
    o_poles = [r for r in olmo if r["table"] == "pole"]
    p_steps = sorted({r["step"] for r in pythia if r["table"] == "loss"})
    o_steps = sorted({r["step"] for r in olmo if r["table"] == "loss"})
    p_total, o_total = p_steps[-1], o_steps[-1]
    stage1_pct = _frac(o_steps[-2] if len(o_steps) >= 2 else o_total, o_total)
    n_p, n_p_pos = len({r["slug"] for r in p_poles}), len({r["slug"] for r in _positive(p_poles)})
    n_o = len({r["slug"] for r in o_poles})
    fig = Figure(
        ["OLMo 2 1B's poles keep changing through Stage 1 and shift again in Stage 2"],
        [
            f"Solid, with band and rings: OLMo 2 1B ({n_o} poles, 14 checkpoints to 4.05T tokens).",
            f"Dashed: Pythia-70m ({n_p_pos} positive poles left, {n_p} right, to 300B tokens),",
            "aligned by fraction of training steps. Vertical line: Stage 1 end (98.8% of steps).",
        ],
        "Two panels over fraction of training steps comparing OLMo 2 1B and Pythia-70m: "
        "median correlation with the final form on the left, and the share of explanations "
        "holding without a break on the right.",
    )
    fig.motion += DASH
    left, right = _panels(fig, stage1_pct)
    # OLMo 2 1B gets the shaded IQR band and rings; Pythia-70m stays dashed for contrast.
    o_bands = _bands(_positive(o_poles), "r_final")
    upper = [(left.x(_frac(st, o_total)), left.y(hi)) for st, _, _, hi in o_bands]
    lower = [(left.x(_frac(st, o_total)), left.y(lo)) for st, lo, _, _ in reversed(o_bands)]
    fig.shaded(upper + lower, "fwash", 0.9)
    left.curve([_frac(b[0], o_total) for b in o_bands], [b[2] for b in o_bands], "curve")
    for st, _, med, _ in o_bands:
        fig.dot(left.x(_frac(st, o_total)), left.y(med), 3, "ink ring")
    p_bands = _bands(_positive(p_poles), "r_final")
    left.curve(
        [_frac(b[0], p_total) for b in p_bands], [b[2] for b in p_bands], "line sneutral dash"
    )
    _step_curve(right, holds_from(p_poles), p_steps, p_total, "line sneutral dash", rings=False)
    _step_curve(right, holds_from(o_poles), o_steps, o_total, "curve", rings=True)
    _draw_legend(left, 44, 56, 0.30, n_o, n_p_pos)
    _draw_legend(right, 4, 16, 0.93, n_o, n_p)
    fig.bottom = left.top + left.height + 36
    return fig


def _read(name: str) -> list[dict]:
    """Read one JSONL results file of the paper.

    Args:
        name: File name under ``papers/neuron-development/``.
    """
    return [json.loads(line) for line in (PAPER / name).read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    print("results.olmo2.jsonl", summary(_read("results.olmo2.jsonl")))
