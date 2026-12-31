"""Local learning coefficient figure for papers/neuron-development (#12509)."""

from __future__ import annotations

import math
import statistics

from figure_svg import Figure, Panel
from figures_development import _positive

STEP_TICKS = (1, 10, 100, 1000, 10000, 100000)
STEP_LABELS = {1: "1", 10: "10", 100: "100", 1000: "1k", 10000: "10k", 100000: "100k"}
DASH = ".dash{stroke-dasharray:6 4}"


def _lx(step: int) -> float:
    """Place ``step`` on a base-10 log axis using ``log10(step + 1)``.

    Args:
        step: Non-negative training step.

    Returns:
        Base-10 logarithm of ``step + 1``.
    """
    return math.log10(step + 1)


def _late_points(
    llc_rows: list[dict], late_rows: list[dict]
) -> list[tuple[int, float, float, int]]:
    """Pair each late-grid interval's LLC rise per 8,000 steps with pole movement and failures.

    Args:
        llc_rows: Rows from ``results.llc.jsonl``.
        late_rows: Rows from ``results.late.jsonl``.

    Returns:
        Tuples ``(step, dllc_per_8k, movement, failures)`` in step order.
    """
    primary = {
        r["step"]: r["llc_mean"]
        for r in llc_rows
        if r.get("table") == "checkpoint" and r.get("tag") == "primary"
    }
    poles = _positive([r for r in late_rows if r.get("table") == "pole"])
    all_poles = [r for r in late_rows if r.get("table") == "pole"]
    steps = sorted({r["step"] for r in all_poles})
    out: list[tuple[int, float, float, int]] = []
    for s0, s1 in zip(steps[:-1], steps[1:], strict=True):
        rate = (primary[s1] - primary[s0]) / ((s1 - s0) / 8_000.0)
        r_prev = [r["r_prev"] for r in poles if r["step"] == s1 and r.get("r_prev") is not None]
        fails = sum(not r["holds"] for r in all_poles if r["step"] == s1)
        out.append((s1, rate, 1.0 - statistics.median(r_prev), fails))
    return out


def _left_panel(fig: Figure, primary: list[dict], sens: list[dict]) -> Panel:
    """Draw the LLC trajectory across all 28 checkpoints on a log step scale.

    Args:
        fig: Parent figure.
        primary: Primary-setting checkpoint rows sorted by step.
        sens: Sensitivity-setting checkpoint rows sorted by step.

    Returns:
        Populated left panel.
    """
    span = (_lx(0), _lx(170_000))
    panel = Panel(fig, (64, fig.body_top + 28, 330, 240), span, (-30.0, 560.0))
    panel.head("Local learning coefficient across training")
    for tick in STEP_TICKS:
        x = panel.x(_lx(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, STEP_LABELS[tick], "small", "middle")
    panel.x_title("training step (log scale)")
    panel.grid_y((0, 100, 200, 300, 400, 500), places=0)
    # Mark step 16,000 so the post-plateau surge is visible beside settled loss.
    panel.vertical(_lx(16_000), "dip")
    xs = [_lx(r["step"]) for r in primary]
    ys = [r["llc_mean"] for r in primary]
    panel.curve(xs, ys, "curve")
    for r in primary:
        fig.dot(panel.x(_lx(r["step"])), panel.y(r["llc_mean"]), 2.6, "ink")
    if sens:
        panel.curve(
            [_lx(r["step"]) for r in sens],
            [r["llc_mean"] for r in sens],
            "line sneutral dash",
        )
    fig.text(panel.x(_lx(16_000)) - 6, panel.y(470), "step 16k:", "small", "end")
    fig.text(panel.x(_lx(16_000)) - 6, panel.y(470) + 13, "loss settled", "small", "end")
    p512 = next(r for r in primary if r["step"] == 512)
    fig.text(panel.x(_lx(512)), panel.y(p512["llc_mean"]) - 9, "512", "small", "middle")
    last = primary[-1]
    fig.text(
        panel.x(_lx(last["step"])) - 6,
        panel.y(last["llc_mean"]) - 8,
        f"{last['llc_mean']:.0f}",
        "small",
        "end",
    )
    return panel


def _right_panel(fig: Figure, points: list[tuple[int, float, float, int]]) -> Panel:
    """Plot late-grid LLC rise per 8,000 steps against median pole movement.

    Args:
        fig: Parent figure.
        points: Tuples ``(step, dllc_per_8k, movement, failures)`` for late intervals.

    Returns:
        Populated right panel.
    """
    panel = Panel(fig, (460, fig.body_top + 28, 276, 240), (15.0, 70.0), (0.04, 0.095))
    panel.head("Late grid: \u0394\u03bb\u0302 vs. pole movement")
    for tick in (20, 30, 40, 50, 60, 70):
        x = panel.x(tick)
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, str(tick), "small", "middle")
    panel.x_title("\u0394\u03bb\u0302 per 8,000 steps")
    panel.grid_y((0.04, 0.05, 0.06, 0.07, 0.08, 0.09), places=2)
    # Hand-place interval labels to avoid overlaps near steps 120k and 143k.
    offsets = {
        72_000: (6, -4, "start"),
        80_000: (6, -4, "start"),
        88_000: (6, -4, "start"),
        96_000: (6, -4, "start"),
        104_000: (0, -8, "middle"),
        112_000: (-6, -4, "end"),
        120_000: (-6, 12, "end"),
        128_000: (6, 10, "start"),
        136_000: (0, -8, "middle"),
        143_000: (6, -6, "start"),
    }
    for step, rate, move, _ in points:
        cx, cy = panel.x(rate), panel.y(move)
        fig.dot(cx, cy, 3.6, "ink")
        dx, dy, anchor = offsets.get(step, (6, -4, "start"))
        fig.text(cx + dx, cy + dy, f"{step // 1000}k", "small", anchor)
    fig.text(panel.x(68), panel.y(0.088), "Spearman \u03c1 = \u22120.28", "small", "end")
    return panel


def figure(llc_rows: list[dict], late_rows: list[dict]) -> Figure:
    """Build Figure 11: LLC trajectory across training and late-grid alignment scatter.

    Args:
        llc_rows: Rows from ``results.llc.jsonl``.
        late_rows: Rows from ``results.late.jsonl``.

    Returns:
        The complete figure.
    """
    primary = sorted(
        (r for r in llc_rows if r.get("table") == "checkpoint" and r.get("tag") == "primary"),
        key=lambda r: r["step"],
    )
    sens = sorted(
        (r for r in llc_rows if r.get("table") == "checkpoint" and r.get("tag") == "sensitivity"),
        key=lambda r: r["step"],
    )
    # Pair primary and sensitivity curves with the 10 late-grid intervals.
    points = _late_points(llc_rows, late_rows)
    fig = Figure(
        [
            "The local learning coefficient surges after the loss settles,",
            "but its late changes do not track the poles",
        ],
        [
            "Left: local learning coefficient (mean of four seeds, solid) across 28 Pythia-70m",
            "checkpoints, with the smaller step-size sensitivity sweep dashed. Right: across ten",
            "late intervals (64,000 to 143,000), Δλ̂ per 8,000 steps against median pole",
            "movement (1 minus adjacent correlation).",
        ],
        "Left: the local learning coefficient rises to 70 at step 512, dips to 38 at step 4,000, "
        "stays flat to step 16,000, then climbs twelvefold to 504 at step 143,000. Right: late "
        "intervals with larger rises in the local learning coefficient do not show larger pole "
        "movement.",
    )
    fig.motion += DASH
    _left_panel(fig, primary, sens)
    _right_panel(fig, points)
    return fig
