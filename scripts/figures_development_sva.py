"""Agreement-circuit sparsification and random-set null figure for neuron-development (#7186)."""

import math

from figure_svg import Figure, Panel

FIRST_LEARNED_STEP = 512  # First checkpoint where all four agreement templates have positive span.
STEP_TICKS = (512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000)
SIZE_TICKS = (1, 2, 5, 10, 20, 50, 100, 500, 1000)
SIZE_LABELS = (1, 2, 10, 50, 100, 1000)
DASH = ".dash{stroke-dasharray:6 4}"


def _lx(step: int) -> float:
    """Place ``step`` on a base-10 log axis.

    Args:
        step: Positive training step.

    Returns:
        Base-10 logarithm of ``step``.
    """
    return math.log10(step)


def _step_label(step: int) -> str:
    """Format a step tick label for the post-emergence range.

    Args:
        step: Training step to format.

    Returns:
        Short label such as ``512``, ``2k``, or ``143k``.
    """
    return f"{step // 1000}k" if step >= 1000 else str(step)


def _step_grid(panel: Panel) -> None:
    """Draw log-step vertical grid lines, tick labels, and the step-16k marker.

    Args:
        panel: Panel receiving the x-axis grid.
    """
    for tick in STEP_TICKS:
        x = panel.x(_lx(tick))
        panel.figure.line(x, panel.top, x, panel.top + panel.height, "grid")
        if tick in (512, 2000, 8000, 32000, 143000):
            panel.figure.text(
                x, panel.top + panel.height + 15, _step_label(tick), "small", "middle"
            )
    panel.x_title("training step (log scale)")
    panel.vertical(_lx(16_000), "dip")


def _left_panel(fig: Figure, learned: list[dict]) -> Panel:
    """Draw the log-scale circuit size curve from step 512 to step 143,000.

    Args:
        fig: Parent figure.
        learned: Checkpoint rows from step 512 onward, sorted by step.

    Returns:
        The populated left panel.
    """
    span = (_lx(400), _lx(170_000))
    panel = Panel(fig, (64, fig.body_top + 28, 300, 250), span, (0.0, math.log10(1200)))
    panel.head("Minimal 50% circuit size (neurons)")
    _step_grid(panel)
    for tick in SIZE_TICKS:
        y = panel.y(math.log10(tick))
        fig.line(panel.left, y, panel.left + panel.width, y, "grid")
        if tick in SIZE_LABELS:
            fig.text(panel.left - 8, y + 4, str(tick), "small", "end")
    xs = [_lx(r["step"]) for r in learned]
    ys = [math.log10(r["k50"]) for r in learned]
    panel.curve(xs, ys, "curve")
    # Mark measured checkpoints and annotate key sparsification milestones.
    labels = {512: (8, -6, "start"), 2000: (8, -6, "start"), 16000: (8, -6, "start")}
    for r in learned:
        cx, cy = panel.x(_lx(r["step"])), panel.y(math.log10(r["k50"]))
        fig.dot(cx, cy, 3.2, "ink")
        if r["step"] in labels:
            dx, dy, anchor = labels[r["step"]]
            fig.text(cx + dx, cy + dy, str(r["k50"]), "small", anchor)
    last = learned[-1]
    fig.text(
        panel.x(_lx(last["step"])) - 3,
        panel.y(math.log10(last["k50"])) - 9,
        str(last["k50"]),
        "small",
        "end",
    )
    fig.text(panel.x(_lx(16_000)) - 6, panel.y(math.log10(850)), "step 16k:", "small", "end")
    fig.text(
        panel.x(_lx(16_000)) - 6, panel.y(math.log10(850)) + 13, "loss settled", "small", "end"
    )
    return panel


def _right_panel(fig: Figure, learned: list[dict]) -> Panel:
    """Draw circuit necessity beside the 64-set random null 95th percentile.

    Args:
        fig: Parent figure.
        learned: Checkpoint rows from step 512 onward, sorted by step.

    Returns:
        The populated right panel.
    """
    span = (_lx(400), _lx(170_000))
    panel = Panel(fig, (436, fig.body_top + 28, 300, 250), span, (0.0, 1.2))
    panel.head("Necessity vs. 64-set random null")
    _step_grid(panel)
    panel.grid_y((0.0, 0.2, 0.5, 0.8, 1.0, 1.2), places=1)
    xs = [_lx(r["step"]) for r in learned]
    necs = [r["necessity"] for r in learned]
    null_med = [r["null_necessity_median"] for r in learned]
    null_p95 = [r["null_necessity_p95"] for r in learned]
    # Shade between null median and null 95th percentile so the null ceiling stays visible.
    upper = [(panel.x(x), panel.y(hi)) for x, hi in zip(xs, null_p95, strict=True)]
    lower = [(panel.x(x), panel.y(lo)) for x, lo in reversed(list(zip(xs, null_med, strict=True)))]
    fig.shaded(upper + lower, "fwash", 0.9)
    panel.curve(xs, necs, "curve")
    panel.curve(xs, null_p95, "line sneutral dash")
    for r in learned:
        fig.dot(panel.x(_lx(r["step"])), panel.y(r["necessity"]), 3.2, "ink")
        fig.dot(panel.x(_lx(r["step"])), panel.y(r["null_necessity_p95"]), 2.5, "sneutral ring")
    fig.text(panel.x(_lx(20_000)), panel.y(0.92), "necessity", "small")
    fig.text(panel.x(_lx(20_000)), panel.y(0.14), "null 95th pct.", "small")
    return panel


def figure(rows: list[dict]) -> Figure:
    """Build the agreement-circuit sparsification and null figure from ``results.sva.jsonl``.

    Args:
        rows: Loaded rows of ``papers/neuron-development/results.sva.jsonl``.

    Returns:
        Two-panel SVG ``Figure``.
    """
    learned = sorted(
        (r for r in rows if r.get("table") == "checkpoint" and r["step"] >= FIRST_LEARNED_STEP),
        key=lambda r: r["step"],
    )
    first_k, last_k = learned[0]["k50"], learned[-1]["k50"]
    # Plot from step 512 onward because earlier checkpoints have near-zero template spans.
    fig = Figure(
        [f"The agreement circuit shrinks from {first_k} neurons to {last_k} and beats its null"],
        [
            "Checkpoints from step 512 to step 143,000, where every template's ablation span",
            "is at least 0.20 nats. Left: minimal 50% circuit size on a log scale. Right:",
            "necessity (solid) against the 95th percentile of the layer-matched random null",
            "(64 sets, dashed, shaded to median).",
        ],
        f"Two panels over Pythia-70m checkpoints from step 512 to step 143,000. The left panel "
        f"shows minimal 50% circuit size falling from {first_k} neurons at step 512 to 237 at "
        f"step 2,000, 21 at step 16,000 and {last_k} at steps 128,000 and 143,000. The right "
        "panel shows necessity staying between 0.56 and 1.09 while the layer-matched random "
        "null 95th percentile falls from 0.220 to 0.0019.",
    )
    fig.motion += DASH
    left = _left_panel(fig, learned)
    _right_panel(fig, learned)
    fig.bottom = left.top + left.height + 36
    return fig
