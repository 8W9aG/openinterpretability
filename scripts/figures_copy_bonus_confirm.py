"""Data-driven figures for papers/copy-bonus-confirmation (#16208).

Every series is distinguished by line style, marker shape and direct labels, never colour alone.
"""

from __future__ import annotations

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

STYLE = ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}.open{fill:none;stroke-width:1.6}"
CYCLE = "7s"
HOLD_FROM = 80
MODEL_LABELS = (
    ("EleutherAI/pythia-70m", "Pythia-70m"),
    ("openai-community/gpt2", "GPT-2"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
)


def _find_arm(rows: list[dict], model: str, arm: str) -> dict:
    """Return the unique arm row for ``model`` and ``arm``.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        arm: Arm name (such as ``"missed"`` or ``"matched"``).
    """
    return next(r for r in rows if r["table"] == "arm" and r["model"] == model and r["arm"] == arm)


def _draws(rows: list[dict], model: str, pool: str) -> list[dict]:
    """Return all individual draw rows for ``model`` and ``pool``.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        pool: Random draw pool name.
    """
    return [r for r in rows if r["table"] == "draw" and r["model"] == model and r["pool"] == pool]


def _draw_summary(rows: list[dict], model: str, pool: str) -> dict:
    """Return the draw summary row for ``model`` and ``pool``.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        pool: Random draw pool name.
    """
    return next(
        r
        for r in rows
        if r["table"] == "draws_summary" and r["model"] == model and r["pool"] == pool
    )


def _draw_box(
    fig: Figure, panel: Panel, y_val: float, summary: dict, label: str, css_class: str
) -> None:
    """Draw a horizontal whisker-and-IQR bar at ``y_val`` with a median tick.

    Args:
        fig: Target SVG figure.
        panel: Panel providing coordinate transforms.
        y_val: Vertical panel coordinate for the bar.
        summary: Quantile summary dictionary.
        label: Left-side row label.
        css_class: CSS class for the IQR box.
    """
    y = panel.y(y_val)
    fig.line(panel.x(summary["min"]), y, panel.x(summary["max"]), y, "line sneutral dash")
    fig.line(panel.x(summary["p05"]), y, panel.x(summary["p95"]), y, "line sneutral")
    x25, x75 = panel.x(summary["p25"]), panel.x(summary["p75"])
    fig.bar(x25, y - 8, max(2.0, x75 - x25), 16, css_class)
    xm = panel.x(summary["median"])
    fig.line(xm, y - 11, xm, y + 11, "curve")
    fig.text(panel.left - 8, y + 4, label, "small", "end")


def draw_distribution(rows: list[dict]) -> Figure:  # long-function: two panels + legend
    """Pythia-70m 100-draw random control distribution vs ablation-matched arm.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    model = "EleutherAI/pythia-70m"
    matched = _find_arm(rows, model, "matched")
    missed = _find_arm(rows, model, "missed")
    all_d = _draws(rows, model, "random_all")
    dis_d = _draws(rows, model, "random_disjoint")
    fig = Figure(
        ["Random missed-copy draws span +80 to +107 net gain on LAMBADA"],
        [
            "100 random draws of 20 missed copies on Pythia-70m: all 148 proxies (filled)",
            "and 128 disjoint proxies (open). Square marks the matched set (+99).",
        ],
        "Two panels for Pythia-70m. Left: scatter of fitted copy bonus (0.52 to 0.75) against "
        "held-out LAMBADA net gain (+80 to +107) across 100 random draws from all 148 missed "
        "copies and 100 disjoint draws from 128 unmatched copies, with the matched arm at "
        "bonus 0.700 and net +99. Right: box-and-whisker summaries of both random pools.",
    )
    fig.motion += STYLE
    # Left panel: bonus vs held-out LAMBADA net gain scatter.
    left = Panel(fig, (66, fig.body_top + 28, 310, 190), (0.50, 0.76), (76, 110))
    left.head("Fitted bonus vs held-out LAMBADA net gain")
    for xtick in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        x = left.x(xtick)
        fig.line(x, left.top, x, left.top + left.height, "grid")
        fig.text(x, left.top + left.height + 15, f"{xtick:.2f}", "small", "middle")
    for ytick in (80, 90, 100, 110):
        y = left.y(ytick)
        fig.line(left.left, y, left.left + left.width, y, "grid")
        fig.text(left.left - 8, y + 4, f"+{ytick}", "small", "end")
    for d in all_d:
        x, y = left.x(d["bonus"]), left.y(d["benchmarks"]["lambada-heldout"]["net"])
        fig.dot(x, y, 3, "fneutral")
    for d in dis_d:
        x, y = left.x(d["bonus"]), left.y(d["benchmarks"]["lambada-heldout"]["net"])
        fig.dot(x, y, 3.2, "sneutral open")
    mx, my = left.x(matched["bonus"]), left.y(matched["benchmarks"]["lambada-heldout"]["net"])
    fig.bar(mx - 5, my - 5, 10, 10, "ink")
    fig.text(mx - 8, my - 8, "matched (+99)", "small", "end")
    fx, fy = left.x(missed["bonus"]), left.y(missed["benchmarks"]["lambada-heldout"]["net"])
    fig.dot(fx, fy, 4.5, "ink ring")
    left.x_title("fitted copy bonus b")
    # Right panel: horizontal quantile summaries vs matched line.
    right = Panel(fig, (490, fig.body_top + 28, 220, 190), (76, 110), (0, 3))
    right.head("100-draw net gain distribution")
    for xtick in (80, 90, 100, 110):
        x = right.x(xtick)
        fig.line(x, right.top, x, right.top + right.height, "grid")
        fig.text(x, right.top + right.height + 15, f"+{xtick}", "small", "middle")
    s_all = _draw_summary(rows, model, "random_all")["benchmarks"]["lambada-heldout"]["net"]
    s_dis = _draw_summary(rows, model, "random_disjoint")["benchmarks"]["lambada-heldout"]["net"]
    _draw_box(fig, right, 2.0, s_all, "all 148", "fneutral")
    _draw_box(fig, right, 1.0, s_dis, "128 disjoint", "sneutral open")
    xm = right.x(matched["benchmarks"]["lambada-heldout"]["net"])
    fig.line(xm, right.top, xm, right.top + right.height, "line sneutral dash")
    fig.text(xm - 5, right.top + 14, "matched (+99)", "small", "end")
    right.x_title("held-out LAMBADA net gain")
    fig.legend(
        fig.bottom + 56,
        [("fneutral", "all-148 draw"), ("sneutral open", "disjoint draw"), ("ink", "matched set")],
    )
    fig.bottom += 60
    return fig


def _animate_sweep(fig: Figure, frames: list, bonuses: list[float]) -> None:
    """Step moving markers along each model's LAMBADA and WikiText-2 sweep curves.

    Args:
        fig: Target SVG figure.
        frames: List of ``(panel, lam_pts, wt_pts)`` tuples per model.
        bonuses: Measured copy bonus values along the sweep grid.
    """
    # Each frame is one measured bonus on the 0.0..2.0 grid.
    for i, (panel, lam_pts, wt_pts) in enumerate(frames):
        lam_stops = even_stops([translate(panel.x(x), panel.y(y)) for x, y in lam_pts], HOLD_FROM)
        wt_stops = even_stops([translate(panel.x(x), panel.y(y)) for x, y in wt_pts], HOLD_FROM)
        lam_end, wt_end = lam_stops[-1][1], wt_stops[-1][1]
        fig.motion += animate(
            f"lam{i}", lam_stops, CYCLE, timing="step-end", hold=lam_end, rest=lam_end
        )
        fig.motion += animate(
            f"wt{i}", wt_stops, CYCLE, timing="step-end", hold=wt_end, rest=wt_end
        )
        fig.dot(0, 0, 4, f"ink ring lam{i}")
        fig.dot(0, 0, 3.5, f"sneutral open wt{i}")
    # Display the current bonus value beside the top-right panel as the dots step.
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(bonuses), HOLD_FROM)]
    first = frames[0][0]
    for (cls, css), bval in zip(counter("bnow", starts, CYCLE), bonuses, strict=True):
        fig.motion += css
        fig.text(
            first.left + 3 * 228 - 28,
            first.top - 22,
            f"b = {bval:.1f}",
            f"small {cls}",
            "end",
        )


def bonus_curves(rows: list[dict]) -> Figure:  # long-function: three panels + animation
    """Animated bonus sweep from 0.0 to 2.0 across three models and three benchmarks.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Higher copy bonuses gain on LAMBADA while losing on fresh WikiText-2"],
        [
            "Net gain from b = 0.0 to 2.0 on LAMBADA (solid), fresh WikiText-2 (dashed)",
            "and ARC-Easy (dotted). Vertical line marks each model's fitted missed-set bonus.",
            "Moving dots step through each measured bonus.",
        ],
        "Three panels for Pythia-70m, GPT-2 and Qwen2.5-0.5B. As the copy bonus rises from 0.0 "
        "to 2.0, held-out LAMBADA net gains climb strongly on all three models (peaking at +184, "
        "+180 and +81), whereas fresh WikiText-2 turns negative and ARC-Easy stays near zero or "
        "declines. Moving dots step along the measured bonus grid.",
    )
    fig.motion += STYLE
    frames = []
    bonuses: list[float] = []
    # Draw one sweep panel per model with identical x and y scales for direct comparison.
    for col, (model, label) in enumerate(MODEL_LABELS):
        sw = sorted(
            [r for r in rows if r["table"] == "sweep" and r["model"] == model],
            key=lambda r: r["bonus"],
        )
        if not bonuses:
            bonuses = [r["bonus"] for r in sw]
        panel = Panel(fig, (64 + col * 228, fig.body_top + 32, 196, 180), (0.0, 2.0), (-60, 200))
        panel.head(label)
        for ytick in (-50, 0, 50, 100, 150, 200):
            y = panel.y(ytick)
            fig.line(panel.left, y, panel.left + panel.width, y, "line" if ytick == 0 else "grid")
            if col == 0:
                sign = "+" if ytick > 0 else ""
                fig.text(panel.left - 6, y + 4, f"{sign}{ytick}", "small", "end")
        for xtick in (0.0, 0.5, 1.0, 1.5, 2.0):
            fig.text(
                panel.x(xtick), panel.top + panel.height + 15, f"{xtick:.1f}", "small", "middle"
            )
        xs = [r["bonus"] for r in sw]
        lam_ys = [r["benchmarks"]["lambada-heldout"]["net"] for r in sw]
        wt_ys = [r["benchmarks"]["wikitext-fresh"]["net"] for r in sw]
        arc_ys = [r["benchmarks"]["arc-easy"]["net"] for r in sw]
        panel.curve(xs, lam_ys, "curve")
        panel.curve(xs, wt_ys, "line sneutral dash")
        panel.curve(xs, arc_ys, "line sneutral dot")
        fitted_b = _find_arm(rows, model, "missed")["bonus"]
        xf = panel.x(fitted_b)
        fig.line(xf, panel.top, xf, panel.top + panel.height, "line sneutral dot")
        fig.text(xf + 4, panel.top + 12, f"b={fitted_b:.2f}", "small", "start")
        panel.x_title("copy bonus b")
        lam_pts = list(zip(xs, lam_ys, strict=True))
        wt_pts = list(zip(xs, wt_ys, strict=True))
        frames.append((panel, lam_pts, wt_pts))
    _animate_sweep(fig, frames, bonuses)
    fig.legend(
        fig.bottom + 56,
        [
            ("ink", "LAMBADA held-out, solid"),
            ("fneutral", "WikiText-2 fresh, dashed"),
            ("sneutral open", "ARC-Easy, dotted"),
        ],
    )
    fig.bottom += 60
    return fig


def cross_model_summary(rows: list[dict]) -> Figure:  # long-function: three diverging panels
    """Paired gains and losses at each model's fitted missed-copy bonus across benchmarks.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Gains hold across all three models, while non-copyable losses grow with strength"],
        [
            "Paired gains (filled, right) and losses (open, left) at each model's fitted",
            "missed-copy bonus on LAMBADA (4,122), fresh WikiText-2 (1,000) and ARC-Easy (2,376).",
        ],
        "Three panels showing paired gains and losses for Pythia-70m, GPT-2 and Qwen2.5-0.5B at "
        "their fitted missed-copy bonuses. On LAMBADA gains far exceed losses (+102/-8, +112/-14, "
        "+103/-45). On fresh WikiText-2 losses match or exceed gains (+9/-9, +10/-12, +5/-19). "
        "ARC-Easy shows small balanced flips (+19/-26, +18/-18, +11/-13).",
    )
    fig.motion += STYLE
    specs = (
        ("lambada-heldout", "LAMBADA held-out (4,122)", (-85, 145), (-50, 0, 50, 100)),
        ("wikitext-fresh", "WikiText-2 fresh (1,000)", (-35, 30), (-20, 0, 20)),
        ("arc-easy", "ARC-Easy (2,376)", (-45, 40), (-30, 0, 30)),
    )
    # Draw one diverging-bar panel per benchmark across the three models.
    for col, (bkey, title, xlim, xticks) in enumerate(specs):
        left_x = 96 + col * 218
        panel = Panel(fig, (left_x, fig.body_top + 28, 178, 146), xlim, (0, 3.4))
        panel.head(title)
        x0 = panel.x(0)
        fig.line(x0, panel.top, x0, panel.top + panel.height, "line")
        for xt in xticks:
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            sign = "+" if xt > 0 else ""
            fig.text(x, panel.top + panel.height + 15, f"{sign}{xt}", "small", "middle")
        for row_idx, (model, mlabel) in enumerate(MODEL_LABELS):
            yc = panel.y(2.7 - row_idx * 1.0)
            if col == 0:
                fig.text(panel.left - 8, yc + 4, mlabel, "small", "end")
            entry = _find_arm(rows, model, "missed")["benchmarks"][bkey]
            g, lo = entry["gains"], entry["losses"]
            xg, xl = panel.x(g), panel.x(-lo)
            fig.bar(x0, yc - 9, max(1.0, xg - x0), 18, "ink")
            fig.bar(xl, yc - 9, max(1.0, x0 - xl), 18, "sneutral open")
            fig.text(xg + 4, yc + 4, f"+{g}", "small", "start")
            fig.text(xl - 4, yc + 4, f"-{lo}", "small", "end")
        panel.x_title("items changed")
    fig.legend(fig.bottom + 56, [("ink", "gains (0 -> 1)"), ("sneutral open", "losses (1 -> 0)")])
    fig.bottom += 60
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/copy-bonus-confirmation.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    return {
        "draw_distribution.svg": draw_distribution(rows),
        "bonus_curves.svg": bonus_curves(rows),
        "cross_model_summary.svg": cross_model_summary(rows),
    }
