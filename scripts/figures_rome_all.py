"""Figure for the all-VERIFIED-poles order-5362 runs of ``papers/rome-sequence`` (#16004)."""

from __future__ import annotations

from figure_svg import Figure, Panel
from figures_random_change_keep import _mark
from rome_all_stats import arm_tables

ORDER = (
    ("memit_held", "MEMIT, held cap"),
    ("memit_moving", "MEMIT, moving cap"),
    ("rome_held", "ROME, held cap"),
    ("rome_moving", "ROME, moving cap"),
    ("alphaedit", "AlphaEdit"),
)
MARKS = (
    (("all", "edits"), "instruct", "c1", "all 463 poles, edits", -7),
    (("orig180", "edits"), "low_rank", "c3", "original 88 poles, same edits", 0),
    (("all", "random"), "random", "c2", "all 463 poles, random null", 7),
)


def _lookup(by_arm: dict[str, list[dict]], orig: set[str]) -> dict[tuple, dict]:
    """Index ``curve`` rows by ``(arm, scope, kind, edits)`` for the 50 and 100 checkpoints.

    Args:
        by_arm: Mapping from arm label to JSONL rows.
        orig: Slugs of the original 180-pole subset.

    Returns:
        Dictionary of ``curve`` rows keyed by ``(arm, scope, kind, edits)``.
    """
    out = {}
    for label, rows in by_arm.items():
        for row in arm_tables(label, rows, orig, draws=0):
            if row["table"] == "curve" and row["edits"] in (50, 100):
                out[(label, row["scope"], row["kind"], row["edits"])] = row
    return out


def _legend(fig: Figure, y: float) -> None:
    """Draw the three-mark legend row below the panels.

    Args:
        fig: Target figure.
        y: Baseline vertical offset in pixels.
    """
    x = 24.0
    for _, which, colour, label, _ in MARKS:
        _mark(fig, which, x + 5, y - 4, 4.5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 34 + 5.8 * len(label)
    fig.bottom = y


def all_poles(by_arm: dict[str, list[dict]], orig: set[str]) -> Figure:
    """Compare keep shares and 95% Wilson intervals across all 463 poles and the original 88.

    Args:
        by_arm: Mapping from arm label to its expanded-sample JSONL rows.
        orig: Slugs of the original 180-pole subset.

    Returns:
        Two-panel figure at 50 and 100 edits.
    """
    table = _lookup(by_arm, orig)
    fig = Figure(
        ["Across all 463 poles above layer 2, the ranking of editors and caps holds"],
        [
            "Share of base-passing poles above layer 2 that keep at 50 and 100 edits (order 5362),"
            " with 95% Wilson intervals.",
            "Squares show the original 88-pole subset on the same edits; triangles show random"
            " nulls.",
        ],
        "",
    )
    top, height, ends = fig.body_top + 42, 42 * len(ORDER), []
    # Side-by-side panels separate mid-sequence (50) and end-of-sequence (100) keep shares.
    for p, n in enumerate((50, 100)):
        panel = Panel(fig, (148 + p * 310, top, 250, height), (0.0, 1.0), (len(ORDER), 0))
        panel.grid_x([0.0, 0.25, 0.5, 0.75, 1.0], 2)
        fig.text(panel.left, top - 14, f"after {n} edits", "small")
        fig.text(panel.left + 125, top + height + 36, "keep share above layer 2", "small", "middle")
        for idx, (arm, label) in enumerate(ORDER):
            if p == 0:
                fig.text(panel.left - 10, panel.y(idx + 0.5) + 4, label, "small", "end")
            for (scope, kind), which, colour, _, dy in MARKS:
                row = table[(arm, scope, kind, n)]
                y = panel.y(idx + 0.5) + dy
                fig.line(panel.x(row["ci95"][0]), y, panel.x(row["ci95"][1]), y, f"line s{colour}")
                _mark(fig, which, panel.x(row["share"]), y, 3.6, f"f{colour} ring")
            if n == 100:
                a, o = table[(arm, "all", "edits", 100)], table[(arm, "orig180", "edits", 100)]
                ends.append(
                    f"{label}: {a['keeps']}/{a['poles']} ({100 * a['share']:.1f}%) vs "
                    f"{o['keeps']}/{o['poles']} ({100 * o['share']:.1f}%) on original 88"
                )
    fig.alt = "At 100 edits: " + "; ".join(ends) + "."
    _legend(fig, top + height + 64)
    return fig
