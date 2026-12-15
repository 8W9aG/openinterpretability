"""The figures of papers/verdict-reliability/README.md, from its results.jsonl (#3682).

Every mark has a text label as well as a colour. A row has its source's name beside it, and
a group of rows has its name above it.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "12s"
# The rows of the ladder figure, by group: the source's key and its label.
GROUPS = (
    (
        "scan",
        "Another scan, same explanation and test prompts",
        "c1",
        (
            ("sample_seed", "another sample of the same corpus"),
            ("fineweb_edu", "another corpus: educational web text"),
            ("code", "another corpus: source code"),
        ),
    ),
    (
        "test_prompts",
        "New test prompts, same explanation: repeated reviews",
        "c2",
        (
            ("rerun_30", "same testing model, 30 prompts"),
            ("rerun_sonnet", "same testing model, 20 prompts"),
            ("other_reviewer", "another testing model, 20 prompts"),
        ),
    ),
    (
        "later_review",
        "New test prompts, same explanation: later reviews in our set",
        "c2",
        (
            ("later_same_reviewer", "same testing model"),
            ("later_other_reviewer", "another testing model"),
        ),
    ),
    (
        "reading",
        "New explanation and new test prompts",
        "c3",
        (("fresh_two_corpora", "two new explanations, one from each corpus"),),
    ),
)
# The rows of the scale figure: the scan's name in the results and its label.
SCANS = (
    ("seed", "another sample seed"),
    ("fineweb-edu", "educational web text"),
    ("code", "source code"),
)
RATIO_TICKS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)


def table(rows: list[dict], name: str) -> list[dict]:
    """The rows of one table.

    Args:
        rows: The paper's results.
        name: The table's name.

    Examples:
        >>> table([{"table": "a"}, {"table": "b"}], "a")
        [{'table': 'a'}]
    """
    return [r for r in rows if r["table"] == name]


def percent(share: float) -> str:
    """A share as a percentage with one decimal place.

    Args:
        share: A share from 0 to 1.

    Examples:
        >>> percent(0.175)
        '17.5%'
    """
    return f"{100 * share:.1f}%"


def ladder(rows: list[dict]) -> Figure:  # long-function: one figure, drawn group by group
    """How often each source of change flips pass against not pass, with 95% intervals.

    The groups appear in order, so the figure builds up from the scan to a new explanation.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    source = {r["key"]: r for r in table(rows, "source")}
    fig = Figure(
        [
            "New test prompts or a new explanation flip a neuron explanation's review verdict",
            "up to one time in three, but a new scan of the same corpus almost never does",
        ],
        [
            "Share of verdicts that change between pass and not pass, with 95% intervals. A filled",
            "dot is the share in the sample; an open dot weights it to our set of explanations.",
        ],
        "; ".join(
            f"{label}: {source[key]['changed']} of {source[key]['n']} {source[key]['unit']}"
            for _, _, _, items in GROUPS
            for key, label in items
        ),
    )
    # Each group has a heading and one row per source, so the panel is as tall as the rows.
    sub, gap = 22, 30
    height = sum(len(items) * sub + gap for *_, items in GROUPS)
    panel = Panel(fig, (300, fig.body_top + 20, 400, height), (0, 0.6), (0, 1))
    panel.grid_x([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 1)
    y = panel.top
    for g, (_, name, colour, items) in enumerate(GROUPS):
        fig.text(20, y + 14, name, f"head g{g}")
        y += gap - 2
        for key, label in items:
            row = source[key]
            fig.text(30, y + 4, label, f"small g{g}")
            fig.line(panel.x(row["ci"][0]), y, panel.x(row["ci"][1]), y, f"range s{colour} g{g}")
            fig.dot(panel.x(row["rate"]), y, 5, f"f{colour} ring g{g}")
            if "weighted" in row:
                fig.dot(panel.x(row["weighted"]), y, 4, f"open s{colour} g{g}")
            fig.text(
                panel.x(row["ci"][1]) + 8,
                y + 4,
                f"{percent(row['rate'])} ({row['changed']}/{row['n']})",
                f"small g{g}",
            )
            y += sub
        y += 2
    # The groups appear one after another, from the scan to a new reading.
    for g in range(len(GROUPS)):
        fig.motion += reveal(f"g{g}", 5 + 22 * g, CYCLE)
    panel.x_title("share of verdicts that change between pass and not pass")
    fig.bottom = panel.top + panel.height + 40
    return fig


def spread_offset(i: int) -> float:
    """The vertical offset, in pixels, that keeps the dots of one row apart.

    Args:
        i: The dot's place in its row.

    Examples:
        >>> [spread_offset(i) for i in range(6)]
        [-6.0, -3.0, 0.0, 3.0, 6.0, -6.0]
    """
    return 3.0 * (i % 5 - 2)


def scales(rows: list[dict]) -> Figure:  # long-function: one figure, drawn row by row
    """Each record's scan maximum on another scan, as a ratio of its stored one.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = table(rows, "scale")
    by_scan = {key: [r for r in found if r["scan"].startswith(key)] for key, _ in SCANS}
    lost = {
        key: sum(r["stored_verified"] and not r["verified"] for r in items)
        for key, items in by_scan.items()
    }
    fig = Figure(
        [
            "The scan maximum hardly moves between samples of one corpus, but it moves both ways",
            "on another corpus, and mostly down on source code",
        ],
        [
            "Each dot is one explanation's scan maximum on another scan, divided by the maximum",
            "on its own scan (log scale). An orange dot passed on its own scan and fails here.",
        ],
        "; ".join(
            f"{label}: {len(by_scan[key])} scans, {lost[key]} passing explanations fail"
            for key, label in SCANS
        ),
    )
    # Each scan has one horizontal band. A log axis shows a ratio and its inverse as equal steps.
    block = 54
    panel = Panel(
        fig,
        (200, fig.body_top + 20, 500, block * len(SCANS)),
        (math.log(0.25), math.log(2.5)),
        (0, 1),
    )
    for tick in RATIO_TICKS:
        x = panel.x(math.log(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "axis" if tick == 1 else "grid")
        fig.text(x, panel.top + panel.height + 15, f"{tick:g}×", "small", "middle")
    # Sorting the dots by ratio and offsetting them in turn keeps close dots apart.
    for i, (key, label) in enumerate(SCANS):
        y = panel.top + i * block + block / 2
        fig.text(20, y - 4, label, "head")
        fig.text(20, y + 12, f"{len(by_scan[key])} scans, {lost[key]} fail", "small")
        ordered = sorted(by_scan[key], key=lambda r: r["ratio"])
        for j, r in enumerate(ordered):
            failed = r["stored_verified"] and not r["verified"]
            fig.dot(
                panel.x(math.log(r["ratio"])),
                y + spread_offset(j),
                4 if failed else 3,
                "fc2 ring" if failed else "fneutral",
            )
    panel.x_title("scan maximum on the other scan ÷ scan maximum on the explanation's own scan")
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {"ladder.svg": ladder(rows), "scales.svg": scales(rows)}
