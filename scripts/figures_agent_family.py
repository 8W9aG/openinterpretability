"""Figures for papers/agent-family-comparison, from its results.jsonl."""

from __future__ import annotations

from figure_motion import counter, reveal
from figure_svg import Figure, Panel

CYCLE = "9s"
FAMILIES = (
    ("deepseek", "DeepSeek", "c1", "fc1"),
    ("groq", "Groq GPT-OSS 120B", "c2", "fc2"),
)
STATUS_LABELS = {
    "VERIFIED": "passed",
    "NEEDS_REVISION": "partial pass",
    "REJECTED": "failed",
}


def _units(rows: list[dict]) -> list[dict]:
    """Return the unit rows, in sample order.

    Args:
        rows: The paper's results.

    Returns:
        The unit rows.
    """
    return [row for row in rows if row["table"] == "unit"]


def _family(rows: list[dict], family: str) -> dict:
    """Return one family's overall summary row.

    Args:
        rows: The paper's results.
        family: Family name.

    Returns:
        The summary row.
    """
    return next(
        row
        for row in rows
        if row["table"] == "family" and row["scope"] == "all" and row["family"] == family
    )


def _series(rows: list[dict], family: str) -> list[tuple[float, int]]:
    """Return the cumulative cost and passing count after each completed unit.

    Args:
        rows: The paper's results.
        family: Family name.

    Returns:
        ``(cost_usd, passed_count)`` points, starting at ``(0.0, 0)``.
    """
    points = [(0.0, 0)]
    cost, passed = 0.0, 0
    for row in _units(rows):
        if row["family"] != family or not row["record"]:
            continue
        cost += row["cost_usd"]
        passed += int(row["verified"])
        points.append((cost, passed))
    return points


def _short(unit: str) -> str:
    """Return a compact unit label from its slug.

    Args:
        unit: Unit slug, such as ``EleutherAI--pythia-70m/L3/N1180-positive``.

    Returns:
        A label such as ``pythia-70m L3/N1180+``.
    """
    model, layer, neuron = unit.split("/")
    short_model = model.replace("--", "/").split("/")[-1]
    pole = "+" if neuron.endswith("-positive") else "−"
    number = neuron.split("-")[0]
    return f"{short_model} {layer}/{number}{pole}"


def _status_mark(fig: Figure, x: float, y: float, status: str | None, colour: str) -> None:
    """Draw a mark for a verdict status: filled dot, open dot or cross.

    Args:
        fig: Target figure.
        x: Horizontal centre in pixels.
        y: Vertical centre in pixels.
        status: Verdict status, or None.
        colour: Family colour suffix: ``1`` or ``2``.
    """
    if status == "VERIFIED":
        fig.dot(x, y, 5, f"fc{colour} ring")
    elif status == "NEEDS_REVISION":
        fig.dot(x, y, 4.5, f"open sc{colour}")
    elif status == "REJECTED":
        fig.line(x - 4, y - 4, x + 4, y + 4, f"line sc{colour}")
        fig.line(x - 4, y + 4, x + 4, y - 4, f"line sc{colour}")


def _status_legend(fig: Figure, y: float) -> None:
    """Draw the shared status-symbol legend.

    Args:
        fig: Target figure.
        y: Baseline of the legend row.
    """
    x = 20.0
    for status, label, colour in (
        ("VERIFIED", "passed the review", "1"),
        ("NEEDS_REVISION", "passed some checks", "1"),
        ("REJECTED", "failed the review", "1"),
    ):
        _status_mark(fig, x + 5, y - 4, status, colour)
        fig.text(x + 15, y, label)
        x += 42 + 6.5 * len(label)


def spend(rows: list[dict]) -> Figure:  # long-function: one animated panel with its traces
    """Cumulative cost and passing explanations across the paired units, in sample order.

    Args:
        rows: The paper's results.

    Returns:
        The animated figure.
    """
    summaries = {name: _family(rows, name) for name, *_ in FAMILIES}
    series = {name: _series(rows, name) for name, *_ in FAMILIES}
    # Size the axes from the observed cumulative totals and pass counts.
    top = max(point[0] for points in series.values() for point in points)
    most = max(point[1] for points in series.values() for point in points)
    units = len({row["unit"] for row in _units(rows)})
    deep, groq = summaries["deepseek"], summaries["groq"]
    if deep["verified"] or groq["verified"]:
        title = [
            f"DeepSeek reaches {deep['verified']} passing explanations for "
            f"${deep['total_usd']:.2f},",
            f"and Groq GPT-OSS {groq['verified']} for ${groq['total_usd']:.2f}",
        ]
    else:
        title = [
            "Neither DeepSeek nor Groq passes a neuron explanation",
            f"in {units} paired units",
        ]
    fig = Figure(
        title,
        [
            f"Cumulative priced API cost and passing explanations over the {units} paired",
            "units in sample order. Each marker is one completed unit's outcome.",
        ],
        f"Cumulative cost and passing explanations for DeepSeek and Groq GPT-OSS on {units} "
        f"paired neuron poles. DeepSeek spends ${deep['total_usd']:.2f} and passes "
        f"{deep['verified']}; Groq spends ${groq['total_usd']:.2f} and passes {groq['verified']}.",
    )
    panel = Panel(
        fig,
        (72, fig.body_top + 26, 610, 220),
        (0, max(0.01, top * 1.15)),
        (0, max(1, most + 1)),
    )
    panel.grid_y(list(range(0, max(1, most + 1) + 1)), 0)
    panel.x_title("cumulative priced API cost (USD)")
    ticks = [top * 1.15 * i / 4 for i in range(5)]
    panel.grid_x(ticks, 2)
    # Each segment and its marker appear when its unit completes.
    for index, (name, label, stroke, fill) in enumerate(FAMILIES):
        points = series[name]
        pairs = []
        for step, ((x0, y0), (x1, y1)) in enumerate(zip(points, points[1:], strict=False), start=1):
            cls = f"curve s{stroke} seg{index}{step}"
            fig.line(panel.x(x0), panel.y(y0), panel.x(x1), panel.y(y1), cls)
            fig.dot(panel.x(x1), panel.y(y1), 4.5, f"fc{fill[-1]} ring m{index}{step}")
            pairs.append((step, x1, y1))
        last = pairs[-1]
        fig.text(
            panel.x(last[1]) - 8,
            panel.y(last[2]) - 8,
            label,
            "small",
            "end",
        )
    count = max(1, len(_units(rows)) // len(FAMILIES))
    # The step counter follows the same measured unit order as the traces.
    starts = [5 + 81 * i / max(1, count - 1) for i in range(count)]
    labels = [f"unit {i + 1} of {count}" for i in range(count)]
    for (cls, css), label in zip(counter("now", starts, CYCLE), labels, strict=True):
        fig.motion += css
        fig.text(panel.left + panel.width, panel.top - 10, label, f"small {cls}", "end")
    # Reveal each segment and marker together at the unit's stop.
    for name, *_ in FAMILIES:
        points = series[name]
        for step in range(1, len(points)):
            at = 6 + 80 * (step - 1) / max(1, len(points) - 2)
            for index, entry in enumerate(FAMILIES):
                if entry[0] == name:
                    fig.motion += reveal(f"seg{index}{step}", at, CYCLE)
                    fig.motion += reveal(f"m{index}{step}", at, CYCLE)
    fig.legend(
        panel.top + panel.height + 54,
        [(f"fc{fill[-1]} ring", label) for _, label, _, fill in FAMILIES],
    )
    fig.bottom = panel.top + panel.height + 58
    return fig


def paired(rows: list[dict]) -> Figure:  # long-function: two cost panels and status legend
    """Each family's attempt cost and outcome on each paired unit.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    units = _units(rows)
    by_unit: dict[str, dict[str, dict]] = {}
    # Keep the manifest order of paired units for the two aligned panels.
    for row in units:
        by_unit.setdefault(row["unit"], {})[row["family"]] = row
    names = [unit for unit in by_unit if all(f in by_unit[unit] for f, *_ in FAMILIES)]
    summaries = {name: _family(rows, name) for name, *_ in FAMILIES}
    deep, groq = summaries["deepseek"], summaries["groq"]
    fig = Figure(
        [
            f"DeepSeek passes {deep['verified']} of {len(names)} paired units,",
            f"and Groq GPT-OSS passes {groq['verified']}",
        ],
        [
            "Priced API cost of each family's attempt on the same units. Markers show",
            "the outcome: filled dot passed the review, open dot partial, cross failed.",
        ],
        f"Two panels of horizontal cost bars for {len(names)} paired units. DeepSeek spends "
        f"${deep['total_usd']:.2f} and passes {deep['verified']}; Groq spends "
        f"${groq['total_usd']:.2f} and passes {groq['verified']}.",
    )
    height = max(70.0, 20.0 * len(names) + 20)
    top = fig.body_top + 26
    # Both panels share the same cost scale so bar lengths compare across families.
    most = max(
        [by_unit[unit][family]["cost_usd"] for unit in names for family, *_ in FAMILIES] or [0.01]
    )
    for slot, (family, label, stroke, fill) in enumerate(FAMILIES):
        panel = Panel(
            fig,
            (178 + slot * 274, top, 215, height),
            (0, most * 1.12),
            (0, len(names)),
        )
        panel.head(label)
        panel.grid_x([most * 1.12 * i / 3 for i in range(4)], 2)
        panel.x_title("attempt cost (USD)")
        # Unit labels appear once, on the left panel, and the right panel aligns by row.
        for index, unit in enumerate(names):
            y = panel.y(len(names) - index - 0.5)
            if slot == 0:
                fig.text(168, y + 4, _short(unit), "small", "end")
            row = by_unit[unit][family]
            cost = row["cost_usd"]
            fig.bar(panel.x(0), y - 5, max(1.0, panel.x(cost) - panel.x(0)), 10, fill)
            _status_mark(fig, panel.x(cost) + 10, y, row.get("status"), stroke[-1])
        for tick in range(1, len(names)):
            y = panel.y(tick)
            fig.line(panel.left, y, panel.left + panel.width, y, "grid")
    _status_legend(fig, top + height + 52)
    fig.bottom = top + height + 58
    return fig


def durability(rows: list[dict]) -> Figure:  # long-function: one figure with its rows and legend
    """Each passing explanation and the outcome of its independent review.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    passed = [row for row in _units(rows) if row.get("verified") and row.get("record")]
    # Count the primary passes that also passed the independent review.
    durable = sum(row.get("independent_status") == "VERIFIED" for row in passed)
    title = (
        [
            f"{durable} of {len(passed)} passing explanations stay passed",
            "under an independent review by the other family",
        ]
        if passed
        else [
            "No primary attempt passed the review,",
            "so no explanation entered independent review",
        ]
    )
    fig = Figure(
        title,
        [
            "Each row is one explanation that passed its family's own review. The left",
            "mark is that pass; the right mark is the other family's blind review.",
        ],
        f"{len(passed)} explanations passed a primary review and got one independent review; "
        f"{durable} also passed the independent review.",
    )
    top = fig.body_top + 26
    # With no primary passes, state that directly instead of drawing an empty panel.
    if not passed:
        fig.text(30, top + 30, "No passing explanation was available to review.", "sub")
        fig.bottom = top + 50
        return fig
    height = max(50.0, 24.0 * len(passed) + 20)
    panel = Panel(fig, (230, top, 380, height), (0, 1), (0, len(passed)))
    panel.head("primary review")
    fig.text(panel.left + panel.width, top - 8, "independent review", "head", "end")
    # Each row joins the primary pass at x=0 to its independent outcome at x=1.
    for index, row in enumerate(passed):
        y = panel.y(len(passed) - index - 0.5)
        colour = "1" if row["family"] == "deepseek" else "2"
        fig.text(220, y + 4, f"{_short(row['unit'])} ({row['family']})", "small", "end")
        fig.line(panel.x(0), y, panel.x(1), y, f"line s{colour} soft")
        _status_mark(fig, panel.x(0), y, "VERIFIED", colour)
        _status_mark(fig, panel.x(1), y, row.get("independent_status"), colour)
        fig.text(
            panel.x(1) + 14,
            y + 4,
            STATUS_LABELS.get(row.get("independent_status") or "", "not reviewed"),
            "small",
        )
    fig.bottom = top + height + 30
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Figures by file name in ``media/``.
    """
    return {
        "spend.svg": spend(rows),
        "paired.svg": paired(rows),
        "durability.svg": durability(rows),
    }
