"""The figures of papers/route-keep/README.md, from its results.jsonl (#5164, #7063).

Every figure uses the same four condition marks (distinguished by both shape and fill so no
point rests on colour alone):
- ``base_plain``: filled blue circle
- ``instruct_plain``: filled orange triangle
- ``base_chat``: open blue square
- ``instruct_chat``: open orange diamond
"""

from figure_motion import counter, reveal
from figure_svg import Figure, Panel
from figures_random_change_keep import _mark

CYCLE = "8s"
CONDITIONS = (
    ("base_plain", "base, plain", "instruct", "fc1 ring"),
    ("instruct_plain", "instruct, plain", "random", "fc2 ring"),
    ("base_chat", "base, chat", "low_rank", "open sc1"),
    ("instruct_chat", "instruct, chat", "spectrum", "open sc2"),
)
ROUTE_LABELS = {
    "Qwen--Qwen2.5-0.5B/15385436b27b": "0.5B · ball (copy)",
    "Qwen--Qwen2.5-0.5B/1c50ecf506c5": "0.5B · ring (copy)",
    "Qwen--Qwen2.5-0.5B/d17d54a6e6c5": "0.5B · swim (semantic)",
    "Qwen--Qwen2.5-0.5B/d812a9c7e35c": "0.5B · Japan (fact)",
    "Qwen--Qwen2.5-1.5B/63368106f792": "1.5B · ring (copy)",
    "Qwen--Qwen2.5-1.5B/1357db0f3071": "1.5B · swim (semantic)",
    "Qwen--Qwen2.5-1.5B/25f04496e373": "1.5B · Japan (fact)",
}
CAUSAL_KEYS = ("necessity", "beats_null", "sufficiency", "patching", "patching_null")


def _cond_key(row: dict) -> str:
    """Return ``<base|instruct>_<plain|chat>`` for one ``gate`` row.

    Args:
        row: One ``gate`` JSONL row.
    """
    role = "instruct" if row["model"].endswith("-Instruct") else "base"
    return f"{role}_{row.get('condition', 'plain')}"


def _first_gates(rows: list[dict]) -> tuple[list[str], dict[tuple[str, str], dict]]:
    """Return ordered route ids and each ``(route_id, condition)`` row at the record's seed.

    Args:
        rows: All JSONL rows of ``papers/route-keep/results.jsonl``.

    Returns:
        ``(route_ids, lookup)`` preserving the ``route`` table's order.
    """
    route_ids = [r["route_id"] for r in rows if r["table"] == "route"]
    lookup: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row["table"] != "gate":
            continue
        key = (row["route_id"], _cond_key(row))
        lookup.setdefault(key, row)
    return route_ids, lookup


def _min_patching(row: dict) -> float:
    """Return the smallest patching share over the route's own and testing model's prompts.

    Args:
        row: One ``gate`` JSONL row.
    """
    values = [row["patching"]] + list(row["reviewer_patching"].values())
    found = [v for v in values if v is not None]
    return min(found)


def _legend(fig: Figure, y: float) -> None:
    """Draw all four condition marks in one horizontal row.

    Args:
        fig: Figure to draw onto.
        y: Baseline vertical coordinate, in pixels.
    """
    x = 20.0
    for _, label, shape, style in CONDITIONS:
        _mark(fig, shape, x + 6, y - 4, 5, style)
        fig.text(x + 17, y, label, "small")
        x += 34 + 6.1 * len(label)
    fig.bottom = y


def _route_y(top: float, row_h: float, idx: int, split: int) -> float:
    """Return the vertical centre of row ``idx`` with an extra gap after ``split``.

    Args:
        top: Top coordinate of the first row.
        row_h: Height of one route row.
        idx: Zero-based route row index.
        split: Index where the 1.5B route group begins.
    """
    return top + (idx + 0.5) * row_h + (14 if idx >= split else 0)


def _draw_row_tracks(
    fig: Figure,
    panel: Panel,
    y: float,
    vals: dict[str, float],
    *,
    animated: bool,
    cap: float | None = None,
) -> list[str]:
    """Draw plain (upper) and chat (lower) marks and connecting segments for one route.

    Args:
        fig: Figure to draw onto.
        panel: Coordinate panel mapping data values to pixels.
        y: Vertical centre of the route row.
        vals: Mapping from condition key to metric value.
        animated: Whether to attach CSS reveal classes ``m0``..``m3``.
        cap: Optional upper x-axis cap; values above it are clipped and returned as strings.
    """
    yp, yc = y - 6, y + 6
    # Offset plain and chat tracks vertically so overlapping condition marks stay readable.
    clip = (lambda v: min(v, cap)) if cap is not None else (lambda v: v)
    fig.line(
        panel.x(clip(vals["base_plain"])),
        yp,
        panel.x(clip(vals["instruct_plain"])),
        yp,
        "grid m1" if animated else "grid",
    )
    fig.line(
        panel.x(clip(vals["base_chat"])),
        yc,
        panel.x(clip(vals["instruct_chat"])),
        yc,
        "grid m3" if animated else "grid",
    )
    clipped = []
    for j, (ckey, _, shape, style) in enumerate(CONDITIONS):
        val = vals[ckey]
        cls = f"{style} m{j}" if animated else style
        _mark(fig, shape, panel.x(clip(val)), yp if j < 2 else yc, 5.0, cls)
        if cap is not None and val > cap:
            clipped.append(f"{val:.2f}")
    return clipped


def _gates_alt(route_ids: list[str], lookup: dict[tuple[str, str], dict]) -> str:
    """Build the SVG text alternative summarising necessity and sufficiency for all routes.

    Args:
        route_ids: Ordered route identifiers.
        lookup: Mapping from ``(route_id, condition)`` to first-seed gate rows.
    """
    return "; ".join(
        f"{ROUTE_LABELS[r]}: nec "
        f"{lookup[(r, 'base_plain')]['necessity']:.2f}->"
        f"{lookup[(r, 'instruct_plain')]['necessity']:.2f} plain, "
        f"{lookup[(r, 'base_chat')]['necessity']:.2f}->"
        f"{lookup[(r, 'instruct_chat')]['necessity']:.2f} chat; "
        f"suf {lookup[(r, 'base_plain')]['sufficiency']:.2f}->"
        f"{lookup[(r, 'instruct_plain')]['sufficiency']:.2f} plain, "
        f"{lookup[(r, 'base_chat')]['sufficiency']:.2f}->"
        f"{lookup[(r, 'instruct_chat')]['sufficiency']:.2f} chat"
        for r in route_ids
    )


def _add_step_counter(fig: Figure, x: float, y: float, starts: tuple[int, ...]) -> None:
    """Add the four-stage animated step label in the top-right corner.

    Args:
        fig: Figure to draw onto.
        x: Right-aligned horizontal anchor coordinate.
        y: Baseline vertical coordinate.
        starts: Percentage points in the animation cycle when each stage begins.
    """
    step_labels = (
        "1: base, plain",
        "2: + instruct, plain",
        "3: + base, chat",
        "4: all four conditions",
    )
    for (cls, css), label in zip(counter("step", starts, CYCLE), step_labels, strict=True):
        fig.motion += css
        fig.text(x, y, label, f"small {cls}", anchor="end")


def _gates_figure(route_ids: list[str], lookup: dict[tuple[str, str], dict]) -> Figure:
    """Create the ``gates.svg`` Figure shell with title, subtitle and text alternative.

    Args:
        route_ids: Ordered route identifiers.
        lookup: Mapping from ``(route_id, condition)`` to first-seed gate rows.
    """
    n = len(route_ids)
    # Count headline passes from the data so title numbers always match results.jsonl.
    plain_ns = sum(
        lookup[(r, "instruct_plain")]["gates"]["necessity"]
        and lookup[(r, "instruct_plain")]["gates"]["sufficiency"]
        for r in route_ids
    )
    base_chat_ns_fail = sum(
        not (
            lookup[(r, "base_chat")]["gates"]["necessity"]
            and lookup[(r, "base_chat")]["gates"]["sufficiency"]
        )
        for r in route_ids
    )
    return Figure(
        [
            f"Plain-text tuning keeps necessity and sufficiency on {plain_ns} of {n} routes,",
            f"whereas the chat template drops {base_chat_ns_fail} below 0.5 on the base model",
        ],
        [
            "Necessity (left) and sufficiency (right) for all seven routes in four conditions. "
            "Grey line: 0.50 threshold.",
            "Conditions appear in order: base, plain; instruct, plain; base, chat; instruct, chat.",
        ],
        _gates_alt(route_ids, lookup),
    )


def _patching_figure(route_ids: list[str], lookup: dict[tuple[str, str], dict]) -> Figure:
    """Create the ``patching.svg`` Figure shell with title, subtitle and text alternative.

    Args:
        route_ids: Ordered route identifiers.
        lookup: Mapping from ``(route_id, condition)`` to first-seed gate rows.
    """
    n = len(route_ids)
    # Count headline passes from the data so title numbers always match results.jsonl.
    plain_ok = sum(_min_patching(lookup[(r, "instruct_plain")]) >= 0.5 for r in route_ids)
    chat_fail = sum(_min_patching(lookup[(r, "instruct_chat")]) < 0.5 for r in route_ids)
    alt = "; ".join(
        f"{ROUTE_LABELS[r]}: "
        + ", ".join(
            f"{label}={_min_patching(lookup[(r, ckey)]):.2f}" for ckey, label, *_ in CONDITIONS
        )
        for r in route_ids
    )
    return Figure(
        [
            f"Worst-prompt patching share stays above 0.5 on {plain_ok} of {n} routes under "
            "plain-text tuning,",
            f"but falls below 0.5 on {chat_fail} in the instruct chat condition",
        ],
        [
            "Worst-prompt patching share across each route's corrupted prompts (own plus "
            "testing model's).",
            "Grey line: 0.50 threshold. Values above 1.50 sit at the right edge with their "
            "exact values.",
        ],
        alt,
    )


def gates(rows: list[dict]) -> Figure:
    """Necessity and sufficiency across all routes in all four conditions (animated).

    Args:
        rows: The paper's results.

    Returns:
        Animated two-panel SVG figure revealing the four conditions in order.
    """
    route_ids, lookup = _first_gates(rows)
    n, fig = len(route_ids), _gates_figure(route_ids, lookup)
    top, row_h, starts = fig.body_top + 38, 38, (4, 26, 52, 74)
    height = row_h * n + 14
    left = Panel(fig, (190, top, 250, height), (0.0, 1.0), (0, n))
    right = Panel(fig, (480, top, 250, height), (0.0, 1.0), (0, n))
    fig.text(left.left, top - 14, "Necessity", "head")
    fig.text(right.left, top - 14, "Sufficiency", "head")
    for panel in (left, right):
        panel.grid_x([0.0, 0.25, 0.5, 0.75, 1.0], 2)
        panel.vertical(0.5, "dip")
    _add_step_counter(fig, right.left + right.width, top - 14, starts)
    # Separate 0.5B and 1.5B routes with a horizontal divider to highlight the model pair split.
    split = sum(r.startswith("Qwen--Qwen2.5-0.5B/") for r in route_ids)
    for idx, rid in enumerate(route_ids):
        y = _route_y(top, row_h, idx, split)
        if idx == split:
            div_y = top + split * row_h + 7
            fig.line(20, div_y, right.left + right.width, div_y, "grid")
        fig.text(20, y + 4, ROUTE_LABELS.get(rid, rid), "small")
        for panel, metric in ((left, "necessity"), (right, "sufficiency")):
            vals = {ckey: lookup[(rid, ckey)][metric] for ckey, *_ in CONDITIONS}
            _draw_row_tracks(fig, panel, y, vals, animated=True)
    for j, at in enumerate(starts):
        fig.motion += reveal(f"m{j}", at, CYCLE)
    left.x_title("necessity")
    right.x_title("sufficiency")
    _legend(fig, top + height + 54)
    return fig


def _condition_metrics() -> tuple[tuple[str, object], ...]:
    """Return the five pass-count rows plotted in ``conditions.svg``."""
    return (
        ("Full review", lambda g: g["status"] == "VERIFIED"),
        ("All causal tests", lambda g: all(g["gates"][k] for k in CAUSAL_KEYS)),
        ("Necessity (≥ 0.5)", lambda g: g["gates"]["necessity"]),
        ("Sufficiency (≥ 0.5)", lambda g: g["gates"]["sufficiency"]),
        ("Patching (≥ 0.5)", lambda g: g["gates"]["patching"]),
    )


def conditions(rows: list[dict]) -> Figure:
    """Pass counts out of 7 routes across the 2x2 conditions for each test.

    Args:
        rows: The paper's results.

    Returns:
        Static SVG figure comparing format and tuning effects side by side.
    """
    route_ids, lookup = _first_gates(rows)
    n, metrics = len(route_ids), _condition_metrics()
    base_chat_fail = n - sum(
        all(lookup[(r, "base_chat")]["gates"][k] for k in CAUSAL_KEYS) for r in route_ids
    )
    alt = "; ".join(
        f"{name}: "
        + ", ".join(
            f"{label}={sum(fn(lookup[(r, ckey)]) for r in route_ids)}/{n}"
            for ckey, label, *_ in CONDITIONS
        )
        for name, fn in metrics
    )
    fig = Figure(
        [f"The chat template breaks {base_chat_fail} of {n} routes on the base model alone"],
        ["Routes passing each test (out of 7, at each record's own seed) across the 2x2 "
         "conditions.",
         "Plain-text tuning keeps 6 of 7 routes; adding the chat template breaks 6 before any "
         "tuning."],
        alt,
    )  # fmt: skip
    top, row_h = fig.body_top + 28, 62
    height = row_h * len(metrics)
    panel = Panel(fig, (190, top, 510, height), (0, n), (0, len(metrics)))
    panel.grid_x(list(range(n + 1)), 0)
    for i, (name, fn) in enumerate(metrics):
        cy = top + (i + 0.5) * row_h
        fig.text(20, cy + 4, name, "small")
        if i > 0:
            fig.line(20, top + i * row_h, panel.left + panel.width, top + i * row_h, "grid")
        for j, (ckey, _, shape, style) in enumerate(CONDITIONS):
            count = sum(fn(lookup[(r, ckey)]) for r in route_ids)
            y, x = cy + (-18, -6, 6, 18)[j], panel.x(count)
            fig.line(panel.x(0), y, x, y, f"range {'sc1' if 'c1' in style else 'sc2'}")
            _mark(fig, shape, x, y, 4.5, style)
            fig.text(x + 10, y + 3.5, str(count), "small")
    panel.x_title("routes passing (out of 7)")
    _legend(fig, top + height + 54)
    return fig


def patching(rows: list[dict]) -> Figure:
    """Worst-prompt patching share for all 7 routes in all four conditions.

    Args:
        rows: The paper's results.

    Returns:
        Static SVG figure plotting each route's minimum patching share across corrupted prompts.
    """
    route_ids, lookup = _first_gates(rows)
    n, cap, fig = len(route_ids), 1.5, _patching_figure(route_ids, lookup)
    top, row_h = fig.body_top + 28, 38
    height = row_h * n + 14
    panel = Panel(fig, (190, top, 480, height), (0.0, cap), (0, n))
    panel.grid_x([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5], 2)
    panel.vertical(0.5, "dip")
    # Separate 0.5B and 1.5B routes and clip extreme shares at the right edge with labels.
    split = sum(r.startswith("Qwen--Qwen2.5-0.5B/") for r in route_ids)
    for idx, rid in enumerate(route_ids):
        y = _route_y(top, row_h, idx, split)
        if idx == split:
            div_y = top + split * row_h + 7
            fig.line(20, div_y, panel.left + panel.width, div_y, "grid")
        fig.text(20, y + 4, ROUTE_LABELS.get(rid, rid), "small")
        vals = {ckey: _min_patching(lookup[(rid, ckey)]) for ckey, *_ in CONDITIONS}
        clipped = _draw_row_tracks(fig, panel, y, vals, animated=False, cap=cap)
        if clipped:
            fig.text(panel.left + panel.width + 10, y + 4, ", ".join(clipped), "small")
    panel.x_title("worst-prompt patching share across corrupted prompts")
    _legend(fig, top + height + 54)
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {
        "gates.svg": gates(rows),
        "conditions.svg": conditions(rows),
        "patching.svg": patching(rows),
    }
