"""Helper panels and marks for ``scripts/figures_syntax.py``."""

from figure_motion import animate, translate
from figure_svg import Figure, Panel

DEPTHS = [1, 2, 3, 4, 5]
LAYERS = list(range(12))
TARGET = (2, 676, "positive")
CYCLE = "14s"
READ_SHARE = 85  # percent of the cycle spent reading; the rest holds the finished figure
MONOSPACE = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
CODE_SIZE = 13
CHAR_WIDTH = 7.8  # of CODE_SIZE in the common monospace fonts; each token is placed alone
LINE_HEIGHT = 21
LIT_FROM = 0.25  # strengths below this do not show on the code
METER_HEIGHT = 130
FILLERS = [0, 5, 10, 20, 40, 80, 160]
PROBE_PANELS = (
    ("Open, closed, partly closed", (("open", "c1"), ("partly_closed", "c3"), ("closed", "c2"))),
    ("Text the parser ignores", (("open", "c1"), ("string", "c3"), ("comment", "c2"))),
    ("Other brackets", (("open", "c1"), ("square", "c3"), ("curly", "c2"))),
)
NAMES = {
    "open": "open",
    "closed": "closed",
    "partly_closed": "one closed",
    "string": "in a string",
    "comment": "in a comment",
    "square": "square",
    "curly": "curly",
}


def _probe(rows: list[dict], condition: str, depth: int) -> float:
    """Return the target pole's mean strength in one probe condition.

    Args:
        rows: Paper result rows containing ``probe`` entries.
        condition: Probe condition name to match.
        depth: Bracket depth to match.
    """
    for row in rows:
        same = (row.get("layer"), row.get("neuron"), row.get("pole")) == TARGET
        at = (row.get("condition"), row.get("depth")) == (condition, depth)
        if row["kind"] == "probe" and same and at:
            return row["mean"]
    raise KeyError((condition, depth))


def _best(rows: list[dict], kind: str, name: str) -> list[float]:
    """Return each layer's best held-out R² for one label set.

    Args:
        rows: Paper result rows with layer sweep entries.
        kind: Row ``kind`` to filter by.
        name: Label set name to match.
    """
    found = {
        r["layer"]: r["top"][0]["r2"] for r in rows if r["kind"] == kind and r["label_set"] == name
    }
    return [found[layer] for layer in LAYERS]


def _moment(index: int, count: int) -> float:
    """Return the share of the cycle, in percent, at which the reader reaches a token.

    Args:
        index: Zero-based token index in the sequence.
        count: Total number of tokens in the sequence.
    """
    return READ_SHARE * index / (count - 1)


def _moving_dot(fig: Figure, panel: Panel, values: list[float]) -> None:
    """Add a dot that follows ``values``, token by token, and rests on the last.

    Args:
        fig: Figure to attach the animation and dot mark to.
        panel: Strength panel for coordinate conversion.
        values: Pole strength at each token.
    """
    count = len(values)
    stops = [(f"{_moment(i, count):.1f}%", translate(panel.x(i), panel.y(v)))
             for i, v in enumerate(values)]  # fmt: skip
    last = stops[-1][1]
    fig.motion += animate("reader", stops, CYCLE, hold=last, rest=last)
    fig.dot(0, 0, 5, "fc1 ring reader")


def _place_tokens(tokens: list[dict]) -> list[tuple[int, int, str]]:
    """Return each token's line, its column and its text without surrounding spaces.

    Args:
        tokens: Trace token dicts with ``token`` strings.
    """
    placed, line, column = [], 0, 0
    for token in tokens:
        text = token["token"]
        if text == "\n":
            placed.append((line, column, ""))
            line, column = line + 1, 0
            continue
        word = text.strip(" ")
        placed.append((line, column + len(text) - len(text.lstrip(" ")), word))
        column += len(text)
    return placed


def _code(fig: Figure, tokens: list[dict], x0: float, y0: float) -> list[tuple[float, float]]:
    """Draw the snippet with each firing token lit, and return each token's position.

    A token lights when the reader reaches it, and stays lit until the cycle ends. Text in
    a comment or a string is muted, because the parser does not read brackets there.

    Args:
        fig: Figure to draw the code marks and text on.
        tokens: Trace token dicts with ``token``, ``strength``, and ``node`` fields.
        x0: Left x-coordinate for the code block.
        y0: Top y-coordinate for the code block.
    """
    count, where = len(tokens), []
    fig.motion += (
        f".code{{font-family:{MONOSPACE};font-size:{CODE_SIZE}px;fill:var(--ink)}}"
        ".codemuted{fill:var(--muted)}"
    )
    for i, (token, (line, column, word)) in enumerate(
        zip(tokens, _place_tokens(tokens), strict=True)
    ):
        x, y = x0 + column * CHAR_WIDTH, y0 + line * LINE_HEIGHT
        where.append((x, y))
        strength = token["strength"][0]
        if word and strength >= LIT_FROM:
            name = f"lit{i}"
            # Step-end keeps each lit box visible for the rest of the cycle.
            fig.motion += (
                f"@keyframes {name}{{0%{{opacity:0}}{_moment(i, count):.1f}%{{opacity:1}}}}"
                f".{name}{{animation:{name} {CYCLE} step-end infinite}}"
            )
            box = (x - 1, y - CODE_SIZE, len(word) * CHAR_WIDTH + 2, LINE_HEIGHT - 2)
            fig.marks.append(
                f'<rect class="fc1 {name}" x="{box[0]:.1f}" y="{box[1]:.1f}" width="{box[2]:.1f}" '
                f'height="{box[3]:.1f}" rx="2" fill-opacity="{0.1 + 0.05 * strength:.2f}"/>'
            )
        if word:
            muted = " codemuted" if token["node"] in ("comment", "string") else ""
            fig.text(x, y, word, f"code{muted}")
    return where


def _caret(fig: Figure, where: list[tuple[float, float]]) -> None:
    """Add a mark under the token that the reader is on, hidden at rest.

    Args:
        fig: Figure to attach the caret animation and mark to.
        where: ``(x, y)`` screen coordinates for each token.
    """
    count = len(where)
    frames = "".join(
        f"{_moment(i, count):.1f}%{{opacity:1;transform:translate({x:.1f}px,{y + 4:.1f}px)}}"
        for i, (x, y) in enumerate(where)
    )
    fig.motion += (
        f"@keyframes caret{{{frames}{READ_SHARE + 0.1:.1f}%{{opacity:0}}100%{{opacity:0}}}}"
        f".caret{{animation:caret {CYCLE} step-end infinite;opacity:0}}"
    )
    fig.marks.append(f'<rect class="fc2 caret" x="0" y="0" width="{CHAR_WIDTH}" height="2.5"/>')


def _meter(fig: Figure, x: float, y: float, name: str, values: list[float], limit: float) -> None:
    """Add a bar that shows the reader's current value, and holds at the peak at rest.

    Args:
        fig: Figure to draw the meter on.
        x: Left x-coordinate of the meter.
        y: Top y-coordinate of the meter.
        name: Meter title, ``Depth`` or ``Strength``.
        values: Per-token values to animate.
        limit: Upper bound of the meter scale.
    """
    peak = max(values)
    cls, colour = f"meter{name[0]}", "fc1" if name == "Strength" else "fneutral"
    frames, previous = [], None
    # Emit keyframes only when the value changes so the SVG stays compact.
    for i, value in enumerate(values):
        if value != previous:
            scale = value / limit
            frames.append(f"{_moment(i, len(values)):.1f}%{{transform:scaleY({scale:.3f})}}")
            previous = value
    rest = f"transform:scaleY({peak / limit:.3f})"
    fig.motion += (
        f"@keyframes {cls}{{{''.join(frames)}{READ_SHARE + 0.1:.1f}%{{{rest}}}100%{{{rest}}}}}"
        f".{cls}{{animation:{cls} {CYCLE} step-end infinite;transform-box:fill-box;"
        f"transform-origin:50% 100%;{rest}}}"
    )
    fig.text(x + 24, y - 22, name, "head", "middle")
    fig.line(x, y + METER_HEIGHT, x + 48, y + METER_HEIGHT, "axis")
    fig.marks.append(
        f'<rect class="{colour} {cls}" x="{x + 8:.1f}" y="{y:.1f}" width="32" '
        f'height="{METER_HEIGHT}" rx="1.5"/>'
    )
    top = y + METER_HEIGHT * (1 - peak / limit)
    fig.line(x, top, x + 48, top, "dip")
    fig.text(x + 24, top - 5, f"peak {peak:.3g}", "small", "middle")
    fig.text(x + 24, y + METER_HEIGHT + 15, f"0 to {limit:g}", "small", "middle")


def _steps(panel: Panel, values: list[float]) -> list[tuple[float, float]]:
    """Return the outline of a step area over ``values``, one step per token.

    Args:
        panel: Panel to convert token indices and depths to screen coordinates.
        values: Per-token bracket depths.
    """
    points = [(panel.x(-0.5), panel.y(0))]
    for i, value in enumerate(values):
        points += [(panel.x(i - 0.5), panel.y(value)), (panel.x(i + 0.5), panel.y(value))]
    return [*points, (panel.x(len(values) - 0.5), panel.y(0))]


def _depth(token: dict) -> float:
    """Return the numeric bracket depth of a trace token.

    Args:
        token: Trace token dict with a ``bracket_depth`` field.
    """
    return float(token["bracket_depth"].rstrip("+"))


def _mark(fig: Figure, panel: Panel, tokens: list[dict], word: str, node: str, note: str) -> None:
    """Label the first token ``word`` of syntax node ``node`` on the strength panel.

    Args:
        fig: Figure to draw the callout line and label on.
        panel: Strength panel for coordinate conversion.
        tokens: Trace token dicts with ``token``, ``node``, and ``strength`` fields.
        word: Exact token string to mark.
        node: Syntax node kind to match.
        note: Label text shown above the mark.
    """
    i = next(i for i, t in enumerate(tokens) if t["token"] == word and t["node"] == node)
    value = tokens[i]["strength"][0]
    fig.line(panel.x(i), panel.y(value) - 4, panel.x(i), panel.y(value) - 16, "axis")
    fig.text(panel.x(i), panel.y(value) - 20, note, "small", "middle")


def _labels(fig: Figure, panels: list[Panel], rows: list[dict]) -> None:
    """Label each probe line at its right end, and move apart labels that would overlap.

    Args:
        fig: Figure to add the text labels to.
        panels: Three probe panels matching :data:`PROBE_PANELS`.
        rows: Paper result rows containing ``probe`` entries.
    """
    for panel, (_, lines) in zip(panels, PROBE_PANELS, strict=True):
        placed: list[float] = []
        ends = sorted(lines, key=lambda line: -_probe(rows, line[0], 5))
        for condition, _ in ends:
            y = panel.y(_probe(rows, condition, 5)) + 4
            while any(abs(y - other) < 13 for other in placed):
                y += 13
            placed.append(y)
            fig.text(panel.x(5) + 7, y, NAMES[condition], "small")


def _best_per_layer(fig: Figure, rows: list[dict], y0: float, target_r2: float) -> None:
    """Draw each layer's best pole for round and all brackets, with the round null.

    Args:
        fig: Figure to add the panel and legend to.
        rows: Paper result rows containing ``kinds`` and ``layer`` entries.
        y0: Top y-coordinate for the panel.
        target_r2: Layer-2 R² of ``L2 N676+`` for the point label.
    """
    left = Panel(fig, (44, y0, 430, 210), (-0.5, 11.5), (0, 0.32))
    left.head("Best pole per layer")
    left.grid_x([0, 2, 4, 6, 8, 10], 0)
    left.grid_y([0, 0.1, 0.2, 0.3], 1)
    left.x_title("layer")
    for name, kind, colour in (("round depth", "kinds", "c1"), ("bracket depth", "layer", "c2")):
        values = _best(rows, kind, name)
        left.curve(LAYERS, values, f"line s{colour}")
        for layer, value in zip(LAYERS, values, strict=True):
            fig.dot(left.x(layer), left.y(value), 3, f"f{colour}")
    nulls = [
        r["null_max_r2"] for r in rows if r["kind"] == "kinds" and r["label_set"] == "round depth"
    ]
    left.curve(LAYERS, nulls, "line sneutral")
    fig.text(left.x(2) + 8, left.y(target_r2) + 2, "L2 N676+", "small")
    fig.legend(
        y0 + 268, (("fc1", "round brackets"), ("fc2", "all brackets"), ("fneutral", "null, round"))
    )


def _kind_row(rows: list[dict], name: str) -> dict:
    """Return the row of layer 2 for one label set of the sweep by bracket kind.

    Args:
        rows: Paper result rows containing ``kinds`` entries.
        name: Label set name to match.
    """
    return next(
        r for r in rows if r["kind"] == "kinds" and r["layer"] == 2 and r["label_set"] == name
    )


def _distance_panel(fig: Figure, rows: list[dict], y0: float) -> None:
    """Draw strength against the list items after one bracket, open or closed.

    Args:
        fig: Figure to add the distance panel and labels to.
        rows: Paper result rows containing ``distance`` entries.
        y0: Top y-coordinate for the panel.
    """
    left = Panel(fig, (44, y0, 330, 210), (-0.3, len(FILLERS) - 0.7), (0, 5))
    left.head("Distance from one bracket")
    left.grid_y([0, 1, 2, 3, 4, 5], 0)
    left.x_title("list items between the bracket and the token")
    for position, filler in enumerate(FILLERS):
        fig.text(left.x(position), left.y(0) + 16, str(filler), "small", "middle")
    # Plot by index because filler counts double on each step.
    places = list(range(len(FILLERS)))
    found: dict[int, float] = {}
    for condition, colour in (("closed", "c2"), ("open", "c1")):
        same = (
            r
            for r in rows
            if r["kind"] == "distance"
            and r["condition"] == condition
            and (r.get("layer"), r.get("neuron"), r.get("pole")) == TARGET
        )
        found = {r["filler_items"]: r["mean"] for r in same}
        values = [found[filler] for filler in FILLERS]
        left.curve(places, values, f"line s{colour}")
        for place, value in zip(places, values, strict=True):
            fig.dot(left.x(place), left.y(value), 3, f"f{colour}")
    fig.text(left.x(1) + 8, left.y(found[5]) - 8, "open", "small")
    fig.text(left.x(3), left.y(0) - 8, "closed, and open from 20", "small")


def _lines_panel(fig: Figure, rows: list[dict], y0: float) -> None:
    """Draw strength against open brackets, on one line or with each call on its own.

    Args:
        fig: Figure to add the line-breaks panel and labels to.
        rows: Paper result rows containing ``probe`` entries.
        y0: Top y-coordinate for the panel.
    """
    right = Panel(fig, (420, y0, 300, 210), (0.7, 6.1), (0, 12))
    right.head("Line breaks")
    right.grid_x(DEPTHS, 0)
    right.grid_y([0, 4, 8, 12], 0)
    right.x_title("open brackets")
    for condition, colour, name in (("open", "c1", "one line"), ("lines", "c3", "own lines")):
        values = [_probe(rows, condition, depth) for depth in DEPTHS]
        right.curve(DEPTHS, values, f"line s{colour}")
        for depth, value in zip(DEPTHS, values, strict=True):
            fig.dot(right.x(depth), right.y(value), 3, f"f{colour}")
        fig.text(right.x(5) + 7, right.y(values[-1]) + 4, name, "small")
