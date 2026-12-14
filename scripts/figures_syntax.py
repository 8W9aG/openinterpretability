"""The figures of papers/syntax-positive-controls/README.md, from its results.jsonl."""

from figure_svg import Figure, Panel, columns
from figures_syntax_followups import close_later
from figures_syntax_helpers import (
    DEPTHS,
    LINE_HEIGHT,
    PROBE_PANELS,
    TARGET,
    _best_per_layer,
    _caret,
    _code,
    _depth,
    _distance_panel,
    _kind_row,
    _labels,
    _lines_panel,
    _mark,
    _meter,
    _moving_dot,
    _probe,
    _steps,
)
from figures_syntax_models import models

JOINT_LEGEND = (
    ("fc1", "model"),
    ("fc2", "L2 N676+ ablated"),
    ("fc3", "the other four ablated"),
    ("fneutral", "all five ablated"),
    ("open sneutral", "mean of 20 random sets ablated"),
)


def trace(rows: list[dict]) -> Figure:
    """Draw one written snippet, its strength and its bracket depth, read token by token.

    Args:
        rows: Paper result rows containing a ``trace`` entry.
    """
    tokens = next(r for r in rows if r["kind"] == "trace")["tokens"]
    fig = Figure(
        ["L2 N676+ climbs as brackets open, and drops as soon as they close"],
        [
            "A function written for this paper, read token by token. Blue shows the pole's "
            "strength at each token.",
            "Grey text is a comment or a string: to the parser, brackets there do not count, "
            "but the pole fires on them.",
        ],
        "A short Python function with its tokens lit by the pole's strength, and meters of "
        "depth and strength. Tokens inside brackets are lit, most at depth 4, where strength "
        "reaches about 9. Tokens outside brackets are not. Tokens inside brackets in a comment "
        "and in a string are also lit, where the parser's depth stays at 0.",
    )
    y0 = fig.body_top + 34
    where = _code(fig, tokens, 24, y0)
    _caret(fig, where)
    strengths = [t["strength"][0] for t in tokens]
    _meter(fig, 548, y0 + 10, "Depth", [_depth(t) for t in tokens], 5)
    _meter(fig, 652, y0 + 10, "Strength", strengths, 10)
    last = len(tokens) - 0.5
    top = Panel(fig, (44, y0 + 8 * LINE_HEIGHT + 56, 692, 100), (-0.5, last), (0, 10))
    top.head("Strength of L2 N676+, token by token")
    top.grid_y([0, 5, 10], 0)
    top.curve(range(len(tokens)), strengths, "line sc1")
    _moving_dot(fig, top, strengths)
    _mark(fig, top, tokens, "per", "comment", "in a comment")
    _mark(fig, top, tokens, "all", "string", "in a string")
    low = Panel(fig, (44, top.top + top.height + 40, 692, 50), (-0.5, last), (0, 4))
    low.head("Bracket depth, from the parser")
    low.grid_y([0, 4], 0)
    fig.path(_steps(low, [_depth(t) for t in tokens]), "fneutral", close=True)
    fig.bottom = low.top + low.height
    return fig


def probes(rows: list[dict]) -> Figure:
    """Draw the pole's strength on written text, at each depth, per condition.

    Args:
        rows: Paper result rows containing ``probe`` entries.
    """
    fig = Figure(
        ["The same token reads high under open brackets, and near zero once they close"],
        [
            "Mean strength of L2 N676+ at one token after one context token, over 8 items at "
            "each depth.",
            "All the text is written from templates. The open condition is the same in each panel.",
        ],
        "Three plots of strength against depth. Open brackets rise from 4 to 11. Closed "
        "brackets stay near 0. Strings and comments rise as open brackets do. Curly brackets "
        "rise less, to 5.",
    )
    panels = columns(fig, 3, 44, fig.body_top + 22, 210, (0.7, 6.9), (0, 12))
    for panel, (head, lines) in zip(panels, PROBE_PANELS, strict=True):
        panel.head(head)
        panel.grid_x(DEPTHS, 0)
        panel.grid_y([0, 4, 8, 12], 0, labels=panel is panels[0])
        panel.x_title("depth")
        for condition, colour in lines:
            values = [_probe(rows, condition, depth) for depth in DEPTHS]
            panel.curve(DEPTHS, values, f"line s{colour}")
            for depth, value in zip(DEPTHS, values, strict=True):
                fig.dot(panel.x(depth), panel.y(value), 3, f"f{colour}")
    _labels(fig, panels, rows)
    fig.bottom = panels[0].top + panels[0].height + 24
    return fig


def labels(rows: list[dict]) -> Figure:
    """Draw the best poles' R² per layer, for round and all brackets, with the pole's own.

    Args:
        rows: Paper result rows containing ``winner``, ``kinds``, and ``layer`` entries.
    """
    winner = next(r for r in rows if r["kind"] == "winner" and r["neuron"] == TARGET[1])
    round_row = _kind_row(rows, "round depth")
    literal_row = _kind_row(rows, "literal round depth")
    fig = Figure(
        ["Counting round brackets alone puts L2 N676+ first; counting all brackets hides it"],
        [
            "Left: each layer's best pole, in R² on held-out documents, and the highest "
            "R² of a null in that layer.",
            "Right: L2 N676+ alone. Its all-brackets bar is in-sample, so it is an upper "
            "bound for held-out R².",
        ],
        "Left, a plot by layer: round-bracket depth has a peak of 0.28 at layer 2, and the "
        "null stays below 0.01. Right, bars for N676: 0.09 for all brackets, 0.28 for round "
        "brackets and 0.31 for round bracket characters.",
    )
    y0 = fig.body_top + 22
    _best_per_layer(fig, rows, y0, round_row["n676_positive"])
    right = Panel(fig, (530, y0, 200, 210), (0, 3), (0, 0.32))
    right.head("L2 N676+")
    right.grid_y([0, 0.1, 0.2, 0.3], 1, labels=False)
    bars = (
        ("all", winner["labels"]["bracket depth"], "c2"),
        ("round", round_row["n676_positive"], "c1"),
        ("literal", literal_row["n676_positive"], "c3"),
    )
    for i, (name, value, colour) in enumerate(bars):
        x = right.x(i + 0.2)
        fig.bar(x, right.y(0), right.x(0.6) - right.x(0), right.y(value) - right.y(0), f"f{colour}")
        fig.text(x + 18, right.y(value) - 5, f"{value:.2f}", "small", "middle")
        fig.text(x + 18, right.y(0) + 15, name, "small", "middle")
    fig.bottom = y0 + 268
    return fig


def ablation(rows: list[dict]) -> Figure:
    """Draw how ablating the pole, and control poles, changes P(closing bracket).

    Args:
        rows: Paper result rows containing ``ablation`` entries.
    """
    found = {r["depth"]: r for r in rows if r["kind"] == "ablation"}
    fig = Figure(
        ["Ablating L2 N676+ cuts the predicted closing bracket; random poles barely move it"],
        [
            "Mean probability that the next token starts with a closing round bracket, over 8 "
            "written items at each depth.",
            "The effect shrinks with depth, and at depth 5 it has a small opposite sign.",
        ],
        "A plot of closing-bracket probability against depth. The model and twenty random "
        "ablated poles overlap, from 0.46 to 0.31. With N676 ablated it is 0.20 at depth 1, "
        "and it rises to 0.32 at depth 5.",
    )
    panel = Panel(fig, (64, fig.body_top + 22, 640, 220), (0.7, 5.3), (0, 0.5))
    panel.grid_x(DEPTHS, 0)
    panel.grid_y([0, 0.1, 0.2, 0.3, 0.4, 0.5], 1)
    panel.x_title("open brackets")
    for depth in DEPTHS:
        fig.dot(panel.x(depth), panel.y(found[depth]["controls_mean"]), 8, "open sneutral")
    for key, colour in (("clean", "c1"), ("ablated", "c2")):
        values = [found[d][key] for d in DEPTHS]
        panel.curve(DEPTHS, values, f"line s{colour}")
        for depth, value in zip(DEPTHS, values, strict=True):
            fig.dot(panel.x(depth), panel.y(value), 3, f"f{colour}")
    bottom = panel.top + panel.height + 62
    fig.legend(
        bottom,
        (
            ("fc1", "model"),
            ("fc2", "L2 N676+ ablated"),
            ("open sneutral", "mean of 20 random poles ablated"),
        ),
    )
    fig.bottom = bottom
    return fig


def joint(rows: list[dict]) -> Figure:
    """Draw how many brackets a predicted closer closes, with round-depth poles ablated.

    Args:
        rows: Paper result rows containing ``joint_ablation`` entries.
    """
    found = {r["depth"]: r for r in rows if r["kind"] == "joint_ablation"}
    fig = Figure(
        ["L2 N676+ and the other round-depth poles push the count of closers apart"],
        [
            "Mean number of round brackets that a predicted closing token closes, over 8 written "
            "items at each depth.",
            "Without L2 N676+ the model closes one. Without the other four it closes nearly four.",
        ],
        "A plot of the number of brackets closed against the number open. The model rises "
        "from 1.0 to 1.95, and twenty random ablated sets overlap it. With L2 N676+ ablated it "
        "stays near 1.0. With the other four ablated it rises to about 3.8 from depth 3. With "
        "all five ablated it is about 2.",
    )
    panel = Panel(fig, (64, fig.body_top + 22, 640, 220), (0.7, 5.3), (0.5, 4))
    panel.grid_x(DEPTHS, 0)
    panel.grid_y([1, 2, 3, 4], 0)
    panel.x_title("open brackets")
    for depth in DEPTHS:
        fig.dot(panel.x(depth), panel.y(found[depth]["controls_mean"]["count"]), 8, "open sneutral")
    for key, colour in (
        ("all five", "neutral"),
        ("clean", "c1"),
        ("L2 N676+", "c2"),
        ("all but L2 N676+", "c3"),
    ):
        values = [found[d][key]["count"] for d in DEPTHS]
        panel.curve(DEPTHS, values, f"line s{colour}")
        for depth, value in zip(DEPTHS, values, strict=True):
            fig.dot(panel.x(depth), panel.y(value), 3, f"f{colour}")
    bottom = panel.top + panel.height + 62
    fig.legend(bottom, JOINT_LEGEND)
    fig.bottom = bottom
    return fig


def reach(rows: list[dict]) -> Figure:
    """Draw how strength falls with distance from an open bracket, and across lines.

    Args:
        rows: Paper result rows containing ``distance`` and ``probe`` entries.
    """
    fig = Figure(
        ["The signal is short-range: it fades within 20 list items, and falls across lines"],
        [
            "Left: strength at one token, some list items after one bracket, open or closed. "
            "The steps double, so the axis is not linear.",
            "Right: strength at one token under open brackets, on one line or with each call "
            "on its own line. Each point has 8 items.",
        ],
        "Two plots. Left, strength under one open bracket falls from 4.2 with no filler to 0.6 "
        "after 10 list items and 0 after 20. A closed bracket stays at 0. Right, on one line "
        "strength rises from 4 to 11 with depth. With each call on its own line it peaks at 3.4 "
        "at depth 2, and falls to 0.5 at depth 5.",
    )
    y0 = fig.body_top + 22
    _distance_panel(fig, rows, y0)
    _lines_panel(fig, rows, y0)
    fig.bottom = y0 + 240
    return fig


def build(
    rows: list[dict],
    others: dict[str, list[dict]] | None = None,
    followups: list[dict] | None = None,
) -> dict[str, Figure]:
    """Return each figure by its file name.

    ``others`` holds the sweeps of other models. ``followups`` holds the rows of
    ``scripts/syntax_followups.py``.

    Args:
        rows: Paper result rows for GPT-2 small.
        others: Sweep result rows by model name.
        followups: Follow-up result rows from ``scripts/syntax_followups.py``.
    """
    sweeps = {"GPT-2 small": rows, **(others or {})}
    extra = {"close-later.svg": close_later(followups)} if followups else {}
    return {
        "models.svg": models(sweeps),
        "trace.svg": trace(rows),
        "probes.svg": probes(rows),
        "labels.svg": labels(rows),
        "reach.svg": reach(rows),
        "ablation.svg": ablation(rows),
        "joint.svg": joint(rows),
        **extra,
    }
