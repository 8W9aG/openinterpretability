"""The figures of papers/gradient-routing-control/README.md, from its results.jsonl (#5066).

The control model is a circle in the first colour, and each routed model a circle in the
second. The grey band is the middle 90% of the routed model's 1,024 neurons in layer 1.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "8s"
# Each row: the routed model's name in results.jsonl, its label and the routed concept.
ROWS = (
    ("months-exclusive", "month names, exclusive", "months"),
    ("months-shared", "month names", "months"),
    ("paren-shared", '")"', "paren"),
    ("the-shared", '" the"', "the"),
)
BATCH = 4096  # tokens in one training batch


def _routing(rows: list[dict], model: str, concept: str) -> dict:
    """The ``routing`` row of one model, measured for one concept.

    Args:
        rows: The paper's results.
        model: The model's name.
        concept: The routed concept.
    """
    return next(
        r for r in rows if r["part"] == "routing" and (r["model"], r["concept"]) == (model, concept)
    )


def _band(values: list[float]) -> tuple[float, float]:
    """The 5th and 95th percentiles of ``values``.

    Args:
        values: One value per neuron.
    """
    ordered = sorted(values)
    return ordered[len(ordered) * 5 // 100], ordered[len(ordered) * 95 // 100]


def dose(rows: list[dict]) -> Figure:
    """The AUROC of neuron 21 for its routed concept, in the control and the routed models.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The control model's marks appear first, then the routed models'.
    """
    found = [(label, concept, _routing(rows, "control", concept), _routing(rows, model, concept))
             for model, label, concept in ROWS]  # fmt: skip
    fig = Figure(
        ['Only the most frequent routed token, " the", makes the neuron detect it'],
        ["Each row is one routed concept. A circle is neuron 21's AUROC for the positions "
         "before the",
         "concept, in the control (first colour) and the routed model (second colour). The "
         "band holds",
         "the middle 90% of the routed model's 1,024 neurons in layer 1."],
        "; ".join(f"{label}: control {c['auroc']:.2f}, routed {r['auroc']:.2f}, rank "
                  f"{r['auroc_rank']} of 1,024" for label, _, c, r in found),
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 30, 470, 44 * len(found)), (0, 1), (0, len(found)))
    panel.grid_x([0, 0.25, 0.5, 0.75, 1.0], 2)
    panel.vertical(0.5, "dip")
    for i, (label, _, control, routed) in enumerate(found):
        y = panel.y(len(found) - i - 0.5)
        fig.text(20, y - 2, label, "small")
        rate = BATCH * routed["positives"] / routed["tokens"]
        fig.text(20, y + 12, f"{rate:.1f} per {BATCH:,} tokens", "small muted")
        low, high = _band(routed["layer_auroc"])
        fig.bar(panel.x(low), y - 7, panel.x(high) - panel.x(low), 14, "fwash")
        fig.dot(panel.x(control["auroc"]), y, 6, "fc1 ring m0")
        fig.dot(panel.x(routed["auroc"]), y, 6, "fc2 ring m1")
    fig.motion += reveal("m0", 10, CYCLE) + reveal("m1", 50, CYCLE)
    panel.x_title("AUROC for 'the next token is the concept'")
    bottom = panel.top + panel.height + 52
    fig.legend(bottom, [("fc1", "control model"), ("fc2", "routed model")])
    fig.bottom = bottom
    return fig


def trace(rows: list[dict], model: str, label: str) -> Figure:
    """Neuron 21's activation along one text, in the control and in one routed model.

    Args:
        rows: The paper's results.
        model: The routed model's name.
        label: The routed concept, as the figure names it.

    Returns:
        The figure.
    """
    traces = {r["model"]: r for r in rows if r["part"] == "trace"}
    routed, control = traces[model], traces["control"]
    tokens = routed["tokens"]
    values = routed["activations"] + control["activations"]
    top = max(values)
    low = min(0.0, min(values))
    fig = Figure(
        [f"In the routed model, neuron 21 fires before {label}"],
        ["Neuron 21's activation on each token of one text. The second colour is the routed "
         "model,",
         "the first the control. A position is routed when the next token is the concept."],
        f"The text is {routed['text']!r}. Routed model: "
        + ", ".join(f"{t!r} {a:.2f}" for t, a in zip(tokens, routed["activations"], strict=True)),
    )  # fmt: skip
    panel = Panel(fig, (60, fig.body_top + 30, 640, 180), (0, len(tokens)), (low, top))
    panel.grid_y([round(low + (top - low) * k / 4, 1) for k in range(5)], 1)
    panel.horizontal(0.0, "dip")
    xs = [i + 0.5 for i in range(len(tokens))]
    panel.curve(xs, control["activations"], "line sc1")
    panel.curve(xs, routed["activations"], "line sc2")
    for x, a, b in zip(xs, control["activations"], routed["activations"], strict=True):
        fig.dot(panel.x(x), panel.y(a), 2.5, "fc1")
        fig.dot(panel.x(x), panel.y(b), 2.5, "fc2")
    for x, token in zip(xs, tokens, strict=True):
        fig.text(panel.x(x), panel.top + panel.height + 14, token.strip() or "␣", "small",
                 anchor="middle")  # fmt: skip
    bottom = panel.top + panel.height + 52
    fig.legend(bottom, [("fc1", "control model"), ("fc2", "routed model")])
    fig.bottom = bottom
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"dose.svg": dose(rows), "trace.svg": trace(rows, "the-shared", '" the"')}
