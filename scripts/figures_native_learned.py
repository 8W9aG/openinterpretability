"""The figures of papers/native-vs-learned/README.md, from its results.jsonl."""

from figure_motion import reveal
from figure_svg import WIDTH, Figure, Panel, columns, number

# One colour per basis through the paper: learned latents, native neurons, rotated units.
COLOURS = {
    "transcoder latents": "c1",
    "transcoder latents, dead draws counted": "c1",
    "positive neuron poles": "c2",
    "native positive poles": "c2",
    "rotated directions": "c3",
}
LABELS = {
    "transcoder latents": "Transcoder latents that fire",
    "transcoder latents, dead draws counted": "Transcoder latents, dead draws counted",
    "positive neuron poles": "Positive neuron poles",
    "native positive poles": "Native positive poles",
    "rotated directions": "The same layers, rotated at random",
}
ROW = 34  # pixels per arm
CYCLE = "8s"  # the arms appear one after another, then the figure holds
LABEL_ROOM = 280


def shares(rows: list[dict]) -> Figure:
    """Each arm's share VERIFIED, with its 95% interval, grouped by model.

    Args:
        rows: Paper result rows containing ``share`` entries.
    """
    arms = [r for r in rows if r["kind"] == "share"]
    fig = Figure(
        [
            "Per unit audited, learned latents verify most often,",
            "and the native basis beats a random rotation of it",
        ],
        [
            "Share that passed the review, with its 95% Wilson interval. One audit per unit, "
            "one agent pair and one protocol in each model.",
        ],
        "Five dots with intervals. GPT-2 small: transcoder latents that fire 0.93, latents "
        "with dead draws counted 0.61, positive neuron poles 0.50. Qwen2.5-0.5B: native "
        "positive poles 0.60, the same layers rotated at random 0.03.",
    )
    top = fig.body_top + 34
    height = ROW * (len(arms) + 1)
    panel = Panel(
        fig, (LABEL_ROOM, top, WIDTH - LABEL_ROOM - 80, height), (0, 1), (len(arms) + 1, 0)
    )
    panel.grid_x([0, 0.25, 0.5, 0.75, 1], 2)
    panel.x_title("share VERIFIED")
    model, slot = None, 0
    for i, arm in enumerate(arms):
        shown = f"arm{i}"
        fig.motion += reveal(shown, 10 + 14 * i, CYCLE)
        if arm["model"] != model:
            model = arm["model"]
            fig.text(20, panel.y(slot + 0.62), model, "head")
            slot += 0.6
        y = panel.y(slot + 0.5)
        colour = COLOURS[arm["arm"]]
        lo, hi = arm["ci95"]
        fig.line(panel.x(lo), y, panel.x(hi), y, f"line s{colour} {shown}")
        fig.dot(panel.x(arm["share"]), y, 6, f"f{colour} ring {shown}")
        fig.text(32, y + 4, LABELS[arm["arm"]])
        fig.text(panel.x(hi) + 8, y + 4, f"{arm['verified']} of {arm['units']}", f"small {shown}")
        slot += 1
    return fig


def layer(rows: list[dict]) -> Figure:
    """Audits, and VERIFIED units to expect, to audit every unit of one GPT-2 layer once.

    Args:
        rows: Paper result rows containing a ``layer`` budget entry.
    """
    budget = next(r for r in rows if r["kind"] == "layer")
    fig = Figure(
        [
            "To audit a whole GPT-2 layer, latents need five times the audits",
            "and give ten times the passing units",
        ],
        [
            "An extrapolation of the measured shares to one layer: 24,576 latents, of which "
            "66% fire, against 3,072 positive poles.",
        ],
        f"Two bar charts. Audits per layer: latents {budget['latent_audits']}, positive poles "
        f"{budget['pole_audits']}. VERIFIED units to expect: latents {budget['latent_verified']}, "
        f"positive poles {budget['pole_verified']}.",
    )
    panels = columns(fig, 2, 70, fig.body_top + 40, 200, (0, 2), (0, 18000), gap=60)
    pairs = (
        ("audits", budget["latent_audits"], budget["pole_audits"]),
        ("VERIFIED units to expect", budget["latent_verified"], budget["pole_verified"]),
    )
    for panel, (name, latents, poles) in zip(panels, pairs, strict=True):
        panel.head(name)
        panel.grid_y([0, 4000, 8000, 12000, 16000], 0, labels=panel is panels[0])
        for slot, (value, colour) in enumerate(((latents, "c1"), (poles, "c2"))):
            x = panel.x(slot + 0.2)
            width = panel.x(slot + 0.8) - x
            fig.bar(x, panel.y(0), width, panel.y(value) - panel.y(0), f"f{colour}")
            fig.text(x + width / 2, panel.y(value) - 6, number(value, 0), "small", "middle")
    bottom = panels[0].top + panels[0].height + 40
    fig.legend(bottom, [("fc1", "transcoder latents"), ("fc2", "positive neuron poles")])
    fig.bottom = bottom
    return fig


def _bars(fig: Figure, panel: Panel, bars: list[tuple[float, str, str]]) -> None:
    """Draw one labelled bar per slot of ``panel``.

    Args:
        fig: The figure to draw on.
        panel: The panel whose slot 0, 1, ... each bar fills.
        bars: For each bar, its value, the label above it and its colour class.
    """
    for slot, (value, label, colour) in enumerate(bars):
        x = panel.x(slot + 0.2)
        width = panel.x(slot + 0.8) - x
        fig.bar(x, panel.y(0), width, panel.y(value) - panel.y(0), f"f{colour}")
        fig.text(x + width / 2, panel.y(value) - 6, label, "small", "middle")


def coverage(rows: list[dict]) -> Figure:
    """Passing units, and the MLP output variance they explain, from 40 audits per arm.

    Args:
        rows: Paper result rows containing one ``coverage`` entry per arm.
    """
    arms = {r["arm"]: r for r in rows if r["kind"] == "coverage"}
    latent, pole = arms["latent"], arms["positive_pole"]
    # The share is a fraction of GPT-2's MLP output variance; the figure shows it in percent.
    shares = [100 * latent["model_share_verified"], 100 * pole["model_share_verified"]]
    labels = [f"{number(shares[0], 4)}%", f"{number(shares[1], 3)}%"]
    counts = [latent["verified"], pole["verified"]]
    fig = Figure(
        [
            "At equal audits, fewer poles pass the review,",
            "but they explain ten times as much of the MLP output",
        ],
        [
            f"{latent['audited']} audits per arm on GPT-2 small, verdicts under protocol 0.11.",
            "Right: the share of the MLP output variance on held-out text that the passing "
            "units' writes explain.",
        ],
        f"Two bar charts. Passing units: latents {counts[0]}, positive poles {counts[1]}. "
        f"Share of MLP output variance explained: latents {labels[0]}, positive poles {labels[1]}.",
    )
    top, height, left, gap, right = fig.body_top + 40, 200, 70, 90, 24
    width = (WIDTH - left - right - gap) / 2
    # Each panel: its head, its y range and ticks, the tick places, and (value, label) per bar.
    specs = (
        ("passing units", (0, latent["audited"]), [0, 10, 20, 30, 40], 0, counts, map(str, counts)),
        ("MLP output variance explained (%)", (0, 0.06), [0, 0.02, 0.04, 0.06], 2, shares, labels),
    )
    for i, (head, y_range, ticks, places, values, texts) in enumerate(specs):
        panel = Panel(fig, (left + i * (width + gap), top, width, height), (0, 2), y_range)
        panel.head(head)
        panel.grid_y(ticks, places)
        _bars(fig, panel, list(zip(values, texts, ("c1", "c2"), strict=True)))
    bottom = top + height + 40
    fig.legend(bottom, [("fc1", "transcoder latents"), ("fc2", "positive neuron poles")])
    fig.bottom = bottom
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: Paper result rows for the native-vs-learned comparison.
    """
    return {
        "shares.svg": shares(rows),
        "layer.svg": layer(rows),
        "coverage.svg": coverage(rows),
    }
