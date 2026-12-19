"""The figures of papers/spd-input-projections/README.md, from its results.jsonl."""

from figure_motion import animate, even_stops, translate
from figure_svg import WIDTH, Figure, Panel, columns

LAYERS = list(range(12))
RANDOM_COSINE = 0.07  # the closest-neuron cosine of a random direction in 3,072 dimensions
FROM_RANDOM, FROM_NEURONS = "fc2", "fc1"
START_STEP = 5_000  # p has reached its floor here, so the active counts mean the same
FRAME_EVERY = 2_000
CYCLE = "12s"
HOLD_FROM = 80  # percent of the cycle after which the moving dots rest
MATRICES = (("up", "Input projections"), ("down", "Down projections"))


def _sites(rows: list[dict], run: str, matrix: str) -> list[dict]:
    """Return one run's site rows for one matrix, in layer order.

    Args:
        rows: Paper result rows with ``site`` entries.
        run: Run name to filter by.
        matrix: ``up`` for input projections or ``down`` for down projections.
    """
    found = [r for r in rows if r["kind"] == "site" and r["run"] == run and r["matrix"] == matrix]
    return sorted(found, key=lambda r: r["layer"])


def _trace(rows: list[dict], run: str) -> list[dict]:
    """Return one run's evaluations, in step order.

    Args:
        rows: Paper result rows with ``trace`` entries.
        run: Run name to filter by.
    """
    return sorted((r for r in rows if r["kind"] == "trace" and r["run"] == run),
                  key=lambda r: r["step"])  # fmt: skip


def _layer_series(panel: Panel, sites: list[dict], field: str, dot: str, line: str) -> None:
    """Add one run's value per layer as a line with dots.

    Args:
        panel: Panel to draw the series on.
        sites: Site rows ordered by layer.
        field: Metric key to plot from each site row.
        dot: CSS class prefix for the layer dots.
        line: CSS class suffix for the connecting curve.
    """
    values = [site[field] for site in sites]
    panel.curve(LAYERS, values, f"line {line}")
    for layer, value in zip(LAYERS, values, strict=True):
        panel.figure.dot(panel.x(layer), panel.y(value), 4, f"{dot} ring")


def alignment(rows: list[dict]) -> Figure:
    """Show that each run's subcomponents stay close to the basis they start in.

    Args:
        rows: Paper result rows containing ``site`` entries for runs C and D.
    """
    fig = Figure(
        ["Neither start crosses over: neurons stay neurons, random stays random"],
        ["Median cosine of each subcomponent with its closest neuron, after 50,000 steps."],
        "Per layer, the closest-neuron cosine is 0.89 to 0.99 from the neurons and 0.07 to "
        "0.12 from random, near a random direction's 0.07.",
    )
    fig.legend(fig.body_top + 12, [(FROM_NEURONS, "Run D, from the neurons"),
                                   (FROM_RANDOM, "Run C, from random")])  # fmt: skip
    panels = columns(fig, 2, 48, fig.body_top + 46, 210, (-0.5, 11.5), (0, 1), gap=44)
    for panel, (matrix, name) in zip(panels, MATRICES, strict=True):
        panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
        panel.grid_x([0, 2, 4, 6, 8, 10], 0)
        panel.horizontal(RANDOM_COSINE, "dip")
        panel.head(name)
        panel.x_title("layer")
        _layer_series(panel, _sites(rows, "D", matrix), "best_neuron_cosine", FROM_NEURONS, "sc1")
        _layer_series(panel, _sites(rows, "C", matrix), "best_neuron_cosine", FROM_RANDOM, "sc2")
        fig.text(panel.x(11.4), panel.y(0.17), "random direction: 0.07", "small", "end")
    return fig


def whole_model(rows: list[dict]) -> Figure:
    """Show the KL from each start, with and without the input projections.

    Args:
        rows: Paper result rows containing ``trace`` entries for runs A, B, C, and D.
    """
    fig = Figure(
        ["The start from the neurons keeps its lead once the input projections are in"],
        ["KL of the output with every mask at its causal importance, on held-out text.",
         "Lower is better. The first evaluation, at step 0, is off the scale."],
        "With both projections the KL ends at 0.093 from the neurons and 0.158 from random. "
        "With the down projections alone it ends at 0.064 and 0.063.",
    )  # fmt: skip
    fig.legend(fig.body_top + 12, [(FROM_NEURONS, "From the neurons"),
                                   (FROM_RANDOM, "From random")])  # fmt: skip
    panels = columns(fig, 2, 48, fig.body_top + 46, 220, (0, 50_000), (0, 0.6), gap=44)
    pairs = (("Both projections: runs C and D", "C", "D"),
             ("Down projections only: runs A and B", "A", "B"))  # fmt: skip
    for panel, (name, random, neurons) in zip(panels, pairs, strict=True):
        panel.grid_y([0, 0.2, 0.4, 0.6], 1)
        panel.grid_x([0, 10_000, 20_000, 30_000, 40_000, 50_000], 0, thousands=True)
        panel.head(name)
        panel.x_title("training step")
        for run, line in ((random, "sc2"), (neurons, "sc1")):
            trace = [r for r in _trace(rows, run) if r["step"] > 0]
            panel.curve([r["step"] for r in trace], [r["kl"] for r in trace], f"line {line}")
    return fig


def yardstick(rows: list[dict]) -> Figure:
    """Show the neurons that each active subcomponent is worth, per site and run.

    Args:
        rows: Paper result rows containing ``site`` entries for runs C and D.
    """
    fig = Figure(
        ["At every site, an active subcomponent does more work from the neurons"],
        ["Neurons per token needed to reach a run's fit, per subcomponent it keeps active.",
         "Above 1, SPD beats the neuron baseline. The input baseline picks the best neurons",
         "for this error. The down baseline ignores cancellation, so it is easier to beat."],
        "From the neurons the ratio is higher than from random at every site: 0.79 to 2.92 "
        "against 0.45 to 1.60 on input projections, and 1.77 to 6.50 against 0.32 to 4.86 on "
        "down projections.",
    )  # fmt: skip
    fig.legend(fig.body_top + 12, [(FROM_NEURONS, "Run D, from the neurons"),
                                   (FROM_RANDOM, "Run C, from random")])  # fmt: skip
    panels = columns(fig, 2, 48, fig.body_top + 46, 220, (-0.5, 11.5), (0, 7), gap=44)
    for panel, (matrix, name) in zip(panels, MATRICES, strict=True):
        panel.grid_y([0, 1, 2, 3, 4, 5, 6, 7], 0)
        panel.grid_x([0, 2, 4, 6, 8, 10], 0)
        panel.horizontal(1, "dip")
        panel.head(name)
        panel.x_title("layer")
        pairs = zip(_sites(rows, "C", matrix), _sites(rows, "D", matrix), strict=True)
        for random, neurons in pairs:
            x = panel.x(random["layer"])
            low, high = random["neurons_per_active"], neurons["neurons_per_active"]
            fig.line(x, panel.y(low), x, panel.y(high), "range sneutral")
            fig.dot(x, panel.y(low), 4, f"{FROM_RANDOM} ring")
            fig.dot(x, panel.y(high), 4, f"{FROM_NEURONS} ring")
    return fig


def _frames(trace: list[dict], site: str) -> list[tuple[float, float]]:
    """Return a site's active count and fit at each frame, always with the last evaluation.

    Args:
        trace: Ordered evaluation rows for one run.
        site: Site identifier such as ``0.up``.
    """
    chosen = [r for r in trace if r["step"] >= START_STEP and r["step"] % FRAME_EVERY == 0]
    if chosen[-1]["step"] != trace[-1]["step"]:
        chosen.append(trace[-1])
    return [(r["active"][site], r["explained_variance"][site]) for r in chosen]


def _moving_site(
    fig: Figure, panel: Panel, name: str, points: list, css_class: str, stroke: str
) -> None:
    """Add a site's faint path and a dot that follows it and rests on its last point.

    Args:
        fig: Figure to attach the animation and dot mark to.
        panel: Panel to plot the path and dot on.
        name: Animation class name for this site.
        points: ``(x, y)`` trajectory coordinates over training steps.
        css_class: CSS class string for the moving dot.
        stroke: CSS colour class for the path stroke.
    """
    panel.curve([p[0] for p in points], [p[1] for p in points], f"line {stroke} soft")
    where = [(panel.x(x), panel.y(y)) for x, y in points]
    stops = even_stops([translate(x, y) for x, y in where], HOLD_FROM)
    last = stops[-1][1]
    fig.motion += animate(name, stops, CYCLE, hold=last, rest=last)
    fig.dot(0, 0, 4, f"{css_class} ring {name}")


def training(rows: list[dict]) -> Figure:
    """Animate each input projection's fit and active count through training.

    Args:
        rows: Paper result rows containing ``trace`` entries for runs C and D.
    """
    fig = Figure(
        ["From the neurons, input projections keep more active and fit far better"],
        ["Each dot is one layer's input projection, moving through training from step 5,000",
         "to 49,999. Measured every 2,000 steps on the training run's 8 held-out pieces."],
        "From random the input projections end at 93 to 221 active subcomponents with fits of "
        "0.40 to 0.87. From the neurons they end at 125 to 248 active with fits of 0.71 to 0.88.",
    )  # fmt: skip
    fig.legend(fig.body_top + 12, [(FROM_NEURONS, "Run D, from the neurons"),
                                   (FROM_RANDOM, "Run C, from random")])  # fmt: skip
    panel = Panel(fig, (48, fig.body_top + 48, 620, 280), (50, 450), (0, 1))
    panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
    panel.grid_x([100, 200, 300, 400], 0)
    panel.x_title("active subcomponents per token")
    fig.text(48, panel.top - 8, "explained variance", "small")
    for run, cls, stroke in (("C", FROM_RANDOM, "sc2"), ("D", FROM_NEURONS, "sc1")):
        trace = _trace(rows, run)
        for layer in LAYERS:
            points = _frames(trace, f"{layer}.up")
            _moving_site(fig, panel, f"m{run}{layer}", points, cls, stroke)
    return fig


def _counts(rows: list[dict], matrix: str) -> list[dict]:
    """Return one matrix's one-count rows, in layer order.

    Args:
        rows: The paper's results.
        matrix: ``up`` for the input projections, ``down`` for the down projections.
    """
    found = [r for r in rows if r["kind"] == "count" and r["matrix"] == matrix]
    return sorted(found, key=lambda r: r["layer"])


def counts(rows: list[dict]) -> Figure:
    """Show each run's fit when both keep the same count of subcomponents at a site (#4104).

    Args:
        rows: The paper's results, with their ``count`` rows.
    """
    fig = Figure(
        ["At one count per site, the start from the neurons fits better at all 24 sites"],
        ["Explained variance when each token keeps its k most important subcomponents, with k",
         "the lower of the two runs' active counts at the site. Open rings: each token's best",
         "k neurons (input) or largest k neurons (down)."],
        "At the lower of the two counts, run D's fit is above run C's at every input and down "
        "projection, by 0.04 to 0.26 on input projections and 0.06 to 0.26 on down projections.",
    )  # fmt: skip
    fig.legend(fig.body_top + 12, [(FROM_NEURONS, "Run D, from the neurons"),
                                   (FROM_RANDOM, "Run C, from random"),
                                   ("fneutral", "Neurons at the same count")])  # fmt: skip
    panels = columns(fig, 2, 48, fig.body_top + 46, 210, (-0.5, 11.5), (0, 1), gap=44)
    for panel, (matrix, name) in zip(panels, MATRICES, strict=True):
        panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
        panel.grid_x([0, 2, 4, 6, 8, 10], 0)
        panel.head(name)
        panel.x_title("layer")
        sites = _counts(rows, matrix)
        for site in sites:
            fig.dot(panel.x(site["layer"]), panel.y(max(site["neurons"], 0)), 4, "open sneutral")
        for run, dot, line in (("D", FROM_NEURONS, "sc1"), ("C", FROM_RANDOM, "sc2")):
            fits = [{"layer": site["layer"], "fit": site["fit"][run]} for site in sites]
            _layer_series(panel, fits, "fit", dot, line)
    return fig


def _seed_band(rows: list[dict], metric: str) -> tuple[float, float, float]:
    """Return run D's 3-seed min, mean and max for ``metric``.

    Args:
        rows: Paper result rows containing ``seeds`` entries.
        metric: Seed metric key, such as ``"kl"`` or ``"objective"``.
    """
    row = next(r for r in rows if r["kind"] == "seeds" and r["metric"] == metric)
    d = row["D"]
    return d["min"], d["mean"], d["max"]


def _rolling_mean(trace: list[dict], field: str, window: int = 11) -> tuple[list[int], list[float]]:
    """Return trailing-window means of ``field`` over ``trace`` evaluations.

    Args:
        trace: Ordered evaluation rows for one series.
        field: Numeric field name to average.
        window: Trailing evaluation count, matching Table 1's 11-evaluation window.
    """
    values = [r[field] for r in trace]
    steps = [r["step"] for r in trace[window - 1 :]]
    means = [sum(values[i - window + 1 : i + 1]) / window for i in range(window - 1, len(values))]
    return steps, means


def _continuation_panel(
    panel: Panel,
    rows: list[dict],
    d_trace: list[dict],
    random_trace: list[dict],
    spec: tuple[str, str, list[float], int, bool],
) -> None:
    """Draw one continuation panel (KL or objective) with run D's 3-seed band.

    Args:
        panel: Target panel to populate.
        rows: Paper result rows containing ``seeds`` entries.
        d_trace: Evaluation rows for run D from step 30,000.
        random_trace: Evaluation rows for runs C, E and E2 from step 30,000.
        spec: ``(metric, title, yticks, decimals, smooth)`` tuple.
    """
    metric, title, yticks, decimals, smooth = spec
    fig = panel.figure
    low, mean, high = _seed_band(rows, metric)
    panel.grid_y(yticks, decimals)
    panel.grid_x([40_000, 80_000, 120_000, 160_000, 200_000], 0, thousands=True)
    band = [(panel.x(x), panel.y(y)) for x, y in ((30_000, low), (200_000, low), (200_000, high),
                                                  (30_000, high))]  # fmt: skip
    fig.shaded(band, FROM_NEURONS, 0.14)
    panel.horizontal(mean, "dip")
    panel.vertical(50_000, "dip")
    panel.vertical(60_000, "dip")
    panel.head(title)
    panel.x_title("training step")
    fig.text(panel.x(63_000), panel.top + 12, "restarts: 50k, 60k", "small")
    fmt = f".{decimals + 1}f" if decimals == 2 else ".2f"
    fig.text(panel.x(198_000), panel.y(low) + 12, f"run D, 3 seeds ({low:{fmt}}–{high:{fmt}})",
             "small", "end")  # fmt: skip
    d_steps, d_vals = [r["step"] for r in d_trace], [r[metric] for r in d_trace]
    r_steps, r_vals = [r["step"] for r in random_trace], [r[metric] for r in random_trace]
    if smooth:
        panel.curve(d_steps, d_vals, "line sc1 soft")
        panel.curve(r_steps, r_vals, "line sc2 soft")
        dx, dy = _rolling_mean(d_trace, metric)
        rx, ry = _rolling_mean(random_trace, metric)
        panel.curve(dx, dy, "line sc1")
        panel.curve(rx, ry, "line sc2")
        fig.dot(panel.x(dx[-1]), panel.y(dy[-1]), 3.5, f"{FROM_NEURONS} ring")
        fig.dot(panel.x(rx[-1]), panel.y(ry[-1]), 3.5, "open sc2")
        return
    panel.curve(d_steps, d_vals, "line sc1")
    panel.curve(r_steps, r_vals, "line sc2")
    fig.dot(panel.x(d_steps[-1]), panel.y(d_vals[-1]), 3.5, f"{FROM_NEURONS} ring")
    for step in (49_999, 59_999, 199_999):
        point = next(r for r in random_trace if r["step"] == step)
        cls = f"{FROM_RANDOM} ring" if step == 49_999 else "open sc2"
        fig.dot(panel.x(point["step"]), panel.y(point[metric]), 3.5, cls)


def continuation(rows: list[dict]) -> Figure:
    """Show run C's KL and objective when continued to 200,000 steps at peak rate (#13305).

    Args:
        rows: The paper's results, with ``trace`` and ``seeds`` rows.
    """
    fig = Figure(
        ["Over 200,000 steps at peak rate, random KL catches up but the objective stays higher"],
        ["KL on held-out text (left) and training-batch objective (right) from step 30,000.",
         "Shaded band: run D's 3-seed range at step 50,000 (line: mean). Bold right lines",
         "show 11-evaluation trailing means over faint per-step values. Lower is better."],
        "Continued from run C at peak learning rate through runs E (60,000 steps) and E2 "
        "(200,000 steps), KL falls from 0.158 to 0.095, inside run D's 3-seed range of 0.084 to "
        "0.097. The objective falls from 6.06 to 5.08 and stays above run D's 4.22 to 4.40.",
    )  # fmt: skip
    fig.legend(
        fig.body_top + 12,
        [
            (FROM_NEURONS, "Run D, from the neurons (50k)"),
            (FROM_RANDOM, "Runs C, E and E2, from random (to 200k)"),
        ],
    )
    panels = columns(fig, 2, 48, fig.body_top + 46, 220, (30_000, 200_000), (0, 0.25), gap=44)
    right = (panels[1].left, panels[1].top, panels[1].width, panels[1].height)
    obj_panel = Panel(fig, right, (30_000, 200_000), (3, 7))
    d_trace = [r for r in _trace(rows, "D") if r["step"] >= 30_000]
    random_trace = [r for run in ("C", "E", "E2") for r in _trace(rows, run) if r["step"] >= 30_000]
    specs = (
        (panels[0], ("kl", "Whole-model KL", [0, 0.05, 0.1, 0.15, 0.2, 0.25], 2, False)),
        (obj_panel, ("objective", "Whole-model objective", [3, 4, 5, 6, 7], 0, True)),
    )
    for panel, spec in specs:
        _continuation_panel(panel, rows, d_trace, random_trace, spec)
    return fig


STANDINGS = (("VERIFIED", "Passed review"), ("NEEDS_REVISION", "Partly passed"),
             ("REJECTED", "Failed review"), ("unstudied", "Not studied"))  # fmt: skip


def _split_sites(rows: list[dict], matrix: str) -> list[dict]:
    """Return run F's split rows of one matrix, in layer order, with the share that split.

    Args:
        rows: The paper's results, with their ``split_site`` rows.
        matrix: ``up`` for the input projections, ``down`` for the down projections.
    """
    found = [r for r in rows if r["kind"] == "split_site" and r["matrix"] == matrix]
    return [
        r | {"share": r["split"] / r["neurons"]} for r in sorted(found, key=lambda r: r["layer"])
    ]


def splits(rows: list[dict]) -> Figure:
    """Show the share of each layer's neurons that run F splits, on each projection (#6048).

    Args:
        rows: The paper's results, with their ``split_site`` rows.
    """
    fig = Figure(
        ["Run F splits many early down-projection neurons, and almost no input-projection ones"],
        ["Share of each layer's 3,072 neurons with two alive copies whose weight sides have a",
         "cosine below 0.5, after 50,000 steps from 4 copies of each neuron."],
        "Down projections: 47% of neurons in layer 0, 64% in layer 1, falling to under 1% from "
        "layer 9. Input projections: at most 2% in any layer.",
    )  # fmt: skip
    fig.legend(fig.body_top + 12, [("fc1", "Down projections"),
                                   ("open sc3", "Input projections")])  # fmt: skip
    panel = Panel(fig, (48, fig.body_top + 48, WIDTH - 140, 220), (-0.5, 11.5), (0, 0.7))
    panel.grid_y([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], 1)
    panel.grid_x([0, 2, 4, 6, 8, 10], 0)
    panel.x_title("layer")
    for matrix, dot, line, label in (("down", "fc1 ring", "sc1", "down"),
                                     ("up", "open sc3", "sc3", "input")):  # fmt: skip
        sites = _split_sites(rows, matrix)
        panel.curve(LAYERS, [r["share"] for r in sites], f"line {line}")
        for r in sites:
            fig.dot(panel.x(r["layer"]), panel.y(r["share"]), 4, dot)
        fig.text(panel.x(11.6), panel.y(sites[-1]["share"]) + (14 if matrix == "up" else -6),
                 label, "small")  # fmt: skip
    return fig


def split_standing(rows: list[dict]) -> Figure:
    """Show the split share of neurons by their latest verdict, with 95% intervals (#6048).

    Args:
        rows: The paper's results, with their ``split_standing`` rows.
    """
    cells = {(r["matrix"], r["standing"]): r for r in rows if r["kind"] == "split_standing"}
    fig = Figure(
        ["On the down projections, rejected neurons split no more often than verified ones"],
        ["Share of GPT-2 neurons that run F splits, by the latest verdict on either pole, with",
         "95% Wilson intervals. Filled: down projections. Open: input projections."],
        "Down projections: verified 0.32, needs revision 0.30, rejected 0.22, not studied 0.28. "
        "Input projections: all four at or below 0.012.",
    )  # fmt: skip
    label_room, row = 170, 30
    panel = Panel(fig, (label_room, fig.body_top + 30, WIDTH - label_room - 110, row * 11),
                  (0, 0.5), (11, 0))  # fmt: skip
    panel.grid_x([0, 0.1, 0.2, 0.3, 0.4, 0.5], 1)
    panel.x_title("share of neurons that split")
    slot = 0.5
    for matrix, dot, line, name in (("down", "fc1 ring", "sc1", "Down projections"),
                                    ("up", "open sc3", "sc3", "Input projections")):  # fmt: skip
        fig.text(20, panel.y(slot + 0.2), name, "head")
        slot += 0.6
        for standing, label in STANDINGS:
            cell, y = cells[(matrix, standing)], panel.y(slot + 0.5)
            fig.line(panel.x(cell["low"]), y, panel.x(cell["high"]), y, f"line {line}")
            fig.dot(panel.x(cell["share"]), y, 5, dot)
            fig.text(32, y + 4, label)
            fig.text(panel.x(cell["high"]) + 8, y + 4, f"{cell['split']:,} of {cell['n']:,}",
                     "small")  # fmt: skip
            slot += 1
        slot += 0.9  # room between the two groups
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: Paper result rows from the SPD input-projections study.
    """
    return {
        "training.svg": training(rows),
        "whole-model.svg": whole_model(rows),
        "yardstick.svg": yardstick(rows),
        "alignment.svg": alignment(rows),
        "counts.svg": counts(rows),
        "continuation.svg": continuation(rows),
        "splits.svg": splits(rows),
        "split-standing.svg": split_standing(rows),
    }
