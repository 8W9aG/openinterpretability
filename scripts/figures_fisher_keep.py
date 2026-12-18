"""The figures of papers/fisher-keep/README.md, from its results.jsonl."""

import math

from figure_motion import counter
from figure_svg import Figure, Panel, number

# One colour and one shape per outcome through the paper. The shape keeps them apart
# without colour: circles keep, triangles fail.
OUTCOMES = ((True, "c1", "keeps"), (False, "c2", "fails"))
NULL_RANGE = (0.40, 0.65)  # the AUC axis of the null figure
NULL_BINS = 50
NULL_STEPS = (30, 100, 300, 1000, 3000, 10_000)  # shuffles shown, one frame each
CYCLE = "9s"
HALF = ".half{opacity:.55}"  # dense marks, see-through so overlaps show


def _mark(fig: Figure, keeps: bool, x: float, y: float, size: float, style: str) -> None:
    """One pole's mark: a circle when it keeps, a triangle when it fails.

    Args:
        fig: The figure.
        keeps: Whether the pole keeps its explanation.
        x: The mark's centre, in pixels.
        y: The mark's centre, in pixels.
        size: The mark's radius, in pixels.
        style: The mark's CSS classes.
    """
    if keeps:
        fig.dot(x, y, size, style)
    else:
        h = size * 1.15
        fig.path([(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)], style, close=True)


def _legend(fig: Figure, y: float) -> None:
    """The legend: each outcome's shape and name, in one row.

    Args:
        fig: The figure.
        y: The row's baseline, in pixels.
    """
    x = 20.0
    for keeps, colour, label in OUTCOMES:
        _mark(fig, keeps, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label)
        x += 26 + 6.6 * len(label)


def _test(rows: list[dict], outcome: str, statistic: str, fisher: str, weights: str) -> dict:
    """The ``test`` row of one outcome, statistic, Fisher and set of weights.

    Args:
        rows: The paper's results.
        outcome: The outcome.
        statistic: The statistic.
        fisher: The Fisher's kind of label, or ``rms``.
        weights: The weights.

    Returns:
        The row.
    """
    return next(r for r in rows if r["table"] == "test" and r["outcome"] == outcome
                and r["statistic"] == statistic and r["fisher"] == fisher
                and r["weights"] == weights)  # fmt: skip


def _median(values: list[float]) -> float:
    """The median.

    Args:
        values: The values, at least one.

    Returns:
        The median.
    """
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def keep(rows: list[dict]) -> Figure:
    """Each pole's within-layer Fisher percentile, for the poles that keep and that fail.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    # The primary test of the paper: the total model Fisher against the plain keep outcome.
    t = _test(rows, "keeps", "auc", "model", "total")
    fig = Figure(
        ["A neuron's Fisher importance does not tell", "whether its explanation keeps"],
        [
            "Each mark is a passing pole of Qwen2.5-0.5B: its neuron's Fisher, as a percentile "
            "within its layer.",
            f"AUC {number(t['observed'], 3)} against a within-layer null of "
            f"{number(t['null_mean'], 3)} (p = {number(t['p'], 2)}). The ticks are medians.",
        ],
        f"A strip plot of the within-layer Fisher percentile of 311 poles, in two rows: the "
        f"{sum(p['keeps'] for p in poles)} that keep their explanation on the instruct model "
        f"and the {sum(not p['keeps'] for p in poles)} that fail. The two rows spread over the "
        f"same range, with similar medians. The AUC is {number(t['observed'], 3)}, and the null "
        f"mean is {number(t['null_mean'], 3)}.",
    )
    _strip(
        fig,
        poles,
        lambda p: p["percentile"]["model"]["total"],
        "percentile of the neuron's Fisher within its layer",
    )
    return fig


def _strip(fig: Figure, poles: list[dict], read, title: str) -> None:
    """Draw one row of marks for the poles that keep and one for those that fail.

    Args:
        fig: The figure. Its bottom is set below the legend.
        poles: The pole rows.
        read: Gives a pole's percentile.
        title: The x axis's title.
    """
    fig.motion += HALF
    panel = Panel(fig, (90, fig.body_top + 20, 640, 170), (0, 1), (0, 2))
    panel.grid_x([0, 0.25, 0.5, 0.75, 1], 2)
    panel.x_title(title)
    for slot, (keeps, colour, label) in enumerate(OUTCOMES):
        values = [read(p) for p in poles if p["keeps"] is keeps]
        centre = 1.5 - slot
        fig.text(panel.left - 10, panel.y(centre) + 4, f"{label} ({len(values)})", "small", "end")
        for i, v in enumerate(sorted(values)):
            jitter = ((i * 37) % 11 / 10 - 0.5) * 0.6  # a fixed spread, not random
            _mark(fig, keeps, panel.x(v), panel.y(centre + jitter), 2.8, f"f{colour} half")
        mid = _median(values)
        fig.line(panel.x(mid), panel.y(centre + 0.42), panel.x(mid), panel.y(centre - 0.42),
                 f"line s{colour}")  # fmt: skip
    bottom = panel.top + panel.height + 52
    _legend(fig, bottom)
    fig.bottom = bottom


def effect(rows: list[dict]) -> Figure:
    """Each pole's within-layer pole-effects percentile, for the poles that keep and that fail.

    Args:
        rows: The rows of ``pole-effects.jsonl`` (#6128).

    Returns:
        The figure.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    t = next(r for r in rows if r["table"] == "test" and r["outcome"] == "keeps"
             and r["statistic"] == "auc" and r["predictor"] == "effect")  # fmt: skip
    fig = Figure(
        ["Poles whose ablation costs more loss", "fail a little more often"],
        [
            "Each mark is a passing pole of Qwen2.5-0.5B: its own estimated effect on the loss, "
            "as a percentile among",
            f"the poles of its sign in its layer. AUC {number(t['observed'], 3)} against a "
            f"within-layer null of {number(t['null_mean'], 3)} (p = {number(t['p'], 2)}). "
            "The ticks are medians.",
        ],
        f"A strip plot of the within-layer pole-effects percentile of {len(poles)} poles, in "
        f"two rows: the {sum(p['keeps'] for p in poles)} that keep their explanation on the "
        f"instruct model and the {sum(not p['keeps'] for p in poles)} that fail. The failing "
        f"poles sit a little to the right. The AUC is {number(t['observed'], 3)}, and the null "
        f"mean is {number(t['null_mean'], 3)}.",
    )
    _strip(
        fig,
        poles,
        lambda p: p["percentile"]["effect"],
        "percentile of the pole's estimated effect on the loss within its layer and sign",
    )
    return fig


def _shares(values: list[float]) -> list[float]:
    """The share of ``values`` in each of :data:`NULL_BINS` bins over :data:`NULL_RANGE`.

    Args:
        values: The null values, at least one.

    Returns:
        One share for each bin. A value outside the range counts in the nearer end bin.
    """
    low, high = NULL_RANGE
    out = [0] * NULL_BINS
    for v in values:
        out[min(max(int((v - low) / (high - low) * NULL_BINS), 0), NULL_BINS - 1)] += 1
    return [c / len(values) for c in out]


def null(rows: list[dict]) -> Figure:
    """The within-layer null of the keep AUC, built up shuffle by shuffle, and the observed AUC.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    t = _test(rows, "keeps", "auc", "model", "total")
    values = t["null"]
    low, high = NULL_RANGE
    width = (high - low) / NULL_BINS
    frames = [_shares(values[:n]) for n in NULL_STEPS]
    top = max(max(f) for f in frames) * 1.1
    fig = Figure(
        ["The observed AUC sits inside its null"],
        [
            "Bars: the AUC after shuffling keep and fail within each layer, as a share of the "
            "shuffles so far.",
            f"Line: the observed AUC, {number(t['observed'], 3)}. "
            f"Two-sided p = {number(t['p'], 2)}.",
        ],
        f"A histogram of the null AUC that builds up over {len(values)} shuffles of the keep "
        f"labels within each layer. It centres near {number(t['null_mean'], 3)}. A vertical line "
        f"marks the observed AUC of {number(t['observed'], 3)}, inside the bulk of the null.",
    )
    panel = Panel(fig, (60, fig.body_top + 20, 670, 200), NULL_RANGE, (0, top))
    panel.grid_x([0.40, 0.45, 0.50, 0.55, 0.60, 0.65], 2)
    panel.x_title("AUC: P(the Fisher percentile of a pole that keeps > that of a pole that fails)")
    labels = counter("step", [100 * i / len(NULL_STEPS) for i in range(len(NULL_STEPS))], CYCLE)
    for (cls, css), frame, n in zip(labels, frames, NULL_STEPS, strict=True):
        fig.motion += css
        for b, share in enumerate(frame):
            if share:
                x = panel.x(low + b * width)
                fig.bar(x + 0.5, panel.y(0), panel.x(low + width) - panel.x(low) - 1,
                        panel.y(share) - panel.y(0), f"fneutral {cls}")  # fmt: skip
        fig.text(panel.left + panel.width, panel.top + 4, f"{n:,} shuffles", f"small {cls}", "end")
    panel.vertical(t["observed"], "line sc2")
    fig.text(panel.x(t["observed"]) - 6, panel.top + 14, f"observed {number(t['observed'], 3)}",
             "small", "end")  # fmt: skip
    panel.vertical(0.5, "axis")
    fig.bottom = panel.top + panel.height + 20
    return fig


def _scatter(fig: Figure, panel: Panel, poles: list[dict], read, head: str, labels: bool) -> None:
    """Each pole's 1 - r against the percentile that ``read`` gives.

    Args:
        fig: The figure.
        panel: The panel to draw in.
        poles: The pole rows.
        read: Gives a pole's percentile.
        head: The panel's name.
        labels: Whether to label the y axis.
    """
    panel.head(head)
    panel.grid_x([0, 0.5, 1], 1)
    panel.grid_y([0, 0.02, 0.04, 0.06, 0.08], 3, labels=labels)
    panel.x_title("percentile within the layer")
    for p in poles:
        colour = "c1" if p["keeps"] else "c2"
        _mark(fig, p["keeps"], panel.x(read(p)), panel.y(1 - p["pearson"]), 2.6,
              f"f{colour} half")  # fmt: skip


def move(rows: list[dict]) -> Figure:
    """The output-weight Fisher and the RMS percentile against how much the activation moves.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    plain = _test(rows, "one_minus_r", "spearman", "model", "output")
    partial = _test(rows, "one_minus_r", "partial_spearman", "model", "output")
    rms = _test(rows, "one_minus_r", "spearman", "rms", "activation")
    fig = Figure(
        ["Neurons that fire more move less, and the", "output Fisher adds nothing beyond that"],
        [
            "Left: each pole's output-weight Fisher percentile. Right: its activation RMS "
            "percentile. Both within the layer.",
            f"Spearman ρ with 1 − r: {number(plain['observed'], 3)} and "
            f"{number(rms['observed'], 3)}. "
            f"With the RMS taken out, the Fisher's ρ is {number(partial['observed'], 3)}.",
        ],
        f"Two scatter plots of 1 − r, the base-to-instruct activation change, for 311 poles. "
        f"Left, against the output-weight Fisher percentile: Spearman "
        f"{number(plain['observed'], 3)}. Right, against the activation RMS percentile: "
        f"{number(rms['observed'], 3)}. Partial Spearman of the Fisher with the RMS taken out: "
        f"{number(partial['observed'], 3)}.",
    )
    gap, left, right = 36, 60, 24
    width = (760 - left - right - gap) / 2
    panels = [Panel(fig, (left + i * (width + gap), fig.body_top + 34, width, 200),
                    (0, 1), (0, 0.08)) for i in range(2)]  # fmt: skip
    fig.motion += HALF
    reads = (lambda p: p["percentile"]["model"]["output"], lambda p: p["percentile"]["rms"])
    heads = ("output-weight Fisher", "activation RMS")
    for i, (panel, read, head) in enumerate(zip(panels, reads, heads, strict=True)):
        _scatter(fig, panel, poles, read, head, labels=i == 0)
    fig.text(14, panels[0].top - 8, "1 − r", "small")
    bottom = panels[0].top + panels[0].height + 52
    _legend(fig, bottom)
    fig.bottom = bottom
    return fig


KL_RANGE = (0.3, 0.9)  # the AUROC axis of the KL figure
PAIR = {"Qwen/Qwen2.5-0.5B": "0.5B", "Qwen/Qwen2.5-1.5B": "1.5B"}


def kl(rows: list[dict]) -> Figure:
    """Each output-KL measure's AUROC for a failure, with its within-layer shuffle p (#5141).

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    tests = [r for r in rows if r["table"] == "kl_test"]
    best = max(tests, key=lambda r: r["auroc"])
    fig = Figure(
        ["The output KL at a pole's own texts does not", "tell whether its explanation keeps"],
        [
            "Each dot is one measure's AUROC for predicting that a passing pole fails on the "
            "instruct model.",
            "KL(instruct ‖ base) at the pole's test prompts or top contexts, on plain text or in "
            "the chat template. 0.5 is chance.",
        ],
        f"A dot plot of {len(tests)} AUROCs, one per model, measure and mode. On Qwen2.5-0.5B "
        "all four lie between 0.49 and 0.55. On Qwen2.5-1.5B they lie between 0.58 and "
        f"{number(best['auroc'], 2)}, from {best['fails']} failures at most; the highest has a "
        f"within-layer shuffle p of {number(best['p_within_layer_shuffle'], 3)}, one of "
        f"{len(tests)} tests.",
    )
    panel = Panel(fig, (200, fig.body_top + 20, 420, 24 * len(tests)), KL_RANGE,
                  (0, len(tests)))  # fmt: skip
    panel.grid_x([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 1)
    panel.vertical(0.5, "line sneutral dash")
    panel.x_title("AUROC for a failure (0.5 is chance)")
    for i, t in enumerate(tests):
        y = panel.y(len(tests) - i - 0.5)
        label = f"{PAIR[t['base']]} {t['measure']}, {t['mode']}"
        fig.text(panel.left - 10, y + 4, f"{label} ({t['fails']} of {t['poles']} fail)",
                 "small", "end")  # fmt: skip
        fig.dot(panel.x(t["auroc"]), y, 4.5, "fc1")
        fig.text(panel.left + panel.width + 10, y + 4,
                 f"p = {number(t['p_within_layer_shuffle'], 3)}", "small")  # fmt: skip
    fig.motion += ".dash{stroke-dasharray:6 4}"
    fig.bottom = panel.top + panel.height + 44
    return fig


REPLICATION_SETS = (  # each set of results.replication.jsonl (#6139): its name and its label
    ("1.5b-random", "1.5B, random neurons"),
    ("0.5b-random", "0.5B, random neurons"),
    ("0.5b-probes", "0.5B poles, own probes"),
)
FISHERS = (("model", "true"), ("data", "empirical"))  # each Fisher: its label and its name


def _replication_lines(rows: list[dict], rep_rows: list[dict]) -> list[tuple[str, str, dict]]:
    """The input Fisher's partial ρ test of the first finding and of each replication set.

    Args:
        rows: The paper's results, for the first finding.
        rep_rows: The rows of ``results.replication.jsonl``.

    Returns:
        ``(set's label, Fisher's label, test row)`` for each set and kind of Fisher, the
        first finding first.
    """
    lines = [("0.5B poles, web text (found)", label,
              _test(rows, "one_minus_r", "partial_spearman", label, "input"))
             for label, _ in FISHERS]  # fmt: skip
    for name, title in REPLICATION_SETS:
        for label, _ in FISHERS:
            t = next(r for r in rep_rows if r["table"] == "test" and r["set"] == name
                     and r["outcome"] == "one_minus_r" and r["statistic"] == "partial_spearman"
                     and r["fisher"] == label and r["weights"] == "input")  # fmt: skip
            lines.append((title, label, t))
    return lines


def replication(rows: list[dict], rep_rows: list[dict]) -> Figure:  # long-function: one figure
    """The partial ρ of the input Fisher with 1 − r in each test, against its null (#6139).

    Args:
        rows: The paper's results, for the first finding.
        rep_rows: The rows of ``results.replication.jsonl``.

    Returns:
        The figure.
    """
    lines = _replication_lines(rows, rep_rows)
    primary = lines[2][2]
    fig = Figure(
        [
            "The input Fisher's relation replicates on random",
            "neurons, not on a pole's own test prompts",
        ],
        [
            "Partial Spearman ρ of the input-weight Fisher percentile with 1 − r, the RMS "
            "percentile taken out.",
            "Dots: observed. Ticks: the within-layer null's mean, bars its central 95%. "
            "The top two rows are the first finding.",
        ],
        f"A dot plot of {len(lines)} partial correlations, one per test and kind of Fisher. "
        f"The first finding on Qwen2.5-0.5B's VERIFIED poles is "
        f"{number(lines[0][2]['observed'], 3)}. The registered replication on random neurons "
        f"of Qwen2.5-1.5B is {number(primary['observed'], 3)} against a null mean of "
        f"{number(primary['null_mean'], 3)} (p = {number(primary['p'], 4)}).",
    )
    values = [v for *_, t in lines for v in (t["observed"], *t.get("null_95", ()))]
    low, high = math.floor(min(values) * 10) / 10, math.ceil(max(values) * 10) / 10
    panel = Panel(fig, (300, fig.body_top + 20, 340, 24 * len(lines)), (low, high),
                  (0, len(lines)))  # fmt: skip
    ticks = [round(low + 0.1 * i, 1) for i in range(round((high - low) * 10) + 1)]
    panel.grid_x(ticks, 1)
    panel.vertical(0.0, "line sneutral dash")
    panel.x_title("partial Spearman ρ with 1 − r")
    for i, (title, label, t) in enumerate(lines):
        y = panel.y(len(lines) - i - 0.5)
        name = dict(FISHERS)[label]
        fig.text(panel.left - 10, y + 4, f"{title}, {name} (n = {t['n']})", "small", "end")
        if "null_95" in t:
            a, b = t["null_95"]
            fig.line(panel.x(a), y, panel.x(b), y, "line sneutral")
        fig.line(panel.x(t["null_mean"]), y - 6, panel.x(t["null_mean"]), y + 6, "line sneutral")
        fig.dot(panel.x(t["observed"]), y, 4.5, "fc1" if label == "model" else "fc2")
        fig.text(panel.left + panel.width + 10, y + 4, f"p = {number(t['p'], 4)}", "small")
    fig.motion += ".dash{stroke-dasharray:6 4}"
    fig.bottom = panel.top + panel.height + 44
    return fig


def build(rows: list[dict], effect_rows: list[dict], rep_rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.
        effect_rows: The rows of ``pole-effects.jsonl`` (#6128).
        rep_rows: The rows of ``results.replication.jsonl`` (#6139).

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"keep.svg": keep(rows), "shuffles.svg": null(rows), "move.svg": move(rows),
            "kl.svg": kl(rows), "effect.svg": effect(effect_rows),
            "replication.svg": replication(rows, rep_rows)}  # fmt: skip
