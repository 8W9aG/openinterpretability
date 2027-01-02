"""Figures for papers/spectral-cut-narrow/README.md, from its results files (#16312).

* ``tradeoff.svg`` (animated build-up): the explanations that keep under each edit, against
  SST-2 accuracy and against the corpus KL from the base model.
* ``recovered.svg``: the explanations that each edit recovers, and those that only it breaks.
* ``spectrum.svg``: the singular values of one matrix's change, with the threshold and the
  smooth shrinker.
"""

from __future__ import annotations

import math
from statistics import mean

from figure_motion import counter, reveal
from figure_svg import Figure, Panel
from figures_spectral_cut_keep import _draw_mark

CYCLE = "10s"
STARTS = (4.0, 28.0, 52.0)  # the share of the cycle, in percent, at which each stage starts

# Each kind of edit: its shape, its fill, its line colour and its name. The shape alone
# tells the kinds apart, so no point rests on colour.
STYLES = {
    "wise_ft": ("square", "open sc1", "sc1", "WiSE-FT"),
    "fine_tune": ("circle", "fc1 ring", "sc1", "fine-tune"),
    "dg_hard": ("diamond", "fc3 ring", "sc3", "DG-Hard"),
    "shrinkage": ("diamond", "open sc3", "sc3", "smooth shrinkage"),
    "threshold": ("circle", "open sc3", "sc3", "other thresholds"),
    "energy": ("square", "fc3 ring", "sc3", "top share of energy"),
    "energy_rest": ("square", "open sc2", "sc2", "the rest of the energy"),
    "random_matched": ("tri_up", "fc2 ring", "sc2", "norm-matched random cut"),
    "bulk": ("tri_down", "open sc2", "sc2", "dropped bulk"),
}
# The stage of the build-up in which each kind appears.
STAGES = (("wise_ft", "fine_tune"), ("dg_hard", "shrinkage", "threshold", "energy"),
          ("random_matched", "bulk", "energy_rest"))  # fmt: skip
STAGE_NAMES = ("1/3 WiSE-FT", "2/3 + spectral thresholds", "3/3 + controls")


def kind_of(condition: str) -> str:
    """The kind of an edit, such as ``threshold`` for ``threshold:4``.

    Args:
        condition: The edit's name.
    """
    return condition.split(":")[0]


def averages(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Each edit's mean over the training seeds, by the edit's name.

    The random draws of one kind make one entry, ``random_matched``.

    Args:
        rows: The rows of ``results.jsonl``.

    Returns:
        ``keep`` and ``sst2``, in percent, ``kl``, ``recovered`` and ``newly_broken``.
    """
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["table"] == "condition_stats":
            name = r["condition"]
            groups.setdefault(
                "random_matched" if kind_of(name) == "random_matched" else name, []
            ).append(r)
    return {
        name: {
            "keep": mean(100 * r["keeps"] / r["of"] for r in part),
            "sst2": mean(100 * r["sst2_share"] for r in part),
            "kl": mean(r["kl_from_base"] for r in part),
            "recovered": mean(r["recovered"] for r in part),
            "newly_broken": mean(r["newly_broken"] for r in part),
        }
        for name, part in groups.items()
    }


def _curve(edits: dict[str, dict[str, float]], kind: str) -> list[dict[str, float]]:
    """The means of one kind's edits in order of KL. The fine-tune ends the WiSE-FT line.

    Args:
        edits: The means of every edit, by its name.
        kind: ``wise_ft`` or ``threshold``.
    """
    ends = {"wise_ft": ("fine_tune",), "threshold": ("dg_hard",)}[kind]
    part = [v for n, v in edits.items() if kind_of(n) == kind or n in ends]
    return sorted(part, key=lambda v: v["kl"])


def tradeoff(rows: list[dict]) -> Figure:  # long-function: 2 animated panels + legend
    """The explanations that keep against SST-2 accuracy (left) and corpus KL (right).

    Args:
        rows: The rows of ``results.jsonl``.
    """
    edits = averages(rows)
    single = [r for r in rows if r["table"] == "condition_stats"]
    seeds = len({r["seed"] for r in single})
    tuned, hard, half = edits["fine_tune"], edits["dg_hard"], edits["wise_ft:0.5"]
    drawn, high = edits["random_matched"], edits["threshold:16"]
    fig = Figure(
        [
            "DG-Hard keeps no more explanations than the fine-tune. A far higher threshold does,",
            "but a smaller WiSE-FT step keeps as many and is more accurate",
        ],
        [
            f"Large marks: the mean over {seeds} fine-tunes. Small dots: each run. Left: up and to "
            "the right is better.",
            "Right: up and to the left is closer to the base model. The edits appear in three "
            "steps.",
        ],
        f"Two scatter plots of the share of explanations that keep. The fine-tune keeps "
        f"{tuned['keep']:.1f}% at {tuned['sst2']:.1f}% SST-2 accuracy, DG-Hard {hard['keep']:.1f}% "
        f"at {hard['sst2']:.1f}%, the random cut {drawn['keep']:.1f}% at {drawn['sst2']:.1f}%, and "
        f"WiSE-FT at 0.5 {half['keep']:.1f}% at {half['sst2']:.1f}%. The threshold at 16 times "
        f"DG-Hard's keeps {high['keep']:.1f}% at {high['sst2']:.1f}%.",
    )
    top, height, y_range = fig.body_top + 34, 270, (76.0, 100.0)
    left = Panel(fig, (56, top, 318, height), (50.0, 94.0), y_range)
    right = Panel(fig, (420, top, 318, height), (-3.0, 0.0), y_range)
    for panel in (left, right):
        panel.grid_y([80, 85, 90, 95, 100], 0)
    left.grid_x([50, 60, 70, 80, 90], 0)
    left.x_title("SST-2 accuracy (%)")
    for tick in (0.001, 0.01, 0.1, 1.0):
        x = right.x(math.log10(tick))
        fig.line(x, top, x, top + height, "grid")
        fig.text(x, top + height + 15, f"{tick:g}", "small", "middle")
    right.x_title("KL divergence from the base model (nats, log scale)")
    fig.text(left.left, top - 10, "explanations that keep (%)", "small")
    for i, start in enumerate(STARTS):
        fig.motion += reveal(f"st{i}", start, CYCLE)
    for (cls, css), name in zip(counter("cnt", STARTS, CYCLE), STAGE_NAMES, strict=True):
        fig.motion += css
        fig.text(right.left + right.width, top - 10, name, f"small {cls}", "end")

    stage = {kind: f"st{i}" for i, kinds in enumerate(STAGES) for kind in kinds}

    bulk = edits["bulk"]
    fig.text(left.x(bulk["sst2"]) + 12, left.y(bulk["keep"]) + 4, "dropped bulk",
             f"small ink {stage['bulk']}")  # fmt: skip
    for alpha in ("0.25", "0.5", "0.75"):
        v = edits[f"wise_ft:{alpha}"]
        fig.text(right.x(math.log10(v["kl"])) - 9, right.y(v["keep"]) + 13,
                 f"step {alpha}", "small ink st0", "end")  # fmt: skip
    fig.text(left.x(high["sst2"]) - 10, left.y(high["keep"]) + 4, "threshold × 16",
             f"small ink {stage['threshold']}", "end")  # fmt: skip
    fig.text(right.x(math.log10(high["kl"])) + 9, right.y(high["keep"]) + 4, "× 16",
             f"small ink {stage['threshold']}")  # fmt: skip
    fig.text(left.x(hard["sst2"]) - 14, left.y(hard["keep"]) + 4, "DG-Hard",
             f"small ink {stage['dg_hard']}", "end")  # fmt: skip

    def place(panel: Panel, sst2: float, kl: float) -> float:
        """The pixel of an edit on a panel's x axis.

        Args:
            panel: The accuracy panel or the KL panel.
            sst2: The edit's SST-2 accuracy, in percent.
            kl: The edit's KL from the base model.
        """
        return panel.x(sst2) if panel is left else panel.x(math.log10(kl))

    for panel in (left, right):
        for kind in ("wise_ft", "threshold"):
            points = [
                (place(panel, v["sst2"], v["kl"]), panel.y(v["keep"])) for v in _curve(edits, kind)
            ]
            fig.path(points, f"line {STYLES[kind][2]} {stage[kind]}")
        for r in single:
            kind = kind_of(r["condition"])
            x = place(panel, 100 * r["sst2_share"], r["kl_from_base"])
            fill = STYLES[kind][2].replace("sc", "fc")
            fig.dot(x, panel.y(100 * r["keeps"] / r["of"]), 1.8, f"{fill} {stage[kind]}")
        # DG-Hard and the shrinker go last, so that the other thresholds do not hide them.
        for name, v in sorted(edits.items(), key=lambda e: e[0] in ("dg_hard", "shrinkage")):
            shape, fill, _, _ = STYLES[kind_of(name)]
            x, y = place(panel, v["sst2"], v["kl"]), panel.y(v["keep"])
            _draw_mark(fig, shape, x, y, 5.0, f"{fill} {stage[kind_of(name)]}")
    y = top + height + 56
    for i, (shape, fill, _, label) in enumerate(STYLES.values()):
        x = 24 + 182 * (i % 4)
        _draw_mark(fig, shape, x + 5, y + 20 * (i // 4) - 4, 4.5, fill)
        fig.text(x + 15, y + 20 * (i // 4), label, "small")
    fig.bottom = y + 4
    return fig


# The edits of the bar figure, from the closest to the fine-tune to the furthest from it.
BARS = (
    ("dg_hard", "DG-Hard"), ("shrinkage", "smooth shrinkage"),
    ("threshold:2", "threshold × 2"), ("threshold:4", "threshold × 4"),
    ("threshold:8", "threshold × 8"), ("threshold:16", "threshold × 16"),
    ("energy:0.25", "top 25% of the energy"), ("energy:0.15", "top 15% of the energy"),
    ("energy_rest:0.15", "the other 85% of the energy"),
    ("random_matched", "norm-matched random cut"),
    ("wise_ft:0.75", "WiSE-FT, step 0.75"), ("wise_ft:0.5", "WiSE-FT, step 0.5"),
    ("wise_ft:0.25", "WiSE-FT, step 0.25"), ("bulk", "dropped bulk"),
)  # fmt: skip


def recovered(rows: list[dict]) -> Figure:  # long-function: bars, axis and labels
    """The explanations that each edit recovers (right) and those that only it breaks (left).

    Args:
        rows: The rows of ``results.jsonl``.
    """
    edits = averages(rows)
    broken = mean(
        r["of"] - r["keeps"]
        for r in rows
        if r["table"] == "condition_stats" and r["condition"] == "fine_tune"
    )
    hard, top, step = (edits[n] for n in ("dg_hard", "threshold:16", "wise_ft:0.25"))
    fig = Figure(
        [
            f"DG-Hard recovers {hard['recovered']:.0f} of the {broken:.0f} broken explanations. A "
            "threshold 16 times higher",
            f"recovers {top['recovered']:.0f}, and a quarter of the fine-tune's step "
            f"{step['recovered']:.0f}",
        ],
        [
            "Right, filled: explanations that the fine-tune breaks and the edit recovers. Left, "
            "outlined: explanations",
            "that the edit breaks and the fine-tune does not. Each bar is a mean over the "
            "fine-tunes.",
        ],
        f"Bars for {len(BARS)} edits. "
        + " ".join(
            f"{label}: {edits[name]['recovered']:.1f} recovered, "
            f"{edits[name]['newly_broken']:.1f} newly broken."
            for name, label in BARS
        ),
    )
    pitch = 27
    panel = Panel(fig, (190, fig.body_top + 22, 540, pitch * len(BARS)), (-24.0, 92.0), (0, 1))
    for tick in (-20, 0, 20, 40, 60, 80):
        fig.line(panel.x(tick), panel.top, panel.x(tick), panel.top + panel.height, "grid")
        fig.text(panel.x(tick), panel.top + panel.height + 15, str(abs(tick)), "small", "middle")
    panel.x_title("explanations")
    fig.text(panel.x(0) - 6, panel.top - 8, "newly broken", "small", "end")
    fig.text(panel.x(0) + 6, panel.top - 8, "recovered", "small")
    for i, (name, label) in enumerate(BARS):
        y, v = panel.top + pitch * i + 5, edits[name]
        colour = STYLES[kind_of(name)][2]
        fig.text(panel.left - 10, y + 13, label, "small ink", "end")
        fig.bar(panel.x(0), y, panel.x(v["recovered"]) - panel.x(0), 17,
                colour.replace("sc", "fc"))  # fmt: skip
        fig.text(panel.x(v["recovered"]) + 6, y + 13, f"{v['recovered']:.1f}", "small ink")
        width = panel.x(0) - panel.x(-v["newly_broken"])
        fig.bar(panel.x(0) - width, y, width, 17, f"open {colour}")
        fig.text(panel.x(0) - width - 6, y + 13, f"{v['newly_broken']:.1f}", "small ink", "end")
    return fig


def spectrum(row: dict) -> Figure:  # long-function: curves, axes and labels
    """The singular values of one matrix's change, before and after each estimator.

    Args:
        row: A ``singular_values`` row of ``spectrum.jsonl``.
    """
    values, shrunk, cut = row["values"], row["shrunk"], row["threshold"]
    kept, over = row["kept_hard"], values[0] / cut
    fig = Figure(
        [
            "The singular values of the change fall smoothly, with no gap at the threshold,",
            "and the largest are far above it",
        ],
        [
            f"One matrix's change (layer 12, up_proj, seed {row['seed']}), both axes on a log "
            "scale. The line is the fine-tune,",
            "and the dashes are the values after smooth shrinkage. DG-Hard keeps the shaded side.",
        ],
        f"Singular values against rank. The largest is {values[0]:.3f}, which is {over:.0f} times "
        f"the threshold of {cut:.4f}. DG-Hard keeps {kept} of {len(values)}.",
    )
    panel = Panel(fig, (70, fig.body_top + 20, 660, 270), (0.0, math.log10(1000)), (-3.0, -0.5))
    edge = panel.x(math.log10(kept + 0.5))
    fig.shaded([(panel.left, panel.top), (edge, panel.top), (edge, panel.top + panel.height),
                (panel.left, panel.top + panel.height)], "fwash", 0.35)  # fmt: skip
    for tick in (1, 10, 100, 1000):
        x = panel.x(math.log10(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, f"{tick:,}", "small", "middle")
    for tick in (0.001, 0.01, 0.1):
        panel.horizontal(math.log10(tick), "grid")
        fig.text(panel.left - 7, panel.y(math.log10(tick)) + 4, f"{tick:g}", "small", "end")
    panel.x_title("rank of the singular value")
    fig.text(panel.left, panel.top - 8, "singular value", "small")
    panel.horizontal(math.log10(cut), "dip")
    fig.text(panel.left + panel.width - 4, panel.y(math.log10(cut)) - 6,
             f"DG-Hard threshold, {cut:.4f}", "small ink", "end")  # fmt: skip
    fig.text(edge - 6, panel.top + 16, f"DG-Hard keeps {kept} of {len(values)}", "small ink", "end")
    ranks = [math.log10(i + 1) for i in range(len(values))]
    panel.curve(ranks, [math.log10(v) for v in values], "line sc1")
    low = 10 ** panel.y_range[0]
    fig.motion += ".dash{stroke-dasharray:5 5}"
    seen = [(r, math.log10(v)) for r, v in zip(ranks, shrunk, strict=True) if v > low]
    panel.curve([r for r, _ in seen], [v for _, v in seen], "line sc3 dash")
    y = panel.top + panel.height + 52
    for x, cls, label in ((74, "line sc1", "fine-tune's change"),
                          (254, "line sc3 dash", "after smooth shrinkage")):  # fmt: skip
        fig.line(x, y - 4, x + 26, y - 4, cls)
        fig.text(x + 33, y, label, "small")
    fig.bottom = y
    return fig


def build(rows: list[dict], singular: list[dict]) -> dict[str, Figure]:
    """Every figure of the paper, by its file name.

    Args:
        rows: The rows of ``results.jsonl``.
        singular: The rows of ``spectrum.jsonl``. The figure shows the first one.
    """
    return {
        "tradeoff.svg": tradeoff(rows),
        "recovered.svg": recovered(rows),
        "spectrum.svg": spectrum(singular[0]),
    }
