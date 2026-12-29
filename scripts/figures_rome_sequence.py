"""The figures of the paper ``papers/rome-sequence``, from its results files (#5362, #6987).

A sequence of edits is a circle in the first colour. Its random null is a triangle in the
second, as in ``figures_rome_keep``.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel
from figures_memit_sequence import back, grow, held_caps, memit
from figures_random_change_keep import _mark
from figures_rome_all import all_poles
from rome_sequence_stats import across, hazard, sequences

CYCLE = "10s"
SHAPES = {"rome": ("instruct", "c1"), "random": ("random", "c2")}
LABELS = (("rome", "ROME edits, in turn"), ("random", "random rank-one edits, same norms"))
EDITOR_LABELS = (("rome", "the editor's edits, in turn"), LABELS[1])


def _legend(fig: Figure, y: float, labels: tuple = LABELS) -> None:
    """Each sequence's shape and name, in one row.

    Args:
        fig: The figure.
        y: The row's baseline, in pixels.
        labels: Each sequence's key in :data:`SHAPES` and its name.
    """
    x = 20.0
    for name, label in labels:
        which, colour = SHAPES[name]
        _mark(fig, which, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 30 + 5.8 * len(label)
    fig.bottom = y


def _checkpoints(rows: list[dict], kind: str) -> list[dict]:
    """One sequence's checkpoint rows, in order of edits.

    Args:
        rows: The paper's results.
        kind: ``rome`` or ``random``.
    """
    return sorted((r for r in rows if r["table"] == "checkpoint" and r["condition"] == kind),
                  key=lambda r: r["edits"])  # fmt: skip


def decay(rows: list[dict]) -> Figure:
    """The poles above the edit layer that keep, against the weight distance, edit by edit.

    Args:
        rows: The paper's results.

    Returns:
        The figure. Its marks appear checkpoint by checkpoint, with the fitted curves.
    """
    seqs = {k: _checkpoints(rows, k) for k in SHAPES}
    n0 = seqs["rome"][0]["poles_above"]
    far = max(c["distance"] for s in seqs.values() for c in s)
    fits = {k: hazard(v)["h"] for k, v in seqs.items()}
    fig = Figure(
        ["As ROME edits pile up, the explanations above the layer fade steadily,",
         "with no threshold, and more slowly than under random edits of the same size"],
        [f"Each mark is a checkpoint: the {n0} reviewed poles above layer 2 that still pass, "
         "against ‖ΔW‖/‖W₀‖.",
         "The curves are N·exp(−h·distance), fitted to each sequence."],
        f"Keeps fall from {n0} to {seqs['rome'][-1]['keeps_above']} under ROME and to "
        f"{seqs['random'][-1]['keeps_above']} under random edits, at a distance of about "
        f"{far:.0f}. The fitted rates are {fits['rome']:.2f} and {fits['random']:.2f}.",
    )  # fmt: skip
    panel = Panel(fig, (80, fig.body_top + 30, 600, 240), (0, far * 1.03), (0, n0 * 1.05))
    panel.grid_x([0, 2, 4, 6, 8, 10, 12], 0)
    panel.grid_y([0, 20, 40, 60, 80], 0)
    panel.x_title("weight distance of layer 2, ‖W_n − W₀‖ / ‖W₀‖")
    for kind, (_, colour) in SHAPES.items():
        xs = [far * i / 60 for i in range(61)]
        panel.curve(xs, [n0 * math.exp(-fits[kind] * x) for x in xs], f"line s{colour}")
    counts = [c["edits"] for c in seqs["rome"]]
    for i in range(len(counts)):
        shown = f"step{i}"
        fig.motion += reveal(shown, 4 + 88 * i / len(counts), CYCLE)
        for kind, (which, colour) in SHAPES.items():
            c = seqs[kind][i]
            _mark(fig, which, panel.x(c["distance"]), panel.y(c["keeps_above"]), 4.0,
                  f"f{colour} ring {shown}")  # fmt: skip
    last = seqs["rome"][-1]
    fig.text(panel.x(last["distance"]) - 6, panel.y(last["keeps_above"]) - 10,
             f"{last['edits']} edits", f"small step{len(counts) - 1}", "end")  # fmt: skip
    _legend(fig, panel.top + panel.height + 52)
    return fig


def edits(rows: list[dict]) -> Figure:
    """Each edit's norm, and the loss after each checkpoint, over the sequence.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    norms = [r["edit_norm"] for r in sorted((r for r in rows if r["table"] == "fact"),
                                            key=lambda r: r["index"])]  # fmt: skip
    seqs = {k: _checkpoints(rows, k) for k in SHAPES}
    n = len(norms)
    fig = Figure(
        ["Later edits are larger, and the loss rises with them"],
        ["Left: the Frobenius norm of each ROME edit, in the order made. Right: the "
         "language-model loss on",
         "20,000 corpus tokens after each checkpoint, for both sequences."],
        f"Left, a bar chart of {n} edit norms, from {norms[0]:.1f} for the first to "
        f"{max(norms):.1f} at most. Right, the loss rises from {seqs['rome'][0]['loss']:.2f} "
        f"to {seqs['rome'][-1]['loss']:.2f} under ROME and {seqs['random'][-1]['loss']:.2f} "
        "under random edits.",
    )  # fmt: skip
    top = fig.body_top + 34
    left = Panel(fig, (60, top, 300, 200), (0, n + 1), (0, max(norms) * 1.08))
    left.grid_y([0, 10, 20, 30, 40], 0)
    left.grid_x([1, 25, 50, 75, 100], 0)
    left.x_title("edit")
    left.head("norm of each ROME edit")
    for i, v in enumerate(norms):
        fig.bar(left.x(i + 0.6), left.y(v), left.x(1.4) - left.x(0.6), left.y(0) - left.y(v),
                "fc1")  # fmt: skip
    high = max(c["loss"] for s in seqs.values() for c in s)
    right = Panel(fig, (420, top, 300, 200), (0, n), (0, high * 1.08))
    right.grid_y([0, 5, 10, 15], 0)
    right.grid_x([0, 25, 50, 75, 100], 0)
    right.x_title("edits")
    right.head("loss on the corpus sample")
    for kind, (which, colour) in SHAPES.items():
        right.curve([c["edits"] for c in seqs[kind]], [c["loss"] for c in seqs[kind]],
                    f"line s{colour}")  # fmt: skip
        for c in seqs[kind]:
            _mark(fig, which, right.x(c["edits"]), right.y(c["loss"]), 3.5, f"f{colour} ring")
    _legend(fig, top + 200 + 52)
    return fig


GROUPS = (("rome", 2, "ROME, layer 2"), ("rome", 3, "ROME, layer 3"),
          ("alphaedit", 2, "AlphaEdit, layer 2"))  # fmt: skip


def rates(runs: list[list[dict]]) -> Figure:
    """The rate h of each sequence, by editor and layer, with the mean over orders.

    Args:
        runs: The rows of each results file, one file for each editor, layer and order.

    Returns:
        The figure. Each order is one small mark. The large mark is the mean, with its 95%
        t interval over orders.
    """
    # MEMIT's distance is over three layers, so its rate does not compare with these.
    seqs = [r for r in sequences(runs) if (r["editor"], r["layer"]) in {g[:2] for g in GROUPS}]
    means = {(r["editor"], r["layer"], r["kind"]): r for r in across(seqs)}
    high = max(max(r["h"] for r in seqs), max(m["ci95"][1] for m in means.values()))
    n = len({(r["editor"], r["layer"], r["order_seed"]) for r in seqs})
    fig = Figure(
        ["In every group, the edits fade the explanations above them more slowly than",
         "random edits of their size. AlphaEdit's rate is lower, and so is its null's"],
        [f"The fitted rate h of K = N·exp(−h·distance) for each of {n} sequences of 100 edits, "
         "by editor and layer.",
         "Small marks are single orders of facts; large marks the mean, with a 95% interval "
         "over orders."],
        "; ".join(f"{label}: h {means[(e, lay, 'edits')]['mean']:.2f} for the edits and "
                  f"{means[(e, lay, 'random')]['mean']:.2f} for random edits"
                  for e, lay, label in GROUPS if (e, lay, "edits") in means) + ".",
    )  # fmt: skip
    panel = Panel(fig, (80, fig.body_top + 30, 600, 220), (0, len(GROUPS)), (0, high * 1.1))
    panel.grid_y([t / 10 for t in range(int(high * 11) + 1)], 1)
    for g, (editor, layer, label) in enumerate(GROUPS):
        fig.text(panel.x(g + 0.5), panel.top + panel.height + 18, label, "small", "middle")
        for side, kind, name in ((-0.15, "edits", "rome"), (0.15, "random", "random")):
            mean = means.get((editor, layer, kind))
            if mean is None:
                continue
            which, colour = SHAPES[name]
            x = panel.x(g + 0.5 + side)
            fig.line(x, panel.y(mean["ci95"][0]), x, panel.y(mean["ci95"][1]), f"line s{colour}")
            _mark(fig, which, x, panel.y(mean["mean"]), 5.5, f"f{colour} ring")
            for r in seqs:
                if (r["editor"], r["layer"], r["kind"]) == (editor, layer, kind):
                    _mark(fig, which, x + 12, panel.y(r["h"]), 2.5, f"f{colour}")
    fig.text(panel.left - 50, panel.top - 10, "rate h per unit of distance", "small")
    _legend(fig, panel.top + panel.height + 58, EDITOR_LABELS)
    return fig


MEMIT_TITLE = ["A tighter cap on each edit saves more explanations",
               "than spreading the edit over three layers"]  # fmt: skip


def build(rows: list[dict], runs: list[list[dict]] | None = None,
          growth: list[dict] | None = None,
          caps: list[list[dict]] | None = None,
          held: list[list[dict]] | None = None,
          expanded: dict[str, list[dict]] | None = None) -> dict[str, Figure]:  # fmt: skip
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results, the ROME sequence at layer 2 with seed 5362.
        runs: The rows of every sequence's results file, ``rows`` among them. With none,
            the figures over several runs are left out.
        growth: The rows of ``growth.jsonl``. With none, its figure is left out.
        held: Sequences with a fixed cap.
        caps: The runs of each editor with the other editor's cap, for the MEMIT figure.
        expanded: Expanded all-VERIFIED-poles runs by arm label.

    Returns:
        Each figure by its file name in ``media/``.
    """
    out = {"decay.svg": decay(rows), "edits.svg": edits(rows)}
    if runs:
        out |= {"rates.svg": rates(runs), "memit.svg": memit(runs + (caps or []), MEMIT_TITLE),
                "returns.svg": back(runs)}  # fmt: skip
    if held and runs:
        out["held.svg"] = held_caps(runs + held)
    if growth:
        out["growth.svg"] = grow(growth)
    if expanded:
        orig = {r["slug"] for r in rows if r.get("table") == "base"}
        out["all.svg"] = all_poles(expanded, orig)
    return out
