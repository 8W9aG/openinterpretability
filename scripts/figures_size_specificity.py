"""The figures of papers/size-specificity/README.md, from its results.jsonl (#4226).

Every mark has a text label as well as a colour. Pythia is blue, Qwen2.5 orange and GPT-2
green in every figure.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "9s"
FAMILIES = (  # name, colour class suffix, models from small to large
    (
        "Pythia",
        "c1",
        (
            "EleutherAI/pythia-70m",
            "EleutherAI/pythia-160m",
            "EleutherAI/pythia-410m",
            "EleutherAI/pythia-1b",
        ),
    ),
    ("Qwen2.5", "c2", ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-3B")),
    ("GPT-2", "c3", ("openai-community/gpt2", "stanford-crfm/arwen-gpt2-medium-x21")),
)
QWEN = ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B")
NEURON_TICKS = (10_000, 30_000, 100_000, 300_000)
MEASURES = (  # key in the row, table, label, and whether a larger value is more specific
    ("verified_share", "review", "share of random poles that pass review", True),
    ("hard_negative_pass", "review", "share of hard negatives that pass", True),
    ("precision", "precision", "detection precision of passing explanations", True),
    ("fpr", "precision", "false-positive rate of passing explanations", False),
    ("active_share", "precision", "held-out windows on which a passing pole fires", False),
)
CI = {"verified_share": "verified_ci", "hard_negative_pass": "hard_negative_ci"}


def short(model: str) -> str:
    """A model's name without its organisation.

    Args:
        model: Hugging Face model ID.

    Examples:
        >>> short("EleutherAI/pythia-70m")
        'pythia-70m'
    """
    return model.split("/")[-1]


def sparsity(rows: list[dict], model: str, band: int | None = None) -> dict:
    """The bfloat16 sparsity row of a model's positive poles, for one band or the whole model.

    Args:
        rows: The paper's results.
        model: Hugging Face model ID.
        band: Relative-depth band, or ``None`` for the whole model.

    Examples:
        >>> rows = [{"table": "sparsity", "model": "m", "dtype": "bfloat16",
        ...          "pole": "positive", "band": None, "mean": 0.4}]
        >>> sparsity(rows, "m")["mean"]
        0.4
    """
    return next(
        r
        for r in rows
        if r["table"] == "sparsity"
        and r["model"] == model
        and r["dtype"] == "bfloat16"
        and r["pole"] == "positive"
        and r["band"] == band
    )


def neurons(row: dict) -> int:
    """The number of MLP neurons in a sparsity row's model.

    Args:
        row: A sparsity row.

    Examples:
        >>> neurons({"layers": 6, "width": 2048})
        12288
    """
    return row["layers"] * row["width"]


def spread(labels: list[tuple[float, str]], gap: float) -> list[tuple[float, str]]:
    """Move labels down the page so that no two are closer than ``gap``, in order of height.

    Args:
        labels: ``(y, text)`` pairs, in page coordinates.
        gap: The smallest distance between two labels.

    Returns:
        The labels, sorted by ``y``, with each ``y`` at least ``gap`` below the one before.

    Examples:
        >>> spread([(100, "b"), (95, "a"), (200, "c")], 13)
        [(95, 'a'), (108, 'b'), (200, 'c')]
    """
    placed: list[tuple[float, str]] = []
    for y, text in sorted(labels):
        placed.append((max(y, placed[-1][0] + gap) if placed else y, text))
    return placed


def ladder(rows: list[dict]) -> Figure:  # long-function: one figure, drawn family by family
    """The mean share of held-out segments on which a positive pole fires, by model size.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    fig = Figure(
        [
            "Within Pythia and within Qwen2.5, a typical neuron fires on fewer",
            "held-out text segments as the model grows",
        ],
        [
            "Mean share of held-out 32-token segments on which a positive pole reaches",
            "a quarter of its maximum, over every pole, with 95% intervals over documents.",
        ],
        "; ".join(
            f"{short(m)}: {sparsity(rows, m)['mean']:.3f}" for _, _, ms in FAMILIES for m in ms
        ),
    )
    panel = Panel(
        fig, (80, fig.body_top + 20, 560, 300), (math.log10(8_000), math.log10(600_000)), (0, 0.5)
    )
    panel.grid_y([0, 0.1, 0.2, 0.3, 0.4, 0.5], 1)
    for tick in NEURON_TICKS:
        panel.vertical(math.log10(tick), "grid")
        fig.text(
            panel.x(math.log10(tick)),
            panel.top + panel.height + 15,
            f"{tick // 1000}k",
            "small",
            "middle",
        )
    # Each model is one animation group, so the models appear in turn from the smallest.
    step = 0
    for _, colour, models in FAMILIES:
        points = [(math.log10(neurons(r)), r) for r in (sparsity(rows, m) for m in models)]
        for i, (x, r) in enumerate(points):
            group = f"r{step}"
            if i:
                fig.line(
                    panel.x(points[i - 1][0]),
                    panel.y(points[i - 1][1]["mean"]),
                    panel.x(x),
                    panel.y(r["mean"]),
                    f"line s{colour} {group}",
                )
            fig.line(
                panel.x(x),
                panel.y(r["mean_ci"][0]),
                panel.x(x),
                panel.y(r["mean_ci"][1]),
                f"range s{colour} {group}",
            )
            fig.dot(panel.x(x), panel.y(r["mean"]), 5, f"f{colour} ring {group}")
            fig.text(panel.x(x) + 8, panel.y(r["mean"]) - 8, short(r["model"]), f"small {group}")
            fig.motion += reveal(group, 4 + 9 * step, CYCLE)
            step += 1
    fig.legend(panel.top + panel.height + 62, [(f"f{c}", n) for n, c, _ in FAMILIES], x=80)
    panel.x_title("MLP neurons in the model (layers × width), log scale")
    fig.text(panel.left - 50, panel.top - 8, "share of segments", "small")
    fig.bottom = panel.top + panel.height + 70
    return fig


def bands(rows: list[dict]) -> Figure:
    """The Pythia ladder by relative depth: the largest model is sparser than the smallest.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    models = FAMILIES[0][2]
    fig = Figure(
        [
            "In every quarter of the depth, Pythia-1b's neurons fire on fewer",
            "held-out segments than Pythia-70m's",
        ],
        [
            "Mean share of held-out segments on which a positive pole fires, by quarter of the",
            "layers (layer ÷ layers). The blue line is the largest model, Pythia-1b.",
        ],
        "; ".join(
            f"{short(m)}: " + ", ".join(f"{sparsity(rows, m, b)['mean']:.3f}" for b in range(4))
            for m in models
        ),
    )
    panel = Panel(fig, (80, fig.body_top + 20, 480, 260), (-0.2, 3.2), (0.15, 0.5))
    panel.grid_y([0.2, 0.3, 0.4, 0.5], 1)
    for b in range(4):
        fig.text(panel.x(b), panel.top + panel.height + 15, f"quarter {b + 1}", "small", "middle")
    # The end labels are spread apart, because two models can end at about the same height.
    ends = []
    for i, model in enumerate(models):
        cls = "sc1" if i == len(models) - 1 else "sneutral"
        ys = [sparsity(rows, model, b)["mean"] for b in range(4)]
        panel.curve(range(4), ys, f"line {cls}")
        for b, y in enumerate(ys):
            fig.dot(panel.x(b), panel.y(y), 3.5, "fc1 ring" if cls == "sc1" else "fneutral ring")
        ends.append((panel.y(ys[-1]), short(model)))
    for y, label in spread(ends, 13):
        fig.text(panel.x(3) + 10, y + 4, label, "small")
    panel.x_title("quarter of the model's layers, from input to output")
    return fig


def measures(rows: list[dict]) -> Figure:  # long-function: one figure, drawn row by row
    """Qwen2.5-0.5B against 1.5B on each measure of specificity.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = {
        (r["table"], r["model"]): r
        for r in rows
        if r["table"] in ("review", "precision") and r.get("band") is None
    }
    fig = Figure(
        [
            "Qwen2.5-1.5B's passing explanations are more precise than 0.5B's,",
            "but fewer of its random neurons pass review",
        ],
        [
            "Each row is one measure, with 95% intervals. The open dot is Qwen2.5-0.5B and the",
            "filled dot Qwen2.5-1.5B. The note on the right says which way is more specific.",
        ],
        "; ".join(
            f"{label}: " + " against ".join(f"{found[t, m][key]:.3f}" for m in QWEN)
            for key, t, label, _ in MEASURES
        ),
    )
    # Each measure is one row. The two models sit just above and below its centre line.
    row_h = 46
    panel = Panel(fig, (330, fig.body_top + 20, 300, row_h * len(MEASURES)), (0, 1), (0, 1))
    panel.grid_x([0, 0.25, 0.5, 0.75, 1.0], 2)
    for i, (key, t, label, higher) in enumerate(MEASURES):
        y = panel.top + i * row_h + row_h / 2
        fig.text(20, y + 4, label, "small")
        fig.text(panel.left + panel.width + 10, y + 4, "higher" if higher else "lower", "small")
        for j, model in enumerate(QWEN):
            r = found[t, model]
            low, high = r[CI.get(key, f"{key}_ci")]
            dy = -6 if j == 0 else 6
            fig.line(panel.x(low), y + dy, panel.x(high), y + dy, "range sc2")
            fig.dot(panel.x(r[key]), y + dy, 4.5, "open sc2" if j == 0 else "fc2 ring")
    panel.x_title("share")
    return fig


def build(rows: list[dict]) -> dict:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {"ladder.svg": ladder(rows), "bands.svg": bands(rows), "measures.svg": measures(rows)}
