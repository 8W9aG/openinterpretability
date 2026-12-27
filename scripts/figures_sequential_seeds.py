"""The seeds, control and recovery figures of papers/sequential-tuning/ (#6367).

They draw from ``seeds.jsonl``, which ``scripts/sequential_seeds_report.py`` writes. The marks
are those of ``figures_sequential_tuning.py``: a circle is the base model, and a triangle the
instruct model.
"""

from figure_svg import Figure, columns, number
from figures_sequential_tuning import MODELS, _bounds, _legend, _mark, _ticks

COLOURS = {model: colour for model, colour, _ in MODELS}
ARMS = (("forward", "sst2", "SST-2"), ("bare", "bare", "no template"),
        ("text", "text", "plain text"))  # fmt: skip
TASKS = {"sst2": "SST-2", "xsum": "XSum", "gsm8k": "GSM8K"}


def _spread(rows: list[dict], arm: str, model: str, stage: int, task: str) -> dict | None:
    """The ``spread`` row of one stage, or None when no cell ran it.

    Args:
        rows: The rows of ``seeds.jsonl``.
        arm: The cells' arm.
        model: ``base`` or ``instruct``.
        stage: The stage.
        task: The stage's data.
    """
    want = ("spread", arm, model, stage, task)
    keys = ("table", "arm", "model", "stage", "task")
    return next((r for r in rows if tuple(r.get(k) for k in keys) == want), None)


def _dots(panel, x: float, model: str, values: list[float]) -> None:
    """One mark for each seed at ``x``, side by side, with their mean as a line.

    Args:
        panel: The panel.
        x: The place of the group.
        model: ``base`` or ``instruct``.
        values: One value for each seed.
    """
    fig, colour = panel.figure, COLOURS[model]
    mean = panel.y(sum(values) / len(values))
    fig.line(panel.x(x) - 17, mean, panel.x(x) + 17, mean, f"line s{colour}")
    for i, value in enumerate(values):
        shift = (i - (len(values) - 1) / 2) * 11
        _mark(fig, model, panel.x(x) + shift, panel.y(value), 4.5, f"f{colour} ring")


def control(rows: list[dict], title: list[str]) -> Figure:
    """The keep share after one stage of each kind, one mark for each seed.

    Args:
        rows: The rows of ``seeds.jsonl``.
        title: The title's lines.

    Returns:
        The figure.
    """
    shares: dict[str, list[tuple[str, list[float]]]] = {m: [] for m, _, _ in MODELS}
    for model in shares:
        for arm, task, label in ARMS:
            got = _spread(rows, arm, model, 1, task)
            if got:
                shares[model].append((label, [k / got["poles"] for k in got["keeps"]]))
    said = "; ".join(f"{m} {label}: " + ", ".join(number(v, 3) for v in values)
                     for m, groups in shares.items() for label, values in groups)  # fmt: skip
    fig = Figure(
        title,
        ["The share of the explanations that keep after one stage of 500 steps. Each mark is "
         "one", "seed, and the line is their mean. Dashed: the instruct model before any stage."],
        f"Two panels of marks, one mark for each seed. The keep share after one stage. {said}.",
    )  # fmt: skip
    fig.motion += ".dash{stroke-dasharray:6 4}"
    top = fig.body_top + 30
    tuned = _spread(rows, "start", "instruct", 0, None)  # type: ignore[arg-type]
    start = tuned["keeps"][0] / tuned["poles"]
    values = [v for groups in shares.values() for _, vs in groups for v in vs]
    low, high = _bounds([*values, start], 0.05)
    panels = columns(fig, 2, 60, top, 220, (-0.5, 2.5), (low, high), gap=60, right=30)
    for panel, (model, _, name) in zip(panels, MODELS, strict=True):
        panel.grid_y(_ticks(low, high, 0.05), 2)
        panel.head(name)
        panel.horizontal(start, "line sneutral dash")
        for x, (label, seeds) in enumerate(shares[model]):
            _dots(panel, x, model, seeds)
            fig.text(panel.x(x), top + 235, label, "small", "middle")
    bottom = top + 220 + 50
    _legend(fig, bottom)
    fig.bottom = bottom
    return fig


def returns(rows: list[dict], title: list[str]) -> Figure:
    """How many failures keep at the next stage, against another seed at the same stage.

    Args:
        rows: The rows of ``seeds.jsonl``.
        title: The title's lines.

    Returns:
        The figure. A run is left out when no other seed has the same stage.
    """
    got = [r for r in rows if r["table"] == "return" and r["other_of"]]
    groups = {}
    for model, _, _ in MODELS:
        for stage in (1, 2):
            runs = [r for r in got if (r["model"], r["stage"]) == (model, stage)]
            groups[(model, stage)] = ([r["next"] / r["failed"] for r in runs],
                                      [r["other"] / r["other_of"] for r in runs])  # fmt: skip
    said = "; ".join(
        f"{m} stage {s}: next {', '.join(number(v) for v in a)}, "
        f"another seed {', '.join(number(v) for v in b)}"
        for (m, s), (a, b) in groups.items()
    )
    fig = Figure(
        title,
        ["Of the explanations that fail at a stage: the share that keeps at the next stage of "
         "the", "same run, and the share that keeps at the same stage of another seed. One mark "
         "a run."],
        f"Two panels of marks, one mark for each run. {said}.",
    )  # fmt: skip
    top = fig.body_top + 30
    values = [v for pair in groups.values() for side in pair for v in side]
    low, high = _bounds([0, *values], 0.1)
    panels = columns(fig, 2, 60, top, 220, (-0.5, 3.5), (low, high), gap=60, right=30)
    for panel, (model, _, name) in zip(panels, MODELS, strict=True):
        panel.grid_y(_ticks(low, high, 0.1), 1)
        panel.head(name)
        for i, stage in enumerate((1, 2)):
            for j, side in enumerate(groups[(model, stage)]):
                _dots(panel, 2 * i + j, model, side)
                label = ("next stage", "other seed")[j]
                fig.text(panel.x(2 * i + j), top + 235, label, "small", "middle")
            task = ("SST-2", "XSum")[i]
            fig.text(panel.x(2 * i + 0.5), top + 251, f"fails after {task}", "small", "middle")
    bottom = top + 220 + 64
    _legend(fig, bottom)
    fig.bottom = bottom
    return fig


def orders(rows: list[dict], title: list[str]) -> Figure:
    """The keep share of every run at each stage, one panel for each order of the tasks.

    Args:
        rows: The rows of ``seeds.jsonl``.
        title: The title's lines.

    Returns:
        The figure.
    """
    fig = Figure(
        title,
        ["The share of the explanations that keep after each stage. One line is one seed. Left: "
         "the", "paper's order of the tasks. Right: the reverse order."],
        "Two line charts over the stages, one line for each seed of each model. " + "; ".join(
            f"{r['arm']} {r['model']} stage {r['stage']}: "
            + ", ".join(number(k / r["poles"], 3) for k in r["keeps"])
            for r in rows if r["table"] == "spread" and r["arm"] in ("forward", "reverse")
            and r["stage"] < 4) + ".",
    )  # fmt: skip
    top = fig.body_top + 30
    lines = {"forward": ("sst2", "xsum", "gsm8k"), "reverse": ("gsm8k", "xsum", "sst2")}
    runs: dict[tuple[str, str], list[list[float]]] = {}
    for arm, tasks in lines.items():
        for model, _, _ in MODELS:
            first = _spread(rows, "start", model, 0, None)  # type: ignore[arg-type]
            stages = [_spread(rows, arm, model, s, t) for s, t in enumerate(tasks, 1)]
            each = zip(*(s["keeps"] for s in stages), strict=True)
            runs[(arm, model)] = [[k / first["poles"] for k in (first["keeps"][0], *run)]
                                  for run in each]  # fmt: skip
    values = [v for group in runs.values() for run in group for v in run]
    low, high = _bounds(values, 0.1)
    panels = columns(fig, 2, 60, top, 230, (-0.3, 3.3), (low, high), gap=60, right=30)
    for panel, (arm, tasks) in zip(panels, lines.items(), strict=True):
        panel.grid_y(_ticks(low, high, 0.1), 1)
        panel.head(", ".join(TASKS[t] for t in tasks))
        for model, _, _ in MODELS:
            for run in runs[(arm, model)]:
                panel.curve(range(4), run, f"line s{COLOURS[model]}")
                for x, y in enumerate(run):
                    _mark(fig, model, panel.x(x), panel.y(y), 3.5, f"f{COLOURS[model]} ring")
        for x, label in enumerate(("start", *(f"after {TASKS[t]}" for t in tasks))):
            fig.text(panel.x(x), top + 245, label, "small", "middle")
    bottom = top + 230 + 50
    _legend(fig, bottom)
    fig.bottom = bottom
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the figures by file name.

    Args:
        rows: The rows of ``seeds.jsonl``.

    Returns:
        Each figure by its file name in ``media/``.
    """
    titles = {
        "control": ["Plain text costs at least as many explanations as a narrow task,",
                    "and the same task without its template costs far more"],
        "returns": ["On average, a failed explanation passes in another seed",
                    "about as often as at the next stage, or more often"],
        "orders": ["Both orders of the tasks end with a similar number of explanations"],
    }  # fmt: skip
    draw = {"control": control, "returns": returns, "orders": orders}
    return {f"{name}.svg": draw[name](rows, title) for name, title in titles.items()}
