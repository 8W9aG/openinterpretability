"""Figure 6 of papers/neuron-development: the original run against PolyPythias seed 1 (#5713).

The original run's poles are in ``results.jsonl``, and seed 1's in ``results.seed1.jsonl``.
Both come from ``neuron_development.py`` with the same checkpoints and the same kind of windows.
The figure and :func:`summary` compare the two runs on the paper's measures. The run prints
the summary of each run:

    uv run python scripts/figures_development_seeds.py
"""

import json
from pathlib import Path

from figure_svg import Figure
from figures_development import (
    DASH,
    _band,
    _bands,
    _held,
    _holding_panels,
    _positive,
    _quartiles,
    _x,
    holds_from,
)

PAPER = Path(__file__).parents[1] / "papers" / "neuron-development"
SETTLED = 16_000  # the step by which the loss is within 1% of its final value (paper)
FORMED = 0.8  # the correlation with the final form that counts as formed (paper, Table 2)


def first_reach(rows: list[dict], level: float = FORMED) -> dict[str, int | None]:
    """Each positive pole's first step with a correlation to the final form of ``level`` or more.

    Args:
        rows: Pole rows with ``slug``, ``step`` and ``r_final`` fields.
        level: The correlation to reach.
    """
    rows = [r for r in rows if r["table"] == "pole"]
    out: dict[str, int | None] = {}
    for slug in sorted({r["slug"] for r in _positive(rows)}):
        own = sorted((r for r in rows if r["slug"] == slug), key=lambda r: r["step"])
        out[slug] = next((r["step"] for r in own
                          if r["r_final"] is not None and r["r_final"] >= level), None)  # fmt: skip
    return out


def _median(values: list[int]) -> float:
    """The median of ``values``. A median of two middle values is their mean.

    Args:
        values: The numbers, at least one.
    """
    return _quartiles(values)[1]


def summary(rows: list[dict]) -> dict:
    """One run's measures, as the paper reports them for the original run.

    Args:
        rows: One run's result rows: ``pole`` and ``loss`` tables.

    Returns:
        ``poles`` (all, with negative poles), ``positive``, the quartiles of the correlation with
        the final form at :data:`SETTLED`, the count of explanations that hold from
        :data:`SETTLED` or earlier, from step 32,000, and from step 64,000 or later (or never),
        the median first step with a correlation of :data:`FORMED`, and the loss at
        :data:`SETTLED` and at the last step.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    positive = _positive(poles)
    at = [r["r_final"] for r in positive if r["step"] == SETTLED]
    start = holds_from(poles).values()
    reach = [s for s in first_reach(poles).values() if s is not None]
    loss = {r["step"]: r["loss"] for r in rows if r["table"] == "loss"}
    return {
        "poles": len({r["slug"] for r in poles}),
        "positive": len({r["slug"] for r in positive}),
        "r_settled": tuple(round(v, 2) for v in _quartiles(at)),
        "hold_early": sum(s is not None and s <= SETTLED for s in start),
        "hold_32k": sum(s == 32_000 for s in start),
        "hold_late": sum(s is None or s >= 64_000 for s in start),
        "reach_median": _median(reach) if reach else None,
        "reached": len(reach),
        "loss_settled": round(loss[SETTLED], 2),
        "loss_final": round(loss[max(loss)], 2),
    }


def figure(original: list[dict], seed1: list[dict]) -> Figure:
    """Each run's median correlation with the final form, and its share that holds from each step.

    The original run is a solid line with a band for the middle half of its poles. Seed 1 is a
    dashed line with a ring at each checkpoint, so the two runs differ in line and mark, not
    only in colour.

    Args:
        original: The original run's result rows.
        seed1: Seed 1's result rows.
    """
    runs = [(original, "curve", "original run"), (seed1, "line sneutral dash", "seed 1")]
    counts = [len({r["slug"] for r in rows if r["table"] == "pole"}) for rows, _, _ in runs]
    fig = Figure(
        ["In a second run of Pythia-70m, poles take shape on time but explanations hold later"],
        [
            "Left: the median correlation of each run's positive poles with their final form.",
            f"Solid, with a band for the middle half: the original run ({counts[0]} poles).",
            f"Dashed, with rings: PolyPythias seed 1 ({counts[1]} poles). Right: the share of",
            "each run's explanations that hold without a break from each step on.",
        ],
        "Two rising curves of the median correlation with the final form, one per training run, "
        "beside two step curves of the share of explanations that hold from each step.",
    )
    fig.motion += DASH
    left, right = _holding_panels(
        fig, ("Correlation with the final form", "Share whose explanation holds from here on")
    )
    # The original run keeps the paper's band; seed 1 gets a dashed line and rings instead.
    for rows, css, _ in runs:
        poles = [r for r in rows if r["table"] == "pole"]
        bands = _bands(_positive(poles), "r_final")
        if rows is original:
            _band(left, bands)
        else:
            left.curve([_x(b[0]) for b in bands], [b[2] for b in bands], css)
            for st, _, median, _ in bands:
                fig.dot(left.x(_x(st)), left.y(median), 3, "ink ring")
        start = holds_from(poles)
        steps = sorted({r["step"] for r in rows if r["table"] == "loss"})
        _held(right, [{"slug": s, "step": st} for s, st in start.items()], steps, css)
    # A key in each panel's empty top left names each run by its line, not by its colour.
    for panel, ring in ((left, True), (right, False)):
        for y, (_, css, name) in zip((0.9, 0.78), runs, strict=True):
            panel.curve([_x(1), _x(10)], [y, y], css)
            if ring and css != "curve":
                fig.dot(panel.x(_x(3)), panel.y(y), 3, "ink ring")
            fig.text(panel.x(_x(16)), panel.y(y) + 4, name, "small")
    fig.bottom = left.top + left.height + 36
    return fig


def _read(name: str) -> list[dict]:
    """The rows of one results file of the paper.

    Args:
        name: File name under the paper's folder.
    """
    return [json.loads(line) for line in (PAPER / name).read_text().splitlines()]


if __name__ == "__main__":
    for name in ("results.jsonl", "results.seed1.jsonl"):
        print(name, summary(_read(name)))
