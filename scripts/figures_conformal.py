"""The figures of papers/conformal-line, drawn from its results (#6417)."""

import math

from figure_svg import Figure, Panel

TOP = 0.5  # the corpus panels' top; a pole above it is drawn on the top edge and counted
SHORT = {"EleutherAI/pythia-70m": "Pythia-70m", "openai-community/gpt2": "GPT-2",
         "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B"}  # fmt: skip
ORDER = list(SHORT)


def _poles(rows: list[dict]) -> list[dict]:
    """The pole rows.

    Args:
        rows: The results.

    Returns:
        The rows of the ``pole`` table.
    """
    return [r for r in rows if r.get("table") == "pole"]


def _median(values: list[float]) -> float:
    """The median of ``values``.

    Args:
        values: The numbers.

    Returns:
        Their median: the mean of the two middle values for an even count.
    """
    xs = sorted(values)
    n = len(xs)
    return (xs[(n - 1) // 2] + xs[n // 2]) / 2


def _strip(panel: Panel, poles: list[dict], fire) -> None:
    """One column of dots for each model, with its median as a short ink line and value.

    Args:
        panel: The panel.
        poles: The pole rows.
        fire: Each pole's share of held-out windows that fire.
    """
    for k, model in enumerate(ORDER):
        own = [fire(r) for r in poles if r["model"] == model]
        for i, value in enumerate(own):
            jitter = ((i * 37) % 21 - 10) / 10 * 0.28  # a fixed spread, so dots don't overlap
            panel.figure.dot(panel.x(k + jitter), panel.y(min(value, TOP)), 1.6, "fneutral soft")
        median = _median(own)
        panel.figure.line(panel.x(k - 0.36), panel.y(median), panel.x(k + 0.36),
                          panel.y(median), "contour")  # fmt: skip
        panel.figure.text(panel.x(k), panel.y(median) - 6, f"{median:.1%}", "small ink", "middle")
        panel.figure.text(panel.x(k), panel.top + panel.height + 15, SHORT[model], "small",
                          "middle")  # fmt: skip
        above = sum(v > TOP for v in own)
        if above:
            panel.figure.text(panel.x(k), panel.top - 4, f"{above} above", "small", "middle")


def fire(rows: list[dict]) -> Figure:
    """Each pole's false-fire share on held-out corpus windows, under each line.

    Args:
        rows: The results.

    Returns:
        The figure.
    """
    poles = _poles(rows)
    own = {m: _median([1 - r["own_cover"] for r in poles if r["model"] == m]) for m in ORDER}
    fig = Figure(
        [
            f"The fixed line fires on {min(own.values()):.1%} to {max(own.values()):.0%} of corpus "
            "windows, and the conformal line on about 5%"
        ],
        [
            "The share of 1,000 held-out 20-token corpus windows on which each passing pole",
            "fires. Left: the record's own line, 0.25 × its maximum. Right: the split-conformal",
            "line at α = 0.05. One dot per pole; the ink line and value are each model's median.",
        ],
        f"Two strip plots of {len(poles)} poles in four models. Under the record's line the "
        "medians are "
        + ", ".join(f"{own[m]:.1%} for {SHORT[m]}" for m in ORDER)
        + ". Under the conformal line every model's median is about 5%.",
    )
    for left, head, share in ((64, "Record's line (0.25 × max)", lambda r: 1 - r["own_cover"]),
                              (420, "Conformal line, α = 0.05",
                               lambda r: 1 - r["a0.05"]["cover"])):  # fmt: skip
        panel = Panel(fig, (left, fig.body_top + 44, 300, 240), (-0.5, 3.5), (0.0, TOP))
        fig.text(left, panel.top - 24, head, "head")  # above the "N above" counts
        panel.grid_y((0.0, 0.1, 0.2, 0.3, 0.4, 0.5), places=1)
        panel.horizontal(0.05, "dip")  # α, for reference
        _strip(panel, poles, share)
    fig.text(420 + 300 + 4, fig.body_top + 44 + 240 * (1 - 0.05 / TOP) + 4, "5%", "small")
    fig.bottom = fig.body_top + 44 + 240 + 30
    return fig


def pooled(poles: list[dict], model: str, key: str) -> float:
    """The share of one model's probes predicted quiet, over all its poles, that fire at ``key``.

    Args:
        poles: The pole rows.
        model: The model, or "all".
        key: ``own``, ``a0.05`` or ``a0.01``.

    Returns:
        The pooled share.
    """
    group = [r[key] for r in poles if model in ("all", r["model"])]
    return sum(g["quiet_fired"] for g in group) / sum(g["quiet"] for g in group)


def hard(rows: list[dict]) -> Figure:
    """The fire rate of probes predicted quiet under each conformal line, against its α.

    Args:
        rows: The results.

    Returns:
        The figure.
    """
    poles = _poles(rows)
    at05 = {m: pooled(poles, m, "a0.05") for m in ORDER}
    fig = Figure(
        [
            "Quiet test prompts fire far above the bound in Qwen2.5,",
            "and near it in Pythia-70m and GPT-2",
        ],
        [
            "The share of each model's test prompts predicted quiet that fire under the conformal",
            "line, pooled over its poles, at α = 0.05 and α = 0.01. The dashed line is α itself:",
            "the rate the guarantee bounds on corpus text. Each model's line is labelled.",
        ],
        "A slope chart of four models. At α = 0.05 the test prompts predicted quiet fire at "
        + ", ".join(f"{at05[m]:.1%} in {SHORT[m]}" for m in ORDER)
        + ".",
    )
    panel = Panel(fig, (90, fig.body_top + 28, 420, 260), (-0.2, 1.2), (0.0, 0.3))
    panel.head("Probes predicted quiet that fire")
    panel.grid_y((0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3), places=2)
    for x, alpha in ((0, 0.05), (1, 0.01)):
        fig.text(panel.x(x), panel.top + panel.height + 15, f"α = {alpha}", "small", "middle")
    panel.curve([0, 1], [0.05, 0.01], "line sneutral dash")
    fig.text(panel.x(0) - 8, panel.y(0.05) + 4, "α", "small", "end")
    ends = []
    for model in ORDER:
        ys = [pooled(poles, model, "a0.05"), pooled(poles, model, "a0.01")]
        panel.curve([0, 1], ys, "curve")
        for x, y in zip((0, 1), ys, strict=True):
            fig.dot(panel.x(x), panel.y(y), 3.5, "fc1 ring")
        ends.append((panel.y(ys[1]), f"{SHORT[model]}: {ys[0]:.1%} → {ys[1]:.1%}"))
    last = -1e9
    for y, label in sorted(ends):  # top to bottom, 13 px apart so labels don't overlap
        y = max(y + 4, last + 13)
        fig.text(panel.x(1) + 18, y, label, "small")
        last = y
    fig.motion += ".dash{stroke-dasharray:6 4}"
    fig.bottom = panel.top + panel.height + 30
    return fig


def _model(slug: str) -> str:
    """The model's name from a pole's slug.

    Args:
        slug: The slug, for example ``EleutherAI--pythia-70m/L0/N1-positive``.

    Returns:
        The name, for example ``EleutherAI/pythia-70m``.
    """
    return slug.split("/")[0].replace("--", "/", 1)


def ratio(row: dict, alpha: str = "a0.05") -> float:
    """The uncovered windows' line as a share of all windows' line, for one pole.

    Args:
        row: A row of ``uncovered.jsonl``.
        alpha: ``a0.05`` or ``a0.01``.

    Returns:
        The ratio. It is infinite when too few windows are uncovered to set a line.
    """
    return row[alpha]["uncovered"]["line"] / row[alpha]["all"]["line"]


def uncovered(rows: list[dict]) -> Figure:
    """Each sampled pole's line from uncovered windows only, as a share of the line from all.

    Args:
        rows: The rows of ``uncovered.jsonl``.

    Returns:
        The figure.
    """
    shares = [ratio(r) for r in rows]
    near = sum(abs(s - 1) < 0.05 for s in shares)
    undefined = sum(s == float("inf") for s in shares)
    lowest = min(rows, key=ratio)
    fig = Figure(
        [
            f"Leaving out covered windows moves the line little in {near} of {len(rows)} poles,",
            "and a lot where the explanation covers much of the corpus",
        ],
        [
            "The α = 0.05 line from the 200 labelled windows that the explanation doesn't cover,",
            "as a share of the line from all 200. One dot per pole. A number beside a dot is how",
            "many of its 200 windows the judge says the explanation covers. A hollow ring on top:",
            "the explanation covers every window, so no line is defined.",
        ],
        f"A strip plot of {len(rows)} poles in four models. {near} ratios are within 5% of 1. "
        f"The lowest is {ratio(lowest):.2f}, for a {SHORT[_model(lowest['slug'])]} pole covered "
        f"on {lowest['covered']} of 200 windows. In {undefined} poles every window is covered, "
        "so the line is undefined.",
    )
    top = fig.body_top + 58
    panel = Panel(fig, (90, top, 520, 250), (-0.5, 3.5), (0.3, 1.1))
    fig.text(panel.left - 7, top - 22 + 4, "none", "small", "end")
    panel.grid_y((0.3, 0.5, 0.7, 0.9, 1.0, 1.1), places=1)
    panel.horizontal(1.0, "dip")
    for k, model in enumerate(ORDER):
        own = [r for r in rows if _model(r["slug"]) == model]
        for i, row in enumerate(own):
            share = ratio(row)
            x = panel.x(k - 0.3 + 0.6 * i / max(len(own) - 1, 1))  # spread, so dots don't overlap
            y = top - 22 if share == float("inf") else panel.y(share)
            fig.dot(x, y, 4 if share == float("inf") else 3.5,
                    "open sneutral" if share == float("inf") else "fneutral ring")  # fmt: skip
            if share < 0.95:
                fig.text(x + 7, y + 4, str(row["covered"]), "small")
        fig.text(panel.x(k), panel.top + panel.height + 15, SHORT[model], "small", "middle")
    fig.bottom = panel.top + panel.height + 30
    return fig


def law_sd(n: int = 1000, alpha: float = 0.05, held: int = 1000) -> float:
    """The SD of one pole's held-out coverage when the windows are exchangeable.

    With the calibration set fixed, coverage follows Beta(n + 1 − l, l), with
    l = ⌊(n + 1)α⌋ (Angelopoulos & Bates, 2021, Section 3.2). Sampling ``held`` held-out
    windows adds a binomial variance.

    Args:
        n: The calibration windows.
        alpha: The line's α.
        held: The held-out windows.

    Returns:
        The SD.

    Examples:
        >>> round(law_sd(), 4)
        0.0097
    """
    low = math.floor((n + 1) * alpha)
    a, b = n + 1 - low, low
    beta = a * b / ((a + b) ** 2 * (a + b + 1))
    return math.sqrt(beta + (1 - alpha) * alpha / held)


def _coverage_strip(panel: Panel, poles: list[dict], low: float, bound: float) -> None:
    """One column of coverage dots for each model, its median, and its count below ``bound``.

    Args:
        panel: The panel.
        poles: The pole rows.
        low: The panel's bottom; a pole below it is drawn on the bottom edge.
        bound: The exchangeable band's lower edge.
    """
    fig = panel.figure
    for k, model in enumerate(ORDER):
        own = [r["a0.05"]["cover"] for r in poles if r["model"] == model]
        for i, value in enumerate(own):
            jitter = ((i * 37) % 21 - 10) / 10 * 0.28  # a fixed spread, as in _strip
            fig.dot(panel.x(k + jitter), panel.y(max(value, low)), 1.6, "fneutral soft")
        median = _median(own)
        fig.line(panel.x(k - 0.36), panel.y(median), panel.x(k + 0.36), panel.y(median),
                 "contour")  # fmt: skip
        fig.text(panel.x(k), panel.top + panel.height + 15, SHORT[model], "small", "middle")
        fig.text(panel.x(k), panel.top + panel.height + 29,
                 f"{sum(v < bound for v in own)} below", "small", "middle")  # fmt: skip


def split(rows: list[dict], doc_rows: list[dict]) -> Figure:
    """Each pole's held-out coverage at α = 0.05, with the windows split by window and by document.

    Args:
        rows: The results with the split by window.
        doc_rows: The results with the split by document (#6692).

    Returns:
        The figure.
    """
    low, high = 0.88, 1.0
    bound = 0.95 - 1.96 * law_sd()  # 2.5% of poles fall below it if the law holds
    sides = (("Split by window", _poles(rows)), ("Split by document", _poles(doc_rows)))
    below = [sum(r["a0.05"]["cover"] < bound for r in poles) for _, poles in sides]
    fig = Figure(
        [
            "With each document on one side, the median coverage stays at 0.95,",
            "and the spread between poles grows",
        ],
        [
            "Each passing pole's coverage at α = 0.05: the share of 1,000 held-out corpus",
            "windows under its conformal line. Left: windows split at random. Right: each",
            "document's windows on one side. Dashed: 0.95 ± 1.96 SD of the law for exchangeable",
            "windows. A number under a column counts its poles below the dashed band.",
        ],
        f"Two strip plots of {len(sides[0][1])} poles in four models. Below the exchangeable "
        f"band, {below[0]} poles with the split by window and {below[1]} with the split by "
        "document. Every model's median stays near 0.95.",
    )
    for left, (head, poles) in zip((64, 420), sides, strict=True):
        panel = Panel(fig, (left, fig.body_top + 44, 300, 240), (-0.5, 3.5), (low, high))
        fig.text(left, panel.top - 24, head, "head")
        panel.grid_y((0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1.0), places=2)
        panel.horizontal(0.95, "dip")  # 1 − α, the nominal coverage
        for edge in (bound, 0.95 + 1.96 * law_sd()):
            panel.horizontal(edge, "line sneutral dash")
        _coverage_strip(panel, poles, low, bound)
    fig.motion += ".dash{stroke-dasharray:6 4}"
    fig.bottom = fig.body_top + 44 + 240 + 44
    return fig


def build(rows: list[dict], uncovered_rows: list[dict], doc_rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: The results.
        uncovered_rows: The rows of ``uncovered.jsonl`` (#6552).
        doc_rows: The results with the split by document (#6692).

    Returns:
        The figures.
    """
    return {"fire.svg": fire(rows), "hard.svg": hard(rows),
            "uncovered.svg": uncovered(uncovered_rows),
            "split.svg": split(rows, doc_rows)}  # fmt: skip
