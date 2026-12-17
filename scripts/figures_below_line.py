"""The figures of papers/below-the-line, drawn from its results (#5135)."""

from figure_svg import Figure, Panel

SHORT = {"EleutherAI/pythia-70m": "Pythia-70m", "openai-community/gpt2": "GPT-2",
         "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B"}  # fmt: skip
LAST = 0.875  # where the open last bin (0.75 and above) is drawn on the x axis


def _table(rows: list[dict], name: str) -> list[dict]:
    """Return the rows of one table, in file order.

    Args:
        rows: The results.
        name: The table, such as ``curve``.
    """
    return [r for r in rows if r.get("table") == name]


def _middle(row: dict) -> float:
    """Return the x position of one curve bin: its middle, or ``LAST`` for the open bin.

    Args:
        row: A ``curve`` row.
    """
    return LAST if row["high"] is None else (row["low"] + row["high"]) / 2


def curve(rows: list[dict]) -> Figure:
    """The within-pole flag rate over the null against peak strength, with the two edges.

    Args:
        rows: The results.

    Returns:
        The figure.
    """
    bins = _table(rows, "curve")
    (count,) = _table(rows, "count")
    weak = [b for b in bins if 0.05 <= b["low"] < 0.25]
    fig = Figure(
        ["The judge flags windows more often as their peak rises, below the line as above it"],
        [
            "Within each pole, the share of windows the judge flags minus the share of the pole's",
            "null windows (peak < 0.05 × max) it flags, by the window's peak as a share of the",
            "pole's maximum. Dots are bins, with 95% bootstrap intervals over poles. The",
            "vertical lines are the weak edge (0.05) and the threshold (0.25). The last dot is",
            "0.75 and above.",
        ],
        f"A dot plot over {count['poles']} poles and {count['windows']} judged windows. Over the "
        "null rate, the weak bins read "
        + ", ".join(f"{b['over_null']:+.3f}" for b in weak)
        + f", and the active bins rise from {bins[-4]['over_null']:+.3f} to "
        f"{bins[-1]['over_null']:+.3f}.",
    )
    panel = Panel(fig, (80, fig.body_top + 26, 580, 280), (0.0, 1.0), (-0.05, 0.6))
    panel.grid_y((0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6), places=1)
    panel.grid_x((0.0, 0.25, 0.5, 0.75), places=2)
    # The two band edges, with each band's name at the top of the panel.
    panel.vertical(0.05, "dip")
    panel.vertical(0.25, "dip")
    for name, low, high in (("null", 0.0, 0.05), ("weak", 0.05, 0.25), ("active", 0.25, 1.0)):
        fig.text(panel.x((low + high) / 2), panel.top + 14, name, "small", "middle")
    # A line joins the bins, and each bin has its dot and its interval over poles.
    panel.curve([_middle(b) for b in bins], [b["over_null"] for b in bins], "line sneutral")
    for b in bins:
        x = panel.x(_middle(b))
        low, high = b["over_null_interval"]
        fig.line(x, panel.y(low), x, panel.y(high), "range sneutral")
        fig.dot(x, panel.y(b["over_null"]), 4, "fc1 ring")
    # The open last bin has no middle, so it gets its own tick label.
    fig.text(panel.x(LAST), panel.top + panel.height + 15, "≥0.75", "small", "middle")
    panel.x_title("Window peak, as a share of the pole's maximum")
    fig.text(20, panel.top - 8, "Flag rate over the pole's null rate", "small")
    return fig


def models(rows: list[dict]) -> Figure:
    """The within-pole weak − null and active − null differences of each model.

    Args:
        rows: The results.

    Returns:
        The figure.
    """
    groups = {(r["by"], r["group"]): r for r in _table(rows, "bands")}
    pooled = groups[("all", "all")]["paired"]
    fig = Figure(
        ["Weak windows keep a fifth to a third of the explanation's lift in each of four models"],
        [
            "Within each pole, the judge's flag rate on weak windows (0.05–0.25 × max, filled",
            "dots) and on active windows (≥ 0.25 × max, open rings), minus its rate on null",
            "windows (< 0.05 × max). 95% bootstrap intervals over poles. The numbers are poles.",
        ],
        "Five rows: all models, then four models. "
        + "; ".join(
            f"{name}: weak {p['weak_minus_null']:+.3f}, active {p['active_minus_null']:+.3f}"
            for name, p in [("all", pooled)]
            + [(SHORT[m], groups[("model", m)]["paired"]) for m in SHORT]
        )
        + ".",
    )
    names = ["All models", *SHORT.values()]
    paired = [pooled, *(groups[("model", m)]["paired"] for m in SHORT)]
    panel = Panel(fig, (150, fig.body_top + 20, 470, 36 * len(names)), (-0.05, 0.4),
                  (len(names) - 0.5, -0.5))  # fmt: skip
    panel.grid_x((0.0, 0.1, 0.2, 0.3, 0.4), places=1)
    panel.vertical(0.0, "axis")
    for k, (name, p) in enumerate(zip(names, paired, strict=True)):
        y = panel.y(k)
        fig.text(panel.left - 10, y + 4, name, "head" if k == 0 else "", "end")
        for value, (low, high), cls in (
            (p["weak_minus_null"], p["weak_interval"], "fc1 ring"),
            (p["active_minus_null"], p["active_interval"], "open sc2"),
        ):
            fig.line(panel.x(low), y, panel.x(high), y, "range sneutral")
            fig.dot(panel.x(value), y, 5, cls)
        fig.text(panel.x(0.4), y + 4, f"{p['poles_all_bands']}", "small", "end")
    panel.x_title("Flag rate over the pole's null rate")
    fig.legend(panel.top + panel.height + 52, [("fc1", "weak (0.05–0.25)")], x=150)
    fig.dot(320, panel.top + panel.height + 48, 5, "open sc2")
    fig.text(330, panel.top + panel.height + 52, "active (≥ 0.25)")
    fig.bottom = panel.top + panel.height + 30
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The results.
    """
    return {"curve.svg": curve(rows), "models.svg": models(rows)}
