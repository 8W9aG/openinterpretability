"""The figures of papers/patching-condition-null/README.md, from its results.jsonl (#14907).

A prompt that the claim says keeps the answer is a triangle in the first colour. A test
prompt that expects the same is a diamond in the second colour. Shape alone tells them apart.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "8s"
KINDS = (("kept", "the claim's prompts that keep the answer", "c1"),
         ("probe_kept", "test prompts that keep the answer", "c2"))  # fmt: skip
SPAN = (-0.6, 1.0)  # the x range of the ratio, which every measured ratio is inside


def claims(rows: list[dict]) -> list[list[dict]]:
    """The route rows of each distinct claim, from its first record, in file order.

    Records that measure one claim again give the same rows, so only the first one counts.

    Args:
        rows: The paper's results.

    Examples:
        >>> rows = [{"record": "a", "clean_prompt": "p", "set": "route"},
        ...         {"record": "b", "clean_prompt": "p", "set": "route"},
        ...         {"record": "c", "clean_prompt": "q", "set": "null"},
        ...         {"record": "c", "clean_prompt": "q", "set": "route"}]
        >>> [[r["record"] for r in c] for c in claims(rows)]
        [['a'], ['c']]
    """
    first: dict[str, str] = {}
    for r in rows:
        first.setdefault(r["clean_prompt"], r["record"])
    return [[r for r in rows if r["record"] == rec and r["set"] == "route"]
            for rec in first.values()]  # fmt: skip


def _mark(fig: Figure, kind: str, x: float, y: float, size: float, style: str) -> None:
    """One mark in the kind's shape: a triangle for ``kept``, a diamond for ``probe_kept``.

    Args:
        fig: The figure.
        kind: The source kind.
        x: The mark's centre, in pixels.
        y: The mark's centre, in pixels.
        size: The mark's half-height, in pixels.
        style: The mark's CSS classes.
    """
    if kind == "kept":
        h = size * 1.2
        fig.path([(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)], style, close=True)
    else:
        fig.path([(x, y - size), (x + size, y), (x, y + size), (x - size, y)], style,
                 close=True)  # fmt: skip


def _label(claim: list[dict]) -> str:
    """The claim's model and answer, for its row.

    Args:
        claim: The claim's route rows.
    """
    model = claim[0]["model"].split("/")[1]
    return f"{model}: '{claim[0]['answer'].strip()}'"


def ratios(rows: list[dict]) -> Figure:
    """Each kept prompt's route change over the corrupted prompt's, per claim.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The claim's own kept prompts appear first, then the test prompts.
    """
    found = claims(rows)
    top = max(abs(r["change"] / c[0]["change"]) for c in found for r in c[1:])
    fig = Figure(
        ["No kept prompt moves the answer by half as much",
         "as the corrupted prompt does"],
        ["Each mark is the route's patching change from one prompt that keeps the answer,",
         "over its change from the corrupted prompt (1.0). The grey lines are -0.5 and 0.5."],
        f"Across {len(found)} claims, the largest absolute ratio is {top:.2f}. "
        + "; ".join(f"{_label(c)}: corrupted change {c[0]['change']:.2f} nats" for c in found),
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 30, 470, 50 * len(found)), SPAN, (0, len(found)))
    panel.grid_x([-0.5, 0, 0.5, 1.0], 1)
    panel.vertical(0.5, "dip")
    panel.vertical(-0.5, "dip")
    for i, claim in enumerate(found):
        y = panel.y(len(found) - i - 0.5)
        fig.text(20, y + 4, _label(claim), "small")
        fig.dot(panel.x(1.0), y, 5, "ink ring")
        for j, (kind, _, colour) in enumerate(KINDS):
            for r in claim:
                if r["source"] == kind:
                    x = panel.x(r["change"] / claim[0]["change"])
                    _mark(fig, kind, x, y + (j - 0.5) * 12, 5, f"f{colour} ring m{j}")
    fig.motion += reveal("m0", 10, CYCLE) + reveal("m1", 50, CYCLE)
    panel.x_title("route change from the prompt / route change from the corrupted prompt")
    y = panel.top + panel.height + 52
    x = 20.0
    fig.dot(x + 5, y - 4, 5, "ink")
    fig.text(x + 15, y, "corrupted prompt", "small")
    x += 30 + 6.0 * len("corrupted prompt")
    for kind, label, colour in KINDS:
        _mark(fig, kind, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 30 + 6.0 * len(label)
    fig.bottom = y
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"ratios.svg": ratios(rows)}
