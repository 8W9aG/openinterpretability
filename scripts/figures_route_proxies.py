"""The figure of the route-checked proxies, in papers/explanation-guided-fixes (#5240, exp. 3).

Its rows come from ``scripts/route_checked_proxies.py``, copied into the paper's results with
the table names ``route_proxies`` and ``route_proxies_difference``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

ORDER = (  # the arms' rows, top to bottom: the name, its label, its mark and its style
    ("original", "original questions", "square", "fc2 ring"),
    ("checked", "proxies, route above null", "circle", "fc1 ring"),
    ("strict", "proxies, route as near as originals", "diamond", "fc1 ring"),
    ("unchecked", "proxies, no check", "triangle", "open sneutral"),
)
SETS = (  # the test sets, top to bottom: the name and its panel's head
    ("originals", "the 155 original questions"),
    ("train_facts_reworded", "original facts, 7 held-out wordings"),
    ("new_facts_reworded", "new facts, 7 held-out wordings"),
    ("heldout", "new facts, original wording"),
)
ROW = 26  # pixels for each arm's row


def route_proxies(rows: list[dict]) -> Figure:
    """The share of wrong copies that each fit set's corrector fixes, on each test set.

    Args:
        rows: The paper's results, with ``route_proxies`` rows.

    Returns:
        The figure: one panel per test set, one row per arm, its share with a 95% interval.
    """
    arms = {r["arm"]: r for r in rows if r["table"] == "route_proxies"}
    checked, unchecked = arms["checked"], arms["unchecked"]
    s = "originals"
    fig = Figure(
        [f"Route-checked proxies fix {checked[s + '_fixed']:.2f} of the original questions, "
         f"unchecked proxies {unchecked[s + '_fixed']:.2f}"],
        ["One corrector after the last layer, fitted on each set. Two seeds are pooled; "
         "the bars are 95% bootstrap intervals.",
         "At the right: the share fixed, and the share of right copies that the fit breaks."],
        "; ".join(f"{head}: " + ", ".join(f"{label} {arms[k][name + '_fixed']:.3f}"
                                          for k, label, _, _ in ORDER)
                  for name, head in SETS),
    )  # fmt: skip
    top = fig.body_top + 20
    n = len(ORDER)
    for name, head in SETS:
        panel = Panel(fig, (260, top + 18, 370, ROW * n), (0, 1), (0, n))
        panel.head(head)
        panel.grid_x([0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
        for i, (k, label, shape, style) in enumerate(ORDER):
            r, y = arms[k], panel.y(n - i - 0.5)
            fig.text(20, y + 4, label, "small")
            fig.line(panel.x(r[name + "_low"]), y, panel.x(r[name + "_high"]), y,
                     "line sneutral")  # fmt: skip
            _shape(fig, shape, panel.x(r[name + "_fixed"]), y, 5, style)
            fig.text(650, y + 4, f"{r[name + '_fixed']:.2f} | broken {r['right_broken']:.2f}",
                     "small")  # fmt: skip
        top = panel.top + panel.height + 30
    panel.x_title("share of wrong copies fixed")
    fig.bottom = top + 30
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"route-proxies.svg": route_proxies(rows)}
