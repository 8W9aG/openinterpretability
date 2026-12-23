"""The figure of the keys in front of one corrector, in papers/explanation-guided-fixes (#5240).

Its rows come from ``scripts/key_genericity.py``, copied into the paper's results with the
table names ``key_genericity`` and ``key_genericity_difference``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

ORDER = (  # the keys' rows, top to bottom: the name, its label, its mark and its style
    ("open", "no key", "square", "open sneutral"),
    ("exact", "exact text", "triangle", "open sc2"),
    ("template", "template", "square", "fc2 ring"),
    ("fact", "fact (subject → unit)", "circle", "fc1 ring"),
    ("mechanism", "copy mechanism", "diamond", "fc1 ring"),
    ("probe", "linear probe (arm I)", "circle", "open sneutral"),
)
SETS = (  # the wrong-copy test sets, top to bottom: the name, its panel's head and its wording
    ("heldout", "new facts, original wording", "original"),
    ("train_facts_reworded", "fitted facts, 13 new wordings", "reworded"),
    ("new_facts_reworded", "new facts, 13 new wordings", "reworded"),
)
ROW = 26  # pixels for each key's row


def key_genericity(rows: list[dict]) -> Figure:
    """The share of wrong copies that each key lets the corrector fix, on each test set.

    Args:
        rows: The paper's results, with ``key_genericity`` rows.

    Returns:
        The figure: one panel per test set, one row per key, its share with a 95% interval.
    """
    keys = {r["key"]: r for r in rows if r["table"] == "key_genericity"}
    fact, template = keys["fact"], keys["template"]
    s = "train_facts_reworded"
    fig = Figure(
        [f"The fact key fixes {fact[s + '_fixed']:.2f} of the fitted facts in new wordings, "
         f"the template key {template[s + '_fixed']:.2f}"],
        ["One corrector after the last layer, behind each key. The bars are 95% bootstrap "
         "intervals.",
         "At the right: the share fixed, and the share of right copies in the panel's "
         "wording that the key lets the corrector break."],
        "; ".join(f"{head}: " + ", ".join(f"{label} {keys[k][name + '_fixed']:.3f}"
                                          for k, label, _, _ in ORDER)
                  for name, head, _ in SETS),
    )  # fmt: skip
    top = fig.body_top + 20
    n = len(ORDER)
    for name, head, wording in SETS:
        panel = Panel(fig, (230, top + 18, 400, ROW * n), (0, 1), (0, n))
        panel.head(head)
        panel.grid_x([0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
        for i, (k, label, shape, style) in enumerate(ORDER):
            r, y = keys[k], panel.y(n - i - 0.5)
            fig.text(20, y + 4, label, "small")
            fig.line(panel.x(r[name + "_low"]), y, panel.x(r[name + "_high"]), y,
                     "line sneutral")  # fmt: skip
            _shape(fig, shape, panel.x(r[name + "_fixed"]), y, 5, style)
            broken = r[f"right_broken_{wording}"]
            fig.text(650, y + 4, f"{r[name + '_fixed']:.2f} | broken {broken:.2f}", "small")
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
    return {"key-genericity.svg": key_genericity(rows)}
