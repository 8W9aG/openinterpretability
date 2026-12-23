"""The figure of the knowledge/reasoning split, in papers/explanation-guided-fixes (#5240, exp. 4).

Its rows come from ``scripts/knowledge_reasoning_split.py``, copied into the paper's results
with the table names ``split_fixed``, ``split_difference``, ``split_null`` and
``split_verdict``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

ARMS = (  # the arms' panels, left to right: the arm, its head, and the type that chooses it
    ("F", "F: fact edit (MEMIT)", "knowledge"),
    ("A", "A: copy heads", "reasoning"),
    ("S", "S: MEMIT + early heads", "both"),
    ("C", "C: every MLP", None),
)
TYPES = (  # the rows, top to bottom: the type, its label, its mark and its style
    ("knowledge", "knowledge", "triangle", "fc1 ring"),
    ("reasoning", "reasoning", "circle", "fc2 ring"),
    ("both", "both", "square", "open sneutral"),
)
SET = "heldout"  # the 700 held-out wrong copies in the original wording
ROW = 26  # pixels for each type's row
WIDTH = 120  # pixels for each arm's panel


def knowledge_split(rows: list[dict]) -> Figure:
    """The share of held-out wrong copies that each arm fixes, by the prompt's type.

    Args:
        rows: The paper's results, with ``split_fixed`` rows.

    Returns:
        The figure: one panel per arm, one row per type, the share with a 95% interval.
    """
    cells = {(r["arm"], r["type"]): r for r in rows
             if r["table"] == "split_fixed" and r["set"] == SET}  # fmt: skip
    f_k, a_k = cells[("F", "knowledge")]["share"], cells[("A", "knowledge")]["share"]
    typed, stack = cells[("typed", "all")]["share"], cells[("S", "all")]["share"]
    fig = Figure(
        [f"The fact edit fixes {f_k:.2f} of the knowledge failures, the copy-head fix {a_k:.2f}"],
        ["700 held-out wrong copies, typed by the base model's tests (#5238 §4). "
         "The bars are 95% bootstrap intervals.",
         f"A ring marks the arm that each type chooses. The typed fix gets {typed:.2f}, "
         f"the stack S on every prompt {stack:.2f}."],
        "; ".join(f"{head}: " + ", ".join(f"{label} {cells[(arm, t)]['share']:.3f}"
                                          for t, label, _, _ in TYPES)
                  for arm, head, _ in ARMS),
    )  # fmt: skip
    top = fig.body_top + 20
    n = len(TYPES)
    for i, (_, label, _, _) in enumerate(TYPES):
        fig.text(20, top + 18 + ROW * (i + 0.5) + 4, label, "small")
    for j, (arm, head, chosen) in enumerate(ARMS):
        panel = Panel(fig, (110 + j * (WIDTH + 30), top + 18, WIDTH, ROW * n), (0, 1), (0, n))
        panel.head(head)
        panel.grid_x([0, 0.5, 1.0], 1)
        for i, (t, _, shape, style) in enumerate(TYPES):
            r, y = cells[(arm, t)], panel.y(n - i - 0.5)
            if t == chosen:  # the ring first, so that the type's mark stays on top of it
                fig.dot(panel.x(r["share"]), y, 10, "open sneutral")
            fig.line(panel.x(r["low"]), y, panel.x(r["high"]), y, "line sneutral")
            _shape(fig, shape, panel.x(r["share"]), y, 5, style)
        panel.x_title("share fixed")
    fig.bottom = top + 18 + ROW * n + 60
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"knowledge-split.svg": knowledge_split(rows)}
