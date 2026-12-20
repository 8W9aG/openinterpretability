"""The figure of the fixed answers in papers/explanation-guided-fixes/README.md (#5240).

Its rows come from ``scripts/fixed_answers.py``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

FIXED_LEAST = 9  # a head gets a row when it is a top unit of this many prompts, on either side


def fixed_answer(rows: list[dict]) -> Figure:
    """How many answers each head carries, before and after the fix (#5240).

    Args:
        rows: The paper's results, with ``fixed_answer`` rows.

    Returns:
        The figure: one row per head, an open circle before and a filled diamond after.
    """
    got = [r for r in rows if r["table"] == "fixed_answer"]
    summary = next(r for r in got if r["unit"] == "summary")
    heads = [r for r in got if r is not summary and max(r["before"], r["after"]) >= FIXED_LEAST]
    total, n = summary["prompts"], len(heads)
    fig = Figure(
        [f"After the fix, {heads[0]['after']} of {total} answers run through one head that "
         "the fix edits"],
        ["Each row is an attention head. The marks count the prompts that have it among their "
         "five strongest units.",
         "The fix edits the heads marked \u201cedited\u201d."],
        "; ".join(f"head {r['unit'][1:].replace('/H', '.')}"
                  f"{' (edited)' if r['edited'] else ''}: {r['before']} before, "
                  f"{r['after']} after" for r in heads),
    )  # fmt: skip
    panel = Panel(fig, (150, fig.body_top + 20, 540, 26 * n), (0, total), (0, n))
    panel.grid_x([0, 10, 20, 30, 40, 50], 0)
    panel.x_title("prompts (of 50)")
    for i, r in enumerate(heads):
        y = panel.y(n - i - 0.5)
        name = r["unit"][1:].replace("/H", ".")
        fig.text(20, y + 4, f"{name}  edited" if r["edited"] else name, "small")
        fig.line(panel.x(r["before"]), y, panel.x(r["after"]), y, "line sneutral")
        _shape(fig, "circle", panel.x(r["before"]), y, 5, "open sc1")
        _shape(fig, "diamond", panel.x(r["after"]), y, 5, "fc2 ring")
    y = panel.top + panel.height + 58
    legend = ((20, "circle", "open sc1", "before the fix (the wrong copy)"),
              (280, "diamond", "fc2 ring", "after the fix (the right unit)"))  # fmt: skip
    for x, shape, style, name in legend:
        _shape(fig, shape, x + 5, y - 4, 5, style)
        fig.text(x + 17, y, name, "small")
    fig.bottom = y
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the figure by its file name.

    Args:
        rows: The paper's results, with ``fixed_answer`` rows.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"fixed-answer.svg": fixed_answer(rows)}
