"""The figure of the gates in front of one corrector, in papers/explanation-guided-fixes (#5240).

Its rows come from ``scripts/mechanism_gate_fix.py``, copied into the paper's results with
the table names ``gate_fix`` and ``gate_fix_null``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

ORDER = (  # the gates' rows, top to bottom: the name, its label, its mark and its style
    ("open", "no gate", "square", "open sneutral"),
    ("text", "linear probe (arm I's gate)", "circle", "fc1 ring"),
    ("mechanism", "copy heads + subject cosine", "diamond", "fc2 ring"),
    ("attention_only", "copy heads' attention only", "triangle", "open sc2"),
)


def gate_fix(rows: list[dict]) -> Figure:
    """The share of held-out wrong copies that each gate lets the corrector fix (#5240).

    Args:
        rows: The paper's results, with ``gate_fix`` and ``gate_fix_null`` rows.

    Returns:
        The figure: one row per gate, its share with a 95% interval, and the null's band.
    """
    gates = {r["gate"]: r for r in rows if r["table"] == "gate_fix"}
    null = next(r for r in rows if r["table"] == "gate_fix_null")
    text, mech = gates["text"], gates["mechanism"]
    top = max(r["fixed_high"] for r in gates.values())
    span = 0.1 * (int(top * 10) + 1)
    n = len(ORDER) + 1
    fig = Figure(
        [f"The mechanism gate lets the corrector fix {mech['fixed']:.2f} of held-out wrong "
         f"copies, the linear probe {text['fixed']:.2f}"],
        ["One corrector after the last layer, behind each gate. The bars are 95% bootstrap "
         "intervals.",
         f"The last row is {null['directions']} random-direction gates: the median and the "
         "95th percentile."],
        "; ".join(f"{label}: {gates[g]['fixed']:.3f} ({gates[g]['fixed_low']:.3f} to "
                  f"{gates[g]['fixed_high']:.3f})" for g, label, _, _ in ORDER)
        + f"; random directions: median {null['fixed_median']:.3f}, "
          f"95th percentile {null['fixed_95']:.3f}",
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 20, 460, 34 * n), (0, span), (0, n))
    ticks = [round(0.1 * i, 1) for i in range(int(round(span * 10)) + 1)]
    panel.grid_x(ticks, 1)
    panel.x_title("share of 700 held-out wrong copies fixed")
    for i, (g, label, shape, style) in enumerate(ORDER):
        r, y = gates[g], panel.y(n - i - 0.5)
        fig.text(20, y + 4, label, "small")
        fig.line(panel.x(r["fixed_low"]), y, panel.x(r["fixed_high"]), y, "line sneutral")
        _shape(fig, shape, panel.x(r["fixed"]), y, 5, style)
        fig.text(panel.x(r["fixed_high"]) + 10, y + 4, f"{r['fixed']:.2f}", "small")
    y = panel.y(0.5)
    fig.text(20, y + 4, "random directions (null)", "small")
    fig.line(panel.x(0), y, panel.x(null["fixed_95"]), y, "line sneutral")
    fig.line(panel.x(null["fixed_95"]), y - 6, panel.x(null["fixed_95"]), y + 6, "line sneutral")
    _shape(fig, "circle", panel.x(null["fixed_median"]), y, 3, "fneutral")
    fig.text(panel.x(null["fixed_95"]) + 10, y + 4, f"95th percentile {null['fixed_95']:.3f}",
             "small")  # fmt: skip
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"gate-fix.svg": gate_fix(rows)}
