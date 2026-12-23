"""The figures of papers/reasoning-core/README.md, from its results.jsonl (#15322).

Encyclopedic / factual is the first colour (c1/sc1) and reasoning-core / reasoning is the
second colour (c2/sc2) in every figure.
"""

from __future__ import annotations

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "9s"

SHORT_NAME = {
    "EleutherAI/pythia-70m": "Pythia-70m",
    "openai-community/gpt2": "GPT-2 small",
    "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
}


def _short(model: str) -> str:
    """Return a short display label for a Hugging Face model identifier.

    Args:
        model: Full Hugging Face model identifier.
    """
    return SHORT_NAME.get(model, model.split("/")[-1])


def accumulation(rows: list[dict]) -> Figure:  # long-function: 2x2 animated multi-panel layout
    """Animated bottom-up component-union accumulation curves for reasoning vs. factual prompts.

    Shows the mean cumulative unique top-50 components across 200 random prompt orderings for
    all four models (2x2 small multiples). Each step reveals simultaneously across all panels.

    Args:
        rows: The paper's results.

    Returns:
        The animated figure.
    """
    circ = [r for r in rows if r.get("experiment") == "circuits"]
    n_prompts = len(circ[0]["reasoning"]["curve_all_50"])
    max_y = max(
        max(r["reasoning"]["curve_all_50"][-1], r["factual"]["curve_all_50"][-1]) for r in circ
    )
    y_top = 600.0 if max_y <= 600 else float(((int(max_y) // 100) + 1) * 100)

    alt = "; ".join(
        f"{_short(r['model'])}: reasoning {r['reasoning']['curve_all_50'][-1]:.0f} vs "
        f"factual {r['factual']['curve_all_50'][-1]:.0f} unique top-50 components"
        for r in circ
    )
    fig = Figure(
        [
            "Diverse reasoning prompts recruit larger component unions",
            "than factual prompts in all four models",
        ],
        [
            "Mean unique top-50 attributed components (heads and MLP poles) across 200 random",
            "prompt orderings of 24 reasoning prompts (orange) and 24 factual prompts (blue).",
        ],
        alt,
    )

    pw, ph = 290.0, 155.0
    col_x = (70.0, 420.0)
    row_y = (fig.body_top + 28.0, fig.body_top + 230.0)

    for idx, r in enumerate(circ[:4]):
        cx, cy = col_x[idx % 2], row_y[idx // 2]
        panel = Panel(fig, (cx, cy, pw, ph), (0, n_prompts), (0, y_top))
        panel.grid_y([0, 200, 400, 600], 0)
        panel.grid_x([0, 8, 16, 24], 0)
        fig.text(cx + pw / 2, cy - 8, _short(r["model"]), "small", anchor="middle")

        for key, cls in (("factual", "sc1"), ("reasoning", "sc2")):
            vals = [0.0] + list(r[key]["curve_all_50"])
            for step in range(1, len(vals)):
                fig.line(
                    panel.x(step - 1),
                    panel.y(vals[step - 1]),
                    panel.x(step),
                    panel.y(vals[step]),
                    f"curve {cls} p{step}",
                )
            end_v = vals[-1]
            dy = -5 if key == "reasoning" else 11
            fig.text(
                panel.x(n_prompts) + 4,
                panel.y(end_v) + dy,
                f"{end_v:.0f}",
                f"small p{n_prompts}",
            )

        if idx // 2 == 1:
            panel.x_title("prompts included")

    # Reveal every model's step together so accumulation slopes compare directly.
    for step in range(1, n_prompts + 1):
        fig.motion += reveal(f"p{step}", 5 + 85 * step / n_prompts, CYCLE)

    leg_y = row_y[1] + ph + 52.0
    x = 70.0
    for label, cls in (("factual prompts (24)", "sc1"), ("reasoning prompts (24)", "sc2")):
        fig.line(x, leg_y - 4, x + 20, leg_y - 4, f"curve {cls}")
        fig.text(x + 26, leg_y, label, "small")
        x += 190.0
    fig.bottom = leg_y + 6.0
    return fig


def taxonomy(rows: list[dict]) -> Figure:  # long-function: paired stacked-bar and AUC panels
    """Functional family shares by model and layer third, with weight-only CV AUC.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    tax = [r for r in rows if r.get("experiment") == "taxonomy"]
    pooled = next(r for r in rows if r.get("experiment") == "taxonomy_pooled")
    enc_pcts = [
        100.0
        * r["family_counts"]["encyclopedic"]
        / (r["family_counts"]["encyclopedic"] + r["family_counts"]["reasoning_core"])
        for r in tax
    ]
    lo, hi = min(enc_pcts), max(enc_pcts)
    alt = "; ".join(
        f"{_short(r['model'])}: {pct:.1f}% encyclopedic, "
        f"weights-plus-depth linear AUC {r['lr_auc']:.3f}"
        for r, pct in zip(tax, enc_pcts, strict=True)
    )
    fig = Figure(
        [
            f"Encyclopedic poles form {lo:.0f}% to {hi:.0f}% of explained neurons,",
            f"and weight statistics separate them at AUC {pooled['lr_auc']:.2f}",
        ],
        [
            "Left: share of explained poles in encyclopedic (blue) vs. reasoning-core (orange).",
            "Right: 5-fold cross-validated AUC from weight statistics and relative depth.",
        ],
        alt,
    )

    n = len(tax)
    row_h = 34.0
    top_y = fig.body_top + 28.0
    bar_h = 16.0

    # Left panel: 100% stacked horizontal bars
    left = Panel(fig, (130.0, top_y, 260.0, row_h * n), (0, 100), (0, n))
    left.grid_x([0, 25, 50, 75, 100], 0)
    fig.text(260.0, top_y - 10, "family share (%)", "small", anchor="middle")

    # Right panel: linear & quadratic CV AUC
    right = Panel(fig, (450.0, top_y, 240.0, row_h * n), (0.5, 0.8), (0, n))
    right.grid_x([0.5, 0.6, 0.7, 0.8], 1)
    right.vertical(0.5, "dip")
    fig.text(570.0, top_y - 10, "5-fold CV AUC (weights + depth)", "small", anchor="middle")

    for i, (r, enc_pct) in enumerate(zip(tax, enc_pcts, strict=True)):
        y_val = n - 0.5 - i
        ym = left.y(y_val)
        fig.text(122.0, ym + 4, _short(r["model"]), "small", anchor="end")

        x0 = left.x(0)
        x_mid = left.x(enc_pct)
        x1 = left.x(100)
        fig.bar(x0, ym - bar_h / 2, x_mid - x0, bar_h, "fc1")
        fig.bar(x_mid, ym - bar_h / 2, x1 - x_mid, bar_h, "fc2")
        fig.text(x0 + 4, ym + 4, f"{enc_pct:.0f}%", "bg")
        fig.text(x1 - 4, ym + 4, f"{100 - enc_pct:.0f}%", "bg", anchor="end")

        # Right panel dots: linear (fc1) and quadratic (fc2)
        xl = right.x(r["lr_auc"])
        xq = right.x(r["quad_auc"])
        fig.line(right.x(0.5), ym, xq, ym, "grid")
        fig.dot(xl, ym, 4.5, "fc1")
        fig.dot(xq, ym, 4.5, "fc2")
        fig.text(xq + 7, ym + 4, f"{r['quad_auc']:.2f}", "small")

    leg_y = top_y + row_h * n + 44.0
    fig.bar(130.0, leg_y - 10, 14, 10, "fc1")
    fig.text(149.0, leg_y - 1, "encyclopedic / linear AUC", "small")
    fig.bar(360.0, leg_y - 10, 14, 10, "fc2")
    fig.text(379.0, leg_y - 1, "reasoning-core / quadratic AUC", "small")
    fig.bottom = leg_y + 8.0
    return fig


def ablation(rows: list[dict]) -> Figure:  # long-function: three-panel ablation dot plot
    """Top-down family ablation deltas on ARC-Easy, LAMBADA, and 5% weight-triage ARC-Easy.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    abls = [r for r in rows if r.get("experiment") == "ablation"]
    alt_parts = []
    for r in abls:
        base_arc = r["arms"]["baseline"]["arc_easy_acc"]
        de = (r["arms"]["ablate_encyclopedic"]["arc_easy_acc"] - base_arc) * 100
        dc = (r["arms"]["ablate_reasoning_core"]["arc_easy_acc"] - base_arc) * 100
        alt_parts.append(
            f"{_short(r['model'])} (n={r['n_matched']}): "
            f"ARC delta encyc {de:+.1f} pp, core {dc:+.1f} pp"
        )
    alt = "; ".join(alt_parts)
    fig = Figure(
        [
            "Norm-matched family ablations shift ARC-Easy and LAMBADA",
            "by under two points, near or inside the random-control spread",
        ],
        [
            "Accuracy change from baseline (percentage points) for norm-matched explained",
            "encyclopedic (blue), reasoning-core (orange), and random (grey) poles, and 5% triage.",
        ],
        alt,
    )

    n = len(abls)
    row_h = 40.0
    top_y = fig.body_top + 30.0
    panels_spec = (
        ("ARC-Easy (explained)", 130.0, 175.0, (-4.0, 4.0), "arc_easy_acc", "arms"),
        ("LAMBADA (explained)", 335.0, 175.0, (-4.0, 4.0), "lambada_acc", "arms"),
        ("ARC-Easy (5% triage)", 540.0, 175.0, (-14.0, 4.0), "arc_easy_500_acc", "triage"),
    )

    # Plot verified-pole deltas beside 5% weight-triage deltas on one shared row per model.
    for title_txt, px, pw, xlim, metric, mode in panels_spec:
        panel = Panel(fig, (px, top_y, pw, row_h * n), xlim, (0, n))
        ticks = [-4, 0, 4] if xlim[0] == -4.0 else [-12, -6, 0]
        panel.grid_x(ticks, 0)
        panel.vertical(0.0, "dip")
        fig.text(px + pw / 2, top_y - 10, title_txt, "small", anchor="middle")

        for i, r in enumerate(abls):
            ym = panel.y(n - 0.5 - i)
            if px == 130.0:
                fig.text(122.0, ym + 4, _short(r["model"]), "small", anchor="end")

            if mode == "arms":
                base = r["arms"]["baseline"][metric]
                d_enc = (r["arms"]["ablate_encyclopedic"][metric] - base) * 100.0
                d_core = (r["arms"]["ablate_reasoning_core"][metric] - base) * 100.0
                r_deltas = [
                    (r["arms"][k][metric] - base) * 100.0
                    for k in r["arms"]
                    if k.startswith("ablate_random_")
                ]
                for rd in r_deltas:
                    fig.dot(panel.x(max(xlim[0], min(xlim[1], rd))), ym + 8, 3.0, "fneutral")
                fig.dot(panel.x(max(xlim[0], min(xlim[1], d_enc))), ym - 6, 4.5, "fc1")
                fig.dot(panel.x(max(xlim[0], min(xlim[1], d_core))), ym + 1, 4.5, "fc2")
            else:
                base = r["triage_5pct"]["baseline_arc_500_acc"]["arc_easy_500_acc"]
                d_enc = (r["triage_5pct"]["triage_encyclopedic_5pct"][metric] - base) * 100.0
                d_core = (r["triage_5pct"]["triage_reasoning_core_5pct"][metric] - base) * 100.0
                d_rand = (r["triage_5pct"]["triage_random_5pct"][metric] - base) * 100.0
                fig.dot(panel.x(max(xlim[0], min(xlim[1], d_rand))), ym + 8, 3.5, "fneutral")
                fig.dot(panel.x(max(xlim[0], min(xlim[1], d_enc))), ym - 6, 4.5, "fc1")
                fig.dot(panel.x(max(xlim[0], min(xlim[1], d_core))), ym + 1, 4.5, "fc2")

    leg_y = top_y + row_h * n + 46.0
    for lx, cls, label in (
        (130.0, "fc1", "ablate encyclopedic"),
        (310.0, "fc2", "ablate reasoning-core"),
        (500.0, "fneutral", "ablate random control"),
    ):
        fig.dot(lx, leg_y - 4, 4.5, cls)
        fig.text(lx + 10, leg_y, label, "small")
    fig.bottom = leg_y + 8.0
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return all figures for ``papers/reasoning-core/``.

    Args:
        rows: Parsed JSONL result rows from ``results.jsonl``.
    """
    return {
        "accumulation.svg": accumulation(rows),
        "taxonomy.svg": taxonomy(rows),
        "ablation.svg": ablation(rows),
    }
