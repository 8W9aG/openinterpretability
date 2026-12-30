"""Figures for papers/spectral-cut-keep/README.md, from its results.jsonl (#7491).

Draws three figures:

* ``tradeoff.svg`` (animated build-up): explanations kept against KL divergence from the
  instruct model across all six condition groups.
* ``spectrum.svg``: DG-Hard kept rank share and Frobenius norm share by matrix type and by
  transformer layer.
* ``flips.svg``: pole-by-pole failure matrix across all 14 poles that fail in any condition.
"""

from __future__ import annotations

from figure_motion import counter, reveal
from figure_svg import Figure, Panel

CYCLE = "10s"

# Shared condition styles across figures: distinct shapes and colours so no point relies on
# colour alone.
CONDITION_STYLES = {
    "instruct": ("circle", "fc1 ring", "sc1", "instruct (full Δ)"),
    "weight_average": ("square", "open sc1", "sc1", "weight average (α = 0.5)"),
    "dg_hard": ("diamond", "fc3 ring", "sc3", "DG-Hard"),
    "bulk_only": ("circle", "open sc3", "sc3", "dropped bulk"),
    "random_cut": ("tri_up", "fc2 ring", "sc2", "random cut (3 seeds)"),
    "random_cut_matched_norm": ("tri_down", "open sc2", "sc2", "norm-matched random cut (3 seeds)"),
}

# Build-up stages for Figure 1: each stage adds one group of conditions.
TRADEOFF_STAGES = (
    ("instruct", "1/5 instruct"),
    ("weight_average", "2/5 + weight average"),
    ("dg_hard", "3/5 + DG-Hard"),
    ("bulk_only", "4/5 + dropped bulk"),
    ("random", "5/5 + random cuts"),
)

# Short labels for Figure 3 columns, in paper order.
FLIP_COLUMNS = (
    ("instruct", None, "inst", "fc1"),
    ("dg_hard", None, "DG", "fc3"),
    ("weight_average", None, "avg", "fc1"),
    ("bulk_only", None, "bulk", "fc3"),
    ("random_cut", 0, "r0", "fc2"),
    ("random_cut", 1, "r1", "fc2"),
    ("random_cut", 2, "r2", "fc2"),
    ("random_cut_matched_norm", 0, "m0", "fc2"),
    ("random_cut_matched_norm", 1, "m1", "fc2"),
    ("random_cut_matched_norm", 2, "m2", "fc2"),
)


def _draw_mark(fig: Figure, shape: str, x: float, y: float, size: float, style: str) -> None:
    """Draw one condition marker at ``(x, y)`` with a distinct geometric shape.

    Args:
        fig: Target figure.
        shape: One of ``circle``, ``square``, ``diamond``, ``tri_up`` or ``tri_down``.
        x: Horizontal centre in pixels.
        y: Vertical centre in pixels.
        size: Marker radius in pixels.
        style: CSS classes for the marker.
    """
    if shape == "circle":
        fig.dot(x, y, size, style)
    elif shape == "square":
        fig.bar(x - size, y - size, 2 * size, 2 * size, style)
    elif shape == "diamond":
        h = size * 1.25
        fig.path([(x, y - h), (x + h, y), (x, y + h), (x - h, y)], style, close=True)
    elif shape == "tri_up":
        h = size * 1.2
        fig.path([(x, y - h), (x + h, y + h * 0.85), (x - h, y + h * 0.85)], style, close=True)
    else:
        h = size * 1.2
        fig.path([(x, y + h), (x + h, y - h * 0.85), (x - h, y - h * 0.85)], style, close=True)


def _condition_rows(rows: list[dict]) -> list[dict]:
    """Return ``condition_stats`` rows in results order.

    Args:
        rows: Rows of ``papers/spectral-cut-keep/results.jsonl``.
    """
    return [r for r in rows if r.get("table") == "condition_stats"]


def tradeoff(rows: list[dict]) -> Figure:  # long-function: builds full animated SVG figure
    """Explanations kept against KL divergence from the instruct model across conditions.

    Animated build-up reveals each experimental arm in sequence over a 10-second loop,
    holding the full figure at rest.

    Args:
        rows: Rows of ``papers/spectral-cut-keep/results.jsonl``.

    Returns:
        Animated SVG figure.
    """
    cstats = _condition_rows(rows)
    by_cond = {(r["condition"], r["seed"]): r for r in cstats}
    inst = by_cond[("instruct", None)]
    avg = by_cond[("weight_average", None)]
    dg = by_cond[("dg_hard", None)]
    bulk = by_cond[("bulk_only", None)]
    rc = [r for r in cstats if r["condition"] == "random_cut"]
    rcm = [r for r in cstats if r["condition"] == "random_cut_matched_norm"]
    total = inst["reproduced"]

    fig = Figure(
        [
            "DG-Hard keeps the instruct model's behaviour and its broken explanations,",
            "whereas the dropped bulk breaks few",
        ],
        [
            f"Explanations kept (of {total}, with 95% Wilson intervals) against corpus KL "
            "divergence from",
            "the instruct model (2,048 tokens). Lower KL divergence is closer to instruct; "
            "conditions appear in five steps.",
        ],
        f"Scatter plot of explanations kept (of {total}) against KL from the instruct model. "
        f"Instruct keeps {inst['keeps']} at KL 0; DG-Hard keeps {dg['keeps']} at KL "
        f"{dg['kl_from_instruct']:.4f}; weight average keeps {avg['keeps']} at KL "
        f"{avg['kl_from_instruct']:.4f}; dropped bulk keeps {bulk['keeps']} at KL "
        f"{bulk['kl_from_instruct']:.4f}; random cuts keep "
        f"{min(r['keeps'] for r in rc)}-{max(r['keeps'] for r in rc)} and norm-matched random "
        f"cuts keep {min(r['keeps'] for r in rcm)}-{max(r['keeps'] for r in rcm)}.",
    )

    panel = Panel(fig, (82, fig.body_top + 36, 628, 250), (-0.002, 0.055), (100, 121.5))
    panel.grid_x([0.0, 0.01, 0.02, 0.03, 0.04, 0.05], 2)
    panel.grid_y([100, 105, 110, 115, 120], 0)
    panel.x_title("KL divergence from instruct model (nats, 2,048 corpus tokens)")
    fig.text(panel.left, panel.top - 10, f"explanations kept (of {total})", "small", "start")
    panel.horizontal(total, "dip")
    panel.horizontal(inst["keeps"], "grid")
    fig.text(
        panel.left + panel.width - 4,
        panel.y(total) - 5,
        f"base ({total})",
        "small",
        "end",
    )
    fig.text(
        panel.left + panel.width - 4,
        panel.y(inst["keeps"]) + 12,
        f"instruct ({inst['keeps']})",
        "small",
        "end",
    )

    starts = [4.0, 20.0, 38.0, 56.0, 74.0]
    stage_classes = []
    for i, ((_key, _label), at) in enumerate(zip(TRADEOFF_STAGES, starts, strict=True)):
        cls = f"st{i}"
        fig.motion += reveal(cls, at, CYCLE)
        stage_classes.append(cls)
    for (ccls, css), (_key, label) in zip(
        counter("cnt", starts, CYCLE), TRADEOFF_STAGES, strict=True
    ):
        fig.motion += css
        fig.text(panel.left + panel.width, panel.top - 10, label, f"small {ccls}", "end")

    # Direct callout offsets (dx, dy, anchor, text, abs_y) tuned so no labels collide.
    dg_hi_y = panel.y(dg["keep_ci95"][1] * total) - 7
    callouts = {
        ("instruct", None): (10, 4, "start", f"instruct ({inst['keeps']})", None),
        ("weight_average", None): (10, 4, "start", f"weight average ({avg['keeps']})", None),
        ("dg_hard", None): (0, 0, "middle", f"DG-Hard ({dg['keeps']})", dg_hi_y),
        ("bulk_only", None): (-10, 4, "end", f"dropped bulk ({bulk['keeps']})", None),
    }
    stage_for = {
        "instruct": stage_classes[0],
        "weight_average": stage_classes[1],
        "dg_hard": stage_classes[2],
        "bulk_only": stage_classes[3],
        "random_cut": stage_classes[4],
        "random_cut_matched_norm": stage_classes[4],
    }

    for row in cstats:
        cond = row["condition"]
        shape, mark_cls, stroke_cls, _ = CONDITION_STYLES[cond]
        scls = stage_for[cond]
        x = panel.x(row["kl_from_instruct"])
        y = panel.y(row["keeps"])
        lo, hi = row["keep_ci95"]
        fig.line(
            x,
            panel.y(lo * total),
            x,
            panel.y(hi * total),
            f"range {stroke_cls} soft {scls}",
        )
        _draw_mark(fig, shape, x, y, 5.0, f"{mark_cls} {scls}")
        key = (cond, row["seed"])
        if key in callouts:
            dx, dy, anchor, text, abs_y = callouts[key]
            ty = abs_y if abs_y is not None else y + dy
            fig.text(x + dx, ty, text, f"small ink {scls}", anchor)

    # Compact two-row legend below x-axis.
    leg_y1 = panel.top + panel.height + 56
    leg_y2 = leg_y1 + 20
    leg_items = list(CONDITION_STYLES.items())
    for row_idx, group in enumerate((leg_items[:3], leg_items[3:])):
        y = leg_y1 if row_idx == 0 else leg_y2
        x = 24.0
        for _cond, (shape, mark_cls, _stroke, label) in group:
            _draw_mark(fig, shape, x + 5, y - 4, 4.5, mark_cls)
            fig.text(x + 15, y, label, "small")
            x += 238.0
    fig.bottom = leg_y2 + 12
    return fig


def spectrum(rows: list[dict]) -> Figure:  # long-function: builds full two-panel SVG figure
    """Kept rank share and Frobenius norm share of DG-Hard by matrix type and layer.

    Args:
        rows: Rows of ``papers/spectral-cut-keep/results.jsonl``.

    Returns:
        Two-panel SVG figure.
    """
    types = sorted(
        (r for r in rows if r.get("table") == "by_type"),
        key=lambda r: r["norm_share"],
        reverse=True,
    )
    layers = sorted(
        (r for r in rows if r.get("table") == "by_layer" and r["layer"] is not None),
        key=lambda r: r["layer"],
    )
    in_scope = [r for r in rows if r.get("table") == "matrix" and r.get("in_scope")]
    kept_total = sum(r["kept_rank"] for r in in_scope)
    full_total = sum(r["full_rank"] for r in in_scope)
    rank_pct = 100.0 * kept_total / full_total
    norm_pct = 100.0 * (
        (sum(r["kept_norm"] ** 2 for r in in_scope) / sum(r["delta_norm"] ** 2 for r in in_scope))
        ** 0.5
    )

    fig = Figure(
        [
            f"DG-Hard keeps {rank_pct:.1f}% of singular directions and {norm_pct:.1f}% of the "
            "change's norm,",
            "peaking in attention and mid-depth layers",
        ],
        [
            "Top: pooled Frobenius norm share (filled circles) and kept rank share (open squares) "
            "by",
            "matrix type. Bottom: attention and MLP Frobenius norm shares and kept rank share "
            "across layers 0-27.",
        ],
        f"Two-panel figure of DG-Hard retention across {len(in_scope)} matrices. Overall kept "
        f"rank is {kept_total} of {full_total} ({rank_pct:.1f}%) and norm share is "
        f"{norm_pct:.1f}%. By matrix type, norm share runs from "
        f"{types[-1]['matrix_type']} ({100 * types[-1]['norm_share']:.1f}%) to "
        f"{types[0]['matrix_type']} ({100 * types[0]['norm_share']:.1f}%). Across layers 0-27, "
        "retention dips at layers 3-4 and peaks at layers 15-17.",
    )

    # Top panel: matrix types (horizontal lollipop / dumbbell for rank vs norm share).
    top_y = fig.body_top + 28
    fig.text(20, top_y - 6, "By matrix type (pooled across layers)", "head")
    p_top = Panel(fig, (130, top_y + 8, 560, 175), (0.0, 100.0), (0, len(types)))
    p_top.grid_x([0, 20, 40, 60, 80, 100], 0)
    p_top.x_title("share kept by DG-Hard (%)")
    for i, r in enumerate(types):
        y = p_top.y(len(types) - i - 0.5)
        rk = 100.0 * r["rank_share"]
        nm = 100.0 * r["norm_share"]
        fig.text(p_top.left - 12, y + 4, r["matrix_type"], "small", "end")
        fig.line(p_top.x(rk), y, p_top.x(nm), y, "range sneutral soft")
        _draw_mark(fig, "square", p_top.x(rk), y, 4.0, "open sc3")
        _draw_mark(fig, "circle", p_top.x(nm), y, 4.5, "fc1 ring")
        fig.text(p_top.x(nm) + 8, y + 4, f"{nm:.1f}%", "small ink", "start")
        fig.text(p_top.x(rk) - 8, y + 4, f"{rk:.1f}%", "small", "end")

    # Legend between panels.
    mid_leg_y = p_top.top + p_top.height + 52
    _draw_mark(fig, "circle", 135, mid_leg_y - 4, 4.5, "fc1 ring")
    fig.text(145, mid_leg_y, "Frobenius norm share", "small")
    _draw_mark(fig, "square", 335, mid_leg_y - 4, 4.0, "open sc3")
    fig.text(345, mid_leg_y, "kept rank share", "small")

    # Bottom panel: by layer (0..27).
    bot_head_y = mid_leg_y + 30
    fig.text(
        20,
        bot_head_y,
        "By transformer layer (attention vs MLP Frobenius norm share, and kept rank share)",
        "head",
    )
    p_bot = Panel(fig, (82, bot_head_y + 28, 628, 190), (-0.5, 27.5), (0.0, 100.0))
    p_bot.grid_x([0, 5, 10, 15, 20, 25, 27], 0)
    p_bot.grid_y([0, 20, 40, 60, 80, 100], 0)
    p_bot.x_title("transformer layer")
    fig.text(p_bot.left, p_bot.top - 6, "share kept (%)", "small", "start")

    xs = [float(r["layer"]) for r in layers]
    attn_y = [100.0 * r["attn_norm_share"] for r in layers]
    mlp_y = [100.0 * r["mlp_norm_share"] for r in layers]
    rank_y = [100.0 * r["rank_share"] for r in layers]

    p_bot.curve(xs, attn_y, "line sc1")
    p_bot.curve(xs, mlp_y, "line sc2")
    p_bot.curve(xs, rank_y, "line sc3")
    for x, ay, my, ry in zip(xs, attn_y, mlp_y, rank_y, strict=True):
        _draw_mark(fig, "circle", p_bot.x(x), p_bot.y(ay), 3.0, "fc1 ring")
        _draw_mark(fig, "tri_up", p_bot.x(x), p_bot.y(my), 3.2, "fc2 ring")
        _draw_mark(fig, "square", p_bot.x(x), p_bot.y(ry), 2.8, "open sc3")

    # Inline series labels at right edge / clear positions.
    fig.text(
        p_bot.x(17),
        p_bot.y(attn_y[17]) - 9,
        "attention Frobenius norm share",
        "small ink",
        "middle",
    )
    fig.text(
        p_bot.x(17), p_bot.y(mlp_y[17]) - 10, "MLP Frobenius norm share", "small ink", "middle"
    )
    fig.text(p_bot.x(17), p_bot.y(rank_y[17]) - 9, "kept rank share", "small ink", "middle")

    fig.bottom = p_bot.top + p_bot.height + 44
    return fig


def _short_pole(slug: str) -> str:
    """Short pole label like ``L14/N7681-`` from ``Qwen--Qwen2.5-1.5B/L14/N7681-negative``.

    Args:
        slug: Full experiment unit slug.
    """
    rest = slug.split("/", 1)[1]
    return rest.replace("-positive", "+").replace("-negative", "−")


def flips(rows: list[dict]) -> Figure:  # long-function: builds full pole-by-condition SVG grid
    """Pole-by-pole failure matrix across all poles that fail in at least one condition.

    Args:
        rows: Rows of ``papers/spectral-cut-keep/results.jsonl``.

    Returns:
        Grid SVG figure.
    """
    cstats = _condition_rows(rows)
    by_cond = {(r["condition"], r["seed"]): set(r["flipped"]) for r in cstats}
    base_rows = {r["slug"]: r["readings"] for r in rows if r.get("table") == "base"}
    inst_flips = by_cond[("instruct", None)]
    dg_flips = by_cond[("dg_hard", None)]
    all_flips = set().union(*by_cond.values())

    def margin_of(slug: str) -> float:
        """Distance above the nearer review threshold on the base model.

        Args:
            slug: Pole slug present in ``base_rows``.
        """
        rd = base_rows[slug]
        return min(rd["specificity"] - 0.80, rd["sensitivity"] - 0.60)

    def sort_key(slug: str) -> tuple[int, float, str]:
        """Group: instruct+DG first, instruct-only recovered next, other-only last.

        Args:
            slug: Pole slug to sort.
        """
        if slug in inst_flips and slug in dg_flips:
            group = 0
        elif slug in inst_flips:
            group = 1
        else:
            group = 2
        return (group, margin_of(slug), slug)

    slugs = sorted(all_flips, key=sort_key)
    in_dg_and_inst = len(dg_flips & inst_flips)

    fig = Figure(
        [
            "Every explanation broken by DG-Hard is also broken by instruction tuning,",
            "and most sit near a review threshold",
        ],
        [
            f"All {len(slugs)} poles (of 120) that fail in any condition, ordered by group and "
            "base margin (m) above",
            "the nearer review threshold. Filled cells with × fail; r0-r2 are random cuts and "
            "m0-m2 are norm-matched.",
        ],
        f"Grid of {len(slugs)} failing poles across 10 conditions. All {in_dg_and_inst} of "
        f"{len(dg_flips)} DG-Hard failures are among instruct's {len(inst_flips)} failures; "
        f"DG-Hard recovers {len(inst_flips - dg_flips)} and breaks 0 new poles.",
    )

    cell_w, cell_h, gap_x, gap_y = 32, 19, 10, 5
    left, top = 210, fig.body_top + 46

    for j, (_cond, _seed, label, _fill) in enumerate(FLIP_COLUMNS):
        cx = left + j * (cell_w + gap_x) + cell_w / 2
        fig.text(cx, top - 12, label, "small ink", "middle")

    # Subtle group dividers between instruct+DG, recovered, and non-instruct groups.
    group_counts = [
        sum(1 for s in slugs if s in inst_flips and s in dg_flips),
        sum(1 for s in slugs if s in inst_flips and s not in dg_flips),
    ]
    row_y = top
    for i, slug in enumerate(slugs):
        if i in (group_counts[0], group_counts[0] + group_counts[1]):
            row_y += 8
            fig.line(
                20,
                row_y - 5,
                left + len(FLIP_COLUMNS) * (cell_w + gap_x) - gap_x,
                row_y - 5,
                "grid",
            )
        m = margin_of(slug)
        label = f"{_short_pole(slug)}  (m={m:.2f})"
        fig.text(left - 12, row_y + cell_h - 5, label, "small", "end")
        for j, (cond, seed, _col, fill_cls) in enumerate(FLIP_COLUMNS):
            x = left + j * (cell_w + gap_x)
            failed = slug in by_cond[(cond, seed)]
            fig.bar(x, row_y, cell_w, cell_h, fill_cls if failed else "fwash")
            if failed:
                fig.text(
                    x + cell_w / 2,
                    row_y + cell_h - 5,
                    "×",
                    "small ring",
                    "middle",
                )
        row_y += cell_h + gap_y

    # Right-side / bottom group annotations.
    leg_y = row_y + 14
    fig.text(
        20,
        leg_y,
        "Top 8: fail under both instruct and DG-Hard. Middle 3: recovered by DG-Hard. "
        "Bottom 3: pass under instruct and DG-Hard.",
        "small",
    )
    fig.bottom = leg_y + 14
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return all figures for ``papers/spectral-cut-keep/`` by file name.

    Args:
        rows: Rows of ``papers/spectral-cut-keep/results.jsonl``.

    Returns:
        Mapping from SVG filename to :class:`Figure`.
    """
    return {
        "tradeoff.svg": tradeoff(rows),
        "spectrum.svg": spectrum(rows),
        "flips.svg": flips(rows),
    }
