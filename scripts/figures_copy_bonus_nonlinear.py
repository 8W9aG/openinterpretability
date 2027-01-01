"""Data-driven figures for papers/nonlinear-joint-copy-gate (#16298).

Every series is distinguished by line style, marker shape and direct labels, never colour alone.
"""

from __future__ import annotations

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

STYLE = (
    ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}"
    ".open{fill:none;stroke-width:1.6}.thin{stroke-width:1;opacity:.55}"
)
CYCLE = "8s"
HOLD_FROM = 80
MODEL_LABELS = (
    ("EleutherAI/pythia-70m", "Pythia-70m"),
    ("openai-community/gpt2", "GPT-2"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
)
AUROC_ARMS = (
    ("linear_fixed:missed_copy:dist_features", "Lin. dist"),
    ("linear_fixed:missed_copy:dist_scope", "Lin. scope"),
    ("mlp_fixed:missed_copy:dist_scope", "MLP scope"),
    ("linear_fixed:missed_copy:combined_scope", "Lin. comb."),
    ("mlp_fixed:missed_copy:combined_scope", "MLP comb."),
)
BENCH_ARMS = (
    ("linear_fixed:missed_copy:dist_features", "Miss · Lin. dist"),
    ("linear_fixed:missed_copy:dist_scope", "Lin. scope"),
    ("mlp_fixed:missed_copy:dist_scope", "MLP scope"),
    ("linear_joint:missed_copy:dist_scope", "Joint lin. scope"),
    ("mlp_joint:missed_copy:dist_scope", "Joint MLP scope"),
    ("linear_fixed:shifted_nll:dist_features", "NLL · Lin. dist"),
    ("linear_fixed:shifted_nll:dist_scope", "Lin. scope"),
    ("mlp_fixed:shifted_nll:dist_scope", "MLP scope"),
    ("linear_joint:shifted_nll:dist_scope", "Joint lin. scope"),
    ("mlp_joint:shifted_nll:dist_scope", "Joint MLP scope"),
)


def _find(rows: list[dict], **match) -> dict:
    """Return the unique result row matching all keyword fields.

    Args:
        rows: Result rows from ``results.jsonl``.
        **match: Exact key-value pairs to match.

    Returns:
        Matching result row dictionary.
    """
    return next(r for r in rows if all(r.get(k) == v for k, v in match.items()))


def _sweep(rows: list[dict], model: str, gate: str) -> list[dict]:
    """Return the 24-point threshold sweep rows sorted by threshold.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        gate: Full gate key ``"family:objective:feature_set"``.

    Returns:
        Sorted list of sweep row dictionaries.
    """
    pts = [r for r in rows if r["table"] == "sweep" and r["model"] == model and r["gate"] == gate]
    return sorted(pts, key=lambda r: r["threshold"])


def _scale_controls(rows: list[dict], model: str, control: str) -> list[dict]:
    """Return scale-control rows sorted by bonus multiplier.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        control: Either ``"ungated"`` or ``"oracle"``.

    Returns:
        Sorted list of scale-control row dictionaries.
    """
    pts = [
        r
        for r in rows
        if r["table"] == "scale_control" and r["model"] == model and r["control"] == control
    ]
    return sorted(pts, key=lambda r: r["multiplier"])


def auroc_and_nll(rows: list[dict]) -> Figure:  # long-function: 3 panels + legend
    """Missed-copy AUROC across corpus, LAMBADA and WikiText-2 for linear vs MLP arms.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["Two-layer MLPs over local-scope features sharpen missed-copy AUROC on WikiText-2"],
        [
            "Missed-copy AUROC on corpus validation (open square), held-out LAMBADA (open circle)",
            "and fresh WikiText-2 (filled circle) across five missed-copy gate architectures.",
        ],
        "Three panels (Pythia-70m, GPT-2, Qwen2.5-0.5B) showing missed-copy AUROC from 0.50 "
        "to 0.88 across five architectures. Moving from linear distribution features to a "
        "two-layer MLP with local-scope distance features lifts WikiText-2 missed-copy AUROC "
        "from 0.630 to 0.665 (Pythia-70m), 0.684 to 0.741 (GPT-2), and 0.695 to 0.761 "
        "(Qwen2.5-0.5B), while combined-feature MLPs drop below linear.",
    )
    fig.motion += STYLE
    panel_w, gap = 192, 24
    x0 = 110
    y_top = fig.body_top + 28
    panel_h = 186
    # Draw one panel per model on a shared 0.52..0.88 AUROC scale.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig, (x0 + col * (panel_w + gap), y_top, panel_w, panel_h), (0.52, 0.88), (0.4, 5.6)
        )
        panel.head(mlabel)
        for xt in (0.55, 0.65, 0.75, 0.85):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"{xt:.2f}", "small", "middle")
        for idx, (gkey, label) in enumerate(AUROC_ARMS):
            yv = 5.0 - idx
            y = panel.y(yv)
            if col == 0:
                fig.text(panel.left - 10, y + 4, label, "small", "end")
            fit = _find(rows, table="gate_fit", model=model, gate=gkey)
            ev = _find(rows, table="gate_eval", model=model, gate=gkey, mode="hard")
            val_a = fit["val_miss_metrics"]["missed_copy_auroc"]
            lam_a = ev["benchmarks"]["lambada-heldout"]["missed_copy_metrics"]["missed_copy_auroc"]
            wt2_a = ev["benchmarks"]["wikitext-fresh"]["missed_copy_metrics"]["missed_copy_auroc"]
            fig.line(
                panel.x(min(val_a, lam_a, wt2_a)),
                y,
                panel.x(max(val_a, lam_a, wt2_a)),
                y,
                "line sneutral",
            )
            vx = panel.x(val_a)
            fig.bar(vx - 3.6, y - 3.6, 7.2, 7.2, "sneutral open")
            fig.dot(panel.x(lam_a), y, 4.2, "sneutral open")
            fig.dot(panel.x(wt2_a), y, 4.2, "ink")
    ly = y_top + panel_h + 40
    fig.bar(148, ly - 3.6, 7.2, 7.2, "sneutral open")
    fig.text(162, ly + 4, "Corpus validation", "small")
    fig.dot(316, ly, 4.2, "sneutral open")
    fig.text(326, ly + 4, "Held-out LAMBADA", "small")
    fig.dot(486, ly, 4.2, "ink")
    fig.text(496, ly + 4, "Fresh WikiText-2", "small")
    fig.bottom = ly + 22
    return fig


def wikitext_and_lambada(rows: list[dict]) -> Figure:  # long-function: 3x2 grid + controls
    """Soft LAMBADA lift over constant control and fresh WikiText-2 net gain across arms.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["No hard gate exceeds +1 on WikiText-2, while soft scope gates reach +3 on GPT-2"],
        [
            "Top: soft LAMBADA net gain minus mean-matched constant control (filled circle).",
            "Bottom: fresh WikiText-2 net gain in soft (filled circle) and calibrated hard",
            "(open square) modes vs +2 ceiling (solid), ungated (dashed) and oracle (dotted).",
        ],
        "Six panels across Pythia-70m, GPT-2 and Qwen2.5-0.5B comparing 10 distribution and "
        "local-scope gate arms across missed-copy and shifted-NLL objectives. Top row shows "
        "soft LAMBADA net gain minus mean-matched constant control, positive across every arm. "
        "Bottom row shows fresh WikiText-2 net gain: no calibrated hard gate exceeds +1, and "
        "only GPT-2 local-scope soft gates reach +3 (vs +5 to +10 oracle).",
    )
    fig.motion += STYLE
    panel_w, gap_x = 186, 22
    x0 = 132
    top_y = fig.body_top + 28
    panel_h = 176
    bot_y = top_y + panel_h + 46
    # Place the 5 missed-copy arms above and 5 shifted-NLL arms below a clear separator.
    row_ys = [11.2, 10.2, 9.2, 8.2, 7.2, 5.4, 4.4, 3.4, 2.4, 1.4]
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        ung = _find(rows, table="control", model=model, control="ungated")
        ora = _find(rows, table="control", model=model, control="oracle")
        lp = Panel(
            fig, (x0 + col * (panel_w + gap_x), top_y, panel_w, panel_h), (-5, 44), (0.6, 12.0)
        )
        lp.head(f"{mlabel} (LAMBADA Δ)")
        for xt in (0, 10, 20, 30, 40):
            x = lp.x(xt)
            fig.line(x, lp.top, x, lp.top + lp.height, "line" if xt == 0 else "grid")
            fig.text(x, lp.top + lp.height + 14, f"+{xt}" if xt else "0", "small", "middle")
        wp = Panel(
            fig, (x0 + col * (panel_w + gap_x), bot_y, panel_w, panel_h), (-16, 12), (0.6, 12.0)
        )
        wp.head(f"{mlabel} (WikiText-2)")
        for xt in (-15, -10, -5, 0, 5, 10):
            x = wp.x(xt)
            fig.line(x, wp.top, x, wp.top + wp.height, "line" if xt == 0 else "grid")
            fig.text(x, wp.top + wp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        fig.line(wp.x(2), wp.top, wp.x(2), wp.top + wp.height, "line sneutral")
        uw = wp.x(ung["benchmarks"]["wikitext-fresh"]["net"])
        ow = wp.x(ora["benchmarks"]["wikitext-fresh"]["net"])
        fig.line(uw, wp.top, uw, wp.top + wp.height, "line sneutral dash")
        fig.line(ow, wp.top, ow, wp.top + wp.height, "line sneutral dot")
        for panel in (lp, wp):
            sy = panel.y(6.3)
            fig.line(panel.left, sy, panel.left + panel.width, sy, "grid")
        for (gkey, label), yv in zip(BENCH_ARMS, row_ys, strict=True):
            soft = _find(rows, table="gate_eval", model=model, gate=gkey, mode="soft")
            hard = _find(rows, table="gate_eval", model=model, gate=gkey, mode="hard")
            cst = _find(rows, table="constant_control", model=model, gate=gkey)
            ly, wy = lp.y(yv), wp.y(yv)
            if col == 0:
                fig.text(lp.left - 8, ly + 3.5, label, "small", "end")
                fig.text(wp.left - 8, wy + 3.5, label, "small", "end")
            diff = (
                soft["benchmarks"]["lambada-heldout"]["net"]
                - cst["benchmarks"]["lambada-heldout"]["net"]
            )
            fig.line(lp.x(0), ly, lp.x(diff), ly, "line sneutral")
            fig.dot(lp.x(diff), ly, 3.6, "ink")
            sw = soft["benchmarks"]["wikitext-fresh"]["net"]
            hw = hard["benchmarks"]["wikitext-fresh"]["net"]
            fig.line(wp.x(min(sw, hw)), wy, wp.x(max(sw, hw)), wy, "line sneutral")
            fig.bar(wp.x(hw) - 3.3, wy - 3.3, 6.6, 6.6, "sneutral open")
            fig.dot(wp.x(sw), wy, 3.6, "ink")
    leg_y = bot_y + panel_h + 36
    fig.dot(74, leg_y, 3.6, "ink")
    fig.text(84, leg_y + 4, "Soft mode", "small")
    fig.bar(178, leg_y - 3.3, 6.6, 6.6, "sneutral open")
    fig.text(190, leg_y + 4, "Calibrated hard", "small")
    fig.line(316, leg_y, 338, leg_y, "line sneutral")
    fig.text(344, leg_y + 4, "+2 linear ceiling", "small")
    fig.line(476, leg_y, 498, leg_y, "line sneutral dash")
    fig.text(504, leg_y + 4, "Ungated", "small")
    fig.line(578, leg_y, 600, leg_y, "line sneutral dot")
    fig.text(606, leg_y + 4, "Oracle", "small")
    fig.bottom = leg_y + 22
    return fig


def scale_and_pareto(rows: list[dict]) -> Figure:  # long-function: 3 animated panels + counter
    """Animated threshold sweep alongside oracle and ungated bonus-scale trajectories.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered animated :class:`Figure`.
    """
    fig = Figure(
        ["Bonus-scale sweeps saturate the WikiText-2 oracle while plunging ungated prose negative"],
        [
            "WikiText-2 vs LAMBADA net gain: 24-threshold sweeps (τ = 0.00 to 1.00) of linear",
            "shifted cross-entropy (solid), MLP shifted cross-entropy (dashed) and MLP missed-copy",
            "(dotted) scope gates alongside oracle (squares) and ungated (thin) 0.25×–2.0× curves.",
        ],
        "Three animated panels (Pythia-70m, GPT-2, Qwen2.5-0.5B) plotting held-out LAMBADA net "
        "gain against fresh WikiText-2 net gain. Across bonus scales 0.25x to 2.0x b0, the "
        "oracle curve saturates quickly (+10, +13, +9) while the ungated curve plunges to "
        "-18, -16, and -31. Moving dots step through 24 thresholds on local-scope gates: "
        "shifted-NLL reaches +4 on Pythia-70m and +2 on GPT-2, while Qwen2.5-0.5B stays at <= +1.",
    )
    fig.motion += STYLE
    panel_w, gap = 200, 24
    x0 = 64
    y_top = fig.body_top + 32
    panel_h = 198
    curves = (
        ("linear_fixed:shifted_nll:dist_scope", "curve", "ink ring"),
        ("mlp_fixed:shifted_nll:dist_scope", "line sneutral dash", "fneutral"),
        ("mlp_fixed:missed_copy:dist_scope", "line sneutral dot", "sneutral open"),
    )
    sample_sw = _sweep(rows, MODEL_LABELS[0][0], "linear_fixed:shifted_nll:dist_scope")
    taus = [r["threshold"] for r in sample_sw]
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(taus), HOLD_FROM)]
    # Synchronise the top-right threshold counter to the 24-frame step-end cycle.
    for (cls, css), tau in zip(counter("tau", starts, CYCLE), taus, strict=True):
        fig.motion += css
        fig.text(x0 + 3 * panel_w + 2 * gap, y_top - 14, f"τ = {tau:.2f}", f"small {cls}", "end")
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig, (x0 + col * (panel_w + gap), y_top, panel_w, panel_h), (-10, 195), (-34, 15)
        )
        panel.head(mlabel)
        for xt in (0, 60, 120, 180):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"+{xt}" if xt else "0", "small", "middle")
        for yt in (-30, -20, -10, 0, 10):
            y = panel.y(yt)
            fig.line(panel.left, y, panel.left + panel.width, y, "line" if yt == 0 else "grid")
            if col == 0:
                fig.text(panel.left - 8, y + 4, f"{yt:+d}" if yt else "0", "small", "end")
        if col == 0:
            fig.text(16, panel.top - 24, "WikiText-2 net gain", "small", "start")
        ung_sc = _scale_controls(rows, model, "ungated")
        ora_sc = _scale_controls(rows, model, "oracle")
        panel.curve(
            [0, *(r["benchmarks"]["lambada-heldout"]["net"] for r in ung_sc)],
            [0, *(r["benchmarks"]["wikitext-fresh"]["net"] for r in ung_sc)],
            "line sneutral thin",
        )
        oxs = [r["benchmarks"]["lambada-heldout"]["net"] for r in ora_sc]
        oys = [r["benchmarks"]["wikitext-fresh"]["net"] for r in ora_sc]
        panel.curve(oxs, oys, "line sneutral thin dot")
        for ox, oy in zip(oxs, oys, strict=True):
            fig.bar(panel.x(ox) - 3.2, panel.y(oy) - 3.2, 6.4, 6.4, "ink")
        for gidx, (gkey, line_cls, dot_cls) in enumerate(curves):
            sw = _sweep(rows, model, gkey)
            xs = [r["benchmarks"]["lambada-heldout"]["net"] for r in sw]
            ys = [r["benchmarks"]["wikitext-fresh"]["net"] for r in sw]
            panel.curve(xs, ys, line_cls)
            frames = [translate(panel.x(x), panel.y(y)) for x, y in zip(xs, ys, strict=True)]
            stops = even_stops(frames, HOLD_FROM)
            end = stops[-1][1]
            anim_name = f"n{col}g{gidx}"
            fig.motion += animate(anim_name, stops, CYCLE, timing="step-end", hold=end, rest=end)
            fig.dot(0, 0, 4.0, f"{dot_cls} {anim_name}")
        panel.x_title("LAMBADA net gain")
    ly = y_top + panel_h + 50
    fig.line(44, ly, 68, ly, "curve")
    fig.text(74, ly + 4, "Lin. NLL scope", "small")
    fig.line(184, ly, 208, ly, "line sneutral dash")
    fig.text(214, ly + 4, "MLP NLL scope", "small")
    fig.line(326, ly, 350, ly, "line sneutral dot")
    fig.text(356, ly + 4, "MLP miss scope", "small")
    fig.line(472, ly, 496, ly, "line sneutral thin")
    fig.text(502, ly + 4, "Ungated 0.25–2×", "small")
    fig.bar(616, ly - 3.2, 6.4, 6.4, "ink")
    fig.text(628, ly + 4, "Oracle 0.25–2×", "small")
    fig.bottom = ly + 22
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/nonlinear-joint-copy-gate.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Mapping of SVG filename to :class:`Figure`.
    """
    return {
        "auroc_and_nll.svg": auroc_and_nll(rows),
        "wikitext_and_lambada.svg": wikitext_and_lambada(rows),
        "scale_and_pareto.svg": scale_and_pareto(rows),
    }
