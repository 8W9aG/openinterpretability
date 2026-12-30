"""Data-driven figures for papers/context-gated-copy-bonus (#16258).

Every series is distinguished by line style, marker shape and direct labels, never colour alone.
"""

from __future__ import annotations

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

STYLE = (
    ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}"
    ".open{fill:none;stroke-width:1.6}.thin{stroke-width:1;opacity:.55}"
)
CYCLE = "7s"
HOLD_FROM = 80
MODEL_LABELS = (
    ("EleutherAI/pythia-70m", "Pythia-70m"),
    ("openai-community/gpt2", "GPT-2"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
)
GATE_LABELS = (
    ("p_in", "Prefix mass"),
    ("combined_probe", "Combined"),
    ("head_probe", "Head classifier"),
    ("hidden_probe", "Hidden classifier"),
)


def _find(rows: list[dict], **match) -> dict:
    """Return the unique result row matching all keyword fields.

    Args:
        rows: Result rows from ``results.jsonl``.
        **match: Exact key-value pairs to match.
    """
    return next(r for r in rows if all(r.get(k) == v for k, v in match.items()))


def _sweep(rows: list[dict], model: str, gate: str) -> list[dict]:
    """Return the 21-point threshold sweep rows sorted by threshold.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        gate: Gate name.
    """
    pts = [r for r in rows if r["table"] == "sweep" and r["model"] == model and r["gate"] == gate]
    return sorted(pts, key=lambda r: r["threshold"])


def gate_auroc_calibration(rows: list[dict]) -> Figure:  # long-function: 3 panels + legend
    """Copyability AUROC across corpus-val, WikiText-2 and LAMBADA-4122 for four gates.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Copyability AUROC reaches 0.92, yet stays lower on benchmarks"],
        [
            "AUROC for predicting whether the next token appears in the prefix across corpus-val",
            "(filled circle), fresh WikiText-2 (open circle) and held-out LAMBADA (square).",
        ],
        "Three panels, one per model (Pythia-70m, GPT-2, Qwen2.5-0.5B), comparing AUROC "
        "from 0.50 to 0.95 for four context gates (prefix mass, combined, head classifier, hidden "
        "classifier) on corpus validation, fresh WikiText-2 and held-out LAMBADA. Prefix mass "
        "leads on every dataset (0.89 to 0.92 on corpus-val, 0.73 to 0.85 on WikiText-2, "
        "0.61 to 0.82 on LAMBADA), while head classifier beats hidden classifier on "
        "corpus-val and LAMBADA.",
    )
    fig.motion += STYLE
    panel_w, gap = 192, 24
    x0 = 114
    y_top = fig.body_top + 28
    panel_h = 176
    # Draw one panel per model with identical x-scale (0.48 to 0.96) for direct comparison.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig, (x0 + col * (panel_w + gap), y_top, panel_w, panel_h), (0.48, 0.96), (0.4, 4.6)
        )
        panel.head(mlabel)
        for xt in (0.50, 0.65, 0.80, 0.95):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"{xt:.2f}", "small", "middle")
        x50 = panel.x(0.50)
        fig.line(x50, panel.top, x50, panel.top + panel.height, "line sneutral dash")
        for idx, (gname, glabel) in enumerate(GATE_LABELS):
            yv = 4.0 - idx
            y = panel.y(yv)
            if col == 0:
                fig.text(panel.left - 10, y + 4, glabel, "small", "end")
            fit = _find(rows, table="gate_fit", model=model, gate=gname)
            ev = _find(rows, table="gate_eval", model=model, gate=gname, mode="hard")
            val_auc = fit["val_auroc"]
            wt_auc = ev["benchmarks"]["wikitext-fresh"]["gate_metrics"]["auroc"]
            lam_auc = ev["benchmarks"]["lambada-heldout"]["gate_metrics"]["auroc"]
            lo, hi = min(val_auc, wt_auc, lam_auc), max(val_auc, wt_auc, lam_auc)
            fig.line(panel.x(lo), y, panel.x(hi), y, "line sneutral")
            fig.dot(panel.x(val_auc), y, 4.2, "ink")
            fig.dot(panel.x(wt_auc), y, 4.2, "sneutral open")
            sx = panel.x(lam_auc)
            fig.bar(sx - 3.6, y - 3.6, 7.2, 7.2, "fneutral")
    # Bottom legend explaining the three dataset markers.
    ly = y_top + panel_h + 40
    fig.dot(150, ly, 4.2, "ink")
    fig.text(160, ly + 4, "Corpus-val", "small")
    fig.dot(266, ly, 4.2, "sneutral open")
    fig.text(276, ly + 4, "Fresh WikiText-2", "small")
    fig.bar(414, ly - 3.6, 7.2, 7.2, "fneutral")
    fig.text(428, ly + 4, "Held-out LAMBADA", "small")
    fig.line(578, ly, 604, ly, "line sneutral dash")
    fig.text(612, ly + 4, "Chance (0.50)", "small")
    fig.bottom = ly + 22
    return fig


def gate_comparison(rows: list[dict]) -> Figure:  # long-function: 3x2 grid + null whiskers
    """Calibrated hard gates and soft gates vs rate-matched random-gate nulls.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Calibrated copyability gates lose to random gates on LAMBADA"],
        [
            "Corpus-calibrated hard gates (filled square), soft gates (open circle), and 100-seed",
            "rate-matched random-gate nulls (5th–95th whisker, median tick). Dashed: ungated.",
        ],
        "Six panels: three models (Pythia-70m, GPT-2, Qwen2.5-0.5B) across held-out LAMBADA "
        "(top row) and fresh WikiText-2 (bottom row). For each of four gates, the calibrated "
        "hard gate is plotted against its 100-seed rate-matched random-gate null and soft gate. "
        "On LAMBADA, 11 of 12 calibrated hard gates score below their random-gate null.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 192, 24
    x0 = 114
    top_y = fig.body_top + 28
    panel_h = 128
    bot_y = top_y + panel_h + 44
    # Top row: LAMBADA-4122; bottom row: fresh WikiText-2.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        ung = _find(rows, table="control", model=model, control="ungated")
        ora = _find(rows, table="control", model=model, control="oracle")
        lp = Panel(
            fig, (x0 + col * (panel_w + gap_x), top_y, panel_w, panel_h), (-10, 120), (0.4, 4.6)
        )
        lp.head(f"{mlabel} — LAMBADA")
        for xt in (0, 50, 100):
            x = lp.x(xt)
            fig.line(x, lp.top, x, lp.top + lp.height, "grid")
            fig.text(x, lp.top + lp.height + 14, f"+{xt}" if xt else "0", "small", "middle")
        ul = lp.x(ung["benchmarks"]["lambada-heldout"]["net"])
        ol = lp.x(ora["benchmarks"]["lambada-heldout"]["net"])
        fig.line(ul, lp.top, ul, lp.top + lp.height, "line sneutral dash")
        fig.line(ol, lp.top, ol, lp.top + lp.height, "line sneutral dot")
        wp = Panel(
            fig, (x0 + col * (panel_w + gap_x), bot_y, panel_w, panel_h), (-20, 14), (0.4, 4.6)
        )
        wp.head(f"{mlabel} — WikiText-2")
        for xt in (-15, -5, 0, 5, 10):
            x = wp.x(xt)
            fig.line(x, wp.top, x, wp.top + wp.height, "grid")
            fig.text(x, wp.top + wp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        uw = wp.x(ung["benchmarks"]["wikitext-fresh"]["net"])
        ow = wp.x(ora["benchmarks"]["wikitext-fresh"]["net"])
        fig.line(uw, wp.top, uw, wp.top + wp.height, "line sneutral dash")
        fig.line(ow, wp.top, ow, wp.top + wp.height, "line sneutral dot")
        for idx, (gname, glabel) in enumerate(GATE_LABELS):
            yv = 4.0 - idx
            if col == 0:
                fig.text(lp.left - 10, lp.y(yv) + 4, glabel, "small", "end")
                fig.text(wp.left - 10, wp.y(yv) + 4, glabel, "small", "end")
            hard = _find(rows, table="gate_eval", model=model, gate=gname, mode="hard")
            soft = _find(rows, table="gate_eval", model=model, gate=gname, mode="soft")
            null = _find(rows, table="random_null", model=model, gate=gname)
            for panel, bname in ((lp, "lambada-heldout"), (wp, "wikitext-fresh")):
                y = panel.y(yv)
                ns = null["benchmarks"][bname]["net"]
                fig.line(panel.x(ns["p05"]), y, panel.x(ns["p95"]), y, "line sneutral")
                xm = panel.x(ns["median"])
                fig.line(xm, y - 6, xm, y + 6, "curve")
                hx = panel.x(hard["benchmarks"][bname]["net"])
                fig.bar(hx - 3.6, y - 3.6, 7.2, 7.2, "ink")
                sx = panel.x(soft["benchmarks"][bname]["net"])
                fig.dot(sx, y, 4.0, "sneutral open")
    ly = bot_y + panel_h + 36
    fig.bar(80, ly - 3.6, 7.2, 7.2, "ink")
    fig.text(93, ly + 4, "Hard gate (corpus τ*)", "small")
    fig.dot(242, ly, 4.0, "sneutral open")
    fig.text(252, ly + 4, "Soft gate", "small")
    fig.line(326, ly, 350, ly, "line sneutral")
    fig.line(338, ly - 5, 338, ly + 5, "curve")
    fig.text(358, ly + 4, "Random null (p05–p95, median)", "small")
    fig.line(566, ly, 588, ly, "line sneutral dash")
    fig.text(594, ly + 4, "Ungated", "small")
    fig.line(656, ly, 678, ly, "line sneutral dot")
    fig.text(684, ly + 4, "Oracle", "small")
    fig.bottom = ly + 22
    return fig


def threshold_pareto(rows: list[dict]) -> Figure:  # long-function: 3 animated panels + counter
    """Animated operating curve sweeping threshold tau from 0.00 to 1.00 across three models.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Raising the gate threshold collapses LAMBADA faster than random gating"],
        [
            "WikiText-2 vs LAMBADA net gain across 21 thresholds τ = 0.00 to 1.00: prefix mass",
            "(solid), head (dashed), combined (dotted), random diagonal (thin), oracle (square).",
        ],
        "Three animated panels (Pythia-70m, GPT-2, Qwen2.5-0.5B) plotting held-out LAMBADA "
        "net gain on the x-axis against fresh WikiText-2 net gain on the y-axis as the hard "
        "threshold rises from 0.00 to 1.00. Moving dots step through all 21 measured thresholds. "
        "Prefix mass drops far faster on LAMBADA than the straight random-gate diagonal.",
    )
    fig.motion += STYLE
    panel_w, gap = 200, 24
    x0 = 64
    y_top = fig.body_top + 32
    panel_h = 192
    curves = (
        ("p_in", "curve", "ink ring"),
        ("head_probe", "line sneutral dash", "fneutral"),
        ("combined_probe", "line sneutral dot", "sneutral open"),
    )
    sample_sw = _sweep(rows, MODEL_LABELS[0][0], "p_in")
    taus = [r["threshold"] for r in sample_sw]
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(taus), HOLD_FROM)]
    # Live threshold counter at top right of the figure.
    for (cls, css), tau in zip(counter("tau", starts, CYCLE), taus, strict=True):
        fig.motion += css
        fig.text(x0 + 3 * panel_w + 2 * gap, y_top - 14, f"τ = {tau:.2f}", f"small {cls}", "end")
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        ung = _find(rows, table="control", model=model, control="ungated")
        ora = _find(rows, table="control", model=model, control="oracle")
        panel = Panel(
            fig, (x0 + col * (panel_w + gap), y_top, panel_w, panel_h), (-10, 120), (-18, 13)
        )
        panel.head(mlabel)
        for xt in (0, 40, 80, 120):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"+{xt}" if xt else "0", "small", "middle")
        for yt in (-15, -10, -5, 0, 5, 10):
            y = panel.y(yt)
            fig.line(panel.left, y, panel.left + panel.width, y, "line" if yt == 0 else "grid")
            if col == 0:
                fig.text(panel.left - 8, y + 4, f"{yt:+d}" if yt else "0", "small", "end")
        # Exact random-gate diagonal from (0, 0) to ungated, plus oracle ceiling square.
        u_lam = ung["benchmarks"]["lambada-heldout"]["net"]
        u_wt = ung["benchmarks"]["wikitext-fresh"]["net"]
        fig.line(panel.x(0), panel.y(0), panel.x(u_lam), panel.y(u_wt), "line sneutral thin")
        if col == 0:
            fig.text(16, panel.top - 24, "WikiText-2 net gain", "small", "start")
        o_lam = ora["benchmarks"]["lambada-heldout"]["net"]
        o_wt = ora["benchmarks"]["wikitext-fresh"]["net"]
        fig.bar(panel.x(o_lam) - 4, panel.y(o_wt) - 4, 8, 8, "ink")
        # Plot each gate's measured operating curve and animate a moving dot along it.
        for gidx, (gname, line_cls, dot_cls) in enumerate(curves):
            sw = _sweep(rows, model, gname)
            xs = [r["benchmarks"]["lambada-heldout"]["net"] for r in sw]
            ys = [r["benchmarks"]["wikitext-fresh"]["net"] for r in sw]
            panel.curve(xs, ys, line_cls)
            frames = [translate(panel.x(x), panel.y(y)) for x, y in zip(xs, ys, strict=True)]
            stops = even_stops(frames, HOLD_FROM)
            end = stops[-1][1]
            anim_name = f"m{col}g{gidx}"
            fig.motion += animate(anim_name, stops, CYCLE, timing="step-end", hold=end, rest=end)
            fig.dot(0, 0, 4.0, f"{dot_cls} {anim_name}")
        panel.x_title("LAMBADA net gain")
    ly = y_top + panel_h + 50
    fig.line(54, ly, 80, ly, "curve")
    fig.text(88, ly + 4, "Prefix mass", "small")
    fig.line(178, ly, 204, ly, "line sneutral dash")
    fig.text(212, ly + 4, "Head classifier", "small")
    fig.line(316, ly, 342, ly, "line sneutral dot")
    fig.text(350, ly + 4, "Combined", "small")
    fig.line(432, ly, 458, ly, "line sneutral thin")
    fig.text(466, ly + 4, "Random diagonal", "small")
    fig.bar(586, ly - 4, 8, 8, "ink")
    fig.text(600, ly + 4, "Oracle ceiling", "small")
    fig.bottom = ly + 22
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/context-gated-copy-bonus.

    Args:
        rows: Result rows from ``papers/context-gated-copy-bonus/results.jsonl``.
    """
    return {
        "gate_auroc_calibration.svg": gate_auroc_calibration(rows),
        "gate_comparison.svg": gate_comparison(rows),
        "threshold_pareto.svg": threshold_pareto(rows),
    }
