"""Data-driven figures for papers/benefit-targeted-copy-gate (#16284).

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
FEATURE_LABELS = (
    ("dist_features", "Dist. features"),
    ("combined_probe", "Combined"),
    ("head_probe", "Head classifier"),
    ("hidden_probe", "Hidden classifier"),
)
OBJECTIVE_LABELS = (
    ("copyability", "Copyability"),
    ("missed_copy", "Missed-copy"),
    ("shifted_nll", "Shifted-NLL"),
)


def _find(rows: list[dict], **match) -> dict:
    """Return the unique result row matching all keyword fields.

    Args:
        rows: Result rows from ``results.jsonl``.
        **match: Exact key-value pairs to match.
    """
    return next(r for r in rows if all(r.get(k) == v for k, v in match.items()))


def _sweep(rows: list[dict], model: str, gate: str) -> list[dict]:
    """Return the 24-point threshold sweep rows sorted by threshold.

    Args:
        rows: Result rows from ``results.jsonl``.
        model: Hugging Face model identifier.
        gate: Gate key ``"objective:feature"``.
    """
    pts = [r for r in rows if r["table"] == "sweep" and r["model"] == model and r["gate"] == gate]
    return sorted(pts, key=lambda r: r["threshold"])


def missed_copy_auroc(rows: list[dict]) -> Figure:  # long-function: 3 panels + legend
    """Missed-copy AUROC on held-out LAMBADA across three objectives and four feature sets.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["Missed-copy training lifts LAMBADA missed-copy AUROC above chance"],
        [
            "Held-out LAMBADA missed-copy AUROC for copyability (open square), shifted-NLL",
            "(open circle) and missed-copy (filled circle) objectives across four feature sets.",
        ],
        "Three panels (Pythia-70m, GPT-2, Qwen2.5-0.5B) showing held-out LAMBADA missed-copy "
        "AUROC from 0.35 to 0.80 across four feature sets. Copyability gates sit near or below "
        "chance (0.41 to 0.54), shifted-NLL gates sit near 0.43 to 0.65, and missed-copy gates "
        "rise cleanly above chance on distribution features (0.63, 0.68, 0.73).",
    )
    fig.motion += STYLE
    panel_w, gap = 192, 24
    x0 = 114
    y_top = fig.body_top + 28
    panel_h = 176
    # Draw one panel per model on a shared 0.38..0.78 AUROC axis.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig, (x0 + col * (panel_w + gap), y_top, panel_w, panel_h), (0.38, 0.78), (0.4, 4.6)
        )
        panel.head(mlabel)
        for xt in (0.40, 0.50, 0.60, 0.70):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"{xt:.2f}", "small", "middle")
        x50 = panel.x(0.50)
        fig.line(x50, panel.top, x50, panel.top + panel.height, "line sneutral dash")
        for idx, (feat, flabel) in enumerate(FEATURE_LABELS):
            yv = 4.0 - idx
            y = panel.y(yv)
            if col == 0:
                fig.text(panel.left - 10, y + 4, flabel, "small", "end")
            vals = {}
            for obj, _ in OBJECTIVE_LABELS:
                ev = _find(rows, table="gate_eval", model=model, gate=f"{obj}:{feat}", mode="hard")
                vals[obj] = ev["benchmarks"]["lambada-heldout"]["missed_copy_metrics"][
                    "missed_copy_auroc"
                ]
            lo, hi = min(vals.values()), max(vals.values())
            fig.line(panel.x(lo), y, panel.x(hi), y, "line sneutral")
            cx = panel.x(vals["copyability"])
            fig.bar(cx - 3.6, y - 3.6, 7.2, 7.2, "sneutral open")
            fig.dot(panel.x(vals["shifted_nll"]), y, 4.2, "sneutral open")
            fig.dot(panel.x(vals["missed_copy"]), y, 4.2, "ink")
    ly = y_top + panel_h + 40
    fig.bar(124, ly - 3.6, 7.2, 7.2, "sneutral open")
    fig.text(138, ly + 4, "Copyability", "small")
    fig.dot(246, ly, 4.2, "sneutral open")
    fig.text(256, ly + 4, "Shifted-NLL", "small")
    fig.dot(368, ly, 4.2, "ink")
    fig.text(378, ly + 4, "Missed-copy", "small")
    fig.line(492, ly, 518, ly, "line sneutral dash")
    fig.text(526, ly + 4, "Chance (0.50)", "small")
    fig.bottom = ly + 22
    return fig


def benefit_vs_controls(rows: list[dict]) -> Figure:  # long-function: 3x2 grid + null whiskers
    """Hard-gate gain over random null on LAMBADA and net gain on fresh WikiText-2.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        [
            "Benefit-targeted hard gates beat random-gate nulls on LAMBADA, "
            "yet leave WikiText-2 near zero"
        ],
        [
            "Top: LAMBADA hard-gate net gain minus 100-seed rate-matched random-gate null median",
            "(whisker: null p05–p95). Bottom: fresh WikiText-2 net gain vs ungated (dashed) "
            "and oracle (dotted).",
        ],
        "Six panels across Pythia-70m, GPT-2 and Qwen2.5-0.5B comparing all 12 calibrated hard "
        "gates grouped by objective (copyability, missed-copy, shifted-NLL). Top row shows "
        "held-out LAMBADA gain over the rate-matched random-gate null: copyability sits at or "
        "below zero while 17 of 18 active benefit-targeted gates sit strictly above zero "
        "(1 ties at 0). Bottom row shows fresh WikiText-2 net gain clustering between -5 and +2, "
        "far below oracle.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 186, 22
    x0 = 128
    top_y = fig.body_top + 28
    panel_h = 186
    bot_y = top_y + panel_h + 46
    # Map each (obj_idx, feat_idx) to a y-coordinate with small gaps between objective blocks.
    row_specs: list[tuple[str, str, float, str]] = []
    y_cursor = 13.5
    for obj, olabel in OBJECTIVE_LABELS:
        for fidx, (feat, flabel) in enumerate(FEATURE_LABELS):
            prefix = f"{olabel[:4]} · " if fidx == 0 else ""
            row_specs.append((obj, feat, y_cursor, f"{prefix}{flabel}"))
            y_cursor -= 1.0
        y_cursor -= 0.5
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        ung = _find(rows, table="control", model=model, control="ungated")
        ora = _find(rows, table="control", model=model, control="oracle")
        lp = Panel(
            fig, (x0 + col * (panel_w + gap_x), top_y, panel_w, panel_h), (-58, 36), (0.4, 14.3)
        )
        lp.head(f"{mlabel} (LAMBADA Δ)")
        for xt in (-40, -20, 0, 20):
            x = lp.x(xt)
            fig.line(x, lp.top, x, lp.top + lp.height, "line" if xt == 0 else "grid")
            fig.text(x, lp.top + lp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        wp = Panel(
            fig, (x0 + col * (panel_w + gap_x), bot_y, panel_w, panel_h), (-17, 13), (0.4, 14.3)
        )
        wp.head(f"{mlabel} (WikiText-2)")
        for xt in (-15, -10, -5, 0, 5, 10):
            x = wp.x(xt)
            fig.line(x, wp.top, x, wp.top + wp.height, "line" if xt == 0 else "grid")
            fig.text(x, wp.top + wp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        uw = wp.x(ung["benchmarks"]["wikitext-fresh"]["net"])
        ow = wp.x(ora["benchmarks"]["wikitext-fresh"]["net"])
        fig.line(uw, wp.top, uw, wp.top + wp.height, "line sneutral dash")
        fig.line(ow, wp.top, ow, wp.top + wp.height, "line sneutral dot")
        # Draw horizontal block separators between the three objectives.
        for sep_y in (9.25, 4.75):
            for panel in (lp, wp):
                sy = panel.y(sep_y)
                fig.line(panel.left, sy, panel.left + panel.width, sy, "grid")
        for obj, feat, yv, label in row_specs:
            key = f"{obj}:{feat}"
            hard = _find(rows, table="gate_eval", model=model, gate=key, mode="hard")
            null = _find(rows, table="random_null", model=model, gate=key)
            ly = lp.y(yv)
            wy = wp.y(yv)
            if col == 0:
                fig.text(lp.left - 8, ly + 3.5, label, "small", "end")
                fig.text(wp.left - 8, wy + 3.5, label, "small", "end")
            ns = null["benchmarks"]["lambada-heldout"]["net"]
            delta = hard["benchmarks"]["lambada-heldout"]["net"] - ns["median"]
            lo_err = ns["p05"] - ns["median"]
            hi_err = ns["p95"] - ns["median"]
            fig.line(lp.x(lo_err), ly, lp.x(hi_err), ly, "line sneutral")
            lam_open = hard["benchmarks"]["lambada-heldout"]["gate_metrics"]["open_rate"]
            marker = "sneutral open" if lam_open == 0.0 else "ink"
            if obj == "copyability":
                fig.bar(lp.x(delta) - 3.3, ly - 3.3, 6.6, 6.6, marker)
                fig.bar(
                    wp.x(hard["benchmarks"]["wikitext-fresh"]["net"]) - 3.3,
                    wy - 3.3,
                    6.6,
                    6.6,
                    marker,
                )
            else:
                fig.dot(lp.x(delta), ly, 3.6, marker)
                fig.dot(wp.x(hard["benchmarks"]["wikitext-fresh"]["net"]), wy, 3.6, marker)
    leg_y = bot_y + panel_h + 36
    fig.bar(68, leg_y - 3.3, 6.6, 6.6, "ink")
    fig.text(81, leg_y + 4, "Copyability (active)", "small")
    fig.dot(216, leg_y, 3.6, "ink")
    fig.text(226, leg_y + 4, "Benefit-targeted (active)", "small")
    fig.dot(388, leg_y, 3.6, "sneutral open")
    fig.text(398, leg_y + 4, "Closed (open = 0%)", "small")
    fig.line(520, leg_y, 542, leg_y, "line sneutral dash")
    fig.text(548, leg_y + 4, "Ungated", "small")
    fig.line(612, leg_y, 634, leg_y, "line sneutral dot")
    fig.text(640, leg_y + 4, "Oracle", "small")
    fig.bottom = leg_y + 22
    return fig


def objective_pareto(rows: list[dict]) -> Figure:  # long-function: 3 animated panels + counter
    """Animated operating curve comparing all three objectives on combined features.

    Args:
        rows: Result rows from ``results.jsonl``.
    """
    fig = Figure(
        ["No threshold sweep climbs toward the WikiText-2 oracle ceiling"],
        [
            "WikiText-2 vs LAMBADA net gain across 24 thresholds τ = 0.00 to 1.00 "
            "on the combined classifier:",
            "missed-copy (solid), shifted-NLL (dashed), copyability (dotted), "
            "random diagonal (thin), oracle (square).",
        ],
        "Three animated panels (Pythia-70m, GPT-2, Qwen2.5-0.5B) plotting held-out LAMBADA "
        "net gain against fresh WikiText-2 net gain as the hard threshold steps across 24 values "
        "from 0.00 to 1.00 for combined-feature gates. Moving dots track all three objectives. "
        "Shifted-NLL stays slightly above the random diagonal on WikiText-2 (reaching +2), "
        "yet no objective climbs toward the oracle ceiling (+9, +10, +5).",
    )
    fig.motion += STYLE
    panel_w, gap = 200, 24
    x0 = 64
    y_top = fig.body_top + 32
    panel_h = 192
    curves = (
        ("missed_copy:combined_probe", "curve", "ink ring"),
        ("shifted_nll:combined_probe", "line sneutral dash", "fneutral"),
        ("copyability:combined_probe", "line sneutral dot", "sneutral open"),
    )
    sample_sw = _sweep(rows, MODEL_LABELS[0][0], "missed_copy:combined_probe")
    taus = [r["threshold"] for r in sample_sw]
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(taus), HOLD_FROM)]
    # Show a live threshold counter at top right synchronised to the 24-frame step-end cycle.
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
        u_lam = ung["benchmarks"]["lambada-heldout"]["net"]
        u_wt = ung["benchmarks"]["wikitext-fresh"]["net"]
        fig.line(panel.x(0), panel.y(0), panel.x(u_lam), panel.y(u_wt), "line sneutral thin")
        if col == 0:
            fig.text(16, panel.top - 24, "WikiText-2 net gain", "small", "start")
        o_lam = ora["benchmarks"]["lambada-heldout"]["net"]
        o_wt = ora["benchmarks"]["wikitext-fresh"]["net"]
        fig.bar(panel.x(o_lam) - 4, panel.y(o_wt) - 4, 8, 8, "ink")
        for gidx, (gkey, line_cls, dot_cls) in enumerate(curves):
            sw = _sweep(rows, model, gkey)
            xs = [r["benchmarks"]["lambada-heldout"]["net"] for r in sw]
            ys = [r["benchmarks"]["wikitext-fresh"]["net"] for r in sw]
            panel.curve(xs, ys, line_cls)
            frames = [translate(panel.x(x), panel.y(y)) for x, y in zip(xs, ys, strict=True)]
            stops = even_stops(frames, HOLD_FROM)
            end = stops[-1][1]
            anim_name = f"b{col}g{gidx}"
            fig.motion += animate(anim_name, stops, CYCLE, timing="step-end", hold=end, rest=end)
            fig.dot(0, 0, 4.0, f"{dot_cls} {anim_name}")
        panel.x_title("LAMBADA net gain")
    ly = y_top + panel_h + 50
    fig.line(54, ly, 80, ly, "curve")
    fig.text(88, ly + 4, "Missed-copy", "small")
    fig.line(184, ly, 210, ly, "line sneutral dash")
    fig.text(218, ly + 4, "Shifted-NLL", "small")
    fig.line(312, ly, 338, ly, "line sneutral dot")
    fig.text(346, ly + 4, "Copyability", "small")
    fig.line(436, ly, 462, ly, "line sneutral thin")
    fig.text(470, ly + 4, "Random diagonal", "small")
    fig.bar(590, ly - 4, 8, 8, "ink")
    fig.text(604, ly + 4, "Oracle ceiling", "small")
    fig.bottom = ly + 22
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/benefit-targeted-copy-gate.

    Args:
        rows: Result rows from ``papers/benefit-targeted-copy-gate/results.jsonl``.
    """
    return {
        "missed_copy_auroc.svg": missed_copy_auroc(rows),
        "benefit_vs_controls.svg": benefit_vs_controls(rows),
        "objective_pareto.svg": objective_pareto(rows),
    }
