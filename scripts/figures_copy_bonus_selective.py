"""Data-driven figures for papers/token-selective-copy-bonus (#16413).

Every series is distinguished by line style, marker shape and direct labels, never colour alone.
"""

from __future__ import annotations

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

STYLE = (
    ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}"
    ".open{fill:none;stroke-width:1.6}.thin{stroke-width:1;opacity:.55}"
    ".bold{stroke-width:2.2}"
)
CYCLE = "8s"
HOLD_FROM = 80
SCALES = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 4.00)
MODEL_LABELS = (
    ("EleutherAI/pythia-70m", "Pythia-70m"),
    ("openai-community/gpt2", "GPT-2"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
)
TRADEOFF_ARMS = (
    ("uniform", "Uniform"),
    ("leading_only", "Leading only"),
    ("recency_exp_8", "Recency H=8"),
    ("recency_exp_16", "Recency H=16"),
    ("recency_exp_32", "Recency H=32"),
    ("local_window_16", "Local win 16"),
    ("induction_top4_raw", "Ind. top-4 raw"),
    ("induction_top4_norm", "Ind. top-4 norm"),
    ("induction_top4_top1", "Ind. top-4 top-1"),
)
KL_ARMS = (
    ("uniform", "Uniform"),
    ("leading_only", "Leading only"),
    ("recency_exp_32", "Recency H=32"),
    ("induction_top4_norm", "Ind. top-4 norm"),
    ("induction_top4_raw", "Ind. top-4 raw"),
    ("induction_top8_raw", "Ind. top-8 raw"),
    ("all_attn_raw", "All-head raw"),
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


def selective_tradeoff(rows: list[dict]) -> Figure:  # long-function: 3x2 grid + legend
    """Held-out LAMBADA and fresh WikiText-2 net gain across 9 mechanisms at 1.00x b0.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["Token-selective copy bonuses reach +4 on gated GPT-2 yet stall on two other models"],
        [
            "Top: held-out LAMBADA net gain at 1.00x b0 (ungated circle, dist_scope gated square).",
            "Bottom: fresh WikiText-2 net gain vs +3 target (solid) and uniform oracle (dotted).",
        ],
        "Six panels across Pythia-70m, GPT-2, and Qwen2.5-0.5B comparing nine copy-bonus "
        "mechanisms at 1.00x b0 in ungated and soft dist_scope gated modes. Top row shows "
        "held-out LAMBADA net gain; recency arms drop sharply while leading-only matches "
        "uniform exactly. Bottom row shows fresh WikiText-2 net gain: only GPT-2 gated "
        "induction_top4_norm breaks past +3 (+4), while Pythia-70m stays at most +2 and "
        "Qwen2.5-0.5B stays at or below 0.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 188, 20
    x0 = 128
    top_y = fig.body_top + 28
    panel_h = 172
    bot_y = top_y + panel_h + 44
    n_arms = len(TRADEOFF_ARMS)
    # Pair ungated and gated KL bars above the 20-seed random-head null panels.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        ora = _find(
            rows,
            table="oracle",
            model=model,
            oracle_kind="uniform",
            scale=1.0,
            benchmark="wikitext-fresh",
        )
        lp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), top_y, panel_w, panel_h),
            (-60, 110),
            (0.4, n_arms + 0.6),
        )
        lp.head(f"{mlabel} (LAMBADA)")
        for xt in (-50, 0, 50, 100):
            x = lp.x(xt)
            fig.line(x, lp.top, x, lp.top + lp.height, "line" if xt == 0 else "grid")
            fig.text(x, lp.top + lp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        wp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), bot_y, panel_w, panel_h),
            (-16, 12),
            (0.4, n_arms + 0.6),
        )
        wp.head(f"{mlabel} (WikiText-2)")
        for xt in (-15, -10, -5, 0, 5, 10):
            x = wp.x(xt)
            fig.line(x, wp.top, x, wp.top + wp.height, "line" if xt == 0 else "grid")
            fig.text(x, wp.top + wp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        # Mark the +3 target line and uniform oracle ceiling.
        fig.line(wp.x(3), wp.top, wp.x(3), wp.top + wp.height, "line sneutral")
        fig.line(
            wp.x(ora["net"]), wp.top, wp.x(ora["net"]), wp.top + wp.height, "line sneutral dot"
        )
        for idx, (mech, label) in enumerate(TRADEOFF_ARMS):
            yv = n_arms - idx
            yl, yw = lp.y(yv), wp.y(yv)
            if col == 0:
                fig.text(lp.left - 8, yl + 4, label, "small", "end")
                fig.text(wp.left - 8, yw + 4, label, "small", "end")
            ul = _find(
                rows,
                table="mechanism_scale",
                model=model,
                mechanism=mech,
                scale=1.0,
                benchmark="lambada-heldout",
            )
            gl = _find(
                rows,
                table="gated_selective",
                model=model,
                mechanism=mech,
                scale_mode="fixed_b0",
                benchmark="lambada-heldout",
            )
            uw = _find(
                rows,
                table="mechanism_scale",
                model=model,
                mechanism=mech,
                scale=1.0,
                benchmark="wikitext-fresh",
            )
            gw = _find(
                rows,
                table="gated_selective",
                model=model,
                mechanism=mech,
                scale_mode="fixed_b0",
                benchmark="wikitext-fresh",
            )
            fig.line(lp.x(ul["net"]), yl, lp.x(gl["net"]), yl, "line thin")
            fig.dot(lp.x(ul["net"]), yl, 3.8, "ink")
            gx = lp.x(gl["net"])
            fig.bar(gx - 3.3, yl - 3.3, 6.6, 6.6, "sneutral open")
            fig.line(wp.x(uw["net"]), yw, wp.x(gw["net"]), yw, "line thin")
            fig.dot(wp.x(uw["net"]), yw, 3.8, "ink")
            gwx = wp.x(gw["net"])
            fig.bar(gwx - 3.3, yw - 3.3, 6.6, 6.6, "sneutral open")
    ly = bot_y + panel_h + 36
    fig.dot(140, ly, 3.8, "ink")
    fig.text(150, ly + 4, "Ungated (1.00x b0)", "small")
    fig.bar(278, ly - 3.3, 6.6, 6.6, "sneutral open")
    fig.text(290, ly + 4, "Soft dist_scope gated", "small")
    fig.line(432, ly, 452, ly, "line sneutral")
    fig.text(458, ly + 4, "+3 target", "small")
    fig.line(530, ly, 550, ly, "line sneutral dot")
    fig.text(556, ly + 4, "Uniform oracle", "small")
    fig.bottom = ly + 22
    return fig


def induction_and_recency(rows: list[dict]) -> Figure:  # long-function: 3x2 KL + random-head null
    """Corpus KL divergence across mechanisms and induction heads vs 20-seed random-head null.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["Induction-head attention cuts KL divergence 88%–97% yet matches random-head nulls"],
        [
            "Top: exact KL divergence (nats) at 1.00x b0, ungated (dot) vs gated (square).",
            "Bottom: top-4 induction heads (dot) vs 20-seed random-head null (bar min–max).",
        ],
        "Six panels across Pythia-70m, GPT-2, and Qwen2.5-0.5B. Top row shows exact KL "
        "divergence at 1.00x b0: raw induction-head attention cuts KL divergence by 88% to 97% "
        "relative to uniform, while leading-only trims gated KL divergence by 21% to 42%. "
        "Bottom row compares top-4 induction heads against 20-seed random-head nulls at "
        "1.00x, 2.00x, and 4.00x b0 on fresh WikiText-2, where induction heads sit inside or "
        "below the random-head null spread.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 188, 20
    x0 = 128
    top_y = fig.body_top + 28
    top_h = 152
    bot_y = top_y + top_h + 46
    bot_h = 112
    n_kl = len(KL_ARMS)
    # Pair ungated and gated KL bars above the 20-seed random-head null panels.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        kp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), top_y, panel_w, top_h),
            (0.0, 0.025),
            (0.4, n_kl + 0.6),
        )
        kp.head(f"{mlabel} (KL divergence)")
        for xt in (0.0, 0.01, 0.02):
            x = kp.x(xt)
            fig.line(x, kp.top, x, kp.top + kp.height, "line" if xt == 0 else "grid")
            fig.text(x, kp.top + kp.height + 14, f"{xt:.2f}", "small", "middle")
        for idx, (mech, label) in enumerate(KL_ARMS):
            yv = n_kl - idx
            y = kp.y(yv)
            if col == 0:
                fig.text(kp.left - 8, y + 4, label, "small", "end")
            u = _find(
                rows,
                table="mechanism_scale",
                model=model,
                mechanism=mech,
                scale=1.0,
                benchmark="wikitext-fresh",
            )
            g = _find(
                rows,
                table="gated_selective",
                model=model,
                mechanism=mech,
                scale_mode="fixed_b0",
                benchmark="wikitext-fresh",
            )
            fig.line(kp.x(0.0), y, kp.x(u["corpus_kl"]), y, "line thin")
            fig.dot(kp.x(u["corpus_kl"]), y, 3.8, "ink")
            gx = kp.x(g["corpus_kl"])
            fig.bar(gx - 3.3, y - 3.3, 6.6, 6.6, "sneutral open")

        rp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), bot_y, panel_w, bot_h),
            (-12, 4),
            (0.4, 3.6),
        )
        rp.head(f"{mlabel} (WT-2 null)")
        for xt in (-10, -5, 0, 3):
            x = rp.x(xt)
            fig.line(x, rp.top, x, rp.top + rp.height, "line" if xt == 0 else "grid")
            fig.text(x, rp.top + rp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        for r_idx, sc in enumerate((1.0, 2.0, 4.0)):
            yv = 3.0 - r_idx
            y = rp.y(yv)
            if col == 0:
                fig.text(rp.left - 8, y + 4, f"{sc:.2f}x b0", "small", "end")
            null = _find(
                rows, table="random_head_null", model=model, scale=sc, benchmark="wikitext-fresh"
            )
            ind = _find(
                rows,
                table="mechanism_scale",
                model=model,
                mechanism="induction_top4_raw",
                scale=sc,
                benchmark="wikitext-fresh",
            )
            x_lo = rp.x(null["net"]["min"])
            x_hi = rp.x(null["net"]["max"])
            x_med = rp.x(null["net"]["median"])
            fig.bar(x_lo, y - 4.0, max(2.0, x_hi - x_lo), 8.0, "sneutral open")
            fig.line(x_med, y - 6.0, x_med, y + 6.0, "curve")
            fig.dot(rp.x(ind["net"]), y, 4.2, "ink")
    ly = bot_y + bot_h + 36
    fig.dot(140, ly, 3.8, "ink")
    fig.text(150, ly + 4, "Ungated / top-4 induction heads", "small")
    fig.bar(342, ly - 3.3, 6.6, 6.6, "sneutral open")
    fig.text(354, ly + 4, "Gated KL divergence / null min–max", "small")
    fig.line(566, ly - 5, 566, ly + 5, "curve")
    fig.text(574, ly + 4, "Null median", "small")
    fig.bottom = ly + 22
    return fig


def scale_trajectory(rows: list[dict]) -> Figure:  # long-function: animated 3-panel scale sweep
    """Animated bonus-scale trajectory from 0.25x to 4.00x b0 against uniform and token oracles.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered animated :class:`Figure`.
    """
    fig = Figure(
        [
            "Single-token target oracles reach +66–+82 on WikiText-2 while every frozen heuristic"
            " stalls"
        ],
        [
            "Fresh WikiText-2 net gain across 7 measured scales (0.25x to 4.00x b0): single-token",
            "target oracle (bold), uniform oracle (dashed), ind. norm (solid), recency (dot).",
        ],
        "Animated three-panel chart (Pythia-70m, GPT-2, Qwen2.5-0.5B) stepping through seven "
        "measured bonus scales from 0.25x to 4.00x b0. The single-token target oracle climbs "
        "steeply to +66, +82, and +76 on fresh WikiText-2, whereas the uniform oracle "
        "saturates at +11, +16, and +13, and uniform, recency, and induction-head bonuses all "
        "remain at or below +3.",
    )
    fig.motion += STYLE
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(SCALES), HOLD_FROM)]
    panel_w, gap_x = 198, 22
    x0 = 62
    y_top = fig.body_top + 34
    panel_h = 205

    # Show current scale step counter at top right.
    for (cls, css), sc in zip(counter("sc", starts, CYCLE), SCALES, strict=True):
        fig.motion += css
        fig.text(
            x0 + 3 * panel_w + 2 * gap_x,
            y_top - 14,
            f"Scale: {sc:.2f}× b0",
            f"small {cls}",
            "end",
        )

    # Pair ungated and gated KL bars above the 20-seed random-head null panels.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), y_top, panel_w, panel_h),
            (0.0, 4.2),
            (-64, 88),
        )
        panel.head(mlabel)
        for xt in (1.0, 2.0, 3.0, 4.0):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"{xt:.0f}x", "small", "middle")
        for yt in (-60, -40, -20, 0, 20, 40, 60, 80):
            y = panel.y(yt)
            fig.line(panel.left, y, panel.left + panel.width, y, "line" if yt == 0 else "grid")
            if col == 0:
                fig.text(panel.left - 8, y + 4, f"{yt:+d}" if yt else "0", "small", "end")

        series_specs = (
            ("token_oracle", "curve bold"),
            ("uniform_oracle", "line sneutral dash"),
            ("induction_top4_norm", "line sneutral"),
            ("recency_exp_32", "line sneutral dot"),
            ("uniform", "line sneutral thin"),
        )
        ys_by_series: dict[str, list[float]] = {}
        for key, cls in series_specs:
            ys: list[float] = []
            for sc in SCALES:
                if key == "token_oracle":
                    row = _find(
                        rows,
                        table="oracle",
                        model=model,
                        oracle_kind="token",
                        scale=sc,
                        benchmark="wikitext-fresh",
                    )
                elif key == "uniform_oracle":
                    row = _find(
                        rows,
                        table="oracle",
                        model=model,
                        oracle_kind="uniform",
                        scale=sc,
                        benchmark="wikitext-fresh",
                    )
                else:
                    row = _find(
                        rows,
                        table="mechanism_scale",
                        model=model,
                        mechanism=key,
                        scale=sc,
                        benchmark="wikitext-fresh",
                    )
                ys.append(float(row["net"]))
            ys_by_series[key] = ys
            panel.curve(list(SCALES), ys, cls)

        # Animate one measured-step marker on token oracle and one on induction_top4_norm.
        for s_idx, (key, radius, mcls) in enumerate(
            (("token_oracle", 4.4, "ink"), ("induction_top4_norm", 3.8, "sneutral open"))
        ):
            ys = ys_by_series[key]
            frames = [translate(panel.x(sc), panel.y(y)) for sc, y in zip(SCALES, ys, strict=True)]
            stops = even_stops(frames, HOLD_FROM)
            end = stops[-1][1]
            anim_name = f"m{col}s{s_idx}"
            fig.motion += animate(anim_name, stops, CYCLE, timing="step-end", hold=end, rest=end)
            fig.dot(0, 0, radius, f"{mcls} {anim_name}")

        # Direct end labels on the rightmost panel so colour is never required.
        if col == 2:
            for key, text in (
                ("token_oracle", "Single-token oracle"),
                ("uniform_oracle", "Uniform oracle"),
                ("induction_top4_norm", "Ind. norm"),
                ("uniform", "Uniform"),
            ):
                ex, ey = panel.x(SCALES[-1]), panel.y(ys_by_series[key][-1])
                fig.text(ex - 4, ey - 7, text, "small", "end")

    ly = y_top + panel_h + 38
    fig.line(48, ly, 70, ly, "curve bold")
    fig.text(76, ly + 4, "Single-token target oracle", "small")
    fig.line(230, ly, 252, ly, "line sneutral dash")
    fig.text(258, ly + 4, "Uniform oracle", "small")
    fig.line(356, ly, 378, ly, "line sneutral")
    fig.text(384, ly + 4, "Ind. top-4 norm", "small")
    fig.line(494, ly, 516, ly, "line sneutral dot")
    fig.text(522, ly + 4, "Recency H=32", "small")
    fig.line(622, ly, 644, ly, "line sneutral thin")
    fig.text(650, ly + 4, "Uniform", "small")
    fig.bottom = ly + 22
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/token-selective-copy-bonus.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Mapping of SVG filename to :class:`Figure`.
    """
    return {
        "selective_tradeoff.svg": selective_tradeoff(rows),
        "induction_and_recency.svg": induction_and_recency(rows),
        "scale_trajectory.svg": scale_trajectory(rows),
    }
