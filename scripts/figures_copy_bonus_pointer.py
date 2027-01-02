"""Data-driven figures for papers/pointer-head-copy-bonus (#16465).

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
STRENGTHS = (0.25, 0.50, 0.75, 1.00, 1.50, 2.00)
MODEL_LABELS = (
    ("EleutherAI/pythia-70m", "Pythia-70m"),
    ("openai-community/gpt2", "GPT-2"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5-0.5B"),
)
ARCH_LABELS = (
    ("ptr_sentinel_prev", "Sentinel prev"),
    ("ptr_sentinel_curr", "Sentinel curr"),
    ("ptr_sentinel_dual", "Sentinel dual"),
    ("ptr_sentinel_nodist", "No-dist dual"),
    ("ptr_logit_dual", "Logit dual"),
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


def _find_all(rows: list[dict], **match) -> list[dict]:
    """Return every result row matching all keyword fields.

    Args:
        rows: Result rows from ``results.jsonl``.
        **match: Exact key-value pairs to match.

    Returns:
        List of matching result row dictionaries.
    """
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def pointer_tradeoff(rows: list[dict]) -> Figure:  # long-function: 3x2 grid + legend
    """Held-out LAMBADA and fresh WikiText-2 net gain across 5 pointer architectures.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["Corpus-trained pointer heads stall at or below zero on fresh WikiText-2"],
        [
            "Top: held-out LAMBADA net gain (seed 16465 dot, 3-seed dual range bar).",
            "Bottom: fresh WikiText-2 net gain against the 0 baseline (solid) and +4 target"
            " (dashed).",
        ],
        "Six panels across Pythia-70m, GPT-2, and Qwen2.5-0.5B comparing five corpus-trained "
        "token-level pointer heads on held-out LAMBADA (top row) and fresh WikiText-2 (bottom "
        "row). Across all 15 primary architecture runs, fresh WikiText-2 net gain stays at or "
        "below zero (−5 to 0 on Pythia-70m, −6 to 0 on GPT-2, and 0 on Qwen2.5-0.5B), while "
        "held-out LAMBADA spans −17 to +6.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 188, 20
    x0 = 128
    top_y = fig.body_top + 28
    panel_h = 136
    bot_y = top_y + panel_h + 46
    n_arch = len(ARCH_LABELS)
    # Place LAMBADA above WikiText-2 so each column aligns one model across both tasks.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        lp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), top_y, panel_w, panel_h),
            (-22, 16),
            (0.4, n_arch + 0.6),
        )
        lp.head(f"{mlabel} (LAMBADA)")
        for xt in (-20, -10, 0, 10):
            x = lp.x(xt)
            fig.line(x, lp.top, x, lp.top + lp.height, "line" if xt == 0 else "grid")
            fig.text(x, lp.top + lp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        wp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), bot_y, panel_w, panel_h),
            (-8, 6),
            (0.4, n_arch + 0.6),
        )
        wp.head(f"{mlabel} (WikiText-2)")
        for xt in (-6, -3, 0, 4):
            x = wp.x(xt)
            cls = "line" if xt == 0 else ("line sneutral dash" if xt == 4 else "grid")
            fig.line(x, wp.top, x, wp.top + wp.height, cls)
            fig.text(x, wp.top + wp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")

        seed_lam = [
            r["net"]
            for r in _find_all(
                rows, table="seed_stability", model=model, benchmark="lambada-heldout"
            )
        ]
        seed_wt2 = [
            r["net"]
            for r in _find_all(
                rows, table="seed_stability", model=model, benchmark="wikitext-fresh"
            )
        ]
        for idx, (arch, label) in enumerate(ARCH_LABELS):
            yv = n_arch - idx
            yl, yw = lp.y(yv), wp.y(yv)
            if col == 0:
                fig.text(lp.left - 8, yl + 4, label, "small", "end")
                fig.text(wp.left - 8, yw + 4, label, "small", "end")
            rl = _find(
                rows, table="architecture", model=model, arch=arch, benchmark="lambada-heldout"
            )
            rw = _find(
                rows, table="architecture", model=model, arch=arch, benchmark="wikitext-fresh"
            )
            fig.line(lp.x(0), yl, lp.x(rl["net"]), yl, "line thin")
            fig.line(wp.x(0), yw, wp.x(rw["net"]), yw, "line thin")
            if arch == "ptr_sentinel_dual":
                lx0, lx1 = lp.x(min(seed_lam)), lp.x(max(seed_lam))
                wx0, wx1 = wp.x(min(seed_wt2)), wp.x(max(seed_wt2))
                fig.bar(lx0, yl - 4.0, max(2.0, lx1 - lx0), 8.0, "sneutral open")
                fig.bar(wx0, yw - 4.0, max(2.0, wx1 - wx0), 8.0, "sneutral open")
            fig.dot(lp.x(rl["net"]), yl, 4.0, "ink")
            fig.dot(wp.x(rw["net"]), yw, 4.0, "ink")

    ly = bot_y + panel_h + 36
    fig.dot(140, ly, 4.0, "ink")
    fig.text(150, ly + 4, "Primary run (seed 16465)", "small")
    fig.bar(308, ly - 3.5, 14, 7.0, "sneutral open")
    fig.text(328, ly + 4, "3-seed range (Sentinel dual)", "small")
    fig.line(500, ly, 520, ly, "line sneutral dash")
    fig.text(526, ly + 4, "+4 target", "small")
    fig.bottom = ly + 22
    return fig


def pointer_kl_and_ablation(rows: list[dict]) -> Figure:  # long-function: 3x2 KL + controls
    """Exact KL divergence across architectures and controls vs trained Sentinel dual.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered :class:`Figure`.
    """
    fig = Figure(
        ["Pointer mixtures inflate KL divergence while matching shuffled-key ablations"],
        [
            "Top: exact KL divergence (nats) across all five trained pointer architectures.",
            "Bottom: fresh WikiText-2 net gain for Sentinel dual (dot) vs 5-seed controls"
            " (bar min–max).",
        ],
        "Six panels across Pythia-70m, GPT-2, and Qwen2.5-0.5B. Top row compares exact KL "
        "divergence across the five pointer heads: Logit dual stays at 0.0000 to 0.0092 nats, "
        "whereas pointer-sentinel mixtures reach 0.0236 to 0.6403 nats. Bottom row compares "
        "trained Sentinel dual against 5-seed shuffled-key and KL-matched random-init nulls on "
        "fresh WikiText-2, where trained heads sit at −2, −2, and 0.",
    )
    fig.motion += STYLE
    panel_w, gap_x = 188, 20
    x0 = 128
    top_y = fig.body_top + 28
    top_h = 136
    bot_y = top_y + top_h + 46
    bot_h = 98
    n_arch = len(ARCH_LABELS)
    # Pair exact KL divergence panels above the five-seed control ranges for each model.
    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        max_kl = 0.70 if "gpt2" in model else 0.22
        ticks_kl = (0.0, 0.3, 0.6) if "gpt2" in model else (0.0, 0.1, 0.2)
        kp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), top_y, panel_w, top_h),
            (0.0, max_kl),
            (0.4, n_arch + 0.6),
        )
        kp.head(f"{mlabel} (KL divergence)")
        for xt in ticks_kl:
            x = kp.x(xt)
            fig.line(x, kp.top, x, kp.top + kp.height, "line" if xt == 0 else "grid")
            fig.text(x, kp.top + kp.height + 14, f"{xt:.1f}", "small", "middle")
        for idx, (arch, label) in enumerate(ARCH_LABELS):
            yv = n_arch - idx
            y = kp.y(yv)
            if col == 0:
                fig.text(kp.left - 8, y + 4, label, "small", "end")
            r = _find(
                rows, table="architecture", model=model, arch=arch, benchmark="wikitext-fresh"
            )
            fig.line(kp.x(0.0), y, kp.x(r["corpus_kl"]), y, "line thin")
            cls = "sneutral open" if arch == "ptr_logit_dual" else "ink"
            if arch == "ptr_logit_dual":
                gx = kp.x(r["corpus_kl"])
                fig.bar(gx - 3.3, y - 3.3, 6.6, 6.6, cls)
            else:
                fig.dot(kp.x(r["corpus_kl"]), y, 4.0, cls)

        cp = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), bot_y, panel_w, bot_h),
            (-12, 4),
            (0.4, 2.6),
        )
        cp.head(f"{mlabel} (WT-2 controls)")
        for xt in (-10, -5, 0, 4):
            x = cp.x(xt)
            fig.line(x, cp.top, x, cp.top + cp.height, "line" if xt == 0 else "grid")
            fig.text(x, cp.top + cp.height + 14, f"{xt:+d}" if xt else "0", "small", "middle")
        dual_wt = _find(
            rows,
            table="architecture",
            model=model,
            arch="ptr_sentinel_dual",
            benchmark="wikitext-fresh",
        )["net"]
        controls = (
            ("shuffled_keys", "Shuffled keys"),
            ("random_init_kl_matched", "Random init (KL)"),
        )
        for c_idx, (ckey, clabel) in enumerate(controls):
            yv = 2.0 - c_idx
            y = cp.y(yv)
            if col == 0:
                fig.text(cp.left - 8, y + 4, clabel, "small", "end")
            cr = _find(
                rows,
                table="ablation_control",
                model=model,
                control=ckey,
                benchmark="wikitext-fresh",
            )
            x_lo = cp.x(cr["net"]["min"])
            x_hi = cp.x(cr["net"]["max"])
            x_med = cp.x(cr["net"]["median"])
            fig.bar(x_lo, y - 4.0, max(2.0, x_hi - x_lo), 8.0, "sneutral open")
            fig.line(x_med, y - 6.0, x_med, y + 6.0, "curve")
            fig.dot(cp.x(dual_wt), y, 4.0, "ink")

    ly = bot_y + bot_h + 36
    fig.dot(132, ly, 4.0, "ink")
    fig.text(142, ly + 4, "Mixture head / Sentinel dual", "small")
    fig.bar(316, ly - 3.3, 6.6, 6.6, "sneutral open")
    fig.text(328, ly + 4, "Logit dual / control min–max", "small")
    fig.line(510, ly - 5, 510, ly + 5, "curve")
    fig.text(518, ly + 4, "Control median", "small")
    fig.bottom = ly + 22
    return fig


def pointer_frontier(rows: list[dict]) -> Figure:  # long-function: animated strength sweep
    """Animated sentinel-strength sweep across 0.25x to 2.00x on fresh WikiText-2.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Rendered animated :class:`Figure`.
    """
    fig = Figure(
        ["Strength sweeps keep fresh WikiText-2 at or below zero across both heads"],
        [
            "Fresh WikiText-2 net gain across 6 measured strengths (0.25x to 2.00x): Sentinel",
            "dual (bold) vs Logit dual (dashed) against +4 target (dotted).",
        ],
        "Animated three-panel chart (Pythia-70m, GPT-2, Qwen2.5-0.5B) stepping through six "
        "measured inference-time strength multipliers from 0.25x to 2.00x. Across all 36 "
        "evaluated strength settings, both Sentinel dual and Logit dual remain at or below "
        "zero on fresh WikiText-2, never approaching the +4 target.",
    )
    fig.motion += STYLE
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(STRENGTHS), HOLD_FROM)]
    panel_w, gap_x = 198, 22
    x0 = 62
    y_top = fig.body_top + 34
    panel_h = 190
    # Show the active strength multiplier in the top right so each frame is self-contained.
    for (cls, css), st in zip(counter("st", starts, CYCLE), STRENGTHS, strict=True):
        fig.motion += css
        fig.text(
            x0 + 3 * panel_w + 2 * gap_x,
            y_top - 14,
            f"Strength: {st:.2f}×",
            f"small {cls}",
            "end",
        )

    for col, (model, mlabel) in enumerate(MODEL_LABELS):
        panel = Panel(
            fig,
            (x0 + col * (panel_w + gap_x), y_top, panel_w, panel_h),
            (0.15, 2.15),
            (-11, 6),
        )
        panel.head(mlabel)
        for xt in (0.5, 1.0, 1.5, 2.0):
            x = panel.x(xt)
            fig.line(x, panel.top, x, panel.top + panel.height, "grid")
            fig.text(x, panel.top + panel.height + 15, f"{xt:.1f}x", "small", "middle")
        for yt in (-10, -5, 0, 4):
            y = panel.y(yt)
            cls = "line" if yt == 0 else ("line sneutral dot" if yt == 4 else "grid")
            fig.line(panel.left, y, panel.left + panel.width, y, cls)
            if col == 0:
                fig.text(panel.left - 8, y + 4, f"{yt:+d}" if yt else "0", "small", "end")

        ys_by_arch: dict[str, list[float]] = {}
        for arch, cls in (
            ("ptr_sentinel_dual", "curve bold"),
            ("ptr_logit_dual", "line sneutral dash"),
        ):
            ys = [
                float(
                    _find(
                        rows,
                        table="strength_sweep",
                        model=model,
                        arch=arch,
                        strength=st,
                        benchmark="wikitext-fresh",
                    )["net"]
                )
                for st in STRENGTHS
            ]
            ys_by_arch[arch] = ys
            panel.curve(list(STRENGTHS), ys, cls)

        for s_idx, (arch, radius, mcls) in enumerate(
            (("ptr_sentinel_dual", 4.4, "ink"), ("ptr_logit_dual", 3.8, "sneutral open"))
        ):
            ys = ys_by_arch[arch]
            frames = [
                translate(panel.x(st), panel.y(y)) for st, y in zip(STRENGTHS, ys, strict=True)
            ]
            stops = even_stops(frames, HOLD_FROM)
            end = stops[-1][1]
            anim_name = f"p{col}s{s_idx}"
            fig.motion += animate(anim_name, stops, CYCLE, timing="step-end", hold=end, rest=end)
            fig.dot(0, 0, radius, f"{mcls} {anim_name}")

        if col == 2:
            fig.text(panel.x(2.0), panel.y(4) - 6, "+4 target", "small", "end")

    ly = y_top + panel_h + 38
    fig.line(120, ly, 144, ly, "curve bold")
    fig.text(150, ly + 4, "Sentinel dual (mixture)", "small")
    fig.line(316, ly, 340, ly, "line sneutral dash")
    fig.text(346, ly + 4, "Logit dual (additive shift)", "small")
    fig.line(520, ly, 544, ly, "line sneutral dot")
    fig.text(550, ly + 4, "+4 target", "small")
    fig.bottom = ly + 22
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Build all three figures for papers/pointer-head-copy-bonus.

    Args:
        rows: Result rows from ``results.jsonl``.

    Returns:
        Mapping of SVG filename to :class:`Figure`.
    """
    return {
        "pointer_tradeoff.svg": pointer_tradeoff(rows),
        "pointer_kl_and_ablation.svg": pointer_kl_and_ablation(rows),
        "pointer_frontier.svg": pointer_frontier(rows),
    }
