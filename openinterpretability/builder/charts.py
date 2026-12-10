"""Static SVG chart geometry for experiment pages, computed at build time.

Each function returns plain coordinates and labels; the templates draw them.
"""

from __future__ import annotations

import math
from functools import partial

from openinterpretability.builder.statuses import MAP_STATUSES
from openinterpretability.core.schemas import Histogram

# The size of every chart's text, in CSS pixels (#5660). A chart draws at its natural size:
# its width and height equal its viewBox. So a reader sees this size at any screen width.
# It matches the page's small text (Tailwind's text-xs).
CHART_TEXT_PX = 12
# A hand-drawn diagram (the About page's taxonomy) keeps the text sizes it was drawn with,
# 9 to 14. It draws at this multiple of its viewBox, so its 9 px labels read at about 11 px.
# Its widest part, 760 wide, then fits the 960 px content column
# (labinacan.site.css's COLUMN_REM, #5726).
DIAGRAM_SCALE = 1.26


def histogram_bars(hist: Histogram | None, width: int = 600, height: int = 140) -> list[dict]:
    """SVG bar geometry with log-scaled heights because activations are heavy-tailed.

    Args:
        hist: The activation histogram to draw, or None when the record lacks one.
        width: The SVG viewport width in pixels.
        height: The SVG viewport height in pixels.
    """
    if hist is None or not hist.counts:
        return []
    peak = math.log1p(max(hist.counts)) or 1.0
    bar_w = width / len(hist.counts)
    bars = []
    for i, count in enumerate(hist.counts):
        h = height * math.log1p(count) / peak
        bars.append(
            {
                "x": round(i * bar_w, 2),
                "y": round(height - h, 2),
                "w": round(max(bar_w - 1, 0.5), 2),
                "h": round(h, 2),
                "label": f"[{hist.bin_edges[i]:.3g}, {hist.bin_edges[i + 1]:.3g}): {count}",
            }
        )
    return bars


PROBE_ROWS = (
    ("hard_negative", "Hard negatives", "stay below"),
    ("positive_holdout", "Positive holdouts", "reach it"),
)


def probe_chart(verdict, scale: float | None, width: int = 640) -> dict | None:
    """Strip-chart geometry: each activation probe as a dot on one pole-strength axis.

    The reviewer's threshold (``activation_threshold × max activation``) is the line a
    hard negative must stay below and a holdout must reach. Dots that would overlap are
    dodged vertically within their row, so every probe stays visible.

    Args:
        verdict: The experiment's verification verdict with probe results and policy.
        scale: The pole's maximum activation from the scan, which sets the axis scale.
        width: The SVG viewport width in pixels.
    """
    if verdict is None or verdict.policy is None or not scale:
        return None
    kinds = {kind for kind, *_ in PROBE_ROWS}
    tests = [
        t for t in verdict.adversarial_test_results if t.kind in kinds and t.activation is not None
    ]
    if not tests:
        return None
    threshold = verdict.policy.activation_threshold * scale
    lo = min(0.0, *(t.activation for t in tests))  # keep 0 and scan max inside the axis
    hi = max(scale, *(t.activation for t in tests))
    left, right = 132, width - 12
    r, row_gap, top = 5, 64, 34
    x = partial(_axis_x, lo=lo, hi=hi, left=left, right=right)
    rows = []
    for i, (kind, label, expect) in enumerate(PROBE_ROWS):
        cy = top + 24 + i * row_gap
        group = sorted((t for t in tests if t.kind == kind), key=lambda t: t.activation)
        dots = _probe_dots(group, x, cy, r, scale)
        passed = sum(d["passed"] for d in dots)
        row = {"label": label, "expect": expect, "y": cy, "dots": dots}
        rows.append({**row, "passed": passed, "n": len(dots)})
    axis_y = top + 24 + len(PROBE_ROWS) * row_gap - 24
    return {
        "width": width,
        "height": axis_y + 20,
        "left": left,
        "right": right,
        "top": top,
        "axis_y": axis_y,
        "rows": rows,
        "r": r,
        "threshold": threshold,
        "threshold_x": x(threshold),
        "threshold_frac": verdict.policy.activation_threshold,
        "zero_x": x(0.0),
        "max_x": x(scale),
        "scale": scale,
    }


def _axis_x(v: float, *, lo: float, hi: float, left: float, right: float) -> float:
    """Map an activation value to its horizontal SVG pixel position.

    Args:
        v: The activation value to place on the axis.
        lo: The minimum value on the axis.
        hi: The maximum value on the axis.
        left: The left pixel coordinate of the axis.
        right: The right pixel coordinate of the axis.
    """
    return round(left + (right - left) * (v - lo) / ((hi - lo) or 1.0), 2)


def _probe_dots(group, x, cy: float, r: float, scale: float) -> list[dict]:
    """One row's dots, each dodged vertically off the dots already placed.

    Args:
        group: Probe test results for one row, sorted by activation.
        x: Callable that maps an activation value to an SVG x coordinate.
        cy: The row's center y coordinate in pixels.
        r: The dot radius in pixels.
        scale: The pole's maximum activation, used to format percentage labels.
    """
    placed: list[tuple[float, float]] = []
    dots = []
    for t in group:
        cx = x(t.activation)
        for dy in (0, -10, 10, -20, 20):
            if all((cx - px) ** 2 + (cy + dy - py) ** 2 >= (2 * r + 1) ** 2 for px, py in placed):
                break
        placed.append((cx, cy + dy))
        prompt = t.prompt if len(t.prompt) <= 160 else t.prompt[:157] + "…"
        dots.append(
            {
                "cx": cx,
                "cy": cy + dy,
                "passed": t.passed,
                "label": f"{'passed' if t.passed else 'failed'} · {t.activation:.3f} "
                f"({t.activation / scale:.0%} of max)\n{prompt}",
            }
        )
    return dots


LENSES = (
    (
        "jacobian",
        "Jacobian lens",
        "Output direction transported to the final layer with the "
        "context-averaged Jacobian (Gurnee et al., 2026)",
    ),
    ("logit", "Logit lens", "Output direction read directly through the unembedding (J = I)"),
)
VISIBLE_WHITESPACE = str.maketrans({" ": "␣", "\n": "↵", "\t": "⇥"})


def _nice_step(span: float, max_ticks: int = 4) -> float:
    """The smallest 1/2/5 × 10ⁿ step that splits ``span`` into at most ``max_ticks``.

    Args:
        span: The positive axis range from zero to the maximum value.
        max_ticks: The maximum number of tick intervals to allow on each side.
    """
    if span <= 0:
        return 1.0
    base = 10 ** math.floor(math.log10(span / max_ticks))
    return next(m * base for m in (1, 2, 5, 10) if span / (m * base) <= max_ticks)


def _bar_path(x0: float, x1: float, y: float, h: float, r: float = 4) -> str:
    """A bar from the baseline ``x0`` to ``x1``: square at the baseline, rounded at the end.

    Args:
        x0: The baseline x coordinate where the bar starts.
        x1: The tip x coordinate where the bar ends.
        y: The top y coordinate of the bar.
        h: The bar height in pixels.
        r: The corner radius at the bar tip in pixels.
    """
    sign = 1 if x1 >= x0 else -1
    r = min(r, abs(x1 - x0), h / 2)
    tip = x1 - sign * r
    return (
        f"M{x0:.2f} {y:.2f}H{tip:.2f}Q{x1:.2f} {y:.2f} {x1:.2f} {y + r:.2f}"
        f"V{y + h - r:.2f}Q{x1:.2f} {y + h:.2f} {tip:.2f} {y + h:.2f}H{x0:.2f}Z"
    )


def vocab_chart(lens, width: int = 360) -> dict | None:
    """Diverging bars of each lens's top promoted and suppressed tokens by vocabulary z-score.

    One panel per lens, on a shared axis (z-scores are scale-invariant, so the lenses are
    comparable). Rows run from the most promoted token down to the most suppressed. Each
    token's label sits on the far side of zero from its bar. Records without z-scores get
    no chart. The page lists their tokens instead.

    Args:
        lens: The submission's vocabulary lens object, or None.
        width: Each lens panel's SVG viewport width in pixels.
    """
    lists = _vocab_lists(lens)
    if lists is None:
        return None
    zmax = max((abs(v) for pairs in lists.values() for _, v in pairs), default=0.0) or 1.0
    step = _nice_step(zmax)
    reach = math.ceil(zmax / step) * step
    zero, half = width / 2, width / 2 - 6
    bar, pitch, gap, top = 11, 15, 10, 4

    x = partial(_zero_x, zero=zero, half=half, reach=reach)
    panels = []
    for key, title, hint in LENSES:
        # Reverse suppressed tokens so the most strongly suppressed token sits at the bottom.
        sides = (
            ("promoted", lists[key, "promoted"]),
            ("suppressed", lists[key, "suppressed"][::-1]),
        )
        rows = _vocab_rows(sides, x, zero, top, bar, pitch, gap)
        panels.append({"key": key, "title": title, "hint": hint, "rows": rows})
    axis_y = max((len(p["rows"]) for p in panels), default=0) * pitch + top + gap
    ticks = [
        (x(i * step), f"{i * step:+g}" if i else "0")
        for i in range(-round(reach / step), round(reach / step) + 1)
    ]
    return {
        "width": width,
        "height": axis_y + 18,
        "bar": bar,
        "pitch": pitch,
        "zero_x": zero,
        "axis_y": axis_y,
        "ticks": ticks,
        "panels": panels,
        "table": _vocab_table(lists),
    }


def _vocab_lists(lens) -> dict | None:
    """(lens, side) -> [(token, z)], or ``None`` when a list has no z-scores.

    Args:
        lens: The submission's vocabulary lens object, or None.
    """
    if lens is None:
        return None
    lists = {}
    for key, *_ in LENSES:
        for side in ("promoted", "suppressed"):
            tokens, z = getattr(lens, f"{key}_{side}"), getattr(lens, f"{key}_{side}_z")
            if z is None or len(z) != len(tokens):
                return None
            lists[key, side] = list(zip(tokens, z, strict=True))
    return lists


def _zero_x(v: float, *, zero: float, half: float, reach: float) -> float:
    """Map a signed z-score to its horizontal SVG pixel position around ``zero``.

    Args:
        v: The signed z-score to place.
        zero: The pixel coordinate of z = 0.
        half: Half the usable chart width in pixels.
        reach: The maximum absolute z-score on the symmetric axis.
    """
    return round(zero + half * v / reach, 2)


def _vocab_rows(sides, x, zero: float, top: float, bar: float, pitch: float, gap: float):
    """One panel's rows: the promoted tokens, then the suppressed ones, most suppressed last.

    Args:
        sides: Ordered ``(side, pairs)`` tuples of ``(token, z)`` rows to place.
        x: Callable that maps a signed z-score to an SVG x coordinate.
        zero: The pixel coordinate of z = 0.
        top: The starting y coordinate for the first row.
        bar: The height of each bar in pixels.
        pitch: Vertical distance between consecutive row tops in pixels.
        gap: Extra vertical space between promoted and suppressed groups.
    """
    rows, y = [], top
    for side, pairs in sides:
        for i, (token, z) in enumerate(pairs):
            rank = i + 1 if side == "promoted" else len(pairs) - i
            shown = token.translate(VISIBLE_WHITESPACE)
            rows.append(
                {
                    "promoted": side == "promoted",
                    "y": y,
                    "d": _bar_path(zero, x(z), y, bar),
                    "text": shown if len(shown) <= 22 else shown[:21] + "…",
                    "text_x": zero - 6 if z >= 0 else zero + 6,
                    "anchor": "end" if z >= 0 else "start",
                    "label": f"{shown} · z = {z:+.2f} · #{rank} {side}",
                }
            )
            y += pitch
        y += gap
    return rows


def _vocab_table(lists: dict) -> list[dict]:
    """The same tokens as a table, one row per rank, for screen readers and copying.

    Args:
        lists: ``(lens, side)`` mapping to ordered ``(token, z)`` pairs.
    """
    return [
        {
            "rank": i + 1,
            **{
                f"{key}_{side}": lists[key, side][i] if i < len(lists[key, side]) else None
                for key, *_ in LENSES
                for side in ("promoted", "suppressed")
            },
        }
        for i in range(max(len(pairs) for pairs in lists.values()))
    ]


CAUSAL_KINDS = (("sufficiency", "Sufficiency"), ("necessity", "Necessity"))


def causal_chart(causal, counterfactuals, width: int = 640) -> dict | None:
    """Bar geometry: each pair's sufficiency and necessity percentile against the 0.5 line.

    A percentile ranks the unit's |effect| among the matched units' (protocol ≥ 0.5).
    So 0.5 is the baseline: as influential as a unit that changes as much. Each pair gets
    a row of two bars, and a final row holds the medians, which are the recorded scores.
    Records without per-pair effects get the median row alone. Records before 0.5 scored
    a fraction of the gap instead. That has no such baseline, so they get no chart.

    Args:
        causal: The verdict's causal metrics object, or None.
        counterfactuals: The submission's counterfactual pairs, used for bar tooltips.
        width: The SVG viewport width in pixels.
    """
    if causal is None or causal.target is None:
        return None
    left, right = 132, width - 48
    bar, gap, row_h, top = 9, 2, 34, 30

    x = partial(_fraction_x, left=left, right=right)
    bars = partial(_causal_bars, x=x, left=left, bar=bar, gap=gap)
    rows = []
    for p in causal.pairs:
        y = top + len(rows) * row_h
        values = _pair_values(p, counterfactuals)
        rows.append({"label": f"Pair {p.pair_index + 1}", "y": y, "bars": bars(y, values)})
    # Add extra spacing above the summary row only when per-pair rows precede it.
    median_y = top + len(rows) * row_h + (10 if rows else 0)
    detail = f" · median of {causal.pairs_scored} pairs" if causal.pairs_scored else ""
    medians = {
        "sufficiency": (causal.sufficiency_score, detail),
        "necessity": (causal.necessity_score, detail),
    }
    median = {"label": "Median (score)", "y": median_y, "bars": bars(median_y, medians)}
    axis_y = median_y + 2 * bar + gap + 10
    return {
        "width": width,
        "height": axis_y + 20,
        "left": left,
        "right": right,
        "top": top,
        "axis_y": axis_y,
        "rows": rows,
        "median": median,
        "rule_y": median_y - 8 if rows else None,
        "bar": bar,
        "baseline_x": x(0.5),
        "ticks": [(x(v), f"{v:g}") for v in (0, 0.25, 0.5, 0.75, 1)],
    }


def _fraction_x(v: float, *, left: float, right: float) -> float:
    """Map a percentile in ``[0, 1]`` to its horizontal SVG pixel position.

    Args:
        v: The percentile fraction between 0 and 1.
        left: The left pixel coordinate of the axis.
        right: The right pixel coordinate of the axis.
    """
    return round(left + (right - left) * v, 2)


def _causal_bars(y: float, values: dict, *, x, left: float, bar: float, gap: float) -> list[dict]:
    """A row's two bars, sufficiency above necessity.

    Args:
        y: The top y coordinate of the row in pixels.
        values: Mapping from causal kind to ``(percentile, tooltip_detail)``.
        x: Callable that maps a percentile fraction to an SVG x coordinate.
        left: The left pixel coordinate where bars start.
        bar: The height of each bar in pixels.
        gap: Vertical space between the sufficiency and necessity bars.
    """
    out = []
    for i, (kind, label) in enumerate(CAUSAL_KINDS):
        value, detail = values[kind]
        out.append(
            {
                "kind": kind,
                "y": round(y + i * (bar + gap), 2),
                "w": round(x(value) - left, 2) if value is not None else None,
                "value": value,
                "label": f"{label}: " + ("—" if value is None else f"{value:.2f}") + detail,
            }
        )
    return out


def _pair_values(p, counterfactuals) -> dict[str, tuple[float | None, str]]:
    """Extract sufficiency and necessity percentiles and tooltip text for one pair.

    Args:
        p: One per-pair causal result from ``causal.pairs``.
        counterfactuals: The submission's counterfactual pairs, indexed by ``p.pair_index``.
    """
    pair = counterfactuals[p.pair_index] if p.pair_index < len(counterfactuals) else None
    prompts = f"\n{pair.base_prompt} → {pair.counterfactual_prompt}" if pair else ""
    values = {}
    for kind, _ in CAUSAL_KINDS:
        patch = getattr(p, kind)
        values[kind] = (
            patch.percentile,
            f" · effect {patch.effect:.3g} (matched |effect| median "
            f"{patch.null_median:.3g}, max {patch.null_max:.3g}){prompts}",
        )
    return values


def best_status(neuron) -> str:
    """The best status of the neuron's poles, in ``MAP_STATUSES`` order.

    Args:
        neuron: The unit node whose pole standings to inspect.
    """
    statuses = {st.status for st in neuron.standings.values()}
    return next(s for s in MAP_STATUSES if s in statuses)


def stopped_label(neuron) -> str:
    """The tooltip text of a neuron whose scans all stopped.

    Args:
        neuron: The stopped unit node with its label and stop outcomes.
    """
    return f"{neuron.label} · scan stopped: " + ", ".join(neuron.outcomes)


def pole_text(neuron) -> str:
    """Each pole of the neuron and its status, for example ``positive VERIFIED``.

    Args:
        neuron: The unit node whose pole standings to format.
    """
    return ", ".join(f"{side} {st.status}" for side, st in neuron.standings.items()).replace(
        "_", " "
    )
