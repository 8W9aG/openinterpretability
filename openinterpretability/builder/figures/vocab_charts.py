"""The chart of the tokens that a unit's output direction promotes and suppresses.

:mod:`openinterpretability.builder.figures.charts` holds the other charts and exports every name
here.
"""

from __future__ import annotations

import math
from functools import partial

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

    Returns:
        The chart's coordinates, labels and table, or ``None`` with no z-scores.

    Examples:
        >>> from types import SimpleNamespace
        >>> lists = {"promoted": [" cat"], "promoted_z": [4.0],
        ...          "suppressed": [], "suppressed_z": []}
        >>> lens = {f"{lens}_{name}": v for lens, *_ in LENSES for name, v in lists.items()}
        >>> chart = vocab_chart(SimpleNamespace(**lens))
        >>> chart["panels"][0]["rows"][0]["label"]
        '␣cat · z = +4.00 · #1 promoted'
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
