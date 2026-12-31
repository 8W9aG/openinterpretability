"""The ink of the explanation pages' illustrations: frame, filters and brush (#4932).

:mod:`openinterpretability.builder.figures.illustrations` draws the scenes with these marks, and its
docstring gives the style.
"""

from __future__ import annotations

import hashlib
import math
import random

WIDTH, HEIGHT = 600, 300
"""The frame of each drawing, in SVG user units."""

Point = tuple[float, float]

DEFS = """<defs>
<filter id="ink" x="-10%" y="-10%" width="120%" height="120%">
<feTurbulence type="fractalNoise" baseFrequency="0.06" numOctaves="2" seed="{seed}"/>
<feDisplacementMap in="SourceGraphic" scale="3.5"/>
<feGaussianBlur stdDeviation="0.35"/>
</filter>
<filter id="wash" x="-30%" y="-30%" width="160%" height="160%">
<feTurbulence type="fractalNoise" baseFrequency="0.02" numOctaves="3" seed="{seed}"/>
<feDisplacementMap in="SourceGraphic" scale="18"/>
<feGaussianBlur stdDeviation="5"/>
</filter>
<linearGradient id="fadeg" x1="0" y1="0" x2="0" y2="1">
<stop offset="0.55" stop-color="#fff"/><stop offset="1" stop-color="#fff" stop-opacity="0"/>
</linearGradient>
<mask id="fade" maskUnits="userSpaceOnUse" x="-50" y="-50" width="700" height="400">
<rect x="-50" y="-50" width="700" height="400" fill="url(#fadeg)"/>
</mask>
</defs>"""
"""The filters and the fade that every drawing uses. ``{seed}`` comes from the prompt."""


def _seed(text: str) -> int:
    """A stable integer from ``text``, the same in each process (``hash`` is not).

    Args:
        text: The text to seed from.
    """
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16)


def smooth(points: list[Point], steps: int = 12) -> list[Point]:
    """The Catmull-Rom curve through ``points``, with ``steps`` points for each segment.

    Args:
        points: The points that the curve goes through, in order.
        steps: The number of points for each segment.

    Returns:
        The points of the curve, from the first point to the last.

    Examples:
        >>> smooth([(0, 0), (10, 0)], steps=2)
        [(0.0, 0.0), (5.0, 0.0), (10, 0)]
    """
    pts = [points[0], *points, points[-1]]
    out: list[Point] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(steps):
            t = k / steps
            out.append(tuple(  # type: ignore[arg-type]
                0.5 * (2 * p1[j] + (p2[j] - p0[j]) * t
                       + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t * t
                       + (3 * p1[j] - p0[j] - 3 * p2[j] + p3[j]) * t ** 3)
                for j in range(2)))  # fmt: skip
    out.append(points[-1])
    return out


def _d(points: list[Point]) -> str:
    """An SVG path that joins ``points`` and closes.

    Args:
        points: The corners of the shape, in order.
    """
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + " Z"


class Brush:
    """The marks of one drawing, with the random wobble that its prompt seeds."""

    def __init__(self, prompt: str) -> None:
        """An empty drawing.

        Args:
            prompt: The prompt's text. It seeds the wobble.
        """
        self.rng = random.Random(_seed(prompt))
        self.marks: list[str] = []

    def stroke(self, points: list[Point], width: float, opacity: float = 0.8, *,
               wobble: float = 0.25, taper: float = 0.6, start: float = 0.0) -> None:  # fmt: skip
        """A brush stroke along ``points``, ``width`` wide at its middle.

        Its width follows ``sin(pi t) ** taper`` along the stroke, so it tapers to the two
        ends. ``start`` is the lowest fraction of the width, so that a stalk or a rod keeps
        a blunt end. ``wobble`` changes the width at random by up to that fraction.

        Args:
            points: The centreline, through which a smooth curve goes.
            width: The width at the middle of the stroke.
            opacity: The opacity of the ink.
            wobble: The largest random change of the width, as a fraction.
            taper: The power of the width profile. A smaller power gives a blunter stroke.
            start: The smallest fraction of the width along the stroke.

        Examples:
            >>> brush = Brush("x")
            >>> brush.stroke([(0, 0), (10, 0)], 2, wobble=0)
            >>> brush.marks[0][:30]
            '<path d="M0.0,0.0 L0.5,0.4 L1.'
        """
        line = smooth(points)
        left, right = [], []
        last = len(line) - 1
        for i, (x, y) in enumerate(line):
            a, b = line[max(i - 1, 0)], line[min(i + 1, last)]
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / length, dx / length
            profile = max(start, math.sin(math.pi * i / last)) ** taper
            half = width * profile * (1 + self.rng.uniform(-wobble, wobble)) / 2
            left.append((x + nx * half, y + ny * half))
            right.append((x - nx * half, y - ny * half))
        self.marks.append(f'<path d="{_d(left + right[::-1])}" fill-opacity="{opacity}" '
                          'filter="url(#ink)"/>')  # fmt: skip

    def wash(self, d: str, opacity: float) -> None:
        """A wash of ink over the path ``d``, blurred, that fades out at the bottom.

        Args:
            d: The SVG path of the wash.
            opacity: The opacity of the ink.

        Examples:
            >>> brush = Brush("x")
            >>> brush.wash("M0,0 L9,9 Z", 0.1)
            >>> brush.marks[0][:45]
            '<g mask="url(#fade)"><path d="M0,0 L9,9 Z" fi'
        """
        self.marks.append(f'<g mask="url(#fade)"><path d="{d}" fill-opacity="{opacity}" '
                          'filter="url(#wash)"/></g>')  # fmt: skip

    def dot(self, x: float, y: float, r: float, opacity: float = 0.6) -> None:
        """A small ink dot at (``x``, ``y``).

        Args:
            x: The centre's x.
            y: The centre's y.
            r: The radius, before a small random change.
            opacity: The opacity of the ink.

        Examples:
            >>> brush = Brush("x")
            >>> brush.dot(5, 6, 2)
            >>> brush.marks[0].startswith('<circle cx="5.0" cy="6.0" r="')
            True
        """
        r += self.rng.uniform(-0.3, 0.3)
        self.marks.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" '
                          f'fill-opacity="{opacity}" filter="url(#ink)"/>')  # fmt: skip

    def blob(self, cx: float, cy: float, rx: float, ry: float, jitter: float = 0.18) -> str:
        """The path of a rough ellipse at (``cx``, ``cy``), for a wash.

        Args:
            cx: The centre's x.
            cy: The centre's y.
            rx: The radius along x.
            ry: The radius along y.
            jitter: The largest random change of the radius, as a fraction.

        Returns:
            The path's ``d`` attribute.

        Examples:
            >>> Brush("x").blob(0, 0, 10, 5, jitter=0)[:12]
            'M10.0,0.0 L9'
        """
        pts = []
        for k in range(10):
            a = 2 * math.pi * k / 10
            r = 1 + self.rng.uniform(-jitter, jitter)
            pts.append((cx + rx * r * math.cos(a), cy + ry * r * math.sin(a)))
        return _d(smooth([*pts, pts[0]], 6))
