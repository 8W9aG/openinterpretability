"""Ink-wash illustrations for the explanation pages (#4932).

Each prompt's page, and each page of an explanation of it, shows a soft drawing behind its
header. The drawing sets the scene of the prompt. It is an illustration, not data: it shows
no unit, layer, number or mechanism, and the page labels it "Illustration".

The style follows the ink-wash painting that the maintainer chose as the reference
(https://alexwang.ai/posts/associative-memory/). This module is the one place that holds it:

- **Ink.** Every mark is one ink, with no colour of its own. The page uses the SVG as a CSS
  mask, and fills it with the ink colour of the theme (``.illustration`` in ``base.html``).
  So the drawing reads in light and dark mode, and no part of it rests on colour.
- **Marks.** A stroke is a brush path along a centreline. It tapers at the two ends
  (:func:`Brush.stroke`). A wash is a filled shape, blurred, at low opacity, and it fades
  out at the bottom (:func:`Brush.wash`). The ``ink`` filter makes the stroke edges rough.
- **Composition.** The subject is in the right two thirds of a 600 × 300 frame. The left
  third stays empty, because the page header's text is there.
- **Scenes.** :data:`SUBJECTS` is a fixed table. The first word of the prompt that is a
  trigger word of a subject chooses the scene. A prompt with no trigger word gets
  :data:`NEUTRAL`: a ridge in mist under a pine branch.
- **Reproducible.** The random wobble of each stroke has a seed from the prompt's text. So
  the same prompt gives the same drawing on each model and in each build.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

from openinterpretability.builder.figures.illustration_ink import (
    DEFS,
    HEIGHT,
    WIDTH,
    Brush,
    Point,
    _d,
    _seed,
    smooth,
)

# The motifs. Each one adds its marks to a brush, at the place that its arguments give.


def _ridge(brush: Brush, base: float, peaks: list[Point], opacity: float) -> None:
    """A range of hills as a wash, through ``peaks``, down to below the frame.

    Args:
        brush: The brush to draw with.
        base: The y of the two ends of the range.
        peaks: The tops of the hills, from left to right.
        opacity: The opacity of the wash.
    """
    line = smooth([(peaks[0][0] - 60, base), *peaks, (peaks[-1][0] + 60, base)], 8)
    bottom = [(line[-1][0], HEIGHT + 20), (line[0][0], HEIGHT + 20)]
    brush.wash(_d(line + bottom), opacity)


def _leaf(brush: Brush, x: float, y: float, angle: float, length: float, width: float) -> None:
    """A leaf or a needle from (``x``, ``y``), at ``angle`` radians.

    Args:
        brush: The brush to draw with.
        x: The base's x.
        y: The base's y.
        angle: The direction, in radians.
        length: The length.
        width: The width at the middle.
    """
    dx, dy = math.cos(angle) * length, math.sin(angle) * length
    mid = (x + dx / 2, y + dy / 2 + brush.rng.uniform(-2, 2))
    brush.stroke([(x, y), mid, (x + dx, y + dy)], width, 0.7, taper=0.9)


def _bird(brush: Brush, x: float, y: float, size: float) -> None:
    """A bird in flight, as two wing strokes that meet at (``x``, ``y``).

    Args:
        brush: The brush to draw with.
        x: The x where the wings meet.
        y: The y where the wings meet.
        size: The length of one wing.
    """
    s = size
    brush.stroke([(x - s, y - s * 0.3), (x - s * 0.4, y - s * 0.45), (x, y)], s * 0.22)
    brush.stroke([(x, y), (x + s * 0.5, y - s * 0.5), (x + s * 1.1, y - s * 0.35)], s * 0.22)


def _pine(brush: Brush) -> None:
    """A pine branch from the top right corner, with fans of fine needles.

    Args:
        brush: The brush to draw with.
    """
    brush.stroke([(610, 40), (560, 58), (520, 62), (488, 80)], 9, wobble=0.35, taper=0.4,
                 start=0.35)  # fmt: skip
    for x, y, first in [(565, 57, 0.1), (528, 63, 0.35), (492, 80, 0.55)]:
        for k in range(9):
            angle = math.pi * (first + 0.1 * k) + brush.rng.uniform(-0.06, 0.06)
            _leaf(brush, x, y, angle, 30 + brush.rng.uniform(-6, 6), 1.1)


def _bamboo(brush: Brush) -> None:
    """Two bamboo stalks at the right edge, with dark nodes and a few leaves.

    Args:
        brush: The brush to draw with.
    """
    for x0, width in [(540, 8), (575, 5.5)]:
        y = HEIGHT + 10.0
        for _ in range(6):  # six segments of 55 to 75 reach above the frame's top
            seg = brush.rng.uniform(55, 75)
            j = brush.rng.uniform
            brush.stroke([(x0 + j(-1, 1), y - 2), (x0 + j(-1.5, 1.5), y - seg / 2),
                          (x0 + j(-1, 1), y - seg + 3)], width, 0.4, wobble=0.1, taper=0.08,
                         start=0.75)  # fmt: skip
            brush.stroke([(x0 - width * 0.8, y - seg + 1), (x0, y - seg + 2.5),
                          (x0 + width * 0.8, y - seg + 1)], 2.4, 0.75, taper=0.5)  # fmt: skip
            y -= seg
    for x, y, angle in [(540, 70, 3.6), (540, 75, 3.9), (575, 130, -0.6), (575, 135, -0.3),
                        (540, 200, 3.4)]:  # fmt: skip
        _leaf(brush, x, y, angle, 46, 5)


def _willow(brush: Brush) -> None:
    """A willow branch from the top right corner, with long hanging twigs.

    Args:
        brush: The brush to draw with.
    """
    brush.stroke([(600, 0), (585, 30), (575, 55)], 6, 0.7, wobble=0.35, taper=0.4, start=0.35)
    for k in range(6):
        x0, y0 = 590 - k * 4, 15 + k * 7
        end = (x0 - 4 - k * 2, y0 + 90 + brush.rng.uniform(-10, 10))
        brush.stroke([(x0, y0), (x0 - 6 - k, y0 + 40), end], 1.5, 0.45, taper=0.5)


def _river(brush: Brush) -> None:
    """Two dry-brush lines low in the frame: water.

    Args:
        brush: The brush to draw with.
    """
    brush.stroke([(210, 285), (400, 281), (600, 287)], 2, 0.45, wobble=0.5)
    brush.stroke([(260, 292), (420, 290), (560, 293)], 1.4, 0.35, wobble=0.5)


# The scenes. Each one draws the whole frame from the motifs.


def _sunrise(brush: Brush) -> None:
    """The sun half over a misty ridge, birds in the sky, and a pine branch.

    Args:
        brush: The brush to draw with.
    """
    _ridge(brush, 240, [(250, 220), (330, 175), (400, 205), (470, 160), (560, 200), (640, 185)],
          0.16)  # fmt: skip
    _ridge(brush, 270, [(300, 255), (380, 230), (450, 250), (530, 225), (620, 245)], 0.26)
    brush.wash(brush.blob(455, 150, 46, 46, jitter=0.04), 0.12)
    arc = [math.pi * (0.95 + 1.1 * k / 10) for k in range(11)]
    brush.stroke([(455 + 44 * math.cos(a), 150 + 44 * math.sin(a)) for a in arc], 3.2, 0.55,
                 taper=0.5)  # fmt: skip
    brush.stroke([(200, 262), (380, 259), (600, 263)], 2.2, 0.5, wobble=0.5)
    for x, y, size in [(360, 95, 9), (385, 80, 7), (345, 70, 6)]:
        _bird(brush, x, y, size)
    _pine(brush)


def _calendar(brush: Brush) -> None:
    """A hanging scroll calendar with twelve day squares, beside bamboo.

    Args:
        brush: The brush to draw with.
    """
    _bamboo(brush)
    brush.stroke([(540, 40), (470, 60), (420, 62)], 1.6, 0.6, taper=0.1, start=0.8)
    for y in (64, 252):  # the top and bottom rods
        brush.stroke([(338, y), (420, y - 1), (502, y + 1)], 6, taper=0.2, start=0.7)
    brush.wash("M346,68 L494,68 L494,250 L346,250 Z", 0.08)
    for x in (348, 492):  # the paper's edges
        brush.stroke([(x, 70), (x, 160), (x, 248)], 1.4, 0.45, taper=0.2, start=0.6)
    for i in range(12):
        cx, cy, s = 372 + (i % 4) * 32, 110 + (i // 4) * 42, 11
        j = brush.rng.uniform
        box = [(cx - s, cy - s), (cx + s, cy - s + j(-1, 1)), (cx + s, cy + s),
               (cx - s + j(-1, 1), cy + s), (cx - s, cy - s + 2)]  # fmt: skip
        brush.stroke(box, 1.5, 0.55, taper=0.1, start=0.7)
        brush.dot(cx, cy, 1.8)
    _ridge(brush, 300, [(200, 280), (300, 268), (420, 285)], 0.12)


def _tower(brush: Brush) -> None:
    """The Eiffel Tower rising out of mist above rooftops and the river, under a willow.

    Args:
        brush: The brush to draw with.
    """
    cx, top, base = 470, 30, 268
    for side in (-1, 1):
        brush.stroke([(cx + side * 62, base), (cx + side * 34, 200), (cx + side * 14, 120),
                      (cx + side * 4, 55), (cx, top)], 6, taper=0.25, start=0.4)  # fmt: skip
        brush.stroke([(cx + side * 40, base), (cx + side * 24, 205), (cx + side * 9, 125)], 3,
                     0.55, taper=0.3, start=0.4)  # fmt: skip
    arch = [(cx - 44, base), (cx - 30, 236), (cx, 224), (cx + 30, 236), (cx + 44, base)]
    brush.stroke(arch, 3.5, 0.7, taper=0.3, start=0.5)
    for y, half in [(200, 38), (128, 18)]:  # the platforms
        brush.stroke([(cx - half - 6, y), (cx, y - 1), (cx + half + 6, y)], 5, taper=0.2,
                     start=0.6)  # fmt: skip
    for y1, y2, h1, h2 in [(205, 260, 33, 55), (135, 195, 16, 33), (60, 122, 4, 14)]:
        for side in (-1, 1):  # the lattice
            brush.stroke([(cx + side * h1, y1), (cx - side * h2 * 0.2, (y1 + y2) / 2),
                          (cx + side * h2 * 0.7, y2)], 1.1, 0.35, taper=0.3)  # fmt: skip
    brush.stroke([(cx, top), (cx, top - 14)], 1.6, 0.7, taper=0.3)
    brush.wash(brush.blob(470, 255, 170, 22), 0.2)
    _ridge(brush, 300, [(230, 272), (290, 262), (350, 270), (410, 260), (560, 266), (640, 262)],
          0.16)  # fmt: skip
    _river(brush)
    _willow(brush)
    _bird(brush, 330, 90, 7)


def _square(brush: Brush) -> None:
    """A square in four brush strokes inside an open ink circle, beside bamboo.

    Args:
        brush: The brush to draw with.
    """
    arc = [math.pi * (0.6 + 1.75 * k / 16) for k in range(17)]
    brush.stroke([(420 + 92 * math.cos(a), 150 + 92 * math.sin(a)) for a in arc], 7, 0.55,
                 wobble=0.4, taper=0.35, start=0.2)  # fmt: skip
    corners = [(370, 102), (468, 100), (470, 198), (368, 200)]
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        mid = ((a[0] + b[0]) / 2 + brush.rng.uniform(-2, 2), (a[1] + b[1]) / 2)
        brush.stroke([a, mid, b], 4.5, 0.75, taper=0.3, start=0.45)
    _bamboo(brush)
    _ridge(brush, 300, [(220, 282), (320, 270), (430, 284)], 0.12)


def _landscape(brush: Brush) -> None:
    """The neutral scene: a ridge in mist, birds, and a pine branch.

    Args:
        brush: The brush to draw with.
    """
    _ridge(brush, 250, [(260, 230), (340, 190), (420, 215), (500, 175), (600, 205)], 0.16)
    _ridge(brush, 275, [(300, 262), (400, 240), (480, 258), (580, 236)], 0.24)
    brush.wash(brush.blob(450, 250, 180, 20), 0.14)
    for x, y, size in [(380, 110, 8), (402, 96, 6)]:
        _bird(brush, x, y, size)
    _pine(brush)


@dataclass(frozen=True)
class Subject:
    """One scene, the words that choose it, and its alt text."""

    name: str
    words: frozenset[str]  # lower case, whole words
    draw: Callable[[Brush], None]
    alt: str


SUBJECTS = (
    Subject("sun", frozenset({"sun", "sunrise", "sunset", "sky", "dawn", "rises"}),
            _sunrise, "the sun rising over a misty mountain ridge, birds in the sky above"),
    Subject("calendar", frozenset({"week", "weeks", "year", "years", "month", "months", "days",
                                   "calendar"}),
            _calendar, "a hanging scroll calendar with twelve day squares, beside bamboo"),
    Subject("tower", frozenset({"eiffel", "tower", "paris", "france", "french"}),
            _tower, "the Eiffel Tower rising out of mist above the rooftops and the river"),
    Subject("square", frozenset({"square", "squares", "sides", "triangle", "triangles"}),
            _square, "a square in four brush strokes inside an open ink circle, beside bamboo"),
)  # fmt: skip
"""The scenes that a prompt can choose, by a trigger word."""

NEUTRAL = Subject("landscape", frozenset(), _landscape,
                  "a ridge of hills in mist, two birds, and a pine branch")  # fmt: skip
"""The scene of a prompt that has no trigger word."""


def subject_for(prompt: str) -> Subject:
    """The scene of ``prompt``: the subject of its first trigger word, else :data:`NEUTRAL`.

    Args:
        prompt: The prompt's text.

    Returns:
        The subject of the scene.

    Examples:
        >>> subject_for("A week has seven days and a year has twelve").name
        'calendar'
        >>> subject_for("The cat sat on the").name
        'landscape'
    """
    for word in re.findall(r"[a-z]+", prompt.lower()):
        for subject in SUBJECTS:
            if word in subject.words:
                return subject
    return NEUTRAL


@dataclass(frozen=True)
class Illustration:
    """A drawing of a prompt's scene, and the alt text that describes it."""

    svg: str
    alt: str


def illustrate(prompt: str) -> Illustration:
    """The drawing of ``prompt``'s scene. The same prompt gives the same drawing.

    Args:
        prompt: The prompt's text. It chooses the scene and seeds the wobble.

    Returns:
        The SVG and its alt text.

    Examples:
        >>> drawn = illustrate("The sun rises in the")
        >>> drawn.alt
        'Illustration: the sun rising over a misty mountain ridge, birds in the sky above'
        >>> drawn == illustrate("The sun rises in the")
        True
    """
    subject = subject_for(prompt)
    brush = Brush(prompt)
    subject.draw(brush)
    alt = f"Illustration: {subject.alt}"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">'
           f"<title>{escape(alt)}</title>{DEFS.format(seed=_seed(prompt) % 997)}"
           f'<g fill="#000">{"".join(brush.marks)}</g></svg>')  # fmt: skip
    return Illustration(svg, alt)
