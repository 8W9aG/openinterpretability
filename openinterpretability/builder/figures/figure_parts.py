"""What every figure of an explanation page shares: its style, its markers and its file.

:mod:`openinterpretability.builder.figures.explanation_figures` draws the figures and exports
every name here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from labinacan.figures.svg import Figure

STATIC = "*{animation:none!important}"  # the static copy: every mark at its resting frame

CYCLE = "9s"

DEFS = (
    '<defs><pattern id="hatch" patternUnits="userSpaceOnUse" width="5" height="5" '
    'patternTransform="rotate(45)"><path d="M0 0V5" class="hatchline"/></pattern></defs>'
)

EXTRA = (
    ".hatchline{stroke:var(--ink2);stroke-width:1.4}.fhatch{fill:url(#hatch)}"
    ".dashed{stroke-dasharray:4 3}.outline{fill:var(--surface);stroke:var(--ink2);stroke-width:1.4}"
    ".edge{fill:none;stroke:var(--ink2);stroke-opacity:.55}.cell{stroke:var(--surface)}"
    ".oncell{fill:#ffffff;font-size:11px}"
)

# A status's marker: its shape names it, so colour is never needed.
MARKERS = {"VERIFIED": "circle", "NEEDS_REVISION": "triangle", "REJECTED": "square"}


@dataclass
class Drawn:
    """One figure of a page: its file name, the SVG, its static copy and what it says."""

    name: str
    title: str
    svg: str
    alt: str
    table: list[list[str]] = field(default_factory=list)  # header row first
    static: str | None = None  # the last frame, when the figure moves


def _figure(title: str, subtitle: str, alt: str) -> Figure:
    """Create a styled SVG figure with shared hatch definitions and CSS rules.

    Args:
        title: Main heading displayed at the top of the figure.
        subtitle: Explanatory line displayed below ``title``.
        alt: Accessible text description of the figure.
    """
    fig = Figure([title], [subtitle], alt)
    fig.marks.append(DEFS)
    fig.motion = EXTRA
    return fig


def _finish(name: str, fig: Figure, table: list[list[str]], moves: bool = False) -> Drawn:
    """Render ``fig`` to SVG, plus a static copy when ``moves`` is true.

    Args:
        name: Short file stem used for ``fig-<name>.svg``.
        fig: Populated figure object ready to render.
        table: Accessible data table with the header row first.
        moves: Whether to also render a non-animated static frame.
    """
    title = fig.alt.split(".")[0]
    svg = fig.render()
    static = None
    if moves:
        fig.motion += STATIC
        static = fig.render()
    return Drawn(name, title, svg, fig.alt, table, static)


def _marker(fig: Figure, x: float, y: float, status: str, css_class: str = "fc1") -> None:
    """Draw the status marker shape at ``(x, y)`` so colour is not needed.

    Args:
        fig: Target figure receiving the marker mark.
        x: Horizontal centre of the marker, in pixels.
        y: Vertical centre of the marker, in pixels.
        status: Verdict status string that selects the marker shape.
        css_class: CSS fill class for filled marker shapes.
    """
    shape = MARKERS.get(status)
    if shape == "circle":
        fig.dot(x, y, 5, css_class)
    elif shape == "triangle":
        fig.path([(x, y - 6), (x + 5.5, y + 4), (x - 5.5, y + 4)], css_class, close=True)
    elif shape == "square":
        fig.marks.append(
            f'<rect class="outline" x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8"/>'
        )
    else:
        fig.dot(x, y, 2.5, "fneutral")
