"""The site's colours for statuses and poles, in one place (issue #3279).

The maintainer has red-green colour blindness (deuteranopia). On 2026-11-15 they chose
this status palette from candidates. VERIFIED is blue, CONTESTED violet, NEEDS_REVISION
pale yellow and REJECTED orange. UNCONFIRMED, a hypothesis that waits for its confirmation
review (#10730), is sky-300: a pale blue, next to VERIFIED's. The five differ in lightness
as well as hue, so they stay apart for that reader. ``tests/test_palette.py`` checks the
separation that matters, and that badge text stays readable on each fill.

The pole colours are Tailwind's orange-600 and sky-600, already a safe pair.

Templates use them as Tailwind colours (``status-verified``, ``pole-positive``,
``brand-700``). ``labinacan.site.css`` adds them to Tailwind's config from
:func:`tailwind_colors`. The token heatmaps use :data:`POLE_RGB`.
"""

from __future__ import annotations

from labinacan.site.palette import rgb

STATUS_HEX = {
    "VERIFIED": "#1D4ED8",
    "UNCONFIRMED": "#7DD3FC",
    "CONTESTED": "#8B5CF6",
    "NEEDS_REVISION": "#FDE047",
    "REJECTED": "#F97316",
}
POLE_HEX = {"positive": "#EA580C", "negative": "#0284C7"}
# The brand's accent: links, highlights and the mark (#3289). These are Tailwind's emerald
# shades, under one name, so that changing the accent is one edit here.
BRAND_HEX = {
    50: "#ecfdf5", 100: "#d1fae5", 200: "#a7f3d0", 300: "#6ee7b7", 400: "#34d399",
    500: "#10b981", 600: "#059669", 700: "#047857", 800: "#065f46", 900: "#064e3b",
    950: "#022c22",
}  # fmt: skip
# The mark's colours and its tile are the brand's, in pyproject.toml's
# [tool.labinacan.brand] (#6629). tests/test_brand.py checks that the mark's colours are the
# layouts' own.
# Light and dark page surfaces (base.html: bg-white, dark:bg-slate-950).
SURFACES = {"light": "#FFFFFF", "dark": "#020617"}


def token(status: str) -> str:
    """The Tailwind colour name of ``status``: ``status-needs-revision``.

    Args:
        status: A verdict or standing status name such as ``NEEDS_REVISION``.

    Returns:
        Lowercase Tailwind colour token name prefixed with ``status-``.

    Examples:
        >>> token("NEEDS_REVISION")
        'status-needs-revision'
    """
    return "status-" + status.lower().replace("_", "-")


POLE_RGB = {pole: rgb(hex_colour) for pole, hex_colour in POLE_HEX.items()}


def tailwind_colors() -> dict[str, str]:
    """The colours ``base.html`` adds to Tailwind's theme.

    Returns:
        Mapping from Tailwind colour token names to hex colour strings.

    Examples:
        >>> tailwind_colors()["status-verified"]
        '#1D4ED8'
    """
    colours = {token(s): h for s, h in STATUS_HEX.items()}
    colours |= {f"pole-{p}": h for p, h in POLE_HEX.items()}
    colours |= {f"brand-{shade}": h for shade, h in BRAND_HEX.items()}
    return colours
