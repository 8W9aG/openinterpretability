"""Every chart's text draws at its natural size, so its text never scales (#5660, #5666)."""

import re
from pathlib import Path

import labinacan.site

ROOT = Path(__file__).parents[1]
# The site's own templates come with the installed labinacan package (#7003).
LABINACAN_TEMPLATES = Path(labinacan.site.__file__).parent / "templates"
TEMPLATES = (ROOT / "openinterpretability/builder/templates", LABINACAN_TEMPLATES)

# An SVG that scales with the page: a viewBox and the class w-full.
SCALING = re.compile(r'<svg viewBox="[^"]*"[^>]*class="[^"]*\bw-full\b.*?</svg>', re.S)
# A group that keeps its size in CSS pixels on a scaling map (_map_theme.html, #5666). The
# test reads its text as fixed. A map-fixed group holds no other <g>, so its first </g> ends it.
FIXED = re.compile(r'<g\b[^>]*class="[^"]*\bmap-fixed\b.*?</g>', re.S)


def free_text(template: str) -> list[str]:
    """The <text> elements that scale with the page: in a scaling SVG, outside a map-fixed group.

    Examples:
        >>> free_text('<svg viewBox="0 0 9 9" class="w-full"><text>1</text></svg>')
        ['<text>1</text>']
        >>> fixed = '<g class="map-fixed"><text>1</text></g>'
        >>> free_text(f'<svg viewBox="0 0 9 9" class="w-full">{fixed}</svg>')
        []
        >>> free_text('<svg viewBox="0 0 9 9" width="9"><text>1</text></svg>')
        []
    """
    return [
        text
        for svg in SCALING.findall(template)
        for text in re.findall(r"<text\b.*?</text>", FIXED.sub("", svg), re.S)
    ]


def test_no_chart_text_scales_with_the_page():
    found = {
        path.name: free_text(path.read_text(encoding="utf-8"))
        for folder in TEMPLATES
        for path in folder.rglob("*.html")
    }
    assert {name: texts for name, texts in found.items() if texts} == {}


def test_the_three_maps_keep_their_badges_fixed():
    maps = [
        ROOT / "openinterpretability/builder/templates/models/_concept_map.html",
        ROOT / "openinterpretability/builder/templates/models/atlas.html",
        LABINACAN_TEMPLATES / "literature.html",
    ]
    for path in maps:
        template = path.read_text(encoding="utf-8")
        assert SCALING.search(template), path.name
        assert FIXED.search(template), path.name
