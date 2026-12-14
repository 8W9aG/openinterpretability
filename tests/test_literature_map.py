"""The repo's literature map (labinacan.literature_map, #4577 and #5798)."""

import json
from pathlib import Path

from labinacan.literature_map import MIN_MEDIAN_COMPACT
from labinacan.site.cluster_map import SLOTS

MAP = Path(__file__).parents[1] / "docs" / "literature" / "map.json"


def test_the_repo_map_has_compact_regions_one_per_colour_and_no_queued_region():
    """#5798: at most one region per colour, every one named, queued papers in topics.

    #8856: at least 2 regions. One region has compactness 1.0, so the compactness
    check alone passes a map that collapsed to one region.

    #8916: the gate reads the median compactness of the seeds' layouts, not the kept
    (most compact) one. One lucky seed decided the old gate, and one new page could fail it.
    """
    data = json.loads(MAP.read_text())
    regions = data["regions"]
    assert 2 <= len(regions) <= SLOTS
    assert not any("queued" in r["name"].lower() for r in regions)
    assert data["median_compactness"] >= MIN_MEDIAN_COMPACT
    numbers = {r["number"] for r in regions}
    assert {q["region"] for q in data["queued"]} <= numbers
    assert all({int(n) for n in r["touches"]} <= numbers - {r["number"]} for r in regions)
