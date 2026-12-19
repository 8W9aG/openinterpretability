"""The search index leaves out the token views, and runs under the memory cap (#14885)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from openinterpretability.builder.heat import HeatToken, heat_html

ROOT = Path(__file__).parents[1]
TEMPLATES = ROOT / "openinterpretability" / "builder" / "templates"


def excluded() -> list[str]:
    """The selectors that pagefind.yml leaves out of the search index."""
    return yaml.safe_load((ROOT / "pagefind.yml").read_text(encoding="utf-8"))["exclude_selectors"]


def test_pagefind_leaves_out_the_heatmaps_and_the_value_tables():
    assert excluded() == [".hm", ".vt"]
    # The heatmap's class comes from heat_html. The values table's class comes from the
    # template that holds the rows of values_rows.
    heat = str(heat_html([HeatToken("a", 0.5, 1.0, peak=True)]))
    assert heat.startswith('<span class="hm">')
    template = (TEMPLATES / "_experiment.html").read_text(encoding="utf-8")
    table = template.index('<table class="vt ')
    assert table < template.index("{{ values_rows(", table) < template.index("</table>", table)


@pytest.mark.parametrize("level", ["0", "1"])
def test_search_index_runs_under_the_build_wrapper(monkeypatch, level):
    # `make test` sets MAKELEVEL. The inner make then prints the directory that it enters and
    # leaves, unless --no-print-directory is given (#14938).
    monkeypatch.setenv("MAKELEVEL", level)
    command = ["make", "--no-print-directory", "-n", "search-index"]
    command += ["BUILD_WRAPPER=WRAP", "DIST_DIR=site"]
    out = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "WRAP uv run python -m pagefind --site site"
