"""The search index leaves out the token views, and runs under the memory cap (#14885)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from openinterpretability.builder.figures.heat import HeatToken, heat_html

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
    template = (TEMPLATES / "units" / "_experiment.html").read_text(encoding="utf-8")
    table = template.index('<table class="vt ')
    assert table < template.index("{{ values_rows(", table) < template.index("</table>", table)


# The variables that an outer make gives to a make that it starts. GNU Make 4.x adds "w" to
# MAKEFLAGS in a nested make, and then "make -n" prints "Entering directory" lines (#14932).
OUTER_MAKE = ("MAKEFLAGS", "MFLAGS", "MAKELEVEL")


@pytest.mark.parametrize(
    "outer",
    [{}, {"MAKELEVEL": "1", "MAKEFLAGS": "w"}],
    ids=["pytest-alone", "inside-make"],
)
def test_search_index_runs_under_the_build_wrapper(monkeypatch, outer):
    for name, value in outer.items():
        monkeypatch.setenv(name, value)
    env = {name: value for name, value in os.environ.items() if name not in OUTER_MAKE}
    command = ["make", "--no-print-directory", "-n", "search-index"]
    command += ["BUILD_WRAPPER=WRAP", "DIST_DIR=site"]
    run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "WRAP uv run python -m pagefind --site site"
