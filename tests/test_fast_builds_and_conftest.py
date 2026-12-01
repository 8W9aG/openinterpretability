"""Cached Jinja2 environments and lazy torch imports in tests/conftest.py (#8092)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from jinja2 import StrictUndefined

from openinterpretability import record_schema
from openinterpretability.builder import (
    charts,
    compiler,
    palette,
    pieces,
    statuses,
    wiki,
)
from openinterpretability.builder.agents import agent_href
from openinterpretability.builder.corpora import language_mix
from openinterpretability.builder.heat import heat_html, values_rows
from openinterpretability.builder.significance import evidence_strength
from openinterpretability.builder.standing import ROLES
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.explanation import is_broad


def test_compiler_environment_is_cached_and_updates_grid_scale():
    env1 = compiler._environment()
    assert env1.globals["grid_scale"] == 1
    env2 = compiler._environment(17)
    assert env2 is env1
    assert env2.globals["grid_scale"] == 17
    assert env1.auto_reload is False
    assert env1.undefined is StrictUndefined
    assert env1.trim_blocks is True
    assert env1.lstrip_blocks is True
    assert env1.autoescape("index.html") is True
    assert env1.autoescape("data.txt") is False

    loaders = env1.loader.loaders
    assert [(lo.package_name, lo.package_path) for lo in loaders] == [
        ("openinterpretability.builder", "templates"),
        ("labinacan.site", "templates"),
    ]
    for name in ("pct", "pct_fine", "num", "thousands", "pval"):
        assert name in env1.filters
    assert env1.globals["roles"] is ROLES
    assert env1.globals["charts"] is charts
    assert env1.globals["pieces"] is pieces
    assert env1.globals["statuses"] is statuses
    assert env1.globals["is_broad"] is is_broad
    assert env1.globals["palette"] is palette
    assert env1.globals["agent_href"] is agent_href
    assert env1.globals["agent_name"] is canonical_agent
    assert env1.globals["evidence_strength"] is evidence_strength
    assert env1.globals["language_mix"] is language_mix
    assert env1.globals["heat_html"] is heat_html
    assert env1.globals["values_rows"] is values_rows
    assert env1.globals["record_schema"] == record_schema.current().as_posix()


def test_wiki_environment_is_cached_and_keeps_exact_filters():
    env1 = wiki._environment()
    env2 = wiki._environment()
    assert env2 is env1
    assert env1.auto_reload is False
    assert env1.undefined is StrictUndefined
    assert env1.trim_blocks is True
    assert env1.lstrip_blocks is True
    assert env1.keep_trailing_newline is True
    assert (env1.loader.package_name, env1.loader.package_path) == (
        "openinterpretability.builder",
        "templates/wiki",
    )
    assert env1.filters["cell"] is wiki._cell
    assert env1.filters["num"](None) == "—"
    assert env1.filters["num"](1.23456) == "1.235"
    assert env1.filters["num"](1.23456, 1) == "1.2"
    assert env1.filters["pct"](None) == "—"
    assert env1.filters["pct"](0.25) == "25%"


def test_conftest_does_not_import_torch_until_a_model_is_used():
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tests.conftest as c; "
            "assert 'torch' not in sys.modules; "
            "m = c.ToyModel(); "
            "import torch; "
            "assert torch.get_num_threads() == 1 and m is not None",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0
    import tests.conftest as conftest

    with pytest.raises(AttributeError, match="has no attribute 'no_such_export'"):
        _ = conftest.no_such_export
