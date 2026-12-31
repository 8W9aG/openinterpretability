"""Cached Jinja2 environments and lazy torch imports in tests/conftest.py (#8092)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from jinja2 import StrictUndefined

from openinterpretability import record_schema
from openinterpretability.builder import compiler
from openinterpretability.builder.archive import wiki
from openinterpretability.builder.figures import charts, palette, pieces, statuses
from openinterpretability.builder.figures.heat import heat_html, values_rows
from openinterpretability.builder.pages.agents import agent_href
from openinterpretability.builder.registry.corpora import language_mix
from openinterpretability.builder.registry.significance import evidence_strength
from openinterpretability.builder.registry.standing import ROLES
from openinterpretability.core.agent_names import canonical_agent
from openinterpretability.core.analysis.explanation import is_broad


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


def test_duckdb_helpers_close_connections_and_survive_fork(tmp_path, monkeypatch):
    import duckdb

    from openinterpretability import registry_query
    from openinterpretability.builder.registry import registry_stats as rs

    monkeypatch.setattr(
        duckdb, "sql", lambda *a, **k: (_ for _ in ()).throw(AssertionError("default connection"))
    )
    sample_path = registry_query._sample(tmp_path)
    assert sample_path == str(tmp_path / "registry.parquet")
    with duckdb.connect() as con:
        con.execute("SET TimeZone = 'UTC'")
        rows = con.execute(
            "SELECT * EXCLUDE (reviewed_at), "
            "strftime(reviewed_at, '%Y-%m-%dT%H:%M:%SZ') AS reviewed_at "
            "FROM read_parquet(?)",
            [sample_path],
        ).fetchall()
        cols = [d[0] for d in con.description]
    assert len(rows) == 1
    row = dict(zip(cols, rows[0], strict=True))
    assert row["experiment_id"] == "e1"
    assert row["slug"] == "m--a/L0/N7-positive"
    assert row["model_name"] == "m/a"
    assert row["kind"] == "mlp_neuron_pole"
    assert row["layer"] == 0
    assert row["neuron_idx"] == 7
    assert row["head_idx"] is None
    assert row["pole"] == "positive"
    assert row["unit_status"] == "VERIFIED"
    assert row["status"] == "VERIFIED"
    assert row["explanation"] == "Fires on Python keywords"
    assert row["activating_tokens"] == [" def"]
    assert float(row["balanced_accuracy"]) == pytest.approx(0.9)
    assert row["reviewed_at"] == "2026-11-20T12:00:00Z"
    assert row["is_latest"] is True

    closed = []
    real_connect = duckdb.connect

    class TrackedCon:
        def __init__(self):
            self._con = real_connect()

        def __enter__(self):
            return self._con.__enter__()

        def __exit__(self, *exc):
            closed.append(True)
            return self._con.__exit__(*exc)

    monkeypatch.setattr(rs.duckdb, "connect", TrackedCon)
    seen_queries = []

    def fake_rows(con, sql):
        assert con.execute("SELECT experiment_id FROM r").fetchall() == [("e1",)]
        seen_queries.append(sql)
        if sql is rs.QUERIES["totals"]:
            return [{"experiments": 1}, {"experiments": 99}]
        if sql is rs.QUERIES["recent"]:
            return [
                {
                    "slug": "m--a/L0/N7-positive",
                    "experiment_id": "e1",
                    "kind": "mlp_neuron_pole",
                    "layer": 0,
                    "neuron_idx": 7,
                    "head_idx": None,
                    "feature_idx": None,
                    "superposition_id": None,
                    "pole": "positive",
                }
            ]
        return [{"sql": sql}]

    seen_baseline = []
    monkeypatch.setattr(rs, "_rows", fake_rows)
    monkeypatch.setattr(
        rs,
        "learned_baseline",
        lambda con, draws: (
            seen_baseline.append((con.execute("SELECT 1").fetchall(), draws)),
            ["b"],
        )[1],
    )
    # The query sample has a few columns only; the stats view needs each of STATS_COLUMNS.
    import pyarrow as pa
    import pyarrow.parquet as pq

    sample = pq.read_table(sample_path)
    for name in rs.STATS_COLUMNS:
        if name not in sample.column_names:
            sample = sample.append_column(name, pa.nulls(sample.num_rows, pa.string()))
    pq.write_table(sample, tmp_path / "registry.parquet")
    stats = rs.registry_stats(tmp_path / "registry.parquet", draws=["d1"])
    assert closed == [True]
    assert seen_queries == list(rs.QUERIES.values())
    assert seen_baseline == [([(1,)], ["d1"])]
    assert stats["totals"] == {"experiments": 1}
    assert stats["current_protocol"] == rs.PROTOCOL_VERSION
    assert stats["baseline"] == ["b"]
    assert stats["recent"][0]["href"] == rs._experiment_href(stats["recent"][0])
    assert stats["recent"][0]["unit"] == rs._unit_label(stats["recent"][0])

    # Default draws=() and close-on-exception
    stats_default = rs.registry_stats(tmp_path / "registry.parquet")
    assert seen_baseline[-1][1] == ()
    assert stats_default["totals"] == {"experiments": 1}
    monkeypatch.setattr(rs, "_rows", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        rs.registry_stats(tmp_path / "registry.parquet")
    assert closed == [True, True, True]

    script = (
        "import os, signal, tempfile\n"
        "from openinterpretability import registry_query\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    registry_query._sample(d)\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        signal.alarm(60)\n"
        "        raise SystemExit(0)\n"
        "    _, st = os.waitpid(pid, 0)\n"
        "    assert st == 0, f'child status {st}'\n"
    )
    # The child's alarm is the hang check. A deadlock after fork never ends, so 60 s
    # catches it. 5 s did not hold under a full parallel run (#8422). There, the child's
    # exit and the cold import of torch are slow. The timeout is a backstop.
    fork_check = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert fork_check.returncode == 0, fork_check.stderr


class _Node:
    """A test item with at most one ``timeout`` marker."""

    def __init__(self, *args):
        self.marker = pytest.mark.timeout(*args).mark if args else None

    def get_closest_marker(self, name):
        return self.marker if name == "timeout" else None


class _Config:
    def __init__(self, limit):
        self.limit = limit

    def getini(self, name):
        assert name == "timeout"
        return self.limit


@pytest.mark.parametrize(
    ("node", "ini", "want"),
    [
        (_Node(600), "180", 600.0),  # the test's own limit wins (#8956)
        (_Node(), "180", 180.0),  # no marker: the ini's limit
        (_Node(), "", None),  # no limit at all
    ],
)
def test_the_crash_dump_follows_a_tests_own_timeout(node, ini, want):
    from tests.conftest import timeout_of

    assert timeout_of(node, _Config(ini)) == want


def test_a_marker_with_no_seconds_uses_the_ini_limit():
    from tests.conftest import timeout_of

    node = _Node()
    node.marker = pytest.mark.timeout.mark  # @pytest.mark.timeout with no arguments
    assert timeout_of(node, _Config("180")) == 180.0


def test_registry_stats_rows_enforces_strict_zip():
    from openinterpretability.builder.registry.registry_stats import _rows

    class _BadCursor:
        description = [("a",), ("b",)]

        def fetchall(self):
            return [(1,)]

    class _BadCon:
        def execute(self, sql):
            return _BadCursor()

    with pytest.raises(ValueError, match="shorter"):
        _rows(_BadCon(), "SELECT 1")
