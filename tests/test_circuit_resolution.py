"""``scripts/circuit_resolution.py``: circuits under three Leiden rules (#5898)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import circuit_resolution as cr  # noqa: E402


def _graph(edges):
    graph = nx.Graph()
    graph.add_weighted_edges_from(edges)
    return graph


# Two triangles of weight 0.5, joined by one weak edge.
LIGHT = [("a", "b", 0.5), ("b", "c", 0.5), ("a", "c", 0.5),
         ("x", "y", 0.5), ("y", "z", 0.5), ("x", "z", 0.5), ("c", "x", 0.1)]  # fmt: skip


def test_the_quantiles_are_inclusive_quartiles_of_the_weights():
    q = cr.weight_quantiles(_graph([("a", "b", 1.0), ("b", "c", 2.0), ("c", "d", 3.0),
                                    ("d", "e", 4.0), ("e", "f", 5.0)]))  # fmt: skip
    assert q == {"min": 1.0, "q1": 2.0, "median": 3.0, "q3": 4.0, "max": 5.0}


def test_cpm_at_resolution_1_joins_no_unit_whose_weights_are_below_1():
    assert cr.rule_clusters(_graph(LIGHT), "cpm", 1.0) == {
        "circuits": 0, "largest": 0, "units": 0}  # fmt: skip


def test_cpm_at_a_lower_resolution_finds_the_two_triangles():
    assert cr.rule_clusters(_graph(LIGHT), "cpm", 0.3) == {
        "circuits": 2, "largest": 3, "units": 6}  # fmt: skip


def test_clusters_of_fewer_than_three_units_are_not_counted():
    graph = _graph([("a", "b", 5.0), ("c", "d", 5.0)])
    assert cr.rule_clusters(graph, "cpm", 1.0)["circuits"] == 0


def test_a_row_has_every_rule_and_the_median_as_the_scaled_resolution():
    row = cr.measure("m", _graph(LIGHT + [("y", "q", 2.0)]))
    assert row["model"] == "m" and row["nodes"] == 7 and row["edges"] == 8
    assert row["edges_above_1"] == 1
    assert row["cpm-1"]["resolution"] == 1.0
    assert row["cpm-median"]["resolution"] == row["weights"]["median"] == 0.5
    assert row["modularity-1"]["resolution"] == 1.0
    assert set(row["cpm-median"]) == {"resolution", "circuits", "largest", "units"}


def test_a_model_with_no_edges_has_only_its_size():
    assert cr.measure("m", nx.Graph()) == {"model": "m", "nodes": 0, "edges": 0}


def test_main_writes_one_row_per_model(tmp_path, monkeypatch):
    from openinterpretability import circuit_ids
    from openinterpretability.builder.archive import wiki
    from openinterpretability.builder.registry import tree
    from openinterpretability.checking import wiring_backfill
    from openinterpretability.core import errata

    models = [SimpleNamespace(slug="one"), SimpleNamespace(slug="two")]
    monkeypatch.setattr(wiring_backfill, "load_rows", lambda: {})
    monkeypatch.setattr(wiki, "load_archive", lambda d: None)
    monkeypatch.setattr(errata, "load_errata", lambda d: None)
    monkeypatch.setattr(tree, "build_tree", lambda a, e: models)
    graphs = {"one": _graph(LIGHT), "two": nx.Graph()}
    monkeypatch.setattr(circuit_ids, "wiring_graph", lambda m, rows: graphs[m.slug])
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(cr.main, ["--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["model"] for r in rows] == ["one", "two"]
    assert rows[0]["cpm-1"]["circuits"] == 0 and "weights" not in rows[1]
    assert result.output.count("\n") == 2


@pytest.mark.parametrize("name", [name for name, *_ in cr.RULES])
def test_the_recorded_run_has_every_rule(name):
    path = Path(__file__).parents[1] / "docs/analyses/circuit-resolution.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows and all(name in row for row in rows if row["edges"])
