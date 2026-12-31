"""The site's statistics come from slim records, with no full load (#14151)."""

import pyarrow as pa
import pytest

from openinterpretability.builder.archive.slim import SlimArchive, hand_over
from openinterpretability.builder.export import parquet_export as pe
from openinterpretability.builder.export.parquet_schema import (
    ATTRIBUTION_COLUMNS,
    CONFOUND_COLUMNS,
    LENS_COLUMNS,
    PARTNER_COLUMNS,
    REGISTRY_SCHEMA,
)
from openinterpretability.builder.registry.registry_stats import STATS_COLUMNS, registry_stats
from openinterpretability.builder.registry.tree import build_tree
from tests.test_compiler import experiment


def _match_columns() -> set[str]:
    """The confound match columns, which come from ``confounds``, a slim-emptied field."""
    return {c for c in REGISTRY_SCHEMA.names if c.endswith(("_r2", "_mi_bits", "_active_tokens"))}


def test_stats_columns_are_in_the_registry_and_kept_by_slim_records():
    assert set(STATS_COLUMNS) <= set(REGISTRY_SCHEMA.names)
    assert len(set(STATS_COLUMNS)) == len(STATS_COLUMNS)
    emptied = {*CONFOUND_COLUMNS, *PARTNER_COLUMNS, *LENS_COLUMNS, *ATTRIBUTION_COLUMNS}
    assert set(STATS_COLUMNS).isdisjoint(emptied | _match_columns())


@pytest.fixture
def slim_experiments(record, tmp_path):
    """Experiments that hold slim records, each with its full record in a file."""
    return make_slim_experiments(record, tmp_path)


def make_slim_experiments(record, tmp_path):
    """Return experiments that hold slim records, each with its full record in a file."""
    full = [
        experiment(record, idx=117, status="NEEDS_REVISION", counts=(2, 1, 1, 1), text="Early."),
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0), hours=2),
        experiment(record, idx=117, pole="negative", status="REJECTED", counts=(0, 6, 0, 4)),
        experiment(record, idx=9, status="VERIFIED", counts=(8, 0, 4, 0), hours=5),
    ]
    assert all(r.submission.top_examples for r in full)  # evidence that slim records drop
    archive = SlimArchive([])
    held = []
    for i, r in enumerate(full):
        path = tmp_path / f"r{i}.json"
        path.write_text(r.model_dump_json())
        held.append(archive(path, r))
    assert all(h.submission.top_examples == [] for h in held)  # slim, as in a build
    models = build_tree(held, [], None, archive.claims)
    exps = [e for m in models for la in m.layers for u in la.units for e in u.experiments]
    hand_over(held, exps, archive.paths)
    assert all(e.source is not None for e in exps)
    return exps


def test_stats_from_slim_records_equal_stats_from_full_records(slim_experiments, monkeypatch):
    full_table = pe.records_to_table(slim_experiments, with_json=False)

    def no_load(_):
        raise AssertionError("full=False must not load a record in full")

    monkeypatch.setattr(pe, "full_records", no_load)
    slim_table = pe.records_to_table(slim_experiments, with_json=False, full=False)
    assert isinstance(slim_table, pa.Table)
    assert slim_table.num_rows == full_table.num_rows == 4
    assert slim_table.select(STATS_COLUMNS) == full_table.select(STATS_COLUMNS)
    assert registry_stats(slim_table) == registry_stats(full_table)
    assert registry_stats(slim_table)["totals"]["experiments"] == 4


def test_registry_stats_reads_a_table_and_a_file_alike(slim_experiments, tmp_path):
    path = pe.export_registry(slim_experiments, tmp_path / "site")
    table = pe.records_to_table(slim_experiments, with_json=False, full=False)
    assert registry_stats(path) == registry_stats(table)
