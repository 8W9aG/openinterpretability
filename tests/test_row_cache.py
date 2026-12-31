"""The registry export keeps each slim record's evidence columns between builds (#14151)."""

import pytest

from openinterpretability.builder import row_cache
from openinterpretability.builder.archive.slim import full_record, slim
from openinterpretability.builder.export import parquet_export as pe
from openinterpretability.builder.export.parquet_schema import REGISTRY_SCHEMA
from openinterpretability.builder.row_cache import RowCache
from tests.test_registry_stats_slim import make_slim_experiments


@pytest.fixture
def slim_experiments(record, tmp_path):
    """Experiments that hold slim records, each with its full record in a file."""
    return make_slim_experiments(record, tmp_path)


@pytest.fixture
def rows(tmp_path):
    """An empty row cache in its own folder."""
    return RowCache(tmp_path / "rows")


def _no_full_load(monkeypatch):
    """Make a full load of any record fail the test."""
    real = pe.full_records

    def guard(experiments):
        assert not list(experiments), "a cached record must not load in full"
        return real(experiments)

    monkeypatch.setattr(pe, "full_records", guard)


def test_evidence_columns_are_the_only_columns_that_a_slim_record_lacks(slim_experiments):
    assert set(pe.EVIDENCE_COLUMNS) <= set(REGISTRY_SCHEMA.names)
    assert len(set(pe.EVIDENCE_COLUMNS)) == len(pe.EVIDENCE_COLUMNS)
    for e in slim_experiments:
        full = full_record(e)
        assert set(pe.evidence_columns(full)) == set(pe.EVIDENCE_COLUMNS)
        assert "record_json" not in pe.evidence_columns(full, with_json=False)
        e.record = full
        from_full = pe.experiment_row(e)
        e.record = slim(full)
        from_slim = pe.experiment_row(e)
        # A new column that reads an emptied field must be in EVIDENCE_COLUMNS.
        rest = set(from_full) - set(pe.EVIDENCE_COLUMNS)
        assert {c: from_slim[c] for c in rest} == {c: from_full[c] for c in rest}
        assert pe.experiment_row(e, evidence=pe.evidence_columns(full)) == from_full
    assert any(from_full[c] != from_slim[c] for c in pe.EVIDENCE_COLUMNS)


def test_a_second_export_reads_the_cache_and_loads_no_record(
    slim_experiments, rows, tmp_path, monkeypatch
):
    plain = pe.records_to_table(slim_experiments)
    first = pe.export_registry(slim_experiments, tmp_path / "a", rows=rows)
    assert len(list(rows.folder.glob("*.json.z"))) == len(slim_experiments) == 4
    assert len(rows.used) == 4
    _no_full_load(monkeypatch)
    again = RowCache(rows.folder)
    second = pe.export_registry(slim_experiments, tmp_path / "b", rows=again)
    assert again.used == rows.used
    assert first.read_bytes() == second.read_bytes()
    assert pe.records_to_table(slim_experiments, rows=again) == plain


def test_the_key_follows_the_file_and_the_flags(slim_experiments, rows):
    e = slim_experiments[0]
    key = rows.key(e, True)
    assert key == RowCache(rows.folder).key(e, True) and len(key) == 64
    assert rows.key(e, False) != key
    e.scrubbed = True
    assert rows.key(e, True) != key
    e.scrubbed = False
    e.source.write_bytes(e.source.read_bytes() + b" ")
    assert rows.key(e, True) != key


def test_the_key_follows_the_code(slim_experiments, rows, monkeypatch):
    from openinterpretability.builder import page_cache

    key = rows.key(slim_experiments[0], True)
    monkeypatch.setattr(page_cache, "code_fingerprint", lambda: "other code")
    assert RowCache(rows.folder).key(slim_experiments[0], True) != key


def test_with_json_rows_and_without_do_not_share_an_entry(slim_experiments, rows, monkeypatch):
    with_json = pe.records_to_table(slim_experiments, rows=rows)
    without = pe.records_to_table(slim_experiments, with_json=False, rows=rows)
    assert len(rows.used) == 8
    assert without == with_json.drop_columns(["record_json"])
    _no_full_load(monkeypatch)
    assert pe.records_to_table(slim_experiments, with_json=False, rows=rows) == without


def test_get_misses_on_no_file_and_on_a_bad_file(rows):
    assert rows.get("absent") is None
    (rows.folder / "bad.json.z").write_bytes(b"not zlib")
    assert rows.get("bad") is None
    assert rows.used == set()
    rows.put("good", {"token_r2": float("nan"), "record_json": "{}"})
    found = rows.get("good")
    assert found["record_json"] == "{}" and found["token_r2"] != found["token_r2"]  # NaN


def test_put_that_cannot_write_does_not_stop_the_export(rows, monkeypatch):
    def no_space(self, data):
        raise OSError("no space")

    monkeypatch.setattr(type(rows.folder), "write_bytes", no_space)
    rows.put("k", {"token_r2": 1.0})
    assert rows.used == set()


def test_prune_keeps_used_entries_and_other_builds_part_files(rows):
    rows.put("kept", {"a": 1})
    (rows.folder / "old.json.z").write_bytes(b"x")
    part = rows.folder / "new.json.z.123.part"
    part.write_bytes(b"x")
    assert rows.prune() == 1
    assert sorted(p.name for p in rows.folder.iterdir()) == ["kept.json.z", part.name]


def test_open_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(row_cache.CACHE_ENV, str(tmp_path / "here"))
    rows = RowCache.open()
    assert rows.folder == tmp_path / "here" and rows.folder.is_dir()
    monkeypatch.setenv(row_cache.CACHE_ENV, "0")
    assert RowCache.open() is None


def test_the_cache_makes_its_folder_and_its_parents(tmp_path):
    folder = tmp_path / "a" / "b"
    assert RowCache(folder).folder.is_dir()
    assert RowCache(folder).used == set()  # an existing folder is used as it is
