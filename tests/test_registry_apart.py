"""The registry export and the statistics in a spawned process equal the build's own (#4805)."""

import json
import multiprocessing
from datetime import date
from functools import partial

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from labinacan.site import takedowns

from openinterpretability.builder.archive.slim import SlimArchive, full_record, hand_over
from openinterpretability.builder.export import parquet_export as pe
from openinterpretability.builder.export import registry_apart as ra
from openinterpretability.builder.export.parquet_rows import EVIDENCE_COLUMNS
from openinterpretability.builder.registry.registry_stats import STATS_COLUMNS, registry_stats
from openinterpretability.builder.registry.tree import build_tree
from openinterpretability.builder.row_cache import RowCache
from tests.test_compiler import experiment

PASSAGE = "the quick brown fox jumps over the lazy dog near the river"


@pytest.fixture
def experiments(record, tmp_path):
    """Experiments as a build holds them: slim records, each full one in a file, scrubbed."""
    full = [
        experiment(record, idx=117, status="NEEDS_REVISION", counts=(2, 1, 1, 1), text=PASSAGE),
        experiment(record, idx=117, status="VERIFIED", counts=(10, 0, 5, 0), hours=2),
        experiment(record, idx=117, pole="negative", status="REJECTED", counts=(0, 6, 0, 4)),
        experiment(record, idx=9, status="VERIFIED", counts=(8, 0, 4, 0), hours=5),
    ]
    archive = SlimArchive([])
    held = []
    for i, r in enumerate(full):
        path = tmp_path / f"r{i}.json"
        path.write_text(r.model_dump_json())
        held.append(archive(path, r))
    models = build_tree(held, [], None, archive.claims)
    exps = [e for m in models for la in m.layers for u in la.units for e in u.experiments]
    hand_over(held, exps, archive.paths)
    for e in exps:
        e.scrubbed = True  # as registry_pii.scrub_experiments leaves them
    # A record that the build holds in full (an erratum edits it) has no file. It is not
    # the passage's record, so the takedown test reads that record from its file.
    held_full = next(
        e for e in exps if PASSAGE not in e.record.submission.natural_language_explanation
    )
    held_full.record, held_full.source = full_record(held_full), None
    return exps


def _passage_down():
    """The shingle hashes of a takedown that names :data:`PASSAGE`."""
    shingles = takedowns.shingle_hashes(PASSAGE)
    down = takedowns.Takedown(id="t1", date=date(2026, 12, 18), reason="test", shingles=shingles)
    return takedowns.all_hashes([down])


def _files(site):
    """The bytes of each file that the export writes under ``site``."""
    return {p.relative_to(site).as_posix(): p.read_bytes() for p in site.rglob("*") if p.is_file()}


def _record_json(path):
    """The ``record_json`` column of the registry at ``path``."""
    return pq.read_table(path).column("record_json").to_pylist()


def test_the_plan_leaves_each_slim_records_evidence_to_the_export(experiments):
    plan = pe.export_plan(experiments)
    assert len(plan.rows) == 4
    for row, e in plan.rows:
        if e is None:  # the record that the build holds in full
            assert row["record_json"] is not None
            continue
        assert e.record is None and e.sig is None and e.source.is_file() and e.scrubbed
        assert e.revises is None and e.standing is None
        assert not set(EVIDENCE_COLUMNS) & set(row)  # plan_batches adds them
    assert sum(e is None for _, e in plan.rows) == 1
    assert plan.updated_at == max(e.record.verdict.timestamp for e in experiments).isoformat()
    assert all(e is None for _, e in pe.export_plan(experiments, full=False).rows)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("jobs", [1, 2])
def test_export_apart_writes_what_export_registry_writes(experiments, tmp_path, jobs, cached):
    expected = pe.export_registry(experiments, tmp_path / "in-build")
    rows = RowCache(tmp_path / "rows") if cached else None
    # A cold cache, then a warm one. The cold export runs in this process. Each spawned export
    # imports torch again, and two of them reached the timeout on a loaded machine (#15395).
    for run, workers in enumerate([1, jobs] if cached else [jobs]):
        site = tmp_path / f"apart{run}"
        path = ra.export_apart(experiments, site, None, workers, rows)()
        assert path == site / "data" / "registry.parquet"
        assert _files(site) == _files(expected.parent.parent)
    manifest = json.loads((site / "data" / "manifest.json").read_text())
    assert manifest["experiments"] == len(experiments) == 4
    if cached:
        assert len(list((tmp_path / "rows").glob("*.json.z"))) == 3  # one for each slim record
    assert all(e.record is not None for e in experiments)  # the build's tree is unchanged


def test_the_spawned_export_removes_the_builds_takedowns(experiments, tmp_path, monkeypatch):
    monkeypatch.setattr(takedowns, "_active", _passage_down())
    text = _record_json(ra.export_apart(experiments, tmp_path / "site", None, 2)())
    assert all(PASSAGE not in t for t in text)
    assert sum("[removed]" in t for t in text) == 1


def test_a_failed_spawned_export_raises_with_its_traceback(experiments, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")  # the export cannot make data/ under a file
    wait = ra.export_apart(experiments, blocked, None, 2)
    with pytest.raises(RuntimeError, match="the registry export failed:\n.*Traceback"):
        wait()


@pytest.mark.parametrize("blocked", [False, True])
def test_the_child_sets_the_takedowns_saves_the_spans_and_sends_its_result(
    experiments, tmp_path, monkeypatch, blocked
):
    """``_run_apart`` in this process, because coverage does not follow a spawned one."""
    monkeypatch.setattr(takedowns, "_active", frozenset())  # undone after the test
    saved = []
    monkeypatch.setattr(ra.pii, "save_spans", lambda: saved.append(True))
    site = tmp_path / "site"
    if blocked:
        site.write_text("")
    plan = pe.export_plan(experiments)
    ra.pii.find_spans(PASSAGE)  # a match cached before the hashes change
    reader, writer = multiprocessing.Pipe(duplex=False)
    work = partial(pe.write_registry, rows=RowCache(tmp_path / "rows"))
    ra._run_apart(work, (plan, site), _passage_down(), writer)
    ok, value = reader.recv()
    assert takedowns.active_hashes() == _passage_down()
    if blocked:
        assert (ok, saved) == (False, []) and "Traceback" in value
    else:
        assert (ok, value, saved) == (True, site / "data" / "registry.parquet", [True])
        assert sum("[removed]" in t for t in _record_json(value)) == 1
        assert len(list((tmp_path / "rows").glob("*.json.z"))) == 3
    with pytest.raises(EOFError):
        reader.recv()  # the child closed its end
    ra.pii.find_spans.cache_clear()  # it holds matches with the test's takedown


def test_record_batches_loads_each_slim_records_evidence_by_default(experiments):
    def table(**kwargs):
        return pa.Table.from_batches(list(pe.record_batches(experiments, **kwargs)))

    assert table() == table(full=True)
    assert table() != table(full=False)  # a slim record's record_json lacks its evidence


def test_evidence_without_json_has_no_record_json(experiments):
    slim = [e for e in experiments if e.source is not None]
    evidence = pe._chunk_evidence(slim, False, None)
    assert len(evidence) == 3
    assert all("record_json" not in columns for columns in evidence.values())


def test_the_export_process_is_spawned_not_forked(experiments, tmp_path, monkeypatch):
    methods = []
    real = multiprocessing.get_context

    def get_context(method=None):
        methods.append(method)
        return real(method)

    monkeypatch.setattr(ra.multiprocessing, "get_context", get_context)
    ra.export_apart(experiments, tmp_path / "site", None, 2)()
    assert methods == ["spawn"]  # a fork shares the build's pages


@pytest.mark.parametrize("jobs", [1, 2])
def test_stats_apart_gives_the_statistics_of_the_records_that_the_build_holds(experiments, jobs):
    stats = ra.stats_apart(experiments, [], None, jobs)()
    table = pe.records_to_table(experiments, with_json=False, full=False)
    assert stats == registry_stats(table)
    assert stats["totals"]["experiments"] == 4


@pytest.mark.parametrize("jobs", [1, 2])
def test_the_statistics_are_scrubbed_where_they_are_made(experiments, monkeypatch, jobs):
    monkeypatch.setattr(takedowns, "_active", _passage_down())
    ra.pii.find_spans.cache_clear()  # it can hold matches found with no takedown
    texts = [row["explanation"] for row in ra.stats_apart(experiments, [], None, jobs)()["recent"]]
    ra.pii.find_spans.cache_clear()
    assert all(PASSAGE not in t for t in texts)
    assert sum("[removed]" in t for t in texts) == 1


def test_stats_apart_sends_the_process_only_what_the_queries_read(experiments, monkeypatch):
    sent = []
    monkeypatch.setattr(ra, "_apart", lambda *args: sent.append(args))
    monkeypatch.setattr(pe, "full_records", None)  # no record is loaded in full
    ra.stats_apart(experiments, ["draw"], None, 3)
    [(name, work, (table, draws), jobs)] = sent
    assert (name, work, draws, jobs) == ("the statistics", ra.scrubbed_stats, ["draw"], 3)
    assert table.column_names == list(STATS_COLUMNS) and table.num_rows == 4


def test_stats_apart_fills_the_window_from_the_corpus_sources(experiments, monkeypatch):
    seen = []
    real = ra._stats_table
    monkeypatch.setattr(ra, "_stats_table", lambda e, s: seen.append(s) or real(e, s))
    sources = {}
    ra.stats_apart(experiments, [], sources, 1)
    assert seen[0] is sources


def test_failed_statistics_raise_with_their_name():
    wait = ra._apart("the statistics", ra.scrubbed_stats, (None, []), 2)  # None is not a table
    with pytest.raises(RuntimeError, match="the statistics failed:\n.*Traceback"):
        wait()


@pytest.mark.parametrize("count", [0, 1, 4])
def test_stats_batches_match_projected_registry(experiments, monkeypatch, count):
    selected = list(reversed(experiments[:count]))
    expected = pe.records_to_table(selected, with_json=False, full=False).select(STATS_COLUMNS)
    monkeypatch.setattr(ra, "BATCH_ROWS", 3)
    actual = ra._stats_table(selected, None)
    assert actual.equals(expected)
    assert [len(b) for b in actual.to_batches()] == {0: [], 1: [1], 4: [3, 1]}[count]
