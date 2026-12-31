"""Tests for the SQLite slim-record disk cache and model-scoped state loading (#7005)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from openinterpretability.builder.archive import slim_cache, wiki
from openinterpretability.builder.archive.slim import SlimArchive
from openinterpretability.builder.registry.tree import claim_of
from openinterpretability.core.errata import record_ref
from openinterpretability.core.identifiers import NeuronIdentifier
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.planning import planner_states


def _write_record(wiki_dir: Path, rec: AuditRecord) -> Path:
    path = wiki.archive_path(wiki_dir, rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rec.model_dump_json() + "\n")
    return path


def _for_model(record: AuditRecord, model_name: str, idx: int) -> AuditRecord:
    ident = NeuronIdentifier(model_name=model_name, layer=0, neuron_idx=idx, pole="positive")
    sub = record.submission.model_copy(update={"identifier": ident})
    return record.model_copy(update={"submission": sub})


def test_cache_path_env_variants(monkeypatch, tmp_path):
    monkeypatch.delenv(slim_cache.SLIM_CACHE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert slim_cache.cache_path() == tmp_path / "openinterpretability" / slim_cache.CACHE_FILENAME

    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, "0")
    assert slim_cache.cache_path() is None
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, "   ")
    assert slim_cache.cache_path() is None

    custom = tmp_path / "custom.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, f" {custom} ")
    assert slim_cache.cache_path() == custom


def test_open_error_paths_and_inactive_cache(monkeypatch, tmp_path):
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, "0")
    with slim_cache.SlimDiskCache.open() as disabled:
        assert not disabled.active
        assert disabled.preload(tmp_path) == {}
        disabled.put(tmp_path / "a.json", (1, 2, 3), None, SlimArchive([]))  # type: ignore[arg-type]
    # Calling close() again on an inactive cache is a no-op.
    disabled.close()

    # Unwritable parent (a regular file where a directory is expected) falls back cleanly.
    blocker = tmp_path / "blocker"
    blocker.write_text("file")
    with slim_cache.SlimDiskCache.open(blocker / "db.sqlite") as bad_dir:
        assert not bad_dir.active

    # Corrupt database file falls back cleanly.
    corrupt = tmp_path / "corrupt.sqlite"
    corrupt.write_bytes(b"not-a-sqlite-database")
    with slim_cache.SlimDiskCache.open(corrupt) as bad_db:
        assert not bad_db.active


def test_disk_cache_hits_on_cold_reload_and_preserves_claim(monkeypatch, tmp_path, record):
    db = tmp_path / "cache.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(db))
    wiki_dir = tmp_path / "wiki"
    path = _write_record(wiki_dir, record)
    expected_claim = claim_of(record)

    # First cold load populates the SQLite cache.
    arch1 = SlimArchive([])
    pairs1 = wiki.load_archive_paths(wiki_dir, keep=arch1)
    assert len(pairs1) == 1
    assert arch1.claims[id(pairs1[0][1])] == expected_claim
    assert arch1.paths[id(pairs1[0][1])] == path

    # Second cold load (no in-memory cache) reads from SQLite without reading the JSON bytes.
    orig_read_bytes = Path.read_bytes

    def fail_on_record(self):
        if self == path:
            raise AssertionError("read full JSON despite valid SQLite cache")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_on_record)
    arch2 = SlimArchive([])
    pairs2 = wiki.load_archive_paths(wiki_dir, keep=arch2)
    assert len(pairs2) == 1
    assert pairs2[0][1] == pairs1[0][1]
    assert arch2.claims[id(pairs2[0][1])] == expected_claim
    assert arch2.paths[id(pairs2[0][1])] == path


def test_disk_cache_handles_misses_corrupt_rows_errata_and_sql_errors(
    monkeypatch, tmp_path, record
):
    from tests.test_errata import erratum

    db = tmp_path / "cache.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(db))
    root = tmp_path / "wiki" / "experiments" / "m--a"
    sibling = tmp_path / "wiki" / "experiments" / "m--a-other"
    p1 = root / "r1.json"
    p2 = sibling / "r2.json"
    p1.parent.mkdir(parents=True)
    p2.parent.mkdir(parents=True)
    p1.write_text(record.model_dump_json() + "\n")
    p2.write_text(record.model_dump_json() + "\n")
    s1, s2 = wiki.file_stamp(p1), wiki.file_stamp(p2)
    assert s1 is not None and s2 is not None

    with slim_cache.SlimDiskCache.open(db) as disk:
        arch = SlimArchive([])
        held1, held2 = arch(p1, record), arch(p2, _for_model(record, "m/b", 9))
        disk.put(p1, s1, held1, arch)
        disk.put(p2, s2, held2, arch)
        # Missing stamp or unslimmed record (not in archive.claims) is ignored by put().
        disk.put(p1, None, held1, arch)
        disk.put(p1, s1, record, SlimArchive([]))
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM slim_blobs").fetchone() == (2,)

    with slim_cache.SlimDiskCache.open(db) as disk:
        rows = disk.preload(root)
        # Prefix bounds isolate root from sibling directories with matching name prefixes.
        assert str(p1.resolve()) in rows and str(p2.resolve()) not in rows
        arch = SlimArchive([])
        assert disk.load(p1, None, arch, rows) is None
        assert disk.load(p2, s2, arch, rows) is None
        assert disk.load(p1, (s1[0] + 1, s1[1], s1[2]), arch, rows) is None

        # Corrupt cached JSON and corrupt zlib bytes both fall back cleanly.
        bad_rows = {str(p1.resolve()): (*s1, "claim", b"{not-json")}
        assert disk.load(p1, s1, arch, bad_rows) is None
        bad_zlib = {str(p1.resolve()): (*s1, "claim", b"\xffnot-zlib")}
        assert disk.load(p1, s1, arch, bad_zlib) is None

        # Record with verdict=None falls back cleanly.
        no_verdict = record.model_copy(update={"verdict": None})
        nv_rows = {str(p1.resolve()): (*s1, "claim", no_verdict.model_dump_json().encode())}
        assert disk.load(p1, s1, arch, nv_rows) is None

        # Erratum with edits forces fallback to full JSON on disk.
        edit_err = erratum(
            records=[record_ref(record)], edits=[{"path": "verdict.status", "value": "REJECTED"}]
        )
        assert disk.load(p1, s1, SlimArchive([edit_err]), rows) is None

        # Dropped table exercises sqlite3.Error handling in preload() and close().
        disk.put(p1, s1, arch(p1, record), arch)
        assert disk._conn is not None
        disk._conn.execute("DROP TABLE slim_records")
        assert disk.preload(root) == {}
    assert disk._conn is None


def test_load_states_and_archive_filter_by_model(monkeypatch, tmp_path, record):
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(tmp_path / "cache.sqlite"))
    wiki_dir = tmp_path / "wiki"
    r_one = _for_model(record, "org/model-one", 1)
    r_two = _for_model(record, "org/model-two", 2)
    _write_record(wiki_dir, r_one)
    p_two = _write_record(wiki_dir, r_two)

    orig_read_bytes = Path.read_bytes

    def forbid_other_model(self):
        if self == p_two:
            raise AssertionError("scanned another model's directory")
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", forbid_other_model)
    one_states = planner_states.load_states(wiki_dir, model="org/model-one")
    assert set(one_states) == {r_one.submission.identifier.slug}
    assert planner_states.load_states(wiki_dir, model="org/model-one") is one_states
    assert planner_states.load_states(wiki_dir, model="org/missing") == {}

    # Unfiltered load_states still reads all models and uses _READS.
    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)
    all_states = planner_states.load_states(wiki_dir)
    assert set(all_states) == {r_one.submission.identifier.slug, r_two.submission.identifier.slug}
    assert wiki_dir.resolve() in planner_states._READS
    assert (wiki_dir.resolve(), "org/model-one") in planner_states._MODEL_READS
    # Explicit multi-model states passed to registry_labels still filter to the requested model.
    from openinterpretability.explain import registry_labels

    labels = registry_labels(wiki_dir, "org/model-one", all_states)
    assert set(labels) == {r_one.submission.identifier.slug}


def test_sqlite_for_keep_selects_active_only_for_slim_archive(monkeypatch, tmp_path, record):
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(tmp_path / "c.sqlite"))
    with slim_cache.SlimDiskCache.for_keep(None) as c1:
        assert not c1.active
    with slim_cache.SlimDiskCache.for_keep(lambda p, r: r) as c2:
        assert not c2.active
    with slim_cache.SlimDiskCache.for_keep(SlimArchive([])) as c3:
        assert c3.active
        assert isinstance(c3._conn, sqlite3.Connection)

    # Inactive disk cache (keep=None or env=0) still parses and optionally slims records.
    wiki_dir = tmp_path / "wiki"
    _write_record(wiki_dir, record)
    plain = wiki.load_archive_paths(wiki_dir)
    assert len(plain) == 1 and plain[0][1] == record
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, "0")
    slimmed = wiki.load_archive_paths(wiki_dir, keep=SlimArchive([]))
    assert len(slimmed) == 1 and slimmed[0][1].submission.top_examples == []


def test_blob_cache_reuses_slim_record_across_worktrees_and_backfills(
    monkeypatch, tmp_path, record
):
    import hashlib

    from tests.test_errata import erratum

    db = tmp_path / "cache.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(db))
    wt_a, wt_b = tmp_path / "wt_a" / "wiki", tmp_path / "wt_b" / "wiki"
    p_a = _write_record(wt_a, record)
    p_b = wiki.archive_path(wt_b, record)
    p_b.parent.mkdir(parents=True, exist_ok=True)
    raw = p_a.read_bytes()
    p_b.write_bytes(raw)
    expected_claim = claim_of(record)

    # First worktree populates both slim_records and slim_blobs.
    arch_a = SlimArchive([])
    pairs_a = wiki.load_archive_paths(wt_a, keep=arch_a)
    assert len(pairs_a) == 1

    # Second worktree hits slim_blobs without ever parsing the full raw JSON bytes.
    orig_validate = AuditRecord.model_validate_json
    seen_payloads: list[bytes] = []

    def spy_validate(cls, data, *args, **kwargs):
        seen_payloads.append(data)
        if data == raw:
            raise AssertionError("parsed full JSON despite matching slim_blobs SHA-256")
        return orig_validate(data, *args, **kwargs)

    monkeypatch.setattr(AuditRecord, "model_validate_json", classmethod(spy_validate))
    arch_b = SlimArchive([])
    pairs_b = wiki.load_archive_paths(wt_b, keep=arch_b)
    assert len(pairs_b) == 1 and len(seen_payloads) == 1
    assert pairs_b[0][1] == pairs_a[0][1]
    assert arch_b.claims[id(pairs_b[0][1])] == expected_claim
    assert arch_b.paths[id(pairs_b[0][1])] == p_b

    # Backfill populated wt_b's path+stamp entry, so a second load skips read_bytes() too.
    # Both worktrees share one compressed blob row rather than duplicating slim_json.
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM slim_records").fetchone() == (2,)
        blobs = con.execute("SELECT slim_json FROM slim_blobs").fetchall()
        assert len(blobs) == 1 and not blobs[0][0].startswith(b"{")
    monkeypatch.setattr(AuditRecord, "model_validate_json", orig_validate)
    orig_read = Path.read_bytes

    def fail_read(self):
        if self == p_b:
            raise AssertionError("read bytes after blob backfill")
        return orig_read(self)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    arch_b2 = SlimArchive([])
    pairs_b2 = wiki.load_archive_paths(wt_b, keep=arch_b2)
    assert pairs_b2[0][1] == pairs_a[0][1]
    assert arch_b2.claims[id(pairs_b2[0][1])] == expected_claim
    monkeypatch.setattr(Path, "read_bytes", orig_read)

    # Direct _load_blob edge cases: stamp=None, errata-edited fallback, and SQL error.
    digest = hashlib.sha256(raw).hexdigest()
    with slim_cache.SlimDiskCache.open(db) as disk:
        arch = SlimArchive([])
        hit = disk._load_blob(p_b, None, digest, arch)
        assert hit == pairs_a[0][1] and disk._pending == []
        edit_err = erratum(
            records=[record_ref(record)], edits=[{"path": "verdict.status", "value": "REJECTED"}]
        )
        assert disk._load_blob(p_b, wiki.file_stamp(p_b), digest, SlimArchive([edit_err])) is None
        assert disk._pending == []
        assert disk._conn is not None
        disk._conn.execute("DROP TABLE slim_blobs")
        assert disk._load_blob(p_b, wiki.file_stamp(p_b), digest, arch) is None


def test_a_row_that_other_code_made_is_not_read(monkeypatch, tmp_path, record):
    """A row with another fingerprint is a miss by path and by blob, and is replaced (#11514)."""
    import hashlib

    db = tmp_path / "cache.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(db))
    wiki_dir = tmp_path / "wiki"
    path = _write_record(wiki_dir, record)
    stamp = wiki.file_stamp(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    wiki.load_archive_paths(wiki_dir, keep=SlimArchive([]))  # rows made by the current code

    monkeypatch.setattr(slim_cache, "fingerprint", lambda: "other code")
    with slim_cache.SlimDiskCache.open(db) as disk:
        assert disk.preload(wiki_dir) == {}
        assert disk._load_blob(path, stamp, digest, SlimArchive([])) is None
    arch = SlimArchive([])
    ((_, held),) = wiki.load_archive_paths(wiki_dir, keep=arch)
    assert arch.claims[id(held)] == claim_of(record)
    with sqlite3.connect(db) as con:
        # The new row replaced the old one: one blob per file, for the current code.
        assert con.execute("SELECT fingerprint FROM slim_blobs").fetchall() == [("other code",)]
    with slim_cache.SlimDiskCache.open(db) as disk:
        assert set(disk.preload(wiki_dir)) == {str(path.resolve())}


def test_a_stale_cached_claim_does_not_leave_an_old_verdict_standing(monkeypatch, tmp_path, record):
    """The re-review of a VERIFIED record sets the standing, with the cache on (#11514).

    The VERIFIED record's row holds the claim that older code made. Read, that claim makes
    the re-review look like a new hypothesis, and the VERIFIED would stay standing.
    """
    from datetime import timedelta

    db = tmp_path / "cache.sqlite"
    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(db))
    monkeypatch.setattr(planner_states, "_READS", {})
    wiki_dir = tmp_path / "wiki"
    verified = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"status": "VERIFIED"})}
    )
    _write_record(wiki_dir, verified)
    wiki.load_archive_paths(wiki_dir, keep=SlimArchive([]))
    with sqlite3.connect(db) as con:  # as if older code had made the row
        con.execute("UPDATE slim_blobs SET claim = 'old claim', fingerprint = 'old code'")
    stamp = verified.verdict.timestamp + timedelta(days=1)
    rejected = verified.verdict.model_copy(update={"status": "REJECTED", "timestamp": stamp})
    _write_record(wiki_dir, verified.model_copy(update={"verdict": rejected}))
    state = planner_states.load_states(wiki_dir)[verified.submission.identifier.slug]
    assert state.history[0][0] == "VERIFIED" and state.status == "REJECTED"
