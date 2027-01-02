"""What the planner knows of each unit, from its records and their errata (#6810).

These tests are fast, so ``[tool.mutmut]`` selects them for ``planner_states.py``.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from openinterpretability.builder.archive import wiki
from openinterpretability.core.errata import Erratum, errata_path, record_ref
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.planning import planner_states


def later(record: AuditRecord, hours: int, reviewer: str | None = None) -> AuditRecord:
    update = {"timestamp": record.verdict.timestamp + timedelta(hours=hours)}
    if reviewer:
        update["reviewer_agent_model"] = reviewer
    return record.model_copy(update={"verdict": record.verdict.model_copy(update=update)})


def set_aside(*records: AuditRecord) -> Erratum:
    return Erratum.model_validate_json(json.dumps({
        "id": "bug", "date": "2026-11-13", "title": "A bug", "bug": "What it did.",
        "fixed_in": "abcdef1", "set_aside": True, "records": [record_ref(r) for r in records],
    }))  # fmt: skip


def test_the_planner_skips_records_whose_evidence_is_missing(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(wiki, "load_archive_paths", lambda d, **kw: calls.append((d, kw)) or [])
    assert planner_states.load_states(tmp_path) == {}
    ((path, kw),) = calls
    assert path == tmp_path and kw["skip_missing"] is True and kw["cache"] == {}


def _parses(monkeypatch):
    """Count the records that are parsed from their files."""
    parsed = []
    real = AuditRecord.model_validate_json

    def counting(text, *args, **kwargs):
        record = real(text, *args, **kwargs)
        parsed.append(record.submission.identifier.slug)
        return record

    monkeypatch.setattr(AuditRecord, "model_validate_json", counting)
    return parsed


def test_a_second_read_parses_nothing_and_gives_the_same_states(monkeypatch, tmp_path, record):
    # #7391: explain --run read every record twice before each draw.
    from tests.test_planner import _record, _registry

    wiki_dir = _registry(tmp_path, _record(record, status="VERIFIED", idx=1))
    first = planner_states.load_states(wiki_dir)
    parsed = _parses(monkeypatch)
    assert planner_states.load_states(wiki_dir) is first
    assert parsed == []


def test_a_new_record_alone_is_parsed(monkeypatch, tmp_path, record):
    from tests.test_planner import _record, _registry

    old, new = _record(record, status="VERIFIED", idx=1), _record(record, status="REJECTED", idx=2)
    wiki_dir = _registry(tmp_path, old)
    assert set(planner_states.load_states(wiki_dir)) == {old.submission.identifier.slug}
    parsed = _parses(monkeypatch)
    _registry(tmp_path, new)
    states = planner_states.load_states(wiki_dir)
    assert parsed == [new.submission.identifier.slug]
    assert set(states) == {old.submission.identifier.slug, new.submission.identifier.slug}


def test_a_record_that_leaves_the_wiki_leaves_the_states(tmp_path, record):
    # explain --run adds its open PRs' records and takes them away again (#5826).
    from tests.test_planner import _record, _registry

    rec = _record(record, status="VERIFIED", idx=1)
    wiki_dir = _registry(tmp_path, rec)
    assert planner_states.load_states(wiki_dir)
    wiki.archive_path(wiki_dir, rec).unlink()
    assert planner_states.load_states(wiki_dir) == {}
    assert planner_states._READS[wiki_dir.resolve()].records == {}


def test_a_changed_errata_file_builds_the_states_again(tmp_path, record):
    from tests.test_errata import erratum
    from tests.test_planner import _record, _registry

    rec = _record(record, status="VERIFIED", idx=1)
    wiki_dir = _registry(tmp_path, rec)
    first = planner_states.load_states(wiki_dir)
    errata = erratum(
        records=[record_ref(rec)], edits=[{"path": "verdict.status", "value": "REJECTED"}]
    )
    errata_path(wiki_dir).write_text(errata.model_dump_json() + "\n")
    again = planner_states.load_states(wiki_dir)
    assert again is not first
    assert again[rec.submission.identifier.slug].record.verdict.status == "REJECTED"


def test_a_changed_record_file_is_parsed_again(tmp_path, record):
    from tests.test_planner import _record, _registry

    rec = _record(record, status="VERIFIED", idx=1)
    wiki_dir = _registry(tmp_path, rec)
    planner_states.load_states(wiki_dir)
    path = wiki.archive_path(wiki_dir, rec)
    changed = rec.model_copy(
        update={"verdict": rec.verdict.model_copy(update={"status": "REJECTED"})}
    )
    path.write_text(changed.model_dump_json() + "\n")
    state = planner_states.load_states(wiki_dir)[rec.submission.identifier.slug]
    assert state.record.verdict.status == "REJECTED"


def test_without_a_cache_the_archive_is_parsed_every_time(monkeypatch, tmp_path, record):
    from tests.test_planner import _record, _registry

    wiki_dir = _registry(tmp_path, _record(record, status="VERIFIED", idx=1))
    parsed = _parses(monkeypatch)
    wiki.load_archive_paths(wiki_dir)
    wiki.load_archive_paths(wiki_dir)
    assert len(parsed) == 2


def test_a_file_stamp_is_none_with_no_file(tmp_path):
    assert wiki.file_stamp(tmp_path / "missing.json") is None
    (tmp_path / "a.json").write_text("{}")
    mtime, size, inode = wiki.file_stamp(tmp_path / "a.json")
    assert size == 2 and inode == (tmp_path / "a.json").stat().st_ino and mtime > 0


def test_a_set_aside_record_after_a_counted_one_is_not_the_units_record(record):
    newer = later(record, 1)
    pairs = [(Path("old.json"), record), (Path("new.json"), newer)]
    state = planner_states.states_of(pairs, [set_aside(newer)])[record.submission.identifier.slug]
    assert (state.record, state.record_path) == (record, Path("old.json"))
    assert state.experiments == 2 and state.last == newer.verdict.timestamp


def test_a_unit_whose_records_are_all_set_aside_keeps_its_newest(record):
    newer = later(record, 1)
    pairs = [(Path("old.json"), record), (Path("new.json"), newer)]
    state = planner_states.states_of(pairs, [set_aside(record, newer)])
    assert state[record.submission.identifier.slug].record_path == Path("new.json")


def test_independent_reviews_add_up(record):
    other = later(record, 1, reviewer="openai/another-model")
    assert not record.self_reviewed and not other.self_reviewed
    pairs = [(Path("a.json"), record), (Path("b.json"), other)]
    state = planner_states.states_of(pairs, [])[record.submission.identifier.slug]
    assert state.independent_reviews == 2
    assert len(state.reviewers) == 2


def test_a_rebuild_hashes_only_the_new_records_claims(monkeypatch, tmp_path, record):
    # #7519: claim_of took 6 of the 10 s that states_of took when a record landed.
    from openinterpretability.builder.archive import slim_cache
    from openinterpretability.builder.registry import tree
    from tests.test_planner import _record, _registry

    monkeypatch.setenv(slim_cache.SLIM_CACHE_ENV, str(tmp_path / "slim.sqlite"))
    old, new = _record(record, status="VERIFIED", idx=1), _record(record, status="REJECTED", idx=2)
    wiki_dir = _registry(tmp_path, old)
    planner_states.load_states(wiki_dir)
    hashed = []
    real = tree.claim_of
    monkeypatch.setattr(tree, "claim_of", lambda r: hashed.append(r.submission.identifier.slug)
                        or real(r))  # fmt: skip
    _registry(tmp_path, new)
    states = planner_states.load_states(wiki_dir)
    assert hashed == [new.submission.identifier.slug]
    read = planner_states._READS[wiki_dir.resolve()]
    assert sorted(read.claims.values()) == sorted([real(old), real(new)])
    assert set(states) == {old.submission.identifier.slug, new.submission.identifier.slug}


def test_build_tree_uses_a_known_claim_only_for_an_unedited_record(monkeypatch, record):
    from openinterpretability.builder.registry import tree
    from tests.test_errata import erratum
    from tests.test_planner import _record

    plain, edited = (
        _record(record, status="VERIFIED", idx=1),
        _record(record, status="VERIFIED", idx=2),
    )
    edit = erratum(
        records=[record_ref(edited)], edits=[{"path": "verdict.status", "value": "REJECTED"}]
    )
    hashed = []
    real = tree.claim_of
    monkeypatch.setattr(tree, "claim_of", lambda r: hashed.append(r.submission.identifier.slug)
                        or real(r))  # fmt: skip
    claims = {id(plain): "known-plain", id(edited): "known-edited"}
    models = tree.build_tree([plain, edited], [edit], claims=claims)
    found = {e.record.submission.identifier.slug: e.claim for m in models for layer in m.layers
             for u in layer.units for e in u.experiments}  # fmt: skip
    assert found[plain.submission.identifier.slug] == "known-plain"
    assert found[edited.submission.identifier.slug] == real(edited.model_copy(
        update={"verdict": edited.verdict.model_copy(update={"status": "REJECTED"})}))  # fmt: skip
    assert hashed == [edited.submission.identifier.slug]


def test_the_cache_holds_slim_records_with_their_full_claims(tmp_path, record):
    # #7537: in full, 4,619 records took 6.8 GB, and the draw was killed.
    from openinterpretability.builder.registry.tree import claim_of
    from tests.test_planner import _record, _registry

    full = _record(record, status="VERIFIED", idx=1)
    assert full.submission.top_examples  # the evidence that a slim record drops
    wiki_dir = _registry(tmp_path, full)
    states = planner_states.load_states(wiki_dir)
    read = planner_states._READS[wiki_dir.resolve()]
    ((_, held),) = read.records.values()
    assert (
        held.submission.top_examples == []
        and held is states[full.submission.identifier.slug].record
    )
    assert list(read.claims.values()) == [claim_of(full)]  # not the slim record's own hash
    assert read.archive.claims == {} and read.archive.paths == {}  # moved to read.claims


def test_a_record_that_an_erratum_edits_stays_full_once_the_errata_change(tmp_path, record):
    from tests.test_errata import erratum
    from tests.test_planner import _record, _registry

    rec = _record(record, status="VERIFIED", idx=1)
    wiki_dir = _registry(tmp_path, rec)
    planner_states.load_states(wiki_dir)
    read = planner_states._READS[wiki_dir.resolve()]
    ((_, slim),) = read.records.values()
    assert slim.submission.top_examples == []
    edit = erratum(
        records=[record_ref(rec)], edits=[{"path": "verdict.status", "value": "REJECTED"}]
    )
    errata_path(wiki_dir).write_text(edit.model_dump_json() + "\n")
    states = planner_states.load_states(wiki_dir)
    ((_, held),) = read.records.values()  # parsed again, under the new errata
    assert held.submission.top_examples == rec.submission.top_examples
    assert states[rec.submission.identifier.slug].record.verdict.status == "REJECTED"


def test_a_cached_record_is_not_kept_again(tmp_path, record):
    from tests.test_planner import _record, _registry

    wiki_dir = _registry(tmp_path, _record(record, status="VERIFIED", idx=1))
    kept, cache = [], {}

    def keep(path, rec):
        kept.append(path)
        return rec.model_copy()

    first = wiki.load_archive_paths(wiki_dir, keep=keep, cache=cache)
    second = wiki.load_archive_paths(wiki_dir, keep=keep, cache=cache)
    assert len(kept) == 1 and second[0][1] is first[0][1] is next(iter(cache.values()))[1]


def test_a_rewritten_record_gets_its_own_claim_not_a_stale_one(tmp_path, record):
    # Found by the sweep for v0.6.3. A record parsed again can take the id() of the object
    # that it replaced. So a claim kept by id() could be the old one. It is kept by stamp.
    from openinterpretability.builder.archive import wiki
    from openinterpretability.builder.registry import tree
    from tests.test_planner import _record, _registry

    rec = _record(record, status="VERIFIED", idx=1)
    wiki_dir = _registry(tmp_path, rec)
    planner_states.load_states(wiki_dir)
    path = wiki.archive_path(wiki_dir, rec)
    old_stamp = wiki.file_stamp(path)
    changed = rec.model_copy(update={"submission": rec.submission.model_copy(
        update={"natural_language_explanation": "A changed explanation."})})  # fmt: skip
    path.write_text(changed.model_dump_json() + "\n")
    planner_states.load_states(wiki_dir)
    claims = planner_states._READS[wiki_dir.resolve()].claims
    assert list(claims) == [(path, wiki.file_stamp(path))] != [(path, old_stamp)]
    assert list(claims.values()) == [tree.claim_of(changed)] != [tree.claim_of(rec)]


def test_forget_reads_drops_one_directorys_reads_alone(monkeypatch, tmp_path):
    reads = {tmp_path.resolve(): 1, (tmp_path / "other").resolve(): 2}
    model_reads = {(tmp_path.resolve(), "a"): 3, (tmp_path.resolve(), "b"): 4,
                   ((tmp_path / "other").resolve(), "a"): 5}  # fmt: skip
    monkeypatch.setattr(planner_states, "_READS", reads)
    monkeypatch.setattr(planner_states, "_MODEL_READS", model_reads)
    planner_states.forget_reads(tmp_path / "x" / "..")
    assert reads == {(tmp_path / "other").resolve(): 2}
    assert model_reads == {((tmp_path / "other").resolve(), "a"): 5}
