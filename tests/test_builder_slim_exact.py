"""Exact tests of builder/archive/slim.py, which kill its surviving mutants (#6491)."""

from datetime import date

from openinterpretability.builder.archive.registry_pii import scrub_record
from openinterpretability.builder.archive.slim import SlimArchive, full_record, slim
from openinterpretability.builder.archive.wiki import experiment_id
from openinterpretability.builder.registry.experiment import Experiment
from openinterpretability.builder.registry.significance import significance
from openinterpretability.builder.registry.tree import claim_of
from openinterpretability.core.errata import Edit, Erratum, ErratumRule

EMAIL = "jane.doe@somemail.org"


def editing(record):
    """Return an erratum that covers ``record`` by its model and edits its maximum."""
    rule = ErratumRule(models=[record.submission.identifier.model_name])
    edit = Edit(path="submission.max_activation", value=3.0)
    return Erratum(id="fix", date=date(2026, 11, 1), title="t", bug="b",
                   fixed_in="abcdef1", edits=[edit], rule=rule)  # fmt: skip


def on_disk(record, tmp_path, scrubbed):
    """Return an experiment of ``record`` held slim, with its file in ``tmp_path``."""
    mailed = record.submission.model_copy(update={"natural_language_explanation": EMAIL})
    record = record.model_copy(update={"submission": mailed})
    path = tmp_path / "r.json"
    path.write_text(record.model_dump_json())
    e = Experiment(slim(record), significance(record), experiment_id(record), True)
    e.source, e.scrubbed, e.errata = path, scrubbed, [editing(record)]
    return e, record


def test_full_record_unscrubbed_is_the_file_with_its_errata(record, tmp_path):
    e, loaded = on_disk(record, tmp_path, scrubbed=False)
    full = full_record(e)
    assert full.submission.natural_language_explanation == EMAIL
    assert full.submission.max_activation == 3.0
    edited = loaded.submission.model_copy(update={"max_activation": 3.0})
    assert full.model_dump() == loaded.model_copy(update={"submission": edited}).model_dump()


def test_full_record_scrubbed_is_scrubbed_again(record, tmp_path):
    e, _ = on_disk(record, tmp_path, scrubbed=True)
    full = full_record(e)
    e.scrubbed = False
    assert full.model_dump() == scrub_record(full_record(e)).model_dump()
    assert EMAIL not in full.submission.natural_language_explanation
    assert full.submission.max_activation == 3.0


def test_slim_of_a_record_with_no_verdict_keeps_no_verdict(record):
    held = slim(record.model_copy(update={"verdict": None}))
    assert held.verdict is None
    assert held.submission.top_examples == []


def test_the_archive_keeps_the_path_and_claim_by_the_slim_records_id(record, tmp_path):
    archive = SlimArchive([])
    held = archive(tmp_path / "r.json", record)
    assert held is not record and held.submission.top_examples == []
    assert archive.paths == {id(held): tmp_path / "r.json"}
    assert archive.claims == {id(held): claim_of(record)}


def test_a_record_an_erratum_edits_is_held_in_full(record, tmp_path):
    archive = SlimArchive([editing(record)])
    assert archive(tmp_path / "r.json", record) is record
    assert archive.paths == {} and archive.claims == {}
