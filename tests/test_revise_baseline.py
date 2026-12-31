"""``scripts/revise_baseline.py``: the share of revise follow-ups that pass review (#6399)."""

import importlib.util
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import experiment_id
from tests.test_revision import _attempt, _wiki

_SPEC = importlib.util.spec_from_file_location(
    "revise_baseline", Path(__file__).parents[1] / "scripts" / "revise_baseline.py"
)
rb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rb)


def _revising(record, text, minutes, status, earlier):
    attempt = _attempt(record, text, minutes, status)
    sub = attempt.submission.model_copy(update={"supersedes": experiment_id(earlier)})
    return attempt.model_copy(update={"submission": sub})


def _chain(record):
    """A needs-revision first reading, a passing follow-up, and a failing follow-up of that."""
    first = _attempt(record, "A", 1, "NEEDS_REVISION")
    second = _revising(record, "B", 2, "VERIFIED", first)
    third = _revising(record, "C", 3, "REJECTED", second)
    return first, second, third


def test_only_follow_ups_of_needs_revision_records_count(record):
    first, second, third = _chain(record)
    rows = rb.pairs([first, second, third])
    assert [r["status"] for r in rows] == ["VERIFIED"]  # the third revises a passing record
    assert rows[0]["first"] is True


def test_a_follow_up_of_a_follow_up_is_not_a_first_follow_up(record):
    first = _attempt(record, "A", 1, "NEEDS_REVISION")
    second = _revising(record, "B", 2, "NEEDS_REVISION", first)
    third = _revising(record, "C", 3, "VERIFIED", second)
    rows = {r["status"]: r for r in rb.pairs([first, second, third])}
    assert rows["NEEDS_REVISION"]["first"] is True
    assert rows["VERIFIED"]["first"] is False


def test_a_missing_or_foreign_earlier_record_is_left_out(record):
    first = _attempt(record, "A", 1, "NEEDS_REVISION")
    orphan = _revising(record, "B", 2, "VERIFIED", first)
    assert rb.pairs([orphan]) == []  # its earlier record is not in the set
    other = first.submission.identifier.model_copy(update={"neuron_idx": 99})
    foreign = first.model_copy(
        update={"submission": first.submission.model_copy(update={"identifier": other})}
    )
    assert rb.pairs([foreign, orphan]) == []  # another pole's id of the same name


def test_a_record_without_an_earlier_one_is_left_out(record):
    assert rb.pairs([_attempt(record, "A", 1, "NEEDS_REVISION")]) == []


def test_wilson_interval_and_binomial_tail():
    assert rb.wilson(0, 0) == (0.0, 1.0)
    low, high = rb.wilson(6, 7)
    assert low == pytest.approx(0.487, abs=1e-3)
    assert high == pytest.approx(0.974, abs=1e-3)
    assert rb.binomial_tail(7, 7, 0.5) == pytest.approx(0.5**7)
    assert rb.binomial_tail(0, 3, 0.2) == pytest.approx(1.0)


def test_tables_split_by_model_half_and_first():
    rows = [
        {"model": "m", "half": "early", "status": "VERIFIED", "first": True},
        {"model": "m", "half": "late", "status": "REJECTED", "first": False},
    ]
    tables = rb.tables(rows)
    by = {(t["by"], t.get("group")): t for t in tables}
    assert by[("all", None)]["verified"] == 1
    assert by[("half", "early")]["rate"] == 1.0
    assert by[("half", "late")]["rate"] == 0.0
    assert by[("first", "first follow-ups")]["n"] == 1
    assert by[("model_half", "m late")]["n"] == 1


def test_the_command_writes_rates_and_the_circuit_row(record, tmp_path):
    first, second, _ = _chain(record)
    wiki = _wiki(tmp_path, [first, second])
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(rb.main, ["--wiki", str(wiki), "--out", str(out)])
    assert result.exit_code == 0, result.output
    lines = [rb.json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["n"] == 1
    assert [t["table"] for t in lines].count("circuit") == 2
