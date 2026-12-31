"""Explanation records: coverage details, the caution flag, and files the check refuses."""

import shutil
from datetime import UTC, datetime

from openinterpretability.checking.checks import CheckReport
from openinterpretability.core.records.explanation_records import (
    CoverageDetail,
    ExplanationRecord,
    check_explanations,
    load_all,
)
from openinterpretability.planning import planner
from tests.test_explanation_records import _record, _write

WHEN = datetime(2026, 11, 17, tzinfo=UTC)

NOT_A_RECORD = "only explanation records (.json) and signatures belong in wiki/explanations/"


def test_a_coverage_result_without_its_random_baseline_has_no_detail():
    assert CoverageDetail.of({"coverage": 0.4}) is None
    assert ExplanationRecord.detail({}) is None


def test_coverage_detail_reads_minimal_units_and_minimal_coverage():
    detail = CoverageDetail.of(
        {
            "random_matched": True,
            "random_spread": 0.12,
            "heads_only": 0.3,
            "poles_only": 0.4,
            "heads_kept": {0: 2},
            "n_heads": 4,
            "minimal_units": [(1, 2, "positive")],
            "minimal_coverage": 0.75,
        }
    )
    assert detail is not None
    assert detail.random_spread == 0.12
    assert detail.heads_only == 0.3
    assert detail.poles_only == 0.4
    assert detail.heads_kept == {0: 2}
    assert detail.n_heads == 4
    assert detail.minimal_units == ["L1/N2+"]
    assert detail.minimal_coverage == 0.75


def test_no_measured_coverage_is_no_caution():
    record = _record(WHEN).model_copy(update={"prompt_coverage": None})
    assert record.coverage_caution is False
    assert _record(WHEN).coverage_caution is True  # its share is under the caution share


def test_the_check_refuses_other_files_and_records_at_the_wrong_path(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "configured_models", lambda: ("openai-community/gpt2",))
    monkeypatch.setattr(planner, "signed_models", lambda: ())
    wiki = tmp_path / "wiki"
    good = _write(wiki, _record(WHEN))
    note = good.parent / "notes.txt"
    note.write_text("x")
    good.with_name(good.name + ".sig").write_text("sig")  # a signature is no stray file (#13618)
    moved = good.parent / "20200101T000000Z.json"
    shutil.move(good, moved)
    report = CheckReport()
    check_explanations(wiki, report)
    problems = {p.path: p.message for p in report.problems}
    assert problems[note] == NOT_A_RECORD
    assert problems[moved] == f"should be at {good}"
    assert not any(p.name.endswith(".sig") for p in problems)


def test_load_all_and_check_explanations_continue_past_invalid_records(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "configured_models", lambda: ("openai-community/gpt2",))
    monkeypatch.setattr(planner, "signed_models", lambda: ())
    wiki = tmp_path / "wiki"
    good = _write(wiki, _record(WHEN))
    bad = good.parent / "00000000T000000Z.json"
    bad.write_text("not json")
    note = good.parent / "notes.txt"
    note.write_text("x")
    loaded = load_all(wiki)
    (records,) = loaded.values()
    assert [path for path, _ in records] == [good]
    report = CheckReport()
    check_explanations(wiki, report)
    problems = {p.path: p.message for p in report.problems}
    assert bad in problems and problems[bad].startswith("not a valid explanation record:")
    assert problems[note] == NOT_A_RECORD
