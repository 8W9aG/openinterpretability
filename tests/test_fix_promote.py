"""Tests of ``fix promote``: a fix record's ``fixed`` version (#13532, fix/promote.py)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.pages.fix_pages import load_fixes
from openinterpretability.checking.fix_checks import patch_problem
from openinterpretability.cli import cli
from openinterpretability.core.records.fix_records import (
    ChosenFix,
    Failure,
    FixPlan,
    FixProblem,
    FixRecord,
    PlanPoint,
    PromptEvidence,
    record_path,
)
from openinterpretability.fix.promote import promote, refusals, report_summary
from openinterpretability.patches.schema import Patch
from openinterpretability.patches.store import PatchStore

MODEL = "EleutherAI/pythia-70m"
EXPLAINED = f"{'0' * 12}/20261201T000000Z"
DECISION = "https://github.com/8W9aG/openinterpretability/issues/5220#issuecomment-1"
STOPPED = "EleutherAI--pythia-70m/L5/N1677-positive"
PATCH = Patch(base=f"{MODEL}@main", evidence={"note": "kept"}).sealed()


def _record(*, patch=PATCH.id, chosen=True, explained=True, after=" four"):
    plan = FixPlan(points=[PlanPoint(name="B", generality=0.9, interference=0.05)],
                   frontier=["B"], knee="B", floor=0.8, chosen="B")  # fmt: skip
    fix = ChosenFix(setting="B", patch_id=patch, interference={"verdict": "old"})
    fix = fix if chosen else None
    problem = FixProblem(model_name=MODEL, model_revision="abc123", family="data/family.jsonl",
                         family_sha256="0" * 64,
                         example=Failure(prompt="A spider has eight legs and a dog has",
                                         right=" four", copied=" legs"))  # fmt: skip
    evidence = [PromptEvidence(prompt="A spider has eight legs and a dog has", target=" four",
                               before=" legs", after=after,
                               explanation=EXPLAINED if explained else None)]  # fmt: skip
    return FixRecord(problem=problem, plan=plan, chosen=fix, evidence=evidence,
                     package_version="0.8.0",
                     written=datetime(2026, 12, 1, tzinfo=UTC))  # fmt: skip


def _write(wiki, record, patch=True):
    if patch:
        PatchStore(wiki, PATCH.base).write(PATCH, sign=False)
    path = record_path(wiki, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json())
    return path


def _report(tmp_path, first=None):
    path = tmp_path / "report.jsonl"
    rows = [first or {"table": "summary", "verdict": "interference", "poles_tested": 834,
                      "flipped": ["x"] * 50}, {"table": "unit"}]  # fmt: skip
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_a_complete_record_with_a_decision_has_no_refusal():
    assert refusals(_record(), [DECISION]) == []


def test_each_refusal_is_reported_on_its_own():
    assert refusals(_record(chosen=False), [DECISION]) == ["the record has no sealed patch"]
    assert refusals(_record(patch=None), [DECISION]) == ["the record has no sealed patch"]
    assert refusals(_record(), []) == ["no --decision link was given"]
    unexplained = refusals(_record(explained=False), [DECISION])
    assert unexplained == ["1 train prompt(s) have no explanation record (§9.6), such as: "
                           "A spider has eight legs and a dog has"]  # fmt: skip
    wrong = refusals(_record(after=" legs"), [DECISION])
    assert wrong == ["1 train prompt(s) give a wrong answer with the patch, such as: "
                     "A spider has eight legs and a dog has"]  # fmt: skip


def test_a_prompt_with_no_answers_is_not_a_wrong_answer():
    assert refusals(_record(after=None), [DECISION]) == []


def test_report_summary_needs_a_summary_first(tmp_path):
    assert report_summary(_report(tmp_path))["poles_tested"] == 834
    with pytest.raises(ValueError, match="does not start with a summary row"):
        report_summary(_report(tmp_path, {"table": "unit"}))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="does not start with a summary row"):
        report_summary(empty)


def test_promote_writes_a_fixed_version_and_keeps_the_old_one(tmp_path):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record())
    new = promote(old, _report(tmp_path), [DECISION], [STOPPED], wiki)
    assert new != old and old.exists()
    record = FixRecord.model_validate_json(new.read_text())
    assert record.status == "fixed"
    assert record.decisions == [DECISION] and record.stopped_footprint == [STOPPED]
    assert record.chosen.interference["poles_tested"] == 834
    assert record.evidence == _record().evidence and record.written > _record().written
    fixed = PatchStore(wiki, PATCH.base).get(record.chosen.patch_id)
    assert fixed.id != PATCH.id and fixed.ops == PATCH.ops and fixed.parents == PATCH.parents
    assert fixed.evidence == {"note": "kept", "verdict": "fixed", "decisions": [DECISION]}
    assert patch_problem(wiki, record) is None


def test_promote_needs_the_patch_in_the_store(tmp_path):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record(), patch=False)
    with pytest.raises(ValueError, match="no single patch"):
        promote(old, _report(tmp_path), [DECISION], [], wiki)
    assert list(old.parent.iterdir()) == [old]


def test_promote_refuses_and_writes_nothing(tmp_path):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record(explained=False))
    with pytest.raises(ValueError, match="can't be fixed: no --decision link was given; 1 train"):
        promote(old, _report(tmp_path), [], [], wiki)
    assert list(old.parent.iterdir()) == [old]
    assert len(list(PatchStore(wiki, PATCH.base).folder.iterdir())) == 1  # no fixed patch


def test_promote_rejects_a_bad_link_or_slug(tmp_path):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record())
    with pytest.raises(ValueError, match="decisions"):
        promote(old, _report(tmp_path), ["not a link"], [], wiki)
    with pytest.raises(ValueError, match="stopped_footprint"):
        promote(old, _report(tmp_path), [DECISION], ["L5/N1677"], wiki)
    assert len(list(PatchStore(wiki, PATCH.base).folder.iterdir())) == 1  # no fixed patch


def test_the_command_writes_the_version_or_says_why_not(tmp_path):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record())
    report = _report(tmp_path)
    base = ["fix", "promote", str(old), "--report", str(report), "--wiki-dir", str(wiki)]
    refused = CliRunner().invoke(cli, base)
    assert refused.exit_code == 1 and "no --decision link was given" in refused.output
    done = CliRunner().invoke(cli, [*base, "--decision", DECISION, "--stopped", STOPPED])
    assert done.exit_code == 0, done.output
    line = next(x for x in done.output.splitlines() if x.startswith("fix record: "))
    written_path = Path(line.removeprefix("fix record: "))
    written = FixRecord.model_validate_json(written_path.read_text())
    assert written.status == "fixed" and written.stopped_footprint == [STOPPED]


def test_the_fix_page_shows_a_fixed_fix_with_its_decisions(tmp_path, record):
    wiki = tmp_path / "wiki"
    old = _write(wiki, _record())
    promote(old, _report(tmp_path), [DECISION], [STOPPED], wiki)
    site = tmp_path / "site"
    views = load_fixes(wiki)
    compile_site([record], site, fixes=views)
    page = (site / views[0].href).read_text()
    assert 'data-fix-status="fixed"' in page and "Status: draft." not in page
    assert "<strong>Status: fixed.</strong>" in page
    assert "on 834 explained units, of which 50 lose their explanation" in page
    assert f'href="{DECISION}"' in page and f"<li>{STOPPED}</li>" in page
    assert "These 1 footprint units count as <strong>stopped</strong>" in page


def test_a_fixed_page_with_no_links_or_stops_leaves_both_lists_out(tmp_path, record):
    wiki = tmp_path / "wiki"
    fixed = _record().model_copy(update={"status": "fixed"})
    _write(wiki, fixed)
    site = tmp_path / "site"
    views = load_fixes(wiki)
    compile_site([record], site, fixes=views)
    page = (site / views[0].href).read_text()
    assert "<strong>Status: fixed.</strong>" in page
    assert "The decisions:" not in page and "count as <strong>stopped</strong>" not in page
    assert "lose their explanation" not in page
