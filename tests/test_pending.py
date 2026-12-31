"""Pending experiments on the home and model pages (builder/registry/pending.py, #3283)."""

import json
import subprocess
from pathlib import Path

import pytest
from labinacan.site import github

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.registry import pending


def _pr(branch, number=7, fork=False, draft=False):
    url = f"https://github.com/o/r/pull/{number}"
    return {"number": number, "url": url, "headRefName": branch, "isCrossRepository": fork,
            "isDraft": draft, "createdAt": "2026-11-16T22:09:36Z"}  # fmt: skip


def test_a_branch_names_its_unit_pole_and_kind():
    p = pending.parse(_pr("experiment/Qwen--Qwen2.5-0.5B-L15-N1365-positive-reevaluate"))
    assert (p.model_slug, p.layer, p.unit, p.pole, p.kind) == (
        "Qwen--Qwen2.5-0.5B", 15, "N1365", "positive", "reevaluate",
    )  # fmt: skip
    assert p.unit_href == "models/Qwen--Qwen2.5-0.5B/L15/N1365.html" and p.opened == "2026-11-16"
    head = pending.parse(_pr("experiment/EleutherAI--pythia-70m-L2-H4"))
    assert (head.unit, head.pole, head.kind) == ("H4", None, "explore")


def test_forks_and_other_branches_are_not_listed():
    assert pending.parse(_pr("experiment/openai-community--gpt2-L3-N7-positive", fork=True)) is None
    assert pending.parse(_pr("site/pending-3283")) is None


def test_the_home_and_model_pages_list_the_pending_experiments(tmp_path, record):
    from tests.test_compiler import experiment

    records = [experiment(record, idx=1, status="VERIFIED", counts=(10, 0, 5, 0))]
    slug = record.submission.identifier.model_name.replace("/", "--")
    own = pending.parse(_pr(f"experiment/{slug}-L3-N1-positive-revise", draft=True))
    other = pending.parse(_pr("experiment/other--model-L2-H4", number=9))
    compile_site(records, tmp_path / "a", pending=[own, other])
    home = (tmp_path / "a" / "index.html").read_text(encoding="utf-8")
    assert "Pending experiments" in home and "running (draft)" in home
    assert "pull/7" in home and "pull/9" in home and "revise" in home
    model = (tmp_path / "a" / "models" / slug / "index.html").read_text(encoding="utf-8")
    assert "Pending experiments" in model and "pull/7" in model and "pull/9" not in model
    assert not (tmp_path / "a" / "pending.html").exists()
    compile_site(records, tmp_path / "b")
    assert "Pending experiments" not in (tmp_path / "b" / "index.html").read_text(encoding="utf-8")


def test_with_pages_marks_only_the_units_that_have_a_page():
    has = pending.parse(_pr("experiment/EleutherAI--pythia-70m-L1-N4-positive", number=3))
    lacks = pending.parse(_pr("experiment/EleutherAI--pythia-70m-L1-N981-positive", number=4))
    assert not has.has_page and not lacks.has_page  # unknown until the build says so
    marked = pending.with_pages([has, lacks], {"models/EleutherAI--pythia-70m/L1/N4.html"})
    assert [p.has_page for p in marked] == [True, False]
    assert [p.number for p in marked] == [3, 4]


def test_a_unit_with_no_page_links_its_pr_not_a_missing_page(tmp_path, record):
    """A pending row links its unit's page only when the site has it (#6659)."""
    from tests.test_compiler import experiment

    records = [experiment(record, idx=1, status="VERIFIED", counts=(10, 0, 5, 0))]
    slug = record.submission.identifier.model_name.replace("/", "--")
    studied = pending.parse(_pr(f"experiment/{slug}-L3-N1-positive-revise", number=7))
    new = pending.parse(_pr(f"experiment/{slug}-L3-N981-positive", number=8, draft=True))
    compile_site(records, tmp_path, pending=[studied, new])
    for page in (tmp_path / "index.html", tmp_path / "models" / slug / "index.html"):
        html = page.read_text(encoding="utf-8")
        assert f"models/{slug}/L3/N1.html" in html
        assert "N981.html" not in html and "L3/N981" in html
        assert html.count('href="https://github.com/o/r/pull/8"') == 2  # the unit cell and PR cell
    assert (tmp_path / "models" / slug / "L3" / "N1.html").exists()
    assert not (tmp_path / "models" / slug / "L3" / "N981.html").exists()


def test_without_gh_nothing_is_fetched(monkeypatch):
    monkeypatch.setattr(github.shutil, "which", lambda _: None)
    assert pending.open_experiments() == []


@pytest.mark.parametrize(
    "error",
    [subprocess.TimeoutExpired("gh", 60), subprocess.CalledProcessError(1, "gh"), OSError("gh")],
)
def test_a_gh_call_that_fails_or_times_out_lists_nothing(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(github.shutil, "which", lambda _: "/usr/bin/gh")
    monkeypatch.setattr(github.subprocess, "run", fail)
    assert pending.open_experiments() == []


def test_the_open_experiments_are_parsed_from_gh_newest_first(monkeypatch):
    older = _pr("experiment/EleutherAI--pythia-70m-L2-N5-negative", number=3)
    older["createdAt"] = "2026-11-10T08:00:00Z"
    prs = [older, _pr("experiment/EleutherAI--pythia-70m-L1-N4-positive", number=9),
           _pr("experiment/EleutherAI--pythia-70m-L3-N6-positive", number=11, fork=True),
           _pr("site/pending-3283", number=12)]  # fmt: skip
    calls = []

    def fake_run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps(prs), stderr="")

    monkeypatch.setattr(github.shutil, "which", lambda _: "/usr/bin/gh")
    monkeypatch.setattr(github.subprocess, "run", fake_run)
    found = pending.open_experiments()
    assert [(p.number, p.unit, p.opened) for p in found] == [
        (9, "N4", "2026-11-16"), (3, "N5", "2026-11-10"),
    ]  # fmt: skip
    assert calls[0][:4] == ["gh", "pr", "list", "--state"]


def test_open_experiments_asks_for_the_fields_it_reads(monkeypatch):
    seen = []
    monkeypatch.setattr(pending, "open_prs", lambda fields: seen.append(fields) or [])
    assert pending.open_experiments() == []
    assert seen == ["number,url,headRefName,isCrossRepository,isDraft,createdAt"]


def test_a_pending_file_replaces_gh(monkeypatch, tmp_path):
    """$OPENINTERPRETABILITY_PENDING_FILE gives the PRs, so no gh call is made (#5429)."""
    path = tmp_path / "prs.json"
    path.write_text(json.dumps([
        {"number": 7, "url": "u7", "headRefName": "experiment/m-L1-N2-negative",
         "isCrossRepository": False, "isDraft": True, "createdAt": "2026-12-01T00:00:00Z"},
        {"number": 8, "url": "u8", "headRefName": "docs/not-an-experiment",
         "isCrossRepository": False, "isDraft": False, "createdAt": "2026-12-02T00:00:00Z"},
    ]))  # fmt: skip
    monkeypatch.setenv(pending.PENDING_FILE_ENV, str(path))
    monkeypatch.setattr(github.shutil, "which", lambda _: pytest.fail("gh was called"))
    found = pending.open_experiments()
    assert [(p.number, p.pole, p.draft) for p in found] == [(7, "negative", True)]


def test_the_sample_fixture_names_sample_units():
    """The sample site's pending rows are units of the sample records, both poles (#5429)."""
    rows = json.loads((Path(__file__).parent / "fixtures" / "sample-pending.json").read_text())
    found = [pending.parse(r) for r in rows]
    assert {p.pole for p in found} == {"positive", "negative"}
    assert {p.model_slug for p in found} == {"Qwen--Qwen2.5-0.5B"}


def test_a_follow_up_branch_with_its_draw_time_is_listed():
    """A follow-up's branch ends in its draw's time (draw_steps.claim_branch, #6066)."""
    found = pending.parse(_pr("experiment/m-L4-N1889-positive-revise-1201000000"))
    assert (found.unit, found.pole, found.kind) == ("N1889", "positive", "revise")


def test_an_explore_branch_with_its_draw_time_is_listed():
    """A new-unit branch with its draw time parses as explore (#15348)."""
    found = pending.parse(_pr("experiment/m-L4-N1889-positive-1201000000"))
    assert (found.unit, found.pole, found.kind) == ("N1889", "positive", "explore")
