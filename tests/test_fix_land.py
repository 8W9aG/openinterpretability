"""``fix record --land`` lands the fix record and its patch as their own PR (#13500)."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability import fix_land
from openinterpretability.cli import cli
from openinterpretability.core.records.fix_records import FixRecord
from openinterpretability.loops import experiment_loop as el
from tests.test_experiment_loop import URL, repo  # noqa: F401  (a fixture)
from tests.test_fix_records import MODEL, _plan


@pytest.fixture(autouse=True)
def _no_signing(monkeypatch):
    monkeypatch.setenv("OPENINTERPRETABILITY_AUTO_SIGN", "0")


def _git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def _record(plan_dir, family):
    """The record that :func:`write_fix` writes for the plan, read back."""
    from openinterpretability.fix.record import write_fix

    path = write_fix(plan_dir, family, MODEL, plan_dir.parent / "wiki", sign=False)
    return FixRecord.model_validate_json(path.read_bytes())


def test_the_branch_and_the_pr_body_name_the_fix(tmp_path):
    record = _record(*_plan(tmp_path))
    assert fix_land.branch_name(record) == (
        f"fix/EleutherAI--pythia-70m-{record.id}-{record.stamp}"
    )
    body = fix_land.pr_body(record)
    assert body.splitlines()[1] == ""  # a blank line after the first
    assert "**Chosen:** `B-r1-mu1`. Generality 90.0% (floor 80%). Interference 0.0500." in body
    assert "**Knee:** `E`." in body
    assert (
        f"- **Patch:** `{record.chosen.patch_id[:12]}`. Its tensors are on this branch's "
        "evidence branch, and the deploy publishes them."
    ) in body.splitlines()
    assert "**Status:** `draft`." in body
    assert body.endswith("\n\nWritten by `open-interpretability fix record --land` (#13500).")


def test_the_pr_body_of_a_choice_with_no_patch_names_no_patch(tmp_path):
    record = _record(*_plan(tmp_path, draft=False))
    assert "**Patch:**" not in fix_land.pr_body(record)


def test_the_pr_body_of_a_plan_with_no_choice_says_so(tmp_path):
    record = _record(*_plan(tmp_path)).model_copy(update={"chosen": None})
    assert "**Chosen:** none. No setting reached the floor of 80%." in fix_land.pr_body(record)


def test_the_family_must_be_in_the_repository_and_the_same_on_main(tmp_path):
    repo_dir, worktree = tmp_path / "repo", tmp_path / "loop"
    for folder in (repo_dir, worktree):
        (folder / "docs").mkdir(parents=True)
    family = repo_dir / "docs" / "f.jsonl"
    family.write_text("a\n")
    outside = tmp_path / "f.jsonl"
    outside.write_text("a\n")
    with pytest.raises(ValueError, match="outside the repository"):
        fix_land.family_in(outside, repo_dir, worktree)
    with pytest.raises(ValueError, match="origin/main has another version of docs/f.jsonl"):
        fix_land.family_in(family, repo_dir, worktree)  # not on main
    (worktree / "docs" / "f.jsonl").write_text("b\n")
    with pytest.raises(ValueError, match="another version"):
        fix_land.family_in(family, repo_dir, worktree)
    (worktree / "docs" / "f.jsonl").write_text("a\n")
    assert str(fix_land.family_in(family, repo_dir, worktree)) == "docs/f.jsonl"


@pytest.mark.parametrize("units", [True, False])
def test_the_fix_lands_on_its_own_branch_with_its_tensors_pushed(repo, monkeypatch, units):  # noqa: F811
    plan_dir, family = _plan(repo.tmp)
    # Sealing the patch writes its unit summary only when the model's config is here (#15079).
    config = {"num_hidden_layers": 6, "num_attention_heads": 8, "hidden_size": 512,
              "intermediate_size": 2048}  # fmt: skip
    monkeypatch.setattr("openinterpretability.planning.planner_models.model_config",
                        lambda model, download=True: config if units else None)  # fmt: skip
    (repo.work / "docs").mkdir()
    (repo.work / "docs" / "family.jsonl").write_bytes(family.read_bytes())
    _git("add", "docs", cwd=repo.work)
    _git("commit", "-qm", "family", cwd=repo.work)
    _git("push", "-q", "origin", "HEAD:main", cwd=repo.work)
    ran = []
    monkeypatch.setattr(el, "openinterpretability", lambda args: ran.append(args))
    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.loop_worktree",
                        lambda: (repo.work, repo.work))  # fmt: skip
    url, merged = fix_land.land_fix(plan_dir, repo.work / "docs" / "family.jsonl", MODEL)
    assert (url, merged) == (URL, False)
    assert ran == [["check", "--base-ref", "origin/main"], ["evidence", "push"]]
    branch = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True,
                            check=True).stdout.strip()  # fmt: skip
    assert branch.startswith("fix/EleutherAI--pythia-70m-")
    files = subprocess.run(["git", "show", "--name-only", "--format=", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    assert any(f.startswith("wiki/fixes/EleutherAI--pythia-70m/") for f in files)
    assert any(f.startswith("wiki/patches/EleutherAI--pythia-70m/") for f in files)
    assert any(f.startswith("wiki/patch-units/EleutherAI--pythia-70m/") for f in files) is units
    record = json.loads(next((repo.work / "wiki/fixes").rglob("*.json")).read_text())
    assert record["problem"]["family"] == "docs/family.jsonl"  # the repository path
    gh = repo.gh_log.read_text()
    assert "pr create --title Fix: EleutherAI/pythia-70m" in gh
    assert "--body A fix of EleutherAI/pythia-70m" in gh


def _cli(args):
    return CliRunner().invoke(cli, ["fix", "record", *args])


def test_fix_record_lands_by_default(tmp_path, monkeypatch):
    plan_dir, family = _plan(tmp_path)
    seen = []
    monkeypatch.setattr(fix_land, "land_fix",
                        lambda *a: seen.append(a) or ("https://x/pull/9", True))  # fmt: skip
    out = _cli([str(plan_dir), "--family", str(family), "--model", MODEL])
    assert out.exit_code == 0, out.output
    assert seen == [(plan_dir, family, MODEL)]
    assert "fix PR: https://x/pull/9 (merged)" in out.output


@pytest.mark.parametrize("error", [ValueError("bad family"), el.LoopError("check failed")])
def test_a_fix_that_fails_to_land_fails_cleanly(tmp_path, monkeypatch, error):
    plan_dir, family = _plan(tmp_path)

    def fail(*args):
        raise error

    monkeypatch.setattr(fix_land, "land_fix", fail)
    out = _cli([str(plan_dir), "--family", str(family), "--model", MODEL])
    assert out.exit_code != 0 and str(error) in out.output


def test_landing_needs_a_plan_summary(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.setattr(fix_land, "land_fix", lambda *a: pytest.fail("landed"))
    out = _cli([str(tmp_path / "empty"), "--family", str(_plan(tmp_path)[1])])
    assert out.exit_code != 0 and "has no summary.json: run fix plan first" in out.output


def test_an_open_pr_says_open(tmp_path, monkeypatch):
    plan_dir, family = _plan(tmp_path)
    monkeypatch.setattr(fix_land, "land_fix", lambda *a: ("https://x/pull/8", False))
    out = _cli([str(plan_dir), "--family", str(family)])
    assert "fix PR: https://x/pull/8 (open)" in out.output


def test_the_pr_body_names_the_family_file():
    rec = SimpleNamespace(problem=SimpleNamespace(model_name="m", family="docs/f.jsonl"),
                          plan=SimpleNamespace(points=[], floor=0.8, knee=None), chosen=None,
                          status="draft")  # fmt: skip
    assert fix_land.pr_body(rec).startswith("A fix of m for the family in `docs/f.jsonl`.")
