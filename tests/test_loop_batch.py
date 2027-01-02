"""Batch mode of the loop: many experiments, one PR (#8213)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.cli.runs import cli_loop
from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import loop_batch
from openinterpretability.loops.loop_batch import Batch, Entry
from openinterpretability.loops.loop_pending import PendingRecords
from openinterpretability.planning import planner_claims


@pytest.fixture
def calls(monkeypatch):
    """Record every git, gh and open-interpretability call of the loop, and run none."""
    seen: list = []

    def fake_sh(args, check=True, timeout=None):
        seen.append(("sh", list(args), check))
        if args[:2] == ["git", "for-each-ref"]:
            return "claim/experiment/old batch/old"
        if args[:3] == ["git", "rev-parse", "--abbrev-ref"]:
            return "claim/experiment/m-L1-N2"
        return ""

    monkeypatch.setattr(el, "sh", fake_sh)
    monkeypatch.setattr(el, "openinterpretability", lambda args: seen.append(("oi", list(args))))
    monkeypatch.setattr(el, "reset", lambda: seen.append(("reset",)))
    monkeypatch.setattr(el, "pr_url", lambda: "https://pr/9")
    monkeypatch.setattr(el, "land", lambda url: seen.append(("land", url)) or False)
    monkeypatch.setattr(el, "say", lambda text: seen.append(("say", text)))
    return seen


def test_drop_local_branches_deletes_each_claim_and_batch_branch(calls):
    loop_batch.drop_local_branches()
    assert calls == [
        ("sh", ["git", "for-each-ref", "--format=%(refname:short)",
                "refs/heads/claim/experiment/", "refs/heads/batch/"], True),
        ("sh", ["git", "branch", "-D", "claim/experiment/old"], False),
        ("sh", ["git", "branch", "-D", "batch/old"], False),
    ]  # fmt: skip


def test_commit_records_commits_and_pushes_without_wiki_or_check(calls, monkeypatch):
    monkeypatch.setattr(el, "verdict_of", lambda kind, key: ("VERIFIED", f"{kind} {key}"))
    assert loop_batch.commit_records("Audit", "m-L1-N2") == "VERIFIED"
    assert calls == [
        ("sh", ["git", "add", "wiki"], True),
        ("sh", ["git", "commit", "--quiet", "-m", "Audit m-L1-N2"], True),
        ("sh", ["git", "push", "--quiet"], True),
    ]


def test_body_names_one_experiment_in_the_singular():
    batch = Batch(2, entries=[Entry("b", "m/L1/N2", "VERIFIED", ())])
    assert batch.body().splitlines()[0] == (
        "A batch of 1 experiment from `open-interpretability loop --batch` (#8213)."
    )


def test_commit_records_pushes_the_evidence_before_the_branch_when_asked(calls, monkeypatch):
    monkeypatch.setattr(el, "verdict_of", lambda kind, key: ("VERIFIED", f"{kind} {key}"))
    assert loop_batch.commit_records("Audit", "m-L1-N2", evidence=True) == "VERIFIED"
    assert calls[-2:] == [("oi", ["evidence", "push"]), ("sh", ["git", "push", "--quiet"], True)]


def test_flush_of_an_empty_batch_does_nothing(calls):
    assert Batch(2).flush(PendingRecords()) == ""
    assert calls == []


def _batch(tmp_path, monkeypatch) -> tuple[Batch, PendingRecords]:
    monkeypatch.chdir(tmp_path)
    pending = PendingRecords({"wiki/a/r1.json": b"1", "wiki/r2.json": b"2", "wiki/x.json": b"x"})
    batch = Batch(2, clock=lambda: 3.0)
    batch.add(Entry("claim/experiment/m-L1-N2", "m/L1/N2", "VERIFIED", ("wiki/a/r1.json",)))
    batch.add(Entry("claim/experiment/m-L3-N4", "m/L3/N4", "FALSIFIED", ("wiki/r2.json",)))
    return batch, pending


def test_flush_writes_the_records_checks_once_opens_one_pr_and_frees_the_claims(
    calls, tmp_path, monkeypatch
):
    batch, pending = _batch(tmp_path, monkeypatch)
    assert batch.flush(pending) == "https://pr/9"
    # Only the batch's own files are written: wiki/x.json belongs to no entry.
    assert Path("wiki/a/r1.json").read_bytes() == b"1"
    assert Path("wiki/r2.json").read_bytes() == b"2"
    assert not Path("wiki/x.json").exists()
    body = (
        "A batch of 2 experiments from `open-interpretability loop --batch` (#8213).\n\n"
        "- m-L1-N2: VERIFIED\n- m-L3-N4: FALSIFIED"
    )
    switch = calls[4]
    assert switch[1][:3] == ["git", "switch", "-c"] and switch[1][3].startswith("batch/")
    assert calls[:4] == [
        ("reset",),
        ("sh", ["git", "for-each-ref", "--format=%(refname:short)",
                "refs/heads/claim/experiment/", "refs/heads/batch/"], True),
        ("sh", ["git", "branch", "-D", "claim/experiment/old"], False),
        ("sh", ["git", "branch", "-D", "batch/old"], False),
    ]  # fmt: skip
    title = "experiments: a batch of 2"
    assert calls[5:] == [
        ("oi", ["wiki"]),
        ("oi", ["check", "--base-ref", "origin/main"]),
        ("sh", ["git", "add", "wiki"], True),
        ("sh", ["git", "commit", "--quiet", "-m", title], True),
        ("oi", ["evidence", "push"]),  # before the push, so CI finds the blobs
        ("sh", ["git", "push", "--quiet", "-u", "origin", "HEAD"], True),
        ("sh", ["gh", "pr", "create", "--title", title, "--body", body], True),
        ("say", "opened the batch: https://pr/9"),
        ("sh", ["git", "push", "--quiet", "origin", "--delete", "claim/experiment/m-L1-N2"], False),
        ("sh", ["git", "push", "--quiet", "origin", "--delete", "claim/experiment/m-L3-N4"], False),
        ("land", "https://pr/9"),
    ]
    assert batch.entries == [] and batch.started is None


def test_flush_opens_a_draft_with_the_failure_when_check_fails(calls, tmp_path, monkeypatch):
    batch, pending = _batch(tmp_path, monkeypatch)

    def failing(args):
        calls.append(("oi", list(args)))
        if args[0] == "check":
            raise el.LoopError("a record is malformed")

    monkeypatch.setattr(el, "openinterpretability", failing)
    assert batch.flush(pending) == "https://pr/9"
    create = next(c for c in calls if c[0] == "sh" and c[1][:3] == ["gh", "pr", "create"])
    assert create[1][-1] == "--draft"
    assert create[1][-2].endswith("\n\n`check` failed: a record is malformed")
    deleted = [c[1][-1] for c in calls if c[0] == "sh" and "--delete" in c[1]]
    assert deleted == ["claim/experiment/m-L1-N2", "claim/experiment/m-L3-N4"]
    assert not any(c[0] == "land" for c in calls)  # a maintainer takes a draft
    assert batch.entries == []


def _options(batch: Batch) -> el.Options:
    return el.Options("p", "r", batch=batch)


def _plan(slug_ok: bool = True):
    choice = SimpleNamespace(kind="explore", model="m")
    return SimpleNamespace(choice=choice, seed=1), ("m/L1/N2" if slug_ok else None)


def _iteration_fakes(monkeypatch, calls, slug_ok=True, fail=False):
    plan, slug = _plan(slug_ok)
    monkeypatch.setattr(el, "draw", lambda options, plan_next, claims: plan)
    monkeypatch.setattr(el, "draw_slug", lambda choice: slug)
    claim = SimpleNamespace(commands=["git switch -c experiment/m-L1-N2", "gh pr create --draft"])
    monkeypatch.setattr(
        el,
        "steps",
        lambda *a, **kw: calls.append(("steps", a[1:], kw)) or [claim, "work", "post"],
    )
    monkeypatch.setattr(el, "run_command", lambda command: calls.append(("cmd", command)))

    def run_steps(work):
        calls.append(("work", work))
        if fail:
            raise el.LoopError("the audit failed")

    monkeypatch.setattr(el, "run_steps", run_steps)
    monkeypatch.setattr(loop_batch, "commit_records", lambda kind, key: "VERIFIED")
    monkeypatch.setattr(el, "delete_branch", lambda: calls.append(("delete",)))
    monkeypatch.setattr(PendingRecords, "keep", lambda self: ["wiki/r.json"])


def test_batch_iteration_claims_with_a_branch_and_waits_for_the_batch(calls, monkeypatch):
    _iteration_fakes(monkeypatch, calls)
    batch = Batch(2)
    result = loop_batch.batch_iteration(_options(batch), None, None)
    assert (result.slug, result.verdict, result.url, result.merged) == (
        "m/L1/N2", "VERIFIED", "claim/experiment/m-L1-N2", False,
    )  # fmt: skip
    assert ("steps", ("corpus.jsonl", "p", "r"), {"weekly_corpus": True}) in calls
    assert ("cmd", "git switch -c claim/experiment/m-L1-N2") in calls
    assert not any(c[0] == "cmd" and "gh pr create" in c[1] for c in calls)
    assert batch.entries == [Entry("claim/experiment/m-L1-N2", "m/L1/N2", "VERIFIED",
                                   ("wiki/r.json",))]  # fmt: skip


def test_batch_iteration_flushes_when_the_batch_is_due(calls, monkeypatch):
    _iteration_fakes(monkeypatch, calls)
    batch = Batch(1)
    monkeypatch.setattr(Batch, "flush", lambda self, pending: "https://pr/5")
    options = el.Options("p", "r", corpus="/c.jsonl", batch=batch, judge="typesafe/jev-latest")
    result = loop_batch.batch_iteration(options, None, None)
    assert result.url == "https://pr/5"
    expected = {"weekly_corpus": False, "judge": "typesafe/jev-latest"}
    assert ("steps", ("/c.jsonl", "p", "r"), expected) in calls


def test_batch_iteration_deletes_the_claim_when_the_work_fails(calls, monkeypatch):
    _iteration_fakes(monkeypatch, calls, fail=True)
    batch = Batch(2)
    with pytest.raises(el.LoopError, match="the audit failed"):
        loop_batch.batch_iteration(_options(batch), None, None)
    assert calls[-1] == ("delete",)
    assert batch.entries == []


def test_batch_iteration_refuses_a_draw_with_no_unit(calls, monkeypatch):
    _iteration_fakes(monkeypatch, calls, slug_ok=False)
    with pytest.raises(el.LoopError, match="the unit of a explore draw on m is unknown"):
        loop_batch.batch_iteration(_options(Batch(2)), None, None)


def test_the_loop_runs_a_batch_iteration_when_it_has_a_batch():
    assert el._variant(_options(Batch(2))) is loop_batch.batch_iteration
    assert el._variant(el.Options("p", "r")) is None


def test_branch_claims_reads_the_claim_branches_on_origin(monkeypatch):
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append((cmd, kwargs))
        return SimpleNamespace(
            stdout="abc\trefs/heads/claim/experiment/m-L1-N2\n\nnot a ref\n"
            "def\trefs/heads/claim/experiment/x/refs/heads/y\n"
        )

    monkeypatch.setattr(planner_claims.subprocess, "run", fake_run)
    names = ["claim/experiment/m-L1-N2", "claim/experiment/x/refs/heads/y"]
    assert planner_claims.branch_claims() == names  # a name may hold "refs/heads/" itself
    kwargs = {"check": True, "capture_output": True, "text": True, "timeout": 30}
    assert seen == [(["git", "ls-remote", "origin", "refs/heads/claim/experiment/*"], kwargs)]
    assert planner_claims.claimed("m-L1-N2", planner_claims.branch_claims())


@pytest.mark.parametrize("error", [subprocess.SubprocessError("boom"), OSError("no git")])
def test_branch_claims_is_empty_when_git_fails(monkeypatch, error):
    def fail(*_a, **_k):
        raise error

    monkeypatch.setattr(planner_claims.subprocess, "run", fail)
    assert planner_claims.branch_claims() == []


def test_unit_claims_gives_the_prs_then_the_branches(monkeypatch):
    monkeypatch.setattr(planner_claims, "open_pr_claims", lambda: ["pr"])
    monkeypatch.setattr(planner_claims, "branch_claims", lambda: ["branch"])
    assert planner_claims.unit_claims() == ["pr", "branch"]


def test_run_loop_flushes_the_last_batch_however_the_loop_ends(monkeypatch, tmp_path):
    flushed = []

    class FakeLoop:
        def __init__(self, options, *args):
            self.options = options

        def run(self):
            raise KeyboardInterrupt

    monkeypatch.setattr(cli_loop, "loop_worktree", lambda path=None: (tmp_path, tmp_path))
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    monkeypatch.setattr(el, "Loop", FakeLoop)
    monkeypatch.chdir(tmp_path)
    batch = Batch(3)
    monkeypatch.setattr(Batch, "flush", lambda self, pending: flushed.append(pending))
    with pytest.raises(KeyboardInterrupt):
        cli_loop.run_loop("p", "r", None, batch=batch)
    assert len(flushed) == 1 and isinstance(flushed[0], PendingRecords)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [([], None), (["--batch", "20", "--batch-minutes", "30"], (20, 30.0))],
)
def test_loop_command_builds_a_batch_only_when_asked(monkeypatch, argv, expected):
    seen = []

    def fake_run_loop(*args, **kwargs):
        seen.append(kwargs["batch"])
        return 0

    monkeypatch.setattr(cli_loop, "run_loop", fake_run_loop)
    result = CliRunner().invoke(
        cli_loop.loop_command, ["--proposer", "p", "--reviewer", "r", *argv]
    )
    assert result.exit_code == 0, result.output
    batch = seen[0]
    if expected is None:
        assert batch is None
    else:
        assert (batch.size, batch.minutes) == expected
