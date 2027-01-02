"""A fetch that loses a ref's lock to another worktree is tried again (#7533)."""

from types import SimpleNamespace

import click
import pytest

from openinterpretability.loops import git_fetch
from openinterpretability.loops.git_fetch import TRIES, fetch_main

LOCK = (
    "error: cannot lock ref 'refs/remotes/origin/main': is at d4f1e3d but expected b4ffcd6\n"
    " ! d4f1e3d..b4ffcd6  main -> origin/main  (unable to update local ref)"
)


def _git(*answers):
    """A stand-in for ``subprocess.run`` that gives ``answers`` in turn and records calls."""
    calls, queue = [], list(answers)

    def run(args, **kwargs):
        calls.append((args, kwargs))
        code, stderr = queue.pop(0)
        return SimpleNamespace(returncode=code, stderr=stderr)

    return run, calls


def test_a_fetch_that_loses_the_lock_once_is_tried_again():
    run, calls = _git((1, LOCK), (0, ""))
    waits = []
    assert fetch_main(run=run, wait=waits.append) == ""
    assert waits == [git_fetch.WAIT_SECONDS] and len(calls) == 2
    args, kwargs = calls[0]
    assert args == ["git", "fetch", "--quiet", "origin", "main"]
    assert kwargs == {"capture_output": True, "text": True, "check": False}


def test_a_fetch_that_always_loses_the_lock_gives_up_after_its_tries():
    run, calls = _git(*[(1, LOCK)] * TRIES)
    waits = []
    assert fetch_main(run=run, wait=waits.append) == LOCK.strip()
    assert len(calls) == TRIES == 5 and waits == [1.0, 2.0, 3.0, 4.0]
    assert all(call == calls[0] for call in calls)  # the last try is the same fetch
    assert calls[0] == (["git", "fetch", "--quiet", "origin", "main"],
                        {"capture_output": True, "text": True, "check": False})  # fmt: skip


@pytest.mark.parametrize(
    ("stderr", "error"),
    [("fatal: unable to access the remote", "fatal: unable to access the remote"),
     ("", "git fetch exited 128")],
)  # fmt: skip
def test_another_failure_is_not_tried_again(stderr, error):
    run, calls = _git((128, stderr))
    assert fetch_main(run=run, wait=lambda s: pytest.fail("waited")) == error
    assert len(calls) == 1


def test_the_default_runner_and_wait_are_looked_up_at_the_call(monkeypatch):
    run, calls = _git((1, LOCK), (0, ""))
    waits = []
    monkeypatch.setattr(git_fetch.subprocess, "run", run)
    monkeypatch.setattr(git_fetch.time, "sleep", waits.append)
    assert fetch_main() == "" and len(calls) == 2 and waits == [1.0]


def test_the_loop_and_its_worktree_raise_with_gits_error(monkeypatch, tmp_path):
    from openinterpretability.cli.runs import cli_loop
    from openinterpretability.loops import experiment_loop

    monkeypatch.setattr(git_fetch, "fetch_main", lambda: "fatal: no remote\nmiddle\nlast line")
    monkeypatch.setattr(experiment_loop, "sh", lambda *a, **kw: pytest.fail(f"ran sh({a!r})"))
    with pytest.raises(experiment_loop.LoopError, match="`git fetch origin` failed: last line$"):
        experiment_loop.reset()
    monkeypatch.setattr(cli_loop, "_git", lambda *args: str(tmp_path / ".git"))
    with pytest.raises(click.ClickException, match="git fetch failed: last line$"):
        cli_loop.loop_worktree(tmp_path / "missing")
    monkeypatch.setattr(git_fetch, "fetch_main", lambda: "")
    git_fetch.fetch_main_or_raise(RuntimeError, "fetch")  # a fetch that works raises nothing
