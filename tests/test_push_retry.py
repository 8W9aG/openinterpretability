"""A git push that GitHub fails for a reason of its own is tried again (push_retry.py, #10324)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import loop_commands
from openinterpretability.loops import push_retry as pr

PUSH = ["git", "push", "--quiet"]
REJECTED = " ! [remote rejected] experiment/x -> experiment/x (failed)\nerror: failed to push"


def _done(code, err=""):
    return SimpleNamespace(returncode=code, stdout="", stderr=err)


def _runs(*answers):
    answers, calls = list(answers), []

    def once():
        calls.append(1)
        return answers.pop(0)

    return once, calls


@pytest.mark.parametrize(
    "err",
    [REJECTED, "remote: Internal Server Error", "The requested URL returned error: 502",
     "fatal: the remote end hung up unexpectedly", "Connection reset by peer", "early EOF",
     "send-pack: unexpected disconnect while reading sideband packet"],
)  # fmt: skip
def test_a_transient_failure_is_tried_again_until_it_works(err):
    once, calls = _runs(_done(1, err), _done(0))
    waits = []
    assert pr.retried(PUSH, once, waits.append).returncode == 0
    assert len(calls) == 2 and waits == [10.0]


def test_a_push_that_keeps_failing_returns_the_last_failure():
    once, calls = _runs(*[_done(1, REJECTED)] * pr.TRIES)
    waits = []
    assert pr.retried(PUSH, once, waits.append).stderr == REJECTED
    assert len(calls) == pr.TRIES and waits == [10.0, 20.0]


@pytest.mark.parametrize(
    "err",
    [" ! [rejected] main -> main (fetch first)", " ! [rejected] a -> a (non-fast-forward)",
     " ! [remote rejected] a -> a (pre-receive hook declined)", "Permission denied (publickey)"],
)  # fmt: skip
def test_any_other_push_failure_returns_at_once(err):
    once, calls = _runs(_done(1, err))
    assert pr.retried(PUSH, once, lambda s: pytest.fail("waited")).stderr == err
    assert len(calls) == 1


def test_a_failure_named_on_stdout_counts_too():
    done = SimpleNamespace(returncode=1, stdout=REJECTED, stderr="")
    assert pr.transient(PUSH, done)


def test_only_a_push_is_tried_again():
    once, calls = _runs(_done(1, REJECTED))
    assert pr.retried(["git", "fetch"], once, lambda s: pytest.fail("waited")).returncode == 1
    assert len(calls) == 1
    assert not pr.transient(PUSH, _done(0, REJECTED))  # a push that worked


def test_the_loops_shell_tries_a_failed_push_again(monkeypatch, capsys):
    answers = [_done(1, REJECTED), _done(0)]
    monkeypatch.setattr(loop_commands.subprocess, "run", lambda *a, **k: answers.pop(0))
    waits = []
    monkeypatch.setattr(pr.time, "sleep", waits.append)
    assert el.sh(PUSH) == ""
    assert (
        waits == [10.0]
        and "GitHub failed the push; trying again in 10 s" in capsys.readouterr().out
    )
