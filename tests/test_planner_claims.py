"""What open PRs claim, read with `gh` (planner_claims.py)."""

import json
import subprocess

import pytest

from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops.rate_limits import GITHUB_UNAVAILABLE, is_network_error
from openinterpretability.planning import planner_claims

PR = {"title": "Audit L1/N2", "headRefName": "exp/1", "isCrossRepository": False}


def _runs(monkeypatch, *outcomes):
    """Make each `gh` run raise or return the next of ``outcomes``, and record the runs."""
    seen = []

    def run(args, **kwargs):
        seen.append(args)
        outcome = outcomes[len(seen) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return subprocess.CompletedProcess(args, 0, stdout=outcome)

    monkeypatch.setattr(planner_claims.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(planner_claims.subprocess, "run", run)
    return seen


def test_no_gh_means_no_claims(monkeypatch):
    monkeypatch.setattr(planner_claims.shutil, "which", lambda name: None)
    assert planner_claims.open_pr_claims() == []


def test_one_failed_gh_call_is_retried(monkeypatch):
    seen = _runs(monkeypatch, subprocess.TimeoutExpired("gh", 30), json.dumps([PR]))
    assert planner_claims.open_pr_claims() == ["Audit L1/N2 exp/1"]
    assert len(seen) == 2 and seen[0] == seen[1]


def test_two_failed_gh_calls_stop_the_draw_as_a_network_error(monkeypatch):
    failure = subprocess.CalledProcessError(1, "gh", stderr="\nHTTP 504: Gateway Timeout\n")
    seen = _runs(monkeypatch, OSError("first"), failure, "[]")
    with pytest.raises(ConnectionError) as caught:
        planner_claims.open_pr_claims()
    assert len(seen) == 2
    assert str(caught.value) == (
        f"{GITHUB_UNAVAILABLE}: could not list open pull requests (#12446): "
        "HTTP 504: Gateway Timeout"
    )
    assert caught.value.__cause__ is failure
    assert is_network_error(caught.value)


@pytest.mark.parametrize("stderr", [None, "  \n", b"HTTP 504"])
def test_a_failure_with_no_text_on_stderr_gives_its_own_text(monkeypatch, stderr):
    failure = subprocess.TimeoutExpired("gh", 30, stderr=stderr)
    _runs(monkeypatch, failure, failure)
    with pytest.raises(ConnectionError, match="#12446\\): Command 'gh' timed out after 30 sec"):
        planner_claims.open_pr_claims()


def test_unit_claims_raise_when_the_prs_cannot_be_read(monkeypatch):
    _runs(monkeypatch, OSError("a"), OSError("b"))
    monkeypatch.setattr(planner_claims, "branch_claims", lambda: ["claim/experiment/k"])
    with pytest.raises(ConnectionError):
        planner_claims.unit_claims()


def test_a_loop_whose_claims_fail_waits_and_counts_no_failure(tmp_path, monkeypatch, capsys):
    _runs(monkeypatch, OSError("a"), OSError("b"))
    drawn = []
    loop = el.Loop(el.Options("p", "r"), tmp_path, sleep=lambda s: None,
                   plan_next=lambda *a, **k: drawn.append(k),
                   claims=planner_claims.unit_claims)  # fmt: skip
    monkeypatch.setattr(el, "iteration", lambda options, plan_next, claims: el.draw(
        options, plan_next, claims))  # fmt: skip
    assert loop._one() is None
    assert drawn == [] and loop.failures == 0 and loop.backoffs == 1
    assert "No network; waiting 1 min" in capsys.readouterr().out
