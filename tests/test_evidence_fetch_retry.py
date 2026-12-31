"""A failed fetch of the evidence branches is tried again, and git's error shows (#14767)."""

import os
import subprocess

import pytest

from openinterpretability.scans import evidence_branch as eb


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A work tree whose ``origin`` is a path with no repository yet; return that path."""
    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--quiet", str(work)], check=True)
    monkeypatch.chdir(work)
    eb._git("remote", "add", "origin", str(remote))
    return remote


def _serve(remote):
    """Create the repository at ``remote``, with one evidence branch; return its commit."""
    subprocess.run(["git", "init", "--quiet", "--bare", str(remote)], check=True)
    who = {f"GIT_{role}_{key}": "t@example.com" for role in ("AUTHOR", "COMMITTER")
           for key in ("NAME", "EMAIL")}  # fmt: skip
    tree = eb._git("mktree", data=b"").decode().strip()
    commit = eb._git("commit-tree", tree, "-m", "x", env=who).decode().strip()
    eb._git("push", "--quiet", "origin", f"{commit}:refs/heads/evidence/experiment/a")
    return commit


def test_a_fetch_that_fails_once_is_tried_again_after_the_pause(clone, monkeypatch, capsys):
    commits, waits = [], []

    def sleep(seconds):
        waits.append(seconds)
        commits.append(_serve(clone))  # the remote works from the second try on

    monkeypatch.setattr(eb, "FETCH_PAUSE", 5.0)
    monkeypatch.setattr(eb.time, "sleep", sleep)
    eb.fetch_branches()
    assert waits == [5.0]
    fetched = eb._git("rev-parse", "refs/evidence/experiment/a").decode().strip()
    assert fetched == commits[0]
    out, err = capsys.readouterr()
    assert out == ""
    assert "returned non-zero exit status 128. fatal: " in err
    assert str(clone) in err  # git's own message names the remote
    assert err.endswith("\nTrying again in 5 s\n")


def test_a_fetch_that_always_fails_raises_the_last_error_after_three_tries(clone, monkeypatch):
    waits = []
    monkeypatch.setattr(eb.time, "sleep", waits.append)
    with pytest.raises(eb.GitError, match="fatal: ") as caught:
        eb.fetch_branches()
    assert len(waits) == eb.FETCH_TRIES - 1 == 2  # no wait after the last try
    assert caught.value.returncode == 128
    assert caught.value.cmd[:2] == ["git", "fetch"]


def test_every_try_gives_up_on_a_silent_server(monkeypatch):
    seen = []

    def run(cmd, **kwargs):
        seen.append(kwargs["env"])
        raise subprocess.CalledProcessError(128, cmd, b"", b"fatal: too slow")

    monkeypatch.setattr(eb.subprocess, "run", run)
    with pytest.raises(eb.GitError):
        eb.fetch_branches()
    limits = [(e.get("GIT_HTTP_LOW_SPEED_LIMIT"), e.get("GIT_HTTP_LOW_SPEED_TIME")) for e in seen]
    assert limits == [("1", "60")] * 3
    assert {e["PATH"] for e in seen} == {os.environ["PATH"]}


def test_a_git_error_keeps_the_output_and_survives_bytes_that_are_not_utf8(monkeypatch):
    def run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, b"partial", b"bad \xff byte\n")

    monkeypatch.setattr(eb.subprocess, "run", run)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        eb._git("status")
    assert (caught.value.stdout, caught.value.stderr) == (b"partial", b"bad \xff byte\n")
    assert str(caught.value) == (
        "Command '['git', 'status']' returned non-zero exit status 1. bad \ufffd byte"
    )
