"""The `open-interpretability loop` and `loop-bug` commands, with a fake git and gh."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
from click.testing import CliRunner

from openinterpretability import runner_cache
from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_loop
from openinterpretability.core.heavy_lock import ENABLE_ENV
from openinterpretability.loops import loop_bugs


class FakeGit:
    """Answers `git` like a clone at ``repo``, and keeps each call."""

    def __init__(self, repo: Path, fail: str | None = None):
        self.repo, self.fail, self.calls = repo, fail, []

    def __call__(self, args, **_):
        self.calls.append(tuple(args[1:]))
        if args[1] == self.fail:
            return SimpleNamespace(returncode=128, stdout="", stderr=" fatal: no remote \n")
        out = str(self.repo / ".git") if "rev-parse" in args else ""
        return SimpleNamespace(returncode=0, stdout=out + "\n", stderr="")


@pytest.fixture
def loop_env(tmp_path, monkeypatch):
    """A repo and its existing loop worktree, a stop file, and state the loop changes."""
    repo, worktree = tmp_path / "repo", tmp_path / "repo-loop"
    worktree.mkdir(parents=True)
    git = FakeGit(repo)
    monkeypatch.setattr(cli_loop.subprocess, "run", git)
    stop = tmp_path / "stop"
    stop.touch()  # the loop stops before its first draw
    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(stop))
    monkeypatch.setenv(ENABLE_ENV, "0")  # restored after the test
    monkeypatch.setattr(runner_cache, "_runners", None)
    monkeypatch.chdir(tmp_path)  # the loop moves into its worktree; this moves back after
    return SimpleNamespace(repo=repo, worktree=worktree, git=git, stop=stop)


def test_the_loop_runs_in_its_worktree_with_the_lock_and_the_runner_cache(loop_env, tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("text\n")
    args = ["loop", "--proposer", "a/m", "--reviewer", "a/m", "--worktree", str(loop_env.worktree),
            "--one-heavy-job", "--corpus", str(corpus)]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert "warning: a/m both proposes and reviews" in result.output
    assert f"Stopping: {loop_env.stop} exists." in result.output
    assert Path.cwd() == loop_env.worktree.resolve()
    assert os.environ[ENABLE_ENV] == "1" and runner_cache._runners == {}
    assert loop_env.git.calls[:2] == [
        ("rev-parse", "--path-format=absolute", "--git-common-dir"),
        ("-C", str(loop_env.worktree.resolve()), "rev-parse", "--absolute-git-dir"),
    ]
    assert [call[-1] for call in loop_env.git.calls[2:]] == [
        "HEAD:openinterpretability",
        "HEAD:pyproject.toml",
        "HEAD:uv.lock",
    ]


def test_run_loop_hands_the_caller_its_loop(loop_env, tmp_path):
    out = {}
    corpus = tmp_path / "c.txt"
    corpus.write_text("x")
    code = cli_loop.run_loop("a/p", "b/r", None, corpus=corpus, worktree=loop_env.worktree,
                             out=out, until_verified=True, max_turns=2)  # fmt: skip
    loop = out["loop"]
    assert code == 0 and loop.log_dir == loop_env.repo / "logs" / "loop"
    assert loop.options.corpus == str(corpus.resolve())
    assert (loop.options.proposer, loop.options.reviewer) == ("a/p", "b/r")
    assert os.environ[ENABLE_ENV] == "0"  # only --one-heavy-job turns the lock on


def test_the_loop_reads_its_worktrees_stop_marker_and_a_local_loop_has_none(loop_env):
    # #13536: `scripts/experiment-loop.sh --stop` touches <git dir>/loop-stop for --ask loops.
    out = {}
    assert cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree, out=out) == 0
    assert out["loop"].stop_marker == loop_env.repo / ".git" / "loop-stop"
    calls = len(loop_env.git.calls)
    assert cli_loop.run_loop("a/p", "b/r", None, local=True, out=out) == 0
    assert out["loop"].stop_marker is None and len(loop_env.git.calls) == calls


def test_a_missing_worktree_is_added_at_origin_main_beside_the_repo(loop_env):
    # The default is <repo>-loop beside the repo. It exists, so git adds nothing.
    assert cli_loop.loop_worktree() == (loop_env.repo, loop_env.worktree.resolve())
    assert len(loop_env.git.calls) == 1
    loop_env.git.calls.clear()
    missing = loop_env.repo.parent / "elsewhere"
    assert cli_loop.loop_worktree(missing) == (loop_env.repo, missing.resolve())
    assert loop_env.git.calls[1:] == [
        ("fetch", "--quiet", "origin", "main"),
        ("worktree", "add", "-f", "--detach", str(missing.resolve()), "origin/main"),
    ]


def test_a_deleted_but_registered_worktree_is_added_again(tmp_path, monkeypatch):
    # #5965: git still lists a worktree whose folder was deleted, and refuses a plain add.
    import shutil
    import subprocess

    def git(*args, cwd):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    origin, repo = tmp_path / "origin.git", tmp_path / "repo"
    git("init", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    git("clone", str(origin), str(repo), cwd=tmp_path)
    for key, value in (("user.name", "t"), ("user.email", "t@example.com")):
        git("config", key, value, cwd=repo)
    git("commit", "--allow-empty", "-m", "init", cwd=repo)
    git("push", "origin", "HEAD:main", cwd=repo)
    loop = tmp_path / "repo-loop"
    git("worktree", "add", "--detach", str(loop), "origin/main", cwd=repo)
    shutil.rmtree(loop)  # deleted, but still registered
    monkeypatch.chdir(repo)
    key = tmp_path / "signing_key"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "test", "-f", str(key)], check=True
    )
    monkeypatch.setenv("OPENINTERPRETABILITY_SIGNING_KEY", str(key))
    monkeypatch.delenv("OPENINTERPRETABILITY_AUTO_SIGN", raising=False)
    assert cli_loop.loop_worktree() == (repo.resolve(), loop.resolve())
    assert (loop / ".git").exists()
    out = subprocess.run(
        ["git", "-C", str(loop), "config", "--get", "commit.gpgsign"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "true"
    assert (
        subprocess.run(
            ["git", "-C", str(repo), "config", "--get", "commit.gpgsign"],
            capture_output=True,
            text=True,
        ).returncode
        != 0
    )


def test_a_failed_git_command_stops_with_its_error(monkeypatch, tmp_path):
    monkeypatch.setattr(cli_loop.subprocess, "run", FakeGit(tmp_path, fail="rev-parse"))
    with pytest.raises(click.ClickException, match="git rev-parse failed: fatal: no remote$"):
        cli_loop.loop_worktree()


def test_an_unknown_provider_is_a_usage_error():
    result = CliRunner().invoke(cli, ["loop", "--provider", "no-such-provider"])
    assert result.exit_code == 2
    assert "unknown provider 'no-such-provider'" in result.output


def test_loop_bug_reports_a_gh_failure(monkeypatch):
    def gh(*_, **__):
        raise subprocess.CalledProcessError(1, ["gh"], stderr="  HTTP 401: Bad credentials \n")

    monkeypatch.setattr(loop_bugs.subprocess, "run", gh)
    result = CliRunner().invoke(
        cli, ["loop-bug", "--title", "t", "--command", "uv run x"], input="Traceback: boom"
    )
    assert result.exit_code == 1
    assert "gh failed: HTTP 401: Bad credentials" in result.output


def test_loop_forwards_judge_model_and_refuses_external_judge(loop_env):
    out = {}
    code = cli_loop.run_loop(
        "a/p", "b/r", None, worktree=loop_env.worktree, out=out, judge="typesafe/jev-latest"
    )
    assert code == 0 and out["loop"].options.judge == "typesafe/jev-latest"

    seen = {}

    def fake_run_loop(*args, **kwargs):
        seen.update(kwargs)
        return 0

    original = cli_loop.run_loop
    cli_loop.run_loop = fake_run_loop
    try:
        res = CliRunner().invoke(
            cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r", "--judge-model", "typesafe/jev"]
        )
        assert res.exit_code == 0, res.output
        assert seen["judge"] == "typesafe/jev"

        seen.clear()
        plain = CliRunner().invoke(cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r"])
        assert plain.exit_code == 0, plain.output
        assert "judge" not in seen
    finally:
        cli_loop.run_loop = original

    bad = CliRunner().invoke(
        cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r", "--judge-model", "external/x"]
    )
    assert bad.exit_code == 2 and "external/x" in bad.output


def test_loop_parallel_options_and_shared_draws(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from openinterpretability.explain.running import explain_slots
    from openinterpretability.loops.experiment_loop import Finished

    for extra in (["--worktree", str(tmp_path)], ["--batch", "2"], ["--resume", str(tmp_path)]):
        res = CliRunner().invoke(cli, ["loop", "--parallel", "2", *extra])
        assert res.exit_code == 2 and "--parallel can't go with" in res.output

    calls = []
    monkeypatch.setattr(
        explain_slots,
        "run_slots",
        lambda n, argv, prefix="explain-run": calls.append((n, prefix)) or 3,
    )
    res = CliRunner().invoke(cli, ["loop", "--parallel", "--proposer", "a/p", "--reviewer", "b/r"])
    assert res.exit_code == 3 and calls == [(explain_slots.DEFAULT_PARALLEL, "loop-run")]

    # Inside a slot: uses slot_worktree(), wraps plan_next with _shared_draws, and clears max.
    seen = {}
    monkeypatch.setenv(explain_slots.RUN_DIR_ENV, str(tmp_path / "run"))
    monkeypatch.setenv(explain_slots.SLOT_ENV, "2")
    monkeypatch.setattr(explain_slots, "slot_worktree", lambda: tmp_path / "wt-2")
    monkeypatch.setattr(
        cli_loop,
        "run_loop",
        lambda p, r, pn, mx, eps, corp, wt, *rest, **kw: (
            seen.update(plan_next=pn, max_exp=mx, wt=wt) or 0
        ),
    )
    res = CliRunner().invoke(cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r", "--max", "2"])
    assert res.exit_code == 0 and seen["max_exp"] == 0 and seen["wt"] == tmp_path / "wt-2"

    # _shared_draws forwards **kwargs, passes other slots' holds in claims, and enforces limit.
    shared = explain_slots.SharedDraws(tmp_path / "shared", pid=os.getpid())
    with shared.locked() as state:
        state["holds"]["other/slug"] = os.getppid()
    captured = []
    expected_plan = SimpleNamespace(
        choice=SimpleNamespace(slug="m/L0/N1", kind="explore", audit="")
    )

    def fake_plan(wiki_dir, *, epsilon=0.7, claims=(), **kwargs):
        captured.append((wiki_dir, epsilon, claims, kwargs))
        return expected_plan

    wrapped = cli_loop._shared_draws(fake_plan, shared, limit=1)
    assert wrapped(tmp_path, claims=("c1",), lock="lk") is expected_plan
    assert captured == [(tmp_path, 0.7, ("c1", "other/slug"), {"lock": "lk"})]
    with shared.locked() as state:
        assert state["holds"][expected_plan.choice.slug] == os.getpid()
    with pytest.raises(Finished, match="ran 1 experiments"):
        wrapped(tmp_path)
    with shared.locked() as state:
        assert state["holds"] == {"other/slug": os.getppid()}

    # Unlimited (limit=0) keeps drawing past 1, forwards explicit epsilon, and handles slug=None.
    unlimited = cli_loop._shared_draws(fake_plan, shared, limit=0)
    assert unlimited(tmp_path, epsilon=0.3) is expected_plan
    assert captured[-1] == (tmp_path, 0.3, ("other/slug",), {})
    no_slug = SimpleNamespace(choice=SimpleNamespace(slug=None, kind="explore", audit=""))
    cli_loop._shared_draws(lambda *a, **k: no_slug, shared, limit=0)(tmp_path)
    with shared.locked() as state:
        assert state["holds"][""] == os.getpid()


def test_loop_worktree_locks_common_dir(loop_env, monkeypatch):
    import fcntl

    from openinterpretability.checking import signing

    locked = []
    signed = []
    checked = []
    real_flock = fcntl.flock
    real_exists = Path.exists

    def record_flock(fd, op):
        locked.append(op)
        return real_flock(fd, op)

    def record_exists(self):
        checked.append(self.name)
        return real_exists(self)

    monkeypatch.setattr(fcntl, "flock", record_flock)
    monkeypatch.setattr(Path, "exists", record_exists)
    monkeypatch.setattr(signing, "configure_git_signing", lambda wt: signed.append(wt))
    (loop_env.worktree / ".git").write_text("gitdir: ..\n")
    cli_loop.loop_worktree(loop_env.worktree)
    cli_loop.loop_worktree(loop_env.worktree)  # common already exists: exercises exist_ok=True
    common = loop_env.repo / ".git"
    assert locked == [fcntl.LOCK_EX, fcntl.LOCK_EX]
    assert signed == [loop_env.worktree.resolve(), loop_env.worktree.resolve()]
    assert ".git" in checked
    assert any(p.name == "oi-worktree.lock" for p in common.iterdir())


def test_run_loop_restarts_after_the_batch_flush(loop_env, monkeypatch):
    from openinterpretability.loops import loop_restart
    from openinterpretability.loops.experiment_loop import Loop

    order = []

    class Batch:
        def flush(self, pending):
            order.append("flush")

    def run(self):
        order.append(("start", self.done, self.watch.versions))
        self.watch.restart = True
        return 0

    monkeypatch.setenv(loop_restart.DONE_ENV, "2")
    monkeypatch.setattr(loop_restart, "installed", lambda: frozenset({("x", "1")}))
    monkeypatch.setattr(loop_restart, "reexec", lambda done: order.append(("reexec", done)))
    monkeypatch.setattr(Loop, "run", run)
    code = cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree, batch=Batch(),
                             restart=True)  # fmt: skip
    assert code == 0
    assert order == [("start", 2, frozenset({("x", "1")})), "flush", ("reexec", 2)]


def test_run_loop_checks_no_packages_unless_asked(loop_env, monkeypatch):
    from openinterpretability.loops import loop_restart

    monkeypatch.setattr(loop_restart, "installed", lambda: pytest.fail("no check"))
    out = {}
    assert cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree, out=out) == 0
    assert not hasattr(out["loop"], "watch")


def test_the_loop_command_asks_for_the_restart_check(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli_loop, "run_loop", lambda *a, **k: seen.update(k) or 0)
    res = CliRunner().invoke(cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r"])
    assert res.exit_code == 0, res.output
    assert seen["restart"] is True


def test_one_heavy_job_keeps_the_memory_cap_when_it_is_set(loop_env, monkeypatch):
    monkeypatch.setenv(ENABLE_ENV, "memory")  # as scripts/experiment-loop.sh --memory-cap sets it
    args = ["loop", "--proposer", "a/m", "--reviewer", "b/m", "--worktree", str(loop_env.worktree),
            "--one-heavy-job"]  # fmt: skip
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert os.environ[ENABLE_ENV] == "memory"


def test_a_second_loop_in_the_same_worktree_stops_before_it_starts(loop_env, tmp_path):
    # #14996: two loops in one worktree committed onto each other's branches.
    held = cli_loop.hold_worktree(loop_env.repo, loop_env.worktree)
    with pytest.raises(click.ClickException, match="another loop runs in .*--worktree"):
        cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree)
    other = tmp_path / "repo-explain"
    other.mkdir()
    assert cli_loop.run_loop("a/p", "b/r", None, worktree=other) == 0  # another worktree runs
    held.close()
    assert cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree) == 0  # released
    assert cli_loop.run_loop("a/p", "b/r", None, worktree=loop_env.worktree) == 0  # and again
