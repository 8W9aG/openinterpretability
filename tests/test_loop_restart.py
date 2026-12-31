"""The loop starts its command again when the installed packages change under it (#13535)."""

import contextlib
import os
import sys
from types import SimpleNamespace

import pytest

from openinterpretability.loops import experiment_loop as el
from openinterpretability.loops import loop_restart

OLD = frozenset({("transformers", "5.23.0"), ("torch", "2.9.0")})
NEW = frozenset({("transformers", "5.27.1"), ("torch", "2.9.0")})


def test_installed_lists_this_environment():
    pairs = dict(loop_restart.installed())
    assert pairs["pytest"] == pytest.__version__
    assert all(name == name.lower() for name in pairs)


def test_installed_skips_a_distribution_with_no_name(monkeypatch):
    class Dist:
        def __init__(self, name, version):
            self.metadata, self.version = {"Name": name}, version

    dists = [Dist("Torch", "2.9.0"), Dist(None, "1.0")]
    monkeypatch.setattr(loop_restart.metadata, "distributions", lambda: dists)
    assert loop_restart.installed() == frozenset({("torch", "2.9.0")})


def test_changed_names_each_package_once():
    added = NEW | {("accelerate", "1.0")}
    assert loop_restart.changed(OLD, added) == ["accelerate", "transformers"]
    assert loop_restart.changed(OLD, OLD) == []


def test_done_before_reads_and_clears_the_count(monkeypatch):
    monkeypatch.setenv(loop_restart.DONE_ENV, "4")
    assert loop_restart.done_before() == 4
    assert loop_restart.DONE_ENV not in os.environ
    assert loop_restart.done_before() == 0
    monkeypatch.setenv(loop_restart.DONE_ENV, "")
    assert loop_restart.done_before() == 0


def test_reexec_runs_the_same_command_with_the_count(tmp_path, monkeypatch):
    seen = []
    monkeypatch.chdir(tmp_path)  # reexec prefers a .venv in the current folder
    monkeypatch.delenv(loop_restart.DONE_ENV, raising=False)
    monkeypatch.setattr(sys, "orig_argv", ["python3", "-m", "openinterpretability", "loop"])
    monkeypatch.setattr(loop_restart.os, "execv", lambda exe, argv: seen.append((exe, argv)))
    loop_restart.reexec(3)
    assert seen == [(sys.executable, [sys.executable, "-m", "openinterpretability", "loop"])]
    assert os.environ.pop(loop_restart.DONE_ENV) == "3"


def test_restart_if_due_reexecs_only_a_loop_that_must_start_again(monkeypatch):
    from types import SimpleNamespace

    seen = []
    monkeypatch.setattr(loop_restart, "reexec", seen.append)
    loop_restart.restart_if_due(SimpleNamespace(watch=None, done=1))
    loop_restart.restart_if_due(SimpleNamespace(done=4))  # a stand-in loop with no watch
    loop_restart.restart_if_due(SimpleNamespace(watch=loop_restart.Watch(OLD), done=2))
    loop_restart.restart_if_due(SimpleNamespace(watch=loop_restart.Watch(OLD, True), done=3))
    assert seen == [3]


def test_a_watch_records_the_packages_at_its_start(monkeypatch):
    monkeypatch.setattr(loop_restart, "installed", lambda: OLD)
    assert loop_restart.Watch() == loop_restart.Watch(OLD, False)


@pytest.fixture
def loop(tmp_path, monkeypatch):
    """A loop with no stop file and no pause, whose iterations only count."""
    from openinterpretability.loops import experiment_loop_helpers as helpers

    monkeypatch.setenv("OPENINTERPRETABILITY_STOP_FILE", str(tmp_path / "no-stop"))
    monkeypatch.setattr(el.Loop, "_wait_while_paused", lambda self: None)
    draws = []

    def iteration(options, plan_next, claims):
        draws.append(1)
        return SimpleNamespace(line=lambda: "RESULT: fake")

    monkeypatch.setattr(el, "iteration", iteration)
    monkeypatch.setattr(helpers, "costs_ledger", contextlib.nullcontext, raising=False)
    made = el.Loop(el.Options("p", "r"), tmp_path / "logs", max_experiments=2)
    made.draws = draws
    return made


def test_a_package_change_restarts_before_the_next_draw(loop, monkeypatch, capsys):
    now = iter([NEW, NEW])
    loop.watch = loop_restart.Watch(OLD)
    monkeypatch.setattr(loop_restart, "installed", lambda: OLD)
    assert loop._one() is None  # the first draw runs on the same packages
    monkeypatch.setattr(loop_restart, "installed", lambda: next(now))
    assert loop.run() == 0
    assert loop.watch.restart and loop.done == 1 and len(loop.draws) == 1
    out = capsys.readouterr().out
    assert out.count("Restarting: installed packages changed (transformers).") == 1
    assert loop.watch.due()  # stays due, and prints once


def test_no_change_keeps_drawing(loop, monkeypatch):
    monkeypatch.setattr(loop_restart, "installed", lambda: OLD)
    loop.watch = loop_restart.Watch(OLD)
    assert loop.run() == 0
    assert not loop.watch.restart and loop.done == 2


def test_no_watch_means_no_check(loop, monkeypatch):
    monkeypatch.setattr(loop_restart, "installed", lambda: pytest.fail("no check"))
    assert loop.run() == 0
    assert not hasattr(loop, "watch") and loop.done == 2


def test_the_restart_line_is_flushed_before_the_process_is_replaced(monkeypatch):
    printed = []
    monkeypatch.setattr(loop_restart, "installed", lambda: NEW)
    monkeypatch.setattr(loop_restart, "print", lambda *a, **k: printed.append(k), raising=False)
    assert loop_restart.Watch(OLD).due()
    assert printed == [{"flush": True}]


def _git(repo, *args):
    import subprocess

    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def _init_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "t@example.com")
    _git(path, "config", "user.name", "t")
    (path / "openinterpretability").mkdir()
    (path / "openinterpretability" / "x.py").write_text("X = 1\n")
    (path / "pyproject.toml").write_text("name = 'x'\n")
    (path / "wiki").mkdir()
    (path / "wiki" / "r.json").write_text("{}\n")
    _git(path, "add", "-A")
    _git(path, "commit", "-qm", "init")
    return path


def test_code_state_tracks_package_and_deps_and_ignores_wiki(tmp_path):
    from pathlib import Path

    assert loop_restart._source_root() == Path(loop_restart.__file__).resolve().parents[2]
    assert loop_restart.code_state(tmp_path / "not-a-repo") is None
    repo = _init_repo(tmp_path / "repo")
    first = loop_restart.code_state(repo)
    assert first is not None and isinstance(first[0], str)
    assert isinstance(first[1][0], str) and first[1][1] is None
    # A wiki-only commit leaves code_state unchanged.
    (repo / "wiki" / "r.json").write_text('{"a": 1}\n')
    _git(repo, "add", "wiki/r.json")
    _git(repo, "commit", "-qm", "wiki")
    assert loop_restart.code_state(repo) == first
    # A package code commit changes the package tree hash, not deps.
    (repo / "openinterpretability" / "x.py").write_text("X = 2\n")
    _git(repo, "add", "openinterpretability/x.py")
    _git(repo, "commit", "-qm", "code")
    second = loop_restart.code_state(repo)
    assert second is not None and second[0] != first[0] and second[1] == first[1]
    # A dependency manifest change updates deps hashes too.
    (repo / "uv.lock").write_text("v = 1\n")
    _git(repo, "add", "uv.lock")
    _git(repo, "commit", "-qm", "lock")
    third = loop_restart.code_state(repo)
    assert third is not None and third[0] == second[0] and third[1] != second[1]


def test_watch_for_worktree_binds_source_root_and_worktree(tmp_path, monkeypatch):
    repo = _init_repo(tmp_path / "repo")
    tree = tmp_path / "tree"
    tree.mkdir()
    monkeypatch.setattr(loop_restart, "installed", lambda: OLD)
    monkeypatch.setattr(loop_restart, "_source_root", lambda: repo)
    watch = loop_restart.Watch.for_worktree(tree)
    assert watch.versions == OLD
    assert watch.worktree == tree.resolve()
    assert watch.source_root == repo
    assert watch.code == loop_restart.code_state(repo)
    assert not watch.restart and not watch.sync


def test_check_code_restarts_only_when_worktree_code_differs(tmp_path):
    loop_restart.check_code()  # no active watch: no-op
    with loop_restart.watching(None):
        loop_restart.check_code()
    with loop_restart.watching(loop_restart.Watch(OLD)):  # no worktree/code: no-op
        loop_restart.check_code()

    repo = _init_repo(tmp_path / "repo")
    start = loop_restart.code_state(repo)
    # Only one of worktree / code set is still a no-op (guards against `or` -> `and`).
    for partial in (
        loop_restart.Watch(OLD, worktree=repo, code=None),
        loop_restart.Watch(OLD, worktree=None, code=start),
    ):
        with loop_restart.watching(partial):
            loop_restart.check_code()
        assert not partial.restart
    # Missing code_state in worktree (non-git dir) does not restart.
    no_git = tmp_path / "no-git"
    no_git.mkdir()
    w_nogit = loop_restart.Watch(OLD, worktree=no_git, source_root=no_git, code=start)
    with loop_restart.watching(w_nogit):
        loop_restart.check_code()
    assert not w_nogit.restart

    # Same code tree does not restart.
    w_same = loop_restart.Watch(OLD, worktree=repo, source_root=repo, code=start)
    with loop_restart.watching(w_same):
        loop_restart.check_code()
    assert not w_same.restart and not w_same.sync

    # Package-only update in the same worktree sets restart=True, sync=False.
    (repo / "openinterpretability" / "x.py").write_text("X = 2\n")
    _git(repo, "add", "openinterpretability/x.py")
    _git(repo, "commit", "-qm", "pkg")
    with (
        pytest.raises(loop_restart.RestartNeeded) as raised,
        loop_restart.watching(w_same),
    ):
        loop_restart.check_code()
    assert str(raised.value) == "origin/main updated code"
    assert w_same.restart and not w_same.sync

    # Dependency update sets sync=True.
    (repo / "pyproject.toml").write_text("name = 'y'\n")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "deps")
    w_deps = loop_restart.Watch(OLD, worktree=repo, source_root=repo, code=start)
    with pytest.raises(loop_restart.RestartNeeded), loop_restart.watching(w_deps):
        loop_restart.check_code()
    assert w_deps.restart and w_deps.sync

    # Running from a different checkout than worktree also sets sync=True.
    other = tmp_path / "other"
    other.mkdir()
    w_other = loop_restart.Watch(OLD, worktree=repo, source_root=other, code=start)
    with pytest.raises(loop_restart.RestartNeeded), loop_restart.watching(w_other):
        loop_restart.check_code()
    assert w_other.restart and w_other.sync


def test_loop_catches_restart_needed_without_counting_a_failure(loop, monkeypatch):
    def trigger(options, plan_next, claims):
        raise loop_restart.RestartNeeded("origin/main updated code")

    printed = []
    monkeypatch.setattr(el, "iteration", trigger)
    monkeypatch.setattr(loop_restart, "installed", lambda: OLD)
    monkeypatch.setattr(
        "openinterpretability.loops.experiment_loop_helpers.print",
        lambda *a, **k: printed.append((a, k)),
        raising=False,
    )
    loop.watch = loop_restart.Watch(OLD)
    assert loop.run() == 0
    assert loop.done == 0 and loop.failures == 0
    assert printed == [(("Restarting: origin/main updated code.",), {"flush": True})]


def test_loop_one_flushes_the_result_line(loop, tmp_path, monkeypatch):
    printed = []
    monkeypatch.setattr(
        "openinterpretability.loops.experiment_loop_helpers.print",
        lambda *a, **k: printed.append((a, k)),
        raising=False,
    )
    loop.log_dir = tmp_path / "nested" / "logs"
    assert loop._one() is None
    assert printed == [(("RESULT: fake",), {"flush": True})]
    logs = list(loop.log_dir.glob("*.log"))
    assert len(logs) == 1
    stem = logs[0].stem
    assert len(stem) == 16 and stem[8] == "T" and stem.endswith("Z")


def test_loop_one_records_finished_reason(loop, monkeypatch):
    def stop(options, plan_next, claims):
        raise el.Finished("no target left")

    monkeypatch.setattr(el, "iteration", stop)
    assert loop._one() == 0
    assert loop.finished == "no target left"


def test_restart_if_due_syncs_worktree_only_when_sync_is_set(tmp_path, monkeypatch):
    synced, execed = [], []
    monkeypatch.setattr(
        loop_restart.subprocess,
        "run",
        lambda cmd, cwd=None, check=True: synced.append((cmd, cwd, check)),
    )
    monkeypatch.setattr(loop_restart, "reexec", execed.append)
    w_nosync = loop_restart.Watch(OLD, restart=True, worktree=tmp_path, sync=False)
    loop_restart.restart_if_due(SimpleNamespace(watch=w_nosync, done=1))
    assert synced == [] and execed == [1]

    w_sync = loop_restart.Watch(OLD, restart=True, worktree=tmp_path, sync=True)
    loop_restart.restart_if_due(SimpleNamespace(watch=w_sync, done=2))
    assert synced == [(["uv", "sync", "--quiet"], tmp_path, False)]
    assert execed == [1, 2]


def test_reexec_switches_to_cwd_venv_when_different(tmp_path, monkeypatch):
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    py = venv_bin / "python"
    script = venv_bin / "open-interpretability"
    py.write_text("")
    script.write_text("")
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(loop_restart.os, "execv", lambda exe, argv: seen.append((exe, argv)))

    # Console-script invocation switches both interpreter and script to cwd/.venv/bin.
    monkeypatch.setattr(
        sys, "orig_argv", ["python3", "/old/.venv/bin/open-interpretability", "loop", "--ask", "d"]
    )
    loop_restart.reexec(5)
    assert seen[-1] == (str(py), [str(py), str(script), "loop", "--ask", "d"])
    assert os.environ.pop(loop_restart.DONE_ENV) == "5"

    # Module invocation switches interpreter and keeps -m arguments.
    monkeypatch.setattr(sys, "orig_argv", ["python3", "-m", "openinterpretability", "loop"])
    loop_restart.reexec(6)
    assert seen[-1] == (str(py), [str(py), "-m", "openinterpretability", "loop"])
    assert os.environ.pop(loop_restart.DONE_ENV) == "6"

    # Missing script in cwd/.venv/bin switches interpreter and keeps argv[0].
    monkeypatch.setattr(sys, "orig_argv", ["python3", "/old/.venv/bin/other", "loop"])
    loop_restart.reexec(7)
    assert seen[-1] == (str(py), [str(py), "/old/.venv/bin/other", "loop"])
    assert os.environ.pop(loop_restart.DONE_ENV) == "7"

    # Empty argv switches interpreter without indexing argv[0].
    assert loop_restart._command_for_cwd([]) == (str(py), [str(py)])

    # When sys.executable is already in cwd/.venv/bin, keep sys.executable as-is.
    monkeypatch.setattr(sys, "executable", str(venv_bin / "python3"))
    monkeypatch.setattr(sys, "orig_argv", ["python3", "-m", "openinterpretability", "loop"])
    loop_restart.reexec(8)
    assert seen[-1] == (
        str(venv_bin / "python3"),
        [str(venv_bin / "python3"), "-m", "openinterpretability", "loop"],
    )
    assert os.environ.pop(loop_restart.DONE_ENV) == "8"
