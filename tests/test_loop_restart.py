"""The loop starts its command again when the installed packages change under it (#13535)."""

import contextlib
import os
import sys
from types import SimpleNamespace

import pytest

from openinterpretability import experiment_loop as el
from openinterpretability import loop_restart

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


def test_reexec_runs_the_same_command_with_the_count(monkeypatch):
    seen = []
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
    from openinterpretability import experiment_loop_helpers as helpers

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
