"""`make test` fails when the tests leave entries in their temporary folder (#7550)."""

import tempfile
from types import SimpleNamespace

import pytest

from tests import conftest


def _session(worker=False):
    config = SimpleNamespace(**({"workerinput": {}} if worker else {}))
    return SimpleNamespace(config=config, exitstatus=pytest.ExitCode.OK)


def _summary(session, failed=()):
    """The lines that the terminal summary adds for ``session``, with its ``failed`` reports."""
    lines = []
    reporter = SimpleNamespace(section=lambda title, **_: lines.append(title),
                               write_line=lines.append, stats={"failed": [*failed]})  # fmt: skip
    conftest.pytest_terminal_summary(reporter, session.config)
    return lines


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A run's own temporary folder, with the check on."""
    run = tmp_path / "run"
    run.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(run))
    monkeypatch.setenv(conftest.TEMP_CHECK, "1")
    return run


def test_tools_state_is_not_a_leftover(folder):
    for name in ("pytest-of-me", "torchinductor_me", "uv-0a.lock", ".ses"):
        (folder / name).mkdir()
    assert conftest.temp_leftovers(folder) == []
    (folder / "tmpab12").mkdir()
    (folder / "interference-floor-x").mkdir()
    assert conftest.temp_leftovers(folder) == ["interference-floor-x", "tmpab12"]


def test_a_leftover_fails_the_session_on_the_controller(folder):
    session = _session()
    conftest.pytest_sessionfinish(session, 0)
    assert session.exitstatus == pytest.ExitCode.OK  # nothing left
    assert _summary(session) == []
    (folder / "tmpab12").mkdir()
    conftest.pytest_sessionfinish(session, 0)
    assert session.exitstatus == pytest.ExitCode.TESTS_FAILED
    title, line = _summary(session)
    assert title == "files left in the temporary folder"
    assert f"left 1 entries in {folder}" in line and line.endswith(": tmpab12")


def test_a_worker_or_a_run_without_the_check_does_not_check(folder, monkeypatch):
    # Record the handlers that the hook sets, so that this worker keeps its own (#14218).
    handlers = []
    monkeypatch.setattr(conftest.signal, "signal", lambda *args: handlers.append(args))
    (folder / "tmpab12").mkdir()
    worker = _session(worker=True)
    conftest.pytest_sessionfinish(worker, 0)
    assert worker.exitstatus == pytest.ExitCode.OK
    assert handlers == [(conftest.signal.SIGINT, conftest.signal.SIG_IGN)]  # only a worker
    monkeypatch.delenv(conftest.TEMP_CHECK)
    plain = _session()
    conftest.pytest_sessionfinish(plain, 0)
    assert plain.exitstatus == pytest.ExitCode.OK
    assert len(handlers) == 1  # the controller keeps Ctrl+C


def test_a_killed_child_leaves_its_temporary_files_in_tmp_path(folder, tmp_path):
    # The child ends itself with no cleanup, as faulthandler's exit=True does (#13515).
    import subprocess
    import sys

    code = "import os, tempfile; tempfile.mkdtemp(suffix='.mlpackage'); os._exit(1)"
    subprocess.run([sys.executable, "-c", code], check=False, env=conftest.child_env(tmp_path))
    assert conftest.temp_leftovers(folder) == []
    assert [p.suffix for p in (tmp_path / "child-tmp").iterdir()] == [".mlpackage"]


def test_a_test_on_apple_hardware_gets_time_and_runs_alone():
    def probe():
        pass

    marked = conftest.on_apple_accelerator(probe)
    marks = {m.name: m.args for m in marked.pytestmark}
    assert marks == {
        "timeout": (conftest.CHILD_TEST_SECONDS,),
        "xdist_group": (conftest.ACCELERATOR_GROUP,),
    }
    assert conftest.CHILD_SECONDS < conftest.CHILD_TEST_SECONDS


@pytest.mark.parametrize(
    ("log", "want"),
    [
        ("-- t.py::a\nTimeout (0:02:55)!\nThread 0x1\n", "pytest-timeout ended gw3"),
        # Only the test's last start counts: an earlier run timed out, and this one did not.
        ("-- t.py::a\nTimeout (0:02:55)!\n== worker gw3, pid 2\n-- t.py::a\n", "no timeout"),
        ("-- t.py::b\nTimeout (0:02:55)!\n", "no timeout"),  # another test's dump
        (None, "no timeout"),  # the worker left no log
    ],
)
def test_the_summary_says_why_a_worker_ended(tmp_path, monkeypatch, log, want):
    monkeypatch.setattr(conftest, "CRASH_LOGS", tmp_path)
    path = tmp_path / "faulthandler-gw3.log"
    if log is not None:
        path.write_text(log)
    crash = "worker 'gw3' crashed while running 't.py::a'"
    reports = [SimpleNamespace(nodeid="t.py::a", longrepr=crash),
               SimpleNamespace(nodeid="t.py::c", longrepr="assert 1 == 2")]  # fmt: skip
    title, line = _summary(_session(), reports)
    assert title == "xdist workers that ended"
    assert line.startswith("t.py::a: ") and want in line and line.endswith(str(path))
