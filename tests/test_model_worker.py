"""The model worker: commands forwarded over a socket to a process that keeps models (#8210)."""

from __future__ import annotations

import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import click
import pytest
from click.testing import CliRunner
from labinacan.errors import LabinacanError

from openinterpretability import cli as cli_mod
from openinterpretability import model_worker as mw
from openinterpretability.core.exceptions import OpenInterpretabilityError


@pytest.fixture
def short_dir():
    """A folder with a path short enough for a Unix socket."""
    with tempfile.TemporaryDirectory(prefix="w", dir="/tmp") as folder:
        yield Path(folder)


def _request(argv, cwd, env=None):
    return {"argv": argv, "cwd": str(cwd), "env": env or dict(os.environ)}


def _run(monkeypatch, behaviour, tmp_path, env=None):
    seen = {}

    def fake_main(args, prog_name, standalone_mode):
        seen.update(args=args, prog=prog_name, standalone=standalone_mode, cwd=os.getcwd(),
                    var=os.environ.get("OI_TEST_VAR"))  # fmt: skip
        return behaviour()

    monkeypatch.setattr(cli_mod.cli, "main", fake_main)
    out, err = io.StringIO(), io.StringIO()
    code = mw.run_request(_request(["audit", "-x"], tmp_path, env), out, err)
    return code, out.getvalue(), err.getvalue(), seen


def test_run_request_runs_in_the_clients_folder_and_environment_then_restores_ours(
    monkeypatch, tmp_path
):
    here, before = os.getcwd(), dict(os.environ)

    def behaviour():
        print("hello")

    env = dict(os.environ, OI_TEST_VAR="client")
    code, out, err, seen = _run(monkeypatch, behaviour, tmp_path, env)
    assert (code, out, err) == (0, "hello\n", "")
    assert seen == {"args": ["audit", "-x"], "prog": "open-interpretability",
                    "standalone": False, "cwd": str(tmp_path), "var": "client"}  # fmt: skip
    assert os.getcwd() == here and dict(os.environ) == before


def _raise(exc):
    def behaviour():
        raise exc

    return behaviour


@pytest.mark.parametrize(
    ("exc", "code", "err"),
    [
        (SystemExit(3), 3, ""),
        (SystemExit(0), 0, ""),
        (SystemExit(None), 0, ""),
        (SystemExit("stopped: no corpus"), 1, "stopped: no corpus\n"),
        (click.exceptions.Exit(4), 4, ""),
        (click.UsageError("bad option"), 2, "Error: bad option\n"),
        (click.Abort(), 1, "Aborted!\n"),
        (OpenInterpretabilityError("no such unit"), 1, "error: no such unit\n"),
        (LabinacanError("site broke"), 1, "error: site broke\n"),
    ],
)
def test_run_request_gives_each_exit_its_code(monkeypatch, tmp_path, exc, code, err):
    found, out, printed, _ = _run(monkeypatch, _raise(exc), tmp_path)
    assert (found, out) == (code, "")
    assert printed.endswith(err)


def test_run_request_prints_any_other_failure_and_carries_on(monkeypatch, tmp_path):
    code, _, err, _ = _run(monkeypatch, _raise(RuntimeError("MPS broke")), tmp_path)
    assert code == 1
    assert "RuntimeError: MPS broke" in err
    assert err.rstrip().endswith(f"run the command without {mw.WORKER_ENV} for that.")


def test_a_stream_sends_each_write_as_one_json_line():
    sent = []
    stream = mw._Stream(type("C", (), {"sendall": lambda self, b: sent.append(b)})(), "out")
    assert stream.write("a\n") == 2
    assert stream.write(b"\xc3\xa9") == 1  # click.echo can write bytes
    assert stream.write("") == 0
    stream.flush()
    assert not stream.isatty()
    assert [json.loads(s) for s in sent] == [{"out": "a\n"}, {"out": "é"}]


def _serve(path: Path, idle_minutes: float = 0.05) -> threading.Thread:
    thread = threading.Thread(target=mw.serve, args=(path, idle_minutes), daemon=True)
    thread.start()
    for _ in range(200):
        if path.is_socket():  # not the stale file that it replaces
            break
        threading.Event().wait(0.01)
    return thread


def _connect(path: Path) -> socket.socket:
    """Connect to a worker that ``_serve`` started, once it listens.

    The socket file appears at ``bind()``, a moment before ``listen()``. A connect in
    between is refused, so retry for up to 2 seconds (#8410).
    """
    for _ in range(200):
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.connect(str(path))
            return client
        except ConnectionRefusedError:
            client.close()
            threading.Event().wait(0.01)
    raise AssertionError(f"the worker at {path} never listened")


def test_the_worker_streams_a_commands_output_and_returns_its_code(monkeypatch, short_dir, capsys):
    def fake_main(args, prog_name, standalone_mode):
        print("to stdout")
        print("to stderr", file=__import__("sys").stderr)
        raise SystemExit(5)

    monkeypatch.setattr(cli_mod.cli, "main", fake_main)
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    path = short_dir / "w.sock"
    path.write_text("stale")  # a stale file is replaced
    thread = _serve(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # The client prints nothing. redirect_stdout is process-wide, so a client in this
    # process that printed would mix its output with the worker's.
    with _connect(path) as client:
        client.sendall((json.dumps(_request(["audit"], short_dir)) + "\n").encode())
        messages = [json.loads(line) for line in client.makefile("r")]
    assert messages == [{"out": "to stdout"}, {"out": "\n"}, {"err": "to stderr"},
                        {"err": "\n"}, {"exit": 5}]  # fmt: skip
    thread.join(timeout=10)
    assert not thread.is_alive() and not path.exists()  # it stopped when idle, and cleaned up
    out = capsys.readouterr().out
    assert f"worker: listening on {path}; export {mw.WORKER_ENV}={path}" in out
    assert "worker: idle for 0.05 min; stopping" in out


def _scripted_server(path: Path, replies: list[bytes]) -> tuple[socket.socket, threading.Thread]:
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)  # as the worker binds its own (serve)
    server.listen()
    got = []

    def reply():
        try:
            conn, _ = server.accept()
        except OSError:  # the test closed the socket with no client: nothing to answer
            return
        conn.settimeout(5)  # a request with no newline ends the read, not the test run
        try:  # a bad request still closes the connection, so the client never waits forever
            got.append(json.loads(mw._read_line(conn)))
            for message in replies:
                conn.sendall(message)
        finally:
            conn.close()

    thread = threading.Thread(target=reply, daemon=True)
    thread.start()
    thread.got = got
    return server, thread


def test_forward_prints_the_streams_and_returns_the_code(short_dir, capsys):
    path = short_dir / "w.sock"
    server, thread = _scripted_server(
        path, [b'{"out": "a"}\n{"err": "b"}\n', b'{"out": "c\\n"}\n{"exit": 3}\n']
    )
    assert mw.forward(str(path), ["audit", "-q"]) == 3
    thread.join(timeout=10)
    server.close()
    assert capsys.readouterr() == ("ac\n", "b")
    request = thread.got[0]
    assert request["argv"] == ["audit", "-q"] and request["cwd"] == os.getcwd()
    assert request["env"] == dict(os.environ)


def test_forward_gives_none_when_no_worker_listens(short_dir):
    assert mw.forward(str(short_dir / "none.sock"), ["audit"]) is None


def test_forward_reports_a_worker_that_stops_mid_command(short_dir, capsys):
    path = short_dir / "w.sock"
    server, thread = _scripted_server(path, [b'{"out": "partial"}\n'])
    assert mw.forward(str(path), ["audit"]) == 1
    thread.join(timeout=10)
    server.close()
    out, err = capsys.readouterr()
    assert out == "partial"
    assert err == f"error: the worker at {path} stopped before the command finished\n"


def test_read_line_stops_at_a_closed_connection():
    left, right = socket.socketpair()
    right.sendall(b"no newline")
    right.close()
    assert mw._read_line(left) == b"no newline"
    left.close()


@pytest.mark.parametrize(
    ("env", "argv", "forwarded", "runs_here", "note"),
    [
        ("/w.sock", ["-q", "audit"], 0, False, False),
        ("/w.sock", ["audit"], None, True, True),  # no worker: run here
        ("/w.sock", ["loop"], 0, True, False),  # not a model step
        (None, ["audit"], 0, True, False),
    ],
)
def test_main_forwards_only_model_steps_to_a_running_worker(
    monkeypatch, capsys, env, argv, forwarded, runs_here, note
):
    calls = []
    monkeypatch.setattr("sys.argv", ["open-interpretability", *argv])
    if env:
        monkeypatch.setenv(mw.WORKER_ENV, env)
    else:
        monkeypatch.delenv(mw.WORKER_ENV, raising=False)
    monkeypatch.setattr(mw, "forward", lambda path, args: calls.append((path, args)) or forwarded)
    monkeypatch.setattr(mw, "start", lambda path: calls.append(("start", path)) and False)
    monkeypatch.setattr(cli_mod, "main", lambda: calls.append("here"))
    if runs_here:
        mw.main()
    else:
        with pytest.raises(SystemExit) as stopped:
            mw.main()
        assert stopped.value.code == 0
    assert ("here" in calls) == runs_here
    if env and argv != ["loop"]:
        assert calls[0] == (env, argv)
    assert (("start", Path(env or ".")) in calls) == note  # no worker: try to start one
    assert (f"note: no worker at {env}; running here." in capsys.readouterr().err) == note


def test_the_worker_command_uses_the_default_socket(monkeypatch, short_dir):
    served = []
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_dir))
    monkeypatch.setattr(mw, "serve", lambda path, idle: served.append((path, idle)))
    result = CliRunner().invoke(cli_mod.cli, ["worker", "--idle-minutes", "5"])
    assert result.exit_code == 0, result.output
    assert served == [(short_dir / "openinterpretability-worker.sock", 5.0)]


def test_the_worker_command_refuses_a_socket_path_that_is_too_long(tmp_path):
    long_path = "/" + "x" * 110 + ".sock"
    result = CliRunner().invoke(cli_mod.cli, ["worker", "--socket", long_path])
    assert result.exit_code == 2
    assert "a Unix socket's path may have at most 104" in result.output


def test_a_stream_replaces_bytes_that_are_not_utf8():
    sent = []
    stream = mw._Stream(type("C", (), {"sendall": lambda self, b: sent.append(b)})(), "err")
    stream.write(b"a\xff")
    assert json.loads(sent[0]) == {"err": "a�"}


def test_the_gpu_note_names_the_variable(monkeypatch, tmp_path):
    _, _, err, _ = _run(monkeypatch, _raise(RuntimeError("x")), tmp_path)
    assert err.endswith(
        "The worker doesn't retry a GPU failure: run the command without "
        f"{mw.WORKER_ENV} for that.\n"
    )


def test_the_worker_starts_with_no_stale_socket_and_survives_its_removal(monkeypatch, short_dir):
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    failures = []
    monkeypatch.setattr(threading, "excepthook", lambda args: failures.append(args.exc_value))
    path = short_dir / "w.sock"  # nothing there yet
    thread = _serve(path, idle_minutes=0.02)
    assert path.is_socket()
    path.unlink()  # someone removes the socket file: the worker still stops cleanly
    thread.join(timeout=10)
    assert not thread.is_alive() and failures == []


def test_the_worker_flushes_its_status_lines(monkeypatch, short_dir):
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    printed = []
    monkeypatch.setattr(mw, "print", lambda *a, **k: printed.append(k), raising=False)
    path = short_dir / "w.sock"
    mw.serve(path, idle_minutes=0.01)
    assert printed == [{"flush": True}, {"flush": True}]


def test_forward_ignores_a_message_with_neither_stream(short_dir, capsys):
    path = short_dir / "w.sock"
    server, thread = _scripted_server(path, [b'{"note": "x"}\n{"exit": 0}\n'])
    assert mw.forward(str(path), ["audit"]) == 0
    thread.join(timeout=10)
    server.close()
    assert capsys.readouterr() == ("", "")


def test_the_worker_waits_its_idle_minutes_for_a_request(monkeypatch, tmp_path):
    seen = []

    class FakeServer:
        def bind(self, path):
            pass

        def listen(self):
            pass

        def settimeout(self, seconds):
            seen.append(seconds)

        def accept(self):
            raise TimeoutError

        def close(self):
            pass

    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    monkeypatch.setattr(mw.socket, "socket", lambda *a: FakeServer())
    mw.serve(tmp_path / "w.sock", idle_minutes=0.5)
    assert seen == [30.0]


def test_read_line_keeps_a_lines_own_trailing_spaces():
    left, right = socket.socketpair()
    right.sendall(b'{"argv": ["a "]}  \n')
    assert mw._read_line(left) == b'{"argv": ["a "]}  '
    left.close()
    right.close()


def test_forward_refuses_a_socket_that_others_can_open(short_dir):
    """A socket with group or other access may be another user's: the environment stays here."""
    path = short_dir / "w.sock"
    server, thread = _scripted_server(path, [b'{"exit": 0}\n'])
    os.chmod(path, 0o660)  # noqa: S103 (group access, which the client must refuse)
    assert mw.forward(str(path), ["audit"]) is None
    assert thread.got == []  # nothing was sent
    server.close()


def test_own_socket_needs_a_socket_of_this_user(short_dir, monkeypatch):
    path = short_dir / "w.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)  # as the worker binds its own (serve)
    assert mw.own_socket(str(path))
    plain = short_dir / "file"
    plain.write_text("x")
    plain.chmod(0o600)
    assert not mw.own_socket(str(plain))  # not a socket
    other = os.getuid() + 1
    monkeypatch.setattr(mw.os, "getuid", lambda: other)
    assert not mw.own_socket(str(path))  # another user's
    monkeypatch.delattr(mw.os, "getuid")
    assert mw.own_socket(str(path))  # no user ids: any socket of mode 0600 passes
    server.close()


def test_own_socket_is_false_for_a_missing_path(short_dir):
    assert mw.own_socket(str(short_dir / "none.sock")) is False


def test_forward_gives_none_for_a_stale_socket_of_this_user(short_dir):
    """The socket file is ours, but its worker has gone: nothing listens."""
    path = short_dir / "w.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    os.chmod(path, 0o600)
    stale.close()  # the file stays, with no listener
    assert mw.own_socket(str(path))
    assert mw.forward(str(path), ["audit"]) is None


def test_the_worker_command_writes_no_ledger_entry_of_its_own(monkeypatch, short_dir, tmp_path):
    # Each forwarded command logs its own stages; the worker's exit would repeat the last one.
    ledger = tmp_path / "costs.jsonl"
    monkeypatch.setenv("OPENINTERPRETABILITY_COSTS_LOG", str(ledger))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_dir))
    monkeypatch.setattr(mw, "serve", lambda path, idle: None)
    result = CliRunner().invoke(cli_mod.cli, ["worker"])
    assert result.exit_code == 0, result.output
    assert not ledger.exists() or ledger.read_text() == ""


def test_main_starts_a_worker_when_none_answers_and_then_forwards(monkeypatch):
    """With no worker, or one that runs other code, the command starts one (#9216)."""
    replies, calls = [None, 7], []
    monkeypatch.setattr("sys.argv", ["open-interpretability", "audit"])
    monkeypatch.setenv(mw.WORKER_ENV, "/w.sock")
    monkeypatch.setattr(mw, "forward", lambda *sent: calls.append(sent) or replies.pop(0))
    monkeypatch.setattr(mw, "start", lambda path: calls.append(path) or True)
    with pytest.raises(SystemExit) as stopped:
        mw.main()
    assert stopped.value.code == 7
    assert calls == [("/w.sock", ["audit"]), Path("/w.sock"), ("/w.sock", ["audit"])]


def test_an_empty_request_runs_nothing_and_gets_no_reply():
    left, right = socket.socketpair()
    right.close()  # start's probe connects and closes at once
    sent = []
    conn = type("C", (), {"recv": left.recv, "sendall": lambda self, b: sent.append(b)})()
    assert mw.handle(conn, "stamp") == "ok"
    assert sent == []
    left.close()


def test_the_worker_runs_a_request_with_its_own_stamp(monkeypatch, short_dir):
    monkeypatch.setattr(cli_mod.cli, "main", lambda args, prog_name, standalone_mode: None)
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=0.02)
    with _connect(path) as client:
        request = dict(_request(["audit"], short_dir), stamp=mw.code_stamp())
        client.sendall((json.dumps(request) + "\n").encode())
        messages = [json.loads(line) for line in client.makefile("r")]
    assert messages == [{"exit": 0}]
    thread.join(timeout=10)


def test_the_worker_stops_on_a_request_from_other_code(monkeypatch, short_dir, capsys):
    """A worker never runs old code: it frees its socket, says so and stops (#9216)."""
    ran = []
    monkeypatch.setattr(cli_mod.cli, "main", lambda **kw: ran.append(kw))
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    monkeypatch.setenv(mw.WORKER_ENV, str(short_dir / "w.sock"))
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=5)
    with _connect(path) as client:
        request = dict(_request(["audit"], short_dir), stamp="other:1")
        client.sendall((json.dumps(request) + "\n").encode())
        reply = client.makefile("rb").read()
        assert not path.exists()  # freed before the reply
    assert reply == mw.STALE
    thread.join(timeout=10)
    assert not thread.is_alive() and ran == []
    out = capsys.readouterr().out
    # The variable names this socket already, so the worker doesn't say "export" (#9216).
    assert out == (f"worker: listening on {path}\n"
                   "worker: a request came from other code; stopping\n")  # fmt: skip


def test_a_worker_whose_socket_was_removed_still_replies_stale(monkeypatch, short_dir):
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=5)
    with _connect(path) as client:
        path.unlink()  # for example, a cleanup of the runtime folder
        request = dict(_request(["audit"], short_dir), stamp="other:1")
        client.sendall((json.dumps(request) + "\n").encode())
        assert client.makefile("rb").readline() == mw.STALE
    thread.join(timeout=10)
    assert not thread.is_alive()


def test_a_stopping_worker_leaves_a_new_workers_socket_alone(monkeypatch, short_dir):
    """After a stale reply, the path may hold a new worker's socket: the old one keeps off it."""
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    replaced = threading.Event()  # the worker's last line waits for the new worker's socket
    monkeypatch.setattr(mw, "print", lambda text, **kw: "other code" in text and replaced.wait(5),
                        raising=False)  # fmt: skip
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=5)
    with _connect(path) as client:
        request = dict(_request(["audit"], short_dir), stamp="other:1")
        client.sendall((json.dumps(request) + "\n").encode())
        assert client.makefile("rb").readline() == mw.STALE
    path.write_text("new")  # stands for the socket of the worker that replaces it
    replaced.set()
    thread.join(timeout=10)
    assert not thread.is_alive() and path.read_text() == "new"


def test_forward_gives_none_for_a_stale_reply(short_dir, capsys):
    path = short_dir / "w.sock"
    server, thread = _scripted_server(path, [mw.STALE])
    assert mw.forward(str(path), ["audit"]) is None
    thread.join(timeout=10)
    server.close()
    assert thread.got[0]["stamp"] == mw.code_stamp()
    assert capsys.readouterr() == ("", "")


def test_code_stamp_names_the_package_and_its_newest_python_file(monkeypatch, tmp_path):
    package = tmp_path / "pkg"
    (package / "sub").mkdir(parents=True)
    for name, ns in [("a.py", 5_000_000_000), ("sub/b.py", 9_000_000_000), ("c.txt", 12 * 10**9)]:
        (package / name).write_text("")
        os.utime(package / name, ns=(ns, ns))
    monkeypatch.setattr(mw, "__file__", str(package / "a.py"))
    assert mw.code_stamp() == f"{package}:9000000000"


def test_start_starts_a_worker_that_answers_and_stops_on_other_code(short_dir):
    """A real worker, in its own process and session, on the socket that the command names."""
    path = short_dir / "w.sock"
    assert mw.start(path) is True
    assert mw._answers(path)
    assert mw.start(path) is True  # one answers already: no second worker
    with _connect(path) as client:  # stop it, as a client of other code would
        client.sendall((json.dumps({"stamp": "other:1"}) + "\n").encode())
        assert client.makefile("rb").read() == mw.STALE
    assert any(p.name == "w.sock.log" for p in short_dir.iterdir())
    log = path.with_name("w.sock.log").read_text()
    assert f"worker: listening on {path}; export {mw.WORKER_ENV}={path}" in log


def test_start_doesnt_start_a_second_worker_when_one_answers(monkeypatch, short_dir):
    monkeypatch.setattr(mw, "_answers", lambda path: True)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("started a worker"))
    assert mw.start(short_dir / "w.sock") is True


class _Worker:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


def test_start_waits_until_the_new_worker_answers_on_its_socket(monkeypatch, short_dir):
    probes, answers = [], [False, False, True]
    monkeypatch.setattr(mw, "_answers", lambda path: probes.append(path) or answers.pop(0))
    monkeypatch.setattr("subprocess.Popen", lambda argv, **kwargs: _Worker(None))
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    path = short_dir / "w.sock"
    assert mw.start(path) is True
    assert probes == [path, path, path]


@pytest.mark.parametrize(("code", "seconds"), [(1, 60), (None, 0)])
def test_start_gives_false_for_a_worker_that_stops_or_never_listens(
    monkeypatch, short_dir, code, seconds
):
    started, options = [], []

    def popen(argv, **kwargs):
        started.append(argv)
        options.append(kwargs)
        return _Worker(code)

    monkeypatch.setattr(mw, "START_SECONDS", seconds)
    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("time.sleep", lambda s: pytest.fail("waited for a worker that stopped"))
    path = short_dir / "w.sock"
    assert mw.start(path) is False
    assert path.with_name("w.sock.lock").exists()
    assert options[0]["stdin"] is subprocess.DEVNULL
    assert options[0]["start_new_session"] is True  # the caller's session doesn't own it
    assert started == [[__import__("sys").executable, "-m", "openinterpretability.model_worker",
                        str(path)]]  # fmt: skip


def test_each_checkout_gets_its_own_socket_name(monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
    assert mw.default_socket(Path("/a")).name == "openinterpretability-worker-6a50dc85.sock"
    assert mw.default_socket(Path("/b")) != mw.default_socket(Path("/a"))


def test_start_gives_false_for_a_path_that_cant_be_a_socket(tmp_path):
    assert mw.start(Path("/" + "x" * 120)) is False


def test_a_started_worker_serves_its_socket_with_the_shorter_idle_limit(monkeypatch):
    served = []
    monkeypatch.setattr(mw, "serve", lambda path, idle: served.append((path, idle)))
    mw._serve_started(["/w.sock"])
    assert served == [(Path("/w.sock"), mw.AUTO_IDLE_MINUTES)]


def test_a_stop_request_stops_the_worker_and_removes_its_socket(monkeypatch, short_dir):
    """A session runs ``worker --stop`` after its last step, so it doesn't wait (#9223)."""
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    printed = []
    monkeypatch.setattr(mw, "print", lambda *a, **k: printed.append((a, k)), raising=False)
    ran = []
    monkeypatch.setattr(mw, "run_request", lambda *a: ran.append(a) or 0)
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=5)  # the idle limit is far off
    assert thread.is_alive()
    # The socket file appears a moment before listen() (#8410): retry for up to 2 seconds.
    assert any(mw.stop(str(path)) or threading.Event().wait(0.01) for _ in range(200))
    thread.join(timeout=10)
    assert not thread.is_alive() and not path.exists()
    assert ran == []  # a stop request runs no command
    assert printed[-1] == (("worker: stop requested; stopping",), {"flush": True})


def test_handle_runs_a_request_that_is_not_exactly_a_stop(monkeypatch):
    monkeypatch.setattr(mw, "run_request", lambda *a: 4)
    left, right = socket.socketpair()
    right.sendall(b'{"stop": 1, "argv": []}\n')
    assert mw.handle(left) == "ok"
    assert mw._read_line(right) == b'{"exit": 4}'
    right.sendall(b'{"stop": true}\n')
    assert mw.handle(left) == "stop"
    assert mw._read_line(right) == b'{"exit": 0}'
    left.close()
    right.close()


def test_stop_gives_false_with_no_worker(short_dir):
    assert mw.stop(str(short_dir / "none.sock")) is False
    path = short_dir / "w.sock"
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    os.chmod(path, 0o600)
    stale.close()  # the file stays, with no listener
    assert mw.stop(str(path)) is False


def test_stop_sends_the_stop_request_and_reads_the_answer(short_dir):
    path = short_dir / "w.sock"
    server, thread = _scripted_server(path, [b'{"exit": 0}\n'])
    assert mw.stop(str(path)) is True
    thread.join(timeout=10)
    server.close()
    assert thread.got == [{"stop": True}]
    path.unlink()
    server, thread = _scripted_server(path, [b'{"exit": 1}\n'])
    assert mw.stop(str(path)) is False  # any other answer is not a stop
    thread.join(timeout=10)
    server.close()


@pytest.mark.parametrize(
    ("option", "env", "expected"),
    [(["--socket", "OPT"], "ENV", "OPT"), ([], "ENV", "ENV"), ([], None, "DEFAULT")],
)
def test_the_worker_command_stops_the_worker_it_names(
    monkeypatch, short_dir, option, env, expected
):
    names = {"OPT": short_dir / "o.sock", "ENV": short_dir / "e.sock",
             "DEFAULT": short_dir / "openinterpretability-worker.sock"}  # fmt: skip
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_dir))
    if env:
        monkeypatch.setenv(mw.WORKER_ENV, str(names[env]))
    else:
        monkeypatch.delenv(mw.WORKER_ENV, raising=False)
    asked = []
    monkeypatch.setattr(mw, "stop", lambda path: asked.append(path) or True)
    monkeypatch.setattr(mw, "serve", lambda *a: pytest.fail("--stop must not start a worker"))
    argv = ["worker", "--stop", *[str(names[o]) if o in names else o for o in option]]
    result = CliRunner().invoke(cli_mod.cli, argv)
    assert result.exit_code == 0, result.output
    assert asked == [str(names[expected])]
    assert result.output == f"worker: stopped the worker on {names[expected]}\n"


def test_the_worker_command_says_when_no_worker_runs(monkeypatch, short_dir):
    path = short_dir / "none.sock"
    monkeypatch.setenv(mw.WORKER_ENV, str(path))
    result = CliRunner().invoke(cli_mod.cli, ["worker", "--stop"])
    assert result.exit_code == 0, result.output
    assert result.output == f"worker: no worker on {path}; nothing to stop\n"


def test_handle_answers_a_ping_and_ignores_a_client_that_sent_nothing(monkeypatch):
    """A ping tells a client that a worker listens; it runs nothing (#9224)."""
    monkeypatch.setattr(mw, "run_request", lambda *a: pytest.fail("a ping runs no command"))
    left, right = socket.socketpair()
    right.sendall(b'{"ping": true}\n')
    assert mw.handle(left) == "ok"
    assert mw._read_line(right) == b'{"exit": 0}'
    right.close()  # a client that connects and leaves: no request, and no reply to send
    assert mw.handle(left) == "ok"
    left.close()


def test_ping_sends_the_ping_request(short_dir):
    path = short_dir / "w.sock"
    assert mw.ping(str(path)) is False
    server, thread = _scripted_server(path, [b'{"exit": 0}\n'])
    assert mw.ping(str(path)) is True
    thread.join(timeout=10)
    server.close()
    assert thread.got == [{"ping": True}]


def test_a_running_worker_answers_a_ping_and_carries_on(monkeypatch, short_dir):
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    path = short_dir / "w.sock"
    thread = _serve(path, idle_minutes=5)
    assert any(mw.ping(str(path)) or threading.Event().wait(0.01) for _ in range(200))
    assert thread.is_alive()  # a ping doesn't stop it
    assert mw.stop(str(path))
    thread.join(timeout=10)


@pytest.mark.parametrize("argv", [["worker"], ["worker", "--stop"]])
def test_the_worker_command_does_nothing_in_a_batch_that_shares_a_worker(
    monkeypatch, short_dir, argv
):
    """The batch runner owns the shared worker: a session neither starts nor stops it (#9224)."""
    monkeypatch.setenv(mw.SHARED_ENV, "1")
    monkeypatch.setenv(mw.WORKER_ENV, str(short_dir / "b.sock"))
    monkeypatch.setattr(mw, "serve", lambda *a: pytest.fail("a session must not start a worker"))
    monkeypatch.setattr(mw, "stop", lambda *a: pytest.fail("a session must not stop it"))
    result = CliRunner().invoke(cli_mod.cli, argv)
    assert result.exit_code == 0, result.output
    assert result.output == (
        f"worker: the batch's shared worker on ${mw.WORKER_ENV} serves this session; "
        "nothing to do\n"
    )


def test_the_worker_command_works_as_before_when_the_shared_flag_is_not_1(monkeypatch, short_dir):
    monkeypatch.setenv(mw.SHARED_ENV, "0")
    path = short_dir / "n.sock"
    result = CliRunner().invoke(cli_mod.cli, ["worker", "--stop", "--socket", str(path)])
    assert result.output == f"worker: no worker on {path}; nothing to stop\n"


def test_the_worker_command_uses_a_worker_that_already_answers(monkeypatch, short_dir):
    """A second worker on a live socket would remove the first one's socket (#9224)."""
    monkeypatch.delenv(mw.SHARED_ENV, raising=False)
    path = short_dir / "w.sock"
    monkeypatch.setattr(mw, "ping", lambda p: p == str(path))
    monkeypatch.setattr(mw, "serve", lambda *a: pytest.fail("must not start a second worker"))
    result = CliRunner().invoke(cli_mod.cli, ["worker", "--socket", str(path)])
    assert result.exit_code == 0, result.output
    assert result.output == f"worker: a worker already answers on {path}; using it\n"


class _FakeProc:
    def __init__(self, exits_at=None):
        self.exits_at, self.calls, self.terminated, self.waited = exits_at, 0, False, False

    def poll(self):
        self.calls += 1
        return 1 if self.exits_at is not None and self.calls >= self.exits_at else None

    def terminate(self):
        self.terminated = True

    def wait(self):
        self.waited = True
        return 0


def test_shared_worker_starts_one_worker_and_stops_it(monkeypatch, short_dir, capsys):
    """A batch's sessions get the socket and the shared flag; the worker stops at the end."""
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    monkeypatch.setenv(mw.WORKER_ENV, "/old.sock")
    monkeypatch.setenv(mw.SHARED_ENV, "1")
    path, log = short_dir / "b.sock", short_dir / "worker.log"
    started, proc = [], _FakeProc()

    def popen(argv, env, stdout, stderr):
        started.append((argv, env, stdout.name, stderr))
        started.append(_serve(path, idle_minutes=5))
        return proc

    # A real sleep: the socket file exists at bind(), a moment before listen(), so the
    # first ping can be refused. A sleep that does not wait would use up all the pings
    # at once under load (#15604).
    with mw.shared_worker(log, path, popen) as env:
        assert env == {mw.WORKER_ENV: str(path), mw.SHARED_ENV: "1"}
        assert mw.ping(str(path))
    argv, child_env, out, err = started[0]
    assert argv[:2] == [sys.executable, "-c"]
    assert argv[3:] == ["worker", "--socket", str(path)]
    # The worker itself must not see the session's flag, or it would refuse to start.
    assert mw.WORKER_ENV not in child_env and mw.SHARED_ENV not in child_env
    assert out == str(log) and err == subprocess.STDOUT
    started[1].join(timeout=10)
    assert not started[1].is_alive() and not path.exists()
    assert proc.waited and not proc.terminated  # it stopped on request
    assert f"worker: one shared worker on {path}; log in {log}" in capsys.readouterr().out


def test_shared_worker_runs_the_real_worker_command(short_dir):
    """The command that shared_worker runs is the worker's own entry point."""
    path, log = short_dir / "r.sock", short_dir / "worker.log"
    with mw.shared_worker(log, path) as env:
        assert mw.ping(env[mw.WORKER_ENV])
    assert not path.exists()
    assert f"worker: listening on {path}" in log.read_text()


@pytest.mark.parametrize("exits_at", [1, None])
def test_shared_worker_fails_when_its_worker_exits_or_never_answers(short_dir, exits_at):
    path, log = short_dir / "x.sock", short_dir / "worker.log"
    proc, slept = _FakeProc(exits_at), []

    def sleep(seconds):
        slept.append(seconds)

    with (
        pytest.raises(RuntimeError, match=f"the shared worker didn't start on {path}: see {log}"),
        mw.shared_worker(log, path, lambda *a, **k: proc, sleep, start_seconds=2),
    ):
        pytest.fail("the block must not run")
    assert proc.terminated and proc.waited  # no worker answered the stop, so it is ended
    assert slept == ([] if exits_at else [0.5] * 4)


def test_a_batch_socket_is_named_for_its_runners_process(monkeypatch, short_dir):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(short_dir))
    expected = short_dir / f"openinterpretability-worker-{os.getpid()}.sock"
    assert mw.batch_socket() == expected
    assert mw.socket_problem(expected) is None


def test_private_temp_dir_creates_0700_folder_and_rejects_unsafe_ones(
    monkeypatch, tmp_path, short_dir
):
    uid = os.getuid()
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    sock = mw.default_socket()
    assert sock == tmp_path / f"oi-{uid}" / "openinterpretability-worker.sock"
    folder = sock.parent
    assert not folder.exists()  # default_socket computes the path without creating a folder
    mw._ensure_socket_dir(sock)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    # serve() creates the private folder before binding when given the fallback socket.
    monkeypatch.setattr("openinterpretability.runner_cache.keep", lambda: None)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(short_dir))
    fresh_sock = mw.default_socket()
    assert not fresh_sock.parent.exists()
    mw.serve(fresh_sock, idle_minutes=0.001)
    assert stat.S_IMODE(fresh_sock.parent.stat().st_mode) == 0o700
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    # Rejects group/other permissions.
    os.chmod(folder, 0o755)  # noqa: S103 (group/other access that _private_temp_dir must refuse)
    with pytest.raises(PermissionError, match=f"not a private directory of uid {uid}"):
        mw._private_temp_dir(str(tmp_path))
    os.chmod(folder, 0o700)
    # Rejects a different owner.
    monkeypatch.setattr(mw.os, "getuid", lambda: uid + 1)
    other = tmp_path / f"oi-{uid + 1}"
    other.mkdir(mode=0o700)
    with pytest.raises(PermissionError, match=f"not a private directory of uid {uid + 1}"):
        mw._private_temp_dir(str(tmp_path))
    # Rejects a symlink.
    monkeypatch.setattr(mw.os, "getuid", lambda: uid)
    link_base = tmp_path / "links"
    link_base.mkdir()
    target = tmp_path / "target"
    target.mkdir(mode=0o700)
    (link_base / f"oi-{uid}").symlink_to(target)
    with pytest.raises(PermissionError, match=f"not a private directory of uid {uid}"):
        mw._private_temp_dir(str(link_base))
    # Without getuid (Windows), returns the base folder unchanged.
    monkeypatch.delattr(mw.os, "getuid")
    assert mw._private_temp_dir(str(tmp_path)) == tmp_path
    assert mw.default_socket() == tmp_path / "openinterpretability-worker.sock"


def _quiet_server(path: Path) -> tuple[socket.socket, threading.Thread, list[bytes]]:
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    os.chmod(path, 0o600)
    server.listen()
    seen: list[bytes] = []

    def accept_once():
        conn, _ = server.accept()
        with conn:
            seen.append(conn.recv(64))

    thread = threading.Thread(target=accept_once, daemon=True)
    thread.start()
    return server, thread, seen


def test_own_peer_checks_connected_socket_uid_and_blocks_forward_and_ask(short_dir, monkeypatch):
    path = short_dir / "w.sock"
    server, thread, seen = _quiet_server(path)
    monkeypatch.setattr(mw, "_own_peer", lambda conn: False)
    assert mw.forward(str(path), ["audit"]) is None
    thread.join(timeout=5)
    server.close()
    assert seen == [b""]

    path2 = short_dir / "w2.sock"
    server2, thread2, seen2 = _quiet_server(path2)
    assert mw.ping(str(path2)) is False
    thread2.join(timeout=5)
    server2.close()
    assert seen2 == [b""]


def test_own_peer_unpacks_peercred_and_handles_missing_support(monkeypatch):
    import struct

    left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert mw._own_peer(left) is True
    finally:
        left.close()
        right.close()

    other = os.getuid() + 1
    calls = []
    cred = getattr(socket, "SO_PEERCRED", 17)
    monkeypatch.setattr(mw.socket, "SO_PEERCRED", cred, raising=False)

    class FakeConn:
        def __init__(self, peer_uid):
            self.peer_uid = peer_uid

        def getsockopt(self, level, opt, buflen):
            calls.append((level, opt, buflen))
            return struct.pack("iII", 1, self.peer_uid, 1)

    assert mw._own_peer(FakeConn(other)) is False
    assert calls == [(socket.SOL_SOCKET, cred, struct.calcsize("iII"))]
    high_uid = 0x80000000
    monkeypatch.setattr(mw.os, "getuid", lambda: high_uid)
    assert mw._own_peer(FakeConn(high_uid)) is True
    monkeypatch.delattr(mw.socket, "SO_PEERCRED", raising=False)
    assert mw._own_peer(FakeConn(other)) is True
    monkeypatch.delattr(mw.os, "getuid")
    assert mw._own_peer(FakeConn(other)) is True
