"""A local worker that keeps models loaded across ``open-interpretability`` commands (#8210).

An agent's session runs each step of an experiment as its own process: ``audit``, ``review``,
``score``. Each one loads the model again. :func:`serve` runs ``open-interpretability worker``.
It listens on a Unix socket, turns :mod:`.runner_cache` on, and runs each request in its own
process, so that a model loads once.

The console entry point is :func:`main`. When ``OPENINTERPRETABILITY_WORKER`` names a socket
and the command is a model step (:data:`FORWARDED`), it sends the command to the worker. It
waits for the output and exits with the command's code. Otherwise, or if the worker can't be
reached, the command runs in this process as before. :func:`main` imports neither the CLI nor
PyTorch until it has to, so a forwarded command starts fast.

When no worker answers on the socket, :func:`main` starts one (:func:`start`) in its own
session (#9216). So an agent never starts, checks or waits for a worker. A worker that a
command starts stops after :data:`AUTO_IDLE_MINUTES`.

The protocol is one JSON line from the client: the arguments, working directory,
environment and :func:`code_stamp`. The worker sends JSON lines: ``{"out": text}``,
``{"err": text}``, and ``{"exit": code}``. When the stamps differ, the worker sends
``{"stale": true}`` and stops, so it never runs old code. A request ``{"stop": true}``
stops the worker: it answers ``{"exit": 0}`` and exits (#9223). A request ``{"ping": true}``
runs nothing and answers ``{"exit": 0}``.

A batch of parallel sessions shares one worker (#9224). :func:`shared_worker` starts it and
sets :data:`SHARED_ENV` for the sessions. Then a session's own ``worker`` and
``worker --stop`` do nothing, so that no session starts a second worker or stops the
batch's worker.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from openinterpretability.worker_exec import WORKER_ENV, _Stream, run_request
from openinterpretability.worker_socket import (
    MAX_SOCKET_PATH,
    _ensure_socket_dir,
    _own_peer,
    _private_temp_dir,
    batch_socket,
    default_socket,
    own_socket,
    socket_problem,
)

SHARED_ENV = "OPENINTERPRETABILITY_WORKER_SHARED"
"""Set to ``1`` by :func:`shared_worker`: a batch runner owns the worker, not the session."""

FORWARDED = frozenset({"audit", "review", "score", "activations", "verify", "measure"})
"""The commands that load a model and finish, and so go to the worker. ``loop`` and other
long-running commands would hold the worker, so they stay in their own process."""

IDLE_MINUTES = 60  # the worker exits after this long without a request
# A worker that a command started stops sooner. A subagent answers in 2–4 minutes, so one
# experiment loads each model once, and an idle machine gets its memory back soon (#9216).
AUTO_IDLE_MINUTES = 15
START_SECONDS = 120  # how long shared_worker or start waits for its worker to answer
STALE = b'{"stale": true}\n'  # the worker's reply to a request from other code
__all__ = [
    "AUTO_IDLE_MINUTES",
    "FORWARDED",
    "IDLE_MINUTES",
    "MAX_SOCKET_PATH",
    "SHARED_ENV",
    "STALE",
    "START_SECONDS",
    "WORKER_ENV",
    "_Stream",
    "_own_peer",
    "_private_temp_dir",
    "batch_socket",
    "code_stamp",
    "command_of",
    "default_socket",
    "forward",
    "handle",
    "main",
    "own_socket",
    "ping",
    "run_request",
    "serve",
    "shared_worker",
    "socket_problem",
    "start",
    "stop",
]


def code_stamp() -> str:
    """The code that this process runs: the package's folder and its newest ``.py`` change.

    A ``git switch`` or ``git pull`` that changes a module changes the stamp. The worker
    compares the stamp of each request with its own (:func:`handle`).

    Returns:
        ``<folder>:<newest change time in ns>``.

    Examples:
        >>> code_stamp().startswith(str(Path(__file__).parent) + ":")
        True
    """
    root = Path(__file__).parent
    newest = max(path.stat().st_mtime_ns for path in root.rglob("*.py"))
    return f"{root}:{newest}"


def command_of(argv: list[str]) -> str | None:
    """The subcommand in ``argv``, after any group options such as ``--quiet``.

    Args:
        argv: The arguments after the program's name.

    Returns:
        The first argument that isn't an option, or None.

    Examples:
        >>> command_of(["-q", "audit", "--model", "m"]), command_of(["--version"])
        ('audit', None)
    """
    return next((arg for arg in argv if not arg.startswith("-")), None)


def _read_line(conn) -> bytes:
    """One newline-ended line from ``conn``, without the newline.

    Args:
        conn: The connection to read.

    Returns:
        The line, or what came before the connection closed.
    """
    data = b""
    while not data.endswith(b"\n"):
        chunk = conn.recv(65536)
        if not chunk:
            break
        data += chunk
    return data.rstrip(b"\n")


def handle(conn, stamp: str = "") -> str:
    """Serve one client on ``conn``: read its request, run it, stream the output, send the code.

    Args:
        conn: The accepted connection.
        stamp: The worker's :func:`code_stamp`, or ``""`` to skip the stamp check.

    Returns:
        ``"stop"`` for a stop request, ``"stale"`` when the request has another stamp (the
        caller sends :data:`STALE`), and ``"ok"`` otherwise.
    """
    line = _read_line(conn)
    if not line:  # empty probe from start(), or the client closed early
        return "ok"
    request = json.loads(line)
    if request.get("stop") is True:
        conn.sendall(b'{"exit": 0}\n')
        return "stop"
    if request.get("ping") is True:
        conn.sendall(b'{"exit": 0}\n')
        return "ok"
    if stamp and request.get("stamp", stamp) != stamp:  # a client from before stamps is served
        return "stale"
    code = run_request(request, _Stream(conn, "out"), _Stream(conn, "err"))
    conn.sendall((json.dumps({"exit": code}) + "\n").encode())
    return "ok"


def _bind_socket(path: Path, idle_minutes: float) -> socket.socket:
    """Create and listen on a user-only Unix socket at ``path``.

    Args:
        path: The socket's path. A stale file there is replaced.
        idle_minutes: Timeout for each ``accept`` call.

    Returns:
        The listening server socket.
    """
    _ensure_socket_dir(path)
    path.unlink(missing_ok=True)
    # AF_UNIX and SOCK_STREAM are both 1 on Linux, and stream is the default type.
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # pragma: no mutate, equivalent
    old = os.umask(0o177)  # the socket is this user's alone: mode 0600
    try:
        server.bind(str(path))
    finally:
        os.umask(old)
    server.listen()
    server.settimeout(idle_minutes * 60)
    return server


def serve(path: Path, idle_minutes: float = IDLE_MINUTES) -> None:
    """Run the worker on the socket ``path`` until it waits ``idle_minutes`` for a request.

    Args:
        path: The socket's path. A stale socket file there is replaced.
        idle_minutes: How long to wait for a request before exiting.
    """
    from openinterpretability import runner_cache

    runner_cache.keep()
    server = _bind_socket(path, idle_minutes)
    stamp = code_stamp()
    # Say "export" only when needed: a loop session refuses an export or a prefix (#9216).
    hint = "" if os.environ.get(WORKER_ENV) == str(path) else f"; export {WORKER_ENV}={path}"
    print(f"worker: listening on {path}{hint}", flush=True)
    # gone: the socket's path is free again, and a new worker may have it now.
    gone = False  # pragma: no mutate, equivalent: None is false too
    try:
        while True:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                print(f"worker: idle for {idle_minutes:g} min; stopping", flush=True)
                return
            with conn:
                outcome = handle(conn, stamp)
                if outcome == "stale":
                    # Free the path first: the client starts a worker with its code there.
                    server.close()
                    path.unlink(missing_ok=True)
                    gone = True
                    conn.sendall(STALE)
                    print("worker: a request came from other code; stopping")  # exit flushes it
                    return
                if outcome == "stop":
                    print("worker: stop requested; stopping", flush=True)
                    return
    finally:
        server.close()
        if not gone:
            path.unlink(missing_ok=True)


def _ask(path: str, request: bytes) -> bool:
    """Send ``request`` to the worker at ``path``, and whether it answered ``{"exit": 0}``.

    Args:
        path: The worker's socket.
        request: One JSON line that runs no command, such as a stop or a ping.

    Returns:
        False when no worker of this user listens, or when it gave another answer.
    """
    if not own_socket(path):  # another user's socket, or none
        return False
    # Stream is the default type.
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # pragma: no mutate, equivalent
    try:
        client.connect(path)
    except OSError:  # a stale socket file: its worker has gone
        client.close()
        return False
    with client:
        if not _own_peer(client):
            return False
        client.sendall(request)
        return _read_line(client) == b'{"exit": 0}'


def stop(path: str) -> bool:
    """Ask the worker at ``path`` to stop, and wait for its answer.

    Args:
        path: The worker's socket.

    Returns:
        True when a worker answered and stops. False when no worker of this user listens.

    Examples:
        >>> stop("/no/such/socket")
        False
    """
    return _ask(path, b'{"stop": true}\n')


def ping(path: str) -> bool:
    """Whether a worker of this user listens on ``path`` and answers.

    Args:
        path: The worker's socket.

    Returns:
        True when a worker answered the ping.

    Examples:
        >>> ping("/no/such/socket")
        False
    """
    return _ask(path, b'{"ping": true}\n')


@contextlib.contextmanager
def shared_worker(
    log: Path,
    path: Path | None = None,
    popen: Callable = subprocess.Popen,
    sleep: Callable[[float], None] = time.sleep,
    start_seconds: float = START_SECONDS,
) -> Iterator[dict[str, str]]:
    """Run one worker for a batch of parallel sessions, and stop it when the block ends (#9224).

    Args:
        log: Where the worker's output goes.
        path: The socket; :func:`batch_socket` by default.
        popen: Starts the worker's process; a test passes its own.
        sleep: Waits between pings.
        start_seconds: How long to wait for the worker to answer.

    Yields:
        The variables to give each session: :data:`WORKER_ENV` and :data:`SHARED_ENV`.

    Raises:
        RuntimeError: The worker didn't answer in ``start_seconds``, or it exited.
    """
    path = path or batch_socket()
    argv = [sys.executable, "-c", "from openinterpretability.model_worker import main; main()",
            "worker", "--socket", str(path)]  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in (WORKER_ENV, SHARED_ENV)}
    with open(log, "a") as out:
        proc = popen(argv, env=env, stdout=out, stderr=subprocess.STDOUT)
    try:
        waited = 0.0
        while not ping(str(path)):
            if proc.poll() is not None or waited >= start_seconds:
                raise RuntimeError(f"the shared worker didn't start on {path}: see {log}")
            sleep(0.5)
            waited += 0.5
        print(f"worker: one shared worker on {path}; log in {log}", flush=True)
        yield {WORKER_ENV: str(path), SHARED_ENV: "1"}
    finally:
        if not stop(str(path)):
            proc.terminate()
        proc.wait()


def _connect(path: str) -> socket.socket | None:
    """A connection to this user's worker at ``path``, or None when none answers there.

    Args:
        path: The worker's socket.

    Returns:
        The connected socket, which the caller closes.
    """
    if not own_socket(path):  # another user's socket would read our environment
        return None
    # Stream is the default type.
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # pragma: no mutate, equivalent
    try:
        client.connect(path)
    except OSError:
        client.close()
        return None
    return client


def start(path: Path) -> bool:
    """Start a worker on ``path`` in its own session, unless one answers there already.

    A lock next to the socket stops two commands from starting two workers. The worker stops
    after :data:`AUTO_IDLE_MINUTES` idle and writes its output to ``<socket>.log``.

    Args:
        path: The socket.

    Returns:
        Whether a worker listens on ``path`` now: not when the path can't be a socket, or
        the worker stopped or didn't listen within :data:`START_SECONDS`.

    Examples:
        >>> start(Path("/" + "x" * 200))  # too long for a socket's path
        False
    """
    import fcntl
    import subprocess
    import time

    if socket_problem(path):
        return False
    _ensure_socket_dir(path)
    with open(path.with_name(path.name + ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _answers(path):  # another command started one while this one waited
            return True
        with open(path.with_name(path.name + ".log"), "a") as log:
            worker = subprocess.Popen(  # noqa: S603 (this interpreter and this module)
                [sys.executable, "-m", __name__, str(path)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True,
            )  # fmt: skip
        deadline = time.monotonic() + START_SECONDS
        while worker.poll() is None and time.monotonic() < deadline:
            if _answers(path):
                return True
            time.sleep(0.1)
    return False


def _answers(path: Path) -> bool:
    """Whether this user's worker accepts a connection on ``path``. It runs no request.

    Args:
        path: The socket.
    """
    client = _connect(str(path))
    if client is not None:
        client.close()
    return client is not None


def forward(path: str, argv: list[str]) -> int | None:
    """Send the command to the worker at ``path``, print its output, and return its code.

    Args:
        path: The worker's socket.
        argv: The arguments after the program's name.

    Returns:
        The command's exit code, or None if the worker can't be reached or runs other code.
    """
    client = _connect(path)
    if client is None:
        return None
    with client:
        if not _own_peer(client):
            return None
        request = {"argv": argv, "cwd": os.getcwd(), "env": dict(os.environ),
                   "stamp": code_stamp()}  # fmt: skip
        client.sendall((json.dumps(request) + "\n").encode())
        # Python coerces a C locale to UTF-8 (PEP 538), so the default is UTF-8 here too.
        reader = client.makefile("r", encoding="utf-8")  # pragma: no mutate, equivalent
        for line in reader:
            message = json.loads(line)
            if "exit" in message:
                return message["exit"]
            if message.get("stale"):  # it stopped, and runs nothing for this code
                return None
            stream = sys.stdout if "out" in message else sys.stderr
            stream.write(message.get("out", message.get("err", "")))
            stream.flush()
    print(f"error: the worker at {path} stopped before the command finished", file=sys.stderr)
    return 1


def main() -> None:
    """The console entry point: forward a model step to the worker, else run it here.

    With no worker on the socket, or one that runs other code, it starts one (:func:`start`).

    Raises:
        SystemExit: A forwarded command finished, with its exit code.
    """
    argv = sys.argv[1:]
    path = os.environ.get(WORKER_ENV)
    if path and command_of(argv) in FORWARDED:
        code = forward(path, argv)
        if code is None and start(Path(path)):
            code = forward(path, argv)
        if code is not None:
            raise SystemExit(code)
        print(f"note: no worker at {path}; running here.", file=sys.stderr)
    from openinterpretability.cli import main as run_here

    run_here()


def _serve_started(argv: list[str]) -> None:
    """Run the worker that :func:`start` starts with ``python -m <this module> <socket>``.

    Args:
        argv: The arguments after the module: the socket.
    """
    serve(Path(argv[0]), AUTO_IDLE_MINUTES)


if __name__ == "__main__":  # pragma: no cover (start runs it in its own process)
    _serve_started(sys.argv[1:])
