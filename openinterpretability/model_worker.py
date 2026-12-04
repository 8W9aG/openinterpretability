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

When no worker answers on the socket, :func:`main` starts one itself (:func:`start`), in its
own session, and then sends the command to it (#9216). So an agent never starts, checks or
waits for a worker. The worker that a command starts stops after :data:`AUTO_IDLE_MINUTES`.

The protocol is one JSON line from the client: the arguments, the working directory, the
environment and the client's :func:`code_stamp`. Then come JSON lines from the worker:
``{"out": text}``, ``{"err": text}``, and last ``{"exit": code}``. When the stamps differ,
the worker sends only ``{"stale": true}`` and stops, so that a worker never runs old code.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import stat
import sys
import traceback
from pathlib import Path

WORKER_ENV = "OPENINTERPRETABILITY_WORKER"
"""The variable that names the worker's socket. When it is unset, nothing is forwarded."""

FORWARDED = frozenset({"audit", "review", "score", "activations", "verify", "measure"})
"""The commands that load a model and finish, and so go to the worker. ``loop`` and other
long-running commands would hold the worker, so they stay in their own process."""

IDLE_MINUTES = 60  # the worker exits after this long without a request
# A worker that a command started stops sooner. A subagent answers in 2–4 minutes, so one
# experiment loads each model once, and an idle machine gets its memory back soon (#9216).
AUTO_IDLE_MINUTES = 15
START_SECONDS = 60  # how long a command waits for the worker that it started to listen
STALE = b'{"stale": true}\n'  # the worker's reply to a request from other code
MAX_SOCKET_PATH = 104  # bytes: the smallest limit of a Unix socket's path (macOS); Linux allows 107


def default_socket(checkout: Path | None = None) -> Path:
    """The worker's default socket: in the user's runtime folder, else the system's temp folder.

    Args:
        checkout: A checkout of the repository, for a socket of its own. Two loops in two
            worktrees then don't share one worker, which runs one checkout's code. None for
            the one socket of an interactive user.

    Returns:
        The path, which is short enough for a Unix socket on Linux and macOS.

    Examples:
        >>> monkeypatch = getfixture("monkeypatch")
        >>> monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
        >>> default_socket()
        PosixPath('/run/user/7/openinterpretability-worker.sock')
        >>> default_socket(Path("/a")).name
        'openinterpretability-worker-6a50dc85.sock'
        >>> monkeypatch.delenv("XDG_RUNTIME_DIR")
        >>> default_socket().parent == Path(__import__("tempfile").gettempdir())
        True
    """
    import hashlib
    import tempfile

    folder = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    if checkout is None:
        return Path(folder) / "openinterpretability-worker.sock"
    digest = hashlib.sha256(str(checkout.resolve()).encode()).hexdigest()[:8]
    return Path(folder) / f"openinterpretability-worker-{digest}.sock"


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


def socket_problem(path: Path) -> str | None:
    """Why ``path`` can't be the worker's socket, or None.

    Args:
        path: The socket's path.

    Returns:
        The reason, or None if the path fits.

    Examples:
        >>> socket_problem(Path("/run/user/7/w.sock")) is None
        True
        >>> socket_problem(Path("/" + "x" * 120)).startswith("the socket path is 121 bytes")
        True
    """
    size = len(os.fsencode(path))
    if size > MAX_SOCKET_PATH:
        return (f"the socket path is {size} bytes, and a Unix socket's path may have at most "
                f"{MAX_SOCKET_PATH}: choose a shorter one")  # fmt: skip
    return None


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


class _Stream:
    """A text stream that sends each write to the client as one JSON line under ``key``.

    Args:
        conn: The client's connection.
        key: ``out`` or ``err``.
    """

    def __init__(self, conn, key: str) -> None:
        self.conn, self.key = conn, key

    def write(self, text: str | bytes) -> int:
        """Send ``text`` to the client.

        Args:
            text: What the command wrote. Bytes are decoded as UTF-8.

        Returns:
            The length written, as a stream returns it.
        """
        if isinstance(text, bytes):  # click.echo can write bytes
            # "UTF-8" names the same codec as "utf-8".
            text = text.decode("utf-8", errors="replace")  # pragma: no mutate, equivalent
        if text:
            line = json.dumps({self.key: text}) + "\n"
            self.conn.sendall(line.encode())
        return len(text)

    def flush(self) -> None:  # every write is sent at once
        pass

    def isatty(self) -> bool:  # no progress bars over the socket, as for an agent
        return False


@contextlib.contextmanager
def _as_client(cwd: str, env: dict[str, str]):
    """Run the block in the client's working directory and environment, then restore ours.

    Args:
        cwd: The client's working directory.
        env: The client's environment.

    Yields:
        Nothing: the block runs as the client.
    """
    here, ours = os.getcwd(), dict(os.environ)
    os.chdir(cwd)
    os.environ.clear()
    os.environ.update(env)
    try:
        yield
    finally:
        os.chdir(here)
        os.environ.clear()
        os.environ.update(ours)


def run_request(request: dict, out, err) -> int:
    """Run one forwarded command in this process, as :func:`main` would, and return its code.

    Args:
        request: ``argv``, ``cwd`` and ``env``, as the client sent them.
        out: Where the command's stdout goes.
        err: Where its stderr goes.

    Returns:
        The exit code. This repo's and labinacan's errors print as ``error: ...`` and give
        1, as :func:`main` prints them. Any other exception prints its traceback and gives 1.
        A GPU failure isn't retried here, because the retry starts the process again.
    """
    import click
    from labinacan.errors import LabinacanError

    from openinterpretability.cli import cli
    from openinterpretability.core.exceptions import OpenInterpretabilityError

    with (
        _as_client(request["cwd"], request["env"]),
        contextlib.redirect_stdout(out),
        contextlib.redirect_stderr(err),
    ):
        try:
            cli.main(args=request["argv"], prog_name="open-interpretability", standalone_mode=False)
        except SystemExit as exc:  # a command's own exit, or SystemExit("message")
            if isinstance(exc.code, int) or exc.code is None:
                return exc.code or 0
            print(exc.code, file=err)
            return 1
        except click.exceptions.Exit as exc:
            return exc.exit_code
        except click.ClickException as exc:  # standalone_mode=False lets these through
            # Our stderr is the client's in this block, so file=None writes to err too.
            exc.show(file=err)  # pragma: no mutate, equivalent
            return exc.exit_code
        except click.Abort:
            print("Aborted!", file=err)
            return 1
        except (OpenInterpretabilityError, LabinacanError) as exc:
            print(f"error: {exc}", file=err)
            return 1
        except Exception:  # any failure of the command; the worker carries on
            traceback.print_exc(file=err)
            print("The worker doesn't retry a GPU failure: run the command without "
                  f"{WORKER_ENV} for that.", file=err)  # fmt: skip
            return 1
    return 0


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


def handle(conn, stamp: str) -> bool:
    """Serve one client on ``conn``: read its request, run it, stream the output, send the code.

    Args:
        conn: The accepted connection.
        stamp: The worker's :func:`code_stamp`.

    Returns:
        False when the request has another stamp, and the worker must stop: the caller sends
        :data:`STALE`. True otherwise, also for the empty request of :func:`start`.
    """
    line = _read_line(conn)
    if not line:
        return True
    request = json.loads(line)
    if request.get("stamp", stamp) != stamp:  # a client from before stamps is served
        return False
    code = run_request(request, _Stream(conn, "out"), _Stream(conn, "err"))
    conn.sendall((json.dumps({"exit": code}) + "\n").encode())
    return True


def serve(path: Path, idle_minutes: float = IDLE_MINUTES) -> None:
    """Run the worker on the socket ``path`` until it waits ``idle_minutes`` for a request.

    Args:
        path: The socket's path. A stale socket file there is replaced.
        idle_minutes: How long to wait for a request before exiting.
    """
    from openinterpretability import runner_cache

    runner_cache.keep()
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
                if not handle(conn, stamp):
                    # Free the path first: the client starts a worker with its code there.
                    server.close()
                    path.unlink(missing_ok=True)
                    gone = True
                    conn.sendall(STALE)
                    print("worker: a request came from other code; stopping")  # exit flushes it
                    return
    finally:
        server.close()
        if not gone:
            path.unlink(missing_ok=True)


def own_socket(path: str) -> bool:
    """Whether ``path`` is a socket that this user owns, with no group or other access.

    The client sends its whole environment to the worker, so it must reach only this
    user's own worker. The worker binds its socket with mode 0600 (:func:`serve`).

    Args:
        path: The worker's socket.

    Returns:
        True when the socket is this user's alone. Where there are no user ids (Windows),
        any socket passes.

    Examples:
        >>> own_socket("/no/such/socket")
        False
    """
    try:
        found = os.lstat(path)
    except OSError:
        return False
    getuid = getattr(os, "getuid", None)
    owned = getuid is None or found.st_uid == getuid()
    return stat.S_ISSOCK(found.st_mode) and owned and not found.st_mode & 0o077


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
