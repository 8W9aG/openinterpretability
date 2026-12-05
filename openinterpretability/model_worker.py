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

The protocol is one JSON line from the client: the arguments, the working directory and the
environment. Then come JSON lines from the worker: ``{"out": text}``, ``{"err": text}``, and
last ``{"exit": code}``. A request ``{"stop": true}`` stops the worker: it answers
``{"exit": 0}`` and exits, so that a session ends soon after its last step (#9223). A
request ``{"ping": true}`` runs nothing and answers ``{"exit": 0}``, so that a client can
tell that a worker listens.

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
import stat
import struct
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path

WORKER_ENV = "OPENINTERPRETABILITY_WORKER"
"""The variable that names the worker's socket. When it is unset, nothing is forwarded."""

SHARED_ENV = "OPENINTERPRETABILITY_WORKER_SHARED"
"""Set to ``1`` by :func:`shared_worker`: a batch runner owns the worker, not the session."""

FORWARDED = frozenset({"audit", "review", "score", "activations", "verify", "measure"})
"""The commands that load a model and finish, and so go to the worker. ``loop`` and other
long-running commands would hold the worker, so they stay in their own process."""

IDLE_MINUTES = 60  # the worker exits after this long without a request
START_SECONDS = 120  # how long shared_worker waits for its worker to answer
MAX_SOCKET_PATH = 104  # bytes: the smallest limit of a Unix socket's path (macOS); Linux allows 107


def _private_temp_dir(base: str) -> Path:
    """Create or verify a user-only subfolder in ``base`` for the worker's socket.

    Args:
        base: The system's temp folder.

    Returns:
        A real directory in ``base`` owned by this user with mode 0700.

    Raises:
        PermissionError: The path exists and is not a real 0700 directory owned by this user.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return Path(base)
    uid = getuid()
    folder = Path(base) / f"oi-{uid}"
    old = os.umask(0o077)
    try:
        folder.mkdir(exist_ok=True)
    finally:
        os.umask(old)
    found = os.lstat(folder)
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != uid or found.st_mode & 0o077:
        raise PermissionError(f"{folder} is not a private directory of uid {uid}")
    return folder


def default_socket() -> Path:
    """The worker's default socket: in the user's runtime folder, else a private temp folder.

    Returns:
        The path, which is short enough for a Unix socket on Linux and macOS.

    Examples:
        >>> monkeypatch = getfixture("monkeypatch")
        >>> monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
        >>> default_socket()
        PosixPath('/run/user/7/openinterpretability-worker.sock')
        >>> monkeypatch.delenv("XDG_RUNTIME_DIR")
        >>> default_socket().parent.parent == Path(__import__("tempfile").gettempdir())
        True
    """
    import tempfile

    runtime = os.environ.get("XDG_RUNTIME_DIR")
    folder = Path(runtime) if runtime else _private_temp_dir(tempfile.gettempdir())
    return folder / "openinterpretability-worker.sock"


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


def handle(conn) -> bool:
    """Serve one client on ``conn``: read its request, run it, stream the output, send the code.

    Args:
        conn: The accepted connection.

    Returns:
        True when the request was a stop request, so the worker must stop.
    """
    line = _read_line(conn)
    if not line:  # the client closed the connection before it sent a request
        return False
    request = json.loads(line)
    stopping = request.get("stop") is True
    if stopping or request.get("ping") is True:
        code = 0
    else:
        code = run_request(request, _Stream(conn, "out"), _Stream(conn, "err"))
    conn.sendall((json.dumps({"exit": code}) + "\n").encode())
    return stopping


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
    print(f"worker: listening on {path}; export {WORKER_ENV}={path}", flush=True)
    try:
        while True:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                print(f"worker: idle for {idle_minutes:g} min; stopping", flush=True)
                return
            with conn:
                if handle(conn):
                    print("worker: stop requested; stopping", flush=True)
                    return
    finally:
        server.close()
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


def _own_peer(conn: socket.socket) -> bool:
    """Whether the connected Unix socket's peer belongs to this user.

    Args:
        conn: A connected ``AF_UNIX`` client socket.

    Returns:
        True when the peer has this user's uid, or when peer credentials aren't supported.
    """
    getuid = getattr(os, "getuid", None)
    cred = getattr(socket, "SO_PEERCRED", None)
    if getuid is None or cred is None:
        return True
    size = struct.calcsize("iII")  # pragma: no mutate, equivalent: i and I are both 4 bytes
    raw = conn.getsockopt(socket.SOL_SOCKET, cred, size)
    _, uid, _ = struct.unpack("iII", raw)  # pragma: no mutate, equivalent: pid/gid are discarded
    return uid == getuid()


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


def batch_socket() -> Path:
    """The socket of a batch's shared worker: one for each batch runner's process.

    Returns:
        A path next to :func:`default_socket`, with this process's id in its name.

    Examples:
        >>> monkeypatch = getfixture("monkeypatch")
        >>> monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/7")
        >>> monkeypatch.setattr(os, "getpid", lambda: 42)
        >>> batch_socket()
        PosixPath('/run/user/7/openinterpretability-worker-42.sock')
    """
    return default_socket().with_name(f"openinterpretability-worker-{os.getpid()}.sock")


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


def forward(path: str, argv: list[str]) -> int | None:
    """Send the command to the worker at ``path``, print its output, and return its code.

    Args:
        path: The worker's socket.
        argv: The arguments after the program's name.

    Returns:
        The command's exit code, or None if the worker can't be reached.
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
    with client:
        if not _own_peer(client):
            return None
        request = {"argv": argv, "cwd": os.getcwd(), "env": dict(os.environ)}
        client.sendall((json.dumps(request) + "\n").encode())
        # Python coerces a C locale to UTF-8 (PEP 538), so the default is UTF-8 here too.
        reader = client.makefile("r", encoding="utf-8")  # pragma: no mutate, equivalent
        for line in reader:
            message = json.loads(line)
            if "exit" in message:
                return message["exit"]
            stream = sys.stdout if "out" in message else sys.stderr
            stream.write(message.get("out", message.get("err", "")))
            stream.flush()
    print(f"error: the worker at {path} stopped before the command finished", file=sys.stderr)
    return 1


def main() -> None:
    """The console entry point: forward a model step to the worker if one runs, else run here.

    Raises:
        SystemExit: A forwarded command finished, with its exit code.
    """
    argv = sys.argv[1:]
    path = os.environ.get(WORKER_ENV)
    if path and command_of(argv) in FORWARDED:
        code = forward(path, argv)
        if code is not None:
            raise SystemExit(code)
        print(f"note: no worker at {path}; running here.", file=sys.stderr)
    from openinterpretability.cli import main as run_here

    run_here()
