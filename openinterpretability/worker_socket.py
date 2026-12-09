"""Socket path and ownership checks for :mod:`openinterpretability.model_worker`."""

from __future__ import annotations

import hashlib
import os
import socket
import stat
import struct
import tempfile
from pathlib import Path

MAX_SOCKET_PATH = 104  # bytes: the smallest limit of a Unix socket's path (macOS); Linux allows 107


def _temp_dir_path(base: str) -> Path:
    """Return the user-only subfolder path under ``base`` without creating it.

    Args:
        base: The system's temp folder.

    Returns:
        ``base / oi-<uid>`` on POSIX, or ``base`` when ``os.getuid`` is absent.
    """
    getuid = getattr(os, "getuid", None)
    return Path(base) if getuid is None else Path(base) / f"oi-{getuid()}"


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


def _ensure_socket_dir(path: Path) -> None:
    """Create and verify the private temp folder when ``path`` lives inside it.

    Args:
        path: The socket path that :func:`openinterpretability.model_worker.serve` binds.
    """
    base = tempfile.gettempdir()
    if path.parent == _temp_dir_path(base):
        _private_temp_dir(base)


def default_socket(checkout: Path | None = None) -> Path:
    """The worker's default socket: in the user's runtime folder, else a private temp folder.

    Args:
        checkout: A checkout of the repository, for a socket of its own. Two loops in two
            worktrees then don't share one worker. None for an interactive user's socket.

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
        >>> default_socket().parent.parent == Path(__import__("tempfile").gettempdir())
        True
    """
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    folder = Path(runtime) if runtime else _temp_dir_path(tempfile.gettempdir())
    if checkout is None:
        return folder / "openinterpretability-worker.sock"
    digest = hashlib.sha256(str(checkout.resolve()).encode()).hexdigest()[:8]
    return folder / f"openinterpretability-worker-{digest}.sock"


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


def own_socket(path: str) -> bool:
    """Whether ``path`` is a socket that this user owns, with no group or other access.

    The client sends its whole environment to the worker, so it must reach only this
    user's own worker. The worker binds its socket with mode 0600.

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
