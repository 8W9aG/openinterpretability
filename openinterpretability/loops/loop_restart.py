"""Restart ``open-interpretability loop`` when packages or code change under it (#13535, #15144).

The loop is one long process, and it imports model code lazily. An upgrade of the virtual
environment while the loop runs leaves the old modules in memory. The modules that the
process imports later come from the new files, so two library versions mix.
On 2026-12-15 this made every new-architecture scan fail with ``create_causal_mask() got an
unexpected keyword argument 'cache'``. When ``reset()`` advances the worktree to a newer
``origin/main`` that changes package code or dependencies, older code in memory cannot
validate newer records (#15144). The loop records installed versions and the loaded code
tree at startup. It checks them before drawing and restarts when either differs.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

DONE_ENV = "OPENINTERPRETABILITY_LOOP_DONE"  # experiments finished before the restart
_DEPS_PATHS = ("pyproject.toml", "uv.lock")
_ACTIVE: list[Watch] = []  # watch active while an iteration runs reset() (#15144)


class RestartNeeded(Exception):
    """Raised after ``reset()`` when ``origin/main`` updated code and the loop must restart."""


def installed() -> frozenset[tuple[str, str]]:
    """Find the installed distributions.

    Returns:
        The ``(name, version)`` pair of each one, with the name in lower case.

    >>> all(name == name.lower() for name, _ in installed())
    True
    """
    return frozenset(
        (dist.metadata["Name"].lower(), dist.version)
        for dist in metadata.distributions()
        if dist.metadata["Name"]  # a broken install can have no name
    )


def changed(before: frozenset, after: frozenset) -> list[str]:
    """Find the packages that differ between two lists from :func:`installed`.

    Args:
        before: The pairs from :func:`installed` at the loop's start.
        after: The pairs from :func:`installed` now.

    Returns:
        The sorted names whose version changed, or that were added or removed.

    >>> changed(frozenset({("torch", "2.9"), ("tqdm", "4")}), frozenset({("torch", "3.0")}))
    ['torch', 'tqdm']
    """
    return sorted({name for name, _ in before ^ after})


def _git_object(root: Path, spec: str) -> str | None:
    """Git object hash for ``spec`` in ``root``, or ``None`` when missing.

    Args:
        root: Checkout directory to query with ``git rev-parse``.
        spec: Revision and path specification such as ``HEAD:openinterpretability``.

    Returns:
        The stripped git object hash, or ``None`` if ``spec`` cannot be resolved.
    """
    done = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", spec],
        capture_output=True,
        text=True,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def code_state(root: Path) -> tuple[str, tuple[str | None, ...]] | None:
    """Git hashes of ``openinterpretability/`` and dependency manifests at ``HEAD`` in ``root``.

    Args:
        root: Checkout directory to inspect.

    Returns:
        ``(package_tree_hash, (pyproject_hash, lock_hash))``, or ``None`` outside a checkout.

    >>> code_state(Path("does-not-exist")) is None
    True
    """
    package = _git_object(root, "HEAD:openinterpretability")
    if package is None:
        return None
    deps = tuple(_git_object(root, f"HEAD:{name}") for name in _DEPS_PATHS)
    return package, deps


def _source_root() -> Path:
    """Repository root of the currently imported ``openinterpretability`` package.

    Returns:
        The parent directory of the imported ``openinterpretability`` package folder.
    """
    return Path(__file__).resolve().parents[2]


def done_before() -> int:
    """Read the count that :func:`reexec` left, and remove it from the environment.

    Returns:
        The experiments that the process before the restart finished, or 0.

    >>> os.environ[DONE_ENV] = "3"
    >>> done_before(), done_before()
    (3, 0)
    """
    return int(os.environ.pop(DONE_ENV, "0") or 0)


@dataclass
class Watch:
    """The installed packages and code state at the loop's start, and whether to restart.

    ``run_loop`` sets it as ``loop.watch``. A loop with no ``watch`` attribute does no check.
    """

    versions: frozenset = field(default_factory=lambda: installed())  # looked up at each call
    restart: bool = False
    worktree: Path | None = None
    source_root: Path | None = None
    code: tuple[str, tuple[str | None, ...]] | None = None
    sync: bool = False

    @classmethod
    def for_worktree(cls, worktree: Path) -> Watch:
        """Build a watch recording installed packages and the loaded code tree (#15144).

        Args:
            worktree: The loop's worktree that ``reset()`` advances to ``origin/main``.

        Returns:
            A :class:`Watch` bound to ``worktree`` and the imported package's source root.

        >>> Watch.for_worktree(Path(".")).worktree == Path(".").resolve()
        True
        """
        root = _source_root()
        return cls(worktree=worktree.resolve(), source_root=root, code=code_state(root))

    def due(self) -> bool:
        """Compare the installed packages with ``versions``, and print the change once.

        Returns:
            True when the packages changed since the start, so the loop must start again.

        >>> Watch(installed()).due()
        False
        """
        if not self.restart and (names := changed(self.versions, installed())):
            print(f"Restarting: installed packages changed ({', '.join(names)}).", flush=True)
            self.restart = True
        return self.restart


@contextmanager
def watching(watch: Watch | None):
    """Register ``watch`` so ``reset()`` checks for code updates before the draw (#15144).

    Args:
        watch: Active :class:`Watch` for the loop, or ``None`` when restarting is off.

    Yields:
        Nothing. The iteration runs inside.

    >>> with watching(Watch(frozenset())):
    ...     check_code() is None
    True
    """
    if watch is None:
        yield
        return
    _ACTIVE.append(watch)
    try:
        yield
    finally:
        _ACTIVE.pop()


def check_code() -> None:
    """Raise :class:`RestartNeeded` when the active watch's worktree has newer code (#15144).

    Raises:
        RestartNeeded: The worktree's ``HEAD`` differs from the code loaded at startup.

    >>> check_code() is None
    True
    """
    if not _ACTIVE:
        return
    watch = _ACTIVE[-1]
    if watch.worktree is None or watch.code is None:
        return
    after = code_state(watch.worktree)
    if after is None or after == watch.code:
        return
    watch.restart = True
    watch.sync = after[1] != watch.code[1] or watch.source_root != watch.worktree
    raise RestartNeeded("origin/main updated code")


def _command_for_cwd(argv: list[str]) -> tuple[str, list[str]]:
    """Executable and argv to re-exec, switching to ``cwd``'s ``.venv`` when different (#15144).

    Args:
        argv: Original command arguments after the Python executable (``sys.orig_argv[1:]``).

    Returns:
        ``(executable, full_argv)`` ready for ``os.execv``.
    """
    exe = sys.executable
    args = list(argv)
    venv_bin = Path.cwd() / ".venv" / "bin"
    candidate = venv_bin / "python"
    if candidate.exists() and Path(exe).parent.resolve() != venv_bin.resolve():
        exe = str(candidate)
        if args and Path(args[0]).parent.name == "bin":
            script = venv_bin / Path(args[0]).name
            if script.exists():
                args[0] = str(script)
    return exe, [exe, *args]


def restart_if_due(loop) -> None:
    """Run the command again when the loop stopped for a package or code change.

    Args:
        loop: The finished :class:`~openinterpretability.loops.experiment_loop.Loop`.

    >>> from types import SimpleNamespace
    >>> restart_if_due(SimpleNamespace(watch=Watch(frozenset()), done=1))  # not due: no restart
    """
    if (watch := getattr(loop, "watch", None)) is not None and watch.restart:
        if watch.sync and watch.worktree is not None:
            subprocess.run(["uv", "sync", "--quiet"], cwd=watch.worktree, check=False)
        reexec(loop.done)


def reexec(done: int) -> None:
    """Replace this process with the same command, and carry ``done`` over.

    ``sys.orig_argv`` keeps the ``python -m`` and console-script forms of the command.
    When the current working directory has its own ``.venv`` different from the running
    interpreter's, execution switches into that ``.venv`` (#15144).

    Args:
        done: Experiments finished so far, so that ``--max N`` still holds.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ[DONE_ENV] = str(done)
    exe, argv = _command_for_cwd(sys.orig_argv[1:])
    os.execv(exe, argv)  # noqa: S606 (this command)
