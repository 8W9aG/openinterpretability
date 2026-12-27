"""A bound on the macOS cache of Core ML models that are compiled for the ANE (#7552).

When a Python process loads a Core ML model on the ANE, macOS compiles it and keeps the
result in :func:`bundle_cache`. macOS doesn't remove these bundles. On 2026-11-28 the
folder held 377 GB. :func:`bound` runs at the start of an ANE scan. When the folder is
larger than its limit, it removes the bundles that no process used in the last days.

The folder's layout belongs to macOS, so the rule depends on no layout. A folder whose
newest file is older than the cutoff goes whole. A folder with a newer file stays, and
the rule looks inside it. So a bundle goes whole or not at all.
"""

from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

GB_ENV = "OPENINTERPRETABILITY_E5_CACHE_GB"
DAYS_ENV = "OPENINTERPRETABILITY_E5_CACHE_DAYS"
DEFAULT_GB = 20.0
DEFAULT_DAYS = 2.0
_bounded = False  # True once this process ran the bound


def bundle_cache() -> Path:
    """The folder where macOS keeps the models that it compiled for Python processes.

    Returns:
        ``~/Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache``.

    >>> bundle_cache().name
    'com.apple.e5rt.e5bundlecache'
    """
    return Path.home() / "Library/Caches/org.python.python/com.apple.e5rt.e5bundlecache"


def _walk(folder: Path):
    """Yield ``os.lstat`` of ``folder`` and of each path in it, at all depths.

    Args:
        folder: The folder to walk. Links are not followed.
    """
    yield folder.lstat()
    for top, dirs, files in os.walk(folder):
        for name in dirs + files:
            yield (Path(top) / name).lstat()


def size(folder: Path) -> int:
    """The bytes of the files in ``folder``, at all depths.

    Args:
        folder: The folder to measure.

    Returns:
        The total size, in bytes.

    >>> folder = getfixture("tmp_path")
    >>> _ = (folder / "a").write_bytes(b"123")
    >>> size(folder)
    3
    """
    return sum(info.st_size for info in _walk(folder) if stat.S_ISREG(info.st_mode))


def prune(folder: Path, max_bytes: int, days: float, now: float | None = None) -> list[Path]:
    """Remove the old bundles in ``folder``, when it is larger than ``max_bytes``.

    Args:
        folder: The cache folder. A missing folder is left as it is.
        max_bytes: The size at which old bundles go.
        days: A bundle with no file newer than this many days is old.
        now: The current time, in seconds since the epoch. Default: the clock.

    Returns:
        The folders that were removed.

    >>> old = getfixture("tmp_path") / "old"
    >>> _ = old.mkdir(), (old / "m").write_bytes(b"1")
    >>> prune(old.parent, 0, 2, now=time.time() + 3e5) == [old]
    True
    """
    if not folder.is_dir() or size(folder) <= max_bytes:
        return []
    cutoff = (time.time() if now is None else now) - days * 86400
    gone: list[Path] = []
    pending = [folder]
    while pending:
        for child in sorted(pending.pop().iterdir()):
            if child.is_symlink() or not child.is_dir():
                continue
            if max(info.st_mtime for info in _walk(child)) < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                gone.append(child)
            else:
                pending.append(child)
    return gone


def bound() -> list[Path]:
    """Run :func:`prune` on :func:`bundle_cache` once in this process.

    The limit is ``$OPENINTERPRETABILITY_E5_CACHE_GB`` (default 20), and the age is
    ``$OPENINTERPRETABILITY_E5_CACHE_DAYS`` (default 2).

    Returns:
        The folders that were removed. A later call removes nothing.

    Examples:
        >>> from openinterpretability.harness.ane import bundles
        >>> patch, folder = getfixture("monkeypatch"), getfixture("tmp_path")
        >>> patch.setattr(bundles, "_bounded", False)
        >>> patch.setattr(bundles, "bundle_cache", lambda: folder)
        >>> bound()  # an empty cache is under the limit
        []
    """
    global _bounded
    if _bounded:
        return []
    _bounded = True
    gb = float(os.environ.get(GB_ENV) or DEFAULT_GB)
    days = float(os.environ.get(DAYS_ENV) or DEFAULT_DAYS)
    return prune(bundle_cache(), int(gb * 2**30), days)
