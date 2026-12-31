"""On-disk cache of the Parquet data that ``open-interpretability corpus`` reads from the Hub.

A file at a dataset commit never changes, so an entry can't go stale. The cache keeps only
paths that name a full commit hash, as ``_read_globs`` in :mod:`openinterpretability.corpora.corpus`
writes them. It stores each file's row-group count, and each row group's columns.

A repeat of a build reads almost nothing from row groups on the Hub, for example
``open-interpretability corpus --same-as``. A build with a new seed reads other row groups, so it
saves little. A cache failure never fails a build: the code reads the Hub instead. Once
the cache outgrows its size cap, the least recently used entries go.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openinterpretability.core.runtime.cache_dirs import cache_root

ENV = "OPENINTERPRETABILITY_CORPUS_CACHE"  # cache directory, or "off"
SIZE_ENV = "OPENINTERPRETABILITY_CORPUS_CACHE_GB"
DEFAULT_GB = 5.0  # a 500-document build stores about 100 MB at most
_PINNED = re.compile(r"@[0-9a-f]{40}/")


class ParquetCache:
    """The cache under ``root``, capped at ``max_bytes``.

    Args:
        root: Directory that holds cached row-group counts and Parquet files.
        max_bytes: Maximum cache size in bytes. When ``None``, reads :data:`SIZE_ENV`
            in gigabytes (default :data:`DEFAULT_GB`).
    """

    def __init__(self, root: Path, max_bytes: int | None = None) -> None:
        self.root = Path(root)
        if max_bytes is None:
            max_bytes = int(float(os.environ.get(SIZE_ENV, DEFAULT_GB)) * 1e9)
        self.max_bytes = max_bytes

    @classmethod
    def default(cls) -> ParquetCache | None:
        """The cache at the default location, or ``None`` when caching is off.

        Returns:
            A :class:`ParquetCache` rooted at the default cache folder, or ``None`` when off.

        Examples:
            >>> getfixture("monkeypatch").setenv(ENV, "off")
            >>> ParquetCache.default() is None
            True
        """
        root = cache_root(ENV, "corpora")
        return None if root is None else cls(root)

    def row_groups(self, fs, path: str) -> int:
        """Return how many row groups the file at ``path`` has.

        Args:
            fs: Filesystem used to open ``path`` when the count is not cached.
            path: Pinned Parquet file path on ``fs``.

        Returns:
            Number of row groups in the Parquet file at ``path``.

        Examples:
            >>> from types import SimpleNamespace
            >>> tmp = getfixture("tmp_path")
            >>> pq_path = tmp / "sample.parquet"
            >>> pq.write_table(pa.table({"text": ["a", "b"]}), pq_path, row_group_size=1)
            >>> cache = ParquetCache(tmp / "cache")
            >>> cache.row_groups(SimpleNamespace(open=open), str(pq_path))
            2
        """
        entry = self.root / f"{_key(path)}.groups"
        with suppress(OSError, ValueError):
            count = int(entry.read_bytes())
            os.utime(entry)
            return count
        count = _remote_row_groups(fs, path)
        self._store(entry, lambda tmp: tmp.write_bytes(str(count).encode()))
        return count

    def read(self, fs, path: str, group: int, columns: Sequence[str]) -> pa.Table:
        """Return ``columns`` of one row group of the file at ``path``.

        Args:
            fs: Filesystem used to read ``path`` on a cache miss.
            path: Pinned Parquet file path on ``fs``.
            group: Zero-based row-group index to read.
            columns: Column names to load from that row group.

        Returns:
            Arrow table holding ``columns`` from row group ``group``.

        Examples:
            >>> from types import SimpleNamespace
            >>> tmp = getfixture("tmp_path")
            >>> pq_path = tmp / "sample.parquet"
            >>> pq.write_table(pa.table({"text": ["a", "b"]}), pq_path, row_group_size=1)
            >>> cache = ParquetCache(tmp / "cache")
            >>> cache.read(SimpleNamespace(open=open), str(pq_path), 1, ["text"]).to_pydict()
            {'text': ['b']}
        """
        entry = self.root / f"{_key(path, str(group), *columns)}.parquet"
        with suppress(OSError, pa.ArrowInvalid):
            table = pq.read_table(entry)
            os.utime(entry)
            return table
        table = _remote_read(fs, path, group, columns)
        self._store(entry, lambda tmp: pq.write_table(table, tmp, compression="zstd"))
        return table

    def entries(self) -> list[Path]:
        """Every entry, least recently used first.

        Returns:
            Cached file paths sorted from oldest to newest modification time.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> (tmp / "a.groups").write_bytes(b"1")
            1
            >>> [p.name for p in ParquetCache(tmp).entries()]
            ['a.groups']
        """
        found = []
        for path in self.root.glob("*"):
            with suppress(OSError):  # another build can evict it during this loop
                found.append((path.stat().st_mtime, path))
        return [path for _, path in sorted(found)]

    def size(self, entries: Sequence[Path] | None = None) -> int:
        """Return the bytes that ``entries`` use, by default the whole cache.

        Args:
            entries: Cache files to sum. When ``None``, sums every entry under ``root``.

        Returns:
            Total size in bytes across ``entries``.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> (tmp / "a.groups").write_bytes(b"123")
            3
            >>> ParquetCache(tmp).size()
            3
        """
        total = 0
        for path in self.entries() if entries is None else entries:
            with suppress(OSError):
                total += path.stat().st_size
        return total

    def evict(self, keep: Path | None = None) -> None:
        """Delete least recently used entries until the cache fits its cap.

        Args:
            keep: Newly written entry path to spare from eviction even if it exceeds the cap.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> a = tmp / "a.groups"
            >>> _ = a.write_bytes(b"12345")
            >>> cache = ParquetCache(tmp, max_bytes=2)
            >>> cache.evict()
            >>> cache.entries()
            []
        """
        entries = self.entries()
        total = self.size(entries)
        for path in entries:
            if total <= self.max_bytes:
                return
            if path != keep:
                total -= self.size([path])
                path.unlink(missing_ok=True)

    def clear(self) -> int:
        """Delete every entry and return how many there were.

        Returns:
            Number of cache entries removed.

        Examples:
            >>> tmp = getfixture("tmp_path")
            >>> _ = (tmp / "a.groups").write_bytes(b"1")
            >>> ParquetCache(tmp).clear()
            1
        """
        entries = self.entries()
        for path in entries:
            path.unlink(missing_ok=True)
        return len(entries)

    def _store(self, entry: Path, write) -> None:
        """Write ``entry`` through a temporary file, so a concurrent read never sees part of it.

        Args:
            entry: Final cache file path to create or replace.
            write: Callable that receives the temporary file path and writes its contents.
        """
        tmp = entry.with_name(f"{entry.name}.{secrets.token_hex(4)}.tmp")
        with suppress(OSError):
            self.root.mkdir(parents=True, exist_ok=True)
            try:
                write(tmp)
                tmp.replace(entry)
            finally:
                tmp.unlink(missing_ok=True)
            self.evict(keep=entry)


def row_groups(fs, path: str) -> int:
    """Return how many row groups the file has, through the cache if ``path`` is pinned.

    Args:
        fs: Filesystem used to inspect ``path`` on a cache miss or unpinned path.
        path: Parquet file path on ``fs``.

    Returns:
        Number of row groups in the Parquet file at ``path``.

    Examples:
        >>> from types import SimpleNamespace
        >>> pq_path = getfixture("tmp_path") / "sample.parquet"
        >>> pq.write_table(pa.table({"text": ["a", "b"]}), pq_path, row_group_size=1)
        >>> row_groups(SimpleNamespace(open=open), str(pq_path))
        2
    """
    cache = _cache_for(path)
    return cache.row_groups(fs, path) if cache else _remote_row_groups(fs, path)


def read_row_group(fs, path: str, group: int, columns: Sequence[str]) -> pa.Table:
    """Return ``columns`` of one row group, through the cache if ``path`` is pinned.

    Args:
        fs: Filesystem used to read ``path`` on a cache miss or unpinned path.
        path: Parquet file path on ``fs``.
        group: Zero-based row-group index to read.
        columns: Column names to load from that row group.

    Returns:
        Arrow table holding ``columns`` from row group ``group``.

    Examples:
        >>> from types import SimpleNamespace
        >>> pq_path = getfixture("tmp_path") / "sample.parquet"
        >>> pq.write_table(pa.table({"text": ["a", "b"]}), pq_path, row_group_size=1)
        >>> read_row_group(SimpleNamespace(open=open), str(pq_path), 0, ["text"]).to_pydict()
        {'text': ['a']}
    """
    cache = _cache_for(path)
    return cache.read(fs, path, group, columns) if cache else _remote_read(fs, path, group, columns)


def _cache_for(path: str) -> ParquetCache | None:
    """Return the default cache when ``path`` pins a 40-hex commit, else ``None``.

    Args:
        path: Parquet file path to check for a pinned commit hash.
    """
    return ParquetCache.default() if _PINNED.search(path) else None


def _key(*parts: str) -> str:
    """Return the SHA-256 hex key that identifies a cache entry from ``parts``.

    Args:
        *parts: Null-separated components such as file path, row-group index, and columns.
    """
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _remote_row_groups(fs, path: str) -> int:
    """Read the row-group count directly from ``path`` on ``fs``.

    Args:
        fs: Filesystem used to open ``path``.
        path: Parquet file path on ``fs``.
    """
    with fs.open(path, "rb") as fh:
        return pq.ParquetFile(fh).num_row_groups


def _remote_read(fs, path: str, group: int, columns: Sequence[str]) -> pa.Table:
    """Read ``columns`` of one row group directly from ``path`` on ``fs``.

    Args:
        fs: Filesystem used to open ``path``.
        path: Parquet file path on ``fs``.
        group: Zero-based row-group index to read.
        columns: Column names to load from that row group.
    """
    with fs.open(path, "rb") as fh:
        return pq.ParquetFile(fh).read_row_group(group, columns=list(columns))
