"""Persistent SQLite cache of slimmed experiment records (#7005).

Each experiment JSON under ``wiki/experiments/`` averages ~187 KB on disk, mostly
evidence fields that :class:`~openinterpretability.builder.archive.slim.SlimArchive` drops right
after loading. Re-validating 5,000+ full JSON records takes over two minutes per cold CLI
start. :class:`SlimDiskCache` stores the slimmed JSON and full-submission claim hash keyed
by ``(resolved_path, mtime_ns, size, ino)``. Unchanged files then validate only their slim
representation (~15-25 KB) instead of their full evidence payload.

The claim and the slim JSON depend on the code as well as on the file. A new field in the
submission changes the claim of every record (#11514). So each stored row also keeps the
:func:`fingerprint` of the code that made it. A read uses only the rows of the current
code. Without this, a record cached before such a change keeps its old claim. A re-review
cached after it then looks like a new hypothesis, and an old VERIFIED stays standing.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import sqlite3
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.core.errata import covering
from openinterpretability.core.legacy_names import cache_base
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.builder.archive.slim import SlimArchive

SLIM_CACHE_ENV = "OPENINTERPRETABILITY_SLIM_CACHE"
CACHE_FILENAME = "slim-records-v3.sqlite"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS slim_records (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    ino INTEGER NOT NULL,
    sha256 TEXT NOT NULL
)
"""
_BLOB_SCHEMA = """
CREATE TABLE IF NOT EXISTS slim_blobs (
    sha256 TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    claim TEXT NOT NULL,
    slim_json BLOB NOT NULL
)
"""
_SELECT = (
    "SELECT r.path, r.mtime_ns, r.size, r.ino, b.claim, b.slim_json "
    "FROM slim_records r JOIN slim_blobs b ON r.sha256 = b.sha256 "
    "WHERE r.path >= ? AND r.path < ? AND b.fingerprint = ?"
)
_SELECT_BLOB = "SELECT claim, slim_json FROM slim_blobs WHERE sha256 = ? AND fingerprint = ?"
_UPSERT = "INSERT OR REPLACE INTO slim_records VALUES (?, ?, ?, ?, ?)"
_UPSERT_BLOB = "INSERT OR REPLACE INTO slim_blobs VALUES (?, ?, ?, ?)"

Stamp = tuple[int, int, int]
Row = tuple[int, int, int, str, bytes]


def cache_path() -> Path | None:
    """Return the SQLite slim-cache path, or None when disabled through env var.

    Returns:
        Path to the SQLite cache file, or None when ``OPENINTERPRETABILITY_SLIM_CACHE``
        is empty or ``"0"``.

    Examples:
        >>> import os
        >>> old = os.environ.get(SLIM_CACHE_ENV)
        >>> os.environ[SLIM_CACHE_ENV] = "0"
        >>> cache_path() is None
        True
        >>> _ = os.environ.pop(SLIM_CACHE_ENV) if old is None else os.environ.__setitem__(
        ...     SLIM_CACHE_ENV, old
        ... )
    """
    raw = os.environ.get(SLIM_CACHE_ENV)
    if raw is not None:
        stripped = raw.strip()
        return Path(stripped) if stripped and stripped != "0" else None
    return cache_base() / CACHE_FILENAME


@functools.cache
def fingerprint() -> str:
    """Return a hash of the code that decides a cached row's claim and slim JSON (#11514).

    The hash covers the JSON schema of :class:`AuditRecord`. It also covers the source of
    :func:`~.tree.claim_of` and of the :mod:`~.slim` module. A row that other code made
    does not match. So the record is parsed again. The blob key stays the file's SHA-256.
    So a new row replaces the old one, and the file does not grow with each change.

    Returns:
        The SHA-256 hex digest.

    Examples:
        >>> len(fingerprint()), fingerprint() == fingerprint()
        (64, True)
    """
    from openinterpretability.builder.archive import slim
    from openinterpretability.builder.registry.tree import claim_of

    schema = json.dumps(AuditRecord.model_json_schema(), sort_keys=True)
    parts = (schema, inspect.getsource(claim_of), inspect.getsource(slim))
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _prefix_bounds(root: Path) -> tuple[str, str]:
    """Return half-open B-tree range bounds matching every path strictly inside ``root``.

    Args:
        root: Directory whose descendants should be queried.

    Returns:
        ``(low, high)`` string bounds for ``path >= low AND path < high``.
    """
    low = str(root.resolve()) + os.sep
    return low, low[:-1] + chr(ord(low[-1]) + 1)


class SlimDiskCache:
    """Persistent WAL-mode SQLite cache for :class:`SlimArchive`."""

    def __init__(self, conn: sqlite3.Connection | None):
        """Wrap an optional open SQLite connection.

        Args:
            conn: Open SQLite connection, or None for a transparent no-op cache.
        """
        self._conn = conn
        self._pending: list[tuple[str, int, int, int, str]] = []
        self._pending_blobs: list[tuple[str, str, str, bytes]] = []

    @property
    def active(self) -> bool:
        """True when backed by an open SQLite connection.

        Examples:
            >>> SlimDiskCache(None).active
            False
        """
        return self._conn is not None

    @classmethod
    def open(cls, path: Path | None = None) -> SlimDiskCache:
        """Open the SQLite slim cache, falling back to a no-op cache on error.

        Args:
            path: Explicit SQLite path, or None to use :func:`cache_path`.

        Returns:
            An open :class:`SlimDiskCache` (inactive if disabled or unwritable).

        Examples:
            >>> with SlimDiskCache.open(Path(getfixture("tmp_path")) / "s.sqlite") as cache:
            ...     cache.active
            True
        """
        target = cache_path() if path is None else path
        if target is None:
            return cls(None)
        try:
            # WAL mode with a busy timeout allows concurrent CLI processes to share one DB.
            target.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(target, timeout=30.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(_SCHEMA)
            conn.execute(_BLOB_SCHEMA)
            return cls(conn)
        except (OSError, sqlite3.Error):
            return cls(None)

    @classmethod
    def for_keep(cls, keep) -> SlimDiskCache:
        """Open the disk cache when ``keep`` is a :class:`SlimArchive`, else a no-op cache.

        Args:
            keep: The ``keep`` callback passed to ``load_archive_paths``.

        Returns:
            An open :class:`SlimDiskCache` for :class:`SlimArchive`, else an inactive cache.

        Examples:
            >>> SlimDiskCache.for_keep(None).active
            False
        """
        from openinterpretability.builder.archive.slim import SlimArchive

        return cls.open() if isinstance(keep, SlimArchive) else cls(None)

    def read_record(
        self,
        path: Path,
        stamp: Stamp | None,
        keep,
        rows: dict[str, Row],
    ) -> AuditRecord:
        """Load one record (:meth:`_read`), then let a build's archive trim what it holds.

        Args:
            path: Experiment JSON path.
            stamp: Current ``(mtime_ns, size, ino)`` of ``path``, or None.
            keep: The ``keep`` callback passed to ``load_archive_paths``.
            rows: Preloaded rows from :meth:`preload`.

        Returns:
            The loaded (and optionally slimmed) :class:`AuditRecord`.
        """
        from openinterpretability.builder.archive.build_archive import BuildArchive

        held = self._read(path, stamp, keep, rows)
        if isinstance(keep, BuildArchive):
            return keep._retain(held)  # after the cache kept it (#4805)
        return held

    def _read(
        self,
        path: Path,
        stamp: Stamp | None,
        keep,
        rows: dict[str, Row],
    ) -> AuditRecord:
        """Load one record from the slim cache if valid, else parse ``path`` and cache it.

        Args:
            path: Experiment JSON path.
            stamp: Current ``(mtime_ns, size, ino)`` of ``path``, or None.
            keep: The ``keep`` callback passed to ``load_archive_paths``.
            rows: Preloaded rows from :meth:`preload`.

        Returns:
            The loaded (and optionally slimmed) :class:`AuditRecord`.
        """
        if self._conn is not None:
            cached = self.load(path, stamp, keep, rows)
            if cached is not None:
                return cached
        raw = path.read_bytes()
        digest = ""
        if self._conn is not None:
            digest = hashlib.sha256(raw).hexdigest()
            cached = self._load_blob(path, stamp, digest, keep)
            if cached is not None:
                return cached
        record = AuditRecord.model_validate_json(raw)
        held = keep(path, record) if keep else record
        if self._conn is not None:
            self.put(path, stamp, held, keep, digest=digest)
        return held

    def __enter__(self) -> SlimDiskCache:
        """Return self for ``with`` blocks.

        Returns:
            This cache instance.
        """
        return self

    def __exit__(self, *_exc) -> None:
        """Flush pending inserts and close the connection.

        Args:
            _exc: Exception tuple from the ``with`` block (unused).
        """
        self.close()

    def preload(self, root: Path) -> dict[str, Row]:
        """Bulk-load cached rows for every record under ``root`` that the current code made.

        A row with another :func:`fingerprint` is left out, so its record is parsed again.

        Args:
            root: Experiment directory (full archive or one model's subdirectory).

        Returns:
            Mapping from resolved file path string to ``(mtime_ns, size, ino, claim, json)``.

        Examples:
            >>> SlimDiskCache(None).preload(Path("records"))
            {}
        """
        if self._conn is None:
            return {}
        low, high = _prefix_bounds(root)
        try:
            cursor = self._conn.execute(_SELECT, (low, high, fingerprint()))
            return {row[0]: (row[1], row[2], row[3], row[4], row[5]) for row in cursor}
        except sqlite3.Error:
            return {}

    def _validate(
        self, path: Path, claim: str, payload: bytes, archive: SlimArchive
    ) -> AuditRecord | None:
        """Validate a cached slim JSON payload unless an erratum edits the record.

        Args:
            path: Experiment JSON path.
            claim: Cached full-submission claim hash.
            payload: Serialized slim JSON bytes.
            archive: Active :class:`~openinterpretability.builder.archive.slim.SlimArchive`.

        Returns:
            The validated slim :class:`AuditRecord`, or None on error or errata edit.
        """
        try:
            raw = payload if payload.startswith(b"{") else zlib.decompress(payload)
            held = AuditRecord.model_validate_json(raw)
        except (ValueError, zlib.error):
            return None
        # Errata that edit a record need the full JSON, so fall back to disk.
        if held.verdict is None or any(e.edits for e in covering(archive.errata, held)):
            return None
        archive.paths[id(held)], archive.claims[id(held)] = path, claim
        return held

    def _load_blob(
        self,
        path: Path,
        stamp: Stamp | None,
        digest: str,
        archive: SlimArchive,
    ) -> AuditRecord | None:
        """Look up a slim record by raw-file SHA-256 across worktrees (#7005).

        Args:
            path: Experiment JSON path in the current worktree.
            stamp: Current ``(mtime_ns, size, ino)`` of ``path``, or None.
            digest: SHA-256 hex digest of ``path``'s raw bytes.
            archive: Active :class:`~openinterpretability.builder.archive.slim.SlimArchive`.

        Returns:
            The validated slim :class:`AuditRecord`, or None on miss or error.
        """
        try:
            row = self._conn.execute(_SELECT_BLOB, (digest, fingerprint())).fetchone()
        except sqlite3.Error:
            return None
        if row is None:
            return None
        held = self._validate(path, row[0], row[1], archive)
        if held is not None and stamp is not None:
            # Backfill this worktree's path+stamp pointer so the next load skips read_bytes.
            self._pending.append((str(path.resolve()), stamp[0], stamp[1], stamp[2], digest))
        return held

    def load(
        self,
        path: Path,
        stamp: Stamp | None,
        archive: SlimArchive,
        rows: dict[str, Row],
    ) -> AuditRecord | None:
        """Return a cached slim record when ``path``'s file stamp matches and no erratum edits it.

        Args:
            path: Experiment JSON path.
            stamp: Current ``(mtime_ns, size, ino)`` of ``path``, or None.
            archive: Active :class:`~openinterpretability.builder.archive.slim.SlimArchive`.
            rows: Preloaded rows from :meth:`preload`.

        Returns:
            The validated slim :class:`AuditRecord`, or None on cache miss or errata edit.
        """
        if stamp is None:
            return None
        row = rows.get(str(path.resolve()))
        if row is None or row[:3] != stamp:
            return None
        return self._validate(path, row[3], row[4], archive)

    def put(
        self,
        path: Path,
        stamp: Stamp | None,
        held: AuditRecord,
        archive: SlimArchive,
        *,
        digest: str = "",
    ) -> None:
        """Queue a freshly slimmed record for batched persistence on :meth:`close`.

        Args:
            path: Experiment JSON path.
            stamp: Current ``(mtime_ns, size, ino)`` of ``path``, or None.
            held: Record returned by ``archive(path, full_record)``.
            archive: Active :class:`~openinterpretability.builder.archive.slim.SlimArchive`.
            digest: Optional raw-file SHA-256 hex digest for cross-worktree reuse.
        """
        if self._conn is None or stamp is None:
            return
        claim = archive.claims.get(id(held))
        if claim is None:
            return
        raw = held.model_dump_json().encode()
        key = digest or hashlib.sha256(raw).hexdigest()
        self._pending.append((str(path.resolve()), stamp[0], stamp[1], stamp[2], key))
        self._pending_blobs.append((key, fingerprint(), claim, zlib.compress(raw)))

    def close(self) -> None:
        """Commit queued rows in one transaction and close the SQLite connection.

        Examples:
            >>> c = SlimDiskCache(None)
            >>> c.close()
            >>> c.active
            False
        """
        if self._conn is None:
            return
        try:
            if self._pending:
                with self._conn:
                    if self._pending_blobs:
                        self._conn.executemany(_UPSERT_BLOB, self._pending_blobs)
                    self._conn.executemany(_UPSERT, self._pending)
        except sqlite3.Error:
            pass
        finally:
            self._pending.clear()
            self._pending_blobs.clear()
            self._conn.close()
            self._conn = None
