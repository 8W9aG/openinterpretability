"""Keep the registry columns that need a full record between builds (#14151).

The build holds most records slim (``slim.py``). The Parquet export needs a few columns
that a slim record lacks: ``record_json`` and the columns of the fields that
``slim.UNIT_PAGE_ONLY`` empties (``parquet_export.EVIDENCE_COLUMNS``). To get them, the
export loaded each record in full again. On a warm build that took about 190 s.

This cache keeps those columns for each record in one file in the cache folder. The key
of an entry is a hash of these values:

- the SHA-256 of the record file's bytes. A file stamp is not used, because a CI checkout
  gives each file a new change time;
- :func:`page_cache.code_fingerprint`, which covers the code and its packages;
- the takedowns, which change what the scrub removes;
- whether the export includes ``record_json``, and whether the build scrubbed the record.

The errata of a slim record are not in the key. A record that an erratum edits is never
slim (``slim.SlimArchive``), so the export always loads it in full.

After an export, :meth:`RowCache.prune` removes the entries that the export did not use.
``$OPENINTERPRETABILITY_ROW_CACHE`` moves the cache, and ``off`` turns it off.
"""

from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.core.runtime.cache_dirs import cache_root

if TYPE_CHECKING:
    from openinterpretability.builder.registry.tree import Experiment

CACHE_ENV = "OPENINTERPRETABILITY_ROW_CACHE"
CACHE_NAME = "registry-rows-v1"


class RowCache:
    """The evidence columns of each record from earlier exports, one file per entry."""

    def __init__(self, folder: Path) -> None:
        """Use the cache in ``folder``.

        Args:
            folder: The cache folder. It is made if missing.
        """
        self.folder = folder
        self.used: set[str] = set()  # the keys that this export read or wrote
        self._static: str | None = None
        folder.mkdir(parents=True, exist_ok=True)

    @classmethod
    def open(cls) -> RowCache | None:
        """Return the build's row cache, or None when the cache is off.

        Returns:
            The cache in ``$OPENINTERPRETABILITY_ROW_CACHE``, else in ``registry-rows-v1``
            in the project cache. None when the variable is empty, ``0``, ``off`` or
            ``false``.

        Examples:
            >>> import os
            >>> old = os.environ.get(CACHE_ENV)
            >>> os.environ[CACHE_ENV] = "off"
            >>> RowCache.open() is None
            True
            >>> _ = os.environ.pop(CACHE_ENV) if old is None else os.environ.__setitem__(
            ...     CACHE_ENV, old
            ... )
        """
        folder = cache_root(CACHE_ENV, CACHE_NAME)
        return cls(folder) if folder else None

    def _static_part(self) -> str:
        """Return the hash of the code and the takedowns, the same for each entry."""
        if self._static is None:
            from labinacan.site.takedowns import active_hashes

            from openinterpretability.builder.page_cache import code_fingerprint

            parts = [code_fingerprint(), *sorted(active_hashes())]
            self._static = hashlib.sha256("\0".join(parts).encode()).hexdigest()
        return self._static

    def key(self, e: Experiment, with_json: bool) -> str:
        """Return the key of ``e``'s entry, from its record file and the module's values.

        Args:
            e: An experiment that holds a slim record, so ``e.source`` is its file.
            with_json: When ``True``, the entry includes ``record_json``.

        Returns:
            The SHA-256 hex digest.

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> from types import SimpleNamespace
            >>> with TemporaryDirectory() as folder:
            ...     source = Path(folder) / "r.json"
            ...     _ = source.write_text("{}")
            ...     rows = RowCache(Path(folder) / "rows")
            ...     rows._static = "code"
            ...     e = SimpleNamespace(source=source, scrubbed=True)
            ...     len(rows.key(e, True)), rows.key(e, True) == rows.key(e, False)
            (64, False)
        """
        with Path(e.source).open("rb") as f:
            content = hashlib.file_digest(f, hashlib.sha256).hexdigest()
        flags = f"json={bool(with_json)} scrubbed={bool(e.scrubbed)}"
        return hashlib.sha256(f"{self._static_part()}\0{content}\0{flags}".encode()).hexdigest()

    def _file(self, key: str) -> Path:
        """Return the file of the entry ``key``.

        Args:
            key: An entry's key.
        """
        return self.folder / f"{key}.json.z"

    def get(self, key: str) -> dict | None:
        """Return the columns of the entry ``key``, or None when the cache does not hold it.

        Args:
            key: The entry's key (:meth:`key`).

        Returns:
            Each evidence column's value, or None.

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> with TemporaryDirectory() as folder:
            ...     RowCache(Path(folder)).get("absent") is None
            True
        """
        try:
            found = json.loads(zlib.decompress(self._file(key).read_bytes()))
        except (OSError, ValueError, zlib.error):
            return None
        self.used.add(key)
        return found

    def put(self, key: str, columns: dict) -> None:
        """Keep ``columns`` as the entry ``key``.

        Args:
            key: The entry's key (:meth:`key`).
            columns: Each evidence column's value (``parquet_export.evidence_columns``).

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> with TemporaryDirectory() as folder:
            ...     rows = RowCache(Path(folder))
            ...     rows.put("k", {"token_r2": 0.25})
            ...     rows.get("k"), rows.used
            ({'token_r2': 0.25}, {'k'})
        """
        path = self._file(key)
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        try:
            part.write_bytes(zlib.compress(json.dumps(columns).encode()))
            part.replace(path)
        except OSError:
            return  # the export goes on: the next build loads this record in full again
        self.used.add(key)

    def prune(self) -> int:
        """Remove each entry that this export did not use.

        A ``.part`` file is not an entry: another build can be writing it.

        Returns:
            The number of files removed.

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> with TemporaryDirectory() as folder:
            ...     rows = RowCache(Path(folder))
            ...     rows.put("a", {"token_r2": 0.5})
            ...     _ = (Path(folder) / "b.json.z").write_bytes(b"old")
            ...     rows.prune(), rows.get("a")
            (1, {'token_r2': 0.5})
        """
        keep = {self._file(key).name for key in self.used}
        gone = [p for p in self.folder.glob("*.json.z") if p.name not in keep]
        for path in gone:
            path.unlink()
        return len(gone)
