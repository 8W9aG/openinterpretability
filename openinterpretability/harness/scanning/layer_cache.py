"""On-disk cache of a scan's whole-layer activations.

One forward pass over the corpus captures every neuron of a layer, so a scan stores
all of them. Later audits of any neuron in that layer, and per-token analysis
(``open-interpretability activations``), replay the stored tokens instead of re-running the model.

An entry is keyed by everything that sets its numbers. That is the model, its revision,
the weights' dtype and the device type (``coreml-ane`` for a scan on the ANE). It is also
the torch and transformers versions and the layer. Last, it is the token budget per
batch (which sets padding), and the exact pieces scanned (texts and windows). Replaying
an entry gives the same scan result as running the model, bit for bit.

Each entry is a directory ``<root>/<model>/L<layer>/<key>/``. It holds ``meta.json``,
``pieces.json`` and ``acts.bin`` (``[rows, width]`` in the activation dtype). It also
holds the per-row ``ids.npy``, ``positions.npy``, ``piece.npy`` and ``counted.npy``.
The rows are every real (non-padding) token of every piece, in scan order. ``meta.json``
lists how many pieces each forward pass took. Entries are written to a temporary
directory and renamed into place, so concurrent scans never see a partial one. Once the
cache outgrows its size cap, the least recently used entries go.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
from collections.abc import Iterator, Sequence
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scanning.layer_cache_entry import _BITS, Entry
from openinterpretability.harness.scanning.scan import Chunk, Piece
from openinterpretability.harness.scanning.scan_backend import scan_device

FORMAT = 2  # 2: batches by token budget, recorded in meta.json
ENV = "OPENINTERPRETABILITY_SCAN_CACHE"  # cache directory, or "off"
SIZE_ENV = "OPENINTERPRETABILITY_SCAN_CACHE_GB"
DEFAULT_GB = 40.0

# A scan's folder while it writes: ``.<key>.<pid>.<hex>`` (LayerCache._record).
TEMPORARY = re.compile(r"\.[0-9a-f]{20}\.(\d+)\.[0-9a-f]{8}")


def default_root() -> Path | None:
    """``$OPENINTERPRETABILITY_SCAN_CACHE``, else ``<cache folder>/scans``; None if off.

    Returns:
        The folder, or ``None``.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_SCAN_CACHE", "off")
        >>> default_root() is None
        True
    """
    return cache_root(ENV, "scans")


class LayerCache:
    """The cache of whole-layer scans under ``root``, capped at ``max_bytes``.

    Args:
        root: Base directory holding cached per-layer scan entries.
        max_bytes: Optional byte budget before least-recently-used entries are evicted.
    """

    def __init__(self, root: Path, max_bytes: int | None = None) -> None:
        self.root = Path(root)
        if max_bytes is None:
            max_bytes = int(float(os.environ.get(SIZE_ENV, DEFAULT_GB)) * 1e9)
        self.max_bytes = max_bytes
        self.last: Path | None = None  # the entry the last scan replayed or stored
        self.replayed = False

    @classmethod
    def default(cls) -> LayerCache | None:
        """The cache at the default location, or ``None`` when caching is off.

        Opening it removes the temporary folders of scans whose process died (:meth:`sweep`).

        Returns:
            The cache, or ``None``.

        Examples:
            >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_SCAN_CACHE", "off")
            >>> LayerCache.default() is None
            True
        """
        root = default_root()
        if root is None:
            return None
        cache = cls(root)
        cache.sweep()
        return cache

    def sweep(self) -> list[Path]:
        """Remove the temporary folders of scans whose process no longer runs (#7532).

        A scan writes into ``.<key>.<pid>.<hex>`` and renames it when it finishes, and its
        ``finally`` removes the folder if it fails. A killed process runs no ``finally``, so
        its folder stays, up to gigabytes. A folder whose pid still runs is left alone.

        Returns:
            The folders removed.

        Examples:
            >>> LayerCache(getfixture("tmp_path")).sweep()
            []
        """
        removed = []
        for tmp in self.root.glob("*/L*/.*"):
            match = TEMPORARY.fullmatch(tmp.name)
            if match and tmp.is_dir() and not _running(int(match[1])):
                shutil.rmtree(tmp, ignore_errors=True)
                removed.append(tmp)
        return removed

    # -- keys ----------------------------------------------------------------

    @staticmethod
    def fields(
        runner: NeuronHookRunner, layer: int, pieces: Sequence[Piece], batch_tokens: int
    ) -> dict | None:
        """What an entry is keyed by; None for a model with no name to key it by.

        Args:
            runner: Model hook runner supplying model name, revision, dtype, and device.
            layer: Zero-based transformer layer index being scanned.
            pieces: Windowed corpus pieces in scan order.
            batch_tokens: Token budget per forward batch that sets batch padding.

        Returns:
            The key's fields, or ``None``.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(model=None)  # a model with no name is never cached
            >>> LayerCache.fields(runner, 0, [], batch_tokens=8) is None
            True
        """
        config = getattr(runner.model, "config", None)
        model = getattr(runner, "model_name", None) or getattr(config, "_name_or_path", None)
        if not model:
            return None
        try:
            import transformers

            transformers_version = transformers.__version__
        except ImportError:
            transformers_version = None
        digest = hashlib.sha256()
        for piece in pieces:
            digest.update(json.dumps(asdict(piece), ensure_ascii=False).encode() + b"\n")
        return {
            "format": FORMAT,
            "model": model,
            "revision": getattr(runner, "model_revision", None),
            "dtype": str(next(runner.model.parameters()).dtype).removeprefix("torch."),
            "device": scan_device(
                runner, pieces, layer, batch_tokens
            ),  # the ANE's activations differ from torch's
            "torch": torch.__version__,
            "transformers": transformers_version,
            "layer": layer,
            "batch_tokens": batch_tokens,
            "pieces_sha256": digest.hexdigest(),
        }

    def path(self, fields: dict) -> Path:
        """The entry directory for ``fields``.

        Args:
            fields: Key dictionary produced by :meth:`fields`.

        Returns:
            The directory's path.

        Examples:
            >>> path = LayerCache(Path("scans")).path({"model": "org/m", "layer": 3})
            >>> path.parent.as_posix(), len(path.name)
            ('scans/org--m/L3', 20)
        """
        key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]
        return self.root / fields["model"].replace("/", "--") / f"L{fields['layer']}" / key

    # -- reading -------------------------------------------------------------

    def lookup(
        self, runner: NeuronHookRunner, layer: int, pieces: Sequence[Piece], batch_tokens: int
    ) -> Entry | None:
        """The entry for this scan, or ``None`` when there is none.

        Args:
            runner: Model hook runner whose model and device identify the cache key.
            layer: Zero-based transformer layer index.
            pieces: Windowed corpus pieces in scan order.
            batch_tokens: Token budget per forward batch.

        Returns:
            The entry, or ``None``.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(model=None)  # a model with no name is never cached
            >>> LayerCache(Path("scans")).lookup(runner, 0, [], batch_tokens=8) is None
            True
        """
        fields = self.fields(runner, layer, pieces, batch_tokens)
        if fields is None:
            return None
        path = self.path(fields)
        try:
            meta = json.loads((path / "meta.json").read_text())
        except (OSError, ValueError):
            return None
        os.utime(path / "meta.json")  # least recently used goes first
        return Entry(path, meta)

    def entries(self) -> list[Entry]:
        """Every complete entry in the cache.

        Returns:
            The entries, the least recently used first.

        Examples:
            >>> folder = getfixture("tmp_path") / "m" / "L0" / "k"
            >>> folder.mkdir(parents=True)
            >>> _ = (folder / "meta.json").write_text('{"fields": {"model": "m", "layer": 0}}')
            >>> cache = LayerCache(getfixture("tmp_path"), max_bytes=0)
            >>> [entry.path.name for entry in cache.entries()]
            ['k']
        """
        found = []
        for meta in self.root.glob("*/L*/*/meta.json"):
            if meta.parent.name.startswith("."):
                continue  # still being written
            try:
                found.append(Entry(meta.parent, json.loads(meta.read_text())))
            except (OSError, ValueError):
                continue
        return sorted(found, key=lambda e: e.last_used)

    def cached_layers(self, model: str) -> set[int]:
        """The layers of ``model`` that the cache holds.

        Args:
            model: Model identifier matching ``meta["fields"]["model"]``.

        Returns:
            The layers' indices.

        Examples:
            >>> folder = getfixture("tmp_path") / "m" / "L0" / "k"
            >>> folder.mkdir(parents=True)
            >>> _ = (folder / "meta.json").write_text('{"fields": {"model": "m", "layer": 0}}')
            >>> cache = LayerCache(getfixture("tmp_path"), max_bytes=0)
            >>> cache.cached_layers("m"), cache.cached_layers("other")
            ({0}, set())
        """
        entries = self.entries()
        return {e.meta["fields"]["layer"] for e in entries if e.meta["fields"]["model"] == model}

    # -- writing -------------------------------------------------------------

    def through(
        self,
        runner: NeuronHookRunner,
        layer: int,
        pieces: Sequence[Piece],
        batch_tokens: int,
        chunks: Iterator[Chunk],
    ) -> Iterator[Chunk]:
        """The cached chunks if this scan is cached, else ``chunks``, stored as they pass.

        Args:
            runner: Model hook runner identifying the scan key.
            layer: Zero-based transformer layer index.
            pieces: Windowed corpus pieces in scan order.
            batch_tokens: Token budget per forward batch.
            chunks: Live activation chunks to yield and persist on a cache miss.

        Returns:
            The chunks, in scan order.

        Examples:
            >>> from types import SimpleNamespace
            >>> runner = SimpleNamespace(model=None)  # a model with no name is never cached
            >>> list(LayerCache(Path("scans")).through(runner, 0, [], 8, iter(["chunk"])))
            ['chunk']
        """
        entry = self.lookup(runner, layer, pieces, batch_tokens)
        self.replayed, self.last = entry is not None, entry and entry.path
        if entry is not None:
            return entry.chunks()
        fields = self.fields(runner, layer, pieces, batch_tokens)
        if fields is None:
            return chunks
        self.last = self.path(fields)
        return self._record(fields, pieces, chunks)

    def _record(self, fields: dict, pieces: Sequence[Piece], chunks: Iterator[Chunk]):
        """Stream ``chunks`` into a temporary entry folder and rename it into place.

        Args:
            fields: Key dictionary produced by :meth:`fields`.
            pieces: Windowed corpus pieces recorded alongside the activations.
            chunks: Live activation chunks yielded as they are written to disk.
        """
        final = self.path(fields)
        tmp = final.with_name(f".{final.name}.{os.getpid()}.{secrets.token_hex(4)}")
        tmp.mkdir(parents=True)
        rows: dict[str, list[np.ndarray]] = {"ids": [], "positions": [], "piece": [], "counted": []}
        sizes: list[int] = []
        index = 0
        width = storage = None
        try:
            with open(tmp / "acts.bin", "wb") as fh:
                for chunk in chunks:
                    acts = chunk.acts.contiguous()
                    bits = acts.view(_BITS[acts.dtype]) if acts.dtype in _BITS else acts
                    fh.write(bits.numpy().tobytes())
                    width, storage = acts.shape[1], str(bits.numpy().dtype)
                    rows["ids"].append(chunk.ids.numpy().astype(np.int32))
                    rows["positions"].append(chunk.positions.numpy().astype(np.int32))
                    rows["counted"].append(chunk.counted.numpy())
                    sizes.append(len(chunk.pieces))
                    for n in chunk.lengths:
                        rows["piece"].append(np.full(n, index, dtype=np.int32))
                        index += 1
                    yield chunk
            _write_index(tmp, fields, pieces, rows, width, storage, sizes)
            with suppress(OSError):  # another scan stored it first
                tmp.rename(final)
            self.evict(keep=final)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def evict(self, keep: Path | None = None) -> list[Entry]:
        """Delete least recently used entries until the cache fits its cap.

        Args:
            keep: Optional entry path protected from eviction during this pass.

        Returns:
            The deleted entries.

        Examples:
            >>> folder = getfixture("tmp_path") / "m" / "L0" / "k"
            >>> folder.mkdir(parents=True)
            >>> _ = (folder / "meta.json").write_text('{"fields": {"model": "m", "layer": 0}}')
            >>> cache = LayerCache(getfixture("tmp_path"), max_bytes=0)
            >>> len(cache.evict(keep=folder)), len(cache.evict()), cache.entries()
            (0, 1, [])
        """
        entries = self.entries()
        total = sum(e.size for e in entries)
        removed = []
        for entry in entries:
            if total <= self.max_bytes:
                break
            if entry.path == keep:
                continue
            total -= entry.size
            shutil.rmtree(entry.path, ignore_errors=True)
            removed.append(entry)
        return removed

    def clear(self) -> int:
        """Delete every entry; returns how many there were.

        Returns:
            The number of deleted entries.

        Examples:
            >>> folder = getfixture("tmp_path") / "m" / "L0" / "k"
            >>> folder.mkdir(parents=True)
            >>> _ = (folder / "meta.json").write_text('{"fields": {"model": "m", "layer": 0}}')
            >>> cache = LayerCache(getfixture("tmp_path"), max_bytes=0)
            >>> cache.clear(), cache.entries()
            (1, [])
        """
        entries = self.entries()
        for entry in entries:
            shutil.rmtree(entry.path, ignore_errors=True)
        return len(entries)


def _running(pid: int) -> bool:
    """Whether a process with ``pid`` runs: one of another user's counts, as it may be a scan.

    Args:
        pid: The process id.
    """
    try:
        # Signal 0 only tests the pid. A mutant's real signal would hit a live process.
        os.kill(pid, 0)  # pragma: no mutate
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_index(tmp: Path, fields: dict, pieces, rows: dict, width, storage, sizes) -> None:
    """Write everything that an entry holds besides ``acts.bin``.

    That is the per-row arrays, the pieces, and ``meta.json``.

    Args:
        tmp: Temporary directory receiving the entry's index files.
        fields: Key dictionary stored inside ``meta.json``.
        pieces: Windowed corpus pieces serialized to ``pieces.json``.
        rows: Mapping of per-row array names to lists of NumPy chunks.
        width: MLP neuron count stored per row, or ``None`` when empty.
        storage: NumPy dtype string of ``acts.bin``, or ``None`` when empty.
        sizes: Number of pieces processed in each forward batch.
    """
    for name, parts in rows.items():
        np.save(tmp / f"{name}.npy", np.concatenate(parts) if parts else np.zeros(0))
    (tmp / "pieces.json").write_text(json.dumps([asdict(p) for p in pieces]))
    total = int(sum(len(p) for p in rows["ids"]))
    meta = {
        "fields": fields,
        "rows": total,
        "width": width or 0,
        "dtype": fields["dtype"],
        "storage": storage or "float32",
        "batches": sizes,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
