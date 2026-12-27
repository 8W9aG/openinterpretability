"""On-disk cache of compiled Core ML models, so a machine converts each model only once.

Converting a model to one layer takes 5–50 s. The ANE also compiles a model when it first
loads it, which takes 10–35 s. macOS keeps that compile, keyed by the model's path. A
later load from the same path takes 0.2 s, but a copy at a new path compiles again. So
an entry is built in a temporary directory and renamed to its final path. Then it is
loaded there once, which warms the ANE's compile, and checked (:data:`MAX_ERROR`).

An entry is keyed by everything that changes the compiled model:

- the model, its revision, the chunk's layers and the input shape;
- a hash of the source of the conversion code (``forward.py`` and ``convert.py``),
  so any change to that code makes new entries;
- the coremltools and torch versions;
- the macOS version and the chip, because the ANE's compiler comes with macOS.

An entry is ``<root>/<model>/L<layer>/<key>/`` with ``model.mlmodelc`` and
``meta.json``. It is complete only when ``meta.json`` exists, which is written last.
A lock per key stops two processes from building one entry at the same time. Once the
cache is larger than its cap, the least recently used entries go.

The weights of one chunk are the same file for every input shape
(``forward.shape_inputs``). So each weight file is kept once, in ``<root>/.blobs/``
under its SHA-256, and each entry holds a hard link to it. A blob that no entry links to
goes when the cache next evicts. The cache's size counts each file once.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path

import torch

from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.harness.ane import convert

FORMAT = 3  # 2: chunks of layers; 3: shape tables as inputs, one calibration sample
ENV = "OPENINTERPRETABILITY_COREML_CACHE"  # cache directory, or "off"
SIZE_ENV = "OPENINTERPRETABILITY_COREML_CACHE_GB"
DEFAULT_GB = 20.0
MAX_ERROR = 0.03  # largest relative RMS error against fp32 (measured: 0.003 to 0.011)
SOURCES = ("forward.py", "convert.py", "chunks.py")  # the code that sets what an entry holds
MODEL = "model.mlmodelc"
META = "meta.json"
BLOBS = ".blobs"


class ConversionRejected(RuntimeError):
    """A converted model did not agree with fp32 closely enough to use."""


def code_digest() -> str:
    """A hash of the source of the conversion code.

    Returns:
        Sixteen-character hexadecimal SHA-256 prefix over :data:`SOURCES`.

    Examples:
        >>> len(code_digest())
        16
    """
    digest = hashlib.sha256()
    for name in SOURCES:
        digest.update((Path(__file__).parent / name).read_bytes())
    return digest.hexdigest()[:16]


def machine() -> dict:
    """The macOS version and the chip, which set what the ANE's compiler makes.

    Returns:
        Dictionary with ``macos`` and ``chip`` keys describing the host machine.

    Examples:
        >>> sorted(machine())
        ['chip', 'macos']
    """
    chip = platform.machine()
    with suppress(OSError, subprocess.SubprocessError):
        chip = (
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            or chip
        )
    return {"macos": platform.mac_ver()[0] or None, "chip": chip}


def fields(
    model: str,
    revision: str | None,
    layer: int,
    rows: int,
    seq: int,
    start: int = 0,
    resid_out=False,
) -> dict:
    """What an entry is keyed by: one chunk, layers ``start..layer`` (``chunks.py``).

    Args:
        model: Hugging Face model identifier.
        revision: Optional checkpoint revision pin, or None for the default revision.
        layer: Final zero-based decoder layer in the chunk.
        rows: Fixed batch row count compiled into the Core ML model.
        seq: Fixed sequence length compiled into the Core ML model.
        start: First zero-based decoder layer in the chunk.
        resid_out: True when the chunk outputs the residual stream instead of activations.

    Returns:
        Dictionary of cache key fields for one compiled chunk.

    Examples:
        >>> fields("openai-community/gpt2", None, 5, 4, 128)["shape"]
        [4, 128]
    """
    return {
        "format": FORMAT,
        "model": model,
        "revision": revision,
        "layer": layer,
        "start": start,
        "resid_out": resid_out,
        "shape": [rows, seq],
        "code": code_digest(),
        "coremltools": convert.version(),
        "torch": torch.__version__,
        **machine(),
    }


class ConversionCache:
    """Compiled Core ML models on disk, built once per machine and key.

    Args:
        root: Base directory that holds cached entries, locks, and shared weight blobs.
        max_bytes: Soft disk cap in bytes for LRU eviction, or None for no cap.
    """

    def __init__(self, root: Path, max_bytes: int | None = None) -> None:
        self.root = root
        self.max_bytes = max_bytes

    @classmethod
    def default(cls) -> ConversionCache | None:
        """The cache at ``$OPENINTERPRETABILITY_COREML_CACHE`` (default ``<cache>/coreml``).

        Returns:
            A :class:`ConversionCache` using the configured directory, or None when disabled.
        """
        root = cache_root(ENV, "coreml")
        if root is None:
            return None
        gb = float(os.environ.get(SIZE_ENV) or DEFAULT_GB)
        return cls(root, int(gb * 2**30))

    def path(self, key_fields: dict) -> Path:
        """The entry directory for ``key_fields``.

        Args:
            key_fields: Cache key dictionary from :func:`fields`.

        Returns:
            Entry directory path under :attr:`root`.

        Examples:
            >>> cache = ConversionCache(Path("/tmp/cache"))
            >>> cache.path({"model": "org/m", "layer": 3}).parent.relative_to(cache.root).as_posix()
            'org--m/L3'
        """
        key = hashlib.sha256(json.dumps(key_fields, sort_keys=True).encode()).hexdigest()[:20]
        model = key_fields["model"].replace("/", "--")
        return self.root / model / f"L{key_fields['layer']}" / key

    def get(
        self,
        key_fields: dict,
        build: Callable[[Path], None],
        check: Callable[[Path], float],
    ) -> Path:
        """Return the compiled model for ``key_fields``, building it on a cache miss.

        ``build`` writes a ``.mlmodelc`` to the path it gets. ``check`` loads the model
        at its final path and returns its relative error against fp32. An entry with an
        error above :data:`MAX_ERROR` is deleted, and this raises :class:`ConversionRejected`.

        Args:
            key_fields: Cache key dictionary from :func:`fields`.
            build: Callback that compiles a ``.mlmodelc`` bundle to the path it receives.
            check: Callback that validates the compiled model and returns relative RMS error.

        Returns:
            Path to the cached ``model.mlmodelc`` directory.

        Examples:
            >>> cache = ConversionCache(getfixture("tmp_path"))
            >>> key = {"model": "m", "layer": 0, "format": FORMAT}
            >>> cache.get(key, lambda p: p.mkdir(), lambda p: 0.0).name
            'model.mlmodelc'
        """
        entry = self.path(key_fields)
        if (entry / META).exists():
            self._touch(entry)
            return entry / MODEL
        with self._lock(entry):
            if not (entry / META).exists():
                self._build(entry, key_fields, build, check)
        self.evict(keep=entry)
        return entry / MODEL

    def _build(self, entry: Path, key_fields: dict, build, check) -> None:
        """Build, validate, deduplicate, and publish one cache entry atomically.

        Args:
            entry: Target entry directory under :attr:`root`.
            key_fields: Cache key dictionary stored in ``meta.json``.
            build: Callback that writes the compiled ``.mlmodelc`` bundle.
            check: Callback that measures relative RMS error at the final entry path.
        """
        shutil.rmtree(entry, ignore_errors=True)  # left by a build that stopped
        tmp = entry.parent / f".tmp-{entry.name}-{secrets.token_hex(4)}"
        try:
            tmp.mkdir(parents=True)
            build(tmp / MODEL)
            os.rename(tmp, entry)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        error = check(entry / MODEL)  # at the final path, so macOS keeps the ANE's compile
        if not error <= MAX_ERROR:
            shutil.rmtree(entry, ignore_errors=True)
            raise ConversionRejected(f"relative error {error:.4f} is more than {MAX_ERROR}")
        self._share(entry / MODEL)
        meta = {"fields": key_fields, "error": error, "built": _now(), "last_used": _now()}
        _write_json(entry / META, meta)

    def _share(self, model: Path) -> None:
        """Replace each weight file in ``model`` by a hard link to the blob with its contents.

        Args:
            model: Directory of the compiled ``.mlmodelc`` bundle whose weights to share.
        """
        blobs = self.root / BLOBS
        blobs.mkdir(parents=True, exist_ok=True)
        for weights in model.glob("weights/*.bin"):
            blob = blobs / f"{_sha256(weights)}.bin"
            if not blob.exists():
                with suppress(FileExistsError):  # another process stored it first
                    os.link(weights, blob)
                continue
            if os.path.samefile(blob, weights):
                continue
            tmp = weights.with_name(f".{weights.name}.{secrets.token_hex(4)}")
            os.link(blob, tmp)
            os.replace(tmp, weights)  # atomic: the file is whole at every moment

    def size(self) -> int:
        """Bytes on disk: each file once, however many entries link to it.

        Returns:
            Total unique file size in bytes under :attr:`root`.

        Examples:
            >>> cache = ConversionCache(getfixture("tmp_path"))
            >>> _ = (cache.root / "a.bin").write_bytes(b"1234")
            >>> cache.size()
            4
        """
        seen, total = set(), 0
        for path in self.root.rglob("*"):
            with suppress(OSError):
                info = path.stat()
                if path.is_file() and (info.st_dev, info.st_ino) not in seen:
                    seen.add((info.st_dev, info.st_ino))
                    total += info.st_size
        return total

    def _drop_old_formats(self) -> list[Path]:
        """Delete the entries of another :data:`FORMAT`. No key can find them again."""
        gone = []
        for meta in self.root.glob(f"*/L*/*/{META}"):
            with suppress(OSError, ValueError):
                if json.loads(meta.read_text())["fields"].get("format") != FORMAT:
                    shutil.rmtree(meta.parent, ignore_errors=True)
                    gone.append(meta.parent)
        if gone:
            self._sweep()
        return gone

    def _sweep(self) -> None:
        """Delete each blob that no entry links to."""
        for blob in (self.root / BLOBS).glob("*.bin"):
            with suppress(OSError):
                if blob.stat().st_nlink == 1:
                    blob.unlink()

    @contextmanager
    def _lock(self, entry: Path) -> Iterator[None]:
        """Hold an exclusive file lock while building ``entry``.

        Args:
            entry: Entry directory whose key name selects the lock file.
        """
        locks = self.root / ".locks"
        locks.mkdir(parents=True, exist_ok=True)
        with open(locks / f"{entry.name}.lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _touch(self, entry: Path) -> None:
        """Update the ``last_used`` timestamp in ``entry``'s metadata file.

        Args:
            entry: Complete cache entry directory to mark as recently used.
        """
        with suppress(OSError, ValueError):
            meta = json.loads((entry / META).read_text())
            meta["last_used"] = _now()
            _write_json(entry / META, meta)

    def entries(self) -> list[tuple[Path, int, str]]:
        """Each complete entry, its size in bytes, and when it was last used.

        Returns:
            List of ``(entry_path, size_bytes, last_used)`` tuples for complete entries.

        Examples:
            >>> cache = ConversionCache(getfixture("tmp_path"))
            >>> key = {"model": "m", "layer": 0, "format": FORMAT}
            >>> _ = cache.get(key, lambda p: p.mkdir(), lambda p: 0.0)
            >>> len(cache.entries())
            1
        """
        found = []
        for meta in self.root.glob(f"*/L*/*/{META}"):
            with suppress(OSError, ValueError):
                used = json.loads(meta.read_text()).get("last_used", "")
                size = sum(f.stat().st_size for f in meta.parent.rglob("*") if f.is_file())
                found.append((meta.parent, size, used))
        return found

    def evict(self, keep: Path | None = None) -> list[Path]:
        """Delete old entries, then the least recently used, until the cache is inside its cap.

        Old entries are those of another :data:`FORMAT`. An entry frees its weights only
        if no other entry links to them.

        Args:
            keep: Optional entry directory that this call must not delete.

        Returns:
            List of deleted entry directories.

        Examples:
            >>> cache = ConversionCache(getfixture("tmp_path"), max_bytes=0)
            >>> key = {"model": "m", "layer": 0, "format": FORMAT}
            >>> _ = cache.get(key, lambda p: p.mkdir(), lambda p: 0.0)
            >>> len(cache.evict())
            1
        """
        gone = self._drop_old_formats()
        if self.max_bytes is None:
            return gone
        self._sweep()
        for path, _, _ in sorted(self.entries(), key=lambda e: e[2]):
            if self.size() <= self.max_bytes:
                break
            if path == keep:
                continue
            shutil.rmtree(path, ignore_errors=True)
            self._sweep()
            gone.append(path)
        return gone


def _sha256(path: Path) -> str:
    """Compute the hex SHA-256 digest of a file on disk.

    Args:
        path: File to hash.
    """
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, hashlib.sha256).hexdigest()


def _now() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


def _write_json(path: Path, data: dict) -> None:
    """Write ``data`` as sorted JSON to ``path`` through an atomic rename.

    Args:
        path: Destination JSON file path.
        data: Mapping to serialize as JSON.
    """
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    os.replace(tmp, path)
