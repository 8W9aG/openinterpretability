"""The tensors that patch operations hold, in a content-addressed store (issue #5229).

A parameter that holds a tensor is written as ``{"tensor_sha256": "<hash>"}``. The blob is
the tensor's safetensors bytes, kept beside the record evidence (``core/evidence.py``) under
``tensors/<sha[:2]>/<sha>.safetensors``. Reading checks the hash, so a signed record vouches
for its tensors as it does for its evidence. A small list of numbers may stay inline.

The blobs are published as the evidence blobs are (#13495). ``evidence push`` puts the
tensors of a branch's new patches on ``evidence/<branch>``. After the merge, the deploy
uploads them to the evidence dataset at :func:`blob_name`. A tensor that is not in the
local store is fetched from the dataset, else from the evidence branches.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

READS = 3  # reads of a blob before a hash mismatch is an error
KEY = "tensor_sha256"
PREFIX = "tensors"  # the tensors' folder in the evidence store and the dataset


def store_root(root: Path | None = None) -> Path:
    """The tensor store: ``root``, else ``tensors/`` in the evidence store.

    Args:
        root: Custom tensor store directory, or None for the default evidence store.

    Returns:
        Path to the tensor blob store root directory.

    Examples:
        >>> store_root(Path("blobs")).as_posix()
        'blobs'
    """
    from openinterpretability.core.evidence import store_dir

    return Path(root) if root is not None else store_dir() / PREFIX


def _path(sha: str, root: Path | None) -> Path:
    """Return the sharded safetensors path for content hash ``sha``.

    Args:
        sha: Hex SHA-256 hash of the serialized tensor bytes.
        root: Custom tensor store directory, or None for the default store.
    """
    return store_root(root) / sha[:2] / f"{sha}.safetensors"


def blob_name(sha: str) -> str:
    """The tensor's path in the evidence store and in the evidence dataset.

    Args:
        sha: Hex SHA-256 hash of the tensor's safetensors bytes.

    Returns:
        ``tensors/<sha[:2]>/<sha>.safetensors``.

    Raises:
        ValueError: ``sha`` is not a 64-character lowercase hex SHA-256 digest.

    Examples:
        >>> blob_name("a" * 64).startswith("tensors/aa/aaa")
        True
    """
    from openinterpretability.core.evidence import valid_sha256

    if not valid_sha256(sha):
        raise ValueError(f"invalid {KEY}: {sha!r}")
    return f"{PREFIX}/{sha[:2]}/{sha}.safetensors"


def put_bytes(data: bytes, root: Path | None = None) -> str:
    """Store the safetensors bytes ``data`` and return their hash.

    Args:
        data: The bytes of one stored tensor.
        root: Custom tensor store directory, or None for the default store.

    Returns:
        Hex SHA-256 hash of ``data``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     put_bytes(b"x", Path(d)) == hashlib.sha256(b"x").hexdigest()
        True
    """
    sha = hashlib.sha256(data).hexdigest()
    path = _path(sha, root)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # A reader sees the old file or the whole new one, never a part (#13180).
        part = path.with_name(f"{path.name}.{os.getpid()}.part")
        part.write_bytes(data)
        os.replace(part, path)
    return sha


def _remote(sha: str) -> bytes | None:
    """The tensor's bytes from the evidence dataset, else from the evidence branches.

    Args:
        sha: Hex SHA-256 hash of the tensor.

    Returns:
        The bytes, or None when neither place has them. The caller checks the hash.
    """
    from openinterpretability.core import evidence

    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(evidence.EVIDENCE_REPO, blob_name(sha), repo_type="dataset")
        return Path(local).read_bytes()
    except Exception:  # noqa: BLE001 - offline, no dataset yet, or no such blob
        # A patch that merged a moment ago: its evidence branch holds the tensor until the
        # deploy uploads it.
        return evidence._from_branches(sha, None, name=blob_name(sha))


def get_bytes(sha: str, root: Path | None = None) -> bytes:
    """The bytes of tensor ``sha``: from the local store, else fetched and stored.

    Args:
        sha: Hex SHA-256 hash of the tensor.
        root: Custom tensor store directory, or None for the default store.

    Returns:
        The bytes, which match ``sha``.

    Raises:
        ValueError: No place has bytes that match ``sha``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     get_bytes(put_bytes(b"x", Path(d)), Path(d))
        b'x'
    """
    path = _path(sha, root)
    if path.exists():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == sha:
            return data
    data = _remote(sha)
    if data is None or hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"tensor blob {sha[:12]} is not in the store, the dataset or a branch")
    put_bytes(data, root)
    return data


def put_tensor(tensor: torch.Tensor, root: Path | None = None) -> dict[str, str]:
    """Store ``tensor`` and return its reference.

    Args:
        tensor: Tensor to serialize on CPU and write to the content-addressed store.
        root: Custom tensor store directory, or None for the default store.

    Returns:
        Single-key dict ``{"tensor_sha256": "<hex digest>"}`` naming the stored blob.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     is_tensor_ref(put_tensor(torch.tensor([1.0, 2.0]), Path(d)))
        True
    """
    from safetensors.torch import save

    return {KEY: put_bytes(save({"t": tensor.detach().contiguous().cpu()}), root)}


def is_tensor_ref(value: Any) -> bool:
    """Whether ``value`` is a reference that :func:`put_tensor` wrote.

    Args:
        value: Arbitrary parameter value to test.

    Returns:
        True when ``value`` is a dict whose sole key is :data:`KEY`.

    Examples:
        >>> is_tensor_ref({"tensor_sha256": "abc"})
        True
        >>> is_tensor_ref([1.0, 2.0])
        False
    """
    return isinstance(value, dict) and set(value) == {KEY}


def load(value: Any, root: Path | None = None) -> torch.Tensor:
    """The tensor that ``value`` names: a reference, a nested list of numbers or a number.

    Args:
        value: Tensor reference dict, nested list of numbers, or scalar number.
        root: Custom tensor store directory, or None for the default store.

    Returns:
        Loaded float32 tensor.

    Raises:
        ValueError: When a stored blob's bytes still fail the SHA-256 check after retries.

    Examples:
        >>> load([1.0, 2.0]).tolist()
        [1.0, 2.0]
    """
    from safetensors.torch import load as from_bytes

    if is_tensor_ref(value):
        sha = value[KEY]
        if not _path(sha, root).exists():
            get_bytes(sha, root)  # a clone: fetch the published tensor (#13495)
        # A read can return wrong bytes one time and the right bytes the next (#13180).
        # Only bytes that match the hash are used.
        for _ in range(READS):
            data = _path(sha, root).read_bytes()
            if hashlib.sha256(data).hexdigest() == sha:
                return from_bytes(data)["t"].float()
        raise ValueError(f"tensor blob {sha[:12]} does not match its hash")
    return torch.as_tensor(value, dtype=torch.float32)


def refs_in(value: Any) -> list[str]:
    """Every tensor hash in a parameter tree, for publishing the blobs with the record.

    Args:
        value: Nested parameter value (dicts, lists, or scalars) to scan for tensor refs.

    Returns:
        List of SHA-256 hex digests found in ``value``, in traversal order.

    Examples:
        >>> refs_in({"w": {"tensor_sha256": "abc"}, "s": 1.0})
        ['abc']
    """
    if is_tensor_ref(value):
        return [value[KEY]]
    if isinstance(value, dict):
        return [sha for v in value.values() for sha in refs_in(v)]
    if isinstance(value, list):
        return [sha for v in value for sha in refs_in(v)]
    return []


def patch_refs(paths: Iterable[Path]) -> set[str]:
    """Every tensor hash that the patch records at ``paths`` name.

    Args:
        paths: Patch record JSON files (``wiki/patches/<model>/<id>.json``).

    Returns:
        The set of tensor hashes.

    Examples:
        >>> import json, tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     path = Path(d) / "p.json"
        ...     _ = path.write_text(json.dumps({"ops": [{"params": {"A": {KEY: "ab"}}}]}))
        ...     patch_refs([path])
        {'ab'}
    """
    return {sha for path in paths for sha in refs_in(json.loads(Path(path).read_bytes()))}
