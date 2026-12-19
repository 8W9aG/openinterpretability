"""Bulky record evidence in a content-addressed store, outside the repository (issue #3254).

Two fields make up about 59% of a record: ``submission.top_examples`` and
``verdict.explanation_scores``. :func:`split` takes them out of a record's JSON. Each one
becomes a reference, ``{"evidence_sha256": "<hash>"}``, to a blob that holds the field's
exact JSON. :func:`resolve` puts each blob back, and refuses a blob whose hash is wrong.

A record's signature covers its file's bytes, so it covers the hashes. A hash covers its
blob. So a signed slim record still vouches for all of its evidence. Records are
write-once, so the records that are already whole stay whole.

Blobs live in a local store, ``~/.cache/openinterpretability/evidence/`` by default
(``$OPENINTERPRETABILITY_EVIDENCE_DIR``). A blob that isn't there is fetched, read-only, from the
public dataset :data:`EVIDENCE_REPO`. :func:`openinterpretability.builder.wiki.archive_record`
writes slim records unless ``OPENINTERPRETABILITY_OFFLOAD_EVIDENCE=0``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

FIELDS = (("submission", "top_examples"), ("verdict", "explanation_scores"))
"""The record fields that :func:`split` moves to the store: (parent key, field)."""
REF_KEY = "evidence_sha256"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
"""Regular expression for a canonical lowercase hex SHA-256 evidence digest."""
_SHA256_RE = re.compile(SHA256_PATTERN)
# LINT.IfChange
EVIDENCE_REPO = "sackfield/open-interpretability-evidence"
"""The public Hugging Face dataset that holds the blobs, by path ``<sha[:2]>/<sha>.json``."""
# LINT.ThenChange(.github/workflows/evidence-cleanup.yml)
DIR_ENV = "OPENINTERPRETABILITY_EVIDENCE_DIR"
OFFLOAD_ENV = (
    "OPENINTERPRETABILITY_OFFLOAD_EVIDENCE"  # "0" makes archive_record write whole records
)


class EvidenceMissing(ValueError):
    """A record refers to a blob that neither the local store nor the dataset holds."""


class EvidenceRateLimited(EvidenceMissing):
    """The dataset refused a blob with HTTP 429 for longer than :data:`PATIENCE` (#14877)."""


RECOVER = (
    "run `open-interpretability evidence load-all --remote origin`,"
    " or wait for the deploy to publish it"
)
"""The recovery step that the missing-blob error gives (#4252).

A record that merged before the deploy published its blobs is still on its evidence branch.
"""


def offload_enabled() -> bool:
    """Whether new archived records are written slim: yes, unless the variable is ``0``.

    Phase 3 of issue #3254 turned this on. After the merge, the deploy uploads the blobs from
    ``evidence/<branch>``.

    Returns:
        True unless ``OPENINTERPRETABILITY_OFFLOAD_EVIDENCE`` is set to ``"0"``.
    """
    return os.environ.get(OFFLOAD_ENV) != "0"  # only "0" turns it off


def store_dir() -> Path:
    """The local blob store: ``$OPENINTERPRETABILITY_EVIDENCE_DIR``, else ``<cache>/evidence``.

    Returns:
        Path to the local evidence blob store directory.
    """
    from openinterpretability.core.legacy_names import cache_base

    return Path(os.environ.get(DIR_ENV) or cache_base() / "evidence")


def valid_sha256(value: Any) -> bool:
    """Return True when ``value`` is a 64-character lowercase hex SHA-256 digest.

    Args:
        value: Candidate hash value to validate.

    Returns:
        True when ``value`` is a lowercase 64-character hexadecimal string.

    Examples:
        >>> valid_sha256("a" * 64)
        True
        >>> valid_sha256("short")
        False
    """
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def blob_name(sha: str) -> str:
    """A blob's path in the store and in the dataset.

    Args:
        sha: 64-character lowercase hex SHA-256 hash of the blob.

    Returns:
        Relative blob path in ``<sha[:2]>/<sha>.json`` form.

    Raises:
        ValueError: When ``sha`` is not a 64-character lowercase hex SHA-256 digest.

    Examples:
        >>> blob_name("a" * 64).startswith("aa/aaa")
        True
    """
    if not valid_sha256(sha):
        raise ValueError(f"invalid {REF_KEY}: {sha!r}")
    return f"{sha[:2]}/{sha}.json"


# Sorted keys, no spaces, UTF-8 kept: the one encoding that a blob's hash is taken over.
_CANONICAL = functools.partial(
    json.dumps, sort_keys=True, separators=(",", ":"), ensure_ascii=False
)


def canonical(value: Any) -> bytes:
    """The bytes that a blob holds for ``value``: sorted keys, no spaces, UTF-8.

    Args:
        value: JSON-serialisable record field value to encode.

    Returns:
        UTF-8 encoded canonical JSON bytes.

    Examples:
        >>> canonical({"b": 1, "a": 2})
        b'{"a":2,"b":1}'
    """
    return _CANONICAL(value).encode()


def sha256(data: bytes) -> str:
    """The hex SHA-256 of ``data``.

    Args:
        data: Raw bytes to hash.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.

    Examples:
        >>> sha256(b"[]")[:12]
        '4f53cda18c2b'
    """
    return hashlib.sha256(data).hexdigest()


def is_ref(value: Any) -> bool:
    """Whether ``value`` is a reference that :func:`split` wrote.

    Args:
        value: Decoded JSON value to inspect for an evidence hash reference.

    Returns:
        True when ``value`` is a dict whose only key is :data:`REF_KEY`.

    Examples:
        >>> is_ref({"evidence_sha256": "a" * 64})
        True
        >>> is_ref([])
        False
    """
    return isinstance(value, dict) and set(value) == {REF_KEY}


def put(data: bytes, root: Path | None = None) -> str:
    """Store ``data`` in the local store, and return its hash.

    Args:
        data: Canonical blob bytes to write atomically.
        root: Local store directory, or None to use :func:`store_dir`.

    Returns:
        64-character lowercase hex SHA-256 digest of ``data``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     put(b"[]", Path(d))[:12]
        '4f53cda18c2b'
    """
    sha = sha256(data)
    path = (root or store_dir()) / blob_name(sha)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic: a reader sees no blob or a whole one
    return sha


# Gets a blob by its hash, or gives None when it cannot.
Fetch = Callable[[str], bytes | None]


TOO_MANY_REQUESTS = 429
RATE_LIMIT_WAIT = 60.0  # seconds between two tries of a download that got HTTP 429
PATIENCE = 600.0  # seconds of such waits, with no download between them, before an error
_WAITED = {"seconds": 0.0}  # the waits since the last download that worked


def is_rate_limited(error: BaseException | None) -> bool:
    """Whether ``error``, or an error that caused it, is an HTTP 429 response.

    ``hf_hub_download`` hides a 429 behind a ``LocalEntryNotFoundError``, whose cause holds
    the response.

    Args:
        error: The exception that a download raised, or None.

    Returns:
        True when an error in the chain of causes has a response with status 429.

    Examples:
        >>> from types import SimpleNamespace
        >>> busy, hidden = OSError("busy"), OSError("not found")
        >>> busy.response = SimpleNamespace(status_code=429)
        >>> hidden.__cause__ = busy
        >>> is_rate_limited(hidden), is_rate_limited(OSError("offline"))
        (True, False)
    """
    while error is not None:
        if getattr(getattr(error, "response", None), "status_code", None) == TOO_MANY_REQUESTS:
            return True
        error = error.__cause__
    return False


def download(name: str) -> bytes:
    """The file at path ``name`` of the public dataset, after a wait if it is rate limited.

    ``huggingface_hub`` tries a 429 again for about 23 seconds, or for as long as the
    response asks. A rate limit can last minutes, so this function waits and tries again
    (#14877). All downloads of the process share :data:`PATIENCE`, and one that works
    restores it. So a limit that doesn't end costs the wait once, not once per blob.

    Args:
        name: The file's path in :data:`EVIDENCE_REPO`.

    Returns:
        The file's bytes. The caller checks the hash.

    Raises:
        EvidenceRateLimited: The rate limit outlasted :data:`PATIENCE`.
    """
    from huggingface_hub import hf_hub_download

    while True:
        try:
            local = hf_hub_download(EVIDENCE_REPO, name, repo_type="dataset")
        except Exception as error:
            if not is_rate_limited(error):
                raise
            if _WAITED["seconds"] >= PATIENCE:
                raise EvidenceRateLimited(
                    f"Hugging Face still refuses {name} of {EVIDENCE_REPO} with HTTP 429 (too many"
                    f" requests) after {PATIENCE:g} s of waits: run the command again later, or"
                    " set HF_TOKEN for a higher limit"
                ) from error
            print(
                f"Hugging Face rate limit: trying {name} again in {RATE_LIMIT_WAIT:g} s",
                file=sys.stderr,
            )
            time.sleep(RATE_LIMIT_WAIT)
            _WAITED["seconds"] += RATE_LIMIT_WAIT
        else:
            _WAITED["seconds"] = 0.0
            return Path(local).read_bytes()


def _fetch(sha: str) -> bytes | None:
    """The blob from the public dataset, or ``None`` if it can't be had.

    Args:
        sha: Hex SHA-256 hash of the blob to download.

    Raises:
        EvidenceRateLimited: The dataset's rate limit outlasted the waits.
    """
    try:
        return download(blob_name(sha))
    except EvidenceRateLimited:
        raise
    except Exception:  # noqa: BLE001 - offline, no dataset yet, or no such blob
        return None


_BRANCHES: dict[str, Any] = {}  # cached branch fetch flag, ref list, and missed SHAs
BRANCHES_ENV = "OPENINTERPRETABILITY_EVIDENCE_BRANCHES"  # "0" turns the fallback off (tests)


def forget_branches() -> None:
    """Drop the cached evidence branches and misses, so the next miss fetches them again.

    A loop slot runs its steps in one process for hours. Without this, it never sees a
    blob that another machine pushed after the slot's first fetch (#12273).

    Examples:
        >>> _BRANCHES["fetched"] = True
        >>> forget_branches()
        >>> _BRANCHES
        {}
    """
    _BRANCHES.clear()


def _from_branches(sha: str, root: Path | None, name: str | None = None) -> bytes | None:
    """The blob from the remote's evidence branches, or ``None`` (#4530).

    A record that has just merged can refer to blobs that the deploy hasn't published yet.
    Its evidence branch still holds them. The branches are fetched once per process and
    searched in one ``git cat-file --batch-check`` call. Absent hashes are remembered so
    repeated loads skip rescanning (#7005). Any git error means "not found". Then a machine
    without git gets :class:`EvidenceMissing`.

    Args:
        sha: Hex SHA-256 hash of the missing blob.
        root: Local store directory passed through when searching branches, or None.
        name: The blob's path on the branch, or None for :func:`blob_name`. A patch's
            tensor passes its own path (#13495).
    """
    if os.environ.get(BRANCHES_ENV) == "0":
        return None
    missed = _BRANCHES.setdefault("missed", set())
    if sha in missed:
        return None
    try:
        from openinterpretability.evidence_branch import (
            LOCAL_REFS,
            _git,
            fetch_branches,
            find_in_branches,
        )

        if not _BRANCHES.get("fetched"):
            _BRANCHES["fetched"] = True
            fetch_branches()
        refs = _BRANCHES.get("refs")
        if refs is None:
            refs = _git("for-each-ref", "--format=%(refname)", LOCAL_REFS).decode().split()
            _BRANCHES["refs"] = refs
        data = find_in_branches(sha, refs, root, name)
        if data is not None:
            return data
        missed.add(sha)
    except Exception:  # noqa: BLE001 - no git, no remote, or a bad branch: not found
        return None
    return None


def get(sha: str, root: Path | None = None, fetch: Fetch | None = None) -> bytes:
    """The blob with hash ``sha``: from the local store, else fetched and stored.

    ``fetch`` defaults to the read-only fetch from :data:`EVIDENCE_REPO`, then the
    remote's evidence branches (:func:`_from_branches`). Raises :class:`EvidenceMissing`
    when the blob can't be had or its hash is wrong, and its subclass
    :class:`EvidenceRateLimited` when a rate limit is the reason.

    Args:
        sha: Expected hex SHA-256 hash of the blob.
        root: Local store directory, or None to use :func:`store_dir`.
        fetch: Optional loader called on a local cache miss, or None for default lookup.

    Returns:
        Raw verified blob bytes matching ``sha``.

    Raises:
        EvidenceMissing: When the blob cannot be found or its hash does not match ``sha``.
        EvidenceRateLimited: When the dataset's rate limit outlasted the waits, and no
            evidence branch has the blob.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     digest = put(b"[]", Path(d))
        ...     get(digest, Path(d))
        b'[]'
    """
    path = (root or store_dir()) / blob_name(sha)
    limited = None
    try:
        data = path.read_bytes() if path.exists() else (fetch or _fetch)(sha)
    except EvidenceRateLimited as error:
        data, limited = None, error
    if data is None and fetch is None:
        data = _from_branches(sha, root)
    if data is None and limited is not None:
        raise limited
    if data is None:
        raise EvidenceMissing(
            f"evidence blob {sha} is not in {root or store_dir()} or {EVIDENCE_REPO}: {RECOVER}"
        )
    if sha256(data) != sha:
        raise EvidenceMissing(f"evidence blob {sha} has the wrong hash; the store holds a bad copy")
    if not path.exists():
        put(data, root)
    return data


def split(data: dict[str, Any], root: Path | None = None) -> dict[str, Any]:
    """A copy of a record's JSON with each field in :data:`FIELDS` moved to the store.

    A field that is missing, ``None`` or already a reference stays as it is.

    Args:
        data: Record JSON dictionary whose bulky fields to offload.
        root: Local store directory, or None to use :func:`store_dir`.

    Returns:
        Copy of ``data`` with offloaded fields replaced by hash references.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     slim = split({"submission": {"top_examples": [1]}}, Path(d))
        ...     is_ref(slim["submission"]["top_examples"])
        True
    """
    out: dict[str, Any] = json.loads(json.dumps(data))
    for parent, field in FIELDS:
        node = out.get(parent)
        if not isinstance(node, dict) or node.get(field) is None or is_ref(node[field]):
            continue
        node[field] = {REF_KEY: put(canonical(node[field]), root)}
    return out


def resolve(data: Any, root: Path | None = None, fetch: Fetch | None = None) -> Any:
    """``data`` with each reference in :data:`FIELDS` replaced by its blob's value.

    Data with no reference comes back as it is, so whole records cost nothing.

    Args:
        data: Parsed JSON value that may hold offloaded evidence references.
        root: Local store directory, or None to use :func:`store_dir`.
        fetch: Optional loader passed to :func:`get` on a local cache miss.

    Returns:
        ``data`` with each evidence reference replaced by its decoded JSON value.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     slim = split({"submission": {"top_examples": [1]}}, Path(d))
        ...     resolve(slim, Path(d))
        {'submission': {'top_examples': [1]}}
    """
    if not isinstance(data, dict):
        return data
    refs = [
        (parent, field)
        for parent, field in FIELDS
        if isinstance(data.get(parent), dict) and is_ref(data[parent].get(field))
    ]
    if not refs:
        return data
    out = dict(data)
    for parent, field in refs:
        sha = data[parent][field][REF_KEY]
        out[parent] = {**out[parent], field: json.loads(get(sha, root, fetch))}
    return out


def resolved_text(json_data: str | bytes | bytearray) -> str | bytes | bytearray:
    """A record's JSON text with its references resolved; whole records come back as given.

    Args:
        json_data: Raw JSON text or bytes of a record.

    Returns:
        Resolved JSON text, or ``json_data`` unchanged when it holds no reference.

    Examples:
        >>> resolved_text('{"a": 1}')
        '{"a": 1}'
    """
    text = json_data.decode() if isinstance(json_data, bytes | bytearray) else json_data
    if REF_KEY not in text:
        return json_data
    return json.dumps(resolve(json.loads(text)))


def resolved_dict_text(obj: Any) -> str | None:
    """A record dict's JSON text with its references resolved, or ``None`` if it has none.

    Args:
        obj: Parsed record dictionary to inspect and resolve.

    Returns:
        JSON string with references resolved, or ``None`` when ``obj`` has none.

    Examples:
        >>> resolved_dict_text({"a": 1}) is None
        True
    """
    resolved = resolve(obj)
    return None if resolved is obj else json.dumps(resolved)
