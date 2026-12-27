"""Downloads from the public evidence dataset that wait out a rate limit (#14877).

A check of the whole registry can ask for thousands of blobs. Hugging Face answers a client
that asks too often with HTTP 429. That is not the same as a blob that is absent.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from openinterpretability.core.records.evidence import EVIDENCE_REPO, EvidenceRateLimited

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

    Examples:
        >>> import huggingface_hub
        >>> blob = getfixture("tmp_path") / "blob"
        >>> _ = blob.write_bytes(b"[]")
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(blob))
        >>> download("ab/ab.json")
        b'[]'
    """
    from huggingface_hub import hf_hub_download

    while True:
        try:
            local = hf_hub_download(EVIDENCE_REPO, name, repo_type="dataset")
        except Exception as error:
            if not is_rate_limited(error):
                raise  # offline, or no such file: a wait changes nothing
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
