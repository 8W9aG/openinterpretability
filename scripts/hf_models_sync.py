"""Keep each Hub dictionary repository in line with ``hf_models/`` (#3172).

Each folder ``hf_models/<name>/`` mirrors the Hub repository of the dictionary preset
``<name>`` in ``openinterpretability/harness/dictionaries.py``. Git tracks the card
(``README.md``), the per-layer metadata and the training log. The weights
(``*.safetensors``) are only on the Hub.

The script compares each tracked file with the repository's ``main``. It reads the
hashes of all files of a repository in one API request. So a check costs one request
per folder. Run it as follows.

    python scripts/hf_models_sync.py           # print what would be pushed (no token)
    python scripts/hf_models_sync.py --push    # push it, in one Hub commit per repository

With ``--push``, the script reads the write token from ``HF_TOKEN``. It uploads only the
files that differ. It never uploads ``*.safetensors``, and it never deletes a file on the
Hub, because the weights are only there. A push moves the Hub's ``main``. It doesn't move
the preset's ``revision``. The loader reads only the weights at that revision, so the
metadata never changes a measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = "hf_models"
WEIGHTS_SUFFIX = ".safetensors"


@dataclass(frozen=True)
class Change:
    """One tracked file that differs from the Hub's ``main``, or that the Hub lacks."""

    path: str  # within the repository
    new: bool  # True when the Hub has no file at ``path``


def git_blob_sha(data: bytes) -> str:
    """The git blob SHA-1 of ``data``, as the Hub reports for a file not in LFS.

    Args:
        data: The file's bytes.
    """
    # Not for security: it is the hash that git and the Hub use to name the file.
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def same_as_hub(data: bytes, sibling) -> bool:
    """True when ``data`` is the Hub file that ``sibling`` describes.

    Args:
        data: The local file's bytes.
        sibling: The Hub's ``RepoSibling`` for the file, read with ``files_metadata=True``.
            An LFS file is compared by SHA-256, any other by git blob SHA-1.
    """
    if sibling.lfs is not None:
        return sibling.lfs.sha256 == hashlib.sha256(data).hexdigest()
    return sibling.blob_id == git_blob_sha(data)


def tracked_files(folder: str) -> list[str]:
    """The files under ``folder`` that git tracks, sorted.

    Args:
        folder: A folder relative to the repository root. The paths returned are too.
    """
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", folder], cwd=ROOT, check=True, capture_output=True
    ).stdout.decode()
    return sorted(p for p in out.split("\0") if p)


def hub_repo(name: str) -> str:
    """The Hub repository of the dictionary preset ``name``.

    Args:
        name: The preset's name, which is also its folder's name under ``hf_models/``.

    Raises:
        ValueError: No preset has the name.
    """
    from openinterpretability.harness.dictionaries import dictionary_spec

    return dictionary_spec(name).repo


def changes(api, repo: str, folder: str, files: list[str]) -> list[Change]:
    """The files of ``files`` that differ from ``repo``'s ``main`` or that it lacks.

    Args:
        api: An ``HfApi``, or a stand-in with ``model_info``.
        repo: The Hub repository, for example ``sackfield/qwen2.5-0.5b-transcoders``.
        folder: The folder under the repository root that mirrors ``repo``.
        files: Paths under ``folder``, relative to the repository root. Weights are skipped.
    """
    info = api.model_info(repo, revision="main", files_metadata=True)
    hub = {s.rfilename: s for s in info.siblings}
    found = []
    for path in files:
        name = Path(path).relative_to(folder).as_posix()
        if name.endswith(WEIGHTS_SUFFIX):
            continue
        sibling = hub.get(name)
        if sibling is None or not same_as_hub((ROOT / path).read_bytes(), sibling):
            found.append(Change(name, new=sibling is None))
    return found


def push(api, repo: str, folder: str, found: list[Change], message: str) -> str:
    """Upload ``found`` to ``repo``'s ``main`` in one commit, and return the commit's URL.

    Args:
        api: An ``HfApi`` with a write token, or a stand-in with ``create_commit``.
        repo: The Hub repository.
        folder: The folder under the repository root that holds the files.
        found: The files to upload, from :func:`changes`.
        message: The Hub commit message.
    """
    from huggingface_hub import CommitOperationAdd

    ops = [
        CommitOperationAdd(path_in_repo=c.path, path_or_fileobj=str(ROOT / folder / c.path))
        for c in found
    ]
    info = api.create_commit(repo, operations=ops, commit_message=message, revision="main")
    return info.commit_url


def commit_message() -> str:
    """The Hub commit message, which names the git commit that the files come from."""
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return f"Sync from openinterpretability@{sha} (hf_models/, scripts/hf_models_sync.py)"


def folders() -> list[str]:
    """Each folder under ``hf_models/`` that holds a tracked file, sorted."""
    return sorted({Path(p).parts[1] for p in tracked_files(MODELS_DIR) if len(Path(p).parts) > 2})


def main(argv: list[str] | None = None, api=None) -> int:
    """Compare each folder with its Hub repository, and with ``--push`` push it.

    Args:
        argv: The command-line arguments, or None for ``sys.argv``.
        api: An ``HfApi`` or a stand-in. None makes an ``HfApi``.

    Returns:
        0, or 1 when a folder has no dictionary preset.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--push", action="store_true", help="upload the differing files")
    args = parser.parse_args(argv)
    # Tests pass a fake API. HfApi reads HF_TOKEN itself, so a check needs no token.
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    message = commit_message()
    for name in folders():
        folder = f"{MODELS_DIR}/{name}"
        # A folder with no preset has no known repository: fail rather than guess one.
        try:
            repo = hub_repo(name)
        except ValueError:
            print(f"{folder}: no dictionary preset named {name!r}", file=sys.stderr)
            return 1
        found = changes(api, repo, folder, tracked_files(folder))
        if not found:
            print(f"{folder}: same as {repo} main")
            continue
        for c in found:
            print(f"{folder}/{c.path}: {'new on' if c.new else 'differs from'} {repo} main")
        if args.push:
            print(
                f"{folder}: pushed {len(found)} file(s): {push(api, repo, folder, found, message)}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
