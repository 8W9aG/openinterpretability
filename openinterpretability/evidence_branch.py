"""Carry a pull request's evidence blobs to the dataset without them entering ``main`` (#3254).

A slim record (:mod:`openinterpretability.core.records.evidence`) refers to blobs by hash.
The pull request
that adds it must not carry the blobs itself, or the squash merge would put them into
``main``'s history. So :func:`push` commits the blobs as one commit with no parent, and
pushes it to its own branch, ``evidence/<branch>``. The pull request's CI reads that branch
(:func:`load_branch`) and checks every record (:func:`unresolved`). It holds no write token.
After the merge, the deploy on ``main`` uploads the blobs that ``main``'s records refer to
and the public dataset lacks (:func:`publish_missing`). So the content of a pull request
that never merges is never published. A patch's tensors (``patches/tensors.py``) ride the
same way, at their own path, ``tensors/<sha[:2]>/<sha>.safetensors`` (#13495). A workflow
deletes the evidence branch once its PR is closed and its blobs are on the dataset. This
uses git plumbing and a separate index, so it never touches the work tree.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from openinterpretability.core.records import evidence

BRANCH_PREFIX = "evidence/"


class GitError(subprocess.CalledProcessError):
    """A git command failed. The message includes what git wrote to standard error (#14767).

    Examples:
        >>> print(GitError(128, ["git", "fetch"], stderr=b"fatal: no route\\n"))
        Command '['git', 'fetch']' returned non-zero exit status 128. fatal: no route
    """

    def __str__(self) -> str:
        """The usual message, then git's standard error."""
        return f"{super().__str__()} {self.stderr.decode(errors='replace').strip()}"


def _git(*args: str, env: dict | None = None, data: bytes | None = None) -> bytes:
    """Run one git plumbing command and return its raw standard output.

    Args:
        *args: Git subcommand and arguments.
        env: Extra environment variables merged over ``os.environ``.
        data: Optional bytes passed to the command's standard input.

    Raises:
        GitError: The command failed.
    """
    try:
        done = subprocess.run(
            ["git", *args], input=data, capture_output=True, check=True,
            env={**os.environ, **(env or {})},
        )  # fmt: skip
    except subprocess.CalledProcessError as error:
        raise GitError(error.returncode, error.cmd, error.stdout, error.stderr) from None
    return done.stdout


def record_refs(paths: Iterable[Path]) -> set[str]:
    """The blob hashes that the slim records at ``paths`` refer to.

    Args:
        paths: Slim experiment record JSON files to inspect.

    Returns:
        The hashes.

    Examples:
        >>> path = getfixture("tmp_path") / "r.json"
        >>> _ = path.write_text('{"submission": {}}')
        >>> record_refs([path])
        set()
    """
    found = set()
    for path in paths:
        data = json.loads(Path(path).read_bytes())
        for parent, field in evidence.FIELDS:
            value = (data.get(parent) or {}).get(field)
            if evidence.is_ref(value):
                found.add(value[evidence.REF_KEY])
    return found


def _is_tensor(name: str) -> bool:
    """Whether the blob at path ``name`` is a patch's tensor, not record evidence.

    Args:
        name: The blob's path in the store.

    Returns:
        True for a path in the tensors' folder.

    Examples:
        >>> _is_tensor("tensors/ab/ab.safetensors"), _is_tensor("ab/ab.json")
        (True, False)
    """
    from openinterpretability.patches.tensors import PREFIX

    return name.startswith(f"{PREFIX}/")


def _tensor_root(root: Path | None) -> Path:
    """The tensor store inside the evidence store ``root``.

    Args:
        root: Local evidence store directory, or None for the default store.

    Returns:
        The tensors' folder of that store.
    """
    from openinterpretability.patches.tensors import PREFIX

    return (root or evidence.store_dir()) / PREFIX


def _store(name: str, data: bytes, root: Path | None) -> None:
    """Write blob ``data``, whose hash the caller checked, at its path ``name``.

    Args:
        name: The blob's path in the store.
        data: The blob's bytes.
        root: Local evidence store directory, or None for the default store.
    """
    from openinterpretability.patches.tensors import put_bytes

    if _is_tensor(name):
        put_bytes(data, _tensor_root(root))
    else:
        evidence.put(data, root)


def _read(name: str, root: Path | None) -> bytes:
    """The bytes of the blob at path ``name``, with the hash checked, fetched if missing.

    Args:
        name: The blob's path in the store.
        root: Local evidence store directory, or None for the default store.

    Returns:
        The blob's bytes.
    """
    from openinterpretability.patches.tensors import get_bytes

    sha = Path(name).stem
    return get_bytes(sha, _tensor_root(root)) if _is_tensor(name) else evidence.get(sha, root)


def blob_names(shas: Iterable[str], tensors: Iterable[str] = ()) -> set[str]:
    """The store paths of the evidence blobs ``shas`` and the patch tensors ``tensors``.

    Args:
        shas: Hashes of record evidence blobs.
        tensors: Hashes of patch tensors.

    Returns:
        The set of paths.

    Examples:
        >>> sorted(blob_names(["a" * 64], ["b" * 64]))[0].startswith("aa/")
        True
    """
    from openinterpretability.patches.tensors import blob_name

    return {evidence.blob_name(s) for s in shas} | {blob_name(t) for t in tensors}


def blob_commit(shas: Iterable[str], root: Path | None = None, tensors: Iterable[str] = ()) -> str:
    """A commit with no parent whose tree holds each blob at its store path.

    Args:
        shas: Hex SHA-256 blob hashes to pack into the orphan commit tree.
        root: Optional local evidence store directory. Uses the default store when ``None``.
        tensors: Hashes of patch tensors to pack too (#13495).

    Returns:
        The commit's hash.
    """
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        for name in sorted(blob_names(shas, tensors)):
            data = _read(name, root)  # checks the hash
            oid = _git("hash-object", "-w", "--stdin", data=data).decode().strip()
            _git("update-index", "--add", "--cacheinfo", f"100644,{oid},{name}", env=env)
        tree = _git("write-tree", env=env).decode().strip()
    return _git("commit-tree", tree, "-m", "Evidence blobs (issue #3254)").decode().strip()


PUSH_TRIES = 5  # how often push reads the branch again when another push lands first


def remote_head(target: str, remote: str = "origin") -> str | None:
    """The commit that branch ``target`` points to on ``remote``.

    Args:
        target: The branch's name, such as ``evidence/experiment/x``.
        remote: The remote.

    Returns:
        The commit's hash, or None when the remote has no such branch.
    """
    out = _git("ls-remote", "--heads", remote, f"refs/heads/{target}").decode().split()
    return out[0] if out else None


def push(
    branch: str, shas: Iterable[str], remote: str = "origin", tensors: Iterable[str] = ()
) -> str:
    """Add the blobs to ``evidence/<branch>`` on ``remote``.

    The push only adds blobs, and never drops one. A branch name can come back: a second
    revision of one neuron gets the same experiment branch as the first. The first PR's
    blobs then wait on this branch until the deploy uploads them. A push that replaced the
    branch would lose them, and #6166 lost the blob of a merged record that way. So
    the new commit holds the blobs that the branch already has, as well as ``shas``. The
    push is leased on the commit that was read. If another push lands in between, the push
    reads the branch again, up to :data:`PUSH_TRIES` times.

    Args:
        branch: The PR's branch. The blobs go to ``evidence/<branch>``.
        shas: The hashes of the blobs to add. Each one is in the local store.
        remote: The remote.
        tensors: The hashes of patch tensors to add. Each one is in the local store.

    Returns:
        The evidence branch's name.

    Raises:
        RuntimeError: Other pushes kept landing first, :data:`PUSH_TRIES` times.
    """
    target = BRANCH_PREFIX + branch
    shas, tensors = set(shas), set(tensors)
    for _ in range(PUSH_TRIES):
        old = remote_head(target, remote)
        kept: set[str] = set()
        if old:
            _git("fetch", "--quiet", remote, f"refs/heads/{target}")
            load_branch(old)  # into the local store, so blob_commit can read them
            kept = {name for name, _ in _tree(old)}
        kept_tensors = {Path(n).stem for n in kept if _is_tensor(n)}
        kept_shas = {Path(n).stem for n in kept} - kept_tensors
        commit = blob_commit(shas | kept_shas, None, tensors | kept_tensors)
        lease = f"--force-with-lease=refs/heads/{target}:{old or ''}"
        try:
            _git("push", lease, remote, f"{commit}:refs/heads/{target}")
        except subprocess.CalledProcessError:
            continue  # the branch moved after it was read: read it again
        return target
    raise RuntimeError(f"{target}: other pushes kept landing first ({PUSH_TRIES} tries)")


def load_branch(ref: str, root: Path | None = None, only: set[str] | None = None) -> list[str]:
    """Copy the blobs of ``ref`` into the local store, checking each hash; return them.

    With ``only``, it copies only the blobs whose hashes are in it.

    Args:
        ref: Git ref or commit whose tree contains evidence blobs.
        root: Optional local evidence store directory to write verified blobs into.
        only: Optional subset of hex SHA-256 hashes to copy. Copies all when ``None``.

    Returns:
        The hashes of the copied blobs.

    Raises:
        evidence.EvidenceMissing: A blob does not have the hash that its path names.
    """
    loaded = []
    for name, oid in _tree(ref):
        sha = Path(name).stem
        if only is not None and sha not in only:
            continue
        data = _git("cat-file", "blob", oid)
        if evidence.sha256(data) != sha:
            raise evidence.EvidenceMissing(f"{ref}:{name} has the wrong hash")
        _store(name, data, root)
        loaded.append(sha)
    return loaded


def _tree(ref: str) -> list[tuple[str, str]]:
    """The ``(path, object id)`` of each blob in the tree of ``ref``.

    Args:
        ref: Git ref or commit of an evidence branch.

    Returns:
        One pair for each blob.
    """
    pairs = []
    for line in _git("ls-tree", "-r", ref).decode().splitlines():
        meta, name = line.split("\t", 1)
        pairs.append((name, meta.split()[2]))
    return pairs


def find_in_branches(
    sha: str, refs: Sequence[str], root: Path | None = None, name: str | None = None
) -> bytes | None:
    """Find blob ``sha`` across ``refs`` in one batch-check, store it, and return its bytes.

    Args:
        sha: Hex SHA-256 of the requested evidence blob.
        refs: Local git refs (such as ``refs/evidence/*``) to search.
        root: Optional local evidence store directory.
        name: The blob's path, or None for the evidence path of ``sha``. A patch's tensor
            gives its own path (#13495).

    Returns:
        Verified blob bytes when any ref holds ``sha``, else ``None``.
    """
    if not refs:
        return None
    name = name or evidence.blob_name(sha)
    # One batch-check avoids spawning one git subprocess per evidence branch (#7005).
    query = "".join(f"{ref}:{name}\n" for ref in refs).encode()
    lines = _git("cat-file", "--batch-check", data=query).decode().splitlines()
    for line in lines:
        oid, kind, *_ = line.split()
        if kind != "blob":
            continue
        data = _git("cat-file", "blob", oid)
        if evidence.sha256(data) != sha:
            continue
        _store(name, data, root)
        return data
    return None


def upload(
    shas: Sequence[str], root: Path | None = None, api=None, tensors: Sequence[str] = ()
) -> int:
    """Upload the blobs to the evidence dataset (``core.evidence.EVIDENCE_REPO``); return how many.

    The dataset is created, public, only if it doesn't exist yet. So a token with write
    access to that one dataset is enough once it exists.

    Args:
        shas: Hex SHA-256 hashes of local evidence blobs to upload.
        root: Optional local evidence store directory to read blobs from.
        api: Optional ``HfApi`` client. Constructs a default client when ``None``.
        tensors: Hashes of patch tensors to upload too (#13495).

    Returns:
        How many blobs it uploaded.
    """
    names = blob_names(shas, tensors)
    if not names:
        return 0
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    if not api.repo_exists(evidence.EVIDENCE_REPO, repo_type="dataset"):
        api.create_repo(evidence.EVIDENCE_REPO, repo_type="dataset", private=False)
    with tempfile.TemporaryDirectory() as tmp:
        for name in sorted(names):
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_read(name, root))
        api.upload_folder(
            repo_id=evidence.EVIDENCE_REPO, repo_type="dataset", folder_path=tmp,
            commit_message=f"{len(names)} evidence blobs (issue #3254)",
        )  # fmt: skip
    return len(names)


LOCAL_REFS = "refs/evidence/"
"""Where :func:`fetch_branches` puts the remote's evidence branches."""


FETCH_TRIES = 3  # how often fetch_branches tries before it raises git's error
FETCH_PAUSE = 5.0  # seconds between two tries
STALL_ENV = {"GIT_HTTP_LOW_SPEED_LIMIT": "1", "GIT_HTTP_LOW_SPEED_TIME": "60"}
"""Make git give up on a server that sends under 1 byte/s for 60 s.

It doesn't cover a connection that never opens. curl ends that one after 300 s.
"""


def fetch_branches(remote: str = "origin") -> None:
    """Fetch every ``evidence/*`` branch of ``remote`` to :data:`LOCAL_REFS`.

    A fetch from GitHub can stall and fail, and work a moment later (#14767). So a failed
    fetch is tried again, up to :data:`FETCH_TRIES` times in all. Each failure that is tried
    again is printed to standard error. The last one raises :class:`GitError`.

    Args:
        remote: Git remote name to fetch evidence branches from.
    """
    refspec = f"refs/heads/{BRANCH_PREFIX}*:{LOCAL_REFS}*"
    fetch = ("fetch", "--quiet", "--force", remote, refspec)
    for _ in range(FETCH_TRIES - 1):
        try:
            _git(*fetch, env=STALL_ENV)
            return
        except GitError as error:
            print(f"{error}\nTrying again in {FETCH_PAUSE:g} s", file=sys.stderr)
            time.sleep(FETCH_PAUSE)
    _git(*fetch, env=STALL_ENV)


def publish_missing(paths: Iterable[Path], root: Path | None = None, api=None,
                    patches: Iterable[Path] = ()):  # fmt: skip
    """Upload the blobs that the records at ``paths`` refer to and the dataset lacks.

    It reads them from the evidence branches under :data:`LOCAL_REFS`, so only blobs that
    a merged record names are published. Return ``(uploaded, still missing)``: the number
    uploaded, and the sorted hashes that no branch holds.

    Args:
        paths: Merged record JSON files whose referenced blobs must exist on the dataset.
        root: Optional local evidence store directory used as staging cache.
        api: Optional ``HfApi`` client. Constructs a default client when ``None``.
        patches: Merged patch records whose tensors must exist on the dataset (#13495).

    Returns:
        The pair ``(uploaded, still missing)``.
    """
    from openinterpretability.patches.tensors import patch_refs

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    # A record's blobs and a patch's tensors are looked up and loaded the same way. Only
    # the upload must know which is which, since each kind has its own path.
    tensors = patch_refs(patches)
    wanted = record_refs(paths) | tensors
    have = set()
    if api.repo_exists(evidence.EVIDENCE_REPO, repo_type="dataset"):
        files = api.list_repo_files(evidence.EVIDENCE_REPO, repo_type="dataset")
        have = {Path(f).stem for f in files}
    need = wanted - have
    found: set[str] = set()
    refs = _git("for-each-ref", "--format=%(refname)", LOCAL_REFS).decode().split()
    for ref in refs:
        if need - found:
            found.update(load_branch(ref, root, only=need - found))
    uploaded = upload(sorted(found - tensors), root, api, sorted(found & tensors))
    return uploaded, sorted(need - found)


def unresolved(paths: Iterable[Path]) -> list[str]:
    """``path: reason`` for each record whose evidence can't be had or has a wrong hash.

    Args:
        paths: Experiment record JSON files to validate for resolvable evidence blobs.

    Returns:
        One line for each such record.
    """
    from openinterpretability.core.schemas import AuditRecord

    problems = []
    for path in paths:
        try:
            AuditRecord.model_validate_json(Path(path).read_bytes())
        except evidence.EvidenceMissing as exc:
            problems.append(f"{path}: {exc}")
    return problems


def unresolved_tensors(paths: Iterable[Path]) -> list[str]:
    """``path: reason`` for each tensor of the patches at ``paths`` that can't be had (#13495).

    Args:
        paths: Patch record JSON files to check.

    Returns:
        One line for each missing tensor.

    Examples:
        >>> unresolved_tensors([])
        []
    """
    from openinterpretability.patches.tensors import get_bytes, patch_refs

    problems = []
    for path in paths:
        for sha in sorted(patch_refs([path])):
            try:
                get_bytes(sha)
            except ValueError as exc:
                problems.append(f"{path}: {exc}")
    return problems
