"""A patch's tensors are published as the evidence blobs are (#13495)."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.records import evidence
from openinterpretability.patches import tensors
from openinterpretability.scans import evidence_branch as eb

GIT = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An empty evidence store, with no network and no branch fallback."""
    root = tmp_path / "store"
    monkeypatch.setenv(evidence.DIR_ENV, str(root))
    monkeypatch.setattr(evidence, "_fetch", lambda sha: None)
    monkeypatch.setattr(tensors, "_remote", lambda sha: None)
    return root


@pytest.fixture
def repo(tmp_path, monkeypatch, store):
    """A git repository as the working directory, with a bare ``origin``."""
    work = tmp_path / "repo"
    work.mkdir()
    subprocess.run([*GIT, "init", "-q"], cwd=work, check=True)
    monkeypatch.chdir(work)
    for key in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{key}_NAME", "t")
        monkeypatch.setenv(f"GIT_{key}_EMAIL", "t@t")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    subprocess.run(["git", "remote", "add", "origin", str(remote)], check=True)
    return remote


def _patch(path: Path, *shas: str) -> Path:
    """A patch record whose ops name ``shas``."""
    ops = [{"params": {"A": {tensors.KEY: sha}, "s": 1.0}} for sha in shas]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": "p", "ops": ops}))
    return path


def _tensor(value: float) -> str:
    """Store a one-number tensor in the default store and return its hash."""
    return tensors.put_tensor(torch.tensor([value]))[tensors.KEY]


def _tree(remote: Path, branch: str) -> list[str]:
    out = subprocess.run(["git", "ls-tree", "-r", "--name-only", branch], cwd=remote,
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return sorted(out.split())


# The tensor store


def test_blob_name_refuses_a_bad_hash():
    with pytest.raises(ValueError, match="invalid tensor_sha256"):
        tensors.blob_name("nope")


def test_get_bytes_fetches_a_missing_tensor_and_stores_it(tmp_path, monkeypatch):
    data = b"bytes"
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(tensors, "_remote", lambda s: data if s == sha else None)
    assert tensors.get_bytes(sha, tmp_path) == data
    assert (tmp_path / sha[:2] / f"{sha}.safetensors").read_bytes() == data


def test_get_bytes_reads_the_store_root_given(tmp_path, monkeypatch):
    sha = tensors.put_bytes(b"here", tmp_path / "other")
    monkeypatch.setattr(tensors, "_remote", lambda s: None)
    assert tensors.get_bytes(sha, tmp_path / "other") == b"here"


def test_a_branch_commit_reads_tensors_from_the_store_given(repo, tmp_path):
    custom = tmp_path / "custom"
    sha = tensors.put_bytes(b"only here", custom / tensors.PREFIX)
    commit = eb.blob_commit([], root=custom, tensors=[sha])
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit],
                           capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    assert names == [tensors.blob_name(sha)]


def test_get_bytes_replaces_a_bad_local_copy(tmp_path, monkeypatch):
    data = b"good"
    sha = hashlib.sha256(data).hexdigest()
    bad = tmp_path / sha[:2] / f"{sha}.safetensors"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"bad")
    monkeypatch.setattr(tensors, "_remote", lambda s: data)
    assert tensors.get_bytes(sha, tmp_path) == data


@pytest.mark.parametrize("remote", [None, b"wrong"])
def test_get_bytes_fails_when_no_place_has_the_right_bytes(tmp_path, monkeypatch, remote):
    monkeypatch.setattr(tensors, "_remote", lambda s: remote)
    with pytest.raises(ValueError, match="not in the store, the dataset or a branch"):
        tensors.get_bytes("a" * 64, tmp_path)


def test_load_fetches_a_tensor_that_a_clone_lacks(tmp_path, monkeypatch):
    from safetensors.torch import save

    data = save({"t": torch.tensor([3.0])})
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(tensors, "_remote", lambda s: data)
    assert tensors.load({tensors.KEY: sha}, tmp_path).tolist() == [3.0]


def test_remote_reads_the_dataset_first(tmp_path, monkeypatch):
    import huggingface_hub

    file = tmp_path / "blob"
    file.write_bytes(b"from the dataset")
    asked = []

    def download(repo, name, repo_type):
        asked.append((repo, name, repo_type))
        return str(file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert tensors._remote("a" * 64) == b"from the dataset"
    assert asked == [(evidence.EVIDENCE_REPO, tensors.blob_name("a" * 64), "dataset")]


def test_remote_falls_back_to_the_evidence_branches(monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("offline")

    seen = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    monkeypatch.setattr(evidence, "_from_branches",
                        lambda sha, root, name=None: seen.append(name) or b"x")  # fmt: skip
    assert tensors._remote("a" * 64) == b"x"
    assert seen == [tensors.blob_name("a" * 64)]


def test_patch_refs_reads_every_patch(tmp_path):
    one = _patch(tmp_path / "one.json", "a" * 64)
    two = _patch(tmp_path / "two.json", "b" * 64, "a" * 64)
    assert tensors.patch_refs([one, two]) == {"a" * 64, "b" * 64}


# The evidence branch


def test_a_branch_carries_tensors_at_their_own_path_and_loads_them_back(repo, tmp_path):
    record = evidence.put(b'{"e": 1}')
    tensor = _tensor(1.0)
    commit = eb.blob_commit([record], tensors=[tensor])
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", commit],
                           capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    assert sorted(names) == sorted([evidence.blob_name(record), tensors.blob_name(tensor)])
    fresh = tmp_path / "fresh"
    assert sorted(eb.load_branch(commit, fresh)) == sorted([record, tensor])
    assert (fresh / tensors.blob_name(tensor)).is_file()
    assert (fresh / evidence.blob_name(record)).is_file()


def test_a_second_push_keeps_the_first_pushs_tensors(repo, tmp_path):
    first = _tensor(1.0)
    second = _tensor(2.0)
    eb.push("fix/x", [], tensors=[first])
    (tmp_path / "store" / tensors.blob_name(first)).unlink()  # another machine pushes next
    eb.push("fix/x", [], tensors=[second])
    assert _tree(repo, "evidence/fix/x") == sorted(tensors.blob_name(s) for s in (first, second))


def test_find_in_branches_stores_a_tensor_in_the_tensor_store(repo, tmp_path):
    tensor = _tensor(4.0)
    commit = eb.blob_commit([], tensors=[tensor])
    subprocess.run(["git", "update-ref", f"{eb.LOCAL_REFS}b", commit], check=True)
    fresh = tmp_path / "fresh"
    data = eb.find_in_branches(tensor, [f"{eb.LOCAL_REFS}b"], fresh, tensors.blob_name(tensor))
    assert hashlib.sha256(data).hexdigest() == tensor
    assert (fresh / tensors.blob_name(tensor)).read_bytes() == data


class FakeApi:
    """The dataset: it has ``have``, and keeps what is uploaded."""

    def __init__(self, have=()):
        self.have = list(have)
        self.sent: list[str] = []

    def repo_exists(self, repo_id, repo_type):
        return True

    def list_repo_files(self, repo_id, repo_type):
        return self.have

    def upload_folder(self, repo_id, folder_path, **kwargs):
        root = Path(folder_path)
        self.sent += sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def test_upload_sends_tensors_at_their_path(store):
    record = evidence.put(b'{"e": 2}')
    tensor = _tensor(5.0)
    api = FakeApi()
    assert eb.upload([record], api=api, tensors=[tensor]) == 2
    assert api.sent == sorted([evidence.blob_name(record), tensors.blob_name(tensor)])


def test_upload_of_nothing_sends_nothing(store):
    assert eb.upload([], api=FakeApi(), tensors=[]) == 0


def test_publish_uploads_the_tensors_that_merged_patches_name(repo, tmp_path):
    needed = _tensor(6.0)
    published = _tensor(7.0)
    stray = _tensor(8.0)  # on the branch, named by no patch
    commit = eb.blob_commit([], tensors=[needed, published, stray])
    subprocess.run(["git", "update-ref", f"{eb.LOCAL_REFS}b", commit], check=True)
    patch = _patch(tmp_path / "wiki/patches/m/p.json", needed, published)
    api = FakeApi(have=[tensors.blob_name(published)])
    uploaded, missing = eb.publish_missing([], tmp_path / "fresh", api=api, patches=[patch])
    assert (uploaded, missing) == (1, [])
    assert api.sent == [tensors.blob_name(needed)]


def test_publish_reports_a_tensor_on_no_branch(repo, tmp_path):
    patch = _patch(tmp_path / "p.json", "c" * 64)
    assert eb.publish_missing([], api=FakeApi(), patches=[patch]) == (0, ["c" * 64])


def test_unresolved_tensors_names_each_missing_tensor(store, tmp_path):
    here = _tensor(9.0)
    patch = _patch(tmp_path / "p.json", here, "d" * 64)
    (problem,) = eb.unresolved_tensors([patch])
    assert problem.startswith(f"{patch}: tensor blob dddddddddddd")


# The CLI


def _changed(monkeypatch, patches):
    monkeypatch.setattr(
        "openinterpretability.checking.checks.changed_records", lambda wiki, base: []
    )
    monkeypatch.setattr("openinterpretability.cli.auditing.cli_evidence_store._added_patches",
                        lambda wiki, base: list(patches))  # fmt: skip


def test_push_sends_an_added_patchs_tensors(store, tmp_path, monkeypatch):
    tensor = _tensor(10.0)
    _changed(monkeypatch, [_patch(tmp_path / "p.json", tensor)])
    seen = {}

    def push(branch, shas, remote, tensors=()):
        seen.update(shas=set(shas), tensors=set(tensors))
        return f"evidence/{branch}"

    monkeypatch.setattr(eb, "push", push)
    branch = subprocess.CompletedProcess([], 0, stdout="fix/x\n")
    monkeypatch.setattr("subprocess.run", lambda *a, **k: branch)
    out = CliRunner().invoke(cli, ["evidence", "push", "--wiki-dir", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert seen == {"shas": set(), "tensors": {tensor}}
    assert "Pushed 0 evidence blobs and 1 tensors to origin/evidence/fix/x." in out.output


def test_verify_fails_on_a_patch_whose_tensor_is_missing(store, tmp_path, monkeypatch):
    _changed(monkeypatch, [_patch(tmp_path / "p.json", "e" * 64)])
    out = CliRunner().invoke(cli, ["evidence", "verify", "--wiki-dir", str(tmp_path)])
    assert out.exit_code != 0
    assert "tensor blob eeeeeeeeeeee" in out.output


def test_publish_passes_every_patch_in_the_registry(store, tmp_path, monkeypatch):
    patch = _patch(tmp_path / "wiki/patches/m/p.json", "f" * 64)
    seen = {}

    def publish_missing(records, patches=()):
        seen["patches"] = list(patches)
        return 0, []

    monkeypatch.setattr(eb, "fetch_branches", lambda remote: None)
    monkeypatch.setattr(eb, "publish_missing", publish_missing)
    out = CliRunner().invoke(cli, ["evidence", "publish", "--wiki-dir", str(tmp_path / "wiki")])
    assert out.exit_code == 0, out.output
    assert seen["patches"] == [patch]


def test_added_patches_lists_the_patch_files_that_a_branch_adds(repo, tmp_path):
    from openinterpretability.cli.auditing.cli_evidence_store import _added_patches

    (Path("README").write_text("x"))
    subprocess.run(["git", "add", "README"], check=True)
    subprocess.run([*GIT, "commit", "-qm", "base"], check=True)
    subprocess.run(["git", "branch", "base"], check=True)
    _patch(Path("wiki/patches/m/p.json"), "a" * 64)
    Path("wiki/patches/m/p.json.sig").write_text("sig")
    subprocess.run(["git", "add", "wiki"], check=True)
    subprocess.run([*GIT, "commit", "-qm", "patch"], check=True)
    assert _added_patches(Path("wiki"), "base") == [Path("wiki/patches/m/p.json")]
