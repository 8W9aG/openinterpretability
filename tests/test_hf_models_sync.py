"""Keeping the Hub in line with hf_models/ (scripts/hf_models_sync.py, #3172)."""

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
_SPEC = importlib.util.spec_from_file_location("hf_models_sync", SCRIPTS / "hf_models_sync.py")
sync = importlib.util.module_from_spec(_SPEC)
sys.modules["hf_models_sync"] = sync  # the dataclasses look their module up there
_SPEC.loader.exec_module(sync)

NAME = "qwen2.5-0.5b-transcoders"
REPO = "sackfield/qwen2.5-0.5b-transcoders"


def blob(data: bytes):
    return SimpleNamespace(blob_id=sync.git_blob_sha(data), lfs=None)


def lfs(data: bytes):
    return SimpleNamespace(
        blob_id="x", lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
    )


class FakeApi:
    """A stand-in for ``HfApi``: one repository's files, and the commits made to it."""

    def __init__(self, hub: dict):
        self.hub = hub
        self.commits = []

    def model_info(self, repo, revision, files_metadata):
        assert (repo, revision, files_metadata) == (REPO, "main", True)
        sibs = [
            SimpleNamespace(rfilename=k, blob_id=v.blob_id, lfs=v.lfs) for k, v in self.hub.items()
        ]
        return SimpleNamespace(siblings=sibs)

    def create_commit(self, repo, operations, commit_message, revision):
        self.commits.append(
            (repo, [op.path_in_repo for op in operations], commit_message, revision)
        )
        return SimpleNamespace(commit_url=f"https://huggingface.co/{repo}/commit/abc")


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A git repository with hf_models/<NAME>/ holding a card, metadata and weights."""
    folder = tmp_path / "hf_models" / NAME
    folder.mkdir(parents=True)
    (folder / "README.md").write_bytes(b"card\n")
    (folder / "layer_0.json").write_bytes(b"{}\n")
    (folder / "layer_0.safetensors").write_bytes(b"weights")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    monkeypatch.setattr(sync, "ROOT", tmp_path)
    return folder


def test_git_blob_sha_matches_git():
    out = subprocess.run(["git", "hash-object", "--stdin"], input=b"card\n", capture_output=True)
    assert sync.git_blob_sha(b"card\n") == out.stdout.decode().strip()


def test_same_as_hub_reads_lfs_by_sha256():
    assert sync.same_as_hub(b"a", lfs(b"a"))
    assert not sync.same_as_hub(b"a", lfs(b"b"))
    assert sync.same_as_hub(b"a", blob(b"a"))
    assert not sync.same_as_hub(b"a", blob(b"b"))


def test_hub_repo_comes_from_the_preset():
    assert sync.hub_repo(NAME) == REPO
    with pytest.raises(ValueError):
        sync.hub_repo("no-such-dictionary")


def test_folders_lists_the_tracked_folders_only(tree):
    (tree.parent / "NOTES.md").write_text("not a repository\n")
    subprocess.run(["git", "-C", str(sync.ROOT), "add", "-A"], check=True)
    assert sync.folders() == [NAME]


def test_changes_finds_changed_and_new_files_and_skips_weights(tree):
    api = FakeApi({"README.md": blob(b"old card\n"), "layer_0.safetensors": lfs(b"other")})
    folder = f"hf_models/{NAME}"
    found = sync.changes(api, REPO, folder, sync.tracked_files(folder))
    assert found == [sync.Change("README.md", new=False), sync.Change("layer_0.json", new=True)]


def test_check_prints_and_does_not_push(tree, capsys):
    api = FakeApi({"README.md": blob(b"old card\n"), "layer_0.json": blob(b"{}\n")})
    assert sync.main([], api=api) == 0
    assert api.commits == []
    out = capsys.readouterr().out
    assert f"hf_models/{NAME}/README.md: differs from {REPO} main" in out
    assert "layer_0.json" not in out


def test_push_uploads_only_the_differing_files_in_one_commit(tree, capsys):
    api = FakeApi({"README.md": blob(b"old card\n"), "layer_0.json": blob(b"{}\n")})
    assert sync.main(["--push"], api=api) == 0
    head = subprocess.run(
        ["git", "-C", str(sync.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    [(repo, paths, message, revision)] = api.commits
    assert (repo, paths, revision) == (REPO, ["README.md"], "main")
    assert head.stdout.strip() in message
    assert f"pushed 1 file(s): https://huggingface.co/{REPO}/commit/abc" in capsys.readouterr().out


def test_push_makes_no_commit_when_the_hub_is_the_same(tree, capsys):
    api = FakeApi({"README.md": blob(b"card\n"), "layer_0.json": blob(b"{}\n")})
    assert sync.main(["--push"], api=api) == 0
    assert api.commits == []
    assert f"hf_models/{NAME}: same as {REPO} main" in capsys.readouterr().out


def test_a_folder_with_no_preset_fails(tree, capsys):
    tree.rename(tree.parent / "unknown")
    subprocess.run(["git", "-C", str(sync.ROOT), "add", "-A"], check=True)
    assert sync.main([], api=FakeApi({})) == 1
    assert "no dictionary preset named 'unknown'" in capsys.readouterr().err


def test_main_makes_an_hf_api_when_given_none(tree, monkeypatch, capsys):
    import huggingface_hub

    fake = FakeApi({"README.md": blob(b"card\n"), "layer_0.json": blob(b"{}\n")})
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: fake)
    assert sync.main([]) == 0
    assert "same as" in capsys.readouterr().out
