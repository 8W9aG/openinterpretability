"""Tests for the `lint-changed` target of labinacan.mk (#13789)."""

import shutil
import subprocess
from pathlib import Path

import pytest

MAKEFILE = Path(__file__).parents[1] / "labinacan.mk"

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A git repository with one committed file and a Makefile that includes labinacan.mk."""
    (tmp_path / "Makefile").write_text(
        f"DIST_NAME := demo\nPACKAGES := demo\ninclude {MAKEFILE}\n", encoding="utf-8"
    )
    (tmp_path / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "gone.py").write_text("y = 1\n", encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    return tmp_path


def _plan(root: Path, *extra: str) -> str:
    """The commands that `make lint-changed BASE=main` would run, from a dry run."""
    result = subprocess.run(
        ["make", "-n", "lint-changed", "BASE=main", *extra],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_a_step_with_no_changed_file_is_skipped(repo):
    plan = _plan(repo)
    assert "skipped ruff check: no changed file in its scope" in plan
    assert "skipped shell: no changed file in its scope" in plan
    assert "ruff check keep.py" not in plan


def test_new_and_edited_files_are_linted_and_deleted_files_are_not(repo):
    (repo / "keep.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new.sh").write_text("true\n", encoding="utf-8")
    (repo / "gone.py").unlink()
    plan = _plan(repo)
    assert "uv run ruff check keep.py" in plan
    assert "gone.py" not in plan
    assert "new.sh" in plan
    assert "skipped ruff check" not in plan


def test_the_whole_repository_steps_always_run(repo):
    plan = _plan(repo)
    assert "scripts/check_markdown.py --changed" in plan
    assert "$(MAKE) vulture" in plan or "make vulture" in plan.replace("$(MAKE)", "make")


def test_base_is_required(repo):
    result = subprocess.run(
        ["make", "-n", "lint-changed"], cwd=repo, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "Set BASE" in result.stderr
