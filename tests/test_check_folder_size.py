"""No package folder holds more than 25 files, past the ratchet's baseline (#8481)."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
folder_size = importlib.import_module("check_folder_size")


def files(folder: str, n: int) -> list[str]:
    """``n`` file paths directly in ``folder``."""
    return [f"{folder}/m{i}.py" for i in range(n)]


# mutmut's copy of the repo, mutants/, is git-ignored, so git lists no package file there.
@pytest.mark.skipif(ROOT.name == "mutants", reason="git lists no file in mutants/")
def test_the_repository_matches_its_baseline():
    now = folder_size.folder_counts(folder_size.tracked())
    problems = folder_size.compare(now, folder_size.read_baseline())
    assert not problems, f"{problems}; see python3 scripts/check_folder_size.py --update"


def test_a_folder_at_the_limit_passes_and_one_over_it_fails():
    assert folder_size.compare(folder_size.folder_counts(files("p", 25)), {}) == []
    assert folder_size.compare(folder_size.folder_counts(files("p", 26)), {}) == [
        "p: 26 files (max 25); move some into a subfolder"
    ]


def test_a_nested_folder_counts_on_its_own():
    now = folder_size.folder_counts(files("p", 20) + files("p/sub", 20))
    assert now == {"p": 20, "p/sub": 20}
    assert folder_size.compare(now, {}) == []


def test_a_listed_folder_may_hold_its_line_but_not_grow():
    assert folder_size.compare({"p": 30}, {"p": 30}) == []
    assert folder_size.compare({"p": 31}, {"p": 30}) == [
        "p: 31 files (the baseline allows 30); move some into a subfolder"
    ]


def test_the_list_only_shrinks():
    assert folder_size.compare({"p": 28}, {"p": 30}) == [
        "p: 28 files; lower its line in the baseline to 28"
    ]
    assert folder_size.compare({"p": 25}, {"p": 30}) == [
        "p: 25 files, at most 25; remove its line from the baseline"
    ]
    assert folder_size.compare({}, {"gone": 30}) == [
        "gone: 0 files, at most 25; remove its line from the baseline"
    ]


def repo(tmp_path: Path) -> Path:
    """A git repository whose package has one folder over the limit and one file untracked."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    package = tmp_path / folder_size.PACKAGE
    (package / "sub").mkdir(parents=True)
    for i in range(27):
        (package / f"m{i}.py").write_text("")
    (package / "sub" / "a.py").write_text("")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    (package / "untracked.py").write_text("")  # git does not list it, so it does not count
    (tmp_path / "scripts").mkdir()
    return tmp_path


def test_the_check_fails_then_update_writes_a_baseline_that_passes(tmp_path, capsys):
    root = repo(tmp_path)
    assert folder_size.main([], root) == 1
    assert "openinterpretability: 27 files (max 25)" in capsys.readouterr().out
    assert folder_size.main(["--update"], root) == 0
    baseline = root / "scripts" / folder_size.BASELINE.name
    assert folder_size.read_baseline(baseline) == {folder_size.PACKAGE: 27}
    assert baseline.read_text().startswith("# ")
    assert folder_size.main([], root) == 0


def test_the_baseline_lists_only_folders_over_the_limit_largest_first(tmp_path):
    path = tmp_path / "baseline.txt"
    assert folder_size.write_baseline({"a": 26, "b": 40, "c": 25, "d": 40}, path) == 3
    rows = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    assert rows == ["40 b", "40 d", "26 a"]
