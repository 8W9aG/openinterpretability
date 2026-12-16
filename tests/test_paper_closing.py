"""The issues that a branch closes, read from git for `make lint` (paper_closing.py, #6469)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import paper_closing  # noqa: E402

spec = importlib.util.spec_from_file_location("papers_script", SCRIPTS / "papers.py")
papers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(papers)


def test_fragments_and_closing_keywords_count():
    added = "changelog.d/12.fixed.md\nchangelog.d/README.md\nchangelog.d/slug.added.md\n"
    messages = "Fix it\n\nCloses #13\nfixes #14, Resolved: #15\nSee #16 and closer #17\n"
    assert paper_closing.closing_issues(added, messages) == {12, 13, 14, 15}


def test_part_of_takes_an_issue_out():
    added = "changelog.d/12.changed.md\n"
    assert paper_closing.closing_issues(added, "Part of #12\n") == set()
    assert paper_closing.closing_issues(added, "closes #13\npart of #13\n") == {12}


def test_no_fragment_and_no_keyword_is_empty():
    assert paper_closing.closing_issues("", "") == set()


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "changelog.d").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "T")
    (repo / "changelog.d" / "1.fixed.md").write_text("- old\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    _git(repo, "checkout", "-q", "-b", "work")
    return repo


def test_a_branch_reads_committed_untracked_and_message_issues(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    assert paper_closing.branch_closing("main") == set()  # the base fragment does not count
    (repo / "changelog.d" / "20.added.md").write_text("- new\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "work\n\nCloses #21")
    (repo / "changelog.d" / "22.changed.md").write_text("- untracked\n")
    assert paper_closing.branch_closing("main") == {20, 21, 22}


def test_a_fragment_that_the_base_removed_later_does_not_count(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.chdir(repo)
    _git(repo, "checkout", "-q", "main")
    _git(repo, "rm", "-q", "changelog.d/1.fixed.md")
    _git(repo, "commit", "-q", "-m", "release")
    _git(repo, "checkout", "-q", "work")  # behind main, and still holds 1.fixed.md
    assert paper_closing.branch_closing("main") == set()


def test_git_failure_gives_no_issue(tmp_path, monkeypatch):
    monkeypatch.chdir(_repo(tmp_path))
    assert paper_closing.branch_closing("no-such-branch") == set()


def test_check_reads_the_branch_only_without_closing(monkeypatch, capsys):
    monkeypatch.setattr(papers, "check", lambda: [])
    monkeypatch.setattr(papers, "named", lambda issues: [f"named {sorted(issues)}"] * bool(issues))
    monkeypatch.setattr(paper_closing, "branch_closing", lambda: {7})
    monkeypatch.setattr(sys, "argv", ["papers.py", "check"])
    assert papers.main() == 1
    assert "named [7]" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["papers.py", "check", "--closing", "#8, 9"])
    assert papers.main() == 1
    assert "named [8, 9]" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["papers.py", "check", "--closing", ""])
    assert papers.main() == 0  # CI with no closing issue: the branch is not read
