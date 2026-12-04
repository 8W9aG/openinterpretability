"""The guard that undoes forbidden GitHub Wiki edits (builder/github_wiki_guard.py, #3253)."""

import subprocess

import pytest
from click.testing import CliRunner

from openinterpretability.builder import github_wiki_guard as guard
from openinterpretability.cli import cli

PAGE = "# Title\n\nThe claim.\n\n## Discussion\n\nA note.\n"


def _git(wiki, *args, email="someone@example.com"):
    env = {
        "GIT_AUTHOR_NAME": "a",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "a",
        "GIT_COMMITTER_EMAIL": email,
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        "HOME": str(wiki),
    }
    subprocess.run(["git", "-C", str(wiki), *args], check=True, capture_output=True, env=env)


def _commit(wiki, email):
    _git(wiki, "add", "-A")
    _git(wiki, "commit", "-q", "--allow-empty", "-m", "c", email=email)


@pytest.fixture
def wiki(tmp_path):
    """A wiki checkout: a person's first commit, then the export's commit with two pages."""
    root = tmp_path / "wiki"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "Home.md").write_text("# Home by hand\n")
    _commit(root, "owner@example.com")
    (root / "Home.md").write_text("# Home\n")
    (root / "Page.md").write_text(PAGE)
    _commit(root, guard.EXPORT_EMAIL)
    return root


def test_guarded_text_keeps_the_exported_text_and_the_edited_discussion():
    edited = "# Changed\n\n## Discussion\n\nA new note.\n"
    assert guard.guarded_text(PAGE, edited) == (
        "# Title\n\nThe claim.\n\n## Discussion\n\nA new note.\n"
    )


def test_guarded_text_reads_a_discussion_with_crlf_line_ends():
    edited = PAGE.replace("A note.", "A new note.").replace("\n", "\r\n")
    assert guard.guarded_text(PAGE, edited) == PAGE.replace("A note.", "A new note.")


@pytest.mark.parametrize(
    ("exported", "edited", "allowed"),
    [
        ("# T\n", "# X\n", "# T\n"),  # no Discussion section: nothing may change
        (PAGE, "# Title\n\nNo heading now.\n", PAGE),  # the edit removed the heading
        (PAGE, None, PAGE),  # a deleted page comes back
        (None, "# New\n", None),  # a created page goes
        (None, None, None),
        (PAGE, PAGE, PAGE),
    ],
)
def test_guarded_text_undoes_every_other_change(exported, edited, allowed):
    assert guard.guarded_text(exported, edited) == allowed


def test_guarded_text_splits_each_page_at_its_first_discussion_heading():
    twice = "# T\n\n## Discussion\n\nA\n\n## Discussion\n\nB\n"
    assert guard.guarded_text(twice, PAGE) == "# T\n\n## Discussion\n\nA note.\n"
    assert guard.guarded_text(PAGE, twice) == (
        "# Title\n\nThe claim.\n\n## Discussion\n\nA\n\n## Discussion\n\nB\n"
    )


def test_git_fails_loudly(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        guard._git(tmp_path, "no-such-command")


def test_guard_wiki_removes_a_created_page_whose_name_looks_like_an_option(wiki):
    (wiki / "--name-only.md").write_text("# Mine\n")
    assert guard.guard_wiki(wiki) == ["--name-only.md"]
    assert not (wiki / "--name-only.md").exists()


def test_guard_wiki_undoes_a_rename(wiki):
    _git(wiki, "mv", "Page.md", "Moved.md")
    _commit(wiki, "someone@example.com")
    assert guard.guard_wiki(wiki) == ["Moved.md", "Page.md"]
    assert (wiki / "Page.md").read_text() == PAGE
    assert not (wiki / "Moved.md").exists()


def test_guard_wiki_goes_on_after_an_allowed_edit(wiki):
    (wiki / "Page.md").write_text(PAGE.replace("A note.", "A reply."))
    (wiki / "Squat.md").write_text("# Mine\n")
    assert guard.guard_wiki(wiki) == ["Squat.md"]
    assert (wiki / "Page.md").read_text() == PAGE.replace("A note.", "A reply.")


def test_guard_wiki_leaves_ignored_files_alone(wiki):
    (wiki / ".gitignore").write_text("*.tmp\n")
    _commit(wiki, guard.EXPORT_EMAIL)
    (wiki / "scratch.tmp").write_text("x")
    assert guard.guard_wiki(wiki) == []
    assert (wiki / "scratch.tmp").exists()


def test_export_commit_is_the_newest_export_commit(wiki):
    head = subprocess.run(["git", "-C", str(wiki), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    (wiki / "Home.md").write_text("# Home edited\n")
    _commit(wiki, "someone@example.com")
    assert guard.export_commit(wiki) == head


def test_export_commit_needs_an_export_commit(tmp_path):
    root = tmp_path / "w"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "Home.md").write_text("# Home\n")
    _commit(root, "owner@example.com")
    with pytest.raises(guard.NoExportCommit, match="no commit by"):
        guard.export_commit(root)


def test_guard_wiki_undoes_committed_and_uncommitted_edits(wiki):
    (wiki / "Page.md").write_text("# Vandal\n\n## Discussion\n\nA reply.\n")
    (wiki / "Home.md").unlink()
    (wiki / "Squat.md").write_text("# Mine\n")
    _commit(wiki, "someone@example.com")
    (wiki / "Untracked.md").write_text("# Not committed\n")

    undone = guard.guard_wiki(wiki)

    assert undone == ["Home.md", "Page.md", "Squat.md", "Untracked.md"]
    assert (wiki / "Page.md").read_text() == PAGE.replace("A note.", "A reply.")
    assert (wiki / "Home.md").read_text() == "# Home\n"
    assert not (wiki / "Squat.md").exists()
    assert not (wiki / "Untracked.md").exists()


def test_guard_wiki_keeps_a_discussion_edit_and_a_clean_wiki(wiki):
    assert guard.guard_wiki(wiki) == []
    edited = PAGE.replace("A note.", "A note.\n\nA reply.")
    (wiki / "Page.md").write_text(edited)
    _commit(wiki, "someone@example.com")
    assert guard.guard_wiki(wiki) == []
    assert (wiki / "Page.md").read_text() == edited


def test_guard_wiki_restores_a_deleted_page_in_a_directory(wiki):
    (wiki / "a" / "b").mkdir(parents=True)
    (wiki / "a" / "b" / "P.md").write_text(PAGE)
    _commit(wiki, guard.EXPORT_EMAIL)
    (wiki / "a" / "b" / "P.md").unlink()
    (wiki / "a" / "b").rmdir()
    (wiki / "a").rmdir()
    assert guard.guard_wiki(wiki) == ["a/b/P.md"]
    assert (wiki / "a" / "b" / "P.md").read_text() == PAGE


def test_cli_guard_edits_runs_before_the_export(wiki, tmp_path):
    (wiki / "Squat.md").write_text("# Mine\n")
    registry = tmp_path / "registry"
    registry.mkdir()
    result = CliRunner().invoke(
        cli,
        ["wiki", "--wiki-dir", str(registry), "--github-wiki", str(wiki), "--guard-edits",
         "--repo-url", "R"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "GitHub Wiki: undid an edit to Squat.md" in result.output
    assert "GitHub Wiki: 1 edits undone" in result.output
    assert not (wiki / "Squat.md").exists()


def test_cli_guard_edits_needs_a_github_wiki(tmp_path):
    result = CliRunner().invoke(cli, ["wiki", "--wiki-dir", str(tmp_path), "--guard-edits"])
    assert result.exit_code == 2
    assert "--guard-edits needs --github-wiki" in result.output
