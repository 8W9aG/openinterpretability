"""Exact tests for registry/users.py: commands, record paths, repo names and the cache (#6491)."""

import subprocess
from pathlib import Path

import pytest

from openinterpretability.builder.registry import users


def _fake_git(monkeypatch, log, shallow="false\n"):
    """Replace git with canned output and return the list of commands it was given."""
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        out = shallow if command[1] == "rev-parse" else log
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")

    monkeypatch.setattr(users.subprocess, "run", run)
    return calls


def test_merged_prs_sends_these_exact_git_commands(monkeypatch):
    calls = _fake_git(monkeypatch, "")
    assert users.merged_prs("wiki", ref="main") == {}
    kwargs = {"capture_output": True, "text": True}
    assert calls == [
        (["git", "rev-parse", "--is-shallow-repository"], kwargs),
        (
            [
                "git", "log", "--first-parent", "--diff-filter=A", "--name-only",
                "--format=@%s", "main", "--", "wiki/experiments/",
            ],
            kwargs,
        ),
    ]  # fmt: skip


def test_merged_prs_reads_head_by_default(monkeypatch):
    calls = _fake_git(monkeypatch, "")
    users.merged_prs("wiki")
    assert calls[1][0][6] == "HEAD"


def test_merged_prs_maps_each_record_to_its_pr(monkeypatch):
    log = "\n".join(
        [
            "wiki/experiments/early/record.json",
            "@Merge pull request #12 from a/b",
            "wiki/experiments/a/record.json",
            "wiki/experiments/a/page.md",
            "@Add things (#34)",
            "wiki/experiments/b/record.json",
            "wiki/experiments/a/record.json",
            "other/c/record.json",
            "@No number here",
            "wiki/experiments/d/record.json",
        ]
    )
    _fake_git(monkeypatch, log)
    assert users.merged_prs("wiki") == {"a/record.json": 12, "b/record.json": 34}


def test_merged_prs_is_empty_in_a_shallow_clone(monkeypatch):
    calls = _fake_git(monkeypatch, "@x (#1)\nwiki/experiments/a.json", shallow="true\n")
    assert users.merged_prs("wiki") == {}
    assert len(calls) == 1


def _fake_sources(monkeypatch, prs, authors):
    """Replace the PR and author lookups and return the calls each was given."""
    seen = {"merged": [], "authors": []}

    def merged(wiki_dir):
        seen["merged"].append(wiki_dir)
        return prs

    def found(numbers, repo):
        seen["authors"].append((numbers, repo))
        return authors

    monkeypatch.setattr(users, "merged_prs", merged)
    monkeypatch.setattr(users, "pr_authors", found)
    return seen


def test_load_users_credits_each_record_with_a_known_author(monkeypatch):
    prs = {"a.json": 1, "b.json": 2, "c.json": 1}
    seen = _fake_sources(monkeypatch, prs, {1: "alice"})
    result = users.load_users("https://github.com/Xo/rX/", wiki_dir="w")
    assert result == {"a.json": "alice", "c.json": "alice"}
    assert seen == {"merged": ["w"], "authors": [({1, 2}, "Xo/rX")]}


def test_load_users_strips_only_slashes_from_the_repo_name(monkeypatch):
    seen = _fake_sources(monkeypatch, {"a.json": 1}, {})
    assert users.load_users("https://github.com/ o/r /") == {}
    assert seen["authors"] == [({1}, " o/r ")]


def test_load_users_keeps_a_url_that_is_not_github(monkeypatch):
    seen = _fake_sources(monkeypatch, {"a.json": 1}, {})
    users.load_users("/git.example/o/r/")
    assert seen["authors"] == [({1}, "git.example/o/r")]


def test_load_users_asks_github_nothing_when_no_record_has_a_pr(monkeypatch):
    seen = _fake_sources(monkeypatch, {}, {1: "alice"})
    assert users.load_users("https://github.com/o/r") == {}
    assert seen["authors"] == []


def test_load_users_reads_the_default_wiki(monkeypatch):
    seen = _fake_sources(monkeypatch, {}, {})
    users.load_users("https://github.com/o/r")
    assert seen["merged"] == [users.DEFAULT_WIKI_DIR]


@pytest.mark.parametrize("root", [Path("/c"), None])
def test_cache_path_is_this_exact_file(monkeypatch, root):
    asked = []
    monkeypatch.setattr(users, "cache_root", lambda env, name: asked.append((env, name)) or root)
    expected = None if root is None else Path("/c/pr-authors.json")
    assert users._cache_path() == expected
    assert asked == [("OPENINTERPRETABILITY_PR_AUTHORS_CACHE", "pr-authors")]
