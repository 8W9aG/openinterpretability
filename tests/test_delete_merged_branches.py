"""Tests for scripts/delete_merged_branches.py: which experiment branches go (#10498)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "delete_merged_branches", ROOT / "scripts" / "delete_merged_branches.py"
)
assert spec and spec.loader
dmb = importlib.util.module_from_spec(spec)
sys.modules["delete_merged_branches"] = dmb
spec.loader.exec_module(dmb)

TIP = "c2c5294722a46388edced0adce72ef020ca58ccd"
MERGED = {"number": 10503, "state": "MERGED", "headRefOid": TIP}


def test_a_merged_branch_at_its_pr_head_goes():
    assert dmb.deletable(TIP, [MERGED, {"number": 7615, "state": "MERGED", "headRefOid": "x"}])


def test_the_merged_pr_number_is_returned():
    assert dmb.deletable(TIP, [MERGED]) == 10503


@pytest.mark.parametrize(
    "prs",
    [
        [],  # no PR: someone's work, not a leftover
        [{"number": 2, "state": "OPEN", "headRefOid": TIP}, MERGED],  # a new claim is open
        [MERGED, {"number": 1, "state": "OPEN", "headRefOid": "x"}],  # an older one is open
        [{"number": 2, "state": "CLOSED", "headRefOid": TIP}, MERGED],  # newest didn't merge
        [MERGED | {"headRefOid": "pushed-after-merge"}],  # a commit after the merge
    ],
)
def test_a_branch_stays(prs):
    assert dmb.deletable(TIP, prs) is None


def test_the_query_names_each_branch_under_its_alias():
    q = dmb.query("o", "r", ["experiment/a", 'experiment/b"c'])
    assert 'repository(owner: "o", name: "r")' in q
    assert 'b0: pullRequests(headRefName: "experiment/a", first: 5,' in q
    assert 'b1: pullRequests(headRefName: "experiment/b\\"c"' in q
    assert "orderBy: {field: CREATED_AT, direction: DESC}" in q
    assert "nodes { number state headRefOid }" in q


def test_delete_all_deletes_each_branch_and_counts_failures(monkeypatch, capsys):
    calls = []

    def fake_gh(*args):
        calls.append(args)
        if args[-1].endswith("/bad"):
            raise subprocess.CalledProcessError(1, args, stderr="Reference does not exist\n")
        return ""

    monkeypatch.setattr(dmb, "gh", fake_gh)
    failed = dmb.delete_all("o/r", [("experiment/bad", 1), ("experiment/good", 2)])
    assert failed == 1
    assert calls == [
        ("api", "-X", "DELETE", "repos/o/r/git/refs/heads/experiment/bad"),
        ("api", "-X", "DELETE", "repos/o/r/git/refs/heads/experiment/good"),
    ]
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "failed experiment/bad (#1): Reference does not exist",
        "deleted experiment/good (#2)",
    ]


def test_a_failure_with_no_stderr_prints_the_error(monkeypatch, capsys):
    def fake_gh(*args):
        raise subprocess.CalledProcessError(1, ["gh"])

    monkeypatch.setattr(dmb, "gh", fake_gh)
    assert dmb.delete_all("o/r", [("experiment/x", 3)]) == 1
    assert capsys.readouterr().out.startswith("failed experiment/x (#3): Command")
