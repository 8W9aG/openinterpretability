"""Tests for scripts/nightly_issue.py: when the nightly reproduction issue closes (#3184)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "nightly_issue.py"
spec = importlib.util.spec_from_file_location("nightly_issue", SCRIPT)
assert spec and spec.loader
nightly = importlib.util.module_from_spec(spec)
sys.modules["nightly_issue"] = nightly
spec.loader.exec_module(nightly)

A = "wiki/experiments/a.json"
B = "wiki/experiments/b.json"
C = "wiki/experiments/c.json"
URL = "https://github.com/o/r/actions/runs/1"


class FakeGh:
    """Answers the ``gh`` calls of the script from one issue, and records what it posts."""

    def __init__(self, number=None, body="", comments=()):
        self.number = number
        self.texts = [(nightly.BOT, body), *comments]  # (login, body), the body first
        self.calls: list[list[str]] = []
        self.posted: list[str] = []

    def __call__(self, *args: str) -> str:
        self.calls.append(list(args))
        if args[:2] == ("issue", "list"):
            return f"{self.number}\n" if self.number else ""
        if args[0] == "api":
            texts = self.texts[1:] if args[-3].endswith("/comments") else self.texts[:1]
            return "".join(json.dumps(b) + "\n" for login, b in texts if login == nightly.BOT)
        if "--body-file" in args:
            self.posted.append(Path(args[args.index("--body-file") + 1]).read_text())
        return ""

    def did(self, *start: str) -> bool:
        return any(call[: len(start)] == list(start) for call in self.calls)


@pytest.fixture
def gh(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TITLE", "Nightly reproduction failed")

    def install(**issue):
        fake = FakeGh(**issue)
        monkeypatch.setattr(nightly, "_gh", fake)
        return fake

    return install


def log(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def test_records_reads_status_lines_only():
    text = log(
        f"FAILED: {A}",
        f"::error file={A}::x",
        f"REPRODUCED: {B}",
        f"NOT REACHED: {C}",
        "FAILED: other/file.txt",
        "FAILED: wiki/experiments/../secret.json",
    )
    assert nightly.records(text) == [("FAILED", A), ("REPRODUCED", B)]


def test_the_ledger_keeps_only_failed_records_and_their_last_status():
    texts = [log(f"FAILED: {A}", f"REPRODUCED: {C}"), log(f"REPRODUCED: {A}", f"FAILED: {B}")]
    assert nightly.ledger(texts) == {A: "REPRODUCED", B: "FAILED"}


def test_a_record_that_fails_again_is_not_resolved():
    texts = [log(f"FAILED: {A}"), log(f"REPRODUCED: {A}"), log(f"FAILED: {A}")]
    assert not nightly.resolved(nightly.ledger(texts))


def test_an_issue_that_names_no_record_is_not_resolved():
    assert not nightly.resolved({})


def test_a_failed_run_opens_the_issue(gh):
    fake = gh()
    nightly.failed(log(f"FAILED: {A}", f"::error file={A}::detail text", f"REPRODUCED: {B}"), URL)
    assert fake.did("issue", "create", "--title", "Nightly reproduction failed")
    assert fake.posted == [f"Run: {URL}\n\n{nightly.FAILED_INTRO}\n\n```text\nFAILED: {A}\n```\n"]
    assert "detail text" not in fake.posted[0]


def test_a_failed_run_comments_with_the_named_records_that_reproduced(gh):
    fake = gh(number=7, body=log(f"FAILED: {A}", f"FAILED: {B}"))
    nightly.failed(log(f"FAILED: {B}", f"REPRODUCED: {A}", f"REPRODUCED: {C}"), URL)
    assert fake.did("issue", "comment", "7")
    assert not fake.did("issue", "close")
    assert f"REPRODUCED: {A}" in fake.posted[0]
    assert f"REPRODUCED: {C}" not in fake.posted[0]


def test_a_passed_run_with_no_open_issue_does_nothing(gh):
    fake = gh()
    assert nightly.passed(log(f"REPRODUCED: {A}"), URL) == "No open issue."
    assert fake.posted == []


def test_a_passed_run_that_reran_no_named_record_leaves_the_issue(gh):
    fake = gh(number=7, body=log(f"FAILED: {A}"))
    assert "none of the records" in nightly.passed(log(f"REPRODUCED: {B}"), URL)
    assert fake.posted == []
    assert not fake.did("issue", "close")


def test_a_partial_rerun_comments_and_leaves_the_issue_open(gh):
    fake = gh(number=7, body=log(f"FAILED: {A}", f"FAILED: {B}"))
    assert "others are left" in nightly.passed(log(f"REPRODUCED: {A}"), URL)
    assert fake.posted == [nightly.pass_text(URL, [f"REPRODUCED: {A}"], closing=False)]
    assert not fake.did("issue", "close")


def test_the_last_named_record_to_reproduce_closes_the_issue(gh):
    fake = gh(
        number=7,
        body=log(f"FAILED: {A}", f"FAILED: {B}"),
        comments=[(nightly.BOT, log(f"REPRODUCED: {A}"))],
    )
    assert "closed" in nightly.passed(log(f"REPRODUCED: {B}", f"REPRODUCED: {C}"), URL)
    assert fake.posted == [nightly.pass_text(URL, [f"REPRODUCED: {B}"], closing=True)]
    assert "the cause is gone" in fake.posted[0]
    assert fake.did("issue", "close", "7")


def test_comments_from_other_authors_are_not_read(gh):
    fake = gh(
        number=7,
        body=log(f"FAILED: {A}", f"FAILED: {B}"),
        comments=[("someone", log(f"REPRODUCED: {A}"))],
    )
    nightly.passed(log(f"REPRODUCED: {B}"), URL)
    assert not fake.did("issue", "close")


def test_main_reads_the_log_and_the_run(gh, monkeypatch, tmp_path, capsys):
    fake = gh(number=7, body=log(f"FAILED: {A}"))
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    (tmp_path / "reproduce.log").write_text(log(f"REPRODUCED: {A}"))
    nightly.main(["passed", "reproduce.log"])
    assert "closed" in capsys.readouterr().out
    assert fake.posted[0].startswith(f"Run: {URL}\n")


def test_main_reports_a_failure_with_no_log(gh):
    fake = gh()
    nightly.main(["failed", "missing.log"])
    assert fake.did("issue", "create")
    assert "```text\n\n```" in fake.posted[0]


def test_the_title_must_come_from_the_workflow(monkeypatch):
    monkeypatch.delenv("TITLE", raising=False)
    with pytest.raises(SystemExit, match="Set TITLE"):
        nightly.title()


def test_the_workflow_names_the_title_and_runs_the_script_on_both_outcomes():
    workflow = (ROOT / ".github/workflows/reproduce-nightly.yml").read_text()
    assert "TITLE: Nightly reproduction failed" in workflow
    assert "nightly_issue.py failed reproduce.log" in workflow
    assert "nightly_issue.py passed reproduce.log" in workflow
