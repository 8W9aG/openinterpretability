"""Tests for scripts/workflow_due.py: a housekeeping job acts at most every 25 minutes."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("workflow_due", ROOT / "scripts" / "workflow_due.py")
assert spec and spec.loader
workflow_due = importlib.util.module_from_spec(spec)
sys.modules["workflow_due"] = workflow_due
spec.loader.exec_module(workflow_due)

NOW = datetime(2026, 12, 10, 2, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("finished", "expected"),
    [
        ([], True),
        (["2026-12-10T01:35:00Z"], True),  # exactly 25 minutes ago
        (["2026-12-10T01:35:01Z"], False),
        (["2026-12-10T00:00:00Z", "2026-12-10T01:59:00Z"], False),  # the newest decides
    ],
)
def test_the_job_is_due_25_minutes_after_its_last_real_run(finished, expected):
    assert workflow_due.due(finished, NOW) is expected


def test_the_gap_is_a_parameter():
    assert workflow_due.due(["2026-12-10T01:55:00Z"], NOW, minutes=5)
    assert not workflow_due.due(["2026-12-10T01:55:01Z"], NOW, minutes=5)
