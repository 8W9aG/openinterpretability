"""Tests for scripts/stage_times.py: stage wall times by agent product (#4103)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("stage_times", ROOT / "scripts" / "stage_times.py")
assert spec and spec.loader
st = importlib.util.module_from_spec(spec)
sys.modules["stage_times"] = st
spec.loader.exec_module(st)


def record(stages, calls):
    """A record whose costs hold these stages and LLM calls."""
    costs = {"stages": [{"stage": n, "seconds": s} for n, s in stages], "llm_calls": calls}
    return {"submission": {"provenance": {"costs": costs}}, "verdict": {"timestamp": "x"}}


def call(agent, model, tokens):
    """One LLM call."""
    return {"agent": agent, "model": model, "completion_tokens": tokens}


def test_each_agent_stage_pairs_with_its_own_call_in_order():
    rec = record(
        [("judge", 5.0), ("scan", 2.0), ("judge", 7.0), ("judge", 9.0)],
        [call("judge", "external/a", 1), call("judge", "external/b", 2)],
    )
    assert st.stage_rows(rec) == [
        ("judge (a)", 5.0, 1),
        ("scan", 2.0, 0),
        ("judge (b)", 7.0, 2),
        ("judge", 9.0, 0),  # a stage with no call left keeps its own name
    ]


def test_a_record_without_costs_has_no_stages():
    assert st.stage_rows({"submission": {"provenance": {}}}) == []


def test_the_table_drops_rare_stages_and_orders_by_median():
    recs = [record([("scan", 10.0), ("proposer", 1.0)], [call("proposer", "x/m", 4)])] * 3
    recs.append(record([("rare", 99.0)], []))
    text = st.table(recs, least=3)
    lines = text.splitlines()
    assert lines[2].startswith("| `scan` | 3 | 10.0 s | 10.0–10.0 s | — |")
    assert lines[3] == "| `proposer (m)` | 3 | 1.0 s | 1.0–1.0 s | 4 |"
    assert "rare" not in text
