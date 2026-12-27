"""Probe hardness (scripts/probe_hardness.py, issue #3208)."""

import importlib.util
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "probe_hardness", Path(__file__).parents[1] / "scripts" / "probe_hardness.py"
)
ph = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ph)


@pytest.mark.parametrize(
    ("model", "group"),
    [
        ("external/claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("external/deepseek-flash[1m]", "deepseek-flash"),
        ("deepseek/deepseek-flash", "deepseek-flash"),
        ("external/muse-spark-1-3-contributor", "muse-spark-1.3-contributor"),
        ("external/muse-spark-1.3", "muse-spark-1.3"),
        ("plain-model", "plain-model"),
    ],
)
def test_reviewer_group(model, group):
    assert ph.reviewer_group(model) == group


def test_contributor_and_rereviewer():
    assert ph.contributor_of("muse-spark-1.3-contributor") == ph.CONTRIBUTOR
    assert ph.contributor_of("muse-spark-1.3") == ph.MAINTAINER
    # A record is never reviewed again by its own reviewer model.
    assert ph.rereviewer_for("claude-sonnet-5-5") == ph.OPUS
    assert ph.rereviewer_for("deepseek-flash") == ph.SONNET


def _record(root: Path, unit: str, name: str, status: str, reviewer: str, protocol="0.8"):
    folder = root / "m" / "L1" / unit
    folder.mkdir(parents=True, exist_ok=True)
    verdict = {"status": status, "reviewer_agent_model": reviewer,
               "policy": {"protocol_version": protocol} if protocol else None}  # fmt: skip
    (folder / f"{name}.json").write_text(json.dumps({"verdict": verdict}))


def test_eligible_keeps_verified_poles_under_the_protocols(tmp_path):
    _record(tmp_path, "N1-positive", "a", "VERIFIED", "external/deepseek-flash[1m]")
    _record(tmp_path, "N1-positive", "b", "REJECTED", "external/deepseek-flash")
    _record(tmp_path, "N2-positive", "a", "VERIFIED", "external/deepseek-flash", "0.6")
    _record(tmp_path, "N3-positive", "a", "VERIFIED", "external/deepseek-flash", None)
    _record(tmp_path, "N4-positive", "a", "VERIFIED", "external/muse-spark", "0.10")
    rows = ph.eligible(tmp_path)
    assert [(Path(r["record"]).parent.name, r["group"]) for r in rows] == [
        ("N1-positive", "deepseek-flash"),
        ("N4-positive", "muse-spark"),
    ]
    assert rows[0]["unit"] == str(tmp_path / "m" / "L1" / "N1-positive")


def _rows(group: str, units: list[str]) -> list[dict]:
    return [{"record": f"{u}/{group}.json", "unit": u, "group": group} for u in units]


def test_draw_samples_large_groups_once_per_unit():
    rows = (
        _rows("a", ["u1", "u2", "u3", "u3"])  # u3 twice in one group
        + _rows("b", ["u1", "u2", "u3", "u4", "u5"])  # shares u1–u3 with group a
        + _rows("small", ["u9"])  # below min_group
    )
    picked = ph.draw(rows, per_group=2, min_group=3, seed=1)
    assert [r["id"] for r in picked] == ["s00", "s01", "s02", "s03"]
    assert sorted(r["group"] for r in picked) == ["a", "a", "b", "b"]
    assert len({r["unit"] for r in picked}) == 4
    assert all(r["rereviewer"] == ph.SONNET and r["contributor"] == ph.MAINTAINER for r in picked)
    assert picked == ph.draw(rows, per_group=2, min_group=3, seed=1)


def test_draw_takes_what_a_small_pool_has():
    rows = _rows("a", ["u1", "u2", "u3"]) + _rows("b", ["u1", "u2", "u3"])
    picked = ph.draw(rows, per_group=2, min_group=3, seed=0)
    assert len(picked) == 3  # group b has only one unit that group a didn't take


def _result(outcome: str, ba: float, gates: dict) -> dict:
    return {"outcome": outcome, "balanced_accuracy": ba, "gates": gates}


ROWS = [
    {"id": "s00", "group": "g1", "contributor": ph.MAINTAINER,
     "original": _result("VERIFIED", 0.9, {"x": True, "y": True}),
     "rereview": _result("VERIFIED", 0.8, {"x": True, "y": True})},
    {"id": "s01", "group": "g2", "contributor": ph.CONTRIBUTOR,
     "original": _result("VERIFIED", 0.7, {"x": True, "y": True}),
     "rereview": _result("REJECTED", 0.5, {"x": False, "y": True})},
]  # fmt: skip


def test_hold_table_splits_and_totals():
    table = ph.hold_table(ROWS, "group", "Original reviewer")
    lines = table.splitlines()
    assert lines[0].startswith("| Original reviewer | Records |")
    assert lines[2].startswith("| `g1` | 1 | 100.0% ") and "0.900 → 0.800" in lines[2]
    assert lines[3].startswith("| `g2` | 1 | 100.0% ") and "| 0.0% [" in lines[3]
    assert lines[4].startswith("| **All** | 2 | 100.0% ") and "| 50.0% [" in lines[4]
    assert "0.800 → 0.650" in lines[4]


def test_gate_table_counts_failures_per_arm():
    assert ph.gate_table(ROWS).splitlines()[2:] == ["| `x` | 0 | 1 |", "| `y` | 0 | 0 |"]


def test_sample_report_and_load(tmp_path, monkeypatch):
    work = tmp_path / "work"
    monkeypatch.setattr(ph, "SAMPLE", work / "sample.jsonl")
    monkeypatch.setattr(ph, "RESULTS", work / "results")
    wiki = tmp_path / "wiki"
    for i in range(3):
        _record(wiki, f"N{i}-positive", "a", "VERIFIED", "external/claude-sonnet-5-5")
    monkeypatch.setattr(ph, "MIN_GROUP", 3)
    runner = CliRunner()
    result = runner.invoke(ph.cli, ["sample", "--wiki-dir", str(wiki), "--per-group", "2"])
    assert result.exit_code == 0, result.output
    sample = ph.load_sample()
    assert len(sample) == 2 and {r["rereviewer"] for r in sample} == {ph.OPUS}
    again = runner.invoke(ph.cli, ["sample", "--wiki-dir", str(wiki)])
    assert again.exit_code != 0 and "frozen" in again.output
    out = tmp_path / "out.jsonl"
    empty = runner.invoke(ph.cli, ["report", "--out", str(out)])
    assert empty.exit_code != 0 and "no record is measured" in empty.output
    (work / "results").mkdir()
    measured = {"original": ROWS[0]["original"], "rereview": ROWS[1]["rereview"]}
    (work / "results" / f"{sample[0]['id']}.json").write_text(json.dumps(measured))
    done = runner.invoke(ph.cli, ["report", "--out", str(out)])
    assert done.exit_code == 0, done.output
    assert "| `claude-sonnet-5-5` | 1 | 100.0% " in done.output
    assert [json.loads(line)["id"] for line in out.open()] == [sample[0]["id"]]


def test_second_sample_keeps_the_records_that_did_not_hold(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setattr(ph, "SAMPLE", work / "sample.jsonl")
    monkeypatch.setattr(ph, "RESULTS", work / "results")
    (work / "results").mkdir()
    ids = ["s0", "s1", "s2"]
    (work / "sample.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
    for i, outcome in [("s0", "VERIFIED"), ("s1", "NEEDS_REVISION")]:  # s2 is not measured
        (work / "results" / f"{i}.json").write_text(json.dumps({"rereview": {"outcome": outcome}}))
    assert [r["id"] for r in ph.second_sample()] == ["s1"]


def test_second_table_counts_records_that_hold_the_second_time():
    def row(first, second):
        return {"first": {"outcome": first, "balanced_accuracy": 0.5},
                "second": {"outcome": second, "balanced_accuracy": 0.7}}  # fmt: skip

    table = ph.second_table([row("REJECTED", "VERIFIED"), row("REJECTED", "REJECTED"),
                             row("NEEDS_REVISION", "NEEDS_REVISION")])  # fmt: skip
    lines = table.splitlines()
    assert lines[2].startswith("| `NEEDS_REVISION` | 1 | 0.0%")
    assert lines[3].startswith("| `REJECTED` | 2 | 50.0%")
    assert lines[4].startswith("| **All** | 3 | 33.3%")


def test_second_rows_and_report(tmp_path, monkeypatch):
    work = tmp_path / "work"
    for name in ("results", "results-2"):
        (work / name).mkdir(parents=True)
    monkeypatch.setattr(ph, "SAMPLE", work / "sample.jsonl")
    monkeypatch.setattr(ph, "RESULTS", work / "results")
    monkeypatch.setattr(ph, "SECOND_RESULTS", work / "results-2")
    (work / "sample.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ("a", "b")))
    for i in ("a", "b"):
        first = {"rereview": {"outcome": "REJECTED", "balanced_accuracy": 0.4}}
        (work / "results" / f"{i}.json").write_text(json.dumps(first))
    done = {"rereview": {"outcome": "VERIFIED", "balanced_accuracy": 0.9}}
    (work / "results-2" / "a.json").write_text(json.dumps(done))  # b is not measured yet
    assert [r["id"] for r in ph.second_rows()] == ["a"]
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(ph.cli, ["report-second", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "| **All** | 1 | 100.0%" in result.output and "VERIFIED: 1" in result.output
    (work / "results-2" / "a.json").unlink()
    empty = CliRunner().invoke(ph.cli, ["report-second", "--out", str(out)])
    assert empty.exit_code != 0 and "no record is measured" in empty.output
