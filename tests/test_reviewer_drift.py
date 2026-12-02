"""Reviewer drift: the frozen panel, the drift tests and the report (scripts/reviewer_drift.py)."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("reviewer_drift", _SCRIPTS / "reviewer_drift.py")
rd = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rd)


def _record(path: Path, status: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"verdict": {"status": status}}))


def test_verified_poles_needs_two_records_all_verified(tmp_path):
    gpt2 = tmp_path / "openai-community--gpt2"
    _record(gpt2 / "L1/N1-positive/20261101T000000Z.json", "VERIFIED")
    _record(gpt2 / "L1/N1-positive/20261102T000000Z.json", "VERIFIED")  # newest: kept
    _record(gpt2 / "L1/N2-positive/20261101T000000Z.json", "VERIFIED")  # one record only
    _record(gpt2 / "L1/N3-positive/20261101T000000Z.json", "VERIFIED")
    _record(gpt2 / "L1/N3-positive/20261102T000000Z.json", "REJECTED")  # not all VERIFIED
    other = tmp_path / "EleutherAI--pythia-70m"  # not a panel model
    _record(other / "L1/N1-positive/20261101T000000Z.json", "VERIFIED")
    _record(other / "L1/N1-positive/20261102T000000Z.json", "VERIFIED")
    assert rd.verified_poles(tmp_path) == [gpt2 / "L1/N1-positive/20261102T000000Z.json"]


def test_rejected_swaps_keeps_panel_models_and_rejected_only():
    rows = [
        {"model": "openai-community/gpt2", "fresh": {"outcome": "REJECTED"}},
        {"model": "openai-community/gpt2", "fresh": {"outcome": "NEEDS_REVISION"}},
        {"model": "EleutherAI/pythia-70m", "fresh": {"outcome": "REJECTED"}},
    ]
    assert rd.rejected_swaps(rows) == rows[:1]


def test_opaque_ids_hide_the_kind_order():
    rows = [{"kind": rd.GOOD, "n": i} for i in range(10)] + [
        {"kind": rd.BAD, "n": i} for i in range(10, 20)
    ]
    out = rd.opaque_ids(rows, 0)
    assert [r["id"] for r in out] == [f"u{i:02d}" for i in range(20)]
    assert sorted(r["n"] for r in out) == list(range(20))
    assert [r["kind"] for r in out] != [r["kind"] for r in rows]
    assert out == rd.opaque_ids(rows, 0)  # seeded


def test_collect_copies_only_missing_probe_sets(tmp_path):
    exchange, run = tmp_path / "x", tmp_path / "run"
    exchange.mkdir()
    run.mkdir()
    (exchange / "u00.probes.json").write_text("new")
    (exchange / "u01.probes.json").write_text("new")
    (exchange / "u00.prompt.md").write_text("prompt")
    (exchange / "u02.probes.json").write_text("bad")
    (run / "u01.probes.json").write_text("kept")
    assert rd.collect(exchange, run, lambda text: text == "new") == ["u00.probes.json"]
    assert (run / "u00.probes.json").read_text() == "new\n"  # ends with a newline
    assert (run / "u01.probes.json").read_text() == "kept"
    assert not (run / "u02.probes.json").exists()  # invalid: left for its reviewer to fix
    assert not (run / "u00.prompt.md").exists()
    assert rd.collect(tmp_path / "absent", run, bool) == []


def test_valid_probes():
    probe = {"text": "a b c", "expected_active": False, "rationale": "r"}
    assert rd.valid_probes(json.dumps({"probes": [probe] * 10}))
    assert not rd.valid_probes(json.dumps({"probes": [probe] * 31}))
    assert not rd.valid_probes("not json")


def test_mcnemar():
    assert rd.mcnemar([True, False], [True, False]) == 1.0  # no discordant pair
    # 8 discordant pairs, all one way: 2 * 0.5**8.
    assert rd.mcnemar([True] * 8, [False] * 8) == pytest.approx(2 / 256)
    # 1 against 3: 2 * (1 + 4) / 16, capped at 1 when it passes it.
    assert rd.mcnemar([True, False, False, False], [False, True, True, True]) == pytest.approx(
        10 / 16
    )
    assert rd.mcnemar([True, False], [False, True]) == 1.0


def test_ba_limit():
    assert rd.ba_limit(0.005, 20) == pytest.approx(rd.SIGMAS * math.sqrt(0.01 / 20))


def _result(uid, kind, outcome, ba):
    return {"id": uid, "kind": kind, "outcome": outcome, "balanced_accuracy": ba}


def _run(name, outcomes, ba=0.9, reviewer="r"):
    """A run: units u00–u09 good and u10–u19 bad, with these outcomes."""
    results = {}
    for i, outcome in enumerate(outcomes):
        uid = f"u{i:02d}"
        results[uid] = _result(uid, rd.GOOD if i < 10 else rd.BAD, outcome, ba)
    return {"run": name, "reviewer": reviewer, "results": results}


BASE = ["VERIFIED"] * 10 + ["REJECTED"] * 8 + ["NEEDS_REVISION"] * 2


def test_summarise():
    s = rd.summarise(list(_run("a", BASE)["results"].values()))
    assert s["units"] == 20
    assert s["good_verified"] == 1.0
    assert s["bad_rejected"] == 0.8
    assert s["verdict_balanced_accuracy"] == 1.0  # NEEDS_REVISION is not VERIFIED
    assert s["probe_balanced_accuracy"] == pytest.approx(0.9)


def test_same_run_raises_no_alert():
    c = rd.compare(_run("a", BASE), _run("b", BASE), 0.005)
    assert c["alerts"] == []
    assert c["units"] == 20
    assert c["mcnemar_p"] == 1.0
    assert c["balanced_accuracy_change"] == pytest.approx(0.0)


def test_lenient_reviewer_raises_an_alert():
    lenient = ["VERIFIED"] * 18 + ["REJECTED"] * 2  # 8 known-bad units now VERIFIED
    c = rd.compare(_run("a", BASE), _run("b", lenient), 0.005)
    assert len(c["alerts"]) == 1
    assert c["alerts"][0].startswith("VERIFIED flags changed")


def test_balanced_accuracy_shift_and_model_change_raise_alerts():
    limit = rd.ba_limit(0.005, 20)
    c = rd.compare(_run("a", BASE), _run("b", BASE, ba=0.9 - 1.5 * limit, reviewer="s"), 0.005)
    assert [a.split()[0] for a in c["alerts"]] == ["mean", "reviewer"]
    small = rd.compare(_run("a", BASE), _run("b", BASE, ba=0.9 - 0.5 * limit), 0.005)
    assert small["alerts"] == []


def test_compare_uses_only_shared_units():
    after = _run("b", BASE)
    del after["results"]["u00"]
    assert rd.compare(_run("a", BASE), after, 0.005)["units"] == 19


def test_drift_report_compares_with_baseline_and_previous():
    rows = rd.drift_report([_run("a", BASE), _run("b", BASE), _run("c", BASE)], 0.005)
    assert "vs_baseline" not in rows[0]
    assert rows[2]["vs_baseline"]["against"] == "a"
    assert rows[2]["vs_previous"]["against"] == "b"
    assert "| a | `r` | 100% | 80% | 1.00 | 0.900 | none |" in rd.table(rows)


def _write_run(runs: Path, run: dict) -> None:
    out = runs / run["run"]
    out.mkdir(parents=True)
    (out / rd.RUN_FILE).write_text(json.dumps({"run": run["run"], "reviewer": run["reviewer"]}))
    (out / rd.RESULTS).write_text("".join(json.dumps(r) + "\n" for r in run["results"].values()))


@pytest.fixture
def drift_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "RUNS", tmp_path / "runs")
    stability = tmp_path / "stability.json"
    stability.write_text(json.dumps({"noise": 0.005}))
    monkeypatch.setattr(rd, "STABILITY", stability)
    return tmp_path


def test_load_runs_skips_unmeasured_runs(drift_dir):
    _write_run(drift_dir / "runs", _run("2026-12-02", BASE))
    (drift_dir / "runs/2027-01-01").mkdir()  # prepared, not measured
    runs = rd.load_runs(drift_dir / "runs")
    assert [r["run"] for r in runs] == ["2026-12-02"]
    assert runs[0]["results"]["u00"]["outcome"] == "VERIFIED"


def test_report_writes_rows_and_exits_on_alert(drift_dir):
    _write_run(drift_dir / "runs", _run("2026-12-02", BASE))
    out = drift_dir / "drift.jsonl"
    result = CliRunner().invoke(rd.cli, ["report", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert len(out.read_text().splitlines()) == 1

    _write_run(drift_dir / "runs", _run("2027-01-01", ["VERIFIED"] * 18 + ["REJECTED"] * 2))
    result = CliRunner().invoke(rd.cli, ["report", "--out", str(out)])
    assert result.exit_code == 1
    assert "ALERT: VERIFIED flags changed" in result.output
    assert len(out.read_text().splitlines()) == 2


def test_report_without_runs_fails(drift_dir):
    (drift_dir / "runs").mkdir()
    result = CliRunner().invoke(rd.cli, ["report", "--out", str(drift_dir / "x.jsonl")])
    assert result.exit_code == 1
    assert "no run is measured yet" in result.output


def test_panel_is_frozen(tmp_path, monkeypatch):
    panel = tmp_path / "panel.jsonl"
    panel.write_text("{}\n")
    monkeypatch.setattr(rd, "PANEL", panel)
    fresh = tmp_path / "fresh.jsonl"
    fresh.write_text("")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("")
    result = CliRunner().invoke(rd.cli, ["panel", "--fresh", str(fresh), "--corpus", str(corpus)])
    assert result.exit_code == 1
    assert "the panel is frozen" in result.output


def test_prepare_refuses_an_existing_run(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "RUNS", tmp_path)
    (tmp_path / "2026-12-02").mkdir()
    (tmp_path / "2026-12-02" / rd.RUN_FILE).write_text("{}")
    result = CliRunner().invoke(rd.cli, ["prepare", "--run", "2026-12-02", "--agent-model", "m"])
    assert result.exit_code == 1
    assert "exists" in result.output
