"""``scripts/reprobe_verdicts.py``: do verdicts hold on a new probe set (#10661)."""

import importlib.util
import json
import math
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "reprobe_verdicts", Path(__file__).parents[1] / "scripts" / "reprobe_verdicts.py"
)
rv = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rv)

POLICY = {"min_specificity": 0.8, "min_sensitivity": 0.6}


def _record(status, reviewer=rv.REVIEWER, protocol="0.11"):
    return {"verdict": {"status": status, "reviewer_agent_model": reviewer,
                        "policy": {"protocol_version": protocol}}}  # fmt: skip


def _write(wiki, slug, name, record):
    path = wiki / "experiments" / slug / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return path


def _row(slug, recorded, new, control=None, margin=0.2):
    return {"slug": slug, "recorded": recorded, "control": control or recorded, "new": new,
            "margin": {"min": margin}}  # fmt: skip


def test_newest_records_keeps_each_poles_newest_file(tmp_path):
    _write(tmp_path, "M/L1/N2-positive", "20260101T000000Z", _record("REJECTED"))
    newer = _write(tmp_path, "M/L1/N2-positive", "20260201T000000Z", _record("VERIFIED"))
    other = _write(tmp_path, "M/L1/N3-negative", "20260101T000000Z", _record("VERIFIED"))
    assert rv.newest_records(tmp_path) == {"M/L1/N2-positive": newer, "M/L1/N3-negative": other}


def test_eligible_needs_muse_and_a_listed_protocol():
    assert rv.eligible(_record("VERIFIED"))
    assert rv.eligible(_record("REJECTED", protocol="0.10"))
    assert not rv.eligible(_record("VERIFIED", reviewer="external/deepseek-flash"))
    assert not rv.eligible(_record("VERIFIED", protocol="0.9"))


def test_draw_is_seeded_and_counts_each_status():
    pool = {"VERIFIED": [f"v{i}" for i in range(10)], "REJECTED": ["r0", "r1", "r2"]}
    first = rv.draw(pool, {"VERIFIED": 4, "REJECTED": 2}, seed=1)
    assert first == rv.draw(pool, {"VERIFIED": 4, "REJECTED": 2}, seed=1)
    assert sum(s.startswith("v") for s in first) == 4
    assert sum(s.startswith("r") for s in first) == 2
    assert len(set(first)) == 6


def test_draw_refuses_a_count_larger_than_its_pool():
    with pytest.raises(click.ClickException, match="only 1 REJECTED records"):
        rv.draw({"REJECTED": ["r0"]}, {"REJECTED": 2}, seed=1)
    with pytest.raises(click.ClickException, match="only 0 VERIFIED records"):
        rv.draw({}, {"VERIFIED": 1}, seed=1)


def test_probe_file_flattens_the_slug():
    assert rv.probe_file("M--x/L3/N5-positive") == "M--x-L3-N5-positive.probes.json"


def test_margins_subtract_each_gate_and_treat_a_missing_rate_as_zero():
    assert rv.margins({"specificity": 0.9, "sensitivity": 0.7}, POLICY) == {
        "specificity": 0.1, "sensitivity": 0.1, "min": 0.1}  # fmt: skip
    assert rv.margins({"specificity": None, "sensitivity": 1.0}, POLICY) == {
        "specificity": -0.8, "sensitivity": 0.4, "min": -0.8}  # fmt: skip


def test_wilson_interval():
    lo, hi = rv.wilson(8, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.49, 0.943)
    lo, hi = rv.wilson(0, 5)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.5
    assert all(math.isnan(x) for x in rv.wilson(0, 0))


def test_summary_counts_holds_by_status_and_margin_and_leaves_out_drift():
    rows = [
        _row("a", "VERIFIED", "VERIFIED", margin=0.05),
        _row("b", "VERIFIED", "NEEDS_REVISION", margin=0.05),
        _row("c", "VERIFIED", "VERIFIED", margin=0.3),
        _row("d", "REJECTED", "REJECTED"),
        _row("e", "VERIFIED", "VERIFIED", control="NEEDS_REVISION"),
    ]
    assert rv.summary(rows) == [
        "1 of 5 records left out: the control doesn't reproduce",
        "VERIFIED: same status on the new set: 2/3 = 67% (95% CI 21%–94%)",
        "  first-set margin < 0.1: 1/2 = 50% (95% CI 9%–91%)",
        "  first-set margin >= 0.1: 1/1 = 100% (95% CI 21%–100%)",
        "REJECTED: same status on the new set: 1/1 = 100% (95% CI 21%–100%)",
    ]


def test_summary_says_when_a_margin_group_is_empty():
    assert rv.summary([_row("a", "VERIFIED", "VERIFIED", margin=0.5)])[1] == (
        "  first-set margin < 0.1: no records"
    )


def test_sample_writes_the_drawn_records(tmp_path):
    wiki = tmp_path / "wiki"
    _write(wiki, "M/L1/N1-positive", "1", _record("VERIFIED"))
    _write(wiki, "M/L1/N2-positive", "1", _record("VERIFIED"))
    _write(wiki, "M/L1/N3-positive", "1", _record("REJECTED"))
    _write(wiki, "M/L1/N4-positive", "1", _record("VERIFIED", reviewer="other"))
    out = tmp_path / "sample.json"
    args = ["sample", "--wiki-dir", str(wiki), "--verified", "2", "--rejected", "1",
            "--out", str(out)]  # fmt: skip
    result = CliRunner().invoke(rv.cli, args)
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text())
    assert data["pools"] == {"REJECTED": 1, "VERIFIED": 2}
    assert [e["slug"] for e in data["records"]] == [
        "M/L1/N1-positive", "M/L1/N2-positive", "M/L1/N3-positive"]  # fmt: skip
    assert data["records"][0] == {"slug": "M/L1/N1-positive",
                                  "record": "wiki/experiments/M/L1/N1-positive/1.json",
                                  "probes": "M-L1-N1-positive.probes.json"}  # fmt: skip


def test_measure_skips_done_and_missing_sets_and_keeps_old_rows(tmp_path, monkeypatch):
    sample = tmp_path / "sample.json"
    entries = [{"slug": s, "record": f"{s}.json", "probes": rv.probe_file(s)}
               for s in ("B/L1/N1-positive", "A/L1/N2-positive", "A/L1/N3-positive")]  # fmt: skip
    sample.write_text(json.dumps({"records": entries}))
    probes = tmp_path / "probes"
    probes.mkdir()
    for s in ("B/L1/N1-positive", "A/L1/N2-positive"):  # no set for A/L1/N3
        (probes / rv.probe_file(s)).write_text("{}")
    out = tmp_path / "rows.jsonl"
    out.write_text(json.dumps(_row("A/L1/N2-positive", "VERIFIED", "VERIFIED")) + "\n")
    calls = []

    def fake_review(record_path, probes_path, device, runners):
        calls.append((str(record_path), probes_path.name, device))
        return {"recorded": "VERIFIED", "control": "VERIFIED", "new": "REJECTED"}

    monkeypatch.setattr(rv, "review", fake_review)
    args = ["measure", "--sample", str(sample), "--probes", str(probes), "--device", "cpu",
            "--out", str(out)]  # fmt: skip
    result = CliRunner().invoke(rv.cli, args)
    assert result.exit_code == 0, result.output
    assert calls == [("B/L1/N1-positive.json", "B-L1-N1-positive.probes.json", "cpu")]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["slug"] for r in rows] == ["A/L1/N2-positive", "B/L1/N1-positive"]
    assert rows[1]["new"] == "REJECTED"
    assert "B/L1/N1-positive: VERIFIED → control VERIFIED, new REJECTED" in result.output


def test_report_prints_the_summary(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps(_row("a", "REJECTED", "NEEDS_REVISION")) + "\n\n")
    result = CliRunner().invoke(rv.cli, ["report", str(rows)])
    assert result.exit_code == 0, result.output
    assert result.output == "REJECTED: same status on the new set: 0/1 = 0% (95% CI 0%–79%)\n"


def test_review_decides_on_own_and_new_probes_and_loads_each_model_once(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import openinterpretability.agents.reviewer as reviewer
    import openinterpretability.cli as cli

    # A fixed record: the first live record may keep its evidence in a missing blob (#12788).
    record = tmp_path / "record.json"
    record.write_text(Path("tests/fixtures/pythia-70m-L2-N664-record.json").read_text())
    new = [{"text": f"probe {i}", "expected_active": i < 3, "rationale": "r"} for i in range(10)]
    probes = tmp_path / "new.probes.json"
    probes.write_text(json.dumps({"probes": new}))
    loads, seen = [], []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loads.append(a) or "runner")

    def fake_evaluate(submission, runner, probe_list, model, policy, wire):
        seen.append((runner, len(probe_list), wire))
        own = len(probe_list) != len(new)
        rates = (0.9, 0.7) if own else (0.75, None)
        return SimpleNamespace(
            status="VERIFIED" if own else "NEEDS_REVISION",
            metrics=SimpleNamespace(
                model_dump=lambda mode: {"specificity": rates[0], "sensitivity": rates[1]},
                gates={"specificity": own, "sensitivity": own, "lookahead": True}))  # fmt: skip

    monkeypatch.setattr(reviewer, "evaluate_submission", fake_evaluate)
    runners = {}
    row = rv.review(record, probes, "cpu", runners)
    rv.review(record, probes, "cpu", runners)
    assert len(loads) == 1 and loads[0][0] == "EleutherAI/pythia-70m" and loads[0][1] == "cpu"
    assert all(r == "runner" and w is False for r, _, w in seen)
    stored = json.loads(record.read_text())
    assert row["recorded"] == stored["verdict"]["status"]
    assert (row["control"], row["new"]) == ("VERIFIED", "NEEDS_REVISION")
    assert row["new_failed"] == ["sensitivity", "specificity"]
    assert row["new_margin"]["sensitivity"] == -stored["verdict"]["policy"]["min_sensitivity"]
    assert row["n_probes"][1] == 10 and row["n_probes"][0] == seen[0][1]
