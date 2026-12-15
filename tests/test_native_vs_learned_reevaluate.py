"""The GPT-2 arms of the native-vs-learned paper under today's protocol (issue #3769)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

from tests.test_verdict_regression import judged  # noqa: F401  (fixture)


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reev = _load("native_vs_learned_reevaluate")
nvl = _load("native_vs_learned")


def _row(arm, unit, run="full", record="r.json", **extra):
    row = {"arm": arm, "unit": unit, "run": run, "outcome": "live", **extra}
    if record:
        row["record"] = record
    return row


def test_only_the_papers_two_arms_with_a_record_are_audited():
    rows = [
        _row("latent", "L1/F1"),
        _row("positive_pole", "L2/N2+"),
        _row("latent", "L3/F3", run="pilot"),
        _row("neuron_pole", "L4/N4", run="pilot"),
        _row("latent", "L5/F5", record=None, outcome="dead"),
    ]
    assert [r["unit"] for r in reev.audited(rows)] == ["L1/F1", "L2/N2+", "L3/F3"]


def _with(record, protocol, status, **gates):
    metrics = record.verdict.metrics.model_copy(
        update={"gates": {**dict.fromkeys(record.verdict.metrics.gates, True), **gates}}
    )
    policy = record.verdict.policy.model_copy(update={"protocol_version": protocol})
    return record.verdict.model_copy(
        update={"policy": policy, "status": status, "metrics": metrics}
    )


def test_a_row_gives_both_verdicts_and_the_failed_gates(judged):  # noqa: F811
    before = _with(judged, "0.7", "VERIFIED")
    after = _with(
        judged, "0.11", "NEEDS_REVISION", beats_confound_baseline=False, specificity=False
    )
    row = reev.outcome_row(_row("latent", "L1/F1"), before, after)
    assert row["protocol_before"] == "0.7" and row["verdict_before"] == "VERIFIED"
    assert row["protocol_after"] == "0.11" and row["verdict_after"] == "NEEDS_REVISION"
    assert row["failed_gates_after"] == ["beats_confound_baseline", "specificity"]
    assert row["balanced_accuracy_after"] == after.metrics.balanced_accuracy
    assert row["unit"] == "L1/F1" and row["record"] == "r.json"


def test_reevaluate_measures_the_stored_probes_without_wiring(judged, tmp_path, monkeypatch):  # noqa: F811
    import openinterpretability.agents.reviewer as reviewer
    import openinterpretability.cli as cli

    path = tmp_path / "record.json"
    path.write_text(judged.model_dump_json())
    calls = {}

    def fake_runner(ident, device, dtype):
        calls["runner"] = (ident, device, dtype)
        return "runner"

    def fake_evaluate(submission, runner, probes, reviewer_model, *, wire):
        calls["evaluate"] = (runner, len(probes), reviewer_model, wire)
        return "new verdict"

    monkeypatch.setattr(cli, "_load_unit_runner", fake_runner)
    monkeypatch.setattr(reviewer, "evaluate_submission", fake_evaluate)
    old, new = reev.reevaluate(path, "cpu", "float32")
    assert old == judged.verdict and new == "new verdict"
    assert calls["runner"] == (judged.submission.identifier, "cpu", "float32")
    probes = reviewer.probes_from_verdict(judged.verdict)
    assert calls["evaluate"] == ("runner", len(probes), judged.verdict.reviewer_agent_model, False)


def test_main_writes_one_row_per_audited_unit(judged, tmp_path, monkeypatch):  # noqa: F811
    rows = tmp_path / "rows.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("latent", "L1/F1"), _row("neuron_pole", "L3/N3", run="pilot"),
    ]))  # fmt: skip
    monkeypatch.setattr(reev, "TRANSCODER_ROWS", rows)
    verdict = _with(judged, "0.7", "VERIFIED")
    monkeypatch.setattr(reev, "reevaluate", lambda path, device, dtype: (verdict, verdict))
    out = tmp_path / "sub" / "out.jsonl"
    result = CliRunner().invoke(reev.main, ["--out", str(out), "--device", "cpu"])
    assert result.exit_code == 0, result.output
    assert "L1/F1: VERIFIED -> VERIFIED" in result.output
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["unit"] for r in written] == ["L1/F1"]


def _reevaluated(arm, unit, before, after):
    return {"arm": arm, "unit": unit, "verdict_before": before, "verdict_after": after,
            "protocol_after": "0.11"}  # fmt: skip


def test_reevaluated_shares_count_both_arms_and_the_moved_units():
    rows = [
        _reevaluated("latent", "L1/F1", "VERIFIED", "VERIFIED"),
        _reevaluated("latent", "L1/F2", "VERIFIED", "NEEDS_REVISION"),
        _reevaluated("positive_pole", "L1/N1+", "VERIFIED", "VERIFIED"),
        _reevaluated("positive_pole", "L1/N2+", "NEEDS_REVISION", "NEEDS_REVISION"),
        _reevaluated("positive_pole", "L1/N3+", "NEEDS_REVISION", "VERIFIED"),
    ]
    live, counted, poles, summary = nvl.reevaluated_shares(rows, dead=3)
    assert (live["verified"], live["units"], live["note"]) == (1, 2, "protocol 0.11")
    assert {live["kind"], counted["kind"], poles["kind"]} == {"reevaluated_share"}
    assert (counted["verified"], counted["units"]) == (1, 5)
    assert (poles["verified"], poles["units"]) == (2, 3)
    assert summary["protocol"] == "0.11" and summary["moved"] == ["L1/F2", "L1/N3+"]
    assert summary["fisher_p_live"] == nvl.fisher_exact(1, 2, 2, 3)
    assert summary["fisher_p_dead_counted"] == nvl.fisher_exact(1, 5, 2, 3)
