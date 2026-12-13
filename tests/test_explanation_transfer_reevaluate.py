"""Every transfer study of the explanations-across-models paper under today's protocol (#3817)."""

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


reev = _load("explanation_transfer_reevaluate")
SOURCE = "openai-community--gpt2/L3/N7-positive/20261101T000000Z"


def _record(judged, model="Qwen/Qwen2.5-0.5B", sister_of=SOURCE, verdict=True):  # noqa: F811
    ident = judged.submission.identifier.model_copy(update={"model_name": model})
    submission = judged.submission.model_copy(update={"identifier": ident, "sister_of": sister_of})
    return judged.model_copy(update={"submission": submission,
                                     "verdict": judged.verdict if verdict else None})  # fmt: skip


def _write(root, pole, experiment, record):
    path = root / pole / f"{experiment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json())
    return path


def test_only_records_with_a_source_and_a_verdict_are_found_in_model_order(judged, tmp_path):  # noqa: F811
    q = _write(tmp_path, "Qwen--Qwen2.5-0.5B/L1/N1-positive", "20261201T000000Z",
               _record(judged))  # fmt: skip
    g2 = _write(tmp_path, "openai-community--gpt2/L9/N9-negative", "20261202T000000Z",
                _record(judged, model="openai-community/gpt2"))  # fmt: skip
    g1 = _write(tmp_path, "openai-community--gpt2/L2/N2-positive", "20261203T000000Z",
                _record(judged, model="openai-community/gpt2"))  # fmt: skip
    _write(tmp_path, "Qwen--Qwen2.5-0.5B/L4/N4-positive", "20261204T000000Z",
           _record(judged, sister_of=None))  # fmt: skip
    _write(tmp_path, "Qwen--Qwen2.5-0.5B/L5/N5-positive", "20261205T000000Z",
           _record(judged, verdict=False))  # fmt: skip
    (tmp_path / "Qwen--Qwen2.5-0.5B" / "L1" / "N1-positive" / "notes.md").write_text("x")
    found = reev.transfer_records(tmp_path)
    assert [path for path, _ in found] == [q, g1, g2]
    assert found[0][1]["submission"]["sister_of"] == SOURCE


def test_a_row_names_the_study_and_gives_both_verdicts(judged, tmp_path):  # noqa: F811
    record = _record(judged)
    policy = record.verdict.policy.model_copy(update={"protocol_version": "0.8"})
    before = record.verdict.model_copy(update={"policy": policy, "status": "VERIFIED"})
    gates = {**dict.fromkeys(record.verdict.metrics.gates, True), "specificity": False,
             "beats_confound_baseline": False}  # fmt: skip
    after = record.verdict.model_copy(update={
        "status": "NEEDS_REVISION",
        "metrics": record.verdict.metrics.model_copy(update={"gates": gates}),
    })  # fmt: skip
    path = tmp_path / "Qwen--Qwen2.5-0.5B" / "L1" / "N1-positive" / "20261201T000000Z.json"
    row = reev.outcome_row(path, tmp_path, record.submission, before, after, "bfloat16")
    assert row["source"] == "openai-community--gpt2/L3/N7-positive"
    assert row["source_experiment"] == "20261101T000000Z"
    assert row["pole"] == "Qwen--Qwen2.5-0.5B/L1/N1-positive"
    assert row["experiment"] == "20261201T000000Z" and row["record"] == path.as_posix()
    assert row["model"] == "Qwen/Qwen2.5-0.5B"
    assert row["protocol_before"] == "0.8" and row["verdict_before"] == "VERIFIED"
    assert row["balanced_accuracy_before"] == before.metrics.balanced_accuracy
    assert row["protocol_after"] == after.policy.protocol_version
    assert row["verdict_after"] == "NEEDS_REVISION"
    assert row["failed_gates_after"] == ["beats_confound_baseline", "specificity"]
    assert row["balanced_accuracy_after"] == after.metrics.balanced_accuracy
    assert row["confound_baseline_after"] == after.metrics.confound_baseline
    assert row["dtype"] == "bfloat16"


def test_reevaluate_measures_the_stored_probes_without_wiring(judged, monkeypatch):  # noqa: F811
    import openinterpretability.agents.reviewer as reviewer

    calls = {}

    def fake_evaluate(submission, runner, probes, reviewer_model, *, wire):
        calls["evaluate"] = (submission, runner, len(probes), reviewer_model, wire)
        return "new verdict"

    monkeypatch.setattr(reviewer, "evaluate_submission", fake_evaluate)
    assert reev.reevaluate(judged, "runner") == "new verdict"
    probes = reviewer.probes_from_verdict(judged.verdict)
    assert calls["evaluate"] == (judged.submission, "runner", len(probes),
                                 judged.verdict.reviewer_agent_model, False)  # fmt: skip


def test_main_loads_each_model_once_and_skips_the_done_records(judged, tmp_path, monkeypatch):  # noqa: F811
    import openinterpretability.cli as cli

    root = tmp_path / "experiments"
    done = _write(root, "Qwen--Qwen2.5-0.5B/L1/N1-positive", "20261201T000000Z",
                  _record(judged))  # fmt: skip
    _write(root, "Qwen--Qwen2.5-0.5B/L2/N2-positive", "20261202T000000Z", _record(judged))
    _write(root, "Qwen--Qwen2.5-0.5B/L3/N3-positive", "20261203T000000Z", _record(judged))
    _write(root, "openai-community--gpt2/L4/N4-positive", "20261204T000000Z",
           _record(judged, model="openai-community/gpt2"))  # fmt: skip
    loads, measured = [], []

    def fake_runner(ident, device, dtype):
        loads.append((ident.model_name, device, dtype))
        return f"runner {ident.model_name}"

    def fake_reevaluate(record, runner):
        measured.append((record.submission.identifier.model_name, runner))
        return record.verdict

    monkeypatch.setattr(reev, "EXPERIMENTS", root)
    monkeypatch.setattr(cli, "_load_unit_runner", fake_runner)
    monkeypatch.setattr(reev, "reevaluate", fake_reevaluate)
    out = tmp_path / "sub" / "out.jsonl"
    out.parent.mkdir()
    out.write_text(json.dumps({"record": done.as_posix()}) + "\n")
    args = ["--out", str(out), "--device", "cpu", "--dtype", "bfloat16"]
    result = CliRunner().invoke(reev.main, args)
    assert result.exit_code == 0, result.output
    assert loads == [("Qwen/Qwen2.5-0.5B", "cpu", "bfloat16"),
                     ("openai-community/gpt2", "cpu", "bfloat16")]  # fmt: skip
    assert measured == [("Qwen/Qwen2.5-0.5B", "runner Qwen/Qwen2.5-0.5B")] * 2 + [
        ("openai-community/gpt2", "runner openai-community/gpt2")
    ]
    status = judged.verdict.status
    assert f"Qwen--Qwen2.5-0.5B/L2/N2-positive: {status} -> {status}" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r.get("dtype") for r in rows[1:]} == {"bfloat16"}
    assert [r.get("pole") for r in rows] == [
        None, "Qwen--Qwen2.5-0.5B/L2/N2-positive", "Qwen--Qwen2.5-0.5B/L3/N3-positive",
        "openai-community--gpt2/L4/N4-positive",
    ]  # fmt: skip


def test_main_makes_the_output_folder(judged, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(reev, "EXPERIMENTS", tmp_path / "none")
    out = tmp_path / "new" / "out.jsonl"
    result = CliRunner().invoke(reev.main, ["--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.parent.is_dir() and not out.exists()
