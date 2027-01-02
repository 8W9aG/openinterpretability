"""The explanation scores of the untrained-model null (scripts/untrained_scores.py, #5758)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import untrained_scores as us  # noqa: E402


def _evidence(peaks):
    return SimpleNamespace(
        identifier="unit-id",
        top_examples=[SimpleNamespace(max_activation=p) for p in peaks],
        first_token_floor=0.25,
        head_profile=None,
        dictionary_profile=None,
        superposition_profile=None,
    )


def test_submission_from_takes_the_peak_of_the_top_examples():
    sub = us.submission_from(_evidence([1.5, 3.0, 2.0]), "fires on cats")
    assert sub.identifier == "unit-id"
    assert sub.natural_language_explanation == "fires on cats"
    assert sub.max_activation == 3.0
    assert len(sub.top_examples) == 3
    assert sub.first_token_floor == 0.25
    assert sub.claim == "detector"


@pytest.mark.parametrize("peaks", [[], [0.0]])
def test_submission_from_has_no_peak_without_an_active_example(peaks):
    assert us.submission_from(_evidence(peaks), "x").max_activation is None


def test_score_value_reads_each_path_and_none_when_absent():
    scores = {"detection": {"balanced_accuracy": 0.7}, "fuzzing": None, "embedding_auroc": 0.6}
    assert us.score_value(scores, "detection") == 0.7
    assert us.score_value(scores, "fuzzing") is None
    assert us.score_value(scores, "embedding") == 0.6
    assert us.score_value({"detection": {}}, "detection") is None
    assert us.score_value({}, "embedding") is None


def test_auroc_interval_is_one_when_the_arms_do_not_overlap():
    result = us.auroc_interval([0.8, 0.9, 1.0], [0.1, 0.2, 0.3])
    assert result == {"auroc": 1.0, "interval": [1.0, 1.0]}


def test_auroc_interval_holds_the_estimate_and_is_seeded():
    trained, untrained = [0.5, 0.7, 0.6, 0.9], [0.55, 0.4, 0.65, 0.5]
    result = us.auroc_interval(trained, untrained, seed=3)
    low, high = result["interval"]
    assert 0.0 <= low <= result["auroc"] <= high <= 1.0
    assert low < high
    assert us.auroc_interval(trained, untrained, seed=3) == result


def test_summarise_gives_each_arm_and_an_auroc_only_when_both_arms_have_values():
    rows = [
        {
            "arm": "trained",
            "detection": 0.9,
            "fuzzing": 0.8,
            "embedding": None,
            "balanced_accuracy": 0.9,
        },
        {
            "arm": "trained",
            "detection": 0.7,
            "fuzzing": 0.6,
            "embedding": None,
            "balanced_accuracy": 0.8,
        },
        {
            "arm": "untrained",
            "detection": 0.5,
            "fuzzing": None,
            "embedding": 0.5,
            "balanced_accuracy": 0.6,
        },
    ]
    table = us.summarise(rows)
    assert table["detection"]["trained"] == {"n": 2, "mean": 0.8, "median": 0.8}
    assert table["detection"]["untrained"] == {"n": 1, "mean": 0.5, "median": 0.5}
    assert table["detection"]["auroc"] == 1.0
    assert table["fuzzing"]["untrained"] == {"n": 0}
    assert "auroc" not in table["fuzzing"]
    assert table["embedding"]["trained"] == {"n": 0}
    assert "auroc" in table["balanced_accuracy"]


def _rows_file(tmp_path):
    rows = [
        {
            "name": "u00",
            "arm": "trained",
            "layer": 1,
            "neuron": 2,
            "outcome": "VERIFIED",
            "balanced_accuracy": 0.9,
            "explanation": "trained claim",
        },
        {
            "name": "u01",
            "arm": "untrained",
            "layer": 3,
            "neuron": 4,
            "outcome": "REJECTED",
            "balanced_accuracy": 0.5,
            "explanation": "random claim",
        },
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_emit_scans_each_unit_on_its_arm_and_skips_written_tasks(tmp_path, monkeypatch):
    import openinterpretability.cli.auditing.cli_score_helpers as helpers
    import openinterpretability.scans.evidence as evidence

    rows, work = _rows_file(tmp_path), tmp_path / "work"
    (work / "u00").mkdir(parents=True)
    (work / "u00" / "score.task.json").write_text("{}")
    calls = []
    monkeypatch.setattr(us.un, "runner", lambda arm, device, seed: f"run-{arm}-{device}-{seed}")
    monkeypatch.setattr(us.un, "window", lambda: 64)
    monkeypatch.setattr(
        evidence, "scan_evidence", lambda run, req: calls.append((run, req)) or _evidence([2.0])
    )
    monkeypatch.setattr(
        helpers, "_draw_task", lambda run, sub, *a: ("task", sub.natural_language_explanation, a)
    )
    monkeypatch.setattr(helpers, "_write_task", lambda task, path: calls.append((task, path)))
    args = ["emit", "--rows", str(rows), "--work-dir", str(work), "--device", "cuda"]
    result = CliRunner().invoke(us.cli, args)
    assert result.exit_code == 0, result.output
    (run, request), (task, path) = calls  # u00 has a task, so only u01 is emitted
    assert run == "run-untrained-cuda-0"
    assert (request.layer, request.neuron, request.window_tokens) == (3, 4, 64)
    assert task == ("task", "random claim", (us.un.CORPUS, us.WINDOW_SEED, 32, 5, 5, 4000))
    assert path == work / "u01" / "score.task.json"

    calls.clear()  # --unit names a unit to emit again
    result = CliRunner().invoke(us.cli, [*args, "--unit", "u00"])
    assert result.exit_code == 0, result.output
    assert calls[0][0] == "run-trained-cuda-0"
    assert len(calls) == 2


def test_collect_scores_each_unit_on_its_arm_and_writes_rows_and_summary(tmp_path, monkeypatch):
    import openinterpretability.cli as oi_cli
    import openinterpretability.cli.auditing.cli_score as cli_score

    rows, work, out = _rows_file(tmp_path), tmp_path / "work", tmp_path / "out" / "s"
    out.parent.mkdir()
    for name in ("u00", "u01"):
        (work / name).mkdir(parents=True)
    scored = {
        "detection": {"balanced_accuracy": 0.8},
        "fuzzing": None,
        "embedding_auroc": 0.6,
        "active_windows": 7,
    }
    (work / "u00" / "score.scores.json").write_text(json.dumps(scored))  # scored already
    monkeypatch.setattr(oi_cli, "_load_unit_runner", None)  # restored after the test
    monkeypatch.setattr(us.un, "runner", lambda arm, device, seed: (arm, device, seed))
    loaded = []

    def score_answers(task_file, judge, embedding, device, dtype):
        loaded.append((task_file, judge, oi_cli._load_unit_runner("id", device, dtype)))
        return SimpleNamespace(
            model_dump_json=lambda indent: json.dumps(
                {
                    "detection": {"balanced_accuracy": 0.5},
                    "fuzzing": {"balanced_accuracy": 0.4},
                    "embedding_auroc": None,
                    "active_windows": 9,
                }
            )
        )

    monkeypatch.setattr(cli_score, "_score_answers", score_answers)
    args = ["collect", "--rows", str(rows), "--work-dir", str(work), "--judge-model", "external/j"]
    result = CliRunner().invoke(us.cli, [*args, "--out", str(out), "--device", "cuda"])
    assert result.exit_code == 0, result.output
    assert loaded == [(work / "u01" / "score.task.json", "external/j", ("untrained", "cuda", 0))]
    assert (work / "u01" / "score.scores.json").exists()
    written = [json.loads(line) for line in out.with_suffix(".jsonl").read_text().splitlines()]
    assert written[0] == {
        "name": "u00",
        "arm": "trained",
        "layer": 1,
        "neuron": 2,
        "outcome": "VERIFIED",
        "balanced_accuracy": 0.9,
        "detection": 0.8,
        "fuzzing": None,
        "embedding": 0.6,
        "active_windows": 7,
        "judge_model": "external/j",
    }
    assert written[1]["fuzzing"] == 0.4 and written[1]["embedding"] is None
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["detection"]["auroc"] == 1.0
    assert json.loads(result.output) == summary
