"""Calibrate causal scrubbing on the stored VERIFIED and REJECTED records (#8747)."""

import importlib.util
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.harness.scoring.judge_scores import auroc as pairwise_auroc


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cal = _load("scrubbing_calibration")


def _data(status="VERIFIED", judged=True, model="openai-community/gpt2", neuron=True):
    ident = {"model_name": model, "layer": 1}
    if neuron:
        ident["neuron_idx"] = 2
    windows = [{"judged": judged}, {"judged": None}]
    return {
        "submission": {"identifier": ident},
        "verdict": {"status": status, "explanation_scores": {"detection_windows": windows}},
    }


def _write(root, pole, experiment, data):
    path = root / pole / f"{experiment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def _row(pole, verdict, same, different=1.0, simulated=0.0, model="m"):
    return {
        "record": f"{pole}.json",
        "pole": pole,
        "model": model,
        "verdict": verdict,
        "targets": 1,
        "same_kl": same,
        "different_kl": different,
        "simulated_kl": simulated,
    }


def test_eligible_needs_a_group_a_neuron_and_a_judged_window():
    assert cal.eligible(_data())
    assert cal.eligible(_data(status="REJECTED"))
    assert not cal.eligible(_data(status="NEEDS_REVISION"))
    assert not cal.eligible(_data(judged=None))
    assert not cal.eligible(_data(neuron=False))
    assert not cal.eligible({"submission": {}, "verdict": None})
    no_scores = _data()
    no_scores["verdict"]["explanation_scores"] = None
    assert not cal.eligible(no_scores)


def test_records_come_in_model_order_and_skip_bad_files(tmp_path):
    g = _write(tmp_path, "openai-community--gpt2/L1/N2-positive", "b", _data())
    q = _write(tmp_path, "Qwen--Qwen2.5-0.5B/L1/N2-positive", "a", _data(model="Qwen/Qwen2.5-0.5B"))
    _write(tmp_path, "openai-community--gpt2/L1/N3-positive", "c", _data(status="NEEDS_REVISION"))
    bad = tmp_path / "openai-community--gpt2/L1/N4-positive/d.json"
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json")
    assert cal.records(tmp_path) == [(q, "Qwen/Qwen2.5-0.5B"), (g, "openai-community/gpt2")]


def test_row_copies_the_scrubbing_result():
    scrub = SimpleNamespace(
        targets=4,
        judged_active=2,
        judged_inactive=3,
        same_kl=0.1,
        different_kl=0.5,
        simulated_kl=0.2,
    )
    r = cal.row(Path("w/m/L1/N2-negative/e.json"), Path("w"), "m", "REJECTED", scrub)
    assert r == {
        "record": "w/m/L1/N2-negative/e.json",
        "pole": "m/L1/N2-negative",
        "experiment": "e",
        "model": "m",
        "verdict": "REJECTED",
        "targets": 4,
        "judged_active": 2,
        "judged_inactive": 3,
        "same_kl": 0.1,
        "different_kl": 0.5,
        "simulated_kl": 0.2,
    }
    empty = cal.row(Path("w/m/L1/N2-negative/e.json"), Path("w"), "m", "REJECTED", None)
    assert empty["targets"] == 0
    assert empty["different_kl"] is None and empty["simulated_kl"] is None


def test_rank_auroc_matches_the_pairwise_auroc():
    rng = random.Random(1)
    for _ in range(20):
        scores = [rng.choice([0.0, 0.5, 1.0, rng.random()]) for _ in range(30)]
        labels = [rng.random() < 0.5 for _ in range(30)]
        assert cal.auroc(scores, labels) == pytest.approx(pairwise_auroc(scores, labels))
    assert cal.auroc([1.0, 2.0], [False, False]) is None


def test_separation_counts_a_lower_ratio_as_verified():
    rows = [_row("a", "VERIFIED", 0.1), _row("b", "REJECTED", 0.9)]
    assert cal.separation(rows, "same_over_different") == 1.0
    assert cal.separation(rows, "same_kl") == 1.0
    assert cal.separation(rows, "same_not_below") == 0.5  # both below: a tie
    above = [_row("a", "VERIFIED", 0.1), _row("b", "REJECTED", 1.0)]
    assert cal.separation(above, "same_not_below") == 1.0  # equal counts as not below
    flipped = [_row("a", "VERIFIED", 0.9), _row("b", "REJECTED", 0.1)]
    assert cal.separation(flipped, "same_over_different") == 0.0
    assert cal.separation([_row("a", "VERIFIED", 0.1)], "same_kl") is None


def test_bootstrap_resamples_poles_and_is_none_with_one_group():
    rows = [
        _row("a", "VERIFIED", 0.1),
        _row("a", "VERIFIED", 0.2),
        _row("b", "REJECTED", 0.9),
        _row("c", "VERIFIED", 0.95),
    ]
    low, high = cal.bootstrap_ci(rows, "same_kl", draws=200)
    assert 0.0 <= low <= high <= 1.0
    assert low < high  # pole c sometimes falls out, and the area then moves
    assert cal.bootstrap_ci([_row("a", "VERIFIED", 0.1)], "same_kl", draws=10) is None


def test_summary_gives_each_model_and_all():
    rows = [
        _row("a", "VERIFIED", 0.1, model="x"),
        _row("b", "REJECTED", 2.0, model="x"),
        _row("c", "VERIFIED", 0.2, model="y"),
        _row("d", "REJECTED", 0.5, model="y"),
        {**_row("e", "REJECTED", 0.0, model="y"), "targets": 0},
    ]
    out = {e["model"]: e for e in cal.summary(rows, draws=20)}
    assert list(out) == ["x", "y", "all"]
    assert out["y"]["records"] == 3 and out["y"]["scrubbed"] == 2
    assert out["x"]["verified_same_below_different"] == 1.0
    assert out["x"]["rejected_same_below_different"] == 0.0
    assert out["x"]["rejected_median_same_over_different"] == 2.0
    assert out["all"]["auroc_same_over_different"] == 1.0
    assert out["all"]["ci_same_over_different"] == [1.0, 1.0]
    small = [
        _row("a", "VERIFIED", 0.5),
        _row("b", "VERIFIED", 0.0, different=5e-5),
        _row("c", "VERIFIED", 1.0),
        _row("d", "REJECTED", 0.0),
    ]
    split = cal.summary(small, draws=20)[-1]
    assert split["verified_ties"] == 1 and split["verified_measurable"] == 2
    assert split["verified_same_below_different"] == 0.667
    assert split["verified_same_below_different_untied"] == 1.0
    assert split["verified_same_below_different_measurable"] == 0.5
    assert split["rejected_ties"] == 0 and split["rejected_measurable"] == 1
    lonely = cal.summary([_row("a", "VERIFIED", 0.1)], draws=20)[0]
    assert lonely["rejected_n"] == 0 and lonely["rejected_same_below_different"] is None
    assert lonely["auroc_same_kl"] is None and lonely["ci_same_kl"] is None


def test_run_appends_rows_and_continues_after_a_stop(tmp_path, monkeypatch):
    root = tmp_path / "wiki"
    first = _write(root, "openai-community--gpt2/L1/N2-positive", "a", _data())
    second = _write(
        root,
        "Qwen--Qwen2.5-0.5B/L1/N2-positive",
        "b",
        _data(status="REJECTED", model="Qwen/Qwen2.5-0.5B"),
    )
    monkeypatch.setattr(cal, "EXPERIMENTS", root)
    loads = []

    class Record:
        @staticmethod
        def model_validate_json(text):
            ident = json.loads(text)["submission"]["identifier"]
            return SimpleNamespace(submission=SimpleNamespace(identifier=ident))

    import openinterpretability.cli as oi_cli
    import openinterpretability.core.schemas as schemas

    monkeypatch.setattr(schemas, "AuditRecord", Record)
    monkeypatch.setattr(
        oi_cli,
        "_load_unit_runner",
        lambda ident, device, dtype: loads.append(ident["model_name"]) or "runner",
    )
    scrub = SimpleNamespace(
        targets=2,
        judged_active=1,
        judged_inactive=1,
        same_kl=0.1,
        different_kl=0.4,
        simulated_kl=0.05,
    )
    monkeypatch.setattr(
        cal,
        "scrub_record",
        lambda path, runner: (json.loads(path.read_text())["verdict"]["status"], scrub),
    )
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(cal.cli, ["run", "--out", str(out), "--model", "Qwen/Qwen2.5-0.5B"])
    assert result.exit_code == 0, result.output
    assert "[1/1]" in result.output and "ETA" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["record"] for r in rows] == [second.as_posix()]
    assert rows[0]["verdict"] == "REJECTED" and rows[0]["same_kl"] == 0.1
    result = CliRunner().invoke(cal.cli, ["run", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert "1 records to scrub (1 done already)" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["record"] for r in rows] == [second.as_posix(), first.as_posix()]
    assert loads == ["Qwen/Qwen2.5-0.5B", "openai-community/gpt2"]


def test_summarise_prints_and_writes_json(tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(json.dumps(r) for r in [_row("a", "VERIFIED", 0.1), _row("b", "REJECTED", 0.9)])
        + "\n\n"
    )
    out = tmp_path / "summary.json"
    result = CliRunner().invoke(
        cal.cli, ["summarise", str(rows), "--out", str(out), "--draws", "20"]
    )
    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text())
    assert written[-1]["model"] == "all" and written[-1]["auroc_same_kl"] == 1.0
    assert json.loads(result.output) == written


def test_scrub_record_scrubs_the_stored_windows(monkeypatch, tmp_path):
    import openinterpretability.core.schemas as schemas
    import openinterpretability.harness.patching.scrubbing as scrubbing
    import openinterpretability.harness.units as units

    scores = SimpleNamespace(detection_windows=["w"], seed=7)
    record = SimpleNamespace(
        submission="sub", verdict=SimpleNamespace(status="VERIFIED", explanation_scores=scores)
    )
    monkeypatch.setattr(schemas.AuditRecord, "model_validate_json", staticmethod(lambda t: record))
    monkeypatch.setattr(units, "submission_unit", lambda sub: f"unit:{sub}")
    calls = []
    monkeypatch.setattr(
        scrubbing,
        "causal_scrub",
        lambda runner, unit, windows, seed: calls.append((runner, unit, windows, seed)) or "S",
    )
    path = tmp_path / "r.json"
    path.write_text("{}")
    assert cal.scrub_record(path, "runner") == ("VERIFIED", "S")
    assert calls == [("runner", "unit:sub", ["w"], 7)]
