"""Calibrate Jev's disagreement ranking on stored reviews (#9221)."""

import importlib.util
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.agents import jev

_SPEC = importlib.util.spec_from_file_location(
    "disagreement_calibration",
    Path(__file__).parents[1] / "scripts" / "disagreement_calibration.py",
)
cal = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cal)


def _raw(**submission) -> dict:
    """A record: "yes" texts are claimed, and the two "odd" probes failed."""
    probes = [
        ("hard_negative", "no 1", False, True, 0.0),
        ("hard_negative", "no odd", False, False, 0.9),
        ("positive_holdout", "yes 1", True, True, 0.9),
        ("positive_holdout", "yes odd", True, False, 0.0),
        ("positive_holdout", "yes unmeasured", True, False, None),
        ("paraphrase", "other kind", True, True, 0.9),
    ]
    pairs = [("yes", "no", 0.8), ("no", "no", 0.0), ("yes", "no", None)]
    return {
        "submission": {
            "identifier": {"model_name": "m", "layer": 0, "neuron_idx": 1, "pole": "positive"},
            "natural_language_explanation": "fires on yes",
            "counterfactuals": [
                {"base_prompt": b, "counterfactual_prompt": c, "observed_delta": d}
                for b, c, d in pairs
            ],
        } | submission,
        "verdict": {"adversarial_test_results": [
            {"kind": k, "prompt": t, "expected_active": e, "passed": p, "activation": a}
            for k, t, e, p, a in probes
        ]},
    }  # fmt: skip


def _store(root: Path, unit: str, name: str, raw: dict) -> Path:
    path = root / unit / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(raw))
    return path


def test_read_record_keeps_measured_probes_and_pairs(tmp_path):
    record = cal.read_record(_store(tmp_path, "u", "1", _raw()))
    assert (record["claim"], record["noun"]) == ("fires on yes", "neuron")
    assert [(p["text"], p["label"], p["active"]) for p in record["probes"]] == [
        ("no 1", False, False), ("no odd", False, True), ("yes 1", True, True),
        ("yes odd", True, False),
    ]  # fmt: skip
    assert [p["observed"] for p in record["pairs"]] == [0.8, 0.0]


@pytest.mark.parametrize(
    "raw",
    [
        {"submission": {}},
        _raw(claim="inverse"),
        _raw(identifier={"kind": "attention_head"}),
        _raw() | {"verdict": {"adversarial_test_results": []}},
    ],
)
def test_read_record_skips_other_records(tmp_path, raw):
    assert cal.read_record(_store(tmp_path, "u", "1", raw)) is None


def test_the_sample_takes_each_units_newest_record(tmp_path):
    for unit in ("a", "b", "c"):
        _store(tmp_path, unit, "2026-01", {"submission": {}})
        _store(tmp_path, unit, "2026-02", _raw())
    _store(tmp_path, "d", "2026-01", {"submission": {}})
    assert set(cal.sample_records(tmp_path, 9)) == {f"{u}/2026-02.json" for u in "abc"}
    assert len(cal.sample_records(tmp_path, 2)) == 2


def test_the_report_finds_the_failures_and_uses_the_cache(tmp_path, monkeypatch):
    root = tmp_path / "ex"
    for i in range(cal.FOLDS):
        _store(root, f"u{i}", "1", _raw())
    calls = []

    def fake(_claim, texts, *, noun, agent):
        calls.append((noun, agent))
        return [0.9 if t.startswith("yes") else 0.1 for t in texts]

    monkeypatch.setattr(jev, "predict_labels", fake)
    monkeypatch.setattr(cal, "experiments_dir", lambda _wiki: root)
    monkeypatch.setattr(cal, "RESAMPLES", 40)
    cache, out = tmp_path / "cache.jsonl", tmp_path / "out.json"
    for _ in range(2):
        result = CliRunner().invoke(cal.main, ["--cache", str(cache), "--out", str(out)])
        assert result.exit_code == 0, result.output
    assert calls == [("neuron", "proposer")] * 2 * cal.FOLDS  # the second run read the cache
    report = json.loads(out.read_text())
    assert (report["units"], report["probes"], report["failed"]) == (5, 20, 10)
    assert report["claim"]["auroc"] == report["change"]["auroc"] == 1.0
    assert report["claim"]["held_out_balanced_accuracy"] == 1.0
    assert report["recall"] == {"too_narrow": 1.0, "too_broad": 1.0}
    for row in report["lists"]:
        # Each list has the unit's one failure. Half of the probes it could draw from failed.
        assert (row["units"], row["listed"], row["precision"], row["random"]) == (5, 5, 1.0, 0.5)
        assert (row["gain"], row["gain_interval"]) == (0.5, [0.5, 0.5])


def test_an_empty_list_counts_nothing():
    rows = [{"active": False, "label": False, "claim_p": 0.1}]
    assert cal.top_counts(rows, "too_narrow", 3) == (0, 0, 0.0)
