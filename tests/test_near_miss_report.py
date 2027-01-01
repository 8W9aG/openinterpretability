"""``scripts/near_miss_report.py``: do failed hard negatives read like the mined lists? (#9208)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability import near_misses
from openinterpretability.core.analysis.examples import ActivatingExample, NearMiss, NearMisses

spec = importlib.util.spec_from_file_location(
    "near_miss_report", Path(__file__).parents[1] / "scripts" / "near_miss_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)

VECTORS = {"w1": [1.0, 0.0], "w2": [0.0, 1.0], "i1": [0.6, 0.8], "p": [0.8, 0.6], "q": [0.0, 1.0]}


def _embed(texts):
    return torch.tensor([VECTORS[t] for t in texts])


def _pole(slug, weak, inactive, *probes):
    return {"slug": slug, "weak": weak, "inactive": inactive,
            "probes": [{"text": t, "failed": f} for t, f in probes]}  # fmt: skip


def _raw(sha="SHA", claim="detector", **probe):
    result = {"kind": "hard_negative", "prompt": "p", "passed": False, "activation": 1.0} | probe
    return {"submission": {"claim": claim, "provenance": {"corpus_sha256": sha}},
            "verdict": {"adversarial_test_results": [result]}}  # fmt: skip


def test_the_newest_detector_record_on_the_corpus_is_taken(tmp_path):
    folder = tmp_path / "experiments" / "m" / "L0" / "N1-positive"
    folder.mkdir(parents=True)
    records = {"1": _raw(), "2": _raw(), "3": _raw(sha="other"), "4": _raw(claim="inverse"),
               "5": _raw(sha="other", prompt="SHA")}  # fmt: skip
    for name, record in records.items():
        (folder / f"{name}.json").write_text(json.dumps(record))
    found = report.newest_records(tmp_path, "m", "SHA")
    assert found == {"m/L0/N1-positive": folder / "2.json"}


def test_only_measured_hard_negatives_count():
    assert report.hard_negatives(_raw()) == [{"text": "p", "failed": True}]
    assert report.hard_negatives(_raw(passed=True)) == [{"text": "p", "failed": False}]
    assert report.hard_negatives(_raw(activation=None)) == []
    assert report.hard_negatives(_raw(kind="positive_holdout")) == []


def test_no_pole_is_its_own_partner():
    slugs = [str(i) for i in range(9)]
    found = report.partners(slugs)
    assert set(found) == set(found.values()) == set(slugs)
    assert all(a != b for a, b in found.items())


def test_closeness_takes_the_nearest_window_of_each_list():
    poles = [_pole("a", ["w1"], ["i1"], ("p", True)), _pole("b", ["w1", "w2"], [], ("q", False))]
    assert report.closeness(poles, _embed) == [
        {"slug": "a", "probes": [{"failed": True, "weak": 0.8, "inactive": 0.96, "other": 0.8}]},
        {"slug": "b", "probes": [{"failed": False, "weak": 1.0, "inactive": None, "other": 0.0}]},
    ]


def test_the_summary_compares_failed_probes_with_both_controls():
    row = {"slug": "a", "probes": [
        {"failed": True, "weak": 0.6, "inactive": None, "other": 0.1},
        {"failed": True, "weak": 0.4, "inactive": 0.2, "other": 0.5},
        {"failed": False, "weak": 0.3, "inactive": 0.2, "other": 0.2}]}  # fmt: skip
    found = report.summary([row, row], resamples=10)
    assert (found["poles"], found["failed"], found["passed"]) == (2, 4, 2)
    assert found["rates"]["failed.weak.mean"] == 0.5
    assert found["rates"]["failed.weak.0.5"] == found["rates"]["failed.other.0.5"] == 0.5
    assert found["rates"]["failed.inactive.mean"] == 0.2
    # Every pole is the same, so the interval has no width.
    assert found["contrasts"]["vs_passed.mean"] == [0.2, 0.2, 0.2]
    assert found["contrasts"]["vs_other.mean"] == [0.2, 0.2, 0.2]
    assert found["contrasts"]["vs_passed.0.4"] == [1.0, 1.0, 1.0]


def test_a_missing_group_has_no_rate_and_no_contrast():
    row = {"slug": "a", "probes": [{"failed": True, "weak": 0.6, "inactive": 0.1, "other": 0.1}]}
    found = report.summary([row], resamples=3)
    assert not any(name.startswith("passed") for name in found["rates"])
    assert {name.split(".")[0] for name in found["contrasts"]} == {"vs_other"}


@pytest.mark.parametrize("sampled", [True, False])
def test_the_command_mines_each_pole_once_and_writes_the_result(
    tmp_path, monkeypatch, record, sampled
):
    from openinterpretability.core.corpora import CorpusSample
    from openinterpretability.core.schemas import AuditRecord, ExperimentProvenance

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("w1\nw2")
    sha = hashlib.sha256(corpus.read_bytes()).hexdigest()
    sample = CorpusSample(seed=3, max_tokens=50, documents=1, corpus_documents=2, tokens=2,
                          sha256="0" * 64)  # fmt: skip
    provenance = ExperimentProvenance(corpus="corpus.txt", corpus_sha256=sha,
                                      corpus_sample=sample if sampled else None,
                                      dtype="float32", n_snippets=2, tokens_scanned=2,
                                      selection="manual", harness_version="0")  # fmt: skip
    submission = record.submission.model_copy(update={"provenance": provenance})
    whole = AuditRecord.model_validate(
        record.model_copy(update={"submission": submission}).model_dump()
    )
    for neuron in (1, 2):
        folder = tmp_path / "experiments" / "m" / "L0" / f"N{neuron}-positive"
        folder.mkdir(parents=True)
        (folder / "1.json").write_text(whole.model_dump_json())

    window = ActivatingExample(text="w1", tokens=["w1"], activations=[1.0], max_activation=1.0,
                               max_token_index=0)  # fmt: skip
    found = NearMisses(weak=[NearMiss(example=window, similarity=1)])
    requests, mined, loads = [], [], []
    monkeypatch.setattr(near_misses, "scanned_texts", lambda r, q: requests.append(q) or ["doc"])
    monkeypatch.setattr(near_misses, "mine", lambda *args: mined.append(args) or found)
    monkeypatch.setattr("openinterpretability.cli._load_runner",
                        lambda *args: loads.append(args) or SimpleNamespace())  # fmt: skip
    monkeypatch.setattr("openinterpretability.harness.scoring.explanation_scores.embed",
                        lambda model, texts: torch.ones(len(texts), 1))  # fmt: skip
    out, lists = tmp_path / "out.json", tmp_path / "mined.jsonl"
    args = ["--wiki-dir", tmp_path, "--model", "m", "--corpus", corpus, "--mined", lists,
            "--out", out]  # fmt: skip
    for _ in range(2):  # the second run reads every pole from the file
        ran = CliRunner().invoke(report.main, [str(a) for a in args], catch_exceptions=False)
        assert ran.exit_code == 0
    assert len(mined) == 2 and len(loads) == 1 and len(lists.read_text().splitlines()) == 2
    ((_, _, examples, texts), _) = mined
    assert examples == whole.submission.top_examples and texts == ["doc"]
    (request,) = requests
    assert (request.max_tokens, request.sample_seed) == ((50, 3) if sampled else (None, 0))
    result = json.loads(out.read_text())
    assert (result["mined_poles"], result["poles_with_weak"], result["poles_with_inactive"]) == (
        2, 2, 0)  # fmt: skip
    assert result["poles"] == 2 and result["corpus_sha256"] == sha
    assert all(q["weak"] == 1.0 for row in result["rows"] for q in row["probes"])
