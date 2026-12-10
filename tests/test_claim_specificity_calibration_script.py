"""Calibrate the embedding estimate of a claim's precision (#9209)."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner

from openinterpretability import cli


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    return SimpleNamespace(
        stats=importlib.import_module("claim_specificity_stats"),
        cal=importlib.import_module("claim_specificity_calibration"),
    )


def _row(unit, explanation, specificity, score, week="W1", **extra):
    return {
        "record_path": f"{unit}/{explanation}", "unit_dir": unit, "model": "m",
        "corpus_week": week, "explanation": explanation, "specificity": specificity,
        "status": "VERIFIED" if specificity >= 0.8 else "REJECTED", "band": 20,
        "base_rate": extra.pop("base_rate", 0.5), "precision": score, "recall": score,
        "lift": score, "cosine_auroc": score,
    } | extra  # fmt: skip


def test_rank_auroc_counts_a_tie_as_half_and_needs_both_classes(scripts):
    labels = np.array([True, False, False])
    assert scripts.stats.rank_auroc(np.array([0.5, 0.5, 0.1]), labels) == 0.75
    assert scripts.stats.rank_auroc(np.array([0.5]), np.array([True])) is None
    assert scripts.stats.rank_auroc(np.array([0.5]), np.array([False])) is None


def test_the_band_has_as_many_windows_as_fire(scripts):
    cosine = np.linspace(1, 0, 100)
    fires = np.zeros(100, dtype=bool)
    fires[:20] = fires[60:80] = True  # 40 fire, and 20 of them are in the top 40
    found = scripts.stats.band_scores(cosine, fires)
    assert (found["band"], found["base_rate"]) == (40, 0.4)
    assert found["precision"] == found["recall"] == 0.5
    assert found["lift"] == pytest.approx(0.1)


def test_a_rare_unit_gets_the_smallest_band_and_a_silent_one_no_score(scripts):
    fires = np.zeros(100, dtype=bool)
    assert scripts.stats.band_scores(np.arange(100.0), fires) is None
    fires[-2:] = True
    found = scripts.stats.band_scores(np.arange(100.0), fires)
    assert (found["band"], found["precision"], found["recall"]) == (20, 0.1, 1.0)


def test_within_a_unit_only_different_explanations_on_one_corpus_compare(scripts):
    rows = [
        _row("u", "a", 0.9, 0.8), _row("u", "b", 0.5, 0.2),  # the better one is higher
        _row("u", "a", 0.2, 0.9),  # worse than both, and higher: one loss, and "a" twice
        _row("u", "c", 0.1, 0.0, week="W2"),  # another corpus
        _row("v", "a", 0.5, 0.3), _row("v", "b", 0.52, 0.1),  # too close
        _row("w", "a", 0.1, 0.3), _row("w", "b", 0.9, 0.3),  # a tie
    ]  # fmt: skip
    units = scripts.stats.unit_accuracies(rows, "precision")
    assert units == [
        {"unit_dir": "u", "pairs": 2, "accuracy": 0.5},
        {"unit_dir": "w", "pairs": 1, "accuracy": 0.5},
    ]


def test_the_interval_resamples_units_and_drops_an_undefined_draw(scripts):
    rows = [_row("u", "a", 0.9, 0.8), _row("u", "b", 0.5, 0.2), _row("v", "a", 0.1, 0.1)]
    sizes = set()

    def statistic(sample):
        sizes.add(len(sample))
        return None if len(sample) == 2 else 1.0

    assert scripts.stats.interval(rows, statistic) == [1.0, 1.0]
    assert sizes == {2, 3, 4}  # v twice, one of each, u twice


def _rows(sign):
    """Ten units with two attempts, whose primary score follows the specificity or opposes it."""
    rows = []
    for i in range(10):
        for j, name in enumerate("ab"):
            spec = 0.05 * i + 0.5 * j
            jev = {"jev_auroc": (i * 7 % 10) / 10, "cosine_auroc_jev_windows": 0.5}
            extra = jev if i % 2 else {}
            rows.append(
                _row(
                    f"u{i}", name, spec, 0.5 + sign * spec / 2, base_rate=(i * 3 % 10) / 10, **extra
                )
            )
    return rows


@pytest.mark.parametrize(("sign", "passes"), [(1, True), (-1, False)])
def test_the_rule_passes_a_score_that_follows_specificity_and_only_that(
    scripts, monkeypatch, sign, passes
):
    monkeypatch.setattr(scripts.stats, "RESAMPLES", 50)
    found = scripts.stats.analyze(_rows(sign))
    assert (found["passes"], set(found["checks"].values())) == (passes, {passes})
    assert (found["records"], found["shared_with_jev"]["records"]) == (20, 10)
    assert found["scores"]["precision"]["within_accuracy"] == (1.0 if passes else 0.0)
    assert found["post_hoc"]["partial_spearman_specificity"] == pytest.approx(sign, abs=1e-3)
    assert [m["model"] for m in found["by_model"]] == ["m"]


def test_jev_is_scored_only_on_windows_of_both_classes(scripts):
    windows = [{"text": "x", "active": True}, {"text": "y", "active": False}]
    vectors = {"x": np.array([1.0, 0.0]), "y": np.array([0.0, 1.0])}
    row = {"windows": windows, "probs": [0.2, 0.9]}
    found = scripts.cal.jev_scores(row, np.array([1.0, 0.0]), vectors)
    assert found == {"jev_auroc": 0.0, "cosine_auroc_jev_windows": 1.0}
    one_class = {"windows": windows[:1], "probs": [0.2]}
    assert scripts.cal.jev_scores(one_class, np.array([1.0, 0.0]), vectors) == {}


def test_main_scores_each_record_and_measures_a_unit_once(scripts, monkeypatch, tmp_path):
    cal = scripts.cal
    identifier = {"model_name": "m", "layer": 0, "neuron_idx": 1, "pole": "positive"}
    (tmp_path / "corpus").write_text("")

    def record(unit, name, index):
        return {
            "record_path": f"{unit}/{name}", "unit_dir": unit, "model": "m", "corpus_week": "W1",
            "corpus_path": str(tmp_path / "corpus"), "explanation": name, "status": "REJECTED",
            "identifier": identifier | {"neuron_idx": index}, "first_token_floor": False,
            "scale": 4.0, "specificity": 0.5, "raw_submission": {},
        }  # fmt: skip

    records = [record("u", "a", 1), record("u", "b", 1), record("silent", "a", 2)]
    jev = {"u/a": {"windows": [{"text": "w0", "active": True}, {"text": "w9", "active": False}],
                   "probs": [0.9, 0.1]}}  # fmt: skip
    texts = [f"w{i}" for i in range(40)]
    measured, loads, results = [], [], {}

    def measure(runner, windows, unit, batch_size):
        measured.append(unit)
        return [SimpleNamespace(peak=1.0 if i < 10 else 0.0) for i in range(len(windows))]

    monkeypatch.setattr(cli, "_load_runner", lambda *args: loads.append(args) or object())
    monkeypatch.setattr(cal, "_discover_records", lambda root: records[:2])
    monkeypatch.setattr(cal, "_load_cache", lambda path: jev)
    monkeypatch.setattr(cal, "read_corpus", lambda path: (texts, "", None, None))
    monkeypatch.setattr(cal, "cut_windows", lambda runner, docs, n: docs)
    monkeypatch.setattr(cal, "embed", lambda model, docs: torch.ones(len(docs), 2))
    monkeypatch.setattr(cal, "window_vectors", lambda docs: torch.ones(len(docs), 2))
    monkeypatch.setattr(cal, "submission_unit", lambda evidence: evidence.identifier)
    monkeypatch.setattr(cal, "measure_windows", measure)
    monkeypatch.setattr(cal, "analyze", lambda rows: results.update(rows=rows) or {"n": len(rows)})
    out, cache = tmp_path / "out.json", tmp_path / "peaks"
    args = ["--experiments-dir", str(tmp_path), "--cache", str(cache), "--out", str(out)]

    ran = CliRunner().invoke(cal.main, args, catch_exceptions=False)
    assert ran.exit_code == 0
    assert json.loads(out.read_text()) == {"candidates": 2, "embedder": cal.EMBEDDER, "n": 2}
    # The line is a quarter of the scale, so a peak of 1.0 fires.
    assert [r["base_rate"] for r in results["rows"]] == [0.25, 0.25]
    assert ["jev_auroc" in r for r in results["rows"]] == [True, False]
    assert (len(loads), len(measured)) == (1, 1)

    # A second run reads the unit's peaks from the cache, and a silent unit is left out.
    monkeypatch.setattr(cal, "_discover_records", lambda root: records)
    monkeypatch.setattr(cal, "_load_cache", lambda path: {})
    monkeypatch.setattr(
        cal, "measure_windows",
        lambda runner, windows, unit, batch_size: [SimpleNamespace(peak=0.0)] * len(windows),
    )  # fmt: skip
    CliRunner().invoke(cal.main, args, catch_exceptions=False)
    assert [r["record_path"] for r in results["rows"]] == ["u/a", "u/b"]
    assert json.loads(out.read_text())["candidates"] == 3
