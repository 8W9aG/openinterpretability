"""The measures and figures of ``papers/size-specificity/`` (#4226)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


census = _load("size_specificity")
records = _load("size_specificity_records")
figures = _load("figures_size_specificity")


# The census of activation sparsity.


def test_group_row_leaves_dead_and_default_on_poles_out_of_the_mean():
    # Pole 0 is active on segments 0 and 2, pole 1 is dead, pole 2 is default-on.
    active = torch.tensor([[1, 0, 1], [0, 0, 1], [1, 0, 1], [0, 0, 1]], dtype=torch.bool)
    per_token = torch.tensor([0.1, 0.0, 0.9])
    live = torch.tensor([True, False, True])
    docs = torch.tensor([5, 5, 7, 7])
    row = census.group_row(active, per_token, live, docs)
    assert (row["poles"], row["dead"], row["default_on"], row["counted"]) == (3, 1, 1, 1)
    assert row["mean"] == 0.5
    assert row["token_mean"] == 0.1
    assert row["quantiles"] == [0.5] * len(census.QUANTILES)
    assert row["with_default_on_counted"] == 2
    assert row["with_default_on_mean"] == 0.75
    assert row["with_default_on_token_mean"] == 0.5
    low, high = row["mean_ci"]
    assert 0.0 <= low <= 0.5 <= high <= 1.0


def test_group_row_of_poles_that_are_all_dead_has_no_mean():
    row = census.group_row(
        torch.zeros(2, 2, dtype=torch.bool),
        torch.zeros(2),
        torch.tensor([False, False]),
        torch.tensor([0, 1]),
    )
    assert row["counted"] == 0
    assert row["mean"] is row["mean_ci"] is row["quantiles"] is row["token_mean"] is None


def test_held_out_counts_a_pole_active_when_its_peak_reaches_its_line(toy_runner):
    ids = torch.randint(1, 16, (3, 2 * census.SEGMENT))
    maxima = census.fit_maxima(toy_runner, ids)
    assert sorted(maxima) == list(range(toy_runner.n_layers))
    active, tokens = census.held_out(toy_runner, ids, maxima)
    # The fit and held-out windows are the same here. So each live pole reaches its line on
    # at least one segment, the one that holds its maximum.
    for layer, poles in maxima.items():
        for pole, top in poles.items():
            hit = active[layer, pole].any(0)
            assert torch.equal(hit, top.cpu() > 0)
            assert tokens[layer, pole].shape == top.shape
            assert active[layer, pole].shape == (3 * 2, top.numel())


def test_model_rows_gives_the_whole_model_then_each_band(toy_runner):
    ids = torch.randint(1, 16, (2, census.SEGMENT))
    maxima = census.fit_maxima(toy_runner, ids)
    active, tokens = census.held_out(toy_runner, ids, maxima)
    rows = list(census.model_rows(active, tokens, maxima, torch.tensor([0, 1]), 2 * 31))
    assert [(r["pole"], r["band"]) for r in rows] == [
        (pole, band) for pole, _ in census.POLES for band in (None, 0, 1, 2)
    ]  # three layers fall in bands 0, 1 and 2, so band 3 has no row
    width = maxima[0]["positive"].numel()
    assert rows[0]["poles"] == 3 * width and rows[1]["poles"] == width


def test_main_writes_every_pole_and_band(toy_runner, tmp_path, monkeypatch):
    corpus = tmp_path / "corpus.jsonl"
    texts = ["abcdefghij"[i % 10] * 300 for i in range(12)]  # 2 windows of 128 per document
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    monkeypatch.setattr(census, "_load", lambda *a: toy_runner)
    monkeypatch.setattr(census, "FIT_WINDOWS", 4)
    monkeypatch.setattr(census, "TEST_WINDOWS", 8)
    out = tmp_path / "results.jsonl"
    args = ["--model", "toy", "--corpus", str(corpus), "--device", "cpu", "--out", str(out)]
    result = CliRunner().invoke(census.main, args)
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == len(census.POLES) * (1 + toy_runner.n_layers)
    head = rows[0]
    assert (head["table"], head["model"], head["dtype"]) == ("sparsity", "toy", "bfloat16")
    assert (head["fit_windows"], head["test_windows"], head["test_docs"]) == (4, 8, 4)
    assert head["layers"] == toy_runner.n_layers and head["segment"] == census.SEGMENT


# The review and precision measures from the records.


def _record(when, status, *, selection="random", layers=4, hard=(), scores=None):
    tests = [{"kind": "hard_negative", "passed": p} for p in hard]
    return {
        "submission": {"provenance": {"selection": selection}, "model_num_layers": layers},
        "verdict": {
            "timestamp": when,
            "status": status,
            "adversarial_test_results": tests,
            "explanation_scores": scores,
        },
    }


def _scores(judge=records.JUDGE, windows=((True, True), (False, True), (False, False))):
    return {
        "judge_model": judge,
        "detection": {"balanced_accuracy": 0.5},
        "detection_windows": [{"label": lab, "judged": j} for lab, j in windows],
        "active_windows": 2,
        "candidate_windows": 10,
    }


def _write(root, model, layer, neuron, pole, recs):
    folder = root / model.replace("/", "--") / f"L{layer}" / f"N{neuron}-{pole}"
    folder.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(recs):
        (folder / f"2026110{i}T000000Z.json").write_text(json.dumps(rec))


@pytest.fixture
def root(tmp_path):
    root = tmp_path / "experiments"
    model = "Qwen/Qwen2.5-0.5B"
    # A random pole whose first review passed, and was later scored by the judge.
    _write(
        root,
        model,
        0,
        1,
        "positive",
        [
            _record("2026-11-01T00:00:00Z", "VERIFIED", hard=(True, False)),
            _record("2026-11-02T00:00:00Z", "VERIFIED", scores=_scores()),
        ],
    )
    # A random pole whose first review failed. Its later pass counts for precision only.
    _write(
        root,
        model,
        3,
        2,
        "negative",
        [
            _record("2026-11-01T00:00:00Z", "REJECTED", hard=(True, True)),
            _record("2026-11-03T00:00:00Z", "VERIFIED", scores=_scores(windows=((True, True),))),
        ],
    )
    # A targeted pole and an attention head, which do not count.
    _write(
        root,
        model,
        1,
        3,
        "positive",
        [_record("2026-11-01T00:00:00Z", "VERIFIED", selection="targeted")],
    )
    head = root / model.replace("/", "--") / "L1" / "H2"
    head.mkdir(parents=True)
    (head / "20261101T000000Z.json").write_text("{}")
    return root


def test_random_units_keeps_random_neuron_poles_oldest_first(root):
    units = records.random_units(root, "Qwen/Qwen2.5-0.5B")
    assert sorted(units) == [(0, 1, "positive"), (3, 2, "negative")]
    assert [r["verdict"]["status"] for r in units[3, 2, "negative"]] == ["REJECTED", "VERIFIED"]


def test_review_rows_count_first_reviews_by_band(root):
    units = records.random_units(root, "Qwen/Qwen2.5-0.5B")
    rows = list(records.review_rows("m", units))
    assert [r["band"] for r in rows] == [None, 0, 3]
    whole = rows[0]
    assert (whole["units"], whole["verified"], whole["verified_share"]) == (2, 1, 0.5)
    assert (whole["hard_negatives"], whole["hard_negative_pass"]) == (4, 0.75)
    assert whole["hard_negative_ci"][0] <= 0.75 <= whole["hard_negative_ci"][1]


def test_review_row_without_hard_negatives_has_no_pass_rate():
    row = records.review_row([_record("t", "VERIFIED")])
    assert row["hard_negative_pass"] is None and row["hard_negative_ci"] is None


def test_precision_row_pools_the_judges_answers(root):
    units = records.random_units(root, "Qwen/Qwen2.5-0.5B")
    row = records.precision_row("m", units)
    assert (row["units"], row["tp"], row["fp"], row["pos"], row["neg"]) == (2, 2, 1, 2, 2)
    assert row["precision"] == round(2 / 3, 4)
    assert (row["tpr"], row["fpr"], row["active_share"]) == (1.0, 0.5, 0.2)
    assert row["judge"] == records.JUDGE


def test_precision_row_is_none_when_the_judge_scored_nothing():
    units = {(0, 0, "positive"): [_record("t", "VERIFIED", scores=_scores(judge="other"))]}
    assert records.precision_row("m", units) is None


def test_precision_row_with_no_picked_window_has_no_precision():
    units = {
        (0, 0, "positive"): [
            _record("t", "VERIFIED", scores=_scores(windows=((True, False), (False, False))))
        ]
    }
    row = records.precision_row("m", units)
    assert row["precision"] is None and row["tpr"] == 0.0


def test_records_main_writes_review_and_precision_rows(root, tmp_path, monkeypatch):
    monkeypatch.setattr(records, "MODELS", ("Qwen/Qwen2.5-0.5B", "EleutherAI/pythia-70m"))
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(records.main, ["--root", str(root), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["table"], r["model"]) for r in rows if r.get("band") is None] == [
        ("review", "Qwen/Qwen2.5-0.5B"),
        ("precision", "Qwen/Qwen2.5-0.5B"),
    ]


# The figures.


def _rows():
    rows = []
    for _, _, models in figures.FAMILIES:
        for i, model in enumerate(models):
            for band in (None, 0, 1, 2, 3):
                mean = 0.4 - 0.05 * i - 0.01 * (band or 0)
                rows.append(
                    {
                        "table": "sparsity",
                        "model": model,
                        "dtype": "bfloat16",
                        "pole": "positive",
                        "band": band,
                        "layers": 6 * (i + 1),
                        "width": 2048,
                        "mean": mean,
                        "mean_ci": [mean - 0.01, mean + 0.01],
                    }
                )
    for i, model in enumerate(figures.QWEN):
        rows.append(
            {
                "table": "review",
                "model": model,
                "band": None,
                "verified_share": 0.3 - 0.05 * i,
                "verified_ci": [0.25, 0.35],
                "hard_negative_pass": 0.8,
                "hard_negative_ci": [0.75, 0.85],
            }
        )
        rows.append(
            {
                "table": "precision",
                "model": model,
                **{k: 0.5 for k in ("precision", "fpr", "active_share")},
                **{f"{k}_ci": [0.4, 0.6] for k in ("precision", "fpr", "active_share")},
            }
        )
    return rows


def test_build_draws_every_figure_with_a_label_for_each_model():
    built = figures.build(_rows())
    assert sorted(built) == ["bands.svg", "ladder.svg", "measures.svg"]
    ladder = built["ladder.svg"].render()
    for _, _, models in figures.FAMILIES:
        for model in models:
            assert figures.short(model) in ladder
    assert "pythia-1b" in built["bands.svg"].render()
    assert "share of hard negatives that pass" in built["measures.svg"].render()


def test_spread_keeps_labels_apart_in_order():
    assert figures.spread([(10, "a"), (12, "b"), (14, "c")], 5) == [
        (10, "a"),
        (15, "b"),
        (20, "c"),
    ]
