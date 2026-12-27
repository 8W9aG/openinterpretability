"""``scripts/trigger_precision.py``: matched cuts, false-fire counts and their intervals (#7356)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "trigger_precision", Path(__file__).parents[1] / "scripts" / "trigger_precision.py"
)
tp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tp)


def test_matched_cut_reaches_the_recall_with_ties_and_rounding():
    scores = [5.0, 4.0, 4.0, 1.0]
    assert tp.matched_cut(scores, 0.25) == 5.0
    assert tp.matched_cut(scores, 0.5) == 4.0
    assert tp.matched_cut(scores, 0.51) == 4.0
    assert tp.matched_cut(scores, 1.0) == 1.0
    # A recall of 0 still keeps the top positive, so the cut is never above every score.
    assert tp.matched_cut(scores, 0.0) == 5.0
    for recall in (0.25, 0.5, 0.51, 0.76, 1.0):
        cut = tp.matched_cut(scores, recall)
        assert sum(s >= cut for s in scores) / len(scores) >= recall


def test_wilson_has_width_at_the_edges_and_is_symmetric():
    assert tp.wilson(0, 0) == (0.0, 1.0)
    low, high = tp.wilson(0, 13)
    assert low == 0.0 and 0.2 < high < 0.25
    low, high = tp.wilson(13, 13)
    assert high == 1.0 and 0.75 < low < 0.8
    a, b = tp.wilson(3, 10)
    c, d = tp.wilson(7, 10)
    assert abs(a - (1 - d)) < 1e-12 and abs(b - (1 - c)) < 1e-12


def test_per_document_counts_false_and_true_fires_apart():
    counts = tp.per_document(
        [True, True, False, True, False], [False, True, False, True, True], [0, 0, 0, 1, 1]
    )
    assert counts == {0: [1, 2, 1, 1], 1: [0, 0, 1, 2]}


def test_rates_totals_and_an_interval_that_brackets_the_rate():
    counts = {d: [d % 3 == 0, 50, 1, 2] for d in range(30)}
    r = tp.rates(counts, resamples=300, seed=1)
    assert (r["false_fires"], r["negatives"]) == (10, 1500)
    assert r["false_fire_rate"] == 10 / 1500 and r["recall"] == 0.5
    low, high = r["false_fire_rate_interval"]
    assert low < r["false_fire_rate"] < high
    assert r["recall_interval"] == [0.5, 0.5]


def test_rates_with_no_negatives_or_positives_gives_none():
    r = tp.rates({0: [0, 0, 0, 0]}, resamples=5, seed=0)
    assert r["false_fire_rate"] is None and r["recall"] is None
    assert r["false_fire_rate_interval"] is None and r["recall_interval"] is None


def test_prompt_fires_counts_peaks_at_the_cut():
    out = tp.prompt_fires([0.5, 1.0, 2.0], 1.0)
    assert (out["fired"], out["prompts"]) == (2, 3)
    assert out["interval"] == list(tp.wilson(2, 3))
    assert tp.prompt_fires([], 1.0) == {"fired": 0, "prompts": 0, "interval": [0.0, 1.0]}


def test_report_sorts_rows_by_slug(tmp_path):
    paths = []
    for i, slug in enumerate(["m/L9/N1-positive", "m/L1/N2-negative"]):
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps({"slug": slug}))
        paths.append(str(p))
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(tp.main, ["report", *paths, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert [json.loads(r)["slug"] for r in out.read_text().splitlines()] == [
        "m/L1/N2-negative",
        "m/L9/N1-positive",
    ]


def test_score_corpus_drops_each_windows_first_token():
    import torch

    class Win:
        def __init__(self, ids, labels, document):
            self.ids, self.labels, self.document = ids, labels, document

    def scorer(ids_list):
        # Each trigger scores a token by its id, so the kept scores name the kept tokens.
        return [{t: torch.tensor(ids, dtype=torch.float) for t in tp.TRIGGERS} for ids in ids_list]

    wins = [Win([1, 2, 3], [False, True, False], 0), Win([4, 5], [True, False], 1)]
    scores, labels, documents = tp._score_corpus(scorer, wins, t0=0.0, batch=1)
    assert scores == {t: [2.0, 3.0, 5.0] for t in tp.TRIGGERS}
    assert labels == [True, False, False]
    assert documents == [0, 0, 1]
