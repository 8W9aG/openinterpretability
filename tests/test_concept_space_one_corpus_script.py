"""The shared map's poles from one corpus (scripts/concept_space_one_corpus.py, #5425)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "concept_space_one_corpus", _SCRIPTS / "concept_space_one_corpus.py"
)
oc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(oc)


def test_cut_keeps_full_pieces_and_drops_a_tail_with_no_counted_token():
    ids = list(range(oc.PIECE * 2 + oc.CONTEXT))  # the tail holds CONTEXT tokens: none counts
    pieces = oc.cut(ids)
    assert [len(p) for p in pieces] == [oc.PIECE, oc.PIECE]
    assert pieces[1][0] == oc.PIECE


def test_cut_keeps_a_tail_with_one_counted_token_and_stops_at_most():
    assert [len(p) for p in oc.cut(list(range(oc.CONTEXT + 1)))] == [oc.CONTEXT + 1]
    assert len(oc.cut(list(range(oc.PIECE * 10)))) == oc.PIECES_PER_DOC


def test_peaks_ignore_the_first_tokens_and_padding():
    acts = torch.zeros(2, oc.CONTEXT + 3, 2)
    acts[0, 0, 0] = 50.0  # before CONTEXT: never a peak
    acts[0, oc.CONTEXT, 0] = 4.0
    acts[0, oc.CONTEXT + 2, 1] = -7.0
    acts[1, oc.CONTEXT + 2, 0] = 9.0  # padding in piece 1
    acts[1, oc.CONTEXT + 1, 0] = 1.0
    mask = torch.ones(2, oc.CONTEXT + 3)
    mask[1, oc.CONTEXT + 2] = 0
    found = oc.peaks(acts, mask)
    values, positions = found["positive"]
    assert values.tolist() == [[4.0, 0.0], [1.0, 0.0]]
    assert positions[0, 0].item() == oc.CONTEXT and positions[1, 0].item() == oc.CONTEXT + 1
    values, positions = found["negative"]
    assert values.tolist() == [[0.0, 7.0], [0.0, 0.0]]
    assert positions[0, 1].item() == oc.CONTEXT + 2


def test_best_keeps_only_firing_rows_highest_first():
    assert oc.best([1.0, 0.0, 5.0, 2.0, 5.0], 3) == [2, 4, 3]
    assert oc.best([0.0], 1) == []


def test_text_at_cuts_the_map_window_and_marks_the_peak():
    tokens = [f" t{i}" for i in range(60)]
    text = oc.text_at(tokens, 30)
    assert text.startswith("t10") and text.endswith(" t50")
    assert "« t30»" in text
    assert oc.text_at(["a", " b"], 0) == "«a» b"


def test_batches_pad_and_mask_each_batch():
    out = list(oc.batches([[1, 2, 3], [4], [5, 6]], pad=0, size=2))
    assert [b["input_ids"].tolist() for b in out] == [[[1, 2, 3], [4, 0, 0]], [[5, 6]]]
    assert out[0]["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_pole_means_average_each_poles_rows_from_one_call():
    calls = []

    def encode(texts):
        calls.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts])

    found = oc.pole_means([["ab", "abcd"], ["a"]], encode)
    assert found.tolist() == [[3.0, 1.0], [1.0, 1.0]]
    assert calls == [["ab", "abcd", "a"]]


def test_moved_counts_poles_that_keep_their_region():
    published = [{"model": "m", "slug": s, "cluster": c} for s, c in (("a", 1), ("b", 2))]
    published.append({"model": "n", "slug": "c", "cluster": 1})
    trained = [{"model": "m", "slug": "a", "cluster": 1}, {"model": "m", "slug": "b", "cluster": 1},
               {"model": "n", "slug": "z", "cluster": 1}]  # fmt: skip
    rows = oc.moved("map", published, trained)
    assert [(r["model"], r["poles"], r["same"]) for r in rows] == [("m", 2, 0.5), ("n", 0, 0.0)]
    assert {(r["kind"], r["partition"]) for r in rows} == {("same", "map")}


def test_group_rows_give_models_pairs_and_split_half():
    points = [{"model": m, "cluster": c} for m in ("a", "b") for c in (0, 1, 1, 0)]
    rows = oc.group_rows("map", "one-corpus", points, [0, 1], lambda pts, m, rng: 0.5)
    kinds = [(r["kind"], r.get("model", r.get("a"))) for r in rows]
    assert kinds == [("model", "a"), ("model", "b"), ("pair", "a")]
    assert rows[0]["coverage"] == 1.0 and rows[0]["split_half"] == 0.5
    assert rows[2]["overlap"] == 1.0 and rows[2]["group"] == "one-corpus"


def test_labels_and_cache_paths_name_the_twin():
    assert oc.label("x/y", False) == "x/y"
    assert oc.cache_path("x/y", False).name == "x--y.json"


def test_main_dispatches_each_stage(monkeypatch):
    seen = []
    monkeypatch.setattr(oc, "scan", lambda *a: seen.append(("scan", *a)))
    monkeypatch.setattr(oc, "measure", lambda: seen.append(("measure",)))
    oc.main(["scan", "EleutherAI/pythia-70m", "--untrained", "--batch", "4"])
    oc.main(["scan", "openai-community/gpt2"])
    oc.main(["measure"])
    assert seen == [("scan", "EleutherAI/pythia-70m", True, 4),
                    ("scan", "openai-community/gpt2", False, oc.BATCH), ("measure",)]  # fmt: skip
    with pytest.raises(SystemExit):
        oc.main(["scan", "not/a-model"])


def test_the_published_results_hold_every_group_at_every_partition():
    path = Path(__file__).parents[1] / oc.OUT
    rows = [__import__("json").loads(line) for line in path.read_text().splitlines()]
    groups = {(r["partition"], r["group"]) for r in rows if r["kind"] == "pair"}
    for name in oc.PARTITIONS:
        assert {(name, g) for g in ("published", "one-corpus", "untrained")} <= groups
        assert sum(r["kind"] == "twin" and r["partition"] == name for r in rows) == len(oc.MODELS)


def test_partition_rows_split_trained_from_twins_and_pair_each_model_with_its_twin():
    placed = [{"model": m, "slug": f"{m}{i}", "cluster": i % 2}
              for m in ("a", "a (untrained)", "b", "b (untrained)") for i in range(4)]  # fmt: skip
    published = [
        {"model": m, "slug": f"{m}{i}", "cluster": 0} for m in ("a", "b") for i in range(4)
    ]
    rows = oc.partition_rows("map", [0, 1], placed, published, lambda pts, m, rng: 0.5)
    assert rows[0] == {"kind": "partition", "partition": "map", "regions": 2}
    models = {(r["group"], r["model"]) for r in rows if r["kind"] == "model"}
    assert models == {("published", "a"), ("published", "b"), ("one-corpus", "a"),
                      ("one-corpus", "b"), ("untrained", "a (untrained)"),
                      ("untrained", "b (untrained)")}  # fmt: skip
    twins = [(r["a"], r["b"]) for r in rows if r["kind"] == "twin"]
    assert twins == [("a", "a (untrained)"), ("b", "b (untrained)")]
    same = [(r["model"], r["same"]) for r in rows if r["kind"] == "same"]
    assert same == [("a", 0.5), ("b", 0.5)]
