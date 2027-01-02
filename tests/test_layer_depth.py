"""Sisters' relative depths against chance (scripts/layer_depth.py, #4441)."""

import importlib.util
import json
import sys
from pathlib import Path

from openinterpretability.crossmodel.head_sisters import HeadSisterRow
from openinterpretability.crossmodel.sisters import SisterRow

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("layer_depth", _SCRIPTS / "layer_depth.py")
ld = importlib.util.module_from_spec(_SPEC)
sys.modules["layer_depth"] = ld  # the dataclass looks its module up
_SPEC.loader.exec_module(ld)

_COMMON = {"model_revision": None, "other_revision": None, "corpus": "c", "corpus_sha256": "x",
           "tokens": 10, "coverage": 1.0}  # fmt: skip


def _neuron(layer, other_layer, back=None, pearson=0.5, rotated=0.1, model="gpt2", other="m/b",
            layers=12, other_layers=24, idx=0):  # fmt: skip
    slug = f"{model}/L{layer}/N{idx}-positive"
    match = {"layer": other_layer, "neuron_idx": idx, "pole": "negative", "pearson": pearson,
             "back_slug": back or slug, "back_pearson": pearson}  # fmt: skip
    return SisterRow(slug=slug, other=other, matches=[match], rotated=rotated, layers=layers,
                     other_layers=other_layers, **_COMMON)  # fmt: skip


def _head(layer, other_layer, idx=0, model="gpt2", other="m/b"):
    slug = f"{model}/L{layer}/H{idx}"
    match = {"layer": other_layer, "head_idx": idx, "pearson": 0.5, "back_slug": slug,
             "back_pearson": 0.5}  # fmt: skip
    return HeadSisterRow(slug=slug, other=other, matches=[match], rotated=0.1, layers=12,
                         other_layers=24, **_COMMON)  # fmt: skip


def test_sisters_keep_only_mutual_matches_above_the_reference():
    rows = [_neuron(1, 2), _neuron(3, 4, back="gpt2/L9/N9-positive"), _neuron(5, 6, rotated=0.9),
            _neuron(7, 8, layers=None)]  # fmt: skip
    found = ld.sisters(rows, [])
    assert [(s.a_layer, s.b_layer) for s in found["neuron"]] == [(1, 2)]
    assert found["head"] == []


def test_a_pair_found_from_both_sides_counts_once_and_is_oriented_by_slug():
    here = _neuron(3, 5, model="gpt2", other="m/b")
    # The same pair, found by the search from model m--b's side.
    there = SisterRow(slug="m--b/L5/N0-negative", other="gpt2", rotated=0.1, layers=24,
                      other_layers=12, matches=[{"layer": 3, "neuron_idx": 0,
                      "pole": "positive", "pearson": 0.5, "back_slug": "m--b/L5/N0-negative",
                      "back_pearson": 0.5}], **_COMMON)  # fmt: skip
    (s,) = ld.sisters([here, there], [])["neuron"]
    assert (s.a, s.b, s.a_unit, s.b_unit) == ("gpt2", "m--b", "gpt2/L3/N0-positive",
                                              "m--b/L5/N0-negative")  # fmt: skip
    assert (s.a_layers, s.b_layers) == (12, 24)
    assert s.a_depth == 3 / 11 and s.b_depth == 5 / 23


def test_heads_are_read_with_their_head_slug():
    (s,) = ld.sisters([], [_head(2, 4, idx=3)])["head"]
    assert s.b_unit == "m--b/L4/H3" and s.a_unit == "gpt2/L2/H3"


def test_aligned_depths_beat_the_shuffled_pairing():
    depths = [i / 9 for i in range(10)]
    result = ld.permutation_test([(depths, depths)], permutations=500)
    assert result["median_gap"] == 0.0
    assert result["null_median_gap"] > 0.2
    assert result["p"] < 0.01


def test_reversed_depths_do_not_beat_chance():
    depths = [i / 9 for i in range(10)]
    result = ld.permutation_test([(depths, depths[::-1])], permutations=500)
    assert result["p"] > 0.9


def test_the_permutation_test_is_seeded():
    a, b = [0.1, 0.5, 0.9, 0.3], [0.2, 0.4, 0.8, 0.1]
    assert ld.permutation_test([(a, b)], 200) == ld.permutation_test([(a, b)], 200)


def test_the_layer_map_compares_found_and_predicted_layers():
    pairs = ld.sisters([_neuron(11, 23, idx=0), _neuron(11, 21, idx=1), _neuron(0, 5)], [])
    assert ld.layer_map(pairs["neuron"]) == [
        {"layer": 0, "sisters": 1, "found": 5, "predicted": 0},
        {"layer": 11, "sisters": 2, "found": 22, "predicted": 23},
    ]


def test_analyse_reports_each_pair_pooled_and_beyond_the_first_layer():
    rows = [_neuron(i, 2 * i, idx=i) for i in range(12)]
    rows += [_neuron(i, i, idx=i, other="m/c", other_layers=12) for i in range(4)]
    result = ld.analyse(ld.sisters(rows, []), permutations=200)
    neuron = result["kinds"]["neuron"]
    assert neuron["sisters"] == 16
    assert [p["b"] for p in neuron["pairs"]] == ["m--b", "m--c"]
    b = neuron["pairs"][0]
    assert b["spearman"] == 1.0 and b["layers"] == [12, 24] and b["sisters"] == 12
    assert b["map_within_one_layer"] == [12, 12]
    assert b["median_signed_gap"] < 0  # 2i/23 sits a little shallower than i/11
    assert neuron["beyond_first_layer"]["sisters"] == 14
    assert neuron["pooled"]["p"] < 0.01
    assert result["kinds"]["head"] == {"sisters": 0, "pooled": None,
                                       "beyond_first_layer": None, "pairs": []}  # fmt: skip


def test_main_writes_and_checks_the_file(tmp_path, monkeypatch, capsys):
    neurons = tmp_path / "n.jsonl"
    neurons.write_text("".join(_neuron(i, i, idx=i).model_dump_json() + "\n" for i in range(5)))
    # render reads its paths from its defaults.
    monkeypatch.setattr(ld.render, "__defaults__", (neurons, tmp_path / "missing.jsonl", 50))
    out = tmp_path / "out.json"
    assert ld.main(["--check", "--out", str(out)]) == 1  # no file yet
    assert ld.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text())["kinds"]["neuron"]["sisters"] == 5
    assert ld.main(["--check", "--out", str(out)]) == 0
    out.write_text("{}")
    assert ld.main(["--check", "--out", str(out)]) == 1
    assert "stale" in capsys.readouterr().out


def test_ranks_share_ties_and_spearman_needs_spread():
    assert ld.ranks([0.5, 0.1, 0.5, 0.5]) == [3.0, 1.0, 3.0, 3.0]
    assert ld.spearman([1, 1, 1], [0, 1, 2]) is None
    assert ld.spearman([0, 1, 2], [0, 1, 1]) == 0.866
