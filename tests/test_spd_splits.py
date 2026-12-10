"""Run F's splits: alive copies of a neuron that point apart (scripts/spd_splits.py, #6048)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from safetensors.torch import save_file

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("spd_splits", SCRIPTS / "spd_splits.py")
spd_splits = sys.modules["spd_splits"] = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(spd_splits)

# Neuron 0 has copies 0 and 1 (subcomponents 0, 1) at right angles: it splits. Neuron 1 has
# three alive copies (subcomponents 4, 5, 6) that point the same way: it doesn't. Neuron 2 has
# no alive copy.
IDS = [0, 1, 4, 5, 6]
WEIGHT = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.01], [2.0, 0.0]])
NEURON = torch.tensor([[1.0, 0, 0], [0.9, 0.1, 0], [0, 1.0, 0], [0, -1.0, 0], [0.2, 1.0, 0]])


def test_a_neuron_splits_only_when_two_alive_copies_point_apart():
    rows = spd_splits.neuron_rows(IDS, WEIGHT, NEURON)
    assert [r["alive"] for r in rows] == [2, 3, 0]
    assert [r["split"] for r in rows] == [True, False, False]
    assert rows[0]["lowest"] == 0.0 and rows[0]["pair"] == [0, 1]
    assert rows[1]["lowest"] > 0.99
    assert "own_cosine" not in rows[2] and "pair" not in rows[2]
    # The lowest cosine of each copy with its own neuron, on the neuron side.
    assert rows[0]["own_cosine"] == pytest.approx(0.9939, abs=1e-4)
    assert rows[1]["own_cosine"] == pytest.approx(0.9806, abs=1e-4)


def test_the_lowest_pair_is_the_two_most_different_rows():
    unit = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [0.6, 0.8], [-1.0, 0]]), dim=1)
    low, a, b = spd_splits.lowest_pair(unit, [0, 1, 2])
    assert low == pytest.approx(-1.0) and {a, b} == {0, 2}


def test_the_split_line_is_a_strict_upper_bound():
    weight = torch.tensor([[1.0, 0.0], [0.5, 0.75**0.5]])  # a cosine of exactly 0.5
    rows = spd_splits.neuron_rows([0, 1], weight, torch.tensor([[1.0], [1.0]]))
    assert rows[0]["lowest"] == pytest.approx(spd_splits.SPLIT_BELOW)
    assert rows[0]["split"] is False


def test_the_histogram_puts_each_end_in_its_own_bin():
    counts = spd_splits.histogram([-1.0, -0.95, 0.05, 0.99, 1.0])
    assert len(counts) == len(spd_splits.BINS) - 1
    assert counts[0] == 2 and counts[10] == 1 and counts[-1] == 2


def test_wilson_gives_the_known_interval():
    low, high = spd_splits.wilson(56, 249)
    assert (round(low, 4), round(high, 4)) == (0.1774, 0.2807)
    assert spd_splits.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_a_verified_pole_outranks_a_rejected_one():
    verdicts = {(3, 7, "positive"): "REJECTED", (3, 7, "negative"): "VERIFIED"}
    assert spd_splits.neuron_standing(verdicts, 3, 7) == "VERIFIED"
    verdicts = {(3, 7, "positive"): "NEEDS_REVISION", (3, 7, "negative"): "REJECTED"}
    assert spd_splits.neuron_standing(verdicts, 3, 7) == "REJECTED"
    assert spd_splits.neuron_standing({(3, 7, "positive"): "NEEDS_REVISION"}, 3, 7) == (
        "NEEDS_REVISION"
    )


def test_split_shares_by_standing_count_every_layer():
    rows = {(layer, site): [{"neuron": 0, "split": layer < 3}, {"neuron": 1, "split": False}]
            for layer in range(12) for site in spd_splits.SITES}  # fmt: skip
    verdicts = {(layer, 0, "positive"): "REJECTED" for layer in range(12)}
    table = spd_splits.by_standing(rows, verdicts)
    assert table["down"]["REJECTED"]["n"] == 12 and table["down"]["REJECTED"]["split"] == 3
    assert table["down"]["REJECTED"]["share"] == 0.25
    assert table["up"]["unstudied"] == {"n": 12, "split": 0, "share": 0.0, "low": 0.0,
                                        "high": round(spd_splits.wilson(0, 12)[1], 4)}  # fmt: skip
    assert table["up"]["VERIFIED"]["n"] == 0 and table["up"]["VERIFIED"]["high"] == 1.0


def test_jaccard_of_two_masks():
    a, b = torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])
    assert spd_splits.jaccard(a, b) == pytest.approx(1 / 3)
    none = torch.zeros(3, dtype=torch.bool)
    assert spd_splits.jaccard(none, none) == 1.0


def test_importance_reads_the_even_latents_and_clamps():
    torch.manual_seed(0)
    x = torch.randn(5, 3)
    w_out = torch.randn(4, 6)  # 3 subcomponents, each a latent pair
    weights = {"ci_in_w": torch.randn(3, 4), "ci_in_b": torch.randn(4), "ci_out_w": w_out,
               "ci_out_b": torch.randn(6) * 3}  # fmt: skip
    got = spd_splits.importance(x, weights)
    hidden = torch.nn.functional.gelu(x @ weights["ci_in_w"] + weights["ci_in_b"])
    want = (hidden @ w_out[:, 0::2] + weights["ci_out_b"][0::2]).clamp(0, 1)
    assert got.shape == (5, 3)
    assert torch.allclose(got, want)
    assert float(got.min()) >= 0.0 and float(got.max()) <= 1.0


def test_coactivation_reads_the_lowest_pair_of_each_neuron():
    rows = [{"pair": [0, 1], "split": True}, {"pair": [2, 3], "split": False}, {"alive": 0}]
    important = torch.tensor([[True, False, True, True], [False, True, True, True],
                              [False, False, False, True]])  # fmt: skip
    got = spd_splits.coactivation(rows, important)
    assert got["split_pairs"] == 1 and got["split_jaccard_median"] == 0.0
    assert got["kept_pairs"] == 1 and got["kept_jaccard_median"] == pytest.approx(2 / 3, abs=1e-4)
    assert sum(got["split_jaccard_hist"]) == 1 and got["split_jaccard_hist"][0] == 1
    assert spd_splits.coactivation([], important)["split_jaccard_median"] is None


def _record(path: Path, status: str, timestamp: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"verdict": {"status": status, "timestamp": timestamp}}))


def test_latest_verdicts_keep_each_poles_newest(tmp_path):
    _record(tmp_path / "L2/N5-positive/a.json", "REJECTED", "2026-11-01T00:00:00Z")
    _record(tmp_path / "L2/N5-positive/b.json", "VERIFIED", "2026-11-02T00:00:00Z")
    _record(tmp_path / "L2/N5-negative/a.json", "NEEDS_REVISION", "2026-11-03T00:00:00Z")
    _record(tmp_path / "L2/N5-negative/b.json", "REJECTED", "2026-11-01T00:00:00Z")
    verdicts = spd_splits.latest_verdicts(tmp_path)
    assert verdicts == {(2, 5, "positive"): "VERIFIED", (2, 5, "negative"): "NEEDS_REVISION"}


def test_site_sides_read_the_neurons_from_the_right_matrix():
    w = {"W_enc": torch.arange(12.0).view(2, 6), "W_dec": torch.arange(30.0).view(6, 5)}
    weight, neuron = spd_splits.site_sides(w, "up")
    assert torch.equal(weight, w["W_enc"][:, 0::2].T) and torch.equal(neuron, w["W_dec"][0::2])
    weight, neuron = spd_splits.site_sides(w, "down")
    assert torch.equal(weight, w["W_dec"][0::2]) and torch.equal(neuron, w["W_enc"][:, 0::2].T)
    assert spd_splits.site_file(Path("r"), 3, "up", ".json") == Path("r/layer_3.up.json")
    assert spd_splits.site_file(Path("r"), 3, "down", ".json") == Path("r/layer_3.json")


def _site(run: Path, layer: int, site: str, d_mlp: int = 3, d_model: int = 2) -> None:
    """Write one site of a toy export: neuron 0 splits, neuron 1 keeps one copy."""
    ids = [0, 1, 4]
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])  # [alive, d_model]
    neuron = torch.zeros(3, d_mlp)
    neuron[0, 0], neuron[1, 0], neuron[2, 1] = 1.0, -1.0, 1.0  # copy 1 reads neuron 0 negated
    pair = lambda t, sign: torch.stack([t, -t if sign else t], 1).flatten(0, 1)  # noqa: E731
    n = 2 * len(ids)
    if site == "up":
        tensors = {"W_enc": pair(weight, True).T.contiguous(), "W_dec": pair(neuron, True)}
        d_in = d_model
    else:
        tensors = {"W_enc": pair(neuron, True).T.contiguous(), "W_dec": pair(weight, True)}
        d_in = d_mlp
    tensors |= {"b_enc": torch.zeros(n), "ci_in_w": torch.ones(d_in, 2), "ci_in_b": torch.zeros(2),
                "ci_out_w": torch.ones(2, n), "ci_out_b": torch.zeros(n)}  # fmt: skip
    save_file(tensors, str(spd_splits.site_file(run, layer, site, ".safetensors")))
    spd_splits.site_file(run, layer, site, ".json").write_text(json.dumps({"subcomponents": ids}))


def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    for layer in range(12):
        for site in spd_splits.SITES:
            _site(run, layer, site)
    return run


def test_latent_takes_the_sign_that_reads_the_parent_pole(tmp_path):
    run = _run(tmp_path)
    assert spd_splits.latent(run, 0, 0, "positive")["feature"] == 0
    assert spd_splits.latent(run, 0, 0, "negative")["feature"] == 1
    flipped = spd_splits.latent(run, 0, 1, "positive")  # copy 1 reads neuron 0 negated
    assert flipped == {"layer": 0, "feature": 3, "subcomponent": 1, "parent": 0, "pole": "positive"}
    assert spd_splits.latent(run, 0, 2, "positive")["parent"] == 1


def test_sample_draws_split_children_of_rejected_poles(tmp_path, monkeypatch):
    run = _run(tmp_path)
    rejected = {(4, 0, "positive"): "REJECTED", (5, 1, "positive"): "REJECTED"}
    monkeypatch.setattr(spd_splits, "latest_verdicts", lambda _wiki: rejected)
    out = tmp_path / "sample.json"
    args = ["sample", "--run", str(run), "--per-arm", "1", "--seed", "3", "--out", str(out)]
    result = CliRunner().invoke(spd_splits.cli, args)
    assert result.exit_code == 0, result.output
    record = json.loads(out.read_text())
    # Neuron 1 of layer 5 is rejected but has one copy, so it never splits.
    assert record["candidates"] == {"split_rejected": 1, "random": 36}
    split, random_unit = record["units"]
    assert split["arm"] == "split_rejected" and split["layer"] == 4 and split["parent"] == 0
    assert split["parent_standing"] == "REJECTED" and split["pole"] == "positive"
    assert random_unit["arm"] == "random" and record["preset"] == "gpt2-spd-split4"


def test_measure_writes_each_site_and_the_standing_table(tmp_path, monkeypatch):
    run = _run(tmp_path)
    x = {(layer, site): torch.ones(4, 2 if site == "up" else 3)
         for layer in range(12) for site in spd_splits.SITES}  # fmt: skip
    monkeypatch.setattr(spd_splits, "held_out_inputs", lambda _corpus: x)
    monkeypatch.setattr(
        spd_splits, "latest_verdicts", lambda _wiki: {(0, 0, "positive"): "VERIFIED"}
    )
    out, corpus = tmp_path / "splits.json", tmp_path / "corpus.jsonl"
    corpus.write_text("")
    args = ["measure", "--run", str(run), "--scan-corpus", str(corpus), "--out", str(out)]
    result = CliRunner().invoke(spd_splits.cli, args)
    assert result.exit_code == 0, result.output
    got = json.loads(out.read_text())
    assert got["tokens"] == 4 and got["split_below"] == spd_splits.SPLIT_BELOW
    site = got["sites"]["0.up"]
    assert (site["neurons"], site["alive"], site["neurons_alive"]) == (3, 3, 2)
    assert (site["two_or_more"], site["split"]) == (1, 1)
    assert site["coactivation"]["split_pairs"] == 1
    assert site["coactivation"]["split_jaccard_median"] == 1.0  # every gate is on every token
    assert got["standing"]["down"]["VERIFIED"]["split"] == 1
    assert got["standing"]["down"]["unstudied"]["n"] == 12 * 3 - 1


def _results():
    return pytest.importorskip("spd_input_results")


def test_split_rows_carry_each_site_and_standing():
    splits = {"copies": 4, "split_below": 0.5, "bins": [0, 1], "tokens": 9,
              "sites": {"3.up": {"split": 2, "coactivation": {"split_pairs": 2}}},
              "standing": {"down": {"REJECTED": {"n": 4, "split": 1}}}}  # fmt: skip
    settings, site, standing = _results().split_rows(splits)
    assert settings == {"kind": "split_settings", "copies": 4, "split_below": 0.5, "bins": [0, 1],
                        "tokens": 9}  # fmt: skip
    assert site == {"kind": "split_site", "site": "3.up", "layer": 3, "matrix": "up", "split": 2,
                    "jaccard_split_pairs": 2}  # fmt: skip
    assert standing == {"kind": "split_standing", "matrix": "down", "standing": "REJECTED",
                        "n": 4, "split": 1}  # fmt: skip


def test_compact_puts_each_key_and_item_on_its_own_line_to_its_depth():
    value = {"units": [{"a": 1}, {"b": [2, 3]}], "empty": {}, "n": 4}
    text = spd_splits.compact(value)
    assert json.loads(text) == value
    assert text.splitlines() == ["{", ' "units": [', '  {"a": 1},', '  {"b": [2, 3]}', " ],",
                                 ' "empty": {},', ' "n": 4', "}"]  # fmt: skip
    assert spd_splits.compact(value, depth=0) == json.dumps(value)


def test_sample_tops_up_with_needs_revision_and_parents(tmp_path, monkeypatch):
    run = _run(tmp_path)
    verdicts = {(4, 0, "positive"): "REJECTED", (4, 0, "negative"): "NEEDS_REVISION"}
    monkeypatch.setattr(spd_splits, "latest_verdicts", lambda _wiki: verdicts)
    out = tmp_path / "sample.json"
    args = [
        "sample",
        "--run",
        str(run),
        "--per-arm",
        "2",
        "--seed",
        "0",
        "--include-needs-revision",
        "--with-parents",
        "--out",
        str(out),
    ]
    result = CliRunner().invoke(spd_splits.cli, args)
    assert result.exit_code == 0, result.output
    record = json.loads(out.read_text())
    assert [u["arm"] for u in record["units"]] == [
        "split",
        "split",
        "parent",
        "parent",
        "random",
        "random",
    ]
    assert record["candidates"]["split_needs_revision"] == 1
