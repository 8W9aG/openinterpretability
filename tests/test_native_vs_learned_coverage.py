"""How much of each GPT-2 MLP layer the native-vs-learned units explain (issue #3769, part 2)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.harness.dictionaries import Dictionary


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


cov = _load("native_vs_learned_coverage")
nvl = _load("native_vs_learned")

N, D, K = 6, 4, 5  # neurons, model width, latents


def _row(arm, unit, verdict="VERIFIED"):
    return {"arm": arm, "unit": unit, "verdict_after": verdict}


def test_a_pole_row_parses_to_its_layer_and_neuron():
    unit = cov.parse_unit(_row("positive_pole", "L3/N47+", "NEEDS_REVISION"))
    assert (unit.arm, unit.layer, unit.idx, unit.verified) == ("positive_pole", 3, 47, False)


@pytest.mark.parametrize(
    "row",
    [
        _row("latent", "L3/N47+"),
        _row("positive_pole", "L6/F502"),
        _row("positive_pole", "L3/N47-"),
        _row("latent", "F502"),
    ],  # fmt: skip
)
def test_a_unit_that_does_not_match_its_arm_is_refused(row):
    with pytest.raises(ValueError, match="is not a unit of arm"):
        cov.parse_unit(row)


def _fit(h, y):
    fit = cov.Fit()
    half = y.shape[0] // 2
    fit.update(h[:half], y[:half])
    fit.update(h[half:], y[half:])
    return fit


def test_the_whole_output_has_share_and_fve_1_after_centring():
    y = torch.randn(40, D)
    stats = _fit(y + 3.0, y).stats()  # a constant offset is centred away
    assert stats["share"] == pytest.approx(1.0) and stats["fve"] == pytest.approx(1.0)
    assert _fit(y, y).tokens == 40


def test_no_write_explains_nothing_and_a_doubled_write_overshoots():
    y = torch.randn(40, D)
    assert _fit(torch.zeros_like(y), y).stats() == {"share": 0.0, "fve": 0.0}
    doubled = _fit(2 * y, y).stats()
    assert doubled["share"] == pytest.approx(2.0) and doubled["fve"] == pytest.approx(0.0, abs=1e-7)


def test_shares_add_up_over_a_split_write():
    y, part = torch.randn(40, D), torch.randn(40, D)
    whole = _fit(y, y).stats()["share"]
    split = _fit(part, y).stats()["share"] + _fit(y - part, y).stats()["share"]
    assert split == pytest.approx(whole)


class Conv1D(torch.nn.Module):
    """GPT-2's projection: its weight is ``[in, out]`` and it has no ``in_features``."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)


class FakeRunner:
    device = torch.device("cpu")

    def __init__(self, proj):
        self.proj = proj
        self.tokenizer = lambda text: {"input_ids": [ord(c) for c in text]}

    def down_proj(self, layer):
        return self.proj

    def mlp_width(self, layer):
        return N

    def layer_activations(self, ids, layers):
        g = torch.Generator().manual_seed(int(ids.sum()))
        return {layers[0]: torch.randn(*ids.shape, N, generator=g)}


def test_write_matrix_reads_a_linear_and_a_conv1d_as_neurons_by_width():
    w = torch.randn(N, D)
    linear = torch.nn.Linear(N, D, bias=False)
    linear.weight.data = w.T.clone()
    assert torch.equal(cov.write_matrix(FakeRunner(linear), 0), w)
    assert torch.equal(cov.write_matrix(FakeRunner(Conv1D(w.clone())), 0), w)


def test_windows_are_whole_and_do_not_overlap():
    runner = FakeRunner(None)
    assert cov.windows(runner, ["abcdefg", "xy"], 3) == [[97, 98, 99], [100, 101, 102]]


def test_each_arm_has_a_verified_set_and_an_audited_set():
    units = [cov.Unit("latent", "L1/F2", 1, 2, True), cov.Unit("latent", "L1/F3", 1, 3, False),
             cov.Unit("positive_pole", "L1/N4+", 1, 4, False)]  # fmt: skip
    sets = cov.layer_sets(units)
    assert [u.name for u in sets["latent:verified"]] == ["L1/F2"]
    assert [u.name for u in sets["latent:audited"]] == ["L1/F2", "L1/F3"]
    assert sets["positive_pole:verified"] == []
    assert [u.name for u in sets["L1/N4+"]] == ["L1/N4+"]


def test_a_set_writes_each_units_activation_times_its_vector():
    poles, latents = torch.rand(3, N), torch.rand(3, K)
    w_out, w_dec = torch.randn(N, D), torch.randn(K, D)
    members = [
        cov.Unit("positive_pole", "L0/N1+", 0, 1, True),
        cov.Unit("latent", "L0/F2", 0, 2, True),
    ]
    expected = poles[:, 1:2] * w_out[1] + latents[:, 2:3] * w_dec[2]
    assert torch.allclose(cov.set_write(members, poles, latents, w_out, w_dec), expected)
    assert torch.equal(cov.set_write([], poles, latents, w_out, w_dec), torch.zeros(3, D))


def _dictionary():
    g = torch.Generator().manual_seed(0)
    return Dictionary(w_enc=torch.randn(D, K, generator=g), b_enc=torch.zeros(K),
                      w_dec=torch.randn(K, D, generator=g), b_dec=torch.zeros(D),
                      threshold=None, activation="relu", subtract_decoder_bias=False)  # fmt: skip


@pytest.fixture
def model(monkeypatch):
    """A runner whose MLP output is its neurons' writes plus a bias, as in GPT-2."""
    import openinterpretability.harness.sites as sites

    w = torch.randn(N, D)
    runner = FakeRunner(Conv1D(w))
    seen = {}

    def fake_io(r, ids, layer, site):
        seen["site"] = site
        hidden = r.layer_activations(ids, [layer])[layer]
        return torch.randn(*ids.shape, D), hidden @ w + 0.5

    monkeypatch.setattr(sites, "dictionary_io", fake_io)
    return runner, seen


def test_measure_layer_checks_out_on_a_model_whose_output_is_its_neurons(model):
    runner, seen = model
    units = [
        cov.Unit("positive_pole", "L0/N1+", 0, 1, True),
        cov.Unit("latent", "L0/F2", 0, 2, False),
    ]
    batches = [torch.arange(12).reshape(3, 4), torch.arange(12, 20).reshape(2, 4)]
    measured = cov.measure_layer(runner, _dictionary(), 0, units, batches, "mlp_in_normalized")
    assert seen["site"] == "mlp_in_normalized"
    assert measured["neurons:whole"]["share"] == pytest.approx(1.0)
    assert measured["neurons:whole"]["fve"] == pytest.approx(1.0)
    assert measured["L0/N1+"]["tokens"] == 5 * 3  # each window's first token is left out
    assert measured["positive_pole:verified"]["share"] == measured["L0/N1+"]["share"]
    assert measured["latent:verified"] == {"share": 0.0, "fve": 0.0, "tokens": 15}
    assert set(measured) >= {"neurons:positive", "latents:all", "latent:audited"}


def test_layer_rows_give_each_unit_each_arm_and_the_check():
    units = [
        cov.Unit("latent", "L2/F1", 2, 1, True),
        cov.Unit("positive_pole", "L2/N3+", 2, 3, False),
    ]
    stat = {"share": 0.25, "fve": 0.125, "tokens": 9}
    names = [
        "L2/F1", "L2/N3+", "latent:verified", "latent:audited", "positive_pole:verified",
        "positive_pole:audited", "neurons:positive", "neurons:whole", "latents:all",
    ]  # fmt: skip
    rows = cov.layer_rows(2, units, dict.fromkeys(names, stat), {"latent": K, "positive_pole": N})
    assert [r["kind"] for r in rows] == ["unit", "unit", "layer", "layer", "check"]
    assert rows[0] == {"kind": "unit", "arm": "latent", "unit": "L2/F1", "layer": 2,
                       "verified": True, "share": 0.25}  # fmt: skip
    latent, pole = rows[2], rows[3]
    assert (latent["audited"], latent["verified"], latent["width"]) == (1, 1, K)
    assert (pole["arm"], pole["verified"], pole["width"], pole["tokens"]) == (
        "positive_pole",
        0,
        N,
        9,
    )
    assert rows[4] == {
        "kind": "check",
        "layer": 2,
        "neurons_whole_share": 0.25,
        "latents_fve": 0.125,
    }


def test_main_measures_each_audited_layer_on_the_documents_after_the_scan(
    model, tmp_path, monkeypatch
):
    import openinterpretability.cli as cli
    import openinterpretability.harness.dictionaries as dictionaries

    runner, _ = model
    rows = tmp_path / "reevaluated.jsonl"
    rows.write_text("".join(json.dumps(r) + "\n" for r in [
        _row("latent", "L1/F2"), _row("positive_pole", "L1/N3+", "NEEDS_REVISION"),
        _row("positive_pole", "L4/N0+")]))  # fmt: skip
    corpus = tmp_path / "pile.jsonl"
    corpus.write_text(
        "".join(json.dumps({"text": t}) + "\n" for t in ["scanned", "abcdefgh", "ijkl"])
    )
    monkeypatch.setattr(cov, "SCANNED_DOCUMENTS", 1)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: runner)
    monkeypatch.setattr(dictionaries, "load_spec", lambda spec, layer, device: _dictionary())
    out = tmp_path / "out.jsonl"
    args = ["--corpus", str(corpus), "--out", str(out), "--rows", str(rows),
            "--window-tokens", "4", "--batch", "2"]  # fmt: skip
    result = CliRunner().invoke(cov.main, args)
    assert result.exit_code == 0, result.output
    written = [json.loads(line) for line in out.read_text().splitlines()]
    meta = written[0]
    assert meta["kind"] == "meta" and meta["documents"] == [2, 3] and meta["windows"] == 3
    assert sorted({r["layer"] for r in written[1:]}) == [1, 4]
    assert [r["unit"] for r in written if r["kind"] == "unit"] == ["L1/F2", "L1/N3+", "L4/N0+"]
    assert all(
        r["neurons_whole_share"] == pytest.approx(1.0) for r in written if r["kind"] == "check"
    )


def test_main_goes_in_parts_and_skips_the_layers_it_has(model, tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.dictionaries as dictionaries

    runner, _ = model
    rows = tmp_path / "reevaluated.jsonl"
    rows.write_text("".join(json.dumps(_row("latent", u)) + "\n" for u in ["L1/F2", "L4/F0"]))
    corpus = tmp_path / "pile.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["scanned", "abcdefgh"]))
    monkeypatch.setattr(cov, "SCANNED_DOCUMENTS", 1)
    monkeypatch.setattr(cli, "_load_runner", lambda *a: runner)
    measured = []

    def load(spec, layer, device):
        measured.append(layer)
        return _dictionary()

    monkeypatch.setattr(dictionaries, "load_spec", load)
    out = tmp_path / "out.jsonl"
    args = ["--corpus", str(corpus), "--out", str(out), "--rows", str(rows),
            "--window-tokens", "4"]  # fmt: skip
    assert CliRunner().invoke(cov.main, [*args, "--layers", "1,7"]).exit_code == 0
    assert measured == [1]  # layer 7 holds no audited unit
    assert CliRunner().invoke(cov.main, args).exit_code == 0
    assert measured == [1, 4]  # layer 1 is not measured again
    written = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["kind"] for r in written].count("meta") == 1
    assert [r["layer"] for r in written if r["kind"] == "check"] == [1, 4]
    result = CliRunner().invoke(cov.main, [*args[:-1], "2"])
    assert result.exit_code == 2 and "was measured with other settings" in result.output
    assert measured == [1, 4]


def test_main_refuses_a_corpus_with_no_held_out_document(tmp_path, monkeypatch):
    rows = tmp_path / "reevaluated.jsonl"
    rows.write_text(json.dumps(_row("latent", "L1/F2")) + "\n")
    corpus = tmp_path / "pile.jsonl"
    corpus.write_text(json.dumps({"text": "scanned"}) + "\n")
    monkeypatch.setattr(cov, "SCANNED_DOCUMENTS", 1)
    args = ["--corpus", str(corpus), "--out", str(tmp_path / "o"), "--rows", str(rows)]
    result = CliRunner().invoke(cov.main, args)
    assert result.exit_code == 2 and "no document after the first 1" in result.output


def test_a_draw_log_gives_its_live_units_with_the_verdict_of_their_one_review():
    rows = [
        {"arm": "latent", "unit": "L1/F2", "outcome": "live", "verdict": "VERIFIED"},
        {"arm": "latent", "unit": "L1/F3", "outcome": "dead"},
        {"arm": "positive_pole", "unit": "L4/N0+", "outcome": "live", "verdict": "REJECTED"},
    ]
    units = cov.audited_units(rows)
    assert [(u.name, u.verified) for u in units] == [("L1/F2", True), ("L4/N0+", False)]


def test_the_verdict_after_a_reevaluation_wins_over_the_first_one():
    row = _row("latent", "L1/F2", "NEEDS_REVISION") | {"verdict": "VERIFIED"}
    assert cov.parse_unit(row).verified is False


def test_main_measures_the_model_of_the_dictionary_it_is_given(model, tmp_path, monkeypatch):
    import openinterpretability.cli as cli
    import openinterpretability.harness.dictionaries as dictionaries

    runner, _ = model
    rows = tmp_path / "draws.jsonl"
    row = {"arm": "latent", "unit": "L1/F2", "outcome": "live", "verdict": "VERIFIED"}
    rows.write_text(json.dumps(row) + "\n")
    corpus = tmp_path / "pile.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["scanned", "abcdefgh"]))
    monkeypatch.setattr(cov, "SCANNED_DOCUMENTS", 1)
    loaded = []
    monkeypatch.setattr(cli, "_load_runner", lambda name, *a: loaded.append(name) or runner)
    monkeypatch.setattr(dictionaries, "load_spec",
                        lambda spec, *a: loaded.append(spec.repo) or _dictionary())  # fmt: skip
    out = tmp_path / "out.jsonl"
    args = ["--corpus", str(corpus), "--out", str(out), "--rows", str(rows),
            "--dictionary", "qwen2.5-0.5b-transcoders", "--window-tokens", "4"]  # fmt: skip
    result = CliRunner().invoke(cov.main, args)
    assert result.exit_code == 0, result.output
    assert loaded == ["Qwen/Qwen2.5-0.5B", "sackfield/qwen2.5-0.5b-transcoders"]
    meta = json.loads(out.read_text().splitlines()[0])
    assert meta["model"] == "Qwen/Qwen2.5-0.5B"
    assert meta["dictionary"] == "qwen2.5-0.5b-transcoders"


def _layer(arm, layer, **values):
    return {"kind": "layer", "arm": arm, "layer": layer, "share_verified": 0.0, "fve_verified": 0.0,
            "share_audited": 0.0, "basis_share": 0.5, "width": 10, **values}  # fmt: skip


def test_coverage_averages_layer_shares_over_every_layer_of_the_model():
    rows = [
        {"kind": "meta"},
        {"kind": "unit", "arm": "latent", "verified": True, "share": 0.1},
        {"kind": "unit", "arm": "latent", "verified": True, "share": 0.3},
        {"kind": "unit", "arm": "latent", "verified": False, "share": 0.5},
        {"kind": "unit", "arm": "positive_pole", "verified": False, "share": 0.2},
        _layer("latent", 0, share_verified=0.4, fve_verified=0.2, share_audited=0.9),
        _layer("latent", 1, basis_share=1.0, width=20),
        _layer("positive_pole", 0, share_audited=0.2),
        {"kind": "check"},
    ]
    latent, pole = nvl.coverage(rows, layers=4)
    assert (latent["arm"], latent["audited"], latent["verified"]) == ("latent", 3, 2)
    assert latent["model_share_verified"] == 0.1 and latent["model_fve_verified"] == 0.05
    assert latent["model_share_audited"] == 0.225
    assert latent["median_unit_share_verified"] == pytest.approx(0.2)
    assert latent["random_unit_share"] == 0.05
    assert pole["verified"] == 0 and pole["median_unit_share_verified"] is None
    assert pole["model_share_audited"] == 0.05
