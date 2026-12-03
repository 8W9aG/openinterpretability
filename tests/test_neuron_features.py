"""The helpers of scripts/neuron_features.py and scripts/pole_features.py (#3608, #3218)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import neuron_features as nf  # noqa: E402
import pole_features as pf  # noqa: E402

from openinterpretability.harness.dictionaries import Dictionary, DictionarySpec  # noqa: E402
from openinterpretability.harness.hooks import NeuronHookRunner  # noqa: E402
from tests.conftest import VOCAB, FakeTokenizer  # noqa: E402

D, WIDTH, LATENTS = 32, 48, 6
NAME = "qwen2.5-0.5b-transcoders"  # its preset is swapped for the tiny one below


@pytest.fixture
def runner():
    """A tiny random Qwen2 (gated MLP, RMSNorm) behind a hook runner."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(hidden_size=D, intermediate_size=WIDTH, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, vocab_size=VOCAB,
                         max_position_embeddings=64)  # fmt: skip
    return NeuronHookRunner(Qwen2ForCausalLM(config).eval(), FakeTokenizer())


def dictionary(runner, layer: int = 1) -> Dictionary:
    """A random dictionary whose latent 0 is neuron 0's positive pole, read by its gate."""
    g = torch.Generator().manual_seed(1)
    w_enc = torch.randn(D, LATENTS, generator=g)
    w_dec = torch.randn(LATENTS, D, generator=g)
    mlp = runner.layers[layer].mlp
    w_enc[:, 0] = mlp.gate_proj.weight[0].detach()
    w_dec[0] = mlp.down_proj.weight[:, 0].detach()
    return Dictionary(w_enc=w_enc, b_enc=torch.zeros(LATENTS), w_dec=w_dec,
                      b_dec=torch.zeros(D), threshold=None, activation="relu",
                      subtract_decoder_bias=False)  # fmt: skip


SPEC = DictionarySpec(model_name="tiny/qwen2", kind="transcoder", repo="r", revision="v",
                      path="layer_{layer}", layers=(0, 1), input_site="mlp_in")  # fmt: skip


@pytest.fixture
def preset(monkeypatch, runner):
    """The Qwen preset made tiny: :func:`dictionary` for its weights, ``runner`` for its model."""
    monkeypatch.setitem(nf.DICTIONARIES, NAME, SPEC)
    monkeypatch.setattr(nf, "load_spec", lambda _s, layer, _d: dictionary(runner, layer))
    monkeypatch.setattr(pf, "load_spec", lambda _s, layer, _d: dictionary(runner, layer))
    monkeypatch.setattr(nf, "load_runner", lambda _name: runner)
    monkeypatch.setattr(pf, "load_runner", lambda _name: runner)
    return runner


# scripts/neuron_features.py


def test_pole_reads_orients_each_channel_and_takes_the_best():
    cos = {"gate": torch.tensor([0.5, -0.9]), "up": torch.tensor([-0.8, 0.2])}
    # gate counts + for both poles; up counts with the pole's sign.
    assert nf.pole_reads(cos, "positive").tolist() == pytest.approx([0.5, 0.2])
    assert nf.pole_reads(cos, "negative").tolist() == pytest.approx([0.8, -0.2])


def test_scores_finds_a_gated_neuron_feature_and_its_pole():
    n_in = {"gate": torch.eye(3), "up": torch.eye(3)}
    n_out = torch.eye(3)
    reads = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    writes = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    best, neuron, pole, unsigned = nf.scores(reads, writes, n_in, n_out)
    assert best.tolist() == pytest.approx([1.0, 1.0])
    assert neuron.tolist() == [1, 2]
    # The second latent reads −up and writes −down: neuron 2's negative pole.
    assert [nf.POLES[p] for p in pole.tolist()] == ["positive", "negative"]
    assert unsigned.tolist() == pytest.approx([1.0, 1.0])


def test_scores_keeps_gpt2s_single_channel_reading():
    n_in, n_out = {"in": torch.eye(2)}, torch.eye(2)
    best, _, pole, _ = nf.scores(torch.tensor([[-1.0, 0.0]]), torch.tensor([[-1.0, 0.0]]),
                                 n_in, n_out)  # fmt: skip
    assert best.tolist() == pytest.approx([1.0])
    assert nf.POLES[int(pole)] == "negative"


@pytest.mark.parametrize("centre", [True, False])
def test_chance_is_low_for_random_pairs(centre):
    n_in = {"in": nf._unit(torch.randn(WIDTH, D, generator=torch.Generator().manual_seed(0)))}
    n_out = nf._unit(torch.randn(WIDTH, D, generator=torch.Generator().manual_seed(1)))
    assert 0 < nf.chance(n_in, n_out, centre, 0) < 0.6


def test_shares_counts_at_or_above_each_threshold():
    assert nf.shares(torch.tensor([0.6, 0.7, 0.95, 0.1])) == {
        "share_0.6": 0.75, "share_0.7": 0.5, "share_0.9": 0.25}  # fmt: skip


def test_audited_latents_only_for_the_gpt2_preset():
    assert nf.audited_latents("qwen2.5-0.5b-transcoders") == []
    audited = nf.audited_latents(nf.DICTIONARY)
    assert len(audited) == 40
    assert all(a["arm"] == "latent" and a["outcome"] == "live" for a in audited)


def test_layer_scores_reports_each_channel_of_a_gated_mlp(preset):
    best, neuron, pole, _, chance_99, by_channel = nf.layer_scores(preset, 1, NAME)
    assert float(best[0]) == pytest.approx(1.0, abs=1e-5)
    assert (int(neuron[0]), nf.POLES[int(pole[0])]) == (0, "positive")
    assert 0 < chance_99 < 0.6
    assert set(by_channel) == {"gate_share_0.7", "up_share_0.7"}
    assert by_channel["gate_share_0.7"] >= 1 / LATENTS


def test_main_writes_a_row_for_each_layer(preset, tmp_path):
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(nf.main, ["--out", str(out), "--dictionary", NAME])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["layer"] for r in rows] == [0, 1]
    assert all(r["kind"] == "layer" and r["latents"] == LATENTS for r in rows)


def test_main_scores_the_audited_latents(preset, tmp_path, monkeypatch):
    audit = {"arm": "latent", "outcome": "live", "unit": "L1/F0", "verdict": "VERIFIED"}
    monkeypatch.setattr(nf, "audited_latents", lambda _name: [audit])
    out = tmp_path / "rows.jsonl"
    assert CliRunner().invoke(nf.main, ["--out", str(out), "--dictionary", NAME]).exit_code == 0
    latent = [json.loads(line) for line in out.read_text().splitlines()][-1]
    assert latent["kind"] == "latent" and latent["unit"] == "L1/F0"
    assert (latent["neuron"], latent["pole"]) == (0, "positive")
    assert latent["score"] == pytest.approx(1.0, abs=1e-4)


# scripts/pole_features.py


def test_toward_pole_scores_every_latent_toward_one_pole():
    n_in, n_out = {"gate": torch.eye(2), "up": torch.eye(2)}, torch.eye(2)
    reads = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    writes = torch.tensor([[-1.0, 0.0], [0.0, 1.0]])
    # Latent 0 reads neuron 0's gate (+ for both poles) and writes −down: its negative pole.
    assert pf.toward_pole(reads, writes, n_in, n_out, 0, "negative").tolist() == [1.0, 0.0]
    assert pf.toward_pole(reads, writes, n_in, n_out, 0, "positive").tolist() == [-1.0, 0.0]


def test_probe_agreement_scores_negatives_and_positives_apart():
    fit = pf.probe_agreement([0.1, 0.9, 0.8, 0.2], [False, False, True, True], 0.5)
    assert fit == {"specificity": 0.5, "sensitivity": 0.5, "balanced_accuracy": 0.5}


def test_probe_agreement_without_one_kind_gives_none():
    fit = pf.probe_agreement([0.9], [True], 0.5)
    assert fit == {"specificity": None, "sensitivity": 1.0, "balanced_accuracy": None}
    assert pf.probe_agreement([0.1], [False], 0.5)["sensitivity"] is None


def test_pole_fit_reads_activity_from_whether_each_probe_passed():
    # A passed hard negative was quiet; a failed holdout was quiet too.
    fit = pf.pole_fit([False, False, True, True], [True, False, True, False])
    assert fit == {"specificity": 0.5, "sensitivity": 0.5, "balanced_accuracy": 0.5}


POLICY = SimpleNamespace(min_specificity=0.8, min_sensitivity=0.6, activation_threshold=0.25)


@pytest.mark.parametrize(("spec", "sens", "ok"), [
    (0.8, 0.6, True), (0.79, 1.0, False), (1.0, 0.59, False), (None, 1.0, False),
    (1.0, None, False)])  # fmt: skip
def test_passes_needs_both_gates(spec, sens, ok):
    assert pf.passes({"specificity": spec, "sensitivity": sens}, POLICY) is ok


def test_pearson_and_a_constant_series():
    x = torch.tensor([1.0, 2.0, 3.0])
    assert pf.pearson(x, 2 * x) == pytest.approx(1.0)
    assert pf.pearson(x, -x) == pytest.approx(-1.0)
    assert pf.pearson(x, torch.ones(3)) is None


def test_body_drops_the_unembedding(runner):
    assert pf.body(runner) is runner.model.model
    assert pf.body(SimpleNamespace(model=torch.nn.Identity())) is not None


def test_capture_keeps_the_mlp_input_and_hidden_then_lets_go(runner):
    capture = pf.Capture(runner, [1])
    with torch.no_grad():
        pf.body(runner)(**runner.encode("abcd"))
    assert capture.x[1].shape == (1, 4, D)
    assert capture.h[1].shape == (1, 4, WIDTH)
    capture.remove()
    capture.x.clear()
    with torch.no_grad():
        pf.body(runner)(**runner.encode("abcd"))
    assert capture.x == {}


def test_probes_keeps_hard_negatives_and_holdouts():
    results = [SimpleNamespace(kind=k, prompt=k, expected_active=e, passed=p) for k, e, p in (
        ("hard_negative", False, True), ("positive_holdout", True, False),
        ("counterfactual", None, True))]  # fmt: skip
    record = SimpleNamespace(verdict=SimpleNamespace(adversarial_test_results=results))
    assert pf.probes(record) == (["hard_negative", "positive_holdout"], [False, True],
                                 [True, False])  # fmt: skip


def test_probe_peaks_leave_out_the_first_token(runner):
    d = dictionary(runner)
    peaks = pf.probe_peaks(runner, d, 1, 0, ["abcdef", "a"])
    capture = pf.Capture(runner, [1])
    with torch.no_grad():
        pf.body(runner)(**runner.encode("abcdef"))
    capture.remove()
    assert peaks[0] == pytest.approx(float(d.feature(capture.x[1][0, 1:], 0).max()))
    assert peaks[1] == 0.0  # one token: nothing left to measure


def test_scan_gives_each_latents_max_and_its_correlation(runner):
    d = dictionary(runner)
    wanted = {1: {"dictionary": d, "latents": [0, 3], "neurons": [0],
                  "pairs": [(0, 0, "positive")]}}  # fmt: skip
    texts = ["abcdefghijklmnop" * 3, "the quick brown fox"]
    out = pf.scan(runner, texts, wanted)[1]
    assert set(out["max"]) == {0, 3}
    assert out["max"][0] > 0
    corr = out["corr"][(0, 0, "positive")]
    assert corr is None or -1.0 <= corr <= 1.0


def test_main_tests_each_verified_poles_neuron_feature(preset, tmp_path, monkeypatch):
    results = [SimpleNamespace(kind="hard_negative", prompt="zzzz", expected_active=False,
                               passed=True),
               SimpleNamespace(kind="positive_holdout", prompt="abcabc", expected_active=True,
                               passed=True)]  # fmt: skip
    record = SimpleNamespace(verdict=SimpleNamespace(adversarial_test_results=results,
                                                     policy=POLICY))  # fmt: skip
    standing = SimpleNamespace(verified=True, lead=SimpleNamespace(record=record))
    other = SimpleNamespace(verified=False)
    monkeypatch.setattr(pf, "studied", lambda _m: {(1, 0, "positive"): standing,
                                                   (1, 5, "negative"): other})  # fmt: skip
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n"
                              for t in ("abcdefgh" * 4, "hello world")))  # fmt: skip
    out = tmp_path / "rows.jsonl"
    result = CliRunner().invoke(pf.main, ["--corpus", str(corpus), "--out", str(out),
                                          "--dictionary", NAME])  # fmt: skip
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    layers = [r for r in rows if r["kind"] == "layer"]
    assert [r["verified_poles"] for r in layers] == [0, 1]
    assert layers[1]["on_studied_poles"] >= 1  # latent 0 is the studied pole L1/N0+
    (pole,) = [r for r in rows if r["kind"] == "pole"]
    assert pole["unit"] == "L1/N0-positive" and pole["probes"] == 2
    assert pole["pole_fit"]["balanced_accuracy"] == 1.0
    latent = next(x for x in pole["latents"] if x["latent"]["index"] == 0)
    assert latent["score"] == pytest.approx(1.0, abs=1e-4)
    assert set(latent["latent"]) == {"index", "scan_max", "fit", "agrees"}
    assert latent["control"]["index"] in range(LATENTS)


def test_layer_scores_has_no_channel_shares_for_gpt2(monkeypatch, tiny_gpt2):
    gpt2 = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    g = torch.Generator().manual_seed(2)
    d = Dictionary(w_enc=torch.randn(D, LATENTS, generator=g), b_enc=torch.zeros(LATENTS),
                   w_dec=torch.randn(LATENTS, D, generator=g), b_dec=torch.zeros(D),
                   threshold=None, activation="relu", subtract_decoder_bias=False)  # fmt: skip
    monkeypatch.setitem(nf.DICTIONARIES, nf.DICTIONARY, SPEC)
    monkeypatch.setattr(nf, "load_spec", lambda _s, _layer, _d: d)
    best, _, _, _, chance_99, by_channel = nf.layer_scores(gpt2, 1)
    assert len(best) == LATENTS and by_channel == {}
    assert 0 < chance_99 < 0.6  # LayerNorm: the random reads are centred
