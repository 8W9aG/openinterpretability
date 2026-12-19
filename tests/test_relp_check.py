"""The comparison of scripts/relp_check.py (#3582)."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner

_SCRIPT = Path(__file__).parents[1] / "scripts" / "relp_check.py"
_SPEC = importlib.util.spec_from_file_location("relp_check", _SCRIPT)
rc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rc)


@pytest.fixture
def tiny_qwen():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(0)
    config = Qwen2Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(config).eval()


def _ids(seed: int, n: int = 6, length: int = 12) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(1, 16, (length,), generator=gen) for _ in range(n)]


def test_sample_poles_draws_one_pole_from_each_block_of_layers():
    rows = [{"layer": i % 8, "neuron_idx": i, "pole": "positive"} for i in range(40)]
    picked = rc.sample_poles(rows, 4, 4, seed=1)
    assert [r["layer"] for r in picked] == [4, 5, 6, 7]
    assert rc.sample_poles(rows, 4, 4, seed=1) == picked
    assert [r["layer"] for r in rc.sample_poles(rows[:6], 10, 4, seed=0)] == [4, 5]
    assert rc.sample_poles(rows[:4], 3, 4, seed=0) == []


def test_signed_keeps_the_positive_pole_and_negates_the_negative():
    act = torch.tensor([1.0, -2.0])
    assert rc.signed(act, "positive").tolist() == [1.0, -2.0]
    assert rc.signed(act, "negative").tolist() == [-1.0, 2.0]


def test_scores():
    assert rc.ranks([2.0, 2.0, 2.0]) == [1.0, 1.0, 1.0]
    assert rc.spearman([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == pytest.approx(-1.0)
    assert rc.spearman([1.0, 2.0, 3.0], [1.0, 1.0, 1.0]) == 0.0
    assert rc.sign_agreement([-1.0, -2.0], [-3.0, 4.0]) == 0.5
    low, high = rc.bootstrap_interval([0.0, 1.0], seed=0, n=1000)
    assert low == 0.0 and high == 1.0


def test_summarise_gives_means_and_the_relp_minus_gradient_difference():
    results = [
        {
            "gradient": {"spearman": 0.8, "sign_agreement": 1.0},
            "relp": {"spearman": 0.4, "sign_agreement": 0.5},
        },
        {
            "gradient": {"spearman": 0.6, "sign_agreement": 1.0},
            "relp": {"spearman": 0.6, "sign_agreement": 1.0},
        },
    ]
    out = rc.summarise(results, seed=0)
    assert out["poles"] == 2
    assert out["gradient_spearman"] == pytest.approx(0.7)
    assert out["relp_spearman"] == pytest.approx(0.5)
    assert out["diff_spearman"] == pytest.approx(-0.2)
    assert out["diff_sign_agreement"] == pytest.approx(-0.25)
    assert out["diff_spearman_ci95"] == (pytest.approx(-0.4), pytest.approx(0.0))


def test_find_pair_takes_the_strongest_peak_and_the_weakest_start(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    ids = _ids(0)
    clean, corrupted = rc.find_pair(runner, ids, 1, 5, "negative", min_len=4)
    assert clean.shape == corrupted.shape and clean.shape[1] >= 4
    acts = [rc.signed(runner.layer_activations(r[None], [1])[1][0, :, 5], "negative") for r in ids]
    best = max(float(a[3:].max()) for a in acts)
    peak = rc.signed(runner.layer_activations(clean, [1])[1][0, -1, 5], "negative")
    assert float(peak) == pytest.approx(best)
    starts = [r[: clean.shape[1]] for r in ids if not torch.equal(r[: clean.shape[1]], clean[0])]
    lows = [
        float(rc.signed(runner.layer_activations(s[None], [1])[1][0, -1, 5], "negative"))
        for s in starts
    ]
    low = rc.signed(runner.layer_activations(corrupted, [1])[1][0, -1, 5], "negative")
    assert float(low) == pytest.approx(min(lows))


def test_find_pair_gives_none_without_a_long_text_or_a_second_text(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    assert rc.find_pair(runner, _ids(0, length=3), 1, 5, "positive", min_len=4) is None
    assert rc.find_pair(runner, _ids(0, n=1), 1, 5, "positive", min_len=4) is None


def test_exact_changes_match_a_patched_run(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    clean, corrupted = _ids(1, n=2)
    clean, corrupted = clean[None], corrupted[None]
    changes = rc.exact_changes(runner, clean, corrupted, [(0, 3), (1, 7)], 2, 4, "positive")
    clean_acts = runner.layer_activations(clean, [0, 1])
    base = runner.layer_activations(corrupted, [2])[2][0, -1, 4]

    def patch(layer, n):
        def fn(act):
            act = act.clone()
            act[..., n] = clean_acts[layer][..., n]
            return act

        cache: dict = {}
        with runner.hooks({layer: fn, 2: lambda a: cache.__setitem__(2, a)}), torch.no_grad():
            runner.forward(runner.encode(corrupted))
        return float(cache[2][0, -1, 4] - base)

    assert changes == [pytest.approx(patch(0, 3), abs=1e-6), pytest.approx(patch(1, 7), abs=1e-6)]


def test_compare_pole_scores_both_methods_on_the_union_of_their_top_units(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    clean, corrupted = _ids(2, n=2)
    out = rc.compare_pole(runner, clean[None], corrupted[None], 2, 4, "negative", top=3)
    assert 3 <= len(out["units"]) <= 6
    assert all(layer in (0, 1) for layer, _ in out["units"])
    assert len(out["exact"]) == len(out["units"])
    for m in rc.METHODS:
        assert len(out[m]["estimates"]) == len(out["units"])
        assert out[m]["spearman"] == rc.spearman(out[m]["estimates"], out["exact"])
    assert out["gradient"]["estimates"] != out["relp"]["estimates"]
    assert not tiny_qwen.model.layers[2].mlp.down_proj._forward_pre_hooks


class _Tokenizer:
    pad_token = eos_token = "\0"

    def encode(self, text):
        return [1 + ord(c) % 15 for c in text]

    def decode(self, ids):
        return "".join(chr(96 + int(i)) for i in ids)


def test_main_writes_the_results(tiny_qwen, tmp_path, monkeypatch, capsys):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda _n: _Tokenizer())
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda _n, dtype: tiny_qwen
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        "".join(
            json.dumps({"text": t}) + "\n"
            for t in ["the cat sat on the mat", "a dog ran far away now", "xy"]
        )
    )
    poles = tmp_path / "poles.jsonl"
    rows = [
        {"slug": "m/L2/N4-positive", "layer": 2, "neuron_idx": 4, "pole": "positive"},
        {"slug": "m/L1/N3-negative", "layer": 1, "neuron_idx": 3, "pole": "negative"},
    ]
    poles.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n")
    out = tmp_path / "out.json"
    argv = [
        str(poles),
        "--corpus",
        str(corpus),
        "--n",
        "2",
        "--min-layer",
        "1",
        "--top",
        "2",
        "--min-len",
        "4",
        "--out",
        str(out),
    ]
    assert rc.main(argv) == 0
    head, *data = [json.loads(line) for line in out.read_text().splitlines()]
    assert head["summary"]["poles"] == 2
    assert head["args"]["corpus"] == "corpus.jsonl" and head["args"]["n"] == 2
    assert [p["slug"] for p in data] == ["m/L1/N3-negative", "m/L2/N4-positive"]
    assert all(p["clean"] and p["corrupted"] and p["exact"] for p in data)
    assert "m/L1/N3-negative: gradient rho=" in capsys.readouterr().out


def test_main_skips_a_pole_with_no_pair(tiny_qwen, tmp_path, monkeypatch, capsys):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda _n: _Tokenizer())
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda _n, dtype: tiny_qwen
    )
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "ab"}) + "\n")
    poles = tmp_path / "poles.jsonl"
    poles.write_text(
        json.dumps({"slug": "m/L2/N4-positive", "layer": 2, "neuron_idx": 4, "pole": "positive"})
        + "\n"
    )
    out = tmp_path / "o.json"
    argv = [str(poles), "--corpus", str(corpus), "--min-layer", "1", "--out", str(out)]
    assert rc.main(argv) == 1
    printed = capsys.readouterr().out
    assert "L2-N4-positive: no pair, skipped" in printed and "No pole had a pair" in printed
    assert not out.exists()
