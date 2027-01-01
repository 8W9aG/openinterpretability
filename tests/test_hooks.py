import pytest
import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import (
    NeuronHookRunner,
    activation_histogram,
    isolate_pole,
    pole_strength,
    replace_pole,
)
from tests.conftest import D_MLP, N_LAYERS, VOCAB

IDS = torch.tensor([[1, 5, 7, 2, 9]])


def test_resolves_llama_style_layout(toy_model):
    runner = NeuronHookRunner(toy_model)
    assert runner.layer_path == "model.layers"
    assert runner.down_proj_path == "mlp.down_proj"
    assert runner.n_layers == N_LAYERS
    assert runner.mlp_width(0) == D_MLP


def test_resolves_gpt2_layout(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2)
    assert runner.layer_path == "transformer.h"
    assert runner.down_proj_path == "mlp.c_proj"
    assert runner.mlp_width(1) == 4 * 32  # Conv1D weight is (in, out)
    assert runner.neuron_output_direction(1, 5).shape == (32,)


def test_unsupported_architecture_raises():
    with pytest.raises(ArchitectureNotSupportedError):
        NeuronHookRunner(torch.nn.Linear(2, 2))


def test_cache_captures_down_proj_input(toy_model):
    runner = NeuronHookRunner(toy_model)
    logits, cache = runner.run_with_cache(IDS, [0, 2])
    assert logits.shape == (1, 5, VOCAB)
    assert set(cache) == {0, 2}
    assert cache[0].shape == (1, 5, D_MLP)

    # The cached tensor is exactly act(up_proj(x)) at layer 0.
    mlp = toy_model.model.layers[0].mlp
    expected = mlp.act(mlp.up_proj(toy_model.embed(IDS)))
    torch.testing.assert_close(cache[0], expected)


def test_gpt2_cache_shape(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2)
    _, cache = runner.run_with_cache(IDS, [0, 1])
    assert cache[1].shape == (1, 5, 128)


@pytest.mark.parametrize("model", ["toy_model", "tiny_gpt2"])
def test_layer_activations_stop_before_later_layers_and_logits(model, request):
    """The same values as run_with_cache, without running the layers after the deepest."""
    net = request.getfixturevalue(model)
    runner = NeuronHookRunner(net)
    _, full = runner.run_with_cache(IDS, [0])
    head = net.get_output_embeddings()
    calls = []
    handle = head.register_forward_hook(lambda *_: calls.append(1))
    try:
        cache = runner.layer_activations(IDS, [0])
    finally:
        handle.remove()
    assert set(cache) == {0} and not calls  # the output head never ran
    assert torch.equal(cache[0], full[0])
    assert not any(m._forward_pre_hooks for m in net.modules())  # hooks removed


def test_hooks_are_removed(toy_model):
    runner = NeuronHookRunner(toy_model)
    baseline = runner.run_with_interventions(IDS)
    with runner.hooks({0: lambda a: torch.zeros_like(a)}):
        pass
    for layer in toy_model.model.layers:
        assert not layer.mlp.down_proj._forward_pre_hooks
    torch.testing.assert_close(runner.run_with_interventions(IDS), baseline)


def test_hooks_removed_after_exception(toy_model):
    runner = NeuronHookRunner(toy_model)

    def boom(_act):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        runner.run_with_interventions(IDS, {1: boom})
    assert not toy_model.model.layers[1].mlp.down_proj._forward_pre_hooks


def test_intervention_changes_output(toy_model):
    runner = NeuronHookRunner(toy_model)
    baseline = runner.run_with_interventions(IDS)
    ablated = runner.run_with_interventions(IDS, {1: lambda a: torch.zeros_like(a)})
    assert not torch.allclose(baseline, ablated)


def test_pole_isolation_partitions_activation():
    act = torch.tensor([-2.0, -0.5, 0.0, 0.3, 4.0])
    pos, neg = isolate_pole(act, "positive"), isolate_pole(act, "negative")
    torch.testing.assert_close(pos, torch.tensor([0.0, 0.0, 0.0, 0.3, 4.0]))
    torch.testing.assert_close(neg, torch.tensor([-2.0, -0.5, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(pos + neg, act)
    torch.testing.assert_close(
        pole_strength(act, "negative"), torch.tensor([2.0, 0.5, 0.0, 0.0, 0.0])
    )


def test_replace_pole_keeps_other_pole():
    target = torch.tensor([-1.0, 2.0, -3.0])
    source = torch.tensor([5.0, -4.0, 1.0])
    # Positive pole swapped: target's negative part kept, source's positive part injected.
    torch.testing.assert_close(
        replace_pole(target, source, "positive"), torch.tensor([4.0, 0.0, -2.0])
    )
    torch.testing.assert_close(
        replace_pole(target, source, "negative"), torch.tensor([0.0, -2.0, 0.0])
    )


def test_neuron_activations_pole_strength(toy_model):
    runner = NeuronHookRunner(toy_model)
    raw = runner.neuron_activations(IDS, 0, 3)
    pos = runner.neuron_activations(IDS, 0, 3, "positive")
    neg = runner.neuron_activations(IDS, 0, 3, "negative")
    assert raw.shape == (1, 5)
    assert (pos >= 0).all() and (neg >= 0).all()
    torch.testing.assert_close(pos - neg, raw)


def test_text_inputs_require_tokenizer(toy_model):
    with pytest.raises(ValueError, match="tokenizer"):
        NeuronHookRunner(toy_model).encode("hello")


def test_activation_histogram():
    hist = activation_histogram([0.0, 0.1, 0.2, 1.0], bins=4)
    assert sum(hist.counts) == 4
    assert len(hist.bin_edges) == 5
    assert activation_histogram([]).counts  # degenerate input still validates


def test_random_init_runner_draws_fresh_weights_from_its_seed(monkeypatch):
    """The same seed gives the same weights, another seed others; the config's revision is used."""
    from types import SimpleNamespace

    from transformers import AutoConfig, GPT2Config

    from openinterpretability.harness.runtime.random_init import random_init_runner

    asked = []

    def config(name, revision=None):
        asked.append((name, revision))
        config = GPT2Config(n_layer=2, n_embd=16, n_head=2, n_positions=16, vocab_size=50)
        config.dtype = torch.bfloat16  # as Qwen2.5's config says: the weights are float32 anyway
        return config

    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    tok = SimpleNamespace(pad_token="<pad>")
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # so that no dtype at all would give float64
    try:
        one, again, other = (random_init_runner("gpt2", tok, s, "cpu", "abc") for s in (0, 0, 1))
    finally:
        torch.set_default_dtype(default)
    assert asked == [("gpt2", "abc")] * 3
    weights = [r.mlp(0).c_fc.weight for r in (one, again, other)]
    assert torch.equal(weights[0], weights[1]) and not torch.equal(weights[0], weights[2])
    assert one.n_layers == 2 and not one.model.training and one.tokenizer is tok
    assert weights[0].dtype == torch.float32
    assert random_init_runner("gpt2", tok, 0, "meta").model.device.type == "meta"


def _tiny_gpt2(seed, tie=True):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    config = GPT2Config(
        n_layer=2, n_embd=16, n_head=2, n_positions=16, vocab_size=50, tie_word_embeddings=tie
    )
    return GPT2LMHeadModel(config)


def test_random_init_runner_keeps_the_trained_embedding_and_draws_the_blocks_fresh(monkeypatch):
    """Token and position tables, and the tied head, are the trained ones (#9025)."""
    from types import SimpleNamespace

    from transformers import AutoConfig

    from openinterpretability.harness.runtime.random_init import random_init_runner

    trained = _tiny_gpt2(5).to(torch.bfloat16)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda name, revision=None: trained.config)
    tok = SimpleNamespace(pad_token="<pad>")
    plain = random_init_runner("gpt2", tok, 0, "cpu").model
    kept = random_init_runner("gpt2", tok, 0, "cpu", embedding_from=trained).model
    for name in ("transformer.wte", "transformer.wpe"):
        want = trained.get_submodule(name).weight.float()
        assert torch.equal(kept.get_submodule(name).weight, want)
        assert not torch.equal(plain.get_submodule(name).weight, want)
    assert kept.lm_head.weight.data_ptr() == kept.transformer.wte.weight.data_ptr()
    assert kept.transformer.wte.weight.dtype == torch.float32
    block = "transformer.h.0.mlp.c_fc"
    assert torch.equal(kept.get_submodule(block).weight, plain.get_submodule(block).weight)
    assert not torch.equal(
        kept.get_submodule(block).weight, trained.get_submodule(block).weight.float()
    )


def test_keep_embedding_copies_an_untied_head_and_refuses_another_architecture():
    import pytest
    from torch import nn

    from openinterpretability.harness.runtime.random_init import keep_embedding

    trained, fresh = _tiny_gpt2(5, tie=False), _tiny_gpt2(6, tie=False)
    names = keep_embedding(fresh, trained)
    assert names == ["transformer.wte", "transformer.wpe", "lm_head"]
    assert torch.equal(fresh.lm_head.weight, trained.lm_head.weight)
    assert not torch.equal(fresh.lm_head.weight, fresh.transformer.wte.weight)
    with pytest.raises(ValueError, match="no module 'transformer.wte'"):
        keep_embedding(_tiny_gpt2(0), nn.Sequential(nn.Linear(2, 2)))
    wider = _tiny_gpt2(0)
    wider.transformer.wpe = nn.Embedding(8, 16)
    with pytest.raises(ValueError, match=r"transformer.wpe: shape \(16, 16\) is not \(8, 16\)"):
        keep_embedding(wider, _tiny_gpt2(1))


def test_forward_and_attention_patterns_disable_kv_cache_when_supported(
    tiny_gpt2, toy_runner, monkeypatch
):
    from tests.conftest import FakeTokenizer

    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    seen = []
    real_forward = tiny_gpt2.forward

    def spy_forward(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(tiny_gpt2, "forward", spy_forward)
    encoded = runner.encode("hello")
    runner.forward(encoded)
    assert seen[-1]["use_cache"] is False
    assert "use_cache" not in encoded  # caller mapping is not mutated

    # Explicit caller use_cache is preserved.
    runner.forward({**encoded, "use_cache": True})
    assert seen[-1]["use_cache"] is True

    # attention_patterns also disables KV caching.
    monkeypatch.setattr(tiny_gpt2.config, "_attn_implementation", "eager")
    runner.attention_patterns("hello", layer=0)
    assert seen[-1]["use_cache"] is False
    assert seen[-1]["output_attentions"] is True

    # Models without config.use_cache do not receive use_cache.
    toy_seen = []
    real_toy = toy_runner.model.forward

    def spy_toy(*args, **kwargs):
        toy_seen.append(dict(kwargs))
        return real_toy(*args, **kwargs)

    monkeypatch.setattr(toy_runner.model, "forward", spy_toy)
    toy_runner.forward(toy_runner.encode("hello"))
    assert "use_cache" not in toy_seen[-1]
    assert toy_runner._forward_kwargs({"input_ids": 1}) == {"input_ids": 1}
