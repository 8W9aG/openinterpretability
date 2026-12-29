"""The weight-only write directions of a model that normalises each sublayer's output (#16172)."""

import pytest
import torch
from torch import nn

from openinterpretability import embedding_space, sweep
from openinterpretability.core.identifiers import HeadIdentifier, NeuronIdentifier
from openinterpretability.harness import jlens, wiring
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.layout.write_directions import _gain_and_bias
from openinterpretability.harness.lookahead import output_token_projection
from openinterpretability.harness.ov_lens import ov_circuit
from openinterpretability.harness.patchscope import write_direction
from openinterpretability.harness.units import HeadUnit, NeuronUnit
from openinterpretability.harness.wiring_activations import _head_strength
from openinterpretability.harness.wiring_helpers import _head_outputs, _mlp_outputs
from tests.test_memory import _runner

IDS = torch.arange(1, 9)[None]
WIDTH, HEADS = 16, 2


@pytest.fixture
def olmo2():
    """A tiny OLMo 2 whose post-sublayer gains differ by channel, layer and sublayer."""
    from transformers import Olmo2Config, Olmo2ForCausalLM

    torch.manual_seed(0)
    config = Olmo2Config(
        vocab_size=32,
        hidden_size=WIDTH,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=HEADS,
        num_key_value_heads=HEADS,
    )
    runner = NeuronHookRunner(Olmo2ForCausalLM(config).eval())
    with torch.no_grad():
        for block in runner.layers:
            block.post_attention_layernorm.weight.uniform_(0.2, 3)
            block.post_feedforward_layernorm.weight.uniform_(0.2, 3)
    return runner


def _sublayer(runner, norm, proj):
    """The input of ``proj``, and what ``norm`` adds to the residual stream without its scale."""
    seen = {}
    handles = [
        proj.register_forward_pre_hook(lambda _m, args: seen.update(inner=args[0][0])),
        norm.register_forward_hook(lambda _m, args, out: seen.update(raw=args[0][0], out=out[0])),
    ]
    with torch.no_grad():
        runner.model(IDS)
    for handle in handles:
        handle.remove()
    rms = seen["raw"].pow(2).mean(-1, keepdim=True).add(norm.variance_epsilon).sqrt()
    return seen["inner"], seen["out"] * rms


def test_neuron_writes_add_up_to_what_the_block_adds(olmo2):
    block = olmo2.layers[1]
    acts, added = _sublayer(olmo2, block.post_feedforward_layernorm, block.mlp.down_proj)
    writes = torch.stack([olmo2.neuron_write_direction(1, i) for i in range(24)])
    torch.testing.assert_close(acts @ writes, added, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(_mlp_outputs(olmo2, 1), writes.T)
    # The raw column stays raw: the Jacobian lens injects it before the norm.
    assert torch.equal(olmo2.neuron_output_direction(1, 3), block.mlp.down_proj.weight[:, 3])


def test_head_writes_add_up_to_what_the_block_adds(olmo2):
    block = olmo2.layers[1]
    z, added = _sublayer(olmo2, block.post_attention_layernorm, block.self_attn.o_proj)
    writes = [olmo2.head_write_weights(1, h) for h in range(HEADS)]
    total = sum(z[:, 8 * h : 8 * (h + 1)] @ writes[h].T for h in range(HEADS))
    torch.testing.assert_close(total, added, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(_head_outputs(olmo2, 1), torch.stack(writes))


def test_a_block_without_post_norms_writes_its_raw_weights(toy_runner):
    # Llama's post_attention_layernorm is the MLP's input norm, not a norm of the write.
    for block in toy_runner.layers:
        block.post_attention_layernorm = nn.RMSNorm(32)
        nn.init.constant_(block.post_attention_layernorm.weight, 2)
    assert toy_runner.mlp_write_gain(0) is None
    assert toy_runner.attn_write_gain(0) is None
    raw = toy_runner.neuron_output_direction(1, 3)
    assert torch.equal(toy_runner.neuron_write_direction(1, 3), raw)


def test_a_gemma_norm_gains_by_one_plus_its_weight(olmo2):
    from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm

    norm = Gemma2RMSNorm(WIDTH)
    nn.init.constant_(norm.weight, 0.5)
    olmo2.layers[0].post_feedforward_layernorm = norm
    torch.testing.assert_close(olmo2.mlp_write_gain(0), torch.full((WIDTH,), 1.5))


def test_the_token_projection_and_the_patchscope_read_the_gained_write(olmo2):
    write = olmo2.neuron_write_direction(1, 5)
    scores = olmo2.model.get_output_embeddings().weight.detach() @ write
    top = output_token_projection(olmo2, 1, 5, "positive", k=32)
    torch.testing.assert_close(
        torch.tensor([s for _, s in top]), scores.sort(descending=True).values
    )
    ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=5, pole="negative")
    assert torch.equal(write_direction(olmo2, NeuronUnit(ident)), -write)


def test_route_directions_read_the_gained_write(olmo2):
    from types import SimpleNamespace

    means = SimpleNamespace(heads={i: torch.zeros(WIDTH) for i in range(2)})
    route = [(1, 5, "negative"), (1, 1, "head")]
    neuron, head = embedding_space.route_directions(olmo2, means, route, IDS)
    write = olmo2.neuron_write_direction(1, 5)
    torch.testing.assert_close(neuron, -write / write.norm())
    z = olmo2.head_outputs(IDS, 1)[0, 1:, 1].mean(0)
    want = olmo2.head_write_weights(1, 1) @ z
    torch.testing.assert_close(head, want / want.norm())


def test_the_ov_circuit_and_the_sweep_read_the_gained_write(olmo2):
    attn = olmo2.layers[1].self_attn
    gain = olmo2.layers[1].post_attention_layernorm.weight.detach()
    want = gain[:, None] * (attn.o_proj.weight[:, 8:] @ attn.v_proj.weight[8:]).detach()
    torch.testing.assert_close(ov_circuit(olmo2, 1, 1), want)

    stats = sweep.weight_stats(olmo2, 1)
    writes = _mlp_outputs(olmo2, 1).T
    unembed = olmo2.model.get_output_embeddings().weight.detach()
    torch.testing.assert_close(stats["logit_kurtosis"], sweep.kurtosis(writes @ unembed.T))
    raw = olmo2.layers[1].mlp.down_proj.weight.detach()
    torch.testing.assert_close(stats["output_norm"], raw.norm(dim=0))


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_weight_wiring_folds_both_ends(olmo2, pole):
    ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=2, pole=pole)
    sign = 1 if pole == "positive" else -1
    target = wiring.target_of(olmo2, NeuronUnit(ident))
    torch.testing.assert_close(target.write, sign * olmo2.neuron_write_direction(0, 2))
    acts = torch.full((1, 1, 24), float(sign))
    torch.testing.assert_close(target.written({"acts": {0: acts}})[0, 0], target.write)

    down = wiring.weight_wiring(olmo2, NeuronUnit(ident), k=1).downstream_neurons[0]
    read = olmo2.layers[1].mlp.get_submodule(f"{_strongest(down)}_proj").weight[down.index]
    assert down.weight == pytest.approx((read @ target.write).item(), abs=1e-5)

    later = NeuronIdentifier(model_name="m", layer=1, neuron_idx=2, pole=pole)
    up = wiring.weight_wiring(olmo2, NeuronUnit(later), k=1)
    edge = up.upstream_neurons[0]
    read = olmo2.layers[1].mlp.get_submodule(f"{_strongest(edge)}_proj").weight[2]
    write = olmo2.neuron_write_direction(0, edge.index)
    assert edge.weight == pytest.approx((read @ write / read.norm()).item(), abs=1e-5)


def _strongest(edge):
    return max(edge.channels, key=lambda c: abs(edge.channels[c]))


def test_a_head_target_writes_the_gained_weights_but_keeps_its_strength(olmo2, monkeypatch):
    mean = tuple(0.1 * i for i in range(8))
    ident = HeadIdentifier(model_name="m", layer=1, head_idx=1)
    unit = HeadUnit(ident, mean_output=mean)
    target = wiring.target_of(olmo2, unit)
    torch.testing.assert_close(target.write, olmo2.head_write_weights(1, 1))

    # Protocol §1 defines a head's strength from the raw W_O, whatever norm follows it.
    seen = []
    # OLMo 2 has no norm before attention, so its attention is the read point.
    monkeypatch.setattr(
        "openinterpretability.harness.wiring_activations._attn_read_point",
        lambda runner, layer: runner.layers[layer].input_layernorm,
    )
    attn = olmo2.layers[1].self_attn
    olmo2.layers[1].input_layernorm = nn.Identity()
    forward = attn.forward
    monkeypatch.setattr(
        attn,
        "forward",
        lambda hidden_states, **kw: forward(
            hidden_states=olmo2.layers[1].input_layernorm(hidden_states), **kw
        ),
    )
    handle = olmo2.layers[1].register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    want = unit.strengths(olmo2, IDS)
    handle.remove()
    got = _head_strength(olmo2, target, olmo2.encode(IDS), seen[0])
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("pole", ["positive", "negative"])
def test_the_lenses_gain_the_write_once(olmo2, pole, monkeypatch):
    injected = []
    real = jlens.transported_direction

    def spy(runner, prompts, layer, direction, **kwargs):
        injected.append(direction)
        return real(runner, prompts, layer, direction, **kwargs)

    monkeypatch.setattr(jlens, "transported_direction", spy)
    lens = jlens.vocabulary_lens(olmo2, IDS, 1, 5, pole, k=4)
    sign = 1 if pole == "positive" else -1
    raw, write = (
        sign * olmo2.neuron_output_direction(1, 5),
        sign * olmo2.neuron_write_direction(1, 5),
    )
    assert torch.equal(injected[0], raw)
    assert lens.logit_promoted == [str(i) for i in jlens._decode(olmo2, write, 4)[0]]
    transported = real(olmo2, IDS, 1, raw)
    want = torch.nn.functional.cosine_similarity(write, transported, dim=0)
    assert lens.direction_cosine == pytest.approx(float(want), abs=1e-4)


def test_a_streamed_model_gives_the_same_writes(olmo2, tmp_path, monkeypatch):
    path = tmp_path / "olmo2"
    olmo2.model.save_pretrained(path)
    streamed = _runner(path, "stream", monkeypatch, tmp_path)
    assert streamed.layers[1].post_feedforward_layernorm.weight.is_meta  # on disk between passes
    for method in ("neuron_write_direction", "head_write_weights"):
        assert torch.equal(getattr(streamed, method)(1, 1), getattr(olmo2, method)(1, 1))


def test_a_streamed_layer_norm_gives_its_gain_and_bias(tiny_gpt2, tmp_path, monkeypatch):
    norm = tiny_gpt2.transformer.h[1].ln_2
    with torch.no_grad():
        norm.weight.uniform_(0.2, 3)
        norm.bias.uniform_(-1, 1)
    tiny_gpt2.save_pretrained(tmp_path / "gpt2")
    streamed = _runner(tmp_path / "gpt2", "stream", monkeypatch, tmp_path)
    gain, bias = _gain_and_bias(streamed.layers[1].ln_2, len(norm.weight), torch.device("cpu"))
    assert torch.equal(gain, norm.weight) and torch.equal(bias, norm.bias)
