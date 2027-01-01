"""The weight-only write directions of a model that normalises each sublayer's output (#16172)."""

import pytest
import torch
from torch import nn

from openinterpretability import embedding_space, sweep
from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.identifiers import HeadIdentifier, NeuronIdentifier
from openinterpretability.core.profiles import SuperpositionMember, SuperpositionProfile
from openinterpretability.harness.features import patch_features
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.layout.write_directions import _gain_and_bias, rmsnorm_scale
from openinterpretability.harness.patching.patchscope import write_direction
from openinterpretability.harness.readouts import jlens, wiring
from openinterpretability.harness.readouts.lookahead import output_token_projection
from openinterpretability.harness.readouts.ov_lens import ov_circuit
from openinterpretability.harness.readouts.wiring_activations import (
    _clean_pass,
    _head_strength,
    _peak_gradient,
    activation_wiring,
)
from openinterpretability.harness.readouts.wiring_helpers import (
    _attn_read_point,
    _head_outputs,
    _mlp_outputs,
)
from openinterpretability.harness.superpositions import (
    SuperpositionUnit,
    hidden_change,
    superposition_identifier,
    superposition_write,
)
from openinterpretability.harness.units import HeadUnit, NeuronUnit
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
        "openinterpretability.harness.readouts.wiring_activations._attn_read_point",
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


def test_rmsnorm_scale_uses_eps_variance_epsilon_or_default(olmo2):
    x = torch.tensor([[3.0, 4.0]])
    torch.testing.assert_close(
        rmsnorm_scale(nn.RMSNorm(2, eps=0.5), x), torch.rsqrt(torch.tensor([[12.5 + 0.5]]))
    )
    torch.testing.assert_close(
        rmsnorm_scale(nn.RMSNorm(2), x), torch.rsqrt(torch.tensor([[12.5 + 1e-6]]))
    )
    olmo_norm = olmo2.layers[0].post_feedforward_layernorm
    torch.testing.assert_close(
        rmsnorm_scale(olmo_norm, x),
        torch.rsqrt(torch.tensor([[12.5 + olmo_norm.variance_epsilon]])),
    )


def test_target_written_matches_real_post_norm_residual_write(olmo2):
    block = olmo2.layers[0]
    seen = {}
    handles = [
        block.post_feedforward_layernorm.register_forward_hook(
            lambda _m, _a, out: seen.update(mlp_out=out.detach().float())
        ),
        block.post_attention_layernorm.register_forward_hook(
            lambda _m, _a, out: seen.update(attn_out=out.detach().float())
        ),
    ]
    encoded = olmo2.encode(IDS)
    first_neuron = NeuronUnit(
        NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive")
    )
    cap = _clean_pass(olmo2, wiring.target_of(olmo2, first_neuron), encoded, attention=True)
    for h in handles:
        h.remove()

    mlp_sum = torch.zeros_like(seen["mlp_out"])
    for idx in range(24):
        for pole in ("positive", "negative"):
            unit = NeuronUnit(NeuronIdentifier(model_name="m", layer=0, neuron_idx=idx, pole=pole))
            mlp_sum = mlp_sum + wiring.target_of(olmo2, unit).written(cap)
    torch.testing.assert_close(mlp_sum, seen["mlp_out"], atol=1e-5, rtol=1e-4)

    attn_sum = torch.zeros_like(seen["attn_out"])
    zeros = (0.0,) * 8
    for head in range(HEADS):
        unit = HeadUnit(HeadIdentifier(model_name="m", layer=0, head_idx=head), mean_output=zeros)
        attn_sum = attn_sum + wiring.target_of(olmo2, unit).written(cap)
    torch.testing.assert_close(attn_sum, seen["attn_out"], atol=1e-5, rtol=1e-4)


def test_activation_wiring_on_olmo2_applies_per_token_scale(olmo2):
    # Scale weights up so activation-wiring scores are O(1) after 6-decimal rounding.
    with torch.no_grad():
        olmo2.model.model.embed_tokens.weight.mul_(5.0)
        for block in olmo2.layers:
            block.mlp.gate_proj.weight.mul_(4.0)
            block.mlp.up_proj.weight.mul_(4.0)
            block.mlp.down_proj.weight.mul_(4.0)
            block.self_attn.o_proj.weight.mul_(4.0)
    # Give olmo2 a fake tokenizer so activation_wiring can encode a prompt string.
    olmo2.tokenizer = type(
        "Tok",
        (),
        {"__call__": lambda self, texts, **kw: {"input_ids": IDS.repeat(len(texts), 1)}},
    )()
    encoded = olmo2.encode(["prompt"])

    # Layer-1 neuron: upstream neurons and heads must include 1 / rms(out) at each token.
    l1_unit = NeuronUnit(NeuronIdentifier(model_name="m", layer=1, neuron_idx=0, pole="positive"))
    l1_target = wiring.target_of(olmo2, l1_unit)
    cap = _clean_pass(olmo2, l1_target, encoded, attention=True)
    dtype = next(olmo2.model.parameters()).dtype
    grad, _, _ = _peak_gradient(olmo2, l1_target, l1_unit, encoded, cap, dtype, threshold=0.0)

    got = activation_wiring(olmo2, l1_unit, ["prompt"], threshold=0.0, k=24)
    assert got is not None
    up_n = ((grad @ _mlp_outputs(olmo2, 0)) * cap["acts"][0] * cap["mlp_scale"][0]).sum((0, 1))
    got_up_n = {e.index: e.weight for e in got.upstream_neurons}
    for i in range(24):
        assert got_up_n[i] == pytest.approx(float(up_n[i]), abs=1e-4)
    unscaled_n = ((grad @ _mlp_outputs(olmo2, 0)) * cap["acts"][0]).sum((0, 1))
    assert not torch.allclose(up_n, unscaled_n, rtol=1e-2, atol=1e-4)

    for layer in (0, 1):
        z = cap["z"][layer].reshape(1, IDS.shape[1], HEADS, -1) * cap["attn_scale"][
            layer
        ].unsqueeze(-1)
        want_h = torch.einsum("bsd,ndh,bsnh->n", grad, _head_outputs(olmo2, layer), z)
        unscaled_h = torch.einsum(
            "bsd,ndh,bsnh->n",
            grad,
            _head_outputs(olmo2, layer),
            cap["z"][layer].reshape(1, IDS.shape[1], HEADS, -1),
        )
        assert not torch.allclose(want_h, unscaled_h, rtol=1e-2, atol=1e-4)
        got_h = {e.index: e.weight for e in got.upstream_heads if e.layer == layer}
        for h in range(HEADS):
            assert got_h[h] == pytest.approx(float(want_h[h]), abs=1e-4)

    # Layer-0 neuron: downstream neurons and heads receive the scaled post-norm write.
    l0_unit = NeuronUnit(NeuronIdentifier(model_name="m", layer=0, neuron_idx=0, pole="positive"))
    l0_wire = activation_wiring(olmo2, l0_unit, ["prompt"], threshold=0.0, k=24)
    assert l0_wire is not None and l0_wire.downstream_neurons and l0_wire.downstream_heads

    # Layer-1 head: _head_strength and activation_wiring work natively without monkeypatching.
    head_unit = HeadUnit(
        HeadIdentifier(model_name="m", layer=1, head_idx=1), mean_output=(0.0,) * 8
    )
    head_wire = activation_wiring(olmo2, head_unit, ["prompt"], threshold=0.0, k=4)
    assert head_wire is not None and head_wire.upstream_neurons


def test_mlp_hidden_superposition_on_olmo2_matches_real_residual_change(olmo2):
    layer = 1
    # Multi-neuron superposition ablation matches projecting out w_hat before down_proj + post-norm.
    multi_prof = SuperpositionProfile(
        members=[
            SuperpositionMember(neuron_idx=1, weight=3.0),
            SuperpositionMember(neuron_idx=4, weight=-4.0),
        ],
        method="svd",
        source="test",
    )
    multi_id = superposition_identifier("m", layer, multi_prof)
    multi_unit = SuperpositionUnit(multi_id, multi_prof)
    w_hat = torch.zeros(24)
    w_hat[1], w_hat[4] = 0.6, -0.8

    def real_ablate(act):
        proj = torch.relu((act.float() * w_hat).sum(-1, keepdim=True))
        return (act.float() - proj * w_hat).to(act.dtype)

    got_logits = olmo2.run_with_interventions(IDS, **multi_unit.ablation(olmo2))
    want_logits = olmo2.run_with_interventions(IDS, interventions={layer: real_ablate})
    torch.testing.assert_close(got_logits, want_logits, atol=1e-5, rtol=1e-4)

    # Patching latent 0 from a donor matches patching the w_hat projection before down_proj.
    donor = torch.arange(9, 17)[None]
    donor_acts = {}
    h = olmo2.down_proj(layer).register_forward_pre_hook(
        lambda _m, args: donor_acts.update(a=args[0].detach().clone())
    )
    with torch.no_grad():
        olmo2.model(donor)
    h.remove()

    def real_patch(act):
        a_src = torch.relu((donor_acts["a"].float() * w_hat).sum(-1, keepdim=True))
        a_tgt = torch.relu((act.float() * w_hat).sum(-1, keepdim=True))
        return (act.float() + (a_src - a_tgt) * w_hat).to(act.dtype)

    want_patch = olmo2.run_with_interventions(IDS, interventions={layer: real_patch})
    clean_logits = olmo2.run_with_interventions(IDS)
    want_diff = float((want_patch - clean_logits).abs().max())
    got_diff = patch_features(
        olmo2,
        multi_unit.dictionary(olmo2),
        "mlp_hidden",
        donor,
        IDS,
        layer,
        [0],
        effect=lambda patched, target: float((patched - target).abs().max()),
    )[0]
    assert got_diff == pytest.approx(want_diff, abs=1e-5)

    # superposition_write carries the post-MLP norm gain.
    want_write = 0.6 * olmo2.neuron_write_direction(layer, 1) - 0.8 * olmo2.neuron_write_direction(
        layer, 4
    )
    torch.testing.assert_close(superposition_write(olmo2, multi_id, multi_prof), want_write)


def test_hidden_change_casts_to_weight_dtype_and_returns_float32():
    from types import SimpleNamespace

    down = nn.Linear(2, 2, bias=False, dtype=torch.float64)
    post = nn.RMSNorm(2, eps=0.0, dtype=torch.float64)
    with torch.no_grad():
        nn.init.eye_(down.weight)
    called = []
    handle = down.register_forward_pre_hook(lambda _m, _a: called.append(1))
    runner = SimpleNamespace(down_proj=lambda layer: down, mlp_write=lambda layer: post)
    x, moved = torch.tensor([3.0, 4.0]), torch.tensor([0.0, -4.0])
    try:
        out = hidden_change(runner, 0, x, moved)
    finally:
        handle.remove()
    assert not called
    assert out.dtype == torch.float32
    want = (post(down((x + moved).double())) - post(down(x.double()))).float()
    torch.testing.assert_close(out, want)


def test_attn_read_point_rejects_post_norm_block_without_attn_parent(olmo2):
    olmo2._attn_out_path = "o_proj"
    olmo2.layers[0].o_proj = olmo2.layers[0].self_attn.o_proj
    with pytest.raises(ArchitectureNotSupportedError, match="norm before attention"):
        _attn_read_point(olmo2, 0)
