"""The dead-pole proof on an RMSNorm, an unknown norm, a biased gated MLP and a missing MLP."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openinterpretability.harness.readouts import dead
from openinterpretability.harness.readouts.dead import DeadProof, negative_pole_ceiling, prove_dead
from tests.test_dead import gpt2_runner, neuron, qwen_runner  # noqa: F401  (fixtures)


def test_an_rmsnorm_before_the_mlp_bounds_the_pre_activation(
    gpt2_runner,  # noqa: F811
    tiny_gpt2,
):
    block = tiny_gpt2.transformer.h[1]
    block.ln_2 = nn.RMSNorm(32)
    with torch.no_grad():
        block.ln_2.weight.uniform_(0.5, 1.5)
    x = torch.randn(4000, 32) * torch.logspace(-3, 3, 4000).unsqueeze(1)
    with torch.no_grad():
        h = block.mlp.c_fc(block.ln_2(x))[:, 5]
    pos = prove_dead(gpt2_runner, neuron(1, 5))
    neg = prove_dead(gpt2_runner, neuron(1, 5, "negative"))
    assert not pos.proven and not neg.proven
    assert h.max() <= pos.bound and -h.min() <= neg.bound
    with torch.no_grad():
        block.mlp.c_fc.bias[5] = -1000.0
    assert prove_dead(gpt2_runner, neuron(1, 5)).proven


def test_a_gemma_style_rmsnorm_gives_no_bound(gpt2_runner, tiny_gpt2):  # noqa: F811
    class GemmaRMSNorm(nn.RMSNorm):
        pass  # Gemma scales by 1 + weight, so the proof must not use its weight

    tiny_gpt2.transformer.h[1].ln_2 = GemmaRMSNorm(32)
    with torch.no_grad():
        tiny_gpt2.transformer.h[1].mlp.c_fc.bias[5] = -1000.0
    proof = prove_dead(gpt2_runner, neuron(1, 5))
    assert not proof.proven and proof.bound is None
    assert proof.reason == "no bound for the norm GemmaRMSNorm"


def test_an_unknown_norm_gives_no_bound(gpt2_runner, tiny_gpt2):  # noqa: F811
    tiny_gpt2.transformer.h[1].ln_2 = nn.Identity()
    proof = prove_dead(gpt2_runner, neuron(1, 5))
    assert not proof.proven and proof.bound is None
    assert proof.proven is False
    assert proof.reason == "no bound for the norm Identity"


def test_a_gated_mlp_with_biases_is_not_proven(qwen_runner):  # noqa: F811
    mlp = qwen_runner.model.model.layers[1].mlp
    mlp.gate_proj = nn.Linear(32, 48, bias=True)
    with torch.no_grad():
        mlp.gate_proj.weight[7] = 0.0  # a zero read proves nothing when a bias is added
    proof = prove_dead(qwen_runner, neuron(1, 7, model="q"))
    assert proof == DeadProof(False, None, "no bound for a gated MLP with biases")


def test_an_mlp_with_no_known_input_projection_is_not_proven(
    gpt2_runner,  # noqa: F811
    tiny_gpt2,
):
    tiny_gpt2.transformer.h[1].mlp.c_fc = None
    proof = prove_dead(gpt2_runner, neuron(1, 5))
    assert proof == DeadProof(False, None, "MLP input projection not found")
    assert negative_pole_ceiling(gpt2_runner, 1) is None


def test_activation_lookup_and_exact_range_calculations():
    assert dead._activation(SimpleNamespace(model=object())) is None
    assert (
        dead._activation(SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))) is None
    )
    cfg_hidden = SimpleNamespace(hidden_act="silu")
    assert dead._activation(SimpleNamespace(model=SimpleNamespace(config=cfg_hidden))) == "silu"
    cfg_bad = SimpleNamespace(activation_function=123)
    assert dead._activation(SimpleNamespace(model=SimpleNamespace(config=cfg_bad))) is None

    proj = nn.Linear(4, 2, bias=True)
    norm = nn.LayerNorm(4)
    with torch.no_grad():
        proj.weight[0] = torch.tensor([1.0, -2.0, 3.0, 0.5])
        proj.bias[0] = 0.25
        norm.weight.copy_(torch.tensor([2.0, 3.0, 4.0, 5.0]))
        norm.bias.copy_(torch.tensor([1.0, -1.0, 0.5, 2.0]))
    c, r = dead._range(norm, proj, 0)
    w = proj.weight[0].detach().double()
    v = w * norm.weight.detach().double()
    assert c == pytest.approx(0.25 + float(w @ norm.bias.detach().double()), rel=1e-12)
    assert r == pytest.approx(math.sqrt(4) * float((v - v.mean()).norm()), rel=1e-12)

    no_affine = nn.LayerNorm(4, elementwise_affine=False)
    c0, r0 = dead._range(no_affine, proj, 0)
    assert c0 == pytest.approx(0.25, rel=1e-12)
    assert r0 == pytest.approx(math.sqrt(4) * float((w - w.mean()).norm()), rel=1e-12)

    class BiaslessProj(nn.Linear):
        def __init__(self, weight):
            super().__init__(weight.shape[1], weight.shape[0], bias=False)
            with torch.no_grad():
                self.weight.copy_(weight)
            delattr(self, "bias")

    rms = nn.RMSNorm(4)
    with torch.no_grad():
        rms.weight.copy_(torch.tensor([2.0, 0.5, 1.5, 3.0]))
    cb, rb = dead._range(rms, BiaslessProj(proj.weight.detach().clone()), 0)
    vr = w * rms.weight.detach().double()
    assert cb == 0.0
    assert rb == pytest.approx(math.sqrt(4) * float(vr.norm()), rel=1e-12)


def test_prove_dead_exact_proofs_and_ceiling_grid(gpt2_runner, tiny_gpt2, qwen_runner, monkeypatch):  # noqa: F811
    tiny_gpt2.config.activation_function = "relu"
    assert prove_dead(gpt2_runner, neuron(1, 0, "negative")) == DeadProof(
        True, None, "ReLU is never negative"
    )

    tiny_gpt2.config.activation_function = "tanh"
    assert prove_dead(gpt2_runner, neuron(1, 0, "positive")) == DeadProof(
        False, None, "no bound for the activation 'tanh'"
    )

    tiny_gpt2.config.activation_function = "gelu_new"
    block = tiny_gpt2.transformer.h[1]
    c, r = dead._range(block.ln_2, block.mlp.c_fc, 3)
    proof = prove_dead(gpt2_runner, neuron(1, 3, "positive"))
    want_bound = (c + r) + dead.MARGIN * (abs(c) + r)
    assert proof.bound == pytest.approx(want_bound, rel=1e-12, abs=1e-15)
    assert proof.reason == f"pre-activation in ({c - r:.4g}, {c + r:.4g})"

    with torch.no_grad():
        block.mlp.c_fc.weight[:, 3] = 0.0
        block.mlp.c_fc.bias[3] = 0.0
    zero_proof = prove_dead(gpt2_runner, neuron(1, 3, "positive"))
    assert zero_proof.bound == 0.0 and zero_proof.proven is True

    class BiaslessLinear(nn.Linear):
        def __init__(self, weight):
            super().__init__(weight.shape[1], weight.shape[0], bias=False)
            with torch.no_grad():
                self.weight.copy_(weight)
            delattr(self, "bias")

    mlp = qwen_runner.model.model.layers[0].mlp
    mlp.gate_proj = BiaslessLinear(mlp.gate_proj.weight.detach().clone())
    mlp.up_proj = BiaslessLinear(mlp.up_proj.weight.detach().clone())
    live = prove_dead(qwen_runner, neuron(0, 1, model="q"))
    assert live == DeadProof(False, None, "a gated MLP's pole is proven dead only by a zero read")
    with torch.no_grad():
        mlp.gate_proj.weight[1] = 0.0
    dead_gated = prove_dead(qwen_runner, neuron(0, 1, model="q"))
    assert dead_gated == DeadProof(True, 0.0, "a read of the gated MLP is zero")

    from transformers.activations import ACT2FN

    seen = []
    real_fn = ACT2FN["gelu_new"]

    def spy_act(grid):
        seen.append(grid)
        return real_fn(grid)

    monkeypatch.setitem(ACT2FN, "gelu_new", lambda: spy_act)
    assert negative_pole_ceiling(gpt2_runner, 1) > 0
    assert len(seen) == 1
    grid = seen[0]
    assert grid.dtype == torch.float64 and len(grid) == 200_001
    assert float(grid[0]) == -20.0 and float(grid[-1]) == 0.0
