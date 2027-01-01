import pytest
import torch
from torch import nn

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.attribution import attribution_patching
from openinterpretability.harness.patching.relp import (
    _detached,
    _frozen_gate,
    _frozen_norm,
    _half,
    relp_backward,
)

CLEAN = torch.tensor([[1, 5, 7, 2, 9]])
CORRUPT = torch.tensor([[1, 4, 3, 8, 6]])


@pytest.fixture
def tiny_qwen():
    """A randomly initialised two-layer Qwen2: the Llama layout, no download."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(0)
    config = Qwen2Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=16,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(config).eval()


def _grad(module: nn.Module, hook, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The gradient of ``(module(x) * v).sum()`` with respect to ``x``, with ``hook`` on."""
    x = x.clone().requires_grad_(True)
    handle = module.register_forward_hook(hook)
    try:
        out = module(x)
    finally:
        handle.remove()
    (grad,) = torch.autograd.grad((out * v).sum(), x)
    return grad


def test_frozen_norm_fixes_the_denominator_and_keeps_the_value():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    torch.manual_seed(0)
    norm = Qwen2RMSNorm(4, eps=1e-6)
    norm.weight.data = torch.tensor([1.0, 2.0, 3.0, 4.0])
    x, v = torch.tensor([[1.0, -2.0, 3.0, 0.5]]), torch.tensor([[0.3, 1.0, -0.5, 2.0]])
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(_grad(norm, _frozen_norm, x, v), v * norm.weight * inv)
    hooked = norm.register_forward_hook(_frozen_norm)
    with torch.no_grad():
        assert torch.equal(norm(x), (hooked.remove(), norm(x))[1])


class _EpsRMSNorm(nn.Module):
    """An RMSNorm whose epsilon is named ``eps``, as in some models."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.eps = 3.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def test_frozen_norm_reads_eps_when_there_is_no_variance_epsilon():
    x, v = torch.tensor([[1.0, 1.0]]), torch.ones(1, 2)
    assert torch.allclose(_grad(_EpsRMSNorm(), _frozen_norm, x, v), torch.full((1, 2), 0.5))


def test_frozen_gate_gives_half_the_frozen_silu_factor():
    x = torch.tensor([-2.0, 0.0, 1.5])
    grad = _grad(nn.SiLU(), _frozen_gate, x, torch.ones(3))
    assert torch.allclose(grad, 0.5 * torch.sigmoid(x))
    assert grad[1] == 0.25  # the factor at zero is the limit, 0.5


def test_frozen_gate_keeps_the_value():
    x = torch.tensor([-2.0, 0.0, 1.5])
    assert torch.equal(_frozen_gate(None, (x,), nn.functional.silu(x)), nn.functional.silu(x))


def test_half_keeps_the_value_and_halves_the_gradient():
    lin = nn.Linear(3, 3)
    x = torch.tensor([[1.0, 2.0, -1.0]])
    expected = torch.ones(1, 3) @ lin.weight
    assert torch.allclose(_grad(lin, _half, x, torch.ones(1, 3)), 0.5 * expected)
    assert torch.equal(_half(None, (), lin(x)), lin(x))


def test_detached_stops_the_gradient():
    out = torch.ones(2, requires_grad=True) * 3
    assert not _detached(None, (), out).requires_grad


def test_relp_keeps_the_logits_and_removes_its_hooks(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    before = runner.forward(runner.encode(CLEAN))
    with relp_backward(runner):
        assert torch.allclose(runner.forward(runner.encode(CLEAN)), before, atol=1e-6)
        assert tiny_qwen.model.layers[0].mlp.up_proj._forward_hooks
    assert not tiny_qwen.model.layers[0].mlp.up_proj._forward_hooks
    assert not tiny_qwen.model.norm._forward_hooks


def test_relp_removes_its_hooks_after_an_error(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    with pytest.raises(RuntimeError), relp_backward(runner):
        raise RuntimeError
    assert not tiny_qwen.model.layers[1].self_attn.q_proj._forward_hooks


def test_relp_fixes_attention_weights(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    attn = tiny_qwen.model.layers[0].self_attn
    with relp_backward(runner), torch.enable_grad():
        runner.forward(runner.encode(CLEAN))[0, -1].sum().backward()
    assert attn.q_proj.weight.grad is None and attn.k_proj.weight.grad is None
    assert attn.v_proj.weight.grad.abs().sum() > 0


def test_relp_attribution_of_the_last_layer_matches_the_frozen_final_norm(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    token = 3

    def metric(logits):
        return logits[0, -1, token]

    scores = attribution_patching(runner, CLEAN, CORRUPT, [1], metric=metric, method="relp")
    _, clean = runner.run_with_cache(CLEAN, [1])
    _, corrupt = runner.run_with_cache(CORRUPT, [1])
    resid: list[torch.Tensor] = []
    handle = tiny_qwen.model.norm.register_forward_pre_hook(lambda _m, a: resid.append(a[0]))
    with torch.no_grad():
        runner.forward(runner.encode(CORRUPT))
    handle.remove()
    x = resid[0][0, -1]
    inv = torch.rsqrt(x.pow(2).mean() + tiny_qwen.model.norm.variance_epsilon)
    d_resid = tiny_qwen.lm_head.weight[token] * tiny_qwen.model.norm.weight * inv
    grad = tiny_qwen.model.layers[1].mlp.down_proj.weight.T @ d_resid
    expected = (clean[1][0, -1] - corrupt[1][0, -1]) * grad
    assert torch.allclose(scores[1], expected.detach(), atol=1e-5)
    plain = attribution_patching(runner, CLEAN, CORRUPT, [1], metric=metric)
    assert not torch.allclose(plain[1], scores[1])


def test_relp_refuses_a_model_without_the_llama_layout(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2)
    missing = r"layer 0 has no mlp\.act_fn, mlp\.up_proj, "
    with pytest.raises(ArchitectureNotSupportedError, match=missing):
        attribution_patching(runner, CLEAN, CORRUPT, [0], method="relp")
    assert not any(m._forward_hooks for m in tiny_gpt2.modules())
    assert not tiny_gpt2.get_input_embeddings()._forward_hooks


def test_frozen_norm_keeps_the_input_dtype():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    norm = Qwen2RMSNorm(2).to(torch.bfloat16)
    x = torch.tensor([[1.0, -3.0]], dtype=torch.bfloat16)
    assert _frozen_norm(norm, (x,), norm(x)).dtype == torch.bfloat16


def test_frozen_gate_keeps_the_input_dtype():
    x = torch.tensor([-2.0, 0.5], dtype=torch.bfloat16)
    assert _frozen_gate(None, (x,), nn.functional.silu(x)).dtype == torch.bfloat16


def test_relp_attribution_of_the_last_position_matches_all_when_only_it_differs(tiny_qwen):
    runner = NeuronHookRunner(tiny_qwen)
    corrupt = torch.tensor([[1, 5, 7, 2, 6]])
    every = attribution_patching(runner, CLEAN, corrupt, [0, 1], method="relp")
    last = attribution_patching(runner, CLEAN, corrupt, [0, 1], method="relp", positions="last")
    # The prompts differ only at the last token, so only that position has a difference.
    for layer in (0, 1):
        assert torch.allclose(last[layer], every[layer], atol=1e-5)
    assert every[0].abs().sum() > 0


def test_the_default_metric_is_the_top_token_of_the_clean_run(tiny_qwen):
    from openinterpretability.harness.patching.patcher import token_logit_metric

    runner = NeuronHookRunner(tiny_qwen)
    top = int(runner.forward(runner.encode(CLEAN))[0, -1].argmax())
    before = int(runner.forward(runner.encode(CLEAN))[0, -2].argmax())
    assert top != before
    metric = token_logit_metric(top)
    expected = attribution_patching(runner, CLEAN, CORRUPT, [0], metric=metric, method="relp")
    scores = attribution_patching(runner, CLEAN, CORRUPT, [0], method="relp")
    assert torch.equal(scores[0], expected[0])
