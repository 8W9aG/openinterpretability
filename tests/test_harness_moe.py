"""``experts_forward`` on a hand-built experts module: placeholders, norms and nested hooks."""

import threading
from types import SimpleNamespace

import torch
from torch import nn

from openinterpretability.harness.runtime import moe
from openinterpretability.harness.runtime.moe import expert_hook, experts_forward

D_MODEL, D_FF, N_EXPERTS = 3, 4, 2


class Experts(nn.Module):
    """The attributes ``use_experts_implementation`` gives an experts module, no gate or bias."""

    has_gate = False
    has_bias = False
    is_transposed = False
    has_post_expert_norm = True
    num_experts = N_EXPERTS

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.up_proj = nn.Parameter(torch.randn(N_EXPERTS, D_FF, D_MODEL, generator=g))
        self.down_proj = nn.Parameter(torch.randn(N_EXPERTS, D_MODEL, D_FF, generator=g))
        self.act_fn = torch.relu

    def post_expert_norm(self, y):
        return 2 * y


def _expert(experts, e, x):
    with torch.no_grad():
        return experts.post_expert_norm(
            torch.relu(x @ experts.up_proj[e].T) @ experts.down_proj[e].T
        )


def test_placeholder_experts_are_skipped_and_outputs_pass_the_post_expert_norm():
    experts = Experts()
    hidden = torch.randn(2, D_MODEL, generator=torch.Generator().manual_seed(1))
    index = torch.tensor([[0, N_EXPERTS], [1, N_EXPERTS]])  # N_EXPERTS is a placeholder
    weights = torch.tensor([[0.7, 0.3], [0.4, 0.6]])
    with torch.no_grad():
        out = experts_forward(experts, hidden, index, weights)
    expected = torch.stack(
        [0.7 * _expert(experts, 0, hidden[0]), 0.4 * _expert(experts, 1, hidden[1])]
    )
    torch.testing.assert_close(out, expected)


def test_an_inner_hook_gives_way_to_the_outer_one_when_it_ends():
    experts = Experts()
    hidden = torch.ones(1, D_MODEL)
    index, weights = torch.tensor([[0]]), torch.tensor([[1.0]])
    calls = []

    def hook(name):
        def fn(act, e, tokens, w):
            calls.append((name, tokens.tolist()))
            return act

        return fn

    with torch.no_grad(), expert_hook(experts, hook("outer")):
        with expert_hook(experts, hook("inner")):
            experts_forward(experts, hidden, index, weights)
        experts_forward(experts, hidden, index, weights)
    with torch.no_grad():
        experts_forward(experts, hidden, index, weights)  # no hook is left
    assert calls == [("inner", [0]), ("outer", [0])]


def test_linear_casts_weight_and_bias_with_both_device_and_dtype():
    seen = []

    class SpyTensor:
        def __init__(self, tensor):
            self._t = tensor

        def to(self, *args):
            seen.append(args)
            return self._t.to(*args)

    x = torch.ones(2, 3, dtype=torch.float64)
    w = SpyTensor(torch.ones(4, 3, dtype=torch.float32))
    b = SpyTensor(torch.ones(4, dtype=torch.float32))
    y = moe._linear(x, w, b, transposed=False)
    assert y.dtype == torch.float64
    assert seen == [(x.device, x.dtype), (x.device, x.dtype)]


def test_expert_weight_casts_streamed_slice_and_forward_casts_to_output_dtype():
    param = nn.Parameter(torch.empty(2, 2, device="meta", dtype=torch.float16))
    dataset = SimpleNamespace(slice=lambda key, e: torch.ones(2, dtype=torch.float32))
    hook = SimpleNamespace(weights_map=SimpleNamespace(dataset=dataset, prefix="p."))
    module = SimpleNamespace(w=param, _hf_hook=hook)
    assert moe.expert_weight(module, "w", 0).dtype == torch.float16

    experts = Experts()
    hidden = torch.ones(1, D_MODEL, dtype=torch.float32)
    index = torch.tensor([[0]])
    weights = torch.tensor([[1.0]], dtype=torch.float64)
    results = []

    def run_on_fresh_thread():
        with torch.no_grad():
            results.append(experts_forward(experts, hidden, index, weights))

    thread = threading.Thread(target=run_on_fresh_thread)
    thread.start()
    thread.join()
    assert results and results[0].dtype == torch.float32


def test_use_openinterpretability_experts_and_register(monkeypatch):
    assert moe.use_openinterpretability_experts(nn.Linear(2, 2)) is False

    from transformers.integrations import moe as hf_moe

    registry = {}
    calls = []
    monkeypatch.setattr(hf_moe, "ALL_EXPERTS_FUNCTIONS", registry)

    def fake_register(name, fn):
        calls.append((name, fn))
        registry[name] = fn

    monkeypatch.setattr(hf_moe.ExpertsInterface, "register", fake_register)
    moe._register()
    moe._register()
    assert calls == [(moe.EXPERTS_IMPLEMENTATION, moe.experts_forward)]

    model = Experts()
    model.set_experts_implementation = lambda name: None
    model._hf_hook = SimpleNamespace(offload=True)
    assert moe.use_openinterpretability_experts(model) is True
    assert model._hf_hook.offload is False

    model.config = SimpleNamespace()
    assert moe.experts_implementation(model) is None
