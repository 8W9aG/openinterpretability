"""Each gradient pass that runs the model directly uses the exact attention kernel (#8777).

``exact_attention_grads`` is replaced by a recorder. A pre-hook on each attention module
records whether the recorder's block was open when attention ran with gradients on.
``tests/test_harness_hooks.py`` tests the kernel choice of the real helper.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import dreaming, input_attribution
from openinterpretability.interference import fisher, tuning
from tests.conftest import FakeTokenizer
from tests.test_interference_fisher import qwen_runner  # noqa: F401  (fixture)


class Recorder:
    """A stand-in for ``exact_attention_grads``, which records its blocks and the passes."""

    def __init__(self):
        self.open = False
        self.devices: list[torch.device] = []
        self.attention: list[bool] = []  # for each attention pass with gradients: block open
        self.backward: list[bool] = []  # for each backward call: block open

    @contextmanager
    def __call__(self, device: torch.device):
        self.devices.append(device)
        self.open = True
        try:
            yield
        finally:
            self.open = False

    def watch(self, model: torch.nn.Module) -> None:
        """Record each attention module's pass that runs with gradients on."""
        for module in model.modules():
            if "Attention" in type(module).__name__:
                module.register_forward_pre_hook(self._seen)

    def _seen(self, _module, _args):
        if torch.is_grad_enabled():
            self.attention.append(self.open)


def _record(monkeypatch, module, model) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(module, "exact_attention_grads", recorder)
    recorder.watch(model)
    return recorder


def test_dream_runs_each_gradient_pass_in_the_exact_kernel(monkeypatch, qwen_runner):  # noqa: F811
    recorder = _record(monkeypatch, dreaming, qwen_runner.model)
    dreaming.dream(qwen_runner, 1, 5, "positive", length=4, lambdas=(0.0,), children=2,
                   top_k=2, steps=2, seed=0)  # fmt: skip
    assert recorder.attention and all(recorder.attention)
    assert set(recorder.devices) == {qwen_runner.device}


def test_diagonal_fisher_runs_each_gradient_pass_in_the_exact_kernel(monkeypatch, qwen_runner):  # noqa: F811
    recorder = _record(monkeypatch, fisher, qwen_runner.model)
    rows = [torch.randint(0, 16, (6,)) for _ in range(2)]
    fisher.diagonal_fisher(qwen_runner, rows, seed=1)
    assert len(recorder.attention) == 2 * 2  # two rows, two layers
    assert all(recorder.attention) and recorder.devices == [qwen_runner.device] * 2


def test_integrated_gradients_runs_both_passes_in_the_exact_kernel(monkeypatch, tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    recorder = _record(monkeypatch, input_attribution, tiny_gpt2)
    real = torch.autograd.grad

    def grad(*args, **kwargs):
        recorder.backward.append(recorder.open)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", grad)
    ids = runner.encode("abcd")["input_ids"]
    baseline = tiny_gpt2.get_input_embeddings().weight[0].detach().clone()
    input_attribution.integrated_gradients(runner, ids, 1, 7, "positive", baseline, steps=4,
                                           batch_size=2)  # fmt: skip
    assert recorder.backward == [True, True]  # two chunks of two steps
    assert recorder.attention and all(recorder.attention)
    assert recorder.devices == [runner.device] * 2


def test_train_stage_runs_forward_and_backward_in_the_exact_kernel(monkeypatch, tiny_gpt2):
    recorder = _record(monkeypatch, tuning, tiny_gpt2)
    real = torch.Tensor.backward

    def backward(self, *args, **kwargs):
        recorder.backward.append(recorder.open)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "backward", backward)
    pairs = [("qqq", "ab"), ("rrrr", "cde")]
    tuning.train_stage(tiny_gpt2, FakeTokenizer(), pairs, device="cpu", epochs=1, lr=1e-3,
                       batch=1, accumulate=2, seed=0)  # fmt: skip
    assert recorder.backward == [True, True]
    # Checkpointing runs each attention module again in the backward pass: 2 pairs × 2
    # layers × 2 passes. Each of those passes is in the block.
    assert len(recorder.attention) == 8 and all(recorder.attention)
    assert recorder.devices == [torch.device("cpu")] * 2
