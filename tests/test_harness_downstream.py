"""The direct-effect mode: what a patch holds fixed after the patched layer (#5654)."""

from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from openinterpretability.harness.heads import patch_heads
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching import downstream
from openinterpretability.harness.patching.downstream import Downstream, norm_scale, target_pass
from openinterpretability.harness.patching.patcher import (
    ActivationPatcher,
    metric_change,
    token_logit_metric,
)
from tests.conftest import FakeTokenizer

SOURCE, TARGET = torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[6, 7, 8, 9, 10]])
TOKEN = 3


@pytest.fixture
def runner(tiny_gpt2):
    tiny_gpt2.set_attn_implementation("eager")
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def _norm_input(runner, inputs) -> torch.Tensor:
    """The final norm's input on ``inputs`` at the last position: ``[d_model]``."""
    seen = []
    handle = runner.final_norm().register_forward_hook(lambda _m, a, _o: seen.append(a[0]))
    runner.run_with_interventions(inputs)
    handle.remove()
    return seen[-1][0, -1]


def direct_logits(runner, d_resid: torch.Tensor, target=TARGET) -> torch.Tensor:
    """The logit change that ``d_resid`` at ``target``'s last position makes."""
    norm = runner.final_norm()
    scale = norm_scale(norm, _norm_input(runner, target))
    through = (d_resid - d_resid.mean()) * norm.weight.detach() / scale
    return runner.model.get_output_embeddings().weight.detach() @ through


def _changed_neuron(runner, layer: int) -> tuple[int, float]:
    """The neuron whose positive pole changes most at the last position, and the change."""
    src, dst = (runner.layer_activations(t, [layer])[layer][0, -1] for t in (SOURCE, TARGET))
    change = src.clamp(min=0) - dst.clamp(min=0)
    idx = int(change.abs().argmax())
    return idx, float(change[idx])


def test_a_neuron_patchs_direct_effect_goes_only_through_the_residual_stream(runner):
    idx, change = _changed_neuron(runner, 0)
    neuron = NS(layer=0, neuron_idx=idx, pole="positive")
    patcher = ActivationPatcher(runner)
    direct = patcher.patch(SOURCE, TARGET, neuron, positions="last", direct_effect=True)
    expected = direct_logits(runner, change * runner.neuron_output_direction(0, idx))
    torch.testing.assert_close(direct.logit_delta, expected, atol=1e-5, rtol=1e-4)
    # The MLP freeze leaves the later attention and the norm's scale free to react.
    frozen = patcher.patch(SOURCE, TARGET, neuron, positions="last", freeze_downstream=True)
    assert not torch.allclose(frozen.logit_delta, expected, atol=1e-5, rtol=1e-4)


def test_a_resample_ablation_passes_the_direct_effect_on(runner):
    idx, _ = _changed_neuron(runner, 0)
    neuron = NS(layer=0, neuron_idx=idx, pole="positive")
    patcher, metric = ActivationPatcher(runner), token_logit_metric(TOKEN)
    ablated = patcher.resample_ablation(TARGET, [SOURCE], neuron, metric=metric, direct_effect=True)
    direct = patcher.patch(
        SOURCE, TARGET, neuron, metric=metric, positions="last", direct_effect=True
    )
    (only,) = ablated.per_source
    assert only.patched_metric == direct.patched_metric


def test_patch_many_holds_the_same_values_as_one_patch(runner):
    idx, _ = _changed_neuron(runner, 0)
    patcher, metric = ActivationPatcher(runner), token_logit_metric(TOKEN)
    one = patcher.patch(
        SOURCE, TARGET, NS(layer=0, neuron_idx=idx, pole="positive"), metric=metric,
        direct_effect=True,
    )  # fmt: skip
    many = patcher.patch_many(
        SOURCE, TARGET, 0, [idx, 0], "positive", effect=metric_change(metric), direct_effect=True
    )
    assert many[0] == pytest.approx(one.metric_delta, abs=1e-5)


def test_a_head_patchs_direct_effect_goes_only_through_the_residual_stream(runner):
    head, d = 1, runner.head_dim(0)
    z = {t: runner.head_outputs(t, 0)[0, -1, head] for t in (SOURCE, TARGET)}
    d_resid = runner.head_output_weights(0, head) @ (z[SOURCE] - z[TARGET])
    expected = float(direct_logits(runner, d_resid)[TOKEN])
    effect = metric_change(token_logit_metric(TOKEN))
    direct = patch_heads(
        runner, SOURCE, TARGET, 0, [head], effect=effect, positions="last", direct_effect=True
    )
    assert direct == pytest.approx([expected], abs=1e-5)
    assert d == z[SOURCE].shape[0]
    frozen = patch_heads(
        runner, SOURCE, TARGET, 0, [head], effect=effect, positions="last", freeze_downstream=True
    )
    assert frozen != pytest.approx([expected], abs=1e-5)


def test_the_target_pass_records_what_each_mode_holds(runner):
    enc = runner.encode(TARGET)
    _, _, none = target_pass(runner, enc, 0)
    assert none == Downstream()
    _, _, mlp = target_pass(runner, enc, 0, freeze_downstream=True)
    assert list(mlp.mlp) == [1] and not mlp.heads and mlp.scale is None
    logits, acts, direct = target_pass(runner, enc, 0, [0], direct_effect=True)
    assert list(direct.mlp) == [1] and list(direct.heads) == [1]
    torch.testing.assert_close(direct.scale[0, -1], norm_scale(runner.final_norm(),
                               _norm_input(runner, TARGET)))  # fmt: skip
    torch.testing.assert_close(logits, runner.run_with_interventions(TARGET))
    assert list(acts) == [0]
    _, _, last = target_pass(runner, enc, 1, direct_effect=True)
    assert not last.mlp and not last.heads and last.scale is not None
    # A head's own MLP comes after it, so its direct effect holds that MLP too.
    _, _, head = target_pass(runner, enc, 1, direct_effect=True, after_attention=True)
    assert list(head.mlp) == [1] and not head.heads
    _, _, head = target_pass(runner, enc, 1, freeze_downstream=True, after_attention=True)
    assert not head.mlp


def test_holding_the_unpatched_values_changes_nothing(runner):
    enc = runner.encode(TARGET)
    logits, _, held = target_pass(runner, enc, 0, direct_effect=True)
    batch = {k: v.repeat(2, 1) for k, v in enc.items()}
    torch.testing.assert_close(held.run(runner, batch), logits.repeat(2, 1, 1))


def test_a_model_with_no_final_norm_holds_no_scale(runner, monkeypatch):
    monkeypatch.setattr(runner, "final_norm", lambda: None)
    _, _, held = target_pass(runner, runner.encode(TARGET), 0, direct_effect=True)
    assert held.scale is None
    torch.testing.assert_close(
        held.run(runner, runner.encode(TARGET)), runner.run_with_interventions(TARGET)
    )


def test_the_scale_is_the_standard_deviation_for_layernorm():
    norm = nn.LayerNorm(4, eps=0.5)
    x = torch.tensor([[[1.0, 2.0, 3.0, 6.0]]])
    centred = x - 3.0
    torch.testing.assert_close(norm_scale(norm, x), (centred.pow(2).mean(-1, True) + 0.5).sqrt())
    torch.testing.assert_close(norm(x), centred / norm_scale(norm, x))


def test_the_scale_is_the_root_mean_square_for_rmsnorm():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

    norm = Qwen2RMSNorm(4, eps=0.25)
    x = torch.tensor([[[1.0, 2.0, 3.0, 6.0]]])
    torch.testing.assert_close(norm_scale(norm, x), (x.pow(2).mean(-1, True) + 0.25).sqrt())
    torch.testing.assert_close(norm(x), x / norm_scale(norm, x))


def test_a_norm_with_no_epsilon_has_none():
    class Bare(nn.Module):
        def forward(self, x):
            return x

    x = torch.tensor([[[3.0, 4.0]]])
    torch.testing.assert_close(norm_scale(Bare(), x), torch.tensor([[[12.5**0.5]]]))


def test_the_held_scale_keeps_the_norms_bias(runner, monkeypatch):
    norm = runner.final_norm()
    with torch.no_grad():
        norm.bias.fill_(0.3)
    seen = []
    enc = runner.encode(TARGET)
    _, _, held = target_pass(runner, enc, 1, direct_effect=True)
    doubled = Downstream(scale=held.scale * 2)
    head = runner.model.get_output_embeddings()  # its input is the norm's held output
    handle = head.register_forward_pre_hook(lambda _m, args: seen.append(args[0]))
    held.run(runner, enc)
    doubled.run(runner, enc)
    handle.remove()
    torch.testing.assert_close(seen[1] - 0.3, (seen[0] - 0.3) / 2)
    assert downstream._rows(held.scale, 1) is held.scale
