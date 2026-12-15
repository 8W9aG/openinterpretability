"""Tests of arm G, the written keyed neurons (#13278)."""

from __future__ import annotations

import json

import torch

from openinterpretability.fix import family as ff
from openinterpretability.fix import written as fw
from openinterpretability.patches.apply import applied
from tests.conftest import VOCAB
from tests.test_fix_plan import LAYOUT, runner  # noqa: F401  (the fixture, used by name)


def test_key_direction_balances_multiple_negative_groups():
    pos = torch.tensor([[4.0, 0.0], [2.0, 0.0]])  # mean [3, 0]
    neg_a = torch.tensor([[1.0, 2.0]])
    neg_b = torch.tensor([[1.0, -2.0], [1.0, -2.0]])  # group means average to [1, 0]
    w = fw.key_direction(pos, [neg_a, neg_b])
    torch.testing.assert_close(w, torch.tensor([1.0, 0.0]))
    assert abs(float(w.norm()) - 1.0) < 1e-6


def test_key_params_scales_by_median_active_excess_and_floors_dead_or_tiny():
    pos = torch.tensor([[3.0, 0.0], [5.0, 0.0], [7.0, 0.0]])
    neg_a = torch.tensor([[1.0, 0.0]] * 20)
    neg_b = torch.tensor([[0.0, 0.0]] * 20)
    w, b = fw.key_params(pos, [neg_a, neg_b], share=0.05)
    # threshold = 1.0, excess = [2, 4, 6], median = 4.0 -> (p @ w + b) = [0.5, 1.0, 1.5]
    torch.testing.assert_close(pos @ w + b, torch.tensor([0.5, 1.0, 1.5]))
    assert torch.relu(neg_a @ w + b).max().item() == 0.0

    # No active positives -> step falls back to 1.0 (not MIN_STEP)
    neg_spread = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])  # mean 0, max 1.0
    w_dead, b_dead = fw.key_params(torch.tensor([[0.5, 0.0]]), [neg_spread], share=0.0)
    torch.testing.assert_close(w_dead, torch.tensor([1.0, 0.0]))
    assert b_dead == -1.0

    # Tiny active excess -> floored at MIN_STEP
    tiny = torch.tensor([[1.0 + 1e-5, 0.0]])
    w_tiny, b_tiny = fw.key_params(tiny, [neg_a], share=0.0)
    torch.testing.assert_close(w_tiny, torch.tensor([1.0 / fw.MIN_STEP, 0.0]))
    assert b_tiny == -1.0 / fw.MIN_STEP


def test_value_direction_with_and_without_copied_tokens():
    unembed = torch.tensor([[3.0, 0.0], [0.0, 4.0], [0.0, 0.0]])
    plain = fw.value_direction(unembed, 0, [], scale=5.0)
    torch.testing.assert_close(plain, torch.tensor([5.0, 0.0]))

    contrast = fw.value_direction(unembed, 0, [1, 2], scale=10.0)
    # [3, 0] - mean([0, 4], [0, 0]) = [3, -2], norm = sqrt(13)
    want = torch.tensor([3.0, -2.0]) / (13.0**0.5) * 10.0
    torch.testing.assert_close(contrast, want)
    assert fw.value_direction(unembed, 0, []).norm().item() == fw.SCALE


def test_fit_written_writes_one_neuron_per_unit_and_patch_applies(runner, tmp_path):  # noqa: F811
    train = [
        ff.Item("ab has", "y", "x"),
        ff.Item("ac has", "y", "z"),
        ff.Item("de has", "w", "x"),
        ff.Item("df has", "w", "x"),
    ]
    retain = [ff.Item(f"q{c} has", "q", "q") for c in "bcd"]
    family = ff.Family(train, [], retain)
    windows = torch.randint(1, VOCAB, (6, 8))
    fit = fw.fit_written(runner, family, LAYOUT, windows, scale=8.0)
    ((hook_out, w_in, b_in, w_out),) = fit.ops
    assert fit.arm == "G" and fit.kind == "written" and hook_out == "blocks.0.mlp.hook_out"
    assert w_in.shape == (2, 32) and b_in.shape == (2,) and w_out.shape == (32, 2)
    assert fit.settings == {"layer": 0, "units": 2, "scale": 8.0}
    torch.testing.assert_close(w_out.norm(dim=0), torch.tensor([8.0, 8.0]))
    # Other training units act as negatives, so unit "y" differs from a single-unit fit.
    solo = fw.fit_written(runner, ff.Family(train[:2], [], retain), LAYOUT, windows, scale=8.0)
    assert not torch.allclose(w_in[1], solo.ops[0][1][0])

    path = tmp_path / "g.json"
    path.write_text(json.dumps(ff.draft(fit, "m@abc", family)))
    patch, ops = ff.checked(path, runner.model)
    assert [op.type for op in patch.ops] == ["add_neurons"]
    assert patch.ops[0].targets == [hook_out] and patch.ops[0].params["act"] == "relu"
    ids, mask, last = ff.encode(runner.tokenizer, [i.prompt for i in train], "cpu")
    with torch.no_grad():
        base = runner.model(input_ids=ids, attention_mask=mask).logits
        with applied(runner.model, ops):
            fixed = runner.model(input_ids=ids, attention_mask=mask).logits
    rows = torch.arange(len(train))
    assert not torch.allclose(fixed[rows, last], base[rows, last])


def test_fit_written_handles_single_unit_and_empty_retain(runner):  # noqa: F811
    train = [ff.Item("ab has", "y", "x"), ff.Item("ac has", "y", "x")]
    fit = fw.fit_written(runner, ff.Family(train, [], []), LAYOUT, torch.randint(1, VOCAB, (4, 8)))
    ((hook_out, w_in, b_in, w_out),) = fit.ops
    assert hook_out == "blocks.0.mlp.hook_out"
    assert w_in.shape == (1, 32) and b_in.shape == (1,) and w_out.shape == (32, 1)
    assert fit.settings == {"layer": 0, "units": 1, "scale": fw.SCALE}
    torch.testing.assert_close(w_out.norm(dim=0), torch.tensor([fw.SCALE]))
