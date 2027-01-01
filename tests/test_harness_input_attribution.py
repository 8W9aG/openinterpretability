"""Integrated gradients at a pole's peak (harness/input_attribution.py)."""

import pytest

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.input_attribution import input_attribution
from tests.conftest import FakeTokenizer
from tests.test_input_attribution import TEXT, example, peak_pole


def test_steps_double_until_the_cap_when_the_sum_never_converges(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    pole = peak_pole(runner, 1, 7)
    examples = [example(runner, t, 1, 7, pole) for t in (TEXT, "hgfedcba", "aabbccdd")]
    result = input_attribution(runner, examples, 1, 7, pole, steps=1, max_steps=4, tolerance=1e-9)
    assert result.examples  # some examples have a gap to attribute
    assert all(r.steps == 4 and not r.converged for r in result.examples)  # 1, then 2, then 4


def test_attribution_needs_a_tokenizer(toy_model):
    runner = NeuronHookRunner(toy_model, None)
    with pytest.raises(ValueError, match="^input_attribution requires a tokenizer$"):
        input_attribution(runner, [], 0, 0, "positive")


def test_converged_attribution_handles_fixed_grid_and_exact_tolerance(monkeypatch):
    from types import SimpleNamespace

    import torch

    from openinterpretability.harness.patching import input_attribution as ia

    runner = SimpleNamespace(model=SimpleNamespace())
    ids = torch.tensor([[1, 2, 3]])
    baseline = torch.zeros(4)
    seen = []

    def fake_ig(_r, _ids, _l, _n, _p, _b, *, steps, batch_size, keep_first, alphas=None):
        seen.append((steps, alphas))
        return torch.tensor([0.0, 0.5, 0.5])

    monkeypatch.setattr(ia, "stream_rows", lambda _r, _seq, rows, logits=False: rows)
    monkeypatch.setattr(ia, "integrated_gradients", fake_ig)

    # When steps * 2 > max_steps, the single midpoint grid (alphas=None) runs once.
    s_fixed = ia._Settings(
        steps=2, max_steps=2, tolerance=0.1, top_k=2, near=1, batch_size=4, skip_first=False
    )
    attr, used = ia._converged_attribution(runner, ids, (0, 0, "positive"), baseline, 1.0, s_fixed)
    assert used == 2 and seen == [(2, None)]
    assert float(attr.sum()) == pytest.approx(1.0)

    # Exact tolerance boundary (abs(sum - 1.0) == tolerance) stops without doubling.
    grid_calls = []

    def fake_eval(_r, _ids, _args, _base, alphas, _rows, _keep):
        grid_calls.append(alphas.tolist())
        # end + interior = 1.75 => attr = 1.75 / 2 = 0.875 => |0.875 - 1.0| == 0.125 exactly.
        return torch.tensor([0.0, 0.5, 0.375])

    monkeypatch.setattr(ia, "_eval_grid", fake_eval)
    s_exact = ia._Settings(
        steps=2, max_steps=8, tolerance=0.125, top_k=2, near=1, batch_size=4, skip_first=False
    )
    attr2, used2 = ia._converged_attribution(
        runner, ids, (0, 0, "positive"), baseline, 1.0, s_exact
    )
    assert used2 == 2 and len(grid_calls) == 2
    assert float(attr2.sum()) == pytest.approx(0.875)


def test_input_attribution_rounds_mean_distance_and_reports_agreement(toy_model, monkeypatch):
    import labinacan.progress as progress_mod
    import torch

    from openinterpretability.core.analysis.attribution import ContextExample
    from openinterpretability.harness.patching import input_attribution as ia

    # _distance_shares divides weighted distance by total weight, not multiplies.
    shares, mean_dist = ia._distance_shares(torch.tensor([2.0, 2.0]))
    assert shares[:2] == [pytest.approx(0.5), pytest.approx(0.5)]
    assert mean_dist == pytest.approx(0.5)
    assert ia._settings(8, 32, 0.1, 5, 4, batch_size=1, skip_first=False).batch_size == 1

    runner = NeuronHookRunner(toy_model, FakeTokenizer())
    ctx = ContextExample(
        example=0,
        peak_token="a",
        tokens=3,
        steps=2,
        converged=True,
        completeness_error=0.0,
        top=[],
    )
    converged = ([0.1, 0.2, 0.7], [0.2, 0.1, 0.7], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.2345)
    seen_settings = []
    seen_progress = []

    class FakeProgress:
        def __init__(self, label, total):
            seen_progress.append((label, total))

        def step(self):
            pass

    def fake_attr(_runner, _n, _ex, _args, _base, settings):
        seen_settings.append(settings)
        return ctx, converged

    monkeypatch.setattr(progress_mod, "Progress", FakeProgress)
    monkeypatch.setattr(ia, "_attribute_example", fake_attr)
    res = input_attribution(runner, [example(runner, "abc", 0, 0, "positive")], 0, 0, "positive")
    assert res.mean_distance == 1.23
    expected_agree = round(ia._agreement([0.1, 0.2, 0.7], [0.2, 0.1, 0.7]), 4)
    assert res.ablation_agreement == expected_agree
    assert res.ablation_agreement != round(expected_agree)
    assert seen_settings[0].top_k == 5
    assert seen_settings[0].skip_first is False
    assert seen_progress == [("examples attributed", 1)]


def test_integrated_gradients_uses_positive_midpoint_grid(monkeypatch):
    from types import SimpleNamespace

    import torch

    from openinterpretability.harness.patching import input_attribution as ia

    seen_points = []

    def fake_pole_values(_runner, _ids, _layer, _neuron, _pole, edit):
        emb = torch.tensor([[[1.0, 1.0], [2.0, 2.0]]])
        point = edit(emb)
        seen_points.append(point.detach().clone())
        # Non-linear quadratic output makes gradient depend on the sign of alpha.
        return (point**2).sum(-1)

    monkeypatch.setattr(ia, "_pole_values", fake_pole_values)
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        model=SimpleNamespace(dtype=torch.float32, parameters=lambda: ()),
    )
    attr = ia.integrated_gradients(
        runner, torch.tensor([[1, 2]]), 0, 0, "positive", torch.zeros(2), steps=1
    )
    # With steps=1 and baseline=0, midpoint alpha is +0.5 so position 1 is 0.5 * [2, 2] = [1, 1].
    torch.testing.assert_close(seen_points[0][0, 1], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(attr, torch.tensor([0.0, 8.0]))
