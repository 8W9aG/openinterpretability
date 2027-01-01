"""Activation patching: the logit-difference metric and refused prompt shapes."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.exceptions import ShapeMismatchError
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.patching.patcher import (
    ActivationPatcher,
    logit_diff_metric,
    metric_change,
    token_logit_metric,
)

CLEAN = torch.tensor([[1, 5, 7, 2, 9]])
CORRUPT = torch.tensor([[1, 5, 3, 2, 4]])


@pytest.fixture
def runner(toy_model):
    return NeuronHookRunner(toy_model)


def test_logit_diff_is_the_batch_mean_of_one_logit_minus_another():
    logits = torch.zeros(2, 3, 5)
    logits[0, -1, 1], logits[0, -1, 2] = 4.0, 1.0
    logits[1, -1, 1], logits[1, -1, 2] = 2.0, 3.0
    assert float(logit_diff_metric(1, 2)(logits)) == pytest.approx(1.0)


def test_patch_many_takes_one_source_and_one_target(runner):
    effect = metric_change(token_logit_metric(3))
    two = torch.cat([CLEAN, CORRUPT])
    with pytest.raises(ValueError, match=r"^patch_many takes one source and one target prompt$"):
        ActivationPatcher(runner).patch_many(two, CORRUPT, 1, [0], "positive", effect=effect)


def test_patch_many_at_every_position_needs_prompts_of_one_length(runner):
    effect = metric_change(token_logit_metric(3))
    with pytest.raises(
        ShapeMismatchError,
        match=(
            r"^source \(1, 5\) and target \(1, 3\) differ in sequence length; "
            r"use positions='last' or align the prompts\.$"
        ),
    ):
        ActivationPatcher(runner).patch_many(
            CLEAN, CORRUPT[:, :3], 1, [0], "positive", effect=effect
        )


def test_resample_ablation_scores_every_source_with_a_given_metric(runner):
    metric = token_logit_metric(3)
    pole = SimpleNamespace(layer=1, neuron_idx=4, pole="positive")
    patcher = ActivationPatcher(runner)
    result = patcher.resample_ablation(CLEAN, [CORRUPT], pole, metric=metric)
    expected = patcher.patch(CORRUPT, CLEAN, pole, metric=metric)
    (only,) = result.per_source
    assert only.metric_delta == pytest.approx(expected.metric_delta)
    assert only.baseline_metric == pytest.approx(
        float(metric(runner.run_with_interventions(CLEAN)))
    )


def test_normalised_exact_eps_and_logit_direction_moves_to_device():
    from openinterpretability.harness.patching.patcher import _normalised, logit_direction_metric

    assert _normalised(1.0, 0.0, 1e-6, eps=1e-6) == pytest.approx(1e6)
    meta = torch.empty(1, 2, 3, device="meta")
    assert logit_direction_metric(torch.tensor([1.0, 0.0, -1.0]))(meta).device.type == "meta"


def test_patch_many_defaults_positions_and_stream_rows(monkeypatch):
    from openinterpretability.harness.patching import patcher as patcher_mod

    stream_calls = []

    def fake_stream_rows(runner, seq, want, *, logits):
        stream_calls.append((seq, want, logits))
        return want

    monkeypatch.setattr(patcher_mod, "stream_rows", fake_stream_rows)
    seen_acts = []
    seen_frozen = []

    class StubRunner:
        n_layers = 2

        def layer_activations(self, inputs, layers):
            return {layers[0]: torch.full((1, inputs.shape[1], 2), 9.0)}

        def encode(self, inputs):
            return {"input_ids": inputs}

        def run_with_interventions(
            self, encoded, neuron_interventions=None, output_interventions=None, *_heads
        ):
            seen_frozen.append(bool(output_interventions))
            if neuron_interventions and 0 in neuron_interventions:
                out = neuron_interventions[0](torch.ones(1, encoded["input_ids"].shape[1], 2))
                if out is not None:
                    seen_acts.append(out.clone())
            return torch.zeros(encoded["input_ids"].shape[0], encoded["input_ids"].shape[1], 4)

    p = ActivationPatcher(StubRunner())
    src = torch.tensor([[1, 2, 3, 4]])
    tgt = torch.tensor([[5, 6, 7, 8]])
    p.patch_many(src, tgt, 0, [0], "positive", effect=lambda a, b: 0.0)
    assert stream_calls[-1] == (4, 8, True)
    assert not any(seen_frozen)
    assert seen_acts[-1][0, :, 0].tolist() == [9.0, 9.0, 9.0, 9.0]

    p.patch_many(src, tgt, 0, [0], "positive", effect=lambda a, b: 0.0, positions="last")
    assert seen_acts[-1][0, :, 0].tolist() == [1.0, 1.0, 1.0, 9.0]


def test_resample_ablation_defaults_positions_freeze_and_target_argmax(monkeypatch):
    logits = torch.zeros(1, 4, 5)
    logits[0, 0, 0] = 10.0
    logits[0, 1, 1] = 10.0
    logits[0, 2, 2] = 10.0
    logits[0, 3, 4] = 10.0
    stub = SimpleNamespace(run_with_interventions=lambda target: logits)
    patcher = ActivationPatcher(stub)
    calls = []

    def fake_patch(src, target, neuron, *, metric, positions, freeze_downstream, direct_effect):
        calls.append((metric, positions, freeze_downstream))
        assert direct_effect is False
        return SimpleNamespace(metric_delta=0.0, recovery=0.0)

    monkeypatch.setattr(patcher, "patch", fake_patch)
    patcher.resample_ablation(
        "t", ["s"], SimpleNamespace(layer=0, neuron_idx=0, pole="positive"), freeze_downstream=True
    )
    metric, positions, freeze = calls[0]
    assert positions == "last" and freeze is True and metric is not None
    probe = torch.zeros(1, 1, 5)
    probe[0, 0, 4] = 7.0
    assert float(metric(probe)) == pytest.approx(7.0)


def test_patch_default_metric_tracks_final_source_token():
    src_logits = torch.zeros(1, 4, 5)
    src_logits[0, 1, 1] = 10.0  # earlier token peak (must not be picked)
    src_logits[0, -1, 3] = 8.0  # final token peak (default metric target)
    tgt_logits = torch.zeros(1, 4, 5)
    tgt_logits[0, -1, 3] = 2.0

    class StubRunner:
        n_layers = 1

        def run_with_cache(self, _inputs, layers):
            return src_logits, {layers[0]: torch.ones(1, 4, 2)}

        def encode(self, inputs):
            return {"input_ids": inputs}

        def run_with_interventions(
            self, _encoded, neuron_interventions=None, _output_interventions=None, *_heads
        ):
            if neuron_interventions and 0 in neuron_interventions:
                neuron_interventions[0](torch.zeros(1, 4, 2))
            return tgt_logits

    patcher = ActivationPatcher(StubRunner())
    neuron = SimpleNamespace(layer=0, neuron_idx=0, pole="positive")
    result = patcher.patch(
        torch.zeros((1, 4), dtype=torch.long), torch.zeros((1, 4), dtype=torch.long), neuron
    )
    assert result.reference_metric == pytest.approx(8.0)
    assert result.baseline_metric == pytest.approx(2.0)
