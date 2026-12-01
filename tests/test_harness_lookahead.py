"""Exact unit tests for ``harness/lookahead.py``."""

from __future__ import annotations

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.lookahead import output_token_projection


def test_output_token_projection_defaults_to_ten_and_casts_direction_dtype(toy_model):
    toy_model.lm_head.weight.data = toy_model.lm_head.weight.data.to(torch.float64)
    runner = NeuronHookRunner(toy_model)
    top = output_token_projection(runner, 2, 0, "positive")
    assert len(top) == 10
    direction = runner.neuron_output_direction(2, 0).to(torch.float64)
    expected = (toy_model.lm_head.weight.detach() @ direction).topk(10)
    assert top == list(zip(expected.indices.tolist(), expected.values.tolist(), strict=True))
