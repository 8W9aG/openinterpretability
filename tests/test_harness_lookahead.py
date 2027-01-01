"""Exact unit tests for ``harness/lookahead.py``."""

from __future__ import annotations

import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.lookahead import output_token_projection


def test_output_token_projection_defaults_to_ten_and_casts_direction_dtype(toy_model):
    toy_model.lm_head.weight.data = toy_model.lm_head.weight.data.to(torch.float64)
    runner = NeuronHookRunner(toy_model)
    top = output_token_projection(runner, 2, 0, "positive")
    assert len(top) == 10
    direction = runner.neuron_output_direction(2, 0).to(torch.float64)
    expected = (toy_model.lm_head.weight.detach() @ direction).topk(10)
    assert top == list(zip(expected.indices.tolist(), expected.values.tolist(), strict=True))


def _profile(clean, ablated, **kwargs):
    """Profile an ablation that changes next-token logits ``clean`` into ``ablated``."""
    from types import SimpleNamespace

    from openinterpretability.harness.readouts.lookahead import ablation_profile

    runner = SimpleNamespace(
        encode=lambda p: {"input_ids": torch.tensor([[0]])},
        run_with_interventions=lambda enc, **kw: (ablated if kw else clean).view(1, 1, -1),
        tokenizer=None,
    )
    return ablation_profile(runner, "hi", {"interventions": {}}, **kwargs)


def test_one_token_loss_measures_as_lookahead():
    # Under protocol 0.12 the share was at most 0.5, so this unit could not pass (#15528).
    clean = torch.zeros(100)
    clean[7] = 3.0
    profile = _profile(clean, torch.zeros(100))
    assert profile.is_lookahead
    assert profile.target_upcoming_tokens == ["7"]
    assert profile.kl_divergence > 1e-3


def test_loss_spread_over_many_tokens_measures_as_retrospective():
    clean = torch.zeros(100)
    clean[:50] = 2.0  # 50 tokens lose the same amount: the top 10 hold 0.2 of the loss.
    profile = _profile(clean, torch.zeros(100))
    assert profile.kl_divergence > 1e-3
    assert not profile.is_lookahead
    assert len(profile.target_upcoming_tokens) == 10


def test_concentration_is_the_share_of_the_probability_lost():
    clean = torch.zeros(100)
    clean[:20] = 2.0  # 20 equal losses: the top 10 hold half the loss, the top 5 a quarter.
    ablated = torch.zeros(100)
    assert _profile(clean, ablated, concentration_threshold=0.49).is_lookahead
    assert not _profile(clean, ablated, concentration_threshold=0.51).is_lookahead
    assert _profile(clean, ablated, k=5, concentration_threshold=0.24).is_lookahead
    assert not _profile(clean, ablated, k=5, concentration_threshold=0.26).is_lookahead


def test_small_kl_is_retrospective_however_concentrated():
    clean = torch.zeros(100)
    clean[7] = 0.01
    profile = _profile(clean, torch.zeros(100))
    assert profile.kl_divergence < 1e-3
    assert not profile.is_lookahead
    assert _profile(clean, torch.zeros(100), kl_threshold=0.0).is_lookahead


def test_no_change_has_zero_concentration():
    same = torch.zeros(100)
    profile = _profile(same, same, kl_threshold=0.0, concentration_threshold=0.0)
    assert profile.kl_divergence == 0.0
    assert profile.is_lookahead  # 0.0 >= 0.0: the share is 0, not NaN
    assert profile.target_upcoming_tokens == []
