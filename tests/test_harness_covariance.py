"""Partner poles that co-activate with the target (harness/covariance.py)."""

import torch

from openinterpretability.harness.readouts.covariance import (
    PartnerSearch,
    _ablation_hook,
    _top_tokens,
)


def test_fewer_than_three_sampled_tokens_give_no_partners():
    search = PartnerSearch(4)
    search.update(torch.tensor([1.0, 2.0]), torch.ones(2, 4))
    assert search.partners(exclude=0, active_threshold=0.5) == []


def test_a_target_that_never_fires_ranks_partners_by_rank_correlation_alone():
    gen = torch.Generator().manual_seed(0)
    acts = torch.randn(200, 4, generator=gen)
    target = acts[:, 2].clamp(min=0)  # moves with neuron 2's positive pole
    search = PartnerSearch(4)
    search.update(target, acts)
    partners = search.partners(exclude=0, active_threshold=1e9, k=3)  # never reached
    assert all(p.coactivation_lift == 1.0 and p.coactivation_lift_lower == 0.0 for p in partners)
    assert all(p.coactive_tokens == 0 for p in partners)
    assert (partners[0].neuron_idx, partners[0].pole) == (2, "positive")


def test_top_tokens_stop_when_the_tokens_run_out():
    strength = torch.tensor([3.0, 2.0, 1.0])
    ids = torch.tensor([7, 7, 9])
    assert _top_tokens(strength, -1.0, ids, lambda t: f"<{t[0]}>") == ["<7>", "<9>"]


def test_log_probs_kl_sum_and_variant_log_probs_boundaries():
    import pytest

    from openinterpretability.harness.readouts.covariance import (
        _kl_sum,
        _log_probs,
        _variant_log_probs,
    )

    logits = torch.randn(2, 3, 4)
    want = torch.log_softmax(logits.float(), dim=-1)
    torch.testing.assert_close(_log_probs(logits.clone()), want)

    with pytest.raises(ValueError):
        _kl_sum(torch.zeros(64, 4), torch.zeros(70, 4))

    seen = []

    class StubRunner:
        def run_with_interventions(self, batch, interventions):
            seen.append((batch, interventions))
            return torch.zeros(batch["input_ids"].shape[0], batch["input_ids"].shape[1], 4)

    enc = {"input_ids": torch.tensor([[1, 2, 3]])}
    out = _variant_log_probs(StubRunner(), enc, [None], {}, 0)
    assert len(out) == 1
    assert seen[0][0]["input_ids"].shape == (1, 3)
    assert seen[0][1] is None


def test_partner_search_rounds_pearson_to_six_decimals():
    search = PartnerSearch(2)
    target = torch.tensor([0.0, 1.0, 2.0, 3.0])
    acts = torch.stack([target, torch.tensor([0.0, 1.0, 1.0, 2.0])], dim=1)
    search.update(target, acts)
    partners = search.partners(exclude=0, active_threshold=1.5, k=2)
    assert partners[0].neuron_idx == 1
    assert partners[0].coactivation_lift == 1.5
    assert partners[0].pearson == 0.948683


def test_ablation_hook_casts_partner_means_to_activation_dtype():
    hook = _ablation_hook(
        neuron_idx=0,
        pole="positive",
        partner_idx=torch.tensor([1]),
        means=torch.tensor([1.5], dtype=torch.float32),
        target=False,
        others=True,
    )
    out = hook(torch.zeros((1, 2, 3), dtype=torch.float16))
    assert out.dtype == torch.float16
    assert out[..., 1].tolist() == [[1.5, 1.5]]
