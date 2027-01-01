"""Causal metric helpers in ``harness.causal``: unresolved claims and pairs of unequal length."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.heads import head_write_norms
from openinterpretability.harness.hooks import NeuronHookRunner, pole_strength
from openinterpretability.harness.patching import causal
from tests.conftest import FakeTokenizer

IDENT = SimpleNamespace(layer=1, pole="positive", neuron_idx=3, head_idx=1)


@pytest.fixture
def runner(tiny_gpt2):
    return NeuronHookRunner(tiny_gpt2, FakeTokenizer())


def test_a_lookahead_claim_with_no_single_token_target_has_no_weights(runner):
    lookahead = SimpleNamespace(is_lookahead=True, target_upcoming_tokens=["ab", "cde"])
    assert causal.claimed_token_weights(SimpleNamespace(lookahead=lookahead), runner) is None


def test_neuron_changes_of_unequal_lengths_compare_the_last_tokens(runner):
    positions, position, change = causal._neuron_changes(runner, IDENT, "abcd", "abc")
    assert (positions, position) == ("last", -1)
    b, c = (
        pole_strength(runner.layer_activations(t, [1])[1][0], "positive") for t in ("abcd", "abc")
    )
    assert torch.allclose(change, (b[-1] - c[-1]).abs())


def test_head_changes_of_unequal_lengths_compare_the_last_tokens(runner):
    positions, position, change = causal._head_changes(runner, IDENT, "abcd", "abc")
    assert (positions, position) == ("last", -1)
    z_b, z_c = (runner.head_outputs(t, 1)[0].float() for t in ("abcd", "abc"))
    assert change.shape == (2,)
    assert torch.allclose(change, head_write_norms(runner, 1, z_b[-1] - z_c[-1]))


def test_pair_setup_skips_a_pair_whose_change_equals_min_change():
    setup = causal._PairSetup(
        ident=SimpleNamespace(index=1),
        changes=lambda _b, _c: ("all", 0, torch.tensor([0.5, 0.25])),
        patch=lambda *_a, **_k: pytest.fail("skipped pair must not be patched"),
        claimed=None,
        min_change=0.25,
        null_neurons=1,
        freeze_downstream=True,
        direct_effect=False,
    )
    pair = SimpleNamespace(base_prompt="a", counterfactual_prompt="b")
    assert setup.patched((0, pair)) is None
