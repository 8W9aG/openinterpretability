"""A unit's wiring by attribution (openinterpretability/harness/readouts/wiring_activations.py)."""

from dataclasses import replace

import pytest

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.schemas import FeatureIdentifier, NeuronIdentifier
from openinterpretability.harness.features import scan_feature
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.wiring_activations import activation_wiring
from openinterpretability.harness.units import FeatureUnit, NeuronUnit, peak_strength
from tests.conftest import FakeTokenizer
from tests.test_feature_audit import TEXTS, spec  # noqa: F401  (fixture)
from tests.test_wiring import head


def test_a_head_needs_attention_that_the_first_layer_supports_too(tiny_gpt2):
    # Without layer 0's q/k/v projection, the model's attention is not supported, but the
    # head on layer 1 still has a target.
    del tiny_gpt2.transformer.h[0].attn.c_attn
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    with pytest.raises(
        ArchitectureNotSupportedError, match="^a head's wiring needs supported attention$"
    ):
        activation_wiring(runner, head(1, 0), ["hello"], threshold=0.0)


def test_activation_wiring_continues_after_non_firing_batch_and_respects_k(tiny_gpt2):
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    prompts = ["alpha beta", "gamma delta epsilon zeta"]
    # Pick a layer-1 neuron with distinct peaks so batch 0 misses and batch 1 fires.
    chosen = None
    for idx in range(tiny_gpt2.config.n_embd * 4):
        unit = NeuronUnit(
            NeuronIdentifier(model_name="tiny-gpt2", layer=1, neuron_idx=idx, pole="positive")
        )
        p0 = peak_strength(runner, unit, prompts[0])
        p1 = peak_strength(runner, unit, prompts[1])
        if p0 is not None and p1 is not None and p1 > p0 + 1e-4:
            chosen = (unit, (p0 + p1) / 2.0)
            break
    assert chosen is not None
    unit, threshold = chosen
    wiring = activation_wiring(
        runner, unit, [prompts[0], prompts[1], prompts[1]], threshold=threshold, k=1, batch_size=1
    )
    assert wiring is not None
    assert wiring.prompts == 2
    assert len(wiring.upstream_neurons) == 1
    assert wiring.upstream_neurons[0].channels == {}
    assert wiring.upstream_heads is not None
    assert len(wiring.upstream_heads) == 1
    assert wiring.upstream_heads[0].channels == {}
    # A layer-0 neuron has layer-1 downstream neurons and heads; check k and unnamed channels.
    layer0 = NeuronUnit(
        NeuronIdentifier(model_name="tiny-gpt2", layer=0, neuron_idx=0, pole="positive")
    )
    down = activation_wiring(runner, layer0, prompts, threshold=0.0, k=1, batch_size=2)
    assert down is not None
    assert len(down.downstream_neurons) == 1
    assert down.downstream_neurons[0].channels == {}
    assert down.downstream_heads is not None
    assert len(down.downstream_heads) == 1
    default_down = activation_wiring(runner, layer0, prompts, threshold=0.0, batch_size=2)
    assert default_down is not None
    assert len(default_down.downstream_neurons) == 10


def test_activation_wiring_reads_mlp_out_feature_site(tiny_gpt2, spec):  # noqa: F811
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    ident = FeatureIdentifier(model_name="tiny-gpt2", layer=1, dictionary="tiny-tc", feature_idx=5)
    on_output = replace(spec, kind="sae", input_site="mlp_out")
    profile = scan_feature(runner, TEXTS, ident, on_output, k=2).profile
    unit = FeatureUnit(ident, profile)
    wiring = activation_wiring(runner, unit, TEXTS[:2], threshold=0.0, k=3)
    assert wiring is not None
    assert wiring.prompts == 2
    assert {e.layer for e in wiring.upstream_neurons} == {1}


def test_activation_wiring_excludes_same_layer_heads_for_parallel_residual(tiny_gpt2):
    tiny_gpt2.config.use_parallel_residual = True
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    unit = NeuronUnit(
        NeuronIdentifier(model_name="tiny-gpt2", layer=1, neuron_idx=0, pole="positive")
    )
    wiring = activation_wiring(runner, unit, ["alpha beta", "gamma delta"], threshold=0.0, k=10)
    assert wiring is not None
    assert wiring.upstream_heads is not None
    assert wiring.upstream_heads
    assert all(e.layer == 0 for e in wiring.upstream_heads)
