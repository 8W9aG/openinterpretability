"""Unit wiring from the weights (openinterpretability/harness/readouts/wiring.py): edge cases."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.exceptions import ArchitectureNotSupportedError
from openinterpretability.core.schemas import FeatureIdentifier
from openinterpretability.harness.features import scan_feature
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.readouts.wiring import (
    _attn_read_point,
    _fold,
    _read_vectors,
    _top,
    parallel_residual,
    target_of,
    weight_wiring,
)
from openinterpretability.harness.units import FeatureUnit
from tests.conftest import FakeTokenizer
from tests.test_feature_audit import TEXTS, spec  # noqa: F401  (fixture)


def test_a_unit_of_an_unknown_kind_has_no_wiring(toy_runner):
    class Unknown:
        pass

    with pytest.raises(TypeError, match="no wiring for Unknown"):
        target_of(toy_runner, Unknown())


def test_a_model_without_attention_norms_has_no_attention_read_point(toy_runner):
    with pytest.raises(ArchitectureNotSupportedError, match="norm before attention"):
        _attn_read_point(toy_runner, 0)


def test_a_latent_on_the_mlp_output_reads_only_its_own_layers_neurons(tiny_gpt2, spec):  # noqa: F811
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    ident = FeatureIdentifier(model_name="tiny-gpt2", layer=1, dictionary="tiny-tc", feature_idx=5)
    on_output = replace(spec, kind="sae", input_site="mlp_out")
    profile = scan_feature(runner, TEXTS, ident, on_output, k=2).profile
    unit = FeatureUnit(ident, profile)
    assert target_of(runner, unit).site == "mlp_out"
    wiring = weight_wiring(runner, unit, k=5)
    assert {e.layer for e in wiring.upstream_neurons} == {1}  # the MLP it reads, only
    assert not wiring.upstream_heads  # no head writes into the MLP's output


def test_feature_target_mlp_in_folds_norm_gain_and_casts_to_norm_dtype(tiny_gpt2, spec):  # noqa: F811
    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    ident = FeatureIdentifier(model_name="tiny-gpt2", layer=1, dictionary="tiny-tc", feature_idx=5)
    on_input = replace(spec, input_site="mlp_in")
    profile = scan_feature(runner, TEXTS, ident, on_input, k=2).profile
    unit = FeatureUnit(ident, profile)
    norm = runner.mlp_norm(1)
    assert norm is not None
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(1.5, 4.5, norm.weight.numel()))
    norm.to(dtype=torch.float64)
    target = target_of(runner, unit)
    raw = unit.dictionary(runner).w_enc[:, 5].float()[None]
    assert torch.allclose(target.reads["in"], _fold(norm, raw, gain=True))
    assert not torch.allclose(target.reads["in"], _fold(norm, raw, gain=False))
    assert target.strength is not None
    x = torch.randn(1, 3, tiny_gpt2.config.n_embd, dtype=torch.float32)
    out = target.strength(x)
    assert out.shape == (1, 3)
    assert out.dtype == torch.float32


def test_parallel_residual_recognises_model_type_without_flag():
    gptj = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(model_type="gptj")))
    gpt2 = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(model_type="gpt2")))
    assert parallel_residual(gptj) is True
    assert parallel_residual(gpt2) is False


def test_read_vectors_preserves_sign_for_vector_read_and_norm_for_subspace():
    vec = _read_vectors(torch.tensor([[1.0, 0.0]]), torch.tensor([[-2.0, 0.0], [3.0, 0.0]]))
    assert torch.allclose(vec, torch.tensor([-2.0, 3.0]))
    sub = _read_vectors(torch.eye(2), torch.tensor([[-3.0, 4.0]]))
    assert torch.allclose(sub, torch.tensor([5.0]))


def test_top_breaks_ties_in_input_order():
    edges = _top("mlp_neuron", [(0, torch.ones(32, 1))], [""], k=10)
    assert [e.index for e in edges] == list(range(10))
