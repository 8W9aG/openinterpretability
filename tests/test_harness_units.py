"""The unit that an identifier names (harness/units.py)."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.profiles import SuperpositionMember, superposition_id
from openinterpretability.core.schemas import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.harness.units import (
    NeuronUnit,
    attn_implementation,
    head_strength,
    max_strength,
    unit_of,
)

MEMBERS = [SuperpositionMember(neuron_idx=3, weight=1.0)]


@pytest.mark.parametrize(
    ("ident", "profile"),
    [
        (SuperpositionIdentifier(model_name="tiny", layer=1,
                                 superposition_id=superposition_id(MEMBERS)), "superposition"),
        (HeadIdentifier(model_name="tiny", layer=1, head_idx=0), "head"),
        (FeatureIdentifier(model_name="tiny", layer=1, dictionary="tc", feature_idx=5),
         "dictionary"),
    ],
)  # fmt: skip
def test_a_unit_without_its_profile_has_no_defined_strength(ident, profile):
    with pytest.raises(ValueError, match=f"has no {profile} profile, so its strength is undefined"):
        unit_of(ident)


def test_max_strength_reports_first_token_floor_on_one_token_text(toy_runner):
    unit = NeuronUnit(
        NeuronIdentifier(model_name="toy", layer=0, neuron_idx=0, pole="positive"),
        skip_first=True,
    )
    with pytest.raises(
        ValueError,
        match=(
            r"^'a' is one token, and .* is not measured at the first token "
            r"\(it has a first-token floor\), so use two or more$"
        ),
    ):
        max_strength(toy_runner, unit, "a")


def test_head_strength_casts_float64_mean_output_to_float32():
    runner = SimpleNamespace(head_output_weights=lambda layer, idx: torch.eye(2))
    ident = HeadIdentifier(model_name="tiny", layer=0, head_idx=0)
    z = torch.tensor([[3.0, 4.0]], dtype=torch.float32)
    mean = torch.tensor([0.0, 0.0], dtype=torch.float64)
    torch.testing.assert_close(head_strength(runner, ident, z, mean), torch.tensor([5.0]))


def test_attn_implementation_is_eager_for_heads_only():
    head = HeadIdentifier(model_name="tiny", layer=0, head_idx=0)
    neuron = NeuronIdentifier(model_name="tiny", layer=0, neuron_idx=0, pole="positive")
    assert attn_implementation(head) == "eager"
    assert attn_implementation(neuron) is None
