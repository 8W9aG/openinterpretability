from types import SimpleNamespace

import pytest

from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
    SuperpositionIdentifier,
)
from openinterpretability.core.profiles import (
    SuperpositionMember,
    require_unit_profile,
    superposition_id,
)
from openinterpretability.core.schemas import AuditRecord


def test_model_validate_reads_a_whole_record_dict(record):
    data = record.model_dump()
    assert AuditRecord.model_validate(data) == record


def test_a_record_without_a_verdict_is_not_self_reviewed(record):
    assert not record.model_copy(update={"verdict": None}).self_reviewed


def test_require_unit_profile_names_missing_dictionary_profile():
    model = SimpleNamespace(
        identifier=FeatureIdentifier(model_name="m", dictionary="d", layer=0, feature_idx=1),
        head_profile=None,
        dictionary_profile=None,
        superposition_profile=None,
    )
    with pytest.raises(
        ValueError,
        match=r"^a dictionary feature needs a dictionary_profile: its dictionary defines strength$",
    ):
        require_unit_profile(model)


def test_require_unit_profile_names_missing_head_and_superposition_profiles():
    head = SimpleNamespace(
        identifier=HeadIdentifier(model_name="m", layer=0, head_idx=1),
        head_profile=None,
        dictionary_profile=None,
        superposition_profile=None,
    )
    with pytest.raises(
        ValueError,
        match=r"^an attention head needs a head_profile: its mean output defines strength$",
    ):
        require_unit_profile(head)
    sup = SimpleNamespace(
        identifier=SuperpositionIdentifier(
            model_name="m", layer=0, superposition_id="0123456789ab"
        ),
        head_profile=None,
        dictionary_profile=None,
        superposition_profile=None,
    )
    with pytest.raises(
        ValueError,
        match=r"^a superposition needs a superposition_profile: its members defines strength$",
    ):
        require_unit_profile(sup)


def test_superposition_id_rounds_scaled_weights_to_six_digits():
    a = [
        SuperpositionMember(neuron_idx=0, weight=1.0),
        SuperpositionMember(neuron_idx=1, weight=0.1234561),
    ]
    b = [
        SuperpositionMember(neuron_idx=0, weight=1.0),
        SuperpositionMember(neuron_idx=1, weight=0.1234564),
    ]
    c = [
        SuperpositionMember(neuron_idx=0, weight=1.0),
        SuperpositionMember(neuron_idx=1, weight=0.1234570),
    ]
    assert superposition_id(a) == superposition_id(b)
    assert superposition_id(a) != superposition_id(c)


def test_require_unit_profile_rejects_unexpected_profiles_with_exact_messages():
    neuron = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
    cases = (
        ("head_profile", "attention heads"),
        ("dictionary_profile", "dictionary features"),
        ("superposition_profile", "superpositions"),
    )
    for field, units in cases:
        model = SimpleNamespace(
            identifier=neuron,
            head_profile=None,
            dictionary_profile=None,
            superposition_profile=None,
        )
        setattr(model, field, object())
        with pytest.raises(ValueError, match=rf"^{field} is only for {units}$"):
            require_unit_profile(model)
