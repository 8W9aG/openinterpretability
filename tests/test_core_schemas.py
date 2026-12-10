from types import SimpleNamespace

import pytest

from openinterpretability.core.identifiers import FeatureIdentifier
from openinterpretability.core.profiles import require_unit_profile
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
