"""Which records' dictionaries must be on the allow-list (reproduce_policy.py)."""

from openinterpretability.core.identifiers import FeatureIdentifier
from openinterpretability.core.profiles import DictionaryProfile
from openinterpretability.harness.dictionaries import LOCAL_REVISION
from openinterpretability.reproduction.reproduce_policy import (
    missing_local_weights_note,
    preset_dictionary,
)


def test_a_record_with_no_dictionary_profile_has_no_dictionary_to_check(record):
    assert record.submission.identifier.kind == "mlp_neuron_pole"
    assert preset_dictionary(record)
    feature = FeatureIdentifier(
        model_name="openai-community/gpt2", layer=8, dictionary="not-a-preset", feature_idx=5
    )
    sub = record.submission.model_copy(update={"identifier": feature, "dictionary_profile": None})
    assert preset_dictionary(record.model_copy(update={"submission": sub}))


def test_missing_local_weights_note_reports_only_absent_local_files(tmp_path, record):
    assert missing_local_weights_note(record) is None
    weights = tmp_path / "layer_0.safetensors"
    weights.write_bytes(b"")
    present = DictionaryProfile(
        kind="spd", repo=str(tmp_path), revision=LOCAL_REVISION, path="layer_0.safetensors",
        input_site="mlp_hidden", activation="causal_importance", n_features=2, density=0.5,
        tokens=1,
    )  # fmt: skip
    sub_present = record.submission.model_copy(update={"dictionary_profile": present})
    assert missing_local_weights_note(record.model_copy(update={"submission": sub_present})) is None

    absent = present.model_copy(update={"path": "layer_8.safetensors"})
    sub_absent = record.submission.model_copy(update={"dictionary_profile": absent})
    assert missing_local_weights_note(record.model_copy(update={"submission": sub_absent})) == (
        f"local dictionary weights {tmp_path / 'layer_8.safetensors'} are not present here"
    )
