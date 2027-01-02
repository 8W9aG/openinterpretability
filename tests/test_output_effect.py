"""A neuron-pole or latent hypothesis must state its output effect (#3211)."""

import click
import pytest

from openinterpretability import cli  # noqa: F401 (cli first: import order)
from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    ProposerAgent,
)
from openinterpretability.cli.auditing import cli_submission  # noqa: F401 (cli first: import order)
from openinterpretability.core.analysis.steering import OUTPUT_EFFECT_KINDS, require_output_effect
from openinterpretability.core.identifiers import (
    FeatureIdentifier,
    HeadIdentifier,
    NeuronIdentifier,
)
from openinterpretability.core.schemas import NeuronAuditSubmission

POLE = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")
HEAD = HeadIdentifier(model_name="toy", layer=1, head_idx=0)


def draft(effect=None):
    pair = CounterfactualDraft(base_prompt="aaaa", counterfactual_prompt="abcd",
                               expected_delta=0.5, rationale="r")  # fmt: skip
    return HypothesisDraft(explanation="Fires on repeated letters.", activating_tokens=["a"],
                           mechanism="retrospective", counterfactuals=[pair] * 3,
                           output_effect=effect)  # fmt: skip


def test_the_kinds_that_need_an_effect_are_poles_and_latents():
    assert OUTPUT_EFFECT_KINDS == ("mlp_neuron_pole", "dictionary_feature")
    assert POLE.kind in OUTPUT_EFFECT_KINDS and HEAD.kind not in OUTPUT_EFFECT_KINDS


@pytest.mark.parametrize("effect", [None, "", "  \n"])
def test_a_pole_draft_without_an_effect_is_refused(effect):
    with pytest.raises(ValueError, match=r"^The hypothesis for .* has no output_effect\. "):
        require_output_effect(POLE, effect)


def test_a_latent_draft_without_an_effect_is_refused():
    latent = FeatureIdentifier(model_name="toy", layer=1, dictionary="d", feature_idx=7)
    with pytest.raises(ValueError, match="no output_effect"):
        require_output_effect(latent, None)


def test_a_head_draft_needs_no_effect_and_a_pole_draft_with_one_passes():
    assert require_output_effect(HEAD, None) is None
    assert require_output_effect(POLE, "Writes more repeated letters.") is None


def test_the_submission_records_the_effect_and_an_old_record_has_none():
    sub = ProposerAgent("openai/test").build_submission(POLE, draft("Writes more a."))
    assert sub.output_effect == "Writes more a."
    data = sub.model_dump(mode="json")
    del data["output_effect"]
    assert NeuronAuditSubmission.model_validate(data).output_effect is None


def refuse_build(*_a, **_k):
    raise AssertionError("built a submission from a draft with no output effect")


def test_submit_refuses_a_pole_draft_without_an_effect(monkeypatch):
    monkeypatch.setattr(cli_submission, "build_submission", refuse_build)
    evidence = type("Evidence", (), {"identifier": POLE})()
    with pytest.raises(click.UsageError, match="no output_effect"):
        cli_submission.write_submission(None, draft(), None, evidence, None, None)


def test_a_sister_study_copies_the_sisters_effect_without_the_check(monkeypatch):
    built = []

    def sister(_file, _ident, d):
        return "SISTER", d

    def stop(_agent, d, *_a):
        built.append(d)
        raise RuntimeError("stop")

    monkeypatch.setattr(cli_submission, "sister_draft", sister)
    monkeypatch.setattr(cli_submission, "build_submission", stop)
    evidence = type("Evidence", (), {"identifier": POLE})()
    with pytest.raises(RuntimeError, match="stop"):
        cli_submission.write_submission(None, draft(), None, evidence, None, None)
    assert built == [draft()]
