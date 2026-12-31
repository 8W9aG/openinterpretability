"""The readouts that ``audit`` takes after the proposer answers, and their skips."""

from __future__ import annotations

from types import SimpleNamespace

import click
import pytest

from openinterpretability.agents.proposer import HypothesisDraft, ProposerAgent, SelfCheckDraft
from openinterpretability.cli import cli  # noqa: F401  (loads the commands first)
from openinterpretability.cli.auditing.cli_submission import (
    build_submission,
    read_patchscope,
    read_prior_art,
    read_self_check,
    read_specificity,
    read_steering,
    read_wiring,
    write_submission,
)
from openinterpretability.core.runtime.self_check import SelfCheck, SelfCheckReading
from openinterpretability.core.schemas import ActivatingExample, NeuronIdentifier
from tests.test_heads import PROFILE

TOY = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


def _draft(base="a b", counterfactual="a c", self_checks=(), drafts_considered=None):
    pair = {"base_prompt": base, "counterfactual_prompt": counterfactual,
            "expected_delta": 0.5, "rationale": "r"}  # fmt: skip
    return HypothesisDraft(explanation="x", activating_tokens=[], mechanism="retrospective",
                           counterfactuals=[pair] * 3, self_checks=list(self_checks),
                           drafts_considered=drafts_considered)  # fmt: skip


@pytest.fixture
def head_submission(submission):
    data = submission.model_dump(mode="json")
    data["identifier"] = {"kind": "attn_head", "model_name": "toy", "layer": 1, "head_idx": 0}
    data["head_profile"] = PROFILE.model_dump()
    return type(submission).model_validate(data)


def test_a_head_has_no_patchscope_and_no_steering_without_top_examples(toy_runner, head_submission):
    assert read_patchscope(toy_runner, head_submission) is None
    bare = head_submission.model_copy(update={"top_examples": []})
    assert read_steering(toy_runner, bare) is None


def test_a_pole_without_a_tokenizer_has_no_patchscope(toy_model, submission):
    from openinterpretability.harness.hooks import NeuronHookRunner

    runner = NeuronHookRunner(toy_model, None)
    assert read_patchscope(runner, submission.model_copy(update={"identifier": TOY})) is None


def test_a_pole_without_a_maximum_has_no_steering(toy_runner, submission):
    sub = submission.model_copy(update={"identifier": TOY, "max_activation": 0.0})
    assert read_steering(toy_runner, sub) is None


def test_prior_art_says_it_looks_when_turned_on(toy_runner, submission, monkeypatch, capsys):
    monkeypatch.setenv("OPENINTERPRETABILITY_PRIOR_ART", "1")
    sub = submission.model_copy(update={"identifier": TOY})
    assert read_prior_art(toy_runner, sub) == []  # the toy model has no hosted dictionaries
    assert "Looking up prior art on Neuronpedia" in capsys.readouterr().err


def test_specificity_without_a_category_of_the_peak_words_is_skipped(
    toy_runner, submission, monkeypatch
):
    from openinterpretability.corpora import wordnet
    from tests.test_wordnet import FakeLexicon

    monkeypatch.setattr(wordnet, "lexicon", FakeLexicon)
    sub = submission.model_copy(update={"identifier": TOY})  # its peak word is a quote mark
    assert read_specificity(toy_runner, sub, _draft()) is None


def test_wiring_on_an_architecture_without_heads_is_skipped(toy_runner, head_submission, capsys):
    assert read_wiring(toy_runner, head_submission) is None
    assert "Skipping wiring:" in capsys.readouterr().err


def test_a_one_token_counterfactual_of_a_floor_unit_is_a_click_error(toy_runner):
    example = ActivatingExample(text="ab", tokens=["a", "b"], activations=[0.0, 1.0],
                                max_activation=1.0, max_token_index=1)  # fmt: skip
    evidence = SimpleNamespace(
        identifier=TOY, top_examples=[example], activation_histogram=None, provenance=None,
        confounds=None, correlated_neurons=[], vocabulary_lens=None, input_attribution=None,
        head_profile=None, dictionary_profile=None, first_token_floor=True,
        superposition_profile=None, manifold=None,
    )  # fmt: skip
    agent = ProposerAgent("openai/test")
    with pytest.raises(click.ClickException, match="Counterfactual: 'a' is one token"):
        build_submission(agent, _draft(base="a"), toy_runner, evidence)


def test_read_self_check_skips_when_empty_or_unmeasurable(toy_model, toy_runner, submission):
    from openinterpretability.harness.hooks import NeuronHookRunner

    sub = submission.model_copy(update={"identifier": TOY, "max_activation": 1.0})
    checks = [SelfCheckDraft(text="aaaa", predicted_active=True)]
    assert read_self_check(toy_runner, sub, _draft()) is None
    assert (
        read_self_check(
            toy_runner, sub.model_copy(update={"max_activation": 0.0}), _draft(self_checks=checks)
        )
        is None
    )
    assert (
        read_self_check(NeuronHookRunner(toy_model, None), sub, _draft(self_checks=checks)) is None
    )


def test_read_self_check_measures_and_logs(toy_runner, submission, capsys):
    from openinterpretability.core import costs

    costs.reset()
    sub = submission.model_copy(update={"identifier": TOY, "max_activation": 1.0})
    checks = [
        SelfCheckDraft(text="aaaa", predicted_active=True),
        SelfCheckDraft(text="mmm", predicted_active=False),
    ]
    result = read_self_check(toy_runner, sub, _draft(self_checks=checks, drafts_considered=4))
    assert result is not None
    assert len(result.readings) == 2
    assert all(r.measured for r in result.readings)
    assert result.drafts_considered == 4
    assert result.balanced_accuracy is not None
    assert "Re-measuring the proposer's self-check texts" in capsys.readouterr().err
    assert [s.stage for s in costs.measured().stages] == ["self_check"]


def test_write_submission_reports_self_check_and_warnings(
    tmp_path, submission, monkeypatch, capsys
):
    from openinterpretability.cli.auditing import cli_submission
    from openinterpretability.core import costs

    failing_check = SelfCheck(
        scale=4.0,
        activation_threshold=0.25,
        readings=[
            SelfCheckReading(
                text="fired near miss",
                predicted_active=False,
                fraction=0.5,
                strength=2.0,
                peak_token="miss",
                peak_position=2,
                active=True,
                passed=False,
            )
        ],
        specificity=0.0,
        sensitivity=None,
        balanced_accuracy=0.0,
        drafts_considered=3,
    )
    from openinterpretability.core.analysis.examples import ActivatingExample, NearMiss, NearMisses

    sub = submission.model_copy(update={"identifier": TOY, "output_effect": "drifts"})
    draft = _draft(self_checks=[SelfCheckDraft(text="fired near miss", predicted_active=False)])
    draft = draft.model_copy(update={"output_effect": "drifts"})
    mined = NearMisses(
        weak=[
            NearMiss(
                example=ActivatingExample(
                    text="near miss text",
                    tokens=["near miss text"],
                    activations=[0.3],
                    max_activation=0.3,
                    max_token_index=0,
                ),
                similarity=0.8,
            )
        ]
    )
    ev = SimpleNamespace(identifier=TOY, opposite_pole=None, near_misses=mined, claim="detector")

    monkeypatch.setattr(cli_submission, "build_submission", lambda *_a: sub)
    monkeypatch.setattr(cli_submission, "readouts", lambda *_a: {"self_check": failing_check})
    monkeypatch.setattr(costs, "measured", lambda: None)

    out = tmp_path / "sub.json"
    write_submission(None, draft, None, ev, None, out)
    captured = capsys.readouterr()
    assert (
        "Self-check: balanced accuracy 0.00, specificity 0.00 (0/1), sensitivity n/a (0/0) "
        "(best of 3 drafts)." in captured.out
    )
    assert "Warning: Self-check specificity 0.00 is below the review gate (0.8)." in captured.err
    saved = type(sub).model_validate_json(out.read_text())
    assert saved.self_check == failing_check
    assert saved.near_misses == mined

    monkeypatch.setattr(cli_submission, "readouts", lambda *_a: {"self_check": None})
    write_submission(None, draft, None, ev, None, out)
    captured_none = capsys.readouterr()
    assert "Self-check:" not in captured_none.out
    assert "Warning: Draft has no self_checks" in captured_none.err
