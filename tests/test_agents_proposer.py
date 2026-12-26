"""The proposer's notes and attribution text when parts are missing, and an unmeasured draft."""

from openinterpretability.agents.proposer import (
    SNIPPET_BEFORE,
    CounterfactualDraft,
    HypothesisDraft,
    ProposerAgent,
    dropped_note,
    format_dictionary_profile,
    format_input_attribution,
    format_review_examples,
    measure_claims,
    snippet,
)
from openinterpretability.core.analysis.attribution import (
    AttributedToken,
    ContextExample,
    InputAttribution,
)
from openinterpretability.core.schemas import (
    ActivatingExample,
    CounterfactualPair,
    DictionaryProfile,
    LookaheadProfile,
    NeuronIdentifier,
)


def attribution(examples, **fields):
    return InputAttribution(baseline_token="<|endoftext|>", tolerance=0.1, examples=examples,
                            distances=[], **fields)  # fmt: skip


def test_no_dropped_examples_give_no_note():
    assert dropped_note([]) == ""
    assert dropped_note([2, 5]) == "(Omitted as near-duplicates of an earlier example: 2, 5.)\n"


def test_attribution_with_no_examples_gives_no_text():
    assert format_input_attribution(attribution([])) == ""


def test_attribution_without_distances_or_ablation_lists_only_the_tokens():
    example = ContextExample(
        example=0, peak_token='"', tokens=4, steps=16, converged=False,
        top=[AttributedToken(offset=-1, token="Hi", attribution=0.3)], completeness_error=0.5,
    )  # fmt: skip
    text = format_input_attribution(attribution([example]))
    assert (
        "converged on 0): Tokens driving each peak most, as offset from the peak: share of the "
        "activation (attribution / effect of replacing that token alone; trust the second "
        "where an example did not converge):"
    ) in text
    assert "on the peak token itself" not in text and "rho =" not in text
    assert text.endswith("  example 1, peak '\"' (not converged): 'Hi' (-1) 0.30/?\n")


def test_snippet_marks_leading_ellipsis_when_one_token_is_clipped():
    tokens = [f"t{i}" for i in range(SNIPPET_BEFORE + 2)]
    ex = ActivatingExample(
        text=" ".join(tokens),
        tokens=tokens,
        activations=[0.0] * len(tokens),
        max_activation=1.0,
        max_token_index=SNIPPET_BEFORE + 1,
    )
    rendered = snippet(ex)
    assert rendered.startswith("…t1") and f"[[t{SNIPPET_BEFORE + 1}]]" in rendered


def test_format_review_examples_numbers_full_from_one_and_caps_windowed_at_ten():
    examples = [
        ActivatingExample(
            text=f"unique_word_{i}",
            tokens=[f"unique_word_{i}"],
            activations=[1.0],
            max_activation=1.0,
            max_token_index=0,
        )
        for i in range(11)
    ]
    full_text = format_review_examples(examples[:2], full=True)
    assert "1. unique_word_0" in full_text and "0. unique_word_0" not in full_text
    windowed = format_review_examples(examples, full=False)
    assert "10. [[unique_word_9]]" in windowed and "unique_word_10" not in windowed


def test_a_draft_built_without_a_runner_keeps_its_claims_unmeasured():
    ident = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")
    pair = CounterfactualDraft(base_prompt="aaaa", counterfactual_prompt="abcd",
                               expected_delta=0.5, rationale="r")  # fmt: skip
    draft = HypothesisDraft(explanation="Fires on repeated letters.", activating_tokens=["a"],
                            mechanism="retrospective", counterfactuals=[pair] * 3)  # fmt: skip
    sub = ProposerAgent("openai/test").build_submission(ident, draft)
    assert sub.natural_language_explanation == "Fires on repeated letters."
    assert sub.max_activation is None
    assert [cf.observed_delta for cf in sub.counterfactuals] == [None] * 3


def test_proposal_prompt_keeps_exact_separators_for_dictionary_and_attribution():
    ident = NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")
    ex = ActivatingExample(
        text="hello", tokens=["hello"], activations=[1.0], max_activation=1.0, max_token_index=0
    )
    prof = DictionaryProfile(
        kind="sae", repo="r", path="p", input_site="mlp_out",
        activation="relu", n_features=64, density=0.05, tokens=100,
    )  # fmt: skip
    attr = attribution([
        ContextExample(
            example=0, peak_token="hello", tokens=1, steps=4, converged=True,
            top=[AttributedToken(offset=0, token="hello", attribution=1.0)], completeness_error=0.0,
        )
    ])  # fmt: skip
    prompt = ProposerAgent.proposal_prompt(ident, [ex], dictionary_profile=prof, attribution=attr)
    dict_text = format_dictionary_profile(prof)
    assert "trained on this layer's MLP," in dict_text
    assert dict_text + "\nTop-activating" in prompt
    assert "\n" + format_input_attribution(attr) in prompt
    assert "XX" not in prompt


def test_measure_claims_records_measured_kl_divergence(mocker):
    from openinterpretability.agents import proposer

    mocker.patch.object(proposer, "observed_delta", return_value=0.5)
    mocker.patch.object(
        proposer,
        "ablation_profile",
        return_value=LookaheadProfile(is_lookahead=False, kl_divergence=0.42),
    )
    pair = CounterfactualPair(base_prompt="a", counterfactual_prompt="b", expected_delta=0.5)
    lookahead = LookaheadProfile(is_lookahead=False, kl_divergence=0.0)
    unit = mocker.Mock()
    pairs, updated = measure_claims("runner", unit, [pair], lookahead, 2.0)
    assert pairs[0].observed_delta == 0.5
    assert updated.kl_divergence == 0.42
