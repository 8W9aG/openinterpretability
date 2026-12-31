"""The reviewer's confound baseline (agents/reviewer.py)."""

from types import SimpleNamespace

import pytest

from openinterpretability.agents import review_measurements
from openinterpretability.agents.reviewer import (
    AdversarialProbe,
    ReviewerAgent,
    _summary,
    confound_baseline,
    decide,
    repeated_runs,
)
from openinterpretability.agents.token_check import COMPACT_RULE
from openinterpretability.core.analysis.attribution import (
    AttributedToken,
    ContextExample,
    InputAttribution,
)
from openinterpretability.core.fence import fence
from openinterpretability.core.identifiers import HeadIdentifier
from openinterpretability.core.schemas import (
    AdversarialTestResult,
    CorrelatedNeuron,
    LookaheadProfile,
    ReviewMetrics,
    ReviewPolicy,
)
from openinterpretability.corpora import wordnet


class Words:
    """A tokenizer with one token per word."""

    def encode(self, text):
        return [0] * len(text.split())


PROBES = [AdversarialProbe(text="a b c", expected_active=True, rationale="")]
PROFILE = SimpleNamespace(trigger_tokens=[], position_means=[])


def _baseline(confounds, tokenizer, probes):
    submission = SimpleNamespace(confounds=confounds, first_token_floor=False)
    runner = SimpleNamespace(tokenizer=tokenizer)
    actual = [True] * len(probes)
    return confound_baseline(submission, runner, probes, actual, 1.0, ReviewPolicy())


def test_no_confound_baseline_without_a_profile_a_tokenizer_or_probes():
    assert _baseline(None, Words(), PROBES) is None  # a scan from before protocol 0.3
    assert _baseline(PROFILE, None, PROBES) is None
    assert _baseline(PROFILE, Words(), []) is None


class Vocab:
    """A tokenizer with one token per word, which decodes each token with a leading space."""

    def __init__(self):
        self.ids = {}

    def encode(self, text):
        return [self.ids.setdefault(w, len(self.ids)) for w in text.split()]

    def decode(self, ids):
        return " " + {i: w for w, i in self.ids.items()}[ids[0]]


CHECK = (
    "Check each label against what the hypothesis predicts for these tokens, not for the "
    "words. Where a label is wrong, rewrite the probe so it tests what you meant (preferred, "
    "to keep the share of hard negatives), or relabel it. Leave the other probes unchanged "
    "and write the whole probe set again.\n" + COMPACT_RULE + "\n"
)
INTRO = "\n\nYou wrote the probes below. Here they are as the model's tokens. "


def _length_warning(ratio):
    return (
        f"The median token lengths of the active and inactive probes differ {ratio}×, above "
        "1.5×. A rule that reads only probe length may then explain the probes as well as the "
        "hypothesis does, and the review fails a hypothesis that doesn't beat it. Rewrite some "
        "probes to match the lengths. "
    )


UNEVEN = [
    AdversarialProbe(text="he said a b a b", expected_active=True, rationale=""),
    AdversarialProbe(text="no quote", expected_active=False, rationale=""),
]


def test_the_token_check_shows_each_probe_as_the_models_tokens(submission):
    prompt = ReviewerAgent.token_check_prompt(submission, UNEVEN, Vocab())
    blocks = (
        "0. expected active: 'he said a b a b'\n"
        "   tokens: ' he' | ' said' | ' a' | ' b' | ' a' | ' b'\n"
        "1. expected inactive: 'no quote'\n   tokens: ' no' | ' quote'"
    )
    assert prompt == (
        ReviewerAgent.probe_prompt(submission, 2) + INTRO + _length_warning("3.0") + CHECK
        + fence(blocks)
    )  # fmt: skip


def test_the_token_check_of_a_head_lists_repeated_runs_and_reads_the_floor(submission):
    head = HeadIdentifier(model_name="Qwen/Qwen2.5-0.5B", layer=3, head_idx=2)
    sub = submission.model_copy(update={"identifier": head, "first_token_floor": True})
    probes = [AdversarialProbe(text="a b x a b y x", expected_active=True, rationale=""),
              UNEVEN[1]]  # fmt: skip
    prompt = ReviewerAgent.token_check_prompt(sub, probes, Vocab())
    blocks = (
        "0. expected active: 'a b x a b y x'\n"
        "   tokens: ' a' | ' b' | ' x' | ' a' | ' b' | ' y' | ' x'\n"
        "   repeated token runs: ' a b' (2), ' x' (1)\n"
        "1. expected inactive: 'no quote'\n   tokens: ' no' | ' quote'\n"
        "   repeated token runs: none"
    )
    repeats = (
        "Each 'repeated token runs' entry is a longest run of tokens that also occurs earlier "
        "in the probe, with its length in tokens.\n"
    )
    assert prompt == (
        ReviewerAgent.probe_prompt(sub, 2) + INTRO + repeats + _length_warning("6.0") + CHECK
        + fence(blocks)
    )  # fmt: skip


def test_probes_of_even_length_get_no_length_warning(submission):
    probes = [
        AdversarialProbe(text="he said", expected_active=True, rationale=""),
        AdversarialProbe(text="no quote", expected_active=False, rationale=""),
    ]
    prompt = ReviewerAgent.token_check_prompt(submission, probes, Vocab())
    assert INTRO + CHECK in prompt


def test_repeated_runs_are_the_longest_runs_that_occur_earlier():
    assert repeated_runs([]) == []
    assert repeated_runs([1, 2, 3]) == []
    assert repeated_runs([5, 1, 2, 5, 1, 2]) == [(3, 6)]
    assert repeated_runs([1, 2, 9, 1, 2, 8]) == [(3, 5)]
    assert repeated_runs([7, 7, 7]) == [(1, 3)]
    assert repeated_runs([1, 2, 1, 3, 2, 3]) == [(2, 3), (4, 5), (5, 6)]


def test_the_probe_schema_asks_for_the_rationale_before_the_label():
    """The reviewer writes its reason first, then commits to a label (#7005)."""
    schema = AdversarialProbe.model_json_schema()
    keys = list(schema["properties"])
    assert keys.index("rationale") < keys.index("expected_active")
    assert "rationale" in schema["required"]
    assert (
        "matches the hypothesis's trigger literally"
        in schema["properties"]["rationale"]["description"]
    )


def test_probe_prompt_includes_lookahead_attribution_related_and_skips_empty_wordnet(
    submission, monkeypatch
):
    attr = InputAttribution(
        baseline_token="<pad>",
        tolerance=0.1,
        examples=[
            ContextExample(
                example=0,
                peak_token="cat",
                tokens=2,
                steps=4,
                converged=True,
                top=[AttributedToken(offset=0, token="cat", attribution=1.0)],
                completeness_error=0.0,
            )
        ],
        distances=[],
    )
    sub = submission.model_copy(
        update={
            "lookahead": LookaheadProfile(is_lookahead=True, kl_divergence=0.2),
            "input_attribution": attr,
            "top_examples": [],
        }
    )
    monkeypatch.setattr(
        wordnet, "lexicon", lambda: pytest.fail("wordnet.lexicon called on empty examples")
    )
    prompt = ReviewerAgent.probe_prompt(sub, n=12, related="SISTER_NOTE")
    assert "Claimed mechanism: lookahead" in prompt
    assert "Input attribution (integrated gradients" in prompt
    assert "Probes are measured on their own" in prompt
    assert "SISTER_NOTE" in prompt
    assert "XXXX" not in prompt


def test_decide_boundary_and_summary_all_gates_passed():
    policy = ReviewPolicy()
    gates = {
        "enough_hard_negatives": True,
        "enough_holdouts": True,
        "specificity": False,
    }
    at_floor = ReviewMetrics(
        specificity=0.5,
        sensitivity=0.5,
        balanced_accuracy=policy.reject_below_balanced_accuracy,
        counterfactual_reproduction=1.0,
        lookahead_consistent=True,
        independent_review=True,
        gates=gates,
    )
    assert decide(at_floor, policy) == "NEEDS_REVISION"
    all_ok = at_floor.model_copy(update={"gates": {k: True for k in gates}})
    res = AdversarialTestResult(kind="hard_negative", prompt="p", passed=True)
    assert _summary([res], all_ok) == "hard_negative: 1/1 passed. All gates passed."


def test_review_measurements_edge_cases(submission, monkeypatch):
    policy = ReviewPolicy()
    monkeypatch.setattr(review_measurements, "prompt_tokens", lambda r, texts: [[0]] * len(texts))

    # Mismatched length from map_layer_major raises ValueError through strict=True.
    monkeypatch.setattr(review_measurements, "map_layer_major", lambda *a, **k: [])
    with pytest.raises(ValueError):
        review_measurements.measure_probes(object(), object(), PROBES, 1.0, 0.5)

    # measure_counterfactuals requests logits=False and accepts scales in (0, 1].
    seen_kwargs = []

    def fake_map(*args, **kwargs):
        seen_kwargs.append(kwargs)
        return [0.4, 0.15]

    monkeypatch.setattr(review_measurements, "map_layer_major", fake_map)
    cf_sub = submission.model_copy(update={"counterfactuals": submission.counterfactuals[:1]})
    cf_sub = cf_sub.model_copy(
        update={
            "counterfactuals": [
                cf_sub.counterfactuals[0].model_copy(update={"expected_delta": 0.5})
            ]
        }
    )
    cf_results = review_measurements.measure_counterfactuals(
        object(), object(), cf_sub, scale=0.5, policy=policy
    )
    assert seen_kwargs == [{"tokens": [[0], [0]], "logits": False}]
    assert cf_results[0].passed is True

    # lookahead_result reports lowercase "lookahead" when claimed is True.
    la_sub = submission.model_copy(
        update={"lookahead": LookaheadProfile(is_lookahead=True, kl_divergence=0.2)}
    )
    monkeypatch.setattr(
        review_measurements,
        "ablation_profile",
        lambda runner, prompts, hook: LookaheadProfile(is_lookahead=True, kl_divergence=0.2),
    )
    unit = SimpleNamespace(ablation=lambda runner: None)
    la_res = review_measurements.lookahead_result(object(), unit, la_sub)
    assert la_res.detail.startswith("claimed lookahead; measured lookahead")

    # _joint_ablation includes a partner whose lift_lower equals policy.min_partner_lift.
    partner = CorrelatedNeuron(
        neuron_idx=99,
        pole="positive",
        pearson=0.0,
        spearman=0.0,
        coactivation_lift=policy.min_partner_lift,
        coactivation_lift_lower=policy.min_partner_lift,
        coactive_tokens=policy.min_partner_coactive,
    )
    ja_sub = submission.model_copy(update={"correlated_neurons": [partner]})
    captured = []
    monkeypatch.setattr(
        review_measurements,
        "joint_ablation",
        lambda runner, prompts, layer, idx, pole, partners: captured.append(partners) or "ok",
    )
    assert review_measurements._joint_ablation(ja_sub, object(), PROBES, policy) == "ok"
    assert captured == [[99]]
