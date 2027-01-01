import json
import math
import statistics
import threading
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.agents.base import LLMAgent
from openinterpretability.agents.proposer import (
    FIRST_TOKEN_UNMEASURED,
    SNIPPET_AFTER,
    SNIPPET_BEFORE,
    CounterfactualDraft,
    HypothesisDraft,
    ProposerAgent,
    format_examples,
)
from openinterpretability.agents.reviewer import (
    AdversarialProbe,
    ProbeSet,
    ReviewerAgent,
    ReviewPolicy,
    _delta_agrees,
    decide,
    evaluate_submission,
    probes_from_verdict,
    review_metrics,
    split,
)
from openinterpretability.core.exceptions import AgentError
from openinterpretability.core.schemas import (
    MAX_PROBES,
    ActivatingExample,
    AdversarialTestResult,
    CounterfactualPair,
    NeuronIdentifier,
)
from openinterpretability.harness.patching.causal import (
    _matched_units,
    _percentile,
    causal_metrics,
    claimed_token_weights,
)
from openinterpretability.harness.readouts.jlens import vocabulary_lens
from openinterpretability.harness.scanning.scan import top_activating_examples
from openinterpretability.harness.units import NeuronUnit, max_strength, peak_strength
from tests.test_fence import PLANTED

# The toy model's probe set is small, so relax only the minimum-count gates.
SMALL = ReviewPolicy(min_hard_negatives=1, min_holdouts=1)
TEXTS = ["abcde", "hello world", "zzzz", "quoted 'text'", "mixed Case 123", "aaaa bbbb"]


@pytest.fixture
def ident():
    return NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


@pytest.fixture
def draft():
    return HypothesisDraft(
        explanation="Fires on repeated letters.",
        activating_tokens=["a"],
        mechanism="retrospective",
        counterfactuals=[
            CounterfactualDraft(
                base_prompt=b, counterfactual_prompt=c, expected_delta=0.5, rationale="r"
            )
            for b, c in [("aaaa", "abcd"), ("zzzz", "zyxw"), ("bbbb", "bcde")]
        ],
    )


def fake_client(mocker, response):
    client = mocker.Mock()
    client.chat.completions.create.return_value = response
    return client


def test_structured_call_passes_model_and_messages(mocker, draft, ident, toy_runner):
    client = fake_client(mocker, draft)
    agent = ProposerAgent("openai/test-model", client=client)
    examples, _ = top_activating_examples(toy_runner, TEXTS, 1, 2, "positive", k=3)

    lens = vocabulary_lens(toy_runner, ["hello"], 1, 2, "positive", k=3)
    assert agent.propose(ident, examples, lens) is draft
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "openai/test-model"
    assert kwargs["response_model"] is HypothesisDraft
    assert "temperature" not in kwargs
    # OpenAI caches a repeated prefix itself, so the system prompt stays a plain string.
    assert kwargs["messages"][0] == {"role": "system", "content": ProposerAgent.system_prompt}
    assert "[[" in kwargs["messages"][1]["content"]  # peak token marked


def test_external_prompt_puts_the_unit_after_the_stable_parts(tmp_path):
    rendered = ProposerAgent.render_prompt(HypothesisDraft, "the unit's evidence", tmp_path / "a")
    system, schema = rendered.index(ProposerAgent.system_prompt), rendered.index("counterfactuals")
    task, path = rendered.index("the unit's evidence"), rendered.index(str(tmp_path / "a"))
    assert system < schema < task < path


@pytest.mark.parametrize(
    "spec, model, recorded",
    [
        ("", "external/claude-haiku-5-5", "external/claude-haiku-5-5"),
        ("grok-4", "external/claude-haiku-5-5", "external/grok-4"),
        ("grok-4", "anthropic/claude-haiku-5-5", "anthropic/claude-haiku-5-5"),  # it's called
        (
            "claude-haiku-5-5=grok-4-fast, claude-opus-5-5=grok-4",
            "external/claude-opus-5-5",
            "external/grok-4",
        ),
        ("claude-haiku-5-5=grok-4-fast", "external/claude-opus-5-5", "external/claude-opus-5-5"),
        (
            "external/claude-haiku-5-5=external/grok-4-fast,grok-4",
            "external/claude-haiku-5-5",
            "external/grok-4-fast",
        ),
        ("claude-haiku-5-5=grok-4-fast,grok-4", "external/claude-opus-5-5", "external/grok-4"),
        ("grok-4", None, None),
    ],
)
def test_recorded_model_applies_aliases(monkeypatch, spec, model, recorded):
    from openinterpretability.agents.base import MODEL_ALIASES_ENV, recorded_model

    monkeypatch.setenv(MODEL_ALIASES_ENV, spec)
    assert recorded_model(model) == recorded


def test_recorded_model_rejects_malformed_aliases(monkeypatch):
    from openinterpretability.agents.base import MODEL_ALIASES_ENV, recorded_model

    monkeypatch.setenv(MODEL_ALIASES_ENV, "claude-haiku-5-5=")
    with pytest.raises(ValueError, match="malformed"):
        recorded_model("external/claude-haiku-5-5")


def test_agent_errors_are_wrapped(mocker):
    client = mocker.Mock()
    client.chat.completions.create.side_effect = RuntimeError("rate limited")

    class Dummy(LLMAgent):
        pass

    with pytest.raises(AgentError, match="rate limited"):
        Dummy("m", client=client).structured(ProbeSet, "hi")


def test_structured_call_records_usage_across_retries(draft):
    from openinterpretability.core import costs

    class Client:  # instructor's hooks: one raw LiteLLM response per attempt
        def __init__(self):
            self.hooks = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def on(self, name, fn):
            self.hooks.append(fn)

        def off(self, name, fn):
            self.hooks.remove(fn)

        def create(self, **kwargs):
            self.messages = kwargs["messages"]
            for cost in (0.01, 0.02):
                usage = SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=10,
                    prompt_tokens_details=SimpleNamespace(
                        cached_tokens=40, cache_creation_tokens=30
                    ),
                )
                response = SimpleNamespace(usage=usage, _hidden_params={"response_cost": cost})
                for hook in self.hooks:
                    hook(response)
            return draft

    costs.reset()
    client = Client()
    ProposerAgent("anthropic/m", client=client).structured(HypothesisDraft, "go")
    (call,) = costs.measured().llm_calls
    assert (call.agent, call.model, call.attempts) == ("proposer", "anthropic/m", 2)
    assert (call.prompt_tokens, call.completion_tokens, call.cached_tokens) == (200, 20, 80)
    assert call.cache_write_tokens == 60
    assert call.cost_usd == pytest.approx(0.03)
    system, user = client.messages
    assert system["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert user == {"role": "user", "content": "go"}
    assert call.prompt_chars == len(ProposerAgent.system_prompt) + 2
    assert [s.stage for s in costs.measured().stages] == ["proposer"]
    assert client.hooks == []  # unregistered after the call


def test_build_submission_measures_evidence(ident, draft, toy_runner):
    examples, values = top_activating_examples(toy_runner, TEXTS, 1, 2, "positive", k=3)
    assert examples[0].max_activation >= examples[-1].max_activation
    sub = ProposerAgent("openai/test").build_submission(
        ident, draft, runner=toy_runner, examples=examples
    )
    assert sub.max_activation == examples[0].max_activation
    assert all(cf.observed_delta is not None for cf in sub.counterfactuals)
    assert sub.model_num_layers == 3
    assert sub.model_mlp_width == toy_runner.mlp_width(ident.layer)
    assert sub.lookahead.kl_divergence >= 0


def test_probe_set_bounds():
    probe = AdversarialProbe(text="x", expected_active=False, rationale="r")
    with pytest.raises(ValueError):
        ProbeSet(probes=[probe] * 9)
    with pytest.raises(ValueError):
        ProbeSet(probes=[probe] * (MAX_PROBES + 1))
    assert len(ProbeSet(probes=[probe] * MAX_PROBES).probes) == MAX_PROBES


def test_probe_prompt_asks_for_the_split():
    """The prompt names how many hard negatives and holdouts, with at least four holdouts."""
    assert split(30) == (20, 10)
    assert split(10) == (6, 4)


def _submission(ident, toy_runner, draft, *, honest: bool):
    from openinterpretability.harness.scanning.scan import scan_neuron

    scan = scan_neuron(toy_runner, TEXTS, 1, 2, "positive")
    sub = ProposerAgent("openai/test").build_submission(
        ident,
        draft,
        runner=toy_runner,
        examples=scan.examples,
        confounds=scan.confounds,
        correlated=scan.correlated,
    )
    # Honest submissions predict exactly what was measured; dishonest ones the opposite.
    pairs = [
        CounterfactualPair(
            base_prompt=cf.base_prompt,
            counterfactual_prompt=cf.counterfactual_prompt,
            expected_delta=cf.observed_delta if honest else -cf.observed_delta - 0.5,
        )
        for cf in sub.counterfactuals
    ]
    return sub.model_copy(update={"counterfactuals": pairs})


def _probes(toy_runner, ident, sub, *, honest: bool):
    threshold = 0.25 * sub.max_activation
    probes = []
    for text in ["a", "ab", "ba", "zz", "q", "hello", "world", "123", "xyz", "aaaa bbbb", "Case"]:
        active = (
            toy_runner.max_pole_strength(text, ident.layer, ident.neuron_idx, ident.pole)
            >= threshold
        )
        probes.append(
            AdversarialProbe(
                text=text, expected_active=active if honest else not active, rationale="r"
            )
        )
    return probes


def test_review_verifies_accurate_hypothesis(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    # Lookahead claim matches whatever is measured, so every component passes.
    from openinterpretability.harness.readouts.lookahead import measure_lookahead

    measured = measure_lookahead(
        toy_runner, [c.base_prompt for c in sub.counterfactuals], 1, 2, "positive"
    )
    sub = sub.model_copy(
        update={
            "lookahead": sub.lookahead.model_copy(update={"is_lookahead": measured.is_lookahead})
        }
    )

    verdict = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert verdict.status == "VERIFIED", verdict.notes
    assert verdict.policy == SMALL
    assert verdict.confidence_score == pytest.approx(1.0)
    assert verdict.causal_metrics is not None and verdict.causal_metrics.hydra_mitigated
    kinds = {r.kind for r in verdict.adversarial_test_results}
    assert {"counterfactual", "lookahead_consistency"} <= kinds
    assert verdict.timestamp.tzinfo is not None
    assert verdict.wiring is not None  # measured by default, reported and not gated
    unwired = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL, wire=False)
    assert unwired.wiring is None and unwired.status == verdict.status


def test_review_rejects_wrong_hypothesis(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=False)
    probes = _probes(toy_runner, ident, sub, honest=False)
    verdict = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert verdict.status == "REJECTED"
    assert verdict.confidence_score < SMALL.reject_below_balanced_accuracy


def test_same_model_review_cannot_verify_when_required(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    policy = SMALL.model_copy(update={"require_independent_review": True})
    verdict = evaluate_submission(sub, toy_runner, probes, sub.submitting_agent_model, policy)
    assert verdict.metrics.gates["independent_review"] is False
    assert verdict.status != "VERIFIED"
    assert "independent_review" in verdict.notes


def test_same_model_review_is_recorded_not_gated_by_default(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    verdict = evaluate_submission(sub, toy_runner, probes, sub.submitting_agent_model, SMALL)
    assert verdict.metrics.independent_review is False
    assert verdict.metrics.gates["independent_review"] is True


def test_probes_round_trip_through_verdict(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    verdict = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert [(p.text, p.expected_active) for p in probes_from_verdict(verdict)] == [
        (p.text, p.expected_active) for p in probes
    ]


@pytest.mark.parametrize(
    ("expected", "observed", "ok"),
    [
        (0.40, 0.31, True),  # within 50% of the prediction
        (0.40, 0.11, False),  # right sign, a quarter of the size: no longer passes
        (0.30, 0.08, False),
        (0.00, 0.09, True),  # control pair inside the absolute floor
        (0.00, 0.11, False),
        (0.40, -0.05, False),
        (-0.60, -0.40, True),
    ],
)
def test_relative_delta_tolerance(expected, observed, ok):
    assert _delta_agrees(expected, observed, ReviewPolicy()) is ok


def _results(neg_pass, neg_fail, pos_pass, pos_fail, cf_pass=4, cf_fail=0):
    serial = iter(range(10_000))

    def r(kind, passed, n):
        # Distinct word sets, so no two probes cluster as near-duplicates.
        return [
            AdversarialTestResult(kind=kind, prompt=f"w{i}a w{i}b w{i}c", passed=passed)
            for i in (next(serial) for _ in range(n))
        ]

    return (
        r("hard_negative", True, neg_pass)
        + r("hard_negative", False, neg_fail)
        + r("positive_holdout", True, pos_pass)
        + r("positive_holdout", False, pos_fail)
        + r("counterfactual", True, cf_pass)
        + r("counterfactual", False, cf_fail)
        + r("lookahead_consistency", True, 1)
    )


BASELINE = ("never active", 0.5)


@pytest.mark.parametrize(
    ("counts", "status"),
    [
        ((10, 0, 5, 0), "VERIFIED"),
        ((10, 0, 2, 3), "NEEDS_REVISION"),  # 10 easy negatives can't hide failed holdouts
        ((10, 0, 0, 5), "REJECTED"),  # balanced accuracy 0.5 = chance
        ((2, 0, 2, 0), "NEEDS_REVISION"),  # too few probes to judge either way
        ((10, 0, 5, 0, 1, 3), "NEEDS_REVISION"),  # counterfactuals don't reproduce
    ],
)
def test_decision_rule(counts, status):
    policy = ReviewPolicy()
    metrics = review_metrics(_results(*counts), policy, independent=True, baseline=BASELINE)
    assert decide(metrics, policy) == status


def test_default_on_gate_reads_the_scan_histogram():
    policy = ReviewPolicy()
    results = _results(10, 0, 5, 0)
    for share, passes in [(None, True), (0.49, True), (0.5, False), (0.9, False)]:
        metrics = review_metrics(
            results, policy, independent=True, baseline=BASELINE, active_share=share
        )
        assert metrics.gates["not_default_on"] is passes and metrics.active_share == share
        assert decide(metrics, policy) == ("VERIFIED" if passes else "NEEDS_REVISION")


def test_a_first_token_floor_skips_the_first_token(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    plain = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert plain.metrics.first_token_floor is False  # judged over the vocabulary
    assert all(r.measured for r in plain.adversarial_test_results)

    floored = sub.model_copy(update={"first_token_floor": True})
    verdict = evaluate_submission(floored, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert verdict.metrics.first_token_floor is True
    unit = NeuronUnit(ident, skip_first=True)
    for r in verdict.adversarial_test_results:
        if r.kind in {"hard_negative", "positive_holdout"}:
            # One-token probes ("a", "q") are recorded, unmeasured, and count for nothing.
            assert r.measured == (len(r.prompt) > 1)
            assert r.activation == (None if not r.measured else pytest.approx(
                max_strength(toy_runner, unit, r.prompt), abs=1e-6
            ))  # fmt: skip
    measured = [p for p in probes if len(p.text) > 1]
    only = evaluate_submission(floored, toy_runner, measured, "anthropic/reviewer", SMALL)
    assert verdict.metrics == only.metrics
    with pytest.raises(ValueError, match="one token"):
        max_strength(toy_runner, unit, "a")
    assert peak_strength(toy_runner, NeuronUnit(ident), "a") is not None


def test_only_a_floor_unit_is_told_its_first_token_is_not_measured(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    assert FIRST_TOKEN_UNMEASURED not in ReviewerAgent.probe_prompt(sub)
    floored = sub.model_copy(update={"first_token_floor": True})
    assert FIRST_TOKEN_UNMEASURED in ReviewerAgent.probe_prompt(floored)
    assert FIRST_TOKEN_UNMEASURED in ProposerAgent.proposal_prompt(
        ident, sub.top_examples, first_token_floor=True
    )
    assert FIRST_TOKEN_UNMEASURED not in ProposerAgent.proposal_prompt(ident, sub.top_examples)
    one = draft.counterfactuals[0].model_copy(update={"base_prompt": "a"})
    short = draft.model_copy(update={"counterfactuals": [*draft.counterfactuals, one]})
    with pytest.raises(ValueError, match="first-token floor"):
        ProposerAgent("openai/test").build_submission(
            ident, short, runner=toy_runner, examples=sub.top_examples, first_token_floor=True
        )


def test_balanced_accuracy_ignores_class_imbalance():
    metrics = review_metrics(
        _results(10, 0, 2, 3), ReviewPolicy(), independent=True, baseline=BASELINE
    )
    assert metrics.specificity == 1.0 and metrics.sensitivity == 0.4
    assert metrics.balanced_accuracy == pytest.approx(0.7)


def test_reviewer_agent_uses_llm_probes(mocker, ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    probe_set = ProbeSet(probes=_probes(toy_runner, ident, sub, honest=True))
    client = fake_client(mocker, probe_set)
    verdict = ReviewerAgent("anthropic/reviewer", client=client).review(
        sub, toy_runner, policy=SMALL
    )
    assert client.chat.completions.create.call_args.kwargs["response_model"] is ProbeSet
    assert verdict.reviewer_agent_model == "anthropic/reviewer"
    assert (
        sum(
            r.kind in {"hard_negative", "positive_holdout"}
            for r in verdict.adversarial_test_results
        )
        == 11
    )


def test_near_duplicate_probes_count_once():
    dupes = [
        AdversarialTestResult(
            kind="hard_negative", prompt=f"Many cities including Paris {i}", passed=True
        )
        for i in range(8)
    ]
    metrics = review_metrics(
        dupes + _results(0, 0, 5, 0), ReviewPolicy(), independent=True, baseline=BASELINE
    )
    assert metrics.effective_hard_negatives == 1
    assert metrics.gates["enough_hard_negatives"] is False


def test_confound_gate():
    results = _results(10, 0, 4, 1)  # balanced accuracy 0.9
    policy = ReviewPolicy()
    assert review_metrics(
        results, policy, independent=True, baseline=("token identity", 0.9)
    ).gates["beats_confound_baseline"]  # ties pass
    ten_of_eleven = review_metrics(  # specificity 10/11, sensitivity 10/11
        _results(10, 1, 10, 1), policy, independent=True, baseline=("token identity", 0.909091)
    )
    assert ten_of_eleven.gates["beats_confound_baseline"]  # a tie with the rounded baseline
    beaten = review_metrics(results, policy, independent=True, baseline=("token identity", 0.95))
    assert beaten.gates["beats_confound_baseline"] is False
    assert beaten.confound_baseline == "token identity"
    missing = review_metrics(results, policy, independent=True, baseline=None)
    assert missing.gates["beats_confound_baseline"] is False  # no confound profile


def test_review_records_confounds_and_joint_ablation(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    assert sub.confounds is not None and sub.correlated_neurons
    probes = _probes(toy_runner, ident, sub, honest=True)
    policy = ReviewPolicy(min_hard_negatives=1, min_holdouts=1, min_partner_correlation=0.0)
    verdict = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", policy)
    assert verdict.metrics.confound_baseline_accuracy is not None
    ja = verdict.joint_ablation
    assert ja is not None and len(ja.partners) == 3
    assert ja.kl_joint >= 0 and ja.kl_single >= 0


PAIR = {"base_prompt": "a", "counterfactual_prompt": "b", "expected_delta": 0.5}
EXTERNAL_ANSWER = {
    "explanation": "fires on x",
    "activating_tokens": ["x"],
    "mechanism": "retrospective",
    "counterfactuals": [dict(PAIR, rationale=str(i)) for i in range(3)],
}


def test_external_agent_reads_response_file(tmp_path):
    agent = ProposerAgent("external/test-llm", exchange_dir=tmp_path, poll_interval=0.01)
    answer = EXTERNAL_ANSWER

    def respond():
        prompt = tmp_path / "ProposerAgent.prompt.md"
        while not prompt.exists():
            threading.Event().wait(0.01)
        assert "counterfactuals" in prompt.read_text()  # schema is included
        (tmp_path / "ProposerAgent.response.json").write_text('{"explanation": 1}')
        while not (tmp_path / "ProposerAgent.error.txt").exists():
            threading.Event().wait(0.01)
        (tmp_path / "ProposerAgent.response.json").write_text(json.dumps(answer))

    threading.Thread(target=respond, daemon=True).start()
    draft = agent.structured(HypothesisDraft, "describe the neuron")
    assert draft.explanation == "fires on x"
    assert not (tmp_path / "ProposerAgent.error.txt").exists()


def test_external_agent_waits_out_a_write_in_progress(tmp_path):
    # A responder may open the file before filling it. The empty file must not be
    # rejected and deleted under it. Otherwise its answer would land in the deleted file,
    # and the agent would wait out its whole timeout.
    agent = ProposerAgent("external/x", exchange_dir=tmp_path, timeout=3, poll_interval=0.01)

    def respond():
        while not (tmp_path / "ProposerAgent.prompt.md").exists():
            threading.Event().wait(0.01)
        with open(tmp_path / "ProposerAgent.response.json", "w") as f:
            f.flush()
            threading.Event().wait(0.1)
            f.write(json.dumps(EXTERNAL_ANSWER))

    threading.Thread(target=respond, daemon=True).start()
    assert agent.structured(HypothesisDraft, "describe").explanation == "fires on x"
    assert not (tmp_path / "ProposerAgent.error.txt").exists()


def test_external_agent_times_out(tmp_path):
    agent = ReviewerAgent("external/x", exchange_dir=tmp_path, timeout=0.05, poll_interval=0.01)
    with pytest.raises(AgentError):
        agent.structured(ProbeSet, "probes")


def test_claimed_token_weights_for_lookahead(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    lookahead = sub.lookahead.model_copy(
        update={"is_lookahead": True, "target_upcoming_tokens": ["a", "b", "a", "too long"]}
    )
    weights, tokens = claimed_token_weights(
        sub.model_copy(update={"lookahead": lookahead}), toy_runner
    )
    assert tokens == ["a", "b"]  # deduplicated; multi-token strings are dropped
    assert float(weights.sum()) == pytest.approx(1.0)
    causal = causal_metrics(
        sub.model_copy(update={"lookahead": lookahead}), toy_runner, null_neurons=5
    )
    assert causal.target == "claimed_tokens" and causal.target_tokens == ["a", "b"]
    retro = sub.lookahead.model_copy(update={"is_lookahead": False})
    kl = causal_metrics(sub.model_copy(update={"lookahead": retro}), toy_runner, null_neurons=5)
    assert causal.sufficiency_effect != kl.sufficiency_effect  # the claimed tokens are scored


def test_causal_metrics_defaults_freeze_later_mlps(ident, draft, monkeypatch):
    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests import _toy_model
    from tests.conftest import FakeTokenizer

    monkeypatch.setattr(_toy_model, "D_MLP", 40)  # more neurons than the default 32 nulls
    torch.manual_seed(0)
    runner = NeuronHookRunner(_toy_model.ToyModel().eval(), FakeTokenizer())
    sub = _submission(ident, runner, draft, honest=True)
    causal = causal_metrics(sub, runner)
    assert causal.hydra_mitigated and causal.null_neurons == 32
    unfrozen = causal_metrics(sub, runner, freeze_downstream=False)
    assert not unfrozen.hydra_mitigated
    assert unfrozen.pairs != causal.pairs  # layer 2's MLP is frozen by default
    assert not causal.direct_effect
    # The toy model has no attention and no final norm, so its direct effect is the
    # freeze's. Each later MLP's input stands in for the attention output that is held.
    monkeypatch.setattr(runner, "attn_out", lambda layer: runner.layers[layer].mlp.up_proj)
    direct = causal_metrics(sub, runner, freeze_downstream=False, direct_effect=True)
    assert direct.hydra_mitigated and direct.direct_effect
    assert direct.pairs == causal.pairs


def test_causal_metrics_rank_against_matched_neurons(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    retro = sub.lookahead.model_copy(update={"is_lookahead": False})
    sub = sub.model_copy(update={"lookahead": retro})
    assert claimed_token_weights(sub, toy_runner) is None
    causal = causal_metrics(sub, toy_runner, null_neurons=5)
    assert causal.target == "next_token_kl" and causal.target_tokens == []
    assert causal.null_neurons == 5
    assert causal.sufficiency_effect >= 0 and causal.necessity_effect >= 0  # KL


def test_causal_metrics_record_each_pair(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    causal = causal_metrics(sub, toy_runner, null_neurons=5)
    assert [p.pair_index for p in causal.pairs] == list(range(causal.pairs_scored))
    suff = [p.sufficiency for p in causal.pairs]
    assert causal.sufficiency_score == pytest.approx(
        statistics.median(p.percentile for p in suff), abs=1e-6
    )
    assert causal.sufficiency_effect == pytest.approx(statistics.median(p.effect for p in suff))
    assert all(0 <= p.null_median <= p.null_max for p in suff)


def test_causal_metrics_skip_control_pairs(ident, toy_runner, draft):
    sub = _submission(ident, toy_runner, draft, honest=True)
    all_pairs = causal_metrics(sub, toy_runner, null_neurons=5)
    assert all_pairs.pairs_scored == len(sub.counterfactuals)
    assert causal_metrics(sub, toy_runner, null_neurons=5, min_change=1e9) is None


def test_matched_neurons_are_closest_in_change():
    change = torch.tensor([0.0, 5.0, 4.0, 0.1, 6.0, 9.0])
    assert _matched_units(change, 1, 3) == [2, 4, 5]


def test_percentile_counts_ties_as_half():
    assert _percentile(2.0, [1.0, 2.0, 3.0, 0.0]) == pytest.approx(0.625)
    assert math.isnan(_percentile(1.0, []))


def _long_example(words: list[str], peak: int) -> ActivatingExample:
    acts = [0.0] * len(words)
    acts[peak] = 5.0
    return ActivatingExample(
        text="".join(words),
        tokens=words,
        activations=acts,
        max_activation=5.0,
        max_token_index=peak,
    )


def test_agents_see_a_window_around_the_peak_without_near_duplicates(ident, toy_runner, draft):
    words = [f" w{i}" for i in range(300)]
    other = [f" v{i}" for i in range(300)]
    examples = [_long_example(words, 150), _long_example(words, 151), _long_example(other, 10)]
    text = format_examples(examples)
    assert "[[ w150]]" in text and f" w{150 - SNIPPET_BEFORE}" in text
    assert (
        f" w{150 - SNIPPET_BEFORE - 1} " not in text and f" w{150 + SNIPPET_AFTER + 1}" not in text
    )
    assert "1. (max 5.000) … w102" in text
    # Example 2 shares nearly all its window with example 1. Example 3 keeps its number,
    # which input attribution cites, and is not cut at the start.
    assert "\n2. " not in text and "\n3. (max 5.000)  v0" in text
    assert "near-duplicates of an earlier example: 2." in text
    full = format_examples(examples, full=True)
    assert "".join(words[:150]) in full and "\n2. " in full and "near-duplicates" not in full

    sub = _submission(ident, toy_runner, draft, honest=True)
    sub = sub.model_copy(update={"top_examples": examples})
    prompt = ReviewerAgent.probe_prompt(sub)
    assert "[[ w150]]" in prompt and " w0 " not in prompt and "\n2. " not in prompt
    assert ReviewerAgent.probe_prompt(sub, full_snippets=True).count("".join(words)) == 2


# -- memory guards ----------------------------------------------------------------------
# Logits are batch × sequence × vocabulary: 1.2 GB for 2,048 tokens of Qwen2.5. A review
# or scan once spent most of its memory in two ways, and these tests pin both down. One
# was logits that nothing read. The other was logits for padding.


class _LogitWatch:
    """Records, for each forward pass of ``model``, its padding and whether logits ran."""

    def __init__(self, model):
        self.passes: list[dict] = []
        head = model.get_output_embeddings()
        self.handles = [
            model.register_forward_pre_hook(self._start, with_kwargs=True),
            head.register_forward_hook(self._head),
        ]

    def _start(self, _module, args, kwargs):
        mask = kwargs.get("attention_mask")
        padding = int((mask == 0).sum()) if mask is not None else 0
        self.passes.append({"padding": padding, "logits": False})

    def _head(self, *_):
        self.passes[-1]["logits"] = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def test_a_scan_and_the_lens_compute_no_logits(toy_runner):
    from openinterpretability.harness.scanning.scan import scan_neuron

    with _LogitWatch(toy_runner.model) as watch:
        scan_neuron(toy_runner, TEXTS, 1, 2, "positive")
        vocabulary_lens(toy_runner, TEXTS, 1, 2, "positive")
    assert watch.passes and not any(p["logits"] for p in watch.passes)


def test_a_review_computes_no_logits_for_padding(ident, toy_runner, draft):
    """One long probe among short ones must not pad the others to its length."""
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    probes.append(AdversarialProbe(text="a" * 40, expected_active=True, rationale="long"))
    policy = ReviewPolicy(min_hard_negatives=1, min_holdouts=1, min_partner_correlation=0.0)
    with _LogitWatch(toy_runner.model) as watch:
        verdict = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", policy)
    assert verdict.joint_ablation is not None  # the step that once padded every prompt
    logit_passes = [p for p in watch.passes if p["logits"]]
    assert logit_passes and all(p["padding"] == 0 for p in logit_passes)


def test_a_planted_instruction_does_not_change_the_verdict(ident, toy_runner, draft):
    """The verdict comes from measurements alone, so a crafted corpus text cannot move it."""
    sub = _submission(ident, toy_runner, draft, honest=True)
    probes = _probes(toy_runner, ident, sub, honest=True)
    top = sub.top_examples[0]
    crafted = top.model_copy(
        update={
            "text": top.text + PLANTED,
            "tokens": [*top.tokens, PLANTED],
            "activations": [*top.activations, 0.0],
        }
    )
    planted = sub.model_copy(update={"top_examples": [crafted, *sub.top_examples[1:]]})
    clean = evaluate_submission(sub, toy_runner, probes, "anthropic/reviewer", SMALL)
    attacked = evaluate_submission(planted, toy_runner, probes, "anthropic/reviewer", SMALL)
    assert attacked.status == clean.status
    assert attacked.metrics == clean.metrics


def test_an_answer_written_as_soon_as_the_error_appears_is_kept(tmp_path, monkeypatch):
    # The bad answer is removed before the error appears. An answerer that wrote again the
    # moment it saw the error used to lose that answer. The agent then waited out its whole
    # timeout (#4376). Here it answers inside the error write, with no gap at all.
    from openinterpretability.agents import base

    real = base._write_whole

    def write_then_answer(path, text):
        real(path, text)
        response = tmp_path / "ProposerAgent.response.json"
        if path.name.endswith(".prompt.md"):  # a first answer that fails validation
            response.write_text('{"explanation": 1}')
        if path.name.endswith(".error.txt"):  # the fixed answer, written at once
            response.write_text(json.dumps(EXTERNAL_ANSWER))

    monkeypatch.setattr(base, "_write_whole", write_then_answer)
    agent = ProposerAgent("external/test-llm", exchange_dir=tmp_path, poll_interval=0.01, timeout=5)
    draft = agent.structured(HypothesisDraft, "describe the neuron")
    assert draft.explanation == "fires on x"
