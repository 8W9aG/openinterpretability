"""Tests for one-round live counterfactual measurement and refinement (#8208)."""

from __future__ import annotations

from types import SimpleNamespace

import openinterpretability.cli  # noqa: F401  (cli_evidence imports from it)
from openinterpretability.agents import proposer_refine
from openinterpretability.agents.proposer import (
    CounterfactualDraft,
    HypothesisDraft,
    ProposerAgent,
)
from openinterpretability.cli_evidence import ask_proposer
from openinterpretability.core.schemas import (
    ActivatingExample,
    LookaheadProfile,
    NeuronIdentifier,
    ReviewPolicy,
)


def _ident() -> NeuronIdentifier:
    return NeuronIdentifier(model_name="toy", layer=1, neuron_idx=2, pole="positive")


def _example(max_activation: float = 4.0) -> ActivatingExample:
    return ActivatingExample(
        text="the cat sat",
        tokens=["the", " cat", " sat"],
        activations=[0.1, max_activation, 0.2],
        max_activation=max_activation,
        max_token_index=1,
    )


def _draft(
    pairs: list[tuple[str, str, float]] | None = None, mechanism: str = "retrospective"
) -> HypothesisDraft:
    specs = pairs or [("cat a", "dog a", 0.5), ("cat b", "dog b", 0.8), ("cat c", "dog c", 0.0)]
    cfs = [
        CounterfactualDraft(base_prompt=b, counterfactual_prompt=c, expected_delta=d, rationale="r")
        for b, c, d in specs
    ]
    return HypothesisDraft(
        explanation="Fires on cat.",
        activating_tokens=[" cat"],
        mechanism=mechanism,
        counterfactuals=cfs,
    )


def test_measure_feedback_empty_when_examples_have_no_positive_scale():
    assert proposer_refine.measure_feedback(None, _ident(), [], _draft()) == ""
    assert proposer_refine.measure_feedback(None, _ident(), [_example(0.0)], _draft()) == ""


def test_measure_feedback_formats_pass_fail_unmeasured_and_ablation(monkeypatch):
    strengths = {
        "cat a": 3.0,
        "dog a": 1.0,  # observed +0.500 vs expected +0.500 -> PASS
        "cat b": 2.0,
        "dog b": 2.0,  # observed +0.000 vs expected +0.800 -> FAIL
        "cat c": None,
        "dog c": 0.4,  # unmeasured
    }
    captured = {}

    class FakeUnit:
        def ablation(self, runner):
            return ("ablation", runner)

    def fake_unit_of(ident, hp, dp, ftf, sp):
        captured["unit_args"] = (ident, hp, dp, ftf, sp)
        return FakeUnit()

    seen_peaks = []
    monkeypatch.setattr(proposer_refine, "unit_of", fake_unit_of)
    monkeypatch.setattr(
        proposer_refine,
        "peak_strength",
        lambda r, u, t: seen_peaks.append((r, isinstance(u, FakeUnit), t)) or strengths[t],
    )
    monkeypatch.setattr(
        proposer_refine,
        "ablation_profile",
        lambda r, prompts, abl: (
            captured.update(runner=r, prompts=prompts, abl=abl)
            or LookaheadProfile(is_lookahead=True, kl_divergence=0.1234)
        ),
    )

    feedback = proposer_refine.measure_feedback(
        "RUNNER", _ident(), [_example(4.0)], _draft(),
        head_profile="HP", dictionary_profile="DP", first_token_floor=True,
        superposition_profile="SP", policy=ReviewPolicy(activation_threshold=0.3),
    )  # fmt: skip

    assert captured["unit_args"] == (_ident(), "HP", "DP", True, "SP")
    assert captured["runner"] == "RUNNER"
    assert captured["prompts"] == ["cat a", "cat b", "cat c"]
    assert captured["abl"] == ("ablation", "RUNNER")
    assert all(r == "RUNNER" and is_u for r, is_u, _ in seen_peaks)
    assert feedback.startswith("## Live model measurements of your draft counterfactuals\n")
    assert "Unit scale (max_activation from scan): 4.0000." in feedback
    assert "Active threshold (0.30 * max): 1.2000." in feedback
    assert (
        "1. base=0.750 'cat a' -> cf=0.250 'dog a' | observed_delta=+0.500 (expected +0.500, PASS)"
        in feedback
    )
    assert (
        "2. base=0.500 'cat b' -> cf=0.500 'dog b' | observed_delta=+0.000 (expected +0.800, FAIL)"
        in feedback
    )
    assert "3. base=unmeasured 'cat c' -> cf=0.100 'dog c' | unmeasured" in feedback
    assert "KL=0.1234, measured mechanism=lookahead (you claimed retrospective)." in feedback
    assert proposer_refine.REFINE_INSTRUCTIONS in feedback


def test_measure_feedback_handles_retrospective_and_no_edited_pairs(monkeypatch):
    class FakeUnit:
        def ablation(self, runner):
            return runner

    monkeypatch.setattr(proposer_refine, "unit_of", lambda *a: FakeUnit())
    monkeypatch.setattr(
        proposer_refine, "peak_strength", lambda r, u, t: 2.0 if t == "cat a" else None
    )
    monkeypatch.setattr(
        proposer_refine,
        "ablation_profile",
        lambda r, prompts, abl: LookaheadProfile(is_lookahead=False, kl_divergence=0.01),
    )

    # First check: small scale (< 1.0), default policy, retrospective mechanism, and cf_act=None.
    draft = _draft([("cat a", "dog a", 0.5)] * 3)
    fb = proposer_refine.measure_feedback("R", _ident(), [_example(0.5)], draft)
    assert "Active threshold (0.25 * max): 0.1250." in fb
    assert "cf=unmeasured 'dog a' | unmeasured" in fb
    assert "measured mechanism=retrospective (you claimed retrospective)." in fb

    # Second check: all unedited pairs -> draft_claims drops them -> no ablation line.
    unedited = _draft([("same", "same", 0.0)] * 3)
    fb_no_pairs = proposer_refine.measure_feedback("R", _ident(), [_example(4.0)], unedited)
    assert "Ablation on your base prompts" not in fb_no_pairs


def test_refine_prompt_preserves_base_prefix_and_embeds_draft_and_feedback():
    d = _draft()
    out = proposer_refine.refine_prompt("BASE PROMPT", d, "FEEDBACK BLOCK")
    assert out.startswith("BASE PROMPT\n\n## Your initial draft\n```json\n{\n")
    assert '\n  "explanation": "Fires on cat.",\n' in out
    assert out.endswith("\n```\n\nFEEDBACK BLOCK")


def test_refine_draft_calls_structured_only_when_feedback_present(monkeypatch):
    d1, d2 = _draft(), _draft([("x", "y", 0.2)] * 3)
    calls, fb_args = [], []

    class FakeAgent:
        def structured(self, model, prompt):
            calls.append((model, prompt))
            return d2

    # Empty examples -> returns d1 without calling structured.
    assert proposer_refine.refine_draft(FakeAgent(), "BASE", d1, "R", _ident(), []) is d1
    assert calls == []

    def fake_feedback(runner, ident, examples, draft, **kw):
        fb_args.append((runner, ident, examples, draft, kw))
        return "FB"

    monkeypatch.setattr(proposer_refine, "measure_feedback", fake_feedback)
    ex = [_example()]
    out = proposer_refine.refine_draft(
        FakeAgent(),
        "BASE",
        d1,
        "R",
        _ident(),
        ex,
        head_profile="HP",
        dictionary_profile="DP",
        first_token_floor=True,
        superposition_profile="SP",
    )
    assert out is d2
    assert fb_args == [
        (
            "R",
            _ident(),
            ex,
            d1,
            {
                "head_profile": "HP",
                "dictionary_profile": "DP",
                "first_token_floor": True,
                "superposition_profile": "SP",
            },
        )
    ]
    assert calls[0][0] is HypothesisDraft and "FB" in calls[0][1] and calls[0][1].startswith("BASE")


def test_proposer_agent_propose_refines_direct_models_when_runner_given(monkeypatch):
    d1, d2 = _draft(), _draft([("x", "y", 0.1)] * 3)
    refined_calls = []

    def fake_refine(agent, prompt, draft, runner, ident, examples, **kw):
        refined_calls.append((agent.model, prompt, draft, runner, ident, examples, kw))
        return d2

    monkeypatch.setattr(proposer_refine, "refine_draft", fake_refine)
    direct = ProposerAgent("deepseek/deepseek-flash")
    monkeypatch.setattr(direct, "proposal_prompt", lambda *a, **k: "PROMPT")
    monkeypatch.setattr(direct, "structured", lambda model, prompt: d1)

    # Without runner: returns Call 1 draft directly.
    ex = [_example()]
    assert direct.propose(_ident(), ex) is d1
    assert refined_calls == []

    # With runner on direct model: calls refine_draft with all evidence arguments.
    out = direct.propose(
        _ident(),
        ex,
        head_profile="HP",
        dictionary_profile="DP",
        first_token_floor=True,
        superposition_profile="SP",
        runner="RUNNER",
    )
    assert out is d2
    assert refined_calls == [
        (
            "deepseek/deepseek-flash",
            "PROMPT",
            d1,
            "RUNNER",
            _ident(),
            ex,
            {
                "head_profile": "HP",
                "dictionary_profile": "DP",
                "first_token_floor": True,
                "superposition_profile": "SP",
            },
        )
    ]

    # With runner on external model: skips refine_draft.
    ext = ProposerAgent("external/claude-opus-5-5")
    monkeypatch.setattr(ext, "structured", lambda model, prompt: d1)
    assert ext.propose(_ident(), [_example()], runner="RUNNER") is d1
    assert len(refined_calls) == 1


def test_ask_proposer_forwards_runner_when_given(monkeypatch):
    seen = []
    monkeypatch.setattr(ProposerAgent, "propose", lambda self, *a, **k: seen.append(k) or "draft")
    evidence = SimpleNamespace(
        identifier="id", top_examples=[], vocabulary_lens=None, confounds=None,
        correlated_neurons=[], head_profile=None, input_attribution=None,
        dictionary_profile=None, first_token_floor=False, superposition_profile=None,
        manifold=None,
    )  # fmt: skip
    ask_proposer("deepseek/deepseek-flash", evidence, False, runner="RUNNER")
    assert seen == [{"superposition_profile": None, "manifold": None, "runner": "RUNNER"}]
