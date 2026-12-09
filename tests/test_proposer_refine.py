"""Tests for live counterfactual measurement and refinement rounds (#8208, #7005)."""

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


def test_measure_round_empty_when_examples_have_no_positive_scale():
    assert proposer_refine.measure_round(None, _ident(), [], _draft())[0] == ""
    assert proposer_refine.measure_round(None, _ident(), [_example(0.0)], _draft())[0] == ""


def test_measure_round_formats_pass_fail_unmeasured_and_ablation(monkeypatch):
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

    feedback = proposer_refine.measure_round(
        "RUNNER", _ident(), [_example(4.0)], _draft(),
        head_profile="HP", dictionary_profile="DP", first_token_floor=True,
        superposition_profile="SP", policy=ReviewPolicy(activation_threshold=0.3),
    )[0]  # fmt: skip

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


def test_measure_round_handles_retrospective_and_no_edited_pairs(monkeypatch):
    class FakeUnit:
        def ablation(self, runner):
            return runner

    seen_ftf = []
    monkeypatch.setattr(
        proposer_refine, "unit_of", lambda _i, _h, _d, ftf, _s: seen_ftf.append(ftf) or FakeUnit()
    )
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
    fb = proposer_refine.measure_round("R", _ident(), [_example(0.5)], draft)[0]
    assert seen_ftf == [False]
    assert "Active threshold (0.25 * max): 0.1250." in fb
    assert "cf=unmeasured 'dog a' | unmeasured" in fb
    assert "measured mechanism=retrospective (you claimed retrospective)." in fb

    # Second check: all unedited pairs -> draft_claims drops them -> no ablation line.
    unedited = _draft([("same", "same", 0.0)] * 3)
    fb_no_pairs = proposer_refine.measure_round("R", _ident(), [_example(4.0)], unedited)[0]
    assert "Ablation on your base prompts" not in fb_no_pairs


def test_refine_prompt_preserves_base_prefix_and_embeds_draft_and_feedback():
    d = _draft()
    out = proposer_refine.refine_prompt("BASE PROMPT", d, "FEEDBACK BLOCK")
    assert out.startswith("BASE PROMPT\n\n## Your latest draft\n```json\n{\n")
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

    # The first round fails once, the second round measures d2 with no failure and stops.
    def fake_round(runner, ident, examples, draft, **kw):
        fb_args.append((runner, ident, examples, draft, kw))
        return ("FB", 1) if draft is d1 else ("FB2", 0)

    monkeypatch.setattr(proposer_refine, "measure_round", fake_round)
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
    kw = {
        "head_profile": "HP",
        "dictionary_profile": "DP",
        "first_token_floor": True,
        "superposition_profile": "SP",
    }
    assert fb_args == [("R", _ident(), ex, d1, kw), ("R", _ident(), ex, d2, kw)]
    assert len(calls) == 1
    assert calls[0][0] is HypothesisDraft and "FB" in calls[0][1] and calls[0][1].startswith("BASE")


def test_refine_draft_skips_the_call_when_the_first_round_is_clean(monkeypatch):
    d1 = _draft()

    class NoCall:
        def structured(self, model, prompt):
            raise AssertionError("a clean draft needs no refinement call")

    monkeypatch.setattr(proposer_refine, "measure_round", lambda *a, **k: ("FB", 0))
    assert proposer_refine.refine_draft(NoCall(), "BASE", d1, "R", _ident(), [_example()]) is d1


def test_refine_draft_stops_after_the_round_limit(monkeypatch):
    drafts = [_draft([(f"c{i}", f"d{i}", 0.1)] * 3) for i in range(5)]
    measured, prompts = [], []

    class FakeAgent:
        def structured(self, model, prompt):
            prompts.append(prompt)
            return drafts[len(prompts)]

    def failing_round(runner, ident, examples, draft, **kw):
        measured.append(draft)
        return f"FB{len(measured)}", 2

    monkeypatch.setattr(proposer_refine, "measure_round", failing_round)
    out = proposer_refine.refine_draft(FakeAgent(), "B", drafts[0], "R", _ident(), [_example()])
    assert proposer_refine.REFINE_ROUNDS == 3
    assert out is drafts[3]
    assert measured == drafts[:3]
    # Each round refines the latest draft with that round's feedback.
    for i, prompt in enumerate(prompts):
        assert prompt == proposer_refine.refine_prompt("B", drafts[i], f"FB{i + 1}")

    measured.clear()
    prompts.clear()
    out = proposer_refine.refine_draft(
        FakeAgent(), "B", drafts[0], "R", _ident(), [_example()], rounds=1
    )
    assert out is drafts[1] and measured == drafts[:1] and len(prompts) == 1


def test_measure_round_counts_each_kind_of_failure(monkeypatch):
    class FakeUnit:
        def ablation(self, runner):
            return None

    strengths = {"cat a": 3.0, "dog a": 1.0, "cat b": 2.0, "dog b": 2.0, "cat c": None}
    monkeypatch.setattr(proposer_refine, "unit_of", lambda *a: FakeUnit())
    monkeypatch.setattr(proposer_refine, "peak_strength", lambda r, u, t: strengths.get(t))
    lookahead = {"value": True}
    monkeypatch.setattr(
        proposer_refine,
        "ablation_profile",
        lambda *a: LookaheadProfile(is_lookahead=lookahead["value"], kl_divergence=0.1),
    )
    sections = {
        "Ordinary-prose specificity check": ["head", "- a", "- b"],
        "Your boundary-probe specificity check": ["head", "- c"],
    }
    monkeypatch.setattr(
        proposer_refine, "_probe_lines", lambda r, u, prompts, s, t, heading: sections[heading]
    )
    # Pair 1 passes, pair 2 fails, pair 3 is unmeasured: 2. Probes: 2 + 1. Mechanism: 1.
    fb, failures = proposer_refine.measure_round("R", _ident(), [_example(4.0)], _draft())
    assert failures == 6
    assert "- a\n- b\nhead\n- c" in fb

    # All pairs pass, no probe is active and the mechanism matches: no failure.
    strengths.update({"cat b": 4.0, "dog b": 0.8, "cat c": 1.0, "dog c": 1.0})
    sections.update({k: ["head"] for k in sections})
    lookahead["value"] = False
    clean = _draft([("cat a", "dog a", 0.5), ("cat b", "dog b", 0.8), ("cat c", "dog c", 0.0)])
    assert proposer_refine.measure_round("R", _ident(), [_example(4.0)], clean)[1] == 0
    # A section that the runner cannot measure is empty, and counts no failure.
    sections.update({k: [] for k in sections})
    assert proposer_refine.measure_round("R", _ident(), [_example(4.0)], clean)[1] == 0
    assert proposer_refine.measure_round("R", _ident(), [], clean) == ("", 0)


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
        manifold=None, activation_histogram="HIST", weak_band_examples=[],
        near_misses=None,
    )  # fmt: skip
    ask_proposer("deepseek/deepseek-flash", evidence, False, runner="RUNNER")
    assert seen == [{"superposition_profile": None, "manifold": None, "histogram": "HIST",
                     "weak_sample": [], "near_misses": None, "runner": "RUNNER"}]  # fmt: skip


def test_measure_round_reports_peak_tokens_and_baseline_on_real_runner(tiny_gpt2, monkeypatch):
    import torch

    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    no_tok = NeuronHookRunner(tiny_gpt2, None)

    class StubUnit:
        def __init__(self, skip_first: bool = False):
            self.skip_first = skip_first

        def strengths(self, r, encoded):
            assert r is runner
            ids = encoded["input_ids"]
            out = torch.zeros_like(ids, dtype=torch.float32)
            # Single-prompt calls: peak at pos 2 (1.5) and pos 0 (3.0) to test skip_first.
            if ids.shape[0] == 1:
                out[0, 0] = 3.0
                if ids.shape[1] > 2:
                    out[0, 2] = 1.5
                return out
            # Row 0 hits the threshold (1.0) at pos 1; row 1 hits 2.0 at pos 2.
            # Rows 2-5 stay below threshold (0.5).
            out[0, 1] = 1.0
            out[1, 0] = 3.5
            out[1, 2] = 2.0
            out[2:, 1] = 0.5
            return out

        def ablation(self, _r):
            return {}

    # _peak_detail with skip_first=False picks pos 0; with skip_first=True skips pos 0 -> pos 2.
    tok0 = runner.tokenizer.decode([int(runner.encode("the cat sat")["input_ids"][0, 0])])
    tok2 = runner.tokenizer.decode([int(runner.encode("the cat sat")["input_ids"][0, 2])])
    val0, note0 = proposer_refine._peak_detail(runner, StubUnit(False), "the cat sat")
    assert val0 == 3.0 and note0 == f" (peak {tok0!r}@0)"
    val2, note2 = proposer_refine._peak_detail(runner, StubUnit(True), "the cat sat")
    assert val2 == 1.5 and note2 == f" (peak {tok2!r}@2)"
    # Single-token prompt with skip_first=True returns (None, "").
    assert proposer_refine._peak_detail(runner, StubUnit(True), "c") == (None, "")
    # Runner with tokenizer=None falls back cleanly to peak_strength and skips baseline.
    monkeypatch.setattr(proposer_refine, "peak_strength", lambda r, u, t: 1.25)
    assert proposer_refine._peak_detail(no_tok, StubUnit(False), "the cat sat") == (1.25, "")
    assert proposer_refine._baseline_lines(no_tok, StubUnit(False), 4.0, 0.25) == []

    # _baseline_lines respects skip_first and reports exact ratio, peak token, and >= threshold.
    lines = proposer_refine._baseline_lines(runner, StubUnit(True), 4.0, 0.25)
    assert lines[0] == "Ordinary-prose specificity check (2/6 active >= 0.25 * max):"
    assert len(lines) == 3
    enc = runner.encode(list(proposer_refine.BASELINE_PROBES))
    b_tok0 = runner.tokenizer.decode([int(enc["input_ids"][0, 1])])
    b_tok1 = runner.tokenizer.decode([int(enc["input_ids"][1, 2])])
    assert lines[1] == f"  - 0.250 (peak {b_tok0!r}@1) {proposer_refine.BASELINE_PROBES[0]!r}"
    assert lines[2] == f"  - 0.500 (peak {b_tok1!r}@2) {proposer_refine.BASELINE_PROBES[1]!r}"

    # measure_round feedback includes peak-token notes, baseline and boundary probes.
    monkeypatch.setattr(proposer_refine, "unit_of", lambda *a: StubUnit(True))
    monkeypatch.setattr(
        proposer_refine,
        "ablation_profile",
        lambda *a: LookaheadProfile(is_lookahead=False, kl_divergence=0.02),
    )
    draft = _draft([("the cat sat", "the dog sat", 0.0)] * 3).model_copy(
        update={"boundary_probes": ["c", "   ", "alpha beta", "gamma delta"]}
    )
    fb = proposer_refine.measure_round(
        runner, _ident(), [_example(4.0)], draft, first_token_floor=True
    )[0]
    assert f"base=0.375 (peak {tok2!r}@2) 'the cat sat'" in fb
    assert "Ordinary-prose specificity check (2/6 active >= 0.25 * max):" in fb
    assert "Your boundary-probe specificity check (1/3 active >= 0.25 * max):" in fb
    assert "'alpha beta'" in fb and "'gamma delta'" not in fb
    assert "widen your explanation to cover those peak tokens" in fb

    # Empty boundary_probes omits the boundary-probe section.
    fb_no_bp = proposer_refine.measure_round(
        runner, _ident(), [_example(4.0)], _draft([("the cat sat", "the dog sat", 0.0)] * 3)
    )[0]
    assert "Your boundary-probe specificity check" not in fb_no_bp


def test_trigger_lines_count_each_active_form_that_the_draft_does_not_list(monkeypatch):
    pairs = proposer_refine.trigger_probes([" Repeat"])
    assert [f for f, _ in pairs] == ["Repeat", "Repeat", "repeat", "repeat", "REPEAT", "REPEAT"]
    peaks = [
        (2.0, " Repeat", 3),  # listed: active, but no failure
        (2.0, "Repeat", 0),  # a form the draft doesn't list: a failure
        (0.5, " repeat", 3),  # below the line
        (2.0, " note", 2),  # active on a carrier word, not on a form: reported, not counted
        None,  # no measured token
        (1.0, "REPEAT", 0),  # exactly the line (0.25 * 4.0): a failure
    ]
    seen = []
    monkeypatch.setattr(proposer_refine, "_peaks",
                        lambda r, u, texts: seen.append(texts) or peaks)  # fmt: skip
    lines, missing = proposer_refine._trigger_lines("R", "U", [" Repeat"], 4.0, 0.25)
    assert seen == [[text for _, text in pairs]] and missing == 2
    assert lines == [
        "Your triggers in other forms and places (4/6 active >= 0.25 * max; 2 active forms "
        "not listed):",
        "  - 0.500 (peak ' Repeat') 'Yesterday Repeat went home early.'",
        "  - 0.500 (peak 'Repeat') NOT IN activating_tokens 'Repeat was on the note.'",
        "  - 0.500 (peak ' note') 'repeat was on the note.'",
        "  - 0.250 (peak 'REPEAT') NOT IN activating_tokens 'REPEAT was on the note.'",
    ]
    monkeypatch.setattr(proposer_refine, "_peaks", lambda r, u, texts: None)
    assert proposer_refine._trigger_lines("R", "U", [" Repeat"], 4.0, 0.25) == ([], 0)


def test_trigger_probes_take_the_first_tokens_once_each():
    tokens = [f" w{i}" for i in range(proposer_refine.TRIGGER_TOKENS + 3)]
    words = {f.lower() for f, _ in proposer_refine.trigger_probes(tokens)}
    assert words == {f"w{i}" for i in range(proposer_refine.TRIGGER_TOKENS)}
    assert proposer_refine.trigger_probes(["  ", ""]) == []


def test_measure_round_counts_the_unlisted_active_forms(monkeypatch):
    class FakeUnit:
        def ablation(self, runner):
            return None

    monkeypatch.setattr(proposer_refine, "unit_of", lambda *a: FakeUnit())
    monkeypatch.setattr(
        proposer_refine, "peak_strength", lambda r, u, t: 3.0 if "cat" in t else 1.0
    )
    quiet = LookaheadProfile(is_lookahead=False, kl_divergence=0.1)
    monkeypatch.setattr(proposer_refine, "ablation_profile", lambda *a: quiet)
    monkeypatch.setattr(proposer_refine, "_probe_lines", lambda *a, **k: ["head"])
    got = []

    def trigger_lines(runner, unit, tokens, scale, thresh):
        assert runner == "R"
        got.append(tokens)
        return ["T", "- x"], 2

    monkeypatch.setattr(proposer_refine, "_trigger_lines", trigger_lines)
    draft = _draft([("cat a", "dog a", 0.5)] * 3)
    fb, failures = proposer_refine.measure_round("R", _ident(), [_example(4.0)], draft)
    assert got == [draft.activating_tokens] and failures == 2 and "head\nT\n- x" in fb


def test_peaks_measure_every_token_when_the_encoding_has_no_mask(tiny_gpt2):
    import torch

    from openinterpretability.harness.hooks import NeuronHookRunner
    from tests.conftest import FakeTokenizer

    runner = NeuronHookRunner(tiny_gpt2, FakeTokenizer())
    full = runner.encode

    def no_mask(texts):
        return {k: v for k, v in full(texts).items() if k != "attention_mask"}

    runner.encode = no_mask

    class Unit:
        skip_first = False

        def strengths(self, r, encoded):
            out = torch.zeros_like(encoded["input_ids"], dtype=torch.float32)
            out[0, 1] = 2.0
            return out

    (peak,) = proposer_refine._peaks(runner, Unit(), ["the cat sat"])
    assert peak[0] == 2.0 and peak[2] == 1
