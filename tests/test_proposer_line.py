"""The proposer prompt states the line, the active share and the weak band (#8946)."""

from __future__ import annotations

import pytest

from openinterpretability.agents import proposer_line
from openinterpretability.agents.proposer import ProposerAgent
from openinterpretability.agents.proposer_line import (
    BROAD_SHARE,
    WEAK_BAND_TOP,
    WEAK_SNIPPETS,
    format_activation_line,
    format_near_misses,
    weak_band_tokens,
    weak_snippet,
)
from openinterpretability.agents.proposer_method import PROPOSER_METHOD
from openinterpretability.core.analysis.examples import NearMiss, NearMisses
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import (
    ActivatingExample,
    Histogram,
    NeuronIdentifier,
    ReviewPolicy,
)

LINE = ReviewPolicy().activation_threshold
SCALE = 4.0


def _example(tokens: list[str], activations: list[float]) -> ActivatingExample:
    peak = max(range(len(activations)), key=activations.__getitem__)
    return ActivatingExample(
        text="".join(tokens), tokens=tokens, activations=activations,
        max_activation=max(activations), max_token_index=peak,
    )  # fmt: skip


def _weak(fraction_of_band: float) -> float:
    """A strength inside the weak band: 0 is the line and 1 the band's top."""
    low, high = LINE * SCALE, WEAK_BAND_TOP * SCALE
    return low + fraction_of_band * (high - low)


def _histogram(share: float) -> Histogram:
    """A histogram whose share at or above the line is exactly ``share`` (of 10,000 tokens)."""
    above = round(share * 10_000)
    return Histogram(bin_edges=[0.0, LINE * SCALE, SCALE], counts=[10_000 - above, above])


def test_the_note_gives_the_line_from_the_policy_and_the_active_share():
    examples = [_example(["a", "b"], [0.0, SCALE])]
    note = format_activation_line(examples, _histogram(0.02))
    assert note.startswith(
        f"Activation line: the review counts a text as active when its peak strength is at "
        f"least {LINE:g} × this unit's max ({LINE * SCALE:.4g} of {SCALE:.4g})."
    )
    assert "The unit is at or above the line on 2.0% of the scan's tokens." in note
    assert "broad unit" not in note


def test_a_unit_at_the_broad_share_is_called_broad():
    examples = [_example(["a", "b"], [0.0, SCALE])]
    note = format_activation_line(examples, _histogram(BROAD_SHARE))
    assert (
        f"on {BROAD_SHARE:.1%} of the scan's tokens. That is at least {BROAD_SHARE:.0%}, " in note
    )
    assert "so it is a broad unit: method rule 9 applies." in note
    below = format_activation_line(examples, _histogram(BROAD_SHARE - 0.0001))
    assert "broad unit" not in below


def test_the_line_follows_the_policy_given():
    policy = ReviewPolicy(activation_threshold=0.5)
    examples = [_example(["a", "b", "c"], [0.0, SCALE, 0.45 * SCALE])]
    note = format_activation_line(examples, None, policy=policy)
    assert f"at least 0.5 × this unit's max ({0.5 * SCALE:.4g} of {SCALE:.4g})" in note
    assert "of the scan's tokens" not in note  # no histogram, no share
    assert "none in the top examples' windows." in note  # 0.45 is under this line


def test_the_note_lists_weak_band_snippets_with_their_fraction_of_max():
    ex = _example(["x", " the", " cat", " sat"], [_weak(0.5), _weak(0.9), SCALE, 0.0])
    note = format_activation_line([ex])
    head = f"Weak-band snippets (a token from {LINE:g} to {WEAK_BAND_TOP:g} × max in [[ ]], "
    assert head in note
    assert f"1. ({_weak(0.9) / SCALE:.2f}) x[[ the]] cat sat\n" in note
    assert note.endswith("\n\n")


def test_no_positive_max_gives_no_note():
    assert format_activation_line([_example(["a"], [0.0])]) == ""


def test_weak_band_tokens_keep_the_band_and_skip_the_first_token_on_request():
    on_line, under, top = LINE * SCALE, LINE * SCALE - 1e-6, WEAK_BAND_TOP * SCALE
    ex = _example(["a", "b", "c", "d", "e"], [_weak(0.95), on_line, under, top, SCALE])
    assert [i for _, i in weak_band_tokens([ex], on_line, top)] == [0]  # the strongest
    assert [i for _, i in weak_band_tokens([ex], on_line, top, skip_first=True)] == [1]


def test_weak_band_tokens_take_one_new_token_from_each_example_up_to_the_limit():
    examples = [_example([f"t{n}", "p"], [_weak(0.5), SCALE]) for n in range(WEAK_SNIPPETS + 2)]
    repeat = _example(["t0", "u", "p"], [_weak(0.9), _weak(0.1), SCALE])
    picked = weak_band_tokens([examples[0], repeat, *examples[1:]], LINE * SCALE, _weak(1.0))
    assert len(picked) == WEAK_SNIPPETS
    assert [ex.tokens[i] for ex, i in picked] == ["t0", "u", "t1", "t2", "t3"]


def test_weak_snippet_cuts_both_sides():
    tokens = [f"{n} " for n in range(40)]
    ex = _example(tokens, [1.0] * 40)
    text = weak_snippet(ex, 20)
    before, after = proposer_line.WEAK_BEFORE, proposer_line.WEAK_AFTER
    expected = "".join(tokens[20 - before : 20]) + "[[20 ]]" + "".join(tokens[21 : 21 + after])
    assert text == f"…{expected}…"
    assert weak_snippet(ex, 0).startswith("[[0 ]]")
    assert not weak_snippet(ex, 39).endswith("…")


def test_the_proposal_prompt_carries_the_note_after_the_top_snippets():
    ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=2, pole="positive")
    examples = [_example(["x", " the", " cat"], [_weak(0.5), 0.0, SCALE])]
    prompt = ProposerAgent.proposal_prompt(ident, examples, histogram=_histogram(0.05))
    assert prompt.index("Top-activating snippets") < prompt.index("Activation line:")
    assert "on 5.0% of the scan's tokens" in prompt
    assert "broad unit" in prompt


def test_the_method_tells_a_broad_unit_to_describe_its_weak_band():
    assert "For a unit that the prompt calls broad (a neuron pole, a latent or a head)" in (
        PROPOSER_METHOD.replace("\n", " ")
    )
    assert "For a unit that the prompt doesn't call broad, prefer a narrow" in (
        PROPOSER_METHOD.replace("\n", " ")
    )


def _sampled(tokens: list[str], peak: int, strength: float) -> ActivatingExample:
    """A weak-band sample as the scan cuts it: its peak is its band token."""
    activations = [0.0] * len(tokens)
    activations[peak] = strength
    return ActivatingExample(
        text="".join(tokens), tokens=tokens, activations=activations,
        max_activation=strength, max_token_index=peak,
    )  # fmt: skip


def test_the_note_lists_the_scans_weak_band_sample_after_the_top_window_snippets():
    top = _example(["x", " the", " cat"], [_weak(0.5), 0.0, SCALE])
    sample = [_sampled([" a", " dog", " ran"], 1, _weak(0.8)), _sampled([" in"], 0, _weak(0.1))]
    note = format_activation_line([top], weak_sample=sample)
    head = (
        f"Weak-band sample (windows whose peak is from {LINE:g} to {WEAK_BAND_TOP:g} × max, "
        f"drawn at random from the whole scan, not the top examples; the peak in [[ ]]):\n"
    )
    assert note.index("Weak-band snippets") < note.index(head)
    listed = note[note.index(head) + len(head) :]
    assert f"1. ({_weak(0.8) / SCALE:.2f})  a[[ dog]] ran\n" in listed
    assert f"2. ({_weak(0.1) / SCALE:.2f}) [[ in]]\n" in listed
    assert note.endswith("\n\n")


def test_without_a_sample_the_note_has_no_sample_section():
    top = _example(["a", "b"], [0.0, SCALE])
    note = format_activation_line([top])
    assert "Weak-band sample" not in note
    assert note.endswith("none in the top examples' windows.\n\n")
    with_sample = format_activation_line([top], weak_sample=[_sampled(["c"], 0, _weak(0.5))])
    assert "none in the top examples' windows.\nWeak-band sample (" in with_sample


def test_the_proposal_prompt_and_propose_pass_the_sample_on(monkeypatch):
    ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=2, pole="positive")
    examples = [_example(["x", " cat"], [0.0, SCALE])]
    sample = [_sampled([" dog"], 0, _weak(0.5))]
    prompt = ProposerAgent.proposal_prompt(ident, examples, weak_sample=sample)
    assert "[[ dog]]" in prompt
    seen = {}

    def structured(self, schema, text):
        seen["prompt"] = text
        raise RuntimeError("stop")

    monkeypatch.setattr(ProposerAgent, "structured", structured)
    agent = ProposerAgent("external/test")
    with pytest.raises(RuntimeError, match="stop"):
        agent.propose(ident, examples, weak_sample=sample)
    assert "[[ dog]]" in seen["prompt"]


BOUNDARY = (
    "The unit's boundary is between these lists. The hypothesis must call the inactive "
    "windows inactive and the weakly active windows active.\n\n"
)


def _near(tokens: list[str], peak: int, strength: float) -> NearMiss:
    return NearMiss(example=_sampled(tokens, peak, strength), similarity=0.5)


def test_the_near_miss_lists_show_whole_windows_and_mark_only_the_weak_peaks():
    top = [_example(["b"], [SCALE / 2]), _example(["a"], [SCALE])]  # the largest sets the max
    long = [f" w{i}" for i in range(32)]
    inactive = _near(long, 30, LINE * SCALE / 2)
    weak = [_near([" a", " dog"], 1, _weak(0.5)), _near([" cat"], 0, _weak(0.25))]
    first = (
        f"Near but inactive: corpus windows that read like the top snippets, but peak below "
        f"{LINE:g} × max when measured alone:\n"
        + fence(f"1. ({LINE / 2:.2f}) {''.join(long)}")
        + "\n"
    )
    rows = f"1. ({_weak(0.5) / SCALE:.2f})  a[[ dog]]\n2. ({_weak(0.25) / SCALE:.2f}) [[ cat]]"
    second = (
        f"Near and weakly active: corpus windows that read like the top snippets, and peak "
        f"from {LINE:g} to {WEAK_BAND_TOP:g} × max when measured alone, with the peak in [[ ]]:\n"
        + fence(rows)
        + "\n"
    )
    both = NearMisses(inactive=[inactive], weak=weak)
    assert format_near_misses(both, top) == first + second + BOUNDARY
    assert format_near_misses(NearMisses(inactive=[inactive]), top) == first + BOUNDARY
    assert format_near_misses(NearMisses(weak=weak), top) == second + BOUNDARY
    assert format_near_misses(NearMisses(), []) == ""


def test_the_proposal_prompt_shows_the_near_misses_after_the_weak_band():
    ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=2, pole="positive")
    examples = [_example(["x", " cat"], [0.0, SCALE])]
    near = NearMisses(weak=[_near([" dog"], 0, _weak(0.5))])
    prompt = ProposerAgent.proposal_prompt(ident, examples, near_misses=near)
    assert format_activation_line(examples) + format_near_misses(near, examples) in prompt


def test_format_lens_and_confounds_include_unit_kind_and_top_tokens():
    from types import SimpleNamespace

    from openinterpretability.agents.proposer import format_confounds
    from openinterpretability.agents.proposer_line import format_lens

    lens = SimpleNamespace(
        jacobian_promoted=["cat"],
        jacobian_suppressed=["dog"],
        logit_promoted=["cat"],
        overlap=0.5,
        jacobian_kurtosis=8.2,
    )
    pole_text = format_lens(lens, SimpleNamespace(pole="positive", noun="neuron pole"))
    assert pole_text.startswith("Tokens this pole promotes via the Jacobian lens")
    head_text = format_lens(lens, SimpleNamespace(pole=None, noun="attention head"))
    assert head_text.startswith("Tokens this attention head promotes via the Jacobian lens")

    confounds = SimpleNamespace(
        token_r2=0.4,
        position_r2=0.1,
        trigger_tokens=[SimpleNamespace(token="foo"), SimpleNamespace(token="bar")],
        labels=None,
    )
    confound_text = format_confounds(confounds)
    assert "Highest mean-activation tokens: 'foo', 'bar'." in confound_text
