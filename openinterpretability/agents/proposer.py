"""Proposer agent: turns top-activating snippets into a falsifiable hypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from openinterpretability import wordnet
from openinterpretability.agents.base import LLMAgent
from openinterpretability.agents.probe_hints import pos_flag
from openinterpretability.agents.proposer_line import format_activation_line, format_correlated
from openinterpretability.agents.proposer_method import PROPOSER_METHOD
from openinterpretability.agents.proposer_profiles import (  # noqa: F401  (re-exported)
    format_dictionary_profile,
    format_head_profile,
    format_superposition_profile,
)
from openinterpretability.core.attribution import InputAttribution
from openinterpretability.core.confounds import MATCH_LABEL_SETS, NO_MATCH, NOT_SHOWN_TO_PROPOSER
from openinterpretability.core.fence import FENCE_RULE, fence
from openinterpretability.core.manifold import format_for_proposer as format_manifold
from openinterpretability.core.rivals import MAX_RIVALS
from openinterpretability.core.schemas import (
    ActivatingExample,
    ComponentIdentifier,
    ConfoundProfile,
    CorrelatedNeuron,
    CounterfactualPair,
    DictionaryProfile,
    ExperimentProvenance,
    HeadProfile,
    Histogram,
    LookaheadProfile,
    NeuronAuditSubmission,
    VocabularyLens,
)
from openinterpretability.core.steering import OUTPUT_EFFECT_HELP
from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.lookahead import ablation_profile
from openinterpretability.harness.units import Unit, max_strength, unit_of


class CounterfactualDraft(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    base_prompt: str = Field(
        description="A prompt the hypothesis predicts strongly activates the pole."
    )
    counterfactual_prompt: str = Field(
        description="A minimal edit of base_prompt that the hypothesis predicts changes activation."
    )
    expected_delta: float = Field(
        ge=-1.0,
        le=1.0,
        description="Predicted (base - counterfactual) activation as a fraction of max activation.",
    )
    rationale: str


class HypothesisDraft(BaseModel):  # noqa: D101 (a docstring would join the JSON schema that the agent reads)
    explanation: str = Field(
        description="One or two precise sentences: what input feature or upcoming-token "
        "preparation makes this pole fire."
    )
    activating_tokens: list[str] = Field(description="Representative tokens where the pole peaks.")
    mechanism: Literal["retrospective", "lookahead"] = Field(
        description="retrospective = reacts to tokens already seen; "
        "lookahead = prepares a specific upcoming token."
    )
    target_upcoming_tokens: list[str] = Field(
        default_factory=list, description="For lookahead neurons: the tokens being prepared."
    )
    counterfactuals: list[CounterfactualDraft] = Field(min_length=3, max_length=10)
    rivals: list[str] = Field(
        default_factory=list,
        max_length=MAX_RIVALS,
        description="Up to three rival readings, one sentence each: other explanations that "
        "fit the same top examples but predict differently on new text. The review scores "
        "each one on its probes beside the hypothesis (reported, not gated).",
    )
    output_effect: str | None = Field(default=None, description=OUTPUT_EFFECT_HELP)
    wordnet_synset: str | None = Field(
        default=None,
        description="If the hypothesis claims a WordNet noun category, its synset "
        "(e.g. 'city.n.01'); otherwise null.",
    )
    boundary_probes: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="4-8 short hard-negative probes sharing surface tokens or structure with "
        "the top examples that your hypothesis predicts stay inactive (< 0.25 * max); "
        "measured live before finalizing.",
    )


# Agents see a window of tokens around each example's peak, not the whole scanned
# document. They also don't see near-duplicates of an earlier example. --full-snippets
# turns both off.
SNIPPET_BEFORE = 48
SNIPPET_AFTER = 16
NEAR_DUPLICATE = 0.8


def snippet_window(ex: ActivatingExample, full: bool = False) -> range:
    """The token positions that the agents see of ``ex``: around its peak, or all with ``full``."""
    if full:
        return range(len(ex.tokens))
    peak = ex.max_token_index
    return range(max(0, peak - SNIPPET_BEFORE), min(len(ex.tokens), peak + SNIPPET_AFTER + 1))


def snippet(ex: ActivatingExample, full: bool = False) -> str:
    """The example's text with the peak token in [[ ]], cut to its window with … marks."""
    window = snippet_window(ex, full)
    marked = "".join(
        f"[[{ex.tokens[i]}]]" if i == ex.max_token_index else ex.tokens[i] for i in window
    )
    start = "…" if window.start > 0 else ""
    end = "…" if window.stop < len(ex.tokens) else ""
    return start + marked + end


def label_note(ex: ActivatingExample) -> str:
    """The peak token's labels (``"language fr"``), or ``""`` if the scan had none."""
    labels = (ex.peak_labels or {}).items()
    shown = ((n, label) for n, label in labels if n not in NOT_SHOWN_TO_PROPOSER)
    return ", ".join(f"{name} {label}" for name, label in shown if label != NO_MATCH)


def distinct_examples(
    examples: Sequence[ActivatingExample], limit: int, full: bool = False
) -> tuple[list[tuple[int, ActivatingExample]], list[int]]:
    """Return the first ``limit`` examples, numbered from 1, and the numbers dropped.

    An example is dropped when its window shares at least NEAR_DUPLICATE of its distinct
    tokens with the window of an earlier kept example. Numbers stay those of the scan's
    order, which input attribution cites.
    """
    kept: list[tuple[int, ActivatingExample]] = []
    dropped: list[int] = []
    seen: list[set[str]] = []
    for n, ex in enumerate(examples[:limit], 1):
        tokens = {ex.tokens[i] for i in snippet_window(ex)}
        if not full and any(len(tokens & s) >= NEAR_DUPLICATE * len(tokens | s) for s in seen):
            dropped.append(n)
            continue
        seen.append(tokens)
        kept.append((n, ex))
    return kept, dropped


def dropped_note(dropped: Sequence[int]) -> str:
    """The note that lists examples left out as near-duplicates, or "" for none."""
    if not dropped:
        return ""
    numbers = ", ".join(map(str, dropped))
    return f"(Omitted as near-duplicates of an earlier example: {numbers}.)\n"


def format_review_examples(examples: Sequence[ActivatingExample], full: bool = False) -> str:
    """The reviewer's view of the top 10 examples: text only, no strengths."""
    if full:  # the prompt before windowing, for A/B comparison
        listed = "\n".join(f"{n}. {_noted(e)}{e.text}" for n, e in enumerate(examples[:10], 1))
        return f"Top-activating examples:\n{fence(listed or '(none)')}\n\n"
    kept, dropped = distinct_examples(examples, 10)
    listed = "\n".join(f"{n}. {_noted(e)}{snippet(e)}" for n, e in kept) or "(none)"
    note = "\n" + dropped_note(dropped).rstrip() if dropped else ""
    head = "Top-activating examples (peak token in [[ ]], … where cut):"
    return f"{head}\n{fence(listed)}{note}\n\n"


def _noted(ex: ActivatingExample) -> str:
    note = label_note(ex)
    return f"({note}) " if note else ""


def format_examples(
    examples: Sequence[ActivatingExample], max_examples: int = 20, full: bool = False
) -> str:
    """Render examples with the peak token in [[double brackets]] and per-token strengths."""
    lines = []
    kept, dropped = distinct_examples(examples, max_examples, full)
    for n, ex in kept:
        marked = snippet(ex, full)
        window = range(max(0, ex.max_token_index - 3), min(len(ex.tokens), ex.max_token_index + 2))
        context = ", ".join(f"{ex.tokens[i]!r}:{ex.activations[i]:.2f}" for i in window)
        note = label_note(ex)
        head = f"max {ex.max_activation:.3f}" + (f", {note}" if note else "")
        lines.append(f"{n}. ({head}) {marked}\n   around peak: {context}")
        if ex.attends_to:
            attended = ", ".join(
                f"{ex.tokens[i]!r} (token {i - ex.max_token_index:+d}, weight {w:.2f})"
                for i, w in zip(ex.attends_to, ex.attention_weights, strict=True)
            )
            lines.append(f"   peak attends to: {attended}")
    return "\n".join(lines) + ("\n" + dropped_note(dropped).rstrip() if dropped else "")


def format_input_attribution(attribution: InputAttribution) -> str:
    """Where in the context the pole's peaks come from, for the proposer and the reviewer."""
    if not attribution.examples:
        return ""
    n = len(attribution.examples)
    text = (
        f"Input attribution (integrated gradients over the input tokens, at the peak of "
        f"{n} top examples; the path integral converged on {attribution.converged}): "
    )
    if attribution.distances:
        shares = {d.min_distance: d.share for d in attribution.distances}
        far = sum(d.share for d in attribution.distances if d.min_distance > 16)
        text += (
            f"{shares[0]:.0%} of it is on the peak token itself, {shares[1]:.0%} on the "
            f"token before and {far:.0%} more than 16 tokens back (mean distance "
            f"{attribution.mean_distance:.1f} tokens). "
        )
    if attribution.ablation_agreement is not None:
        text += (
            f"Replacing one token at a time agrees with it at rho = "
            f"{attribution.ablation_agreement:+.2f}. "
        )
    lines = [
        text + "Tokens driving each peak most, as offset from the peak: share of the "
        "activation (attribution / effect of replacing that token alone; trust the second "
        "where an example did not converge):"
    ]
    for ex in attribution.examples:
        tokens = ", ".join(
            f"{t.token!r} ({t.offset:+d}) {t.attribution:.2f}/"
            + ("?" if t.ablation_effect is None else f"{t.ablation_effect:.2f}")
            for t in ex.top
        )
        note = "" if ex.converged else " (not converged)"
        lines.append(f"  example {ex.example + 1}, peak {ex.peak_token!r}{note}: {tokens}")
    return "\n".join(lines) + "\n"


# Protocol 0.8: how a unit with a first-token floor is read, for every agent that writes
# prompts for one.
FIRST_TOKEN_UNMEASURED = (
    "This unit has a first-token floor: at a text's first token it is active whatever the "  # noqa: S105  (prompt text, not a password)
    "token is, so it is not measured there. A prompt's strength is its peak over every "
    "token but the first, so every prompt needs at least two tokens, and a trigger that "
    "opens a prompt is not seen. Its examples show the first token's strength, but it "
    "never counts.\n"
)


class ProposerAgent(LLMAgent):
    """The proposer: writes a falsifiable hypothesis from the scan evidence."""

    role = "proposer"
    system_prompt = (
        "You are a mechanistic interpretability researcher auditing a single unit, a native "
        "MLP neuron pole or attention head, or a latent of a sparse dictionary trained on an "
        "MLP layer, in an open-weight language model. Activations "
        "are strengths (non-negative; larger = more active). Propose the most specific "
        "hypothesis that explains the evidence and that could be falsified. Decide explicitly "
        "whether the unit reacts to what has already been read (retrospective) or prepares a "
        "particular upcoming token (lookahead): lookahead neurons often peak on the token "
        "*before* the predicted one, and their promoted-token list is informative. Write "
        "minimal-pair "
        "counterfactuals that change as little text as possible, including at least one "
        "control pair with expected_delta near 0. Give two rival readings that fit the same "
        "examples but predict differently elsewhere: the review scores them beside your "
        "hypothesis.\n" + PROPOSER_METHOD + "\n" + FENCE_RULE  # the fence rule stays last
    )

    def propose(
        self,
        identifier: ComponentIdentifier,
        examples: Sequence[ActivatingExample],
        lens: VocabularyLens | None = None,
        confounds: ConfoundProfile | None = None,
        correlated: Sequence[CorrelatedNeuron] = (),
        head_profile: HeadProfile | None = None,
        attribution: InputAttribution | None = None,
        dictionary_profile: DictionaryProfile | None = None,
        first_token_floor: bool = False,
        full_snippets: bool = False,
        related: str = "",
        superposition_profile=None,
        manifold=None,
        runner: NeuronHookRunner | None = None,
        histogram: Histogram | None = None,
        weak_sample: Sequence[ActivatingExample] = (),
    ) -> HypothesisDraft:
        """Ask the proposer for a hypothesis about ``identifier``.

        With a ``runner`` and a direct API model, it measures Call 1's draft on the model. Then
        it refines the draft, for up to ``proposer_refine.REFINE_ROUNDS`` rounds (#8208, #7005).
        """
        prompt = self.proposal_prompt(
            identifier, examples, lens, confounds, correlated, head_profile, attribution,
            dictionary_profile, first_token_floor, full_snippets, related, superposition_profile,
            manifold, histogram, weak_sample,
        )  # fmt: skip
        draft = self.structured(HypothesisDraft, prompt)
        if runner is not None and not self.model.startswith("external/"):
            from openinterpretability.agents.proposer_refine import refine_draft

            return refine_draft(
                self, prompt, draft, runner, identifier, examples, head_profile=head_profile,
                dictionary_profile=dictionary_profile, first_token_floor=first_token_floor,
                superposition_profile=superposition_profile,
            )  # fmt: skip
        return draft

    @staticmethod
    def proposal_prompt(
        identifier: ComponentIdentifier,
        examples: Sequence[ActivatingExample],
        lens: VocabularyLens | None = None,
        confounds: ConfoundProfile | None = None,
        correlated: Sequence[CorrelatedNeuron] = (),
        head_profile: HeadProfile | None = None,
        attribution: InputAttribution | None = None,
        dictionary_profile: DictionaryProfile | None = None,
        first_token_floor: bool = False,
        full_snippets: bool = False,
        related: str = "",
        superposition_profile=None,
        manifold=None,
        histogram: Histogram | None = None,
        weak_sample: Sequence[ActivatingExample] = (),
    ) -> str:
        """Return the task text that the proposer answers.

        It gives the scan evidence for one unit, then what other research links to it.
        After the top snippets come the activation line, the active share from ``histogram``
        and weak-band snippets (#8946). These come from the top examples' windows. Then
        come the windows of ``weak_sample``, the scan's sample across the corpus (#9072).
        ``related`` is the unit's studied sister neurons
        (:func:`openinterpretability.sisters.format_sisters`).
        """
        prompt = f"{identifier.noun.capitalize()}: {identifier}\n\n"
        if first_token_floor:
            prompt += FIRST_TOKEN_UNMEASURED + "\n"
        if head_profile is not None:
            prompt += format_head_profile(head_profile) + "\n"
        if dictionary_profile is not None:
            prompt += format_dictionary_profile(dictionary_profile) + "\n"
        if superposition_profile is not None:
            prompt += format_superposition_profile(superposition_profile) + "\n"
        window = (
            ""
            if full_snippets
            else f"; up to {SNIPPET_BEFORE} tokens before it and {SNIPPET_AFTER} after, … where cut"
        )
        prompt += (
            f"Top-activating snippets (peak token in [[ ]]{window}):\n"
            f"{fence(format_examples(examples, full=full_snippets))}\n\n"
        )
        prompt += format_activation_line(
            examples, histogram, first_token_floor, weak_sample=weak_sample
        )
        if lens is not None:
            prompt += format_lens(lens, identifier)
        if confounds is not None:
            prompt += format_confounds(confounds) + pos_flag(confounds)
        prompt += wordnet.format_for_proposer(examples, wordnet.lexicon())
        if correlated:
            prompt += format_correlated(correlated)
        if manifold is not None:
            prompt += format_manifold(manifold)
        if attribution is not None:
            prompt += "\n" + format_input_attribution(attribution)
        if related:
            prompt += "\n" + related
        return prompt

    def build_submission(
        self,
        identifier: ComponentIdentifier,
        draft: HypothesisDraft,
        *,
        runner: NeuronHookRunner | None = None,
        examples: Sequence[ActivatingExample] = (),
        histogram: Histogram | None = None,
        confounds: ConfoundProfile | None = None,
        correlated: Sequence[CorrelatedNeuron] = (),
        provenance: ExperimentProvenance | None = None,
        vocabulary_lens: VocabularyLens | None = None,
        input_attribution: InputAttribution | None = None,
        head_profile: HeadProfile | None = None,
        dictionary_profile: DictionaryProfile | None = None,
        first_token_floor: bool | None = None,
        superposition_profile=None,
        manifold=None,
    ) -> NeuronAuditSubmission:
        """Convert a draft into a submission, measuring evidence with ``runner`` if given."""
        max_act = max((e.max_activation for e in examples), default=0.0) or None
        pairs, lookahead = draft_claims(draft)
        is_head = identifier.kind == "attn_head"
        if runner is not None and max_act:
            unit = unit_of(
                identifier, head_profile, dictionary_profile, bool(first_token_floor),
                superposition_profile,
            )  # fmt: skip
            pairs, lookahead = measure_claims(runner, unit, pairs, lookahead, max_act)

        return NeuronAuditSubmission(
            identifier=identifier,
            natural_language_explanation=draft.explanation,
            activating_tokens=list(draft.activating_tokens),
            rival_explanations=list(draft.rivals),
            output_effect=draft.output_effect,
            counterfactuals=pairs,
            lookahead=lookahead,
            submitting_agent_model=self.model,
            max_activation=max_act,
            top_examples=list(examples),
            activation_histogram=histogram,
            first_token_floor=first_token_floor,
            model_num_layers=runner.n_layers if runner is not None else None,
            model_mlp_width=runner.mlp_width(identifier.layer) if runner is not None else None,
            model_n_heads=runner.n_heads if runner is not None and is_head else None,
            provenance=provenance,
            confounds=confounds,
            correlated_neurons=list(correlated),
            vocabulary_lens=vocabulary_lens,
            input_attribution=input_attribution,
            head_profile=head_profile,
            dictionary_profile=dictionary_profile,
            superposition_profile=superposition_profile,
            manifold=manifold,
        )


def format_lens(lens: VocabularyLens, identifier: ComponentIdentifier) -> str:
    """The proposer's note on the tokens that the unit promotes and suppresses."""
    return (
        f"Tokens this {'pole' if identifier.pole else identifier.noun} promotes via the "
        f"Jacobian lens (its output direction "
        f"transported to the final layer; reliable in middle layers): "
        f"{', '.join(map(repr, lens.jacobian_promoted))}; suppresses: "
        f"{', '.join(map(repr, lens.jacobian_suppressed))}. "
        f"Logit lens (no transport): {', '.join(map(repr, lens.logit_promoted))}. "
        f"Lens agreement {lens.overlap:.0%}; peakedness (kurtosis) "
        f"{lens.jacobian_kurtosis:.1f}, where ~3 means no specific token set.\n"
    )


def format_confounds(confounds: ConfoundProfile) -> str:
    """The proposer's note on how much token identity, position and labels explain."""
    top = ", ".join(repr(t.token) for t in confounds.trigger_tokens[:10])
    labels = "".join(
        f" {name.capitalize()} explains {c.r2:.0%} ({c.mutual_information_bits:.3f} bits); "
        f"active tokens by {name}: "
        f"{', '.join(f'{s.label} {s.active}/{s.count}' for s in c.levels[:10])}."
        for name, c in (confounds.labels or {}).items()
        if name not in NOT_SHOWN_TO_PROPOSER
        and (name not in MATCH_LABEL_SETS or c.has_active_match)
    )
    return (
        f"\nConfounds: token identity explains {confounds.token_r2:.0%} of activation "
        f"variance, position {confounds.position_r2:.0%}.{labels} Highest mean-activation "
        f"tokens: {top}. Your hypothesis must predict activity better than "
        f"'fires on these tokens'.\n"
    )


def draft_claims(draft: HypothesisDraft) -> tuple[list[CounterfactualPair], LookaheadProfile]:
    """The draft's counterfactual pairs (dropping unedited ones) and mechanism, unmeasured."""
    pairs = [
        CounterfactualPair(
            base_prompt=cf.base_prompt,
            counterfactual_prompt=cf.counterfactual_prompt,
            expected_delta=cf.expected_delta,
        )
        for cf in draft.counterfactuals
        if cf.base_prompt != cf.counterfactual_prompt
    ]
    lookahead = LookaheadProfile(
        is_lookahead=draft.mechanism == "lookahead",
        target_upcoming_tokens=list(draft.target_upcoming_tokens),
        kl_divergence=0.0,
    )
    return pairs, lookahead


def measure_claims(runner, unit: Unit, pairs, lookahead: LookaheadProfile, max_act: float):
    """Each pair's observed delta, and the ablation KL on the base prompts."""
    pairs = [
        pair.model_copy(update={"observed_delta": observed_delta(runner, unit, pair, max_act)})
        for pair in pairs
    ]
    prompts = [p.base_prompt for p in pairs]
    measured = ablation_profile(runner, prompts, unit.ablation(runner))
    # Keep the proposer's claim; record the measured KL as evidence for review.
    return pairs, lookahead.model_copy(update={"kl_divergence": measured.kl_divergence})


def observed_delta(
    runner: NeuronHookRunner, unit: Unit, pair: CounterfactualPair, scale: float
) -> float:
    """Measured (base - counterfactual) max strength, normalised by ``scale``."""
    base = max_strength(runner, unit, pair.base_prompt)
    cf = max_strength(runner, unit, pair.counterfactual_prompt)
    return round((base - cf) / scale, 6)
