"""Proposer agent: turns top-activating snippets into a falsifiable hypothesis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from openinterpretability.agents.base import LLMAgent
from openinterpretability.agents.probe_hints import pos_flag
from openinterpretability.agents.proposer_format import (  # noqa: F401  (re-exported)
    NEAR_DUPLICATE,
    SNIPPET_AFTER,
    SNIPPET_BEFORE,
    _noted,
    distinct_examples,
    dropped_note,
    format_confounds,
    format_examples,
    format_input_attribution,
    format_review_examples,
    label_note,
    snippet,
    snippet_window,
)
from openinterpretability.agents.proposer_line import (
    format_activation_line,
    format_correlated,
    format_lens,
    format_near_misses,
    format_token_change,
)
from openinterpretability.agents.proposer_method import PROPOSER_METHOD
from openinterpretability.agents.proposer_profiles import (  # noqa: F401  (re-exported)
    format_dictionary_profile,
    format_head_profile,
    format_superposition_profile,
)
from openinterpretability.core.analysis.attribution import InputAttribution
from openinterpretability.core.analysis.manifold import format_for_proposer as format_manifold
from openinterpretability.core.analysis.rivals import MAX_RIVALS
from openinterpretability.core.analysis.steering import OUTPUT_EFFECT_HELP
from openinterpretability.core.analysis.token_change import TokenChange
from openinterpretability.core.fence import FENCE_RULE, fence
from openinterpretability.core.runtime.self_check import (
    DRAFTS_CONSIDERED_HELP,
    MAX_SELF_CHECKS,
    SELF_CHECKS_HELP,
    SelfCheckDraft,
)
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
    NearMisses,
    NeuronAuditSubmission,
    VocabularyLens,
)
from openinterpretability.corpora import wordnet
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
    self_checks: list[SelfCheckDraft] = Field(
        default_factory=list, max_length=MAX_SELF_CHECKS, description=SELF_CHECKS_HELP
    )
    drafts_considered: int | None = Field(default=None, ge=1, description=DRAFTS_CONSIDERED_HELP)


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
        near_misses: NearMisses | None = None,
        token_change: TokenChange | None = None,
    ) -> HypothesisDraft:
        """Ask the proposer for a hypothesis about ``identifier``.

        With a ``runner`` and a direct API model, it measures Call 1's draft on the model. Then
        it refines the draft, for up to ``proposer_refine.REFINE_ROUNDS`` rounds (#8208, #7005).

        Args:
            identifier: Unit being audited (neuron pole, attention head, feature or superposition).
            examples: Top-activating scan examples for the unit.
            lens: Optional vocabulary projection lens for input and output weights.
            confounds: Optional confound profile from the scan.
            correlated: Correlated neurons or partner units found during the scan.
            head_profile: Optional attention-head profile when auditing a head.
            attribution: Optional input attribution over the unit's top examples.
            dictionary_profile: Optional dictionary latent profile when auditing a feature.
            first_token_floor: Whether the unit has a first-token floor and skips token 0.
            full_snippets: Whether to show full untruncated snippets instead of peak windows.
            related: Optional formatted notes on studied sister units.
            superposition_profile: Optional superposition profile when auditing a direction.
            manifold: Optional activation manifold summary for the unit.
            runner: Optional model runner for live Call 1 self-check and refinement.
            histogram: Optional scan activation histogram used for active-share notes.
            weak_sample: Optional scan examples sampled from the weak activation band.
            near_misses: Optional corpus windows like the top examples, not strongly active.
            token_change: Optional tokens whose logits move most when the unit is steered.

        Returns:
            Structured hypothesis draft, refined on the model when ``runner`` is given.
        """
        prompt = self.proposal_prompt(
            identifier, examples, lens, confounds, correlated, head_profile, attribution,
            dictionary_profile, first_token_floor, full_snippets, related, superposition_profile,
            manifold, histogram, weak_sample, near_misses, token_change,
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
        near_misses: NearMisses | None = None,
        token_change: TokenChange | None = None,
    ) -> str:
        """Return the task text that the proposer answers.

        It gives the scan evidence for one unit, then what other research links to it.
        After the top snippets come the activation line, the active share from ``histogram``
        and weak-band snippets (#8946). These come from the top examples' windows. Then
        come the windows of ``weak_sample``, the scan's sample across the corpus (#9072), and
        ``near_misses``, the windows most like the top examples (#9208).
        ``related`` is the unit's studied sister neurons
        (:func:`openinterpretability.crossmodel.sisters.format_sisters`).

        Args:
            identifier: Unit being audited (neuron pole, attention head, feature or superposition).
            examples: Top-activating scan examples for the unit.
            lens: Optional vocabulary projection lens for input and output weights.
            confounds: Optional confound profile from the scan.
            correlated: Correlated neurons or partner units found during the scan.
            head_profile: Optional attention-head profile when auditing a head.
            attribution: Optional input attribution over the unit's top examples.
            dictionary_profile: Optional dictionary latent profile when auditing a feature.
            first_token_floor: Whether the unit has a first-token floor and skips token 0.
            full_snippets: Whether to show full untruncated snippets instead of peak windows.
            related: Optional formatted notes on studied sister units.
            superposition_profile: Optional superposition profile when auditing a direction.
            manifold: Optional activation manifold summary for the unit.
            histogram: Optional scan activation histogram used for active-share notes.
            weak_sample: Optional scan examples sampled from the weak activation band.
            near_misses: Optional corpus windows like the top examples, not strongly active.
            token_change: Optional tokens whose logits move most when the unit is steered.

        Returns:
            Prompt text with scan snippets, statistics, confounds and related notes.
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
        prompt += format_near_misses(near_misses, examples)
        if lens is not None:
            prompt += format_lens(lens, identifier)
        prompt += format_token_change(token_change, identifier)
        if confounds is not None:
            prompt += format_confounds(confounds) + pos_flag(confounds)
        prompt += wordnet.format_for_proposer(examples, wordnet.lexicon())
        if correlated:
            prompt += format_correlated(correlated)
        if manifold is not None:
            prompt += format_manifold(manifold)
        if attribution is not None:
            prompt += "\n" + format_input_attribution(attribution)
        # Keep sister notes last so prior claims do not anchor the draft on direct scan evidence.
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
        """Convert a draft into a submission, measuring evidence with ``runner`` if given.

        Args:
            identifier: Unit that the hypothesis describes.
            draft: Hypothesis draft produced by the proposer agent.
            runner: Optional model runner used to measure counterfactuals and lookahead KL.
            examples: Top-activating scan examples stored on the submission.
            histogram: Optional scan activation histogram stored on the submission.
            confounds: Optional scan confound profile stored on the submission.
            correlated: Correlated neurons stored on the submission.
            provenance: Optional scan and audit provenance metadata.
            vocabulary_lens: Optional vocabulary projection lens stored on the submission.
            input_attribution: Optional input attribution stored on the submission.
            head_profile: Optional attention-head profile stored on the submission.
            dictionary_profile: Optional dictionary latent profile stored on the submission.
            first_token_floor: Whether the unit has a first-token floor, or None if unknown.
            superposition_profile: Optional superposition profile stored on the submission.
            manifold: Optional activation manifold summary stored on the submission.

        Returns:
            Audit submission holding the draft's claims and any measured evidence.

        Examples:
            >>> from openinterpretability.core.schemas import NeuronIdentifier
            >>> ident = NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive")
            >>> cf = CounterfactualDraft(
            ...     base_prompt="a", counterfactual_prompt="b", expected_delta=0.5, rationale="r"
            ... )
            >>> draft = HypothesisDraft(
            ...     explanation="Fires on a.", activating_tokens=["a"],
            ...     mechanism="retrospective", counterfactuals=[cf, cf, cf],
            ... )
            >>> sub = ProposerAgent(model="openai/gpt-5").build_submission(ident, draft)
            >>> (sub.natural_language_explanation, len(sub.counterfactuals))
            ('Fires on a.', 3)
        """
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


def draft_claims(draft: HypothesisDraft) -> tuple[list[CounterfactualPair], LookaheadProfile]:
    """The draft's counterfactual pairs (dropping unedited ones) and mechanism, unmeasured.

    Args:
        draft: Hypothesis draft whose counterfactuals and mechanism claim are extracted.

    Returns:
        Tuple ``(pairs, lookahead)`` with unedited pairs dropped and zero measured KL.

    Examples:
        >>> cf = CounterfactualDraft(
        ...     base_prompt="a", counterfactual_prompt="b", expected_delta=0.5, rationale="r"
        ... )
        >>> same = CounterfactualDraft(
        ...     base_prompt="a", counterfactual_prompt="a", expected_delta=0.0, rationale="r"
        ... )
        >>> draft = HypothesisDraft(
        ...     explanation="Fires on a.", activating_tokens=["a"],
        ...     mechanism="lookahead", target_upcoming_tokens=["x"],
        ...     counterfactuals=[cf, cf, same],
        ... )
        >>> pairs, lookahead = draft_claims(draft)
        >>> (len(pairs), lookahead.is_lookahead)
        (2, True)
    """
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
    """Each pair's observed delta, and the ablation KL on the base prompts.

    Args:
        runner: Model hook runner used to measure strengths and ablation KL.
        unit: Audited unit whose strength and ablation hook are evaluated.
        pairs: Counterfactual pairs whose observed deltas are measured.
        lookahead: Claimed lookahead profile updated with measured ablation KL.
        max_act: Maximum scan activation used to normalize each observed delta.

    Returns:
        Tuple ``(pairs, lookahead)`` with observed deltas and measured ablation KL filled in.
    """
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
    """Measured (base - counterfactual) max strength, normalised by ``scale``.

    Args:
        runner: Model hook runner that evaluates both prompts in ``pair``.
        unit: Audited unit whose peak activation strength is measured.
        pair: Counterfactual pair holding base and counterfactual prompts.
        scale: Normalization factor, usually the unit's maximum scan activation.

    Returns:
        Normalized ``(base - counterfactual) / scale`` delta rounded to 6 decimals.
    """
    base = max_strength(runner, unit, pair.base_prompt)
    cf = max_strength(runner, unit, pair.counterfactual_prompt)
    return round((base - cf) / scale, 6)
