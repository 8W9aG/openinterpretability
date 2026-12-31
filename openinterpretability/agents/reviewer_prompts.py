"""Prompt text and builders for the reviewer agent.

:mod:`openinterpretability.agents.reviewer` owns the reviewer class, probe schemas and
deterministic verdict code. This module holds the prompt wording and builders so the
reviewer module stays within the file line limit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from openinterpretability.agents import token_check
from openinterpretability.agents.probe_hints import (
    LANGUAGE_PROBES,
    POS_CHECK,
    POS_PROBES,
    SYNTAX_PROBES,
    has_language_labels,
    has_pos_labels,
    has_syntax_labels,
)
from openinterpretability.agents.proposer import FIRST_TOKEN_UNMEASURED
from openinterpretability.agents.proposer_format import (
    format_input_attribution,
    format_review_examples,
)
from openinterpretability.answers.inverse_claims import count_line
from openinterpretability.core.analysis.rivals import rival_prompt
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import MAX_PROBES, NeuronAuditSubmission
from openinterpretability.corpora import wordnet
from openinterpretability.harness.confounds import length_warning
from openinterpretability.scans import prior_art

if TYPE_CHECKING:
    from openinterpretability.agents.reviewer import AdversarialProbe

# Probes in two groups of very different lengths can be told apart by length alone. Since
# protocol 0.9 the confound baseline includes that rule (issue #3525), so the reviewer is
# asked to match lengths (and warned: harness.confounds.length_warning).
LENGTH_MATCHED = (
    " Give the hard negatives and the positive holdouts similar lengths in tokens. The "
    "review compares the hypothesis with a rule that reads only a probe's length. If your "
    "holdouts are much longer than your negatives, that rule can explain them as well as "
    "the hypothesis does, and the hypothesis fails."
)
HEAD_ACTIVITY = (
    "A head counts as active at a token when its write to the residual stream there is far "
    "from its average write: what it attends to and copies at that token is unusual. A "
    "probe is active if any of its tokens after the first is. Probes are measured on their "
    "own, so any earlier context a probe relies on (e.g. a repeated phrase) must be inside "
    "it.\n"
    "The head reads tokens, not words. When a hypothesis talks about repeats or matches, "
    "they are of tokens, and a token usually includes the space before it, so ' My' "
    "(after a space) and 'My' (at the start of the text or after a newline) are different "
    "tokens, while '. My' later in the text repeats '. My' earlier, however short or "
    "common. Label each probe by the repeats its tokens make, not by the words you read.\n"
)


def split(n: int) -> tuple[int, int]:
    """The hard negatives and positive holdouts that a set of ``n`` probes asks for.

    Args:
        n: Total number of adversarial probes to request from the reviewer.

    Returns:
        Tuple of ``(hard_negatives, positive_holdouts)`` counts summing to ``n``.

    Examples:
        >>> split(15)
        (10, 5)
    """
    holdouts = max(4, round(n / 3))  # the system prompt asks for at least four
    return n - holdouts, holdouts


def build_probe_prompt(
    submission: NeuronAuditSubmission,
    n: int = MAX_PROBES,
    full_snippets: bool = False,
    related: str = "",
) -> str:
    """Build the task text that the reviewer answers to generate probes.

    It shows no activations of candidate probes. ``related`` is what other analyses
    link to the unit, so that the reviewer can probe where they disagree.

    Args:
        submission: Audit submission whose hypothesis and scan examples are shown.
        n: Target number of adversarial probes to request.
        full_snippets: Whether to show full untruncated example texts in the prompt.
        related: Optional notes on aligned latents and studied sister units.

    Returns:
        Full reviewer task prompt string.

    Examples:
        >>> from openinterpretability.core.schemas import (
        ...     CounterfactualPair, LookaheadProfile, NeuronAuditSubmission, NeuronIdentifier,
        ... )
        >>> sub = NeuronAuditSubmission(
        ...     identifier=NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive"),
        ...     natural_language_explanation="Fires on cats.",
        ...     activating_tokens=["cat"],
        ...     counterfactuals=[
        ...         CounterfactualPair(
        ...             base_prompt="cat sat", counterfactual_prompt="dog sat", expected_delta=0.5
        ...         )
        ...     ],
        ...     lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
        ...     submitting_agent_model="external/test",
        ... )
        >>> "Fires on cats." in build_probe_prompt(sub, n=12)
        True
    """
    mechanism = "lookahead" if submission.lookahead.is_lookahead else "retrospective"
    claim = (
        f"Hypothesis: {submission.natural_language_explanation}\n"
        f"Claimed activating tokens: {submission.activating_tokens}\n"
        f"Claimed mechanism: {mechanism}"
        f" {submission.lookahead.target_upcoming_tokens or ''}"
    )
    is_head = submission.identifier.kind == "attn_head"
    context = ""
    if submission.input_attribution is not None:
        context = format_input_attribution(submission.input_attribution)
    if context:
        context += (
            "Probes are measured on their own, so a probe contains only the context "
            "you write into it: vary the tokens above, not just the peak token.\n"
        )
    # Keep candidate activations out and place prior art after scan examples.
    return (
        f"{submission.identifier.noun.capitalize()}: {submission.identifier}\n"
        + (HEAD_ACTIVITY if is_head else "")
        + (FIRST_TOKEN_UNMEASURED if submission.first_token_floor else "")
        + f"The submitted hypothesis, which your probes test:\n{fence(claim)}\n"
        + rival_prompt(submission.rival_explanations, n)
        + format_review_examples(submission.top_examples, full_snippets)
        + (LANGUAGE_PROBES if has_language_labels(submission) else "")
        + (SYNTAX_PROBES if has_syntax_labels(submission) else "")
        + (POS_PROBES if has_pos_labels(submission) else "")
        + (
            wordnet.format_for_reviewer(submission.top_examples, wordnet.lexicon())
            if submission.top_examples
            else ""
        )
        + (f"{context}\n" if context else "")
        + (f"{related}\n" if related else "")
        + (f"{art}\n" if (art := prior_art.format_for_reviewer(submission.prior_art)) else "")
        + count_line(submission, n, *split(n))
        + LENGTH_MATCHED
    )


def build_token_check_prompt(
    submission: NeuronAuditSubmission,
    probes: Sequence[AdversarialProbe],
    tokenizer,
    flags: Sequence[bool] | None = None,
) -> str:
    """Build a second-pass prompt showing the reviewer's probes as exact model tokens.

    Then the reviewer can fix labels that it gave by reading words. It shows no
    activations: only the tokenizer runs.

    Args:
        submission: Audit submission whose hypothesis and activating tokens are checked.
        probes: First-pass adversarial probes written by the reviewer.
        tokenizer: Model tokenizer used to render each probe as exact model tokens.
        flags: Optional per-probe boolean flags marking Jev label disagreements.

    Returns:
        Full second-pass token-check prompt string.

    Examples:
        >>> from openinterpretability.agents.reviewer import AdversarialProbe
        >>> from openinterpretability.core.schemas import (
        ...     CounterfactualPair, LookaheadProfile, NeuronAuditSubmission, NeuronIdentifier,
        ... )
        >>> class _Tok:
        ...     def encode(self, text, add_special_tokens=False):
        ...         return list(range(len(text.split())))
        ...     def decode(self, ids):
        ...         return "tok"
        >>> sub = NeuronAuditSubmission(
        ...     identifier=NeuronIdentifier(model_name="m", layer=0, neuron_idx=1, pole="positive"),
        ...     natural_language_explanation="Fires on cats.",
        ...     activating_tokens=["cat"],
        ...     counterfactuals=[
        ...         CounterfactualPair(
        ...             base_prompt="cat sat", counterfactual_prompt="dog sat", expected_delta=0.5
        ...         )
        ...     ],
        ...     lookahead=LookaheadProfile(is_lookahead=False, kl_divergence=0.0),
        ...     submitting_agent_model="external/test",
        ... )
        >>> p = AdversarialProbe(text="cat sat", rationale="tests cat", expected_active=True)
        >>> "Here they are as the model's tokens." in build_token_check_prompt(sub, [p], _Tok())
        True
    """
    is_head = submission.identifier.kind == "attn_head"
    tagged = has_pos_labels(submission)
    blocks = []
    for n, probe in enumerate(probes):
        split_flag, block = token_check.probe_block(
            n, probe, tokenizer, submission.activating_tokens, is_head, tagged
        )
        # A split can change a label, so a split probe stays in full even when Jev
        # agrees with its label (#3592).
        flagged = flags is not None and flags[n]
        if flagged:
            block += "\n" + token_check.flag_line(probe.expected_active)
        elif flags is not None and not split_flag:
            block = token_check.short_line(n, probe.expected_active, probe.text)
        blocks.append((split_flag or flagged, block))
    short = flags is not None and not all(full for full, _ in blocks)
    repeats = (
        "Each 'repeated token runs' entry is a longest run of tokens that also occurs "
        "earlier in the probe, with its length in tokens.\n"
        if is_head
        else ""
    )
    unequal = length_warning(probes, tokenizer, bool(submission.first_token_floor))
    rebalance = f"{unequal} Rewrite some probes to match the lengths. " if unequal else ""
    return (
        build_probe_prompt(submission, len(probes))
        + "\n\nYou wrote the probes below. Here they are as the model's tokens. "
        + repeats
        + (POS_CHECK if tagged else "")
        + rebalance
        + "Check each label against what the hypothesis predicts for these tokens, not "
        "for the words. Where a label is wrong, rewrite the probe so it tests what you "
        "meant (preferred, to keep the share of hard negatives), or relabel it. Leave "
        "the other probes unchanged and write the whole probe set again.\n"
        + token_check.COMPACT_RULE
        + (token_check.SHORT_RULE if short else "")
        + token_check.listing(blocks)
    )
