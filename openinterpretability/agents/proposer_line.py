"""The proposer prompt's notes on the line, the weak band and the co-activating poles.

Most rejected hypotheses fail specificity (#8946). The reviewer's near misses fire just above
the line, in the weak band. On 2,128 records since 2026-11-20, the median failed hard
negative fired at 0.42 × max. VERIFIED also falls as the unit's active share rises. So the
prompt says where the line is, how much of the scan is at or above it, and what the weak band
looks like.
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.core.analysis.examples import WEAK_BAND_TOP
from openinterpretability.core.analysis.token_change import TokenChange
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import (
    ActivatingExample,
    ComponentIdentifier,
    CorrelatedNeuron,
    Histogram,
    NearMisses,
    ReviewPolicy,
    VocabularyLens,
)

BROAD_SHARE = 0.03
"""A unit active on at least this share of its scan's tokens is broad (#8946). On records
since 2026-11-20, 22% of neurons at 1–3% were VERIFIED, and 15% at 3–10%."""

WEAK_SNIPPETS = 5  # the most weak-band snippets that the prompt shows
WEAK_BEFORE, WEAK_AFTER = 12, 4  # tokens of context before and after a weak-band token


def weak_band_tokens(
    examples: Sequence[ActivatingExample], low: float, high: float, skip_first: bool = False
) -> list[tuple[ActivatingExample, int]]:
    """Return up to :data:`WEAK_SNIPPETS` tokens with ``low <= strength < high``.

    Each comes from a different example, in the examples' order. It is the strongest token in
    the band in its example. A token text already chosen is not chosen again, so the snippets
    show different tokens.

    Args:
        examples: The scan's top examples.
        low: The bottom of the band (the line), as a strength.
        high: The top of the band, as a strength.
        skip_first: Skip each example's first token (a unit with a first-token floor).

    Returns:
        ``(example, token index)`` pairs.

    Examples:
        >>> ex = ActivatingExample(text="abc", tokens=["a", "b", "c"],
        ...                        activations=[0.3, 1.0, 0.35], max_activation=1.0,
        ...                        max_token_index=1)
        >>> [i for _, i in weak_band_tokens([ex, ex], 0.25, 0.4)]
        [2, 0]
        >>> [i for _, i in weak_band_tokens([ex], 0.25, 0.4, skip_first=True)]
        [2]
    """
    chosen: list[tuple[ActivatingExample, int]] = []
    seen: set[str] = set()
    for ex in examples:
        start = int(skip_first)
        band = [
            i
            for i in range(start, len(ex.tokens))
            if low <= ex.activations[i] < high and ex.tokens[i] not in seen
        ]
        if not band:
            continue
        best = max(band, key=lambda i: ex.activations[i])
        seen.add(ex.tokens[best])
        chosen.append((ex, best))
        if len(chosen) == WEAK_SNIPPETS:
            break
    return chosen


def weak_snippet(ex: ActivatingExample, index: int) -> str:
    """Return the text around token ``index`` of ``ex``, with that token in [[ ]].

    Args:
        ex: The example.
        index: The token to mark.

    Returns:
        The snippet, with … where it is cut.

    Examples:
        >>> ex = ActivatingExample(text="abc", tokens=["a", "b", "c"],
        ...                        activations=[0.3, 1.0, 0.35], max_activation=1.0,
        ...                        max_token_index=1)
        >>> weak_snippet(ex, 2)
        'ab[[c]]'
    """
    lo, hi = max(0, index - WEAK_BEFORE), min(len(ex.tokens), index + WEAK_AFTER + 1)
    marked = "".join(f"[[{ex.tokens[i]}]]" if i == index else ex.tokens[i] for i in range(lo, hi))
    return ("…" if lo > 0 else "") + marked + ("…" if hi < len(ex.tokens) else "")


def format_activation_line(
    examples: Sequence[ActivatingExample],
    histogram: Histogram | None = None,
    skip_first: bool = False,
    policy: ReviewPolicy | None = None,
    weak_sample: Sequence[ActivatingExample] = (),
) -> str:
    """Return the prompt's note on the activation line, the active share and the weak band.

    The weak band shows snippets from the top examples' windows. After them come the
    scan's sample of windows whose peak is in the band, from across the corpus (#9072).

    Args:
        examples: The scan's top examples. The largest sets the unit's max.
        histogram: The scan's histogram of strengths, or ``None`` when the scan has none.
        skip_first: The unit has a first-token floor, so its first tokens are not measured.
        policy: The review policy that gives the line. The default policy if ``None``.
        weak_sample: The scan's weak-band sample. Each example's peak is its band token.

    Returns:
        The note, or ``""`` when the examples have no positive max.

    Examples:
        >>> format_activation_line([])
        ''
    """
    scale = max((e.max_activation for e in examples), default=0.0)
    if scale <= 0.0:
        return ""
    line = (policy or ReviewPolicy()).activation_threshold
    # The line first, then how much of the scan is above it, then what the weak band holds.
    text = (
        f"Activation line: the review counts a text as active when its peak strength is at "
        f"least {line:g} × this unit's max ({line * scale:.4g} of {scale:.4g}). A probe that "
        f"peaks only a little above the line is active, so the weak band matters as much as "
        f"the peaks."
    )
    if histogram is not None:
        share = histogram.share_at_least(line * scale)
        text += f" The unit is at or above the line on {share:.1%} of the scan's tokens."
        if share >= BROAD_SHARE:
            text += (
                f" That is at least {BROAD_SHARE:.0%}, so it is a broad unit: method rule 9 "
                f"applies."
            )
    picked = weak_band_tokens(examples, line * scale, WEAK_BAND_TOP * scale, skip_first)
    head = (
        f"\nWeak-band snippets (a token from {line:g} to {WEAK_BAND_TOP:g} × max in [[ ]], "
        f"from the top examples' windows; strength as a fraction of max):"
    )
    if picked:
        text += f"{head}\n{fence(_listed(picked, scale))}\n"
    else:
        text += f"{head} none in the top examples' windows.\n"
    if weak_sample:
        sampled = [(ex, ex.max_token_index) for ex in weak_sample]
        text += (
            f"Weak-band sample (windows whose peak is from {line:g} to {WEAK_BAND_TOP:g} × max, "
            f"drawn at random from the whole scan, not the top examples; the peak in [[ ]]):\n"
            f"{fence(_listed(sampled, scale))}\n"
        )
    return text + "\n"


def _listed(picked: Sequence[tuple[ActivatingExample, int]], scale: float) -> str:
    """Return the numbered snippets of ``picked``, each with its strength as a fraction of max.

    Args:
        picked: ``(example, token index)`` pairs. The token is the one in [[ ]].
        scale: The unit's max.
    """
    return "\n".join(
        f"{n}. ({ex.activations[i] / scale:.2f}) {weak_snippet(ex, i)}"
        for n, (ex, i) in enumerate(picked, 1)
    )


def format_near_misses(
    near_misses: NearMisses | None, examples: Sequence[ActivatingExample]
) -> str:
    """Return the prompt's lists of corpus windows that are like the top examples (#9208).

    Args:
        near_misses: The mined windows, or ``None`` when none were mined.
        examples: The scan's top examples. The largest sets the unit's max.

    Returns:
        One fenced list for the inactive windows and one for the weakly active ones. A list
        with no windows is left out.

    Examples:
        >>> format_near_misses(None, [])
        ''
    """
    if near_misses is None:
        return ""
    scale = max((e.max_activation for e in examples), default=0.0)
    line = ReviewPolicy().activation_threshold
    # Show whole windows, with a mark only where the peak is a weak activation to explain.
    text = ""
    if near_misses.inactive:
        rows = "\n".join(
            f"{n}. ({m.example.max_activation / scale:.2f}) {''.join(m.example.tokens)}"
            for n, m in enumerate(near_misses.inactive, 1)
        )
        text += (
            f"Near but inactive: corpus windows that read like the top snippets, but peak below "
            f"{line:g} × max when measured alone:\n{fence(rows)}\n"
        )
    if near_misses.weak:
        rows = "\n".join(
            f"{n}. ({m.example.max_activation / scale:.2f}) {_marked(m.example)}"
            for n, m in enumerate(near_misses.weak, 1)
        )
        text += (
            f"Near and weakly active: corpus windows that read like the top snippets, and peak "
            f"from {line:g} to {WEAK_BAND_TOP:g} × max when measured alone, with the peak in "
            f"[[ ]]:\n{fence(rows)}\n"
        )
    if not text:
        return ""
    return text + (
        "The unit's boundary is between these lists. The hypothesis must call the inactive "
        "windows inactive and the weakly active windows active.\n\n"
    )


def _marked(ex: ActivatingExample) -> str:
    """The whole text of ``ex``, with its peak token in [[ ]].

    Args:
        ex: The example.
    """
    tokens = list(ex.tokens)
    tokens[ex.max_token_index] = f"[[{tokens[ex.max_token_index]}]]"
    return "".join(tokens)


def format_correlated(correlated: Sequence[CorrelatedNeuron]) -> str:
    """Return the proposer's note on the poles in the layer that co-activate with the unit.

    Args:
        correlated: The co-activating poles, strongest first.

    Returns:
        One line that names up to five of them.

    Examples:
        >>> from types import SimpleNamespace
        >>> pole = SimpleNamespace(neuron_idx=7, pole="negative", spearman=0.41,
        ...                        coactivation_lift_lower=2.5)
        >>> format_correlated([pole]).split(": ")[1]
        'N7- (co-activation lift >= 2.5, rho=+0.41).\\n'
    """
    pairs = ", ".join(
        f"N{c.neuron_idx}{'+' if c.pole == 'positive' else '-'} "
        f"(co-activation lift >= {c.coactivation_lift_lower:.1f}, rho={c.spearman:+.2f})"
        for c in correlated[:5]
    )
    return f"Neuron poles in this layer that co-activate with it: {pairs}.\n"


def format_lens(lens: VocabularyLens, identifier: ComponentIdentifier) -> str:
    """Return the proposer's note on the tokens that the unit promotes and suppresses.

    Args:
        lens: Vocabulary projection readouts from the Jacobian and logit lenses.
        identifier: Component being audited.

    Returns:
        One paragraph summarising promoted and suppressed tokens, overlap and kurtosis.

    Examples:
        >>> from types import SimpleNamespace
        >>> lens = SimpleNamespace(
        ...     jacobian_promoted=["cat"], jacobian_suppressed=["dog"],
        ...     logit_promoted=["cat"], overlap=1.0, jacobian_kurtosis=12.5,
        ... )
        >>> ident = SimpleNamespace(pole="positive", noun="neuron pole")
        >>> format_lens(lens, ident).startswith("Tokens this pole promotes")
        True
    """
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


def format_token_change(change: TokenChange | None, identifier: ComponentIdentifier) -> str:
    """Return the proposer's note on the tokens whose logits move most when the unit is steered.

    Args:
        change: The TokenChange evidence, or ``None`` when it was not measured.
        identifier: Component being audited.

    Returns:
        One paragraph with the promoted and suppressed tokens and their mean logit change,
        or ``""`` for ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> change = SimpleNamespace(
        ...     target_kl=0.5, kl=0.49, prompts=32, prompt_tokens=32,
        ...     promoted=["cat"], promoted_change=[1.25], suppressed=["dog"],
        ...     suppressed_change=[-0.5],
        ... )
        >>> ident = SimpleNamespace(pole="positive", noun="neuron pole")
        >>> print(format_token_change(change, ident), end="")
        Tokens whose mean logit changes most when this pole is steered up (TokenChange:
        an offset toward the pole at every position of 32 corpus prompts of 32 tokens, set
        to a next-token KL of 0.49 nats, target 0.5). Rise: 'cat' (+1.25). Fall: 'dog' (-0.50).
        >>> format_token_change(None, ident)
        ''
    """
    if change is None:
        return ""

    def listed(tokens: Sequence[str], changes: Sequence[float]) -> str:
        """Join each token with its mean logit change.

        Args:
            tokens: Decoded tokens.
            changes: Each token's mean logit change, in the same order.
        """
        return ", ".join(f"{t!r} ({c:+.2f})" for t, c in zip(tokens, changes, strict=True))

    # A neuron pole is "this pole"; any other unit is named by its noun, as in format_lens.
    noun = "pole" if identifier.pole else identifier.noun
    return (
        f"Tokens whose mean logit changes most when this {noun} is steered up (TokenChange: "
        f"an offset toward the {noun} at every position of {change.prompts} corpus prompts "
        f"of {change.prompt_tokens} tokens, set to a next-token KL of {change.kl:.2f} nats, "
        f"target {change.target_kl:g}). "
        f"Rise: {listed(change.promoted, change.promoted_change)}. "
        f"Fall: {listed(change.suppressed, change.suppressed_change)}.\n"
    )
