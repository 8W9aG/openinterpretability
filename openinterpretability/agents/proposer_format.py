"""Format scan snippets, input attribution and confound notes for agents.

Proposer and reviewer prompts share these windowing and text-formatting helpers.
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.core.analysis.attribution import InputAttribution
from openinterpretability.core.analysis.confounds import (
    MATCH_LABEL_SETS,
    NO_MATCH,
    NOT_SHOWN_TO_PROPOSER,
)
from openinterpretability.core.fence import fence
from openinterpretability.core.schemas import ActivatingExample, ConfoundProfile

# Agents see a window of tokens around each example's peak, not the whole scanned
# document. They also don't see near-duplicates of an earlier example. --full-snippets
# turns both off.
SNIPPET_BEFORE = 48
SNIPPET_AFTER = 16
NEAR_DUPLICATE = 0.8


def snippet_window(ex: ActivatingExample, full: bool = False) -> range:
    """The token positions that the agents see of ``ex``: around its peak, or all with ``full``.

    Args:
        ex: Activating example containing tokens and its peak token index.
        full: Whether to return the whole token sequence instead of a cropped window.

    Returns:
        Token index range around the peak, or the full token range when ``full`` is True.

    Examples:
        >>> ex = ActivatingExample(
        ...     text="a b", tokens=["a", " b"], activations=[0.1, 1.0],
        ...     max_activation=1.0, max_token_index=1,
        ... )
        >>> snippet_window(ex)
        range(0, 2)
    """
    if full:
        return range(len(ex.tokens))
    peak = ex.max_token_index
    return range(max(0, peak - SNIPPET_BEFORE), min(len(ex.tokens), peak + SNIPPET_AFTER + 1))


def snippet(ex: ActivatingExample, full: bool = False) -> str:
    """The example's text with the peak token in [[ ]], cut to its window with … marks.

    Args:
        ex: Activating example to render with its peak token marked.
        full: Whether to render the full token sequence instead of the cropped window.

    Returns:
        Formatted snippet text with the peak token wrapped in ``[[ ]]``.

    Examples:
        >>> ex = ActivatingExample(
        ...     text="a b", tokens=["a", " b"], activations=[0.1, 1.0],
        ...     max_activation=1.0, max_token_index=1,
        ... )
        >>> snippet(ex)
        'a[[ b]]'
    """
    window = snippet_window(ex, full)
    marked = "".join(
        f"[[{ex.tokens[i]}]]" if i == ex.max_token_index else ex.tokens[i] for i in window
    )
    start = "…" if window.start > 0 else ""
    end = "…" if window.stop < len(ex.tokens) else ""
    return start + marked + end


def label_note(ex: ActivatingExample) -> str:
    """The peak token's labels (``"language fr"``), or ``""`` if the scan had none.

    Args:
        ex: Activating example whose visible peak token labels are formatted.

    Returns:
        Comma-separated ``name label`` string, or an empty string when none apply.

    Examples:
        >>> ex = ActivatingExample(
        ...     text="bonjour", tokens=["bonjour"], activations=[1.0],
        ...     max_activation=1.0, max_token_index=0, peak_labels={"language": "fr"},
        ... )
        >>> label_note(ex)
        'language fr'
    """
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

    Args:
        examples: Ordered activating examples from the scan.
        limit: Maximum number of leading examples to inspect.
        full: Whether to keep every example without near-duplicate filtering.

    Returns:
        Tuple of kept ``(one_based_index, example)`` pairs and dropped one-based indices.

    Examples:
        >>> ex = ActivatingExample(
        ...     text="a b", tokens=["a", " b"], activations=[0.1, 1.0],
        ...     max_activation=1.0, max_token_index=1,
        ... )
        >>> kept, dropped = distinct_examples([ex, ex], limit=5)
        >>> ([n for n, _ in kept], dropped)
        ([1], [2])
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
    """The note that lists examples left out as near-duplicates, or "" for none.

    Args:
        dropped: One-based indices of examples omitted as near-duplicates.

    Returns:
        Omission note ending with a newline, or an empty string when ``dropped`` is empty.

    Examples:
        >>> dropped_note([2, 5])
        '(Omitted as near-duplicates of an earlier example: 2, 5.)\\n'
    """
    if not dropped:
        return ""
    numbers = ", ".join(map(str, dropped))
    return f"(Omitted as near-duplicates of an earlier example: {numbers}.)\n"


def _noted(ex: ActivatingExample) -> str:
    """Return ``ex``'s peak label prefix in parentheses, or an empty string.

    Args:
        ex: Activating example whose visible peak labels are checked.
    """
    note = label_note(ex)
    return f"({note}) " if note else ""


def format_review_examples(examples: Sequence[ActivatingExample], full: bool = False) -> str:
    """The reviewer's view of the top 10 examples: text only, no strengths.

    Args:
        examples: Ordered activating examples from the submission.
        full: Whether to show full untruncated example texts without deduplication.

    Returns:
        Fenced prompt block listing up to 10 activating examples for the reviewer.

    Examples:
        >>> "Top-activating examples" in format_review_examples([])
        True
    """
    if full:  # the prompt before windowing, for A/B comparison
        listed = "\n".join(f"{n}. {_noted(e)}{e.text}" for n, e in enumerate(examples[:10], 1))
        return f"Top-activating examples:\n{fence(listed or '(none)')}\n\n"
    kept, dropped = distinct_examples(examples, 10)
    listed = "\n".join(f"{n}. {_noted(e)}{snippet(e)}" for n, e in kept) or "(none)"
    note = "\n" + dropped_note(dropped).rstrip() if dropped else ""
    head = "Top-activating examples (peak token in [[ ]], … where cut):"
    return f"{head}\n{fence(listed)}{note}\n\n"


def format_examples(
    examples: Sequence[ActivatingExample], max_examples: int = 20, full: bool = False
) -> str:
    """Render examples with the peak token in [[double brackets]] and per-token strengths.

    Args:
        examples: Ordered activating examples from the scan.
        max_examples: Maximum number of leading examples to include.
        full: Whether to render full example texts without windowing or deduplication.

    Returns:
        Multiline string with each kept example, its peak context, and any omission note.

    Examples:
        >>> ex = ActivatingExample(
        ...     text="a b", tokens=["a", " b"], activations=[0.1, 1.0],
        ...     max_activation=1.0, max_token_index=1,
        ... )
        >>> "a[[ b]]" in format_examples([ex])
        True
    """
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
    """Where in the context the pole's peaks come from, for the proposer and the reviewer.

    Args:
        attribution: Integrated-gradients and token-ablation summary over top examples.

    Returns:
        Formatted attribution block ending with a newline, or an empty string if empty.

    Examples:
        >>> attr = InputAttribution(
        ...     baseline_token="<pad>", tolerance=0.05, examples=[], distances=[], mean_distance=0.0
        ... )
        >>> format_input_attribution(attr)
        ''
    """
    if not attribution.examples:
        return ""
    n = len(attribution.examples)
    # Pair integrated gradients with single-token ablation so non-converged examples stay readable.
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


def format_confounds(confounds: ConfoundProfile) -> str:
    """The proposer's note on how much token identity, position and labels explain.

    Args:
        confounds: Confound profile holding token, position and label variance shares.

    Returns:
        Formatted confound paragraph for the proposer prompt.

    Examples:
        >>> profile = ConfoundProfile(
        ...     token_r2=0.2,
        ...     position_r2=0.05,
        ...     frequency_correlation=0.0,
        ...     min_count=5,
        ...     trigger_tokens=[],
        ...     position_means=[],
        ... )
        >>> "token identity explains 20%" in format_confounds(profile)
        True
    """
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
