"""Neuron to Graph (N2G) as a baseline explainer that uses no language model.

N2G (Foote et al., 2023, arXiv 2305.19911) turns a unit's top examples into token
patterns that predict its activation. This module holds the patterns and the
prediction. The harness side, :mod:`openinterpretability.harness.n2g`, builds the
patterns with the model. The command `open-interpretability n2g-baseline` scores them
on the held-out windows that each record already stores.

A pattern is read backward from the activating token. Its first entry is the activating
token. Each next entry is the token one place earlier. An important token is kept exact.
A token that is not important is a wildcard (``None``), which matches any token.

The answers come from a rule fixed before any baseline was scored:

* **detection:** "active" when a measured token has a predicted activation at or above
  the record's threshold.
* **fuzzing:** "right" when the marked tokens are not empty and each one has a
  predicted activation at or above the threshold.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

# A token is important when masking it removes at least this share of the activation.
IMPORTANCE = 0.5
# Pruning keeps the shortest context that holds at least this share of the activation.
PRUNE_KEEP = 0.5
# Pruning reads at most this many tokens up to the activating token. A held-out window has
# 32 tokens, so a longer pattern could never match one.
MAX_CONTEXT = 64
WILDCARD = None


class Pattern(BaseModel):
    """One token pattern and the activation it predicts.

    ``tokens[0]`` is the activating token, and ``tokens[k]`` is the token ``k`` places
    before it. ``None`` matches any token.
    """

    tokens: list[str | None]
    activation: float


class Graph(BaseModel):
    """A unit's N2G patterns, and the top examples' hash they were built from."""

    slug: str
    examples_sha256: str
    patterns: list[Pattern]


def pattern_from(tokens: Sequence[str], importance: Sequence[float], activation: float) -> Pattern:
    """The pattern of one pruned context that ends at its activating token.

    The pattern stops at the earliest important token. Tokens before it are left out.
    Tokens between are wildcards. The activating token is always exact.

    Args:
        tokens: The pruned context, in text order. The last token is the activating token.
        importance: Each token's importance: the share of the activation that masking it
            removes.
        activation: The activation of the pruned context at its activating token.

    Returns:
        The pattern.

    Raises:
        ValueError: The lists have different lengths, or they are empty.

    >>> pattern_from(["Y", "a", "X"], [0.9, 0.1, 0.0], 2.0).tokens
    ['X', None, 'Y']
    """
    if len(tokens) != len(importance):
        raise ValueError("one importance per token")
    if not tokens:
        raise ValueError("a pattern needs its activating token")
    reverse = list(reversed(tokens))
    weights = list(reversed(importance))
    important = [k for k in range(len(reverse)) if weights[k] >= IMPORTANCE]
    length = max(important, default=0) + 1
    kept = [reverse[0]] + [reverse[k] if k in important else WILDCARD for k in range(1, length)]
    return Pattern(tokens=kept, activation=activation)


def _matches(pattern: Pattern, tokens: Sequence[str], position: int) -> bool:
    """Tell whether a pattern, read backward from one position, matches the tokens.

    Args:
        pattern: The pattern.
        tokens: A window's tokens.
        position: The index of the token that the pattern's first entry must match.

    Returns:
        True when each entry of the pattern matches.
    """
    if len(pattern.tokens) > position + 1:
        return False
    return all(
        want is WILDCARD or tokens[position - k] == want for k, want in enumerate(pattern.tokens)
    )


def _specificity(pattern: Pattern) -> tuple[int, int]:
    """Sort key of a match: the longer pattern first, then the one with more exact tokens.

    Args:
        pattern: A pattern that matched.

    Returns:
        (its length, its count of exact tokens).
    """
    return len(pattern.tokens), sum(t is not WILDCARD for t in pattern.tokens)


def predict(patterns: Sequence[Pattern], tokens: Sequence[str], start: int = 0) -> list[float]:
    """The predicted activation at each token: the value of its most specific match.

    Of equally specific matches, the highest activation wins.

    Args:
        patterns: The unit's patterns.
        tokens: A window's tokens.
        start: The first measured token. A token before it predicts 0.

    Returns:
        One predicted activation per token. A token with no match predicts 0.

    >>> predict([Pattern(tokens=["X", "a"], activation=1.0)], ["a", "X", "X"])
    [0.0, 1.0, 0.0]
    """
    out = []
    for position in range(len(tokens)):
        hits = [p for p in patterns if position >= start and _matches(p, tokens, position)]
        best = max(hits, key=lambda p: (*_specificity(p), p.activation), default=None)
        out.append(0.0 if best is None else best.activation)
    return out


def detection_answer(patterns: Sequence[Pattern], tokens: Sequence[str], threshold: float,
                     start: int = 0) -> bool:  # fmt: skip
    """N2G's detection answer for one window.

    Args:
        patterns: The unit's patterns.
        tokens: The window's tokens.
        threshold: The record's activation threshold.
        start: The first measured token.

    Returns:
        True when a measured token is predicted at or above the threshold.

    >>> detection_answer([Pattern(tokens=["X"], activation=1.0)], ["a", "X"], 0.5)
    True
    """
    return any(a >= threshold for a in predict(patterns, tokens, start))


def fuzzing_answer(patterns: Sequence[Pattern], tokens: Sequence[str], highlighted: Sequence[int],
                   threshold: float, start: int = 0) -> bool:  # fmt: skip
    """N2G's fuzzing answer for one window.

    Args:
        patterns: The unit's patterns.
        tokens: The window's tokens.
        highlighted: The indices of the marked tokens.
        threshold: The record's activation threshold.
        start: The first measured token.

    Returns:
        True when the marked tokens are not empty and each one is predicted at or above
        the threshold.

    >>> fuzzing_answer([Pattern(tokens=["X"], activation=1.0)], ["X", "a"], [0, 1], 0.5)
    False
    """
    predicted = predict(patterns, tokens, start)
    return bool(highlighted) and all(predicted[i] >= threshold for i in highlighted)


def describe(graph: Graph, shown: int = 3) -> str:
    """A short text for the report: the pattern count and the strongest patterns.

    Args:
        graph: The unit's graph.
        shown: How many patterns to show, strongest first.

    Returns:
        The text. A wildcard shows as ``*``.

    >>> describe(Graph(slug="s", examples_sha256="h",
    ...                patterns=[Pattern(tokens=["X", None, "Y"], activation=1.0)]))
    "N2G graph of 1 patterns: 'Y' * 'X'"
    """

    def render(p: Pattern) -> str:
        """One pattern in text order.

        Args:
            p: The pattern.

        Returns:
            Its tokens, quoted, with ``*`` for a wildcard.
        """
        return " ".join("*" if t is WILDCARD else repr(t) for t in reversed(p.tokens))

    strongest = sorted(graph.patterns, key=lambda p: -p.activation)[:shown]
    listed = "; ".join(render(p) for p in strongest)
    return f"N2G graph of {len(graph.patterns)} patterns: {listed}"


def floor_share(rows, name: str) -> float | None:
    """How much of the agent's lead over chance N2G reaches, over VERIFIED experiments.

    It is (N2G's mean − 0.5) / (the agent's mean − 0.5) on the metric, over the
    experiments where both have a score.

    Args:
        rows: The experiments' baseline rows.
        name: The metric: ``detection`` or ``fuzzing``.

    Returns:
        The share, or ``None`` without pairs, or when the agent's mean is not above chance.

    >>> from openinterpretability.scans.baseline import BaselineRow
    >>> row = BaselineRow(experiment_id="e", slug="s", status="VERIFIED", selection="random",
    ...     dev=False, reading="r", agent_explanation="a", baseline_explanation="b",
    ...     judge_model=None, agent={"detection": 0.9}, baseline={"detection": 0.7})
    >>> round(floor_share([row], "detection"), 2)
    0.5
    """
    from openinterpretability.scans.baseline import summarise

    s = summarise([r for r in rows if r.status == "VERIFIED"], name)
    if s is None or s["agent"] <= 0.5:
        return None
    return (s["baseline"] - 0.5) / (s["agent"] - 0.5)


def _intro() -> str:
    """The report's first paragraph: how a graph is built and how it is scored."""
    return (
        "Each unit's top examples become an N2G graph (Foote et al., 2023, arXiv "
        "2305.19911). Each example is pruned to the shortest context that ends at its peak "
        f"and keeps {PRUNE_KEEP:.0%} of it, with at most {MAX_CONTEXT} tokens. Then each "
        "token is masked in turn. A token stays exact when masking it removes at least "
        f"{IMPORTANCE:.0%} of the activation. The other tokens are wildcards. The BERT "
        "augmentation step is left out, so a graph matches only tokens that its top "
        "examples contain, and its recall is a lower bound. The graph "
        "is scored on the same held-out windows as the agent's explanation, by a rule fixed "
        "before scoring. Detection: active when a measured token is predicted at or above "
        "the record's threshold. Fuzzing: right when every marked token is predicted at "
        "or above it. N2G needs no judge, so every scored experiment pairs, and the agent's "
        "score keeps the judge that the record used. A graph has no text, so there is no "
        "embedding score. The sign test counts experiments, and a unit with several "
        "experiments counts more than once."
    )


def report(rows, *, patterns: int, empty: int) -> str:
    """Return the N2G comparison as a Markdown page.

    Args:
        rows: The experiments' baseline rows.
        patterns: The total pattern count over the units' graphs.
        empty: The count of experiments whose graph has no pattern.

    Returns:
        The page.

    >>> report([], patterns=0, empty=0).splitlines()[0]
    '# Neuron to Graph (N2G) as a non-LLM explainer baseline'
    """
    from openinterpretability.scans.baseline import paired_report

    # The floor is reported only for a metric where the agent is above chance.
    shares = []
    for name in ("detection", "fuzzing"):
        share = floor_share(rows, name)
        if share is not None:
            shares.append(f"{name} {share:.0%}")
    after = [
        f"{len(rows)} experiments, {patterns} patterns in all. {empty} experiments have a "
        "graph with no pattern, because the unit was not active on its top examples run on "
        "their own. N2G answers inactive on each of their windows."
    ]
    if shares:
        floor = ", ".join(shares)
        after += ["", "**Floor.** Over VERIFIED experiments, N2G reaches this share of the "
                  f"agent's lead over chance (0.5): {floor}."]  # fmt: skip
    return paired_report(
        rows,
        title="Neuron to Graph (N2G) as a non-LLM explainer baseline",
        generated_by="`open-interpretability n2g-baseline`",
        method="`openinterpretability/scans/n2g.py`, `openinterpretability/harness/n2g.py` and "
        "docs/PROTOCOL.md §4",
        intro=_intro(),
        after=after,
    )
