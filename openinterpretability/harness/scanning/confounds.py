"""Confound control: how much of a pole's activation trivial explanations account for.

During the scan we accumulate the count and sum of pole strength per token id and per
position. We also keep the overall count, sum and sum of squares. From that we derive:

* ``token_r2`` / ``position_r2``: variance explained by a group-mean model (between-
  group sum of squares over total sum of squares);
* ``frequency_correlation``: Spearman's rho, over tokens seen ``min_count`` times or
  more, between token frequency and mean strength. Rank-based, because mean strength
  per token is heavily skewed and the relationship of interest is monotonic;
* trivial *baselines* for the reviewer's probes: "active if any token is a trigger
  token" and "active if any position is a high-activation position".

Take a hypothesis that cannot match the best trivial baseline on the same probes. It
adds nothing beyond "this neuron fires on token X" (or "at position p").
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

import torch

from openinterpretability.core.schemas import ConfoundProfile, ReviewPolicy, TokenStat
from openinterpretability.core.stats import balanced_accuracy, effective_counts, spearman

MAX_TRIGGER_TOKENS = 200


class ConfoundAccumulator:
    """Per-token and per-position sums of a pole's strength over a scan."""

    def __init__(self) -> None:
        self.token: dict[str, torch.Tensor] = {}
        self.position: dict[str, torch.Tensor] = {}
        self.total = torch.zeros(3, dtype=torch.float64)  # n, sum, sum of squares

    @staticmethod
    def _add(store: dict[str, torch.Tensor], keys: torch.Tensor, values: torch.Tensor) -> None:
        """Accumulate per-key counts and summed pole strengths into ``store``.

        Args:
            store: Mapping holding running ``"n"`` count and ``"s"`` strength tensors.
            keys: Integer bin indices (token IDs or positions) for each observation.
            values: Pole strengths aligned with ``keys``.
        """
        if keys.numel() == 0:
            return
        for name, weights in (("n", torch.ones_like(values)), ("s", values)):
            counts = torch.bincount(keys, weights=weights)
            current = store.get(name)
            if current is None:
                store[name] = counts
            elif current.numel() < counts.numel():
                counts[: current.numel()] += current
                store[name] = counts
            else:
                current[: counts.numel()] += counts

    def update(self, ids: torch.Tensor, positions: torch.Tensor, strengths: torch.Tensor) -> None:
        """Add a batch of token ids, positions and strengths.

        Args:
            ids: Token IDs for each counted token in the batch.
            positions: Sequence positions for each counted token in the batch.
            strengths: Pole strengths aligned with ``ids`` and ``positions``.

        Examples:
            >>> acc = ConfoundAccumulator()
            >>> acc.update(torch.tensor([2, 2]), torch.tensor([0, 1]), torch.tensor([1.0, 3.0]))
            >>> acc.total.tolist()
            [2.0, 4.0, 10.0]
        """
        values = strengths.double()
        self._add(self.token, ids.long(), values)
        self._add(self.position, positions.long(), values)
        self.total += torch.tensor(
            [values.numel(), values.sum(), (values * values).sum()], dtype=torch.float64
        )

    def _r2(self, store: dict[str, torch.Tensor]) -> float:
        """Return the share of variance explained by group means in ``store``.

        Args:
            store: Mapping holding per-group ``"n"`` counts and ``"s"`` strength sums.
        """
        n, s, ss = (float(x) for x in self.total)
        if n == 0:
            return 0.0
        total = ss - s * s / n
        seen = store["n"] > 0
        between = float((store["s"][seen] ** 2 / store["n"][seen]).sum()) - s * s / n
        return min(1.0, max(0.0, between / total)) if total > 1e-12 else 0.0

    def finalize(self, tokenizer: Any, min_count: int = 3) -> ConfoundProfile:
        """The confound profile of everything added (see the module docstring).

        Args:
            tokenizer: Tokenizer used to decode trigger token IDs, or ``None`` for string IDs.
            min_count: Minimum count required for a token to enter trigger stats or Spearman.

        Returns:
            A :class:`ConfoundProfile` summarizing token, position, and frequency confounds.

        Examples:
            >>> acc = ConfoundAccumulator()
            >>> acc.update(
            ...     torch.tensor([1, 1, 2, 2]),
            ...     torch.tensor([0, 1, 0, 1]),
            ...     torch.tensor([2.0, 2.0, 0.0, 0.0]),
            ... )
            >>> profile = acc.finalize(tokenizer=None, min_count=2)
            >>> (profile.token_r2, profile.position_r2, profile.trigger_tokens[0].token)
            (1.0, 0.0, '1')
        """
        if not self.token:
            return ConfoundProfile(
                token_r2=0.0,
                position_r2=0.0,
                frequency_correlation=0.0,
                min_count=min_count,
                trigger_tokens=[],
                position_means=[],
            )
        n, s = self.token["n"], self.token["s"]
        # Filter to tokens seen at least min_count times so rare singletons do not skew rankings.
        frequent = (n >= min_count).nonzero().flatten()
        means = s[frequent] / n[frequent]
        order = means.argsort(descending=True)[:MAX_TRIGGER_TOKENS]
        triggers = [
            TokenStat(
                token=tokenizer.decode([int(frequent[i])]) if tokenizer else str(int(frequent[i])),
                token_id=int(frequent[i]),
                mean_strength=round(max(0.0, float(means[i])), 6),
                count=int(n[frequent[i]]),
            )
            for i in order.tolist()
        ]
        pn, ps = self.position["n"], self.position["s"]
        position_means = [
            round(float(ps[p] / pn[p]), 6) if pn[p] > 0 else 0.0 for p in range(pn.numel())
        ]
        return ConfoundProfile(
            token_r2=round(self._r2(self.token), 6),
            position_r2=round(self._r2(self.position), 6),
            frequency_correlation=round(spearman(n[frequent], means), 6),
            min_count=min_count,
            trigger_tokens=triggers,
            position_means=position_means,
        )


def baseline_predictions(
    profile: ConfoundProfile,
    tokenizer: Any,
    texts: Sequence[str],
    threshold: float,
    skip_first: bool = False,
) -> dict[str, list[bool]]:
    """Return the predicted "active" for each text under each trivial baseline.

    Like the unit's own peak, a baseline doesn't read the first token when
    ``skip_first`` (protocol 0.8).

    Args:
        profile: Confound profile supplying trigger tokens and position means.
        tokenizer: Tokenizer used to encode each text.
        texts: Probe texts to classify under each trivial baseline.
        threshold: Mean-strength cutoff defining trigger tokens and hot positions.
        skip_first: Whether to skip the first token of each probe.

    Returns:
        Mapping from baseline name (``"token identity"`` and ``"position"``) to per-text
        boolean predictions.

    Examples:
        >>> profile = ConfoundProfile(
        ...     token_r2=1.0, position_r2=0.0, frequency_correlation=0.0, min_count=1,
        ...     trigger_tokens=[TokenStat(token="a", token_id=1, mean_strength=2.0, count=3)],
        ...     position_means=[0.0, 2.0],
        ... )
        >>> def tok(ts, return_tensors="pt"):
        ...     return {"input_ids": torch.tensor([[1 if w == "a" else 2 for w in ts[0].split()]])}
        >>> baseline_predictions(profile, tok, ["b a", "b"], threshold=1.0)
        {'token identity': [True, False], 'position': [True, False]}
    """
    triggers = {t.token_id for t in profile.trigger_tokens if t.mean_strength >= threshold}
    hot_positions = {p for p, m in enumerate(profile.position_means) if m >= threshold}
    start = int(skip_first)
    token_pred, position_pred = [], []
    for text in texts:
        ids = tokenizer([text], return_tensors="pt")["input_ids"][0].tolist()
        token_pred.append(any(i in triggers for i in ids[start:]))
        position_pred.append(any(p in hot_positions for p in range(start, len(ids))))
    return {"token identity": token_pred, "position": position_pred}


def _length_predictions_from_lengths(lengths: Sequence[int]) -> dict[str, list[bool]]:
    """Return ``"probe length ≥ n tokens"`` predictions for each distinct length ``n``.

    Args:
        lengths: Counted token length of each probe.
    """
    return {f"probe length ≥ {n} tokens": [n <= k for k in lengths] for n in sorted(set(lengths))}


def length_predictions(
    tokenizer: Any, texts: Sequence[str], skip_first: bool = False
) -> dict[str, list[bool]]:
    """Return "active if the probe has at least n tokens" for each cut n.

    A unit that responds to position passes probes that differ only in length. On a
    randomly initialised GPT-2, two units were VERIFIED that way (issue #3525). Tokens are
    counted as the unit reads them, so the first is left out when ``skip_first``. It is a
    proposed confound baseline: ``scripts/protocol_mix.py`` measures what it would change.

    Args:
        tokenizer: Tokenizer used to count each text's tokens.
        texts: Probe texts to score by token length.
        skip_first: Whether to exclude the first token from each length count.

    Returns:
        Mapping from each distinct length cutoff label to its per-text boolean predictions.

    Examples:
        >>> def tok(ts, return_tensors="pt"):
        ...     return {"input_ids": torch.zeros((1, len(ts[0].split())), dtype=torch.long)}
        >>> length_predictions(tok, ["one", "one two"])
        {'probe length ≥ 1 tokens': [True, True], 'probe length ≥ 2 tokens': [False, True]}
    """
    lengths = [
        len(tokenizer([text], return_tensors="pt")["input_ids"][0]) - int(skip_first)
        for text in texts
    ]
    return _length_predictions_from_lengths(lengths)


def probe_prediction_score(
    probes: Sequence[Any],
    predicted: Sequence[bool],
    actual: Sequence[bool],
    cluster_threshold: float,
) -> float:
    """Return the clustered balanced accuracy of ``predicted`` against ``actual`` activity.

    Probes are split by ``probe.expected_active`` and clustered at ``cluster_threshold``.

    Args:
        probes: Probes supplying text and expected-active labels.
        predicted: Candidate rule's predicted active flag for each probe.
        actual: Target active flag for each probe.
        cluster_threshold: Near-duplicate probe clustering threshold.

    Returns:
        Cluster-weighted balanced accuracy between 0 and 1.

    Examples:
        >>> from types import SimpleNamespace
        >>> probes = [
        ...     SimpleNamespace(text="a cat", expected_active=True),
        ...     SimpleNamespace(text="the sky", expected_active=False),
        ... ]
        >>> probe_prediction_score(probes, [True, False], [True, False], 0.5)
        1.0
    """

    def subset(expected: bool):
        """Clustered effective counts for probes whose expected label equals ``expected``.

        Args:
            expected: Expected-active label (False for negatives, True for holdouts).
        """
        rows = [
            (p.text, pr == a)
            for p, pr, a in zip(probes, predicted, actual, strict=True)
            if p.expected_active
            == expected  # pragma: no mutate, equivalent: balanced_accuracy is symmetric
        ]
        return effective_counts([t for t, _ in rows], [ok for _, ok in rows], cluster_threshold)

    return balanced_accuracy(subset(False), subset(True))


def best_rule(
    candidates: dict[str, Sequence[bool]],
    probes: Sequence[Any],
    actual: Sequence[bool],
    cluster_threshold: float,
) -> tuple[str, float]:
    """Return ``(name, balanced_accuracy)`` for the rule that explains ``actual`` best.

    Ties go to the first name in sorted order.

    Args:
        candidates: Mapping from rule name to per-probe boolean predictions.
        probes: Probes used to group negatives and holdouts.
        actual: Target active flag for each probe.
        cluster_threshold: Near-duplicate probe clustering threshold.

    Returns:
        The winning rule's name and its rounded balanced accuracy.

    Examples:
        >>> from types import SimpleNamespace
        >>> probes = [
        ...     SimpleNamespace(text="a cat", expected_active=True),
        ...     SimpleNamespace(text="the sky", expected_active=False),
        ... ]
        >>> best_rule({"a": [False, False], "b": [True, False]}, probes, [True, False], 0.5)
        ('b', 1.0)
    """
    scored = {
        name: probe_prediction_score(probes, pred, actual, cluster_threshold)
        for name, pred in candidates.items()
    }
    best = max(sorted(scored), key=lambda name: scored[name])
    return best, round(scored[best], 6)


# A ratio of the two probe groups' median token lengths above which the reviewer is warned.
# Probes that differ this much in length can be told apart by length alone (issue #3525).
LENGTH_RATIO_WARN = 1.5

# Balanced accuracy at which a length rule warns the reviewer (#16140).
# This applies even when the median length ratio is at most 1.5×.
LENGTH_SEPARATION_WARN = 0.85


def length_ratio(probes: Sequence[Any], tokenizer, skip_first: bool) -> float | None:
    """The larger median token length of the two probe groups over the smaller.

    The groups are the probes expected active and those expected inactive. Tokens are
    counted as the unit reads them. ``None`` when a group is empty.

    Args:
        probes: Probes partitioned by ``expected_active``.
        tokenizer: Tokenizer used to count each probe's tokens.
        skip_first: Whether to exclude the first token from each length count.

    Returns:
        Ratio of the larger group median token length to the smaller, or ``None`` if a group is
        empty.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda text: text.split())
        >>> probes = [
        ...     SimpleNamespace(text="a b c d", expected_active=True),
        ...     SimpleNamespace(text="a b", expected_active=False),
        ... ]
        >>> length_ratio(probes, tok, skip_first=False)
        2.0
    """
    groups: dict[bool, list[int]] = {True: [], False: []}
    for probe in probes:
        n = len(tokenizer.encode(probe.text)) - int(skip_first)
        groups[probe.expected_active].append(max(n, 1))
    if not groups[True] or not groups[False]:
        return None
    medians = sorted(statistics.median(g) for g in groups.values())
    return medians[1] / medians[0]


def length_separation(
    probes: Sequence[Any],
    tokenizer: Any,
    skip_first: bool,
    cluster_threshold: float = ReviewPolicy().probe_cluster_threshold,
) -> tuple[str, float] | None:
    """Return the best length rule and its balanced accuracy against expected probe labels.

    Scores each ``"probe length ≥ n tokens"`` rule against ``probe.expected_active`` with
    near-duplicate probes clustered at ``cluster_threshold``. Returns ``None`` when either
    expected-active group is empty.

    Args:
        probes: Probes partitioned by ``expected_active``.
        tokenizer: Tokenizer used to count each probe's tokens.
        skip_first: Whether to exclude the first token from each length count.
        cluster_threshold: Near-duplicate probe clustering threshold.

    Returns:
        ``(rule_name, balanced_accuracy)`` for the strongest length cut, or ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda text: text.split())
        >>> probes = [
        ...     SimpleNamespace(text="a b c d e", expected_active=True),
        ...     SimpleNamespace(text="f g h i", expected_active=False),
        ... ]
        >>> length_separation(probes, tok, skip_first=False)
        ('probe length ≥ 5 tokens', 1.0)
    """
    if not any(p.expected_active for p in probes) or not any(not p.expected_active for p in probes):
        return None
    lengths = [len(tokenizer.encode(probe.text)) - int(skip_first) for probe in probes]
    candidates = _length_predictions_from_lengths(lengths)
    expected = [bool(probe.expected_active) for probe in probes]
    return best_rule(candidates, probes, expected, cluster_threshold)


def length_warning(
    probes: Sequence[Any],
    tokenizer: Any,
    skip_first: bool,
    cluster_threshold: float = ReviewPolicy().probe_cluster_threshold,
) -> str | None:
    """Return a warning when probe length separates the two probe groups.

    Warns when the median length ratio exceeds :data:`LENGTH_RATIO_WARN`. Also warns when
    the best ``"probe length ≥ n tokens"`` rule reaches :data:`LENGTH_SEPARATION_WARN`
    against expected labels (issue #16140).

    Args:
        probes: Probes partitioned by ``expected_active``.
        tokenizer: Tokenizer used to count each probe's tokens.
        skip_first: Whether to exclude the first token from each length count.
        cluster_threshold: Near-duplicate probe clustering threshold.

    Returns:
        Warning text when either length check triggers, else ``None``.

    Examples:
        >>> from types import SimpleNamespace
        >>> tok = SimpleNamespace(encode=lambda text: text.split())
        >>> probes = [
        ...     SimpleNamespace(text="a b", expected_active=True),
        ...     SimpleNamespace(text="a b", expected_active=False),
        ... ]
        >>> length_warning(probes, tok, skip_first=False) is None
        True
    """
    ratio = length_ratio(probes, tokenizer, skip_first)
    if ratio is not None and ratio > LENGTH_RATIO_WARN:
        return (
            f"The median token lengths of the active and inactive probes differ {ratio:.1f}×, "
            f"above {LENGTH_RATIO_WARN}×. A rule that reads only probe length may then explain "
            "the probes as well as the hypothesis does, and the review fails a hypothesis that "
            "doesn't beat it."
        )
    separation = length_separation(probes, tokenizer, skip_first, cluster_threshold)
    if separation is not None and separation[1] >= LENGTH_SEPARATION_WARN:
        rule, score = separation
        return (
            f"The length rule '{rule}' predicts the expected probe labels with {score:.2f} "
            f"balanced accuracy, at least {LENGTH_SEPARATION_WARN:.2f}. A rule that reads "
            "only probe length may then explain the probes as well as the hypothesis does, "
            "and the review fails a hypothesis that doesn't beat it."
        )
    return None
