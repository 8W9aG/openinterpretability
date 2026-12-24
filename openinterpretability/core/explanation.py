"""Schemas for scoring an explanation on held-out text (detection, fuzzing, embedding).

These follow Delphi (Paulo et al., 2025). A judge sees only the explanation.

- *detection*: the judge picks out the held-out windows that activate the pole.
- *fuzzing*: the judge says whether the marked tokens in a window activate the pole.
- *embedding*: an embedding model ranks windows by similarity to the explanation.

The scores are reported, not gated (docs/PROTOCOL.md §4).
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from openinterpretability.core.costs import ExperimentCosts
from openinterpretability.core.strict import StrictModel, UnitFloat


class ScoredWindow(StrictModel):
    """A held-out window as the judge saw it, measured on its own (like a probe)."""

    text: str
    tokens: list[str]
    activations: list[float]
    quantile: int | None = Field(
        default=None,
        ge=0,
        description="Activation bin of the window's peak among active held-out windows "
        "(0 = weakest); None when the window is inactive.",
    )
    highlighted: list[int] = Field(
        default_factory=list, description="Fuzzing: indices of the tokens marked for the judge."
    )
    label: bool = Field(
        description="What a perfect judge answers: the window is active (detection), or its "
        "marked tokens are exactly its active tokens (fuzzing)."
    )
    judged: bool | None = Field(default=None, description="The judge's answer.")
    probability: UnitFloat | None = Field(
        default=None,
        description="The judge's probability that the answer is yes, when the judge gives "
        "one (Jev, #14262). ``judged`` is this probability at the judge's fixed cut.",
    )
    similarity: float | None = Field(
        default=None, description="Embedding: cosine between the explanation and the window."
    )
    weight: float | None = Field(
        default=None,
        gt=0.0,
        description="Importance weight u/q of an inactive detection window drawn by "
        "open-interpretability score --importance-sample (#3595). None for a uniform draw "
        "and for active windows.",
    )


class JudgeScore(StrictModel):
    """How well the judge's answers match the labels.

    ``recall_by_quantile[q]`` is the share of positive windows in activation bin ``q``
    that the judge got right. It is ``None`` when the bin had no positive windows. It
    shows the weak activations, which the top activations can otherwise hide.
    """

    balanced_accuracy: UnitFloat
    true_positive_rate: UnitFloat | None
    false_positive_rate: UnitFloat | None
    recall_by_quantile: list[UnitFloat | None]
    weighted_specificity: UnitFloat | None = Field(
        default=None,
        description="1 − the importance-weighted false-positive rate of the inactive windows "
        "that have a weight. It estimates the specificity of a uniform draw. None when no "
        "window has a weight (#3595).",
    )
    auroc: UnitFloat | None = Field(
        default=None,
        description="Area under the ROC curve of the judge's probabilities against the "
        "labels (#14262). It ranks the windows when every answer falls on one side of the "
        "cut. None when a judged window has no probability, or when one label is missing.",
    )


class ControlScore(StrictModel):
    """The judge's scores for a control explanation, on the same windows as the real one.

    A control shows how much of a score comes from the windows and not from the
    explanation. ``empty`` gives the judge no explanation. ``other_unit`` gives it the
    explanation of another unit of the same model. ``broad`` gives it one wide claim that
    many windows match. A real explanation should score well above all of them.
    """

    kind: str = Field(description="'empty', 'other_unit' or 'broad'.")
    explanation: str = Field(description="What the judge saw; '' for the empty control.")
    source_slug: str | None = Field(
        default=None, description="other_unit: the unit whose explanation this is."
    )
    detection_judged: list[bool] = Field(default_factory=list)
    fuzzing_judged: list[bool] = Field(default_factory=list)
    detection: JudgeScore | None = None
    fuzzing: JudgeScore | None = None


class CausalScrub(StrictModel):
    """Causal scrubbing of a neuron pole, with the detection judge as the labeller (#3210).

    Each judged detection window is a target. The pole's value at its peak token is
    replaced. The effect is the mean KL(unpatched ‖ patched) of the next-token
    distribution from that token on. If the explanation captures what the later layers
    use, ``same_kl`` and ``simulated_kl`` are small and ``different_kl`` is large. A
    diagnostic, not gated (docs/PROTOCOL.md §4).
    """

    labeller: str = Field(
        description="Which labeller produced the simulated values: 'detection' or "
        "'token_simulation'."
    )
    targets: int = Field(gt=0, description="Windows scrubbed.")
    judged_active: int = Field(ge=0, description="Windows the judge labelled active.")
    judged_inactive: int = Field(ge=0, description="Windows the judge labelled inactive.")
    same_kl: float = Field(
        ge=0.0, description="Mean KL with the value from a window of the same label."
    )
    different_kl: float = Field(
        ge=0.0, description="Mean KL with the value from a window of the other label."
    )
    simulated_kl: float = Field(
        ge=0.0,
        description="Mean KL with the label's mean value, the value the explanation "
        "predicts (Gao, 2026).",
    )


class ExplanationScores(StrictModel):
    """Delphi-style scores of ``explanation`` on windows the proposer never saw.

    Windows are cut from corpus snippets outside the scan's top examples and measured on
    their own, as the judge reads them. Since #15369, mined near misses (#9208) are also
    excluded at the window level. Active windows (peak ≥ ``threshold``) are
    drawn evenly from ``quantiles`` bins of their peak strength, split at
    ``quantile_edges``, and matched with as many inactive ones.
    """

    slug: str = Field(description="The unit scored: its identifier's slug.")
    explanation: str = Field(min_length=1)
    threshold: float = Field(gt=0.0, description="Pole strength counted as active.")
    window_tokens: int = Field(gt=0)
    quantiles: int = Field(gt=0)
    quantile_edges: list[float]
    seed: int
    corpus: str
    corpus_sha256: str | None = None
    candidate_windows: int = Field(ge=0, description="Held-out windows measured.")
    active_windows: int = Field(ge=0, description="Of those, windows reaching the threshold.")
    judge_model: str | None = None
    embedding_model: str | None = None
    detection: JudgeScore | None = None
    fuzzing: JudgeScore | None = None
    embedding_auroc: UnitFloat | None = Field(
        default=None,
        description="AUROC of the embedding similarity for active vs inactive detection windows.",
    )
    detection_windows: list[ScoredWindow] = Field(default_factory=list)
    fuzzing_windows: list[ScoredWindow] = Field(default_factory=list)
    inactive_sampling: str | None = Field(
        default=None,
        description="How detection's inactive windows were drawn: 'uniform', or "
        "'importance:<encoder>,gamma=<γ>,T=<T>' with open-interpretability score "
        "--importance-sample (#3595). None for scores from before #3595, which were uniform.",
    )
    fuzzing_decoys: str | None = Field(
        default=None,
        description="How fuzzing decoys were marked: 'matched-shape' (the real marks' count "
        "and spacing, moved) since issue #3505. None for older scores, whose decoys were "
        "random tokens that explanation-free rules could tell apart.",
    )
    rule_baseline: dict[str, float] = Field(
        default_factory=dict,
        description="Balanced accuracy of explanation-free rules on these windows, best cut "
        "chosen on them, so an upper bound: detection_length, fuzzing_contiguous, "
        "fuzzing_count. A score means something only above these.",
    )
    controls: list[ControlScore] = Field(
        default_factory=list,
        description="The same windows judged with control explanations "
        "(open-interpretability score --controls). Each control's answers are scored against "
        "these windows' labels.",
    )
    scrubbing: CausalScrub | None = Field(
        default=None,
        description="Causal scrubbing with the detection answers as labels (#3210). None "
        "for a unit that is not a neuron pole, when the judge gave one label to every "
        "window, and for older scores.",
    )
    costs: ExperimentCosts | None = Field(
        default=None,
        description="What scoring cost; a review moves it into the record's provenance.",
    )


# A broad unit (#4545): VERIFIED, and active on at least this share of its held-out windows.
# Its explanation is accurate but predicts most text active, so it says less about any
# one text. Generic early attention heads are the usual case (attention-head-audit skill).
BROAD_SHARE = 0.5


def held_out_active_share(scores: ExplanationScores | None) -> float | None:
    """The share of the held-out windows on which the unit reaches the active line.

    Args:
        scores: Held-out explanation scores of a unit, or None.

    Returns:
        Fraction of candidate held-out windows that were active, or ``None`` when
        ``scores`` is ``None`` or has zero candidate windows.

    Examples:
        >>> s = ExplanationScores(
        ...     slug="m/L0/N1+",
        ...     explanation="e",
        ...     threshold=0.5,
        ...     window_tokens=8,
        ...     quantiles=2,
        ...     quantile_edges=[0.5, 1.0],
        ...     seed=0,
        ...     corpus="c",
        ...     candidate_windows=10,
        ...     active_windows=4,
        ... )
        >>> held_out_active_share(s)
        0.4
    """
    if scores is None or not scores.candidate_windows:
        return None
    return scores.active_windows / scores.candidate_windows


def is_broad(verdict: Any) -> bool:
    """True for a VERIFIED verdict whose unit is active on most held-out windows (#4545).

    Args:
        verdict: Audit verdict whose status and explanation scores to check.

    Returns:
        Whether ``verdict`` is ``VERIFIED`` with held-out active share at least
        :data:`BROAD_SHARE`.

    Examples:
        >>> from types import SimpleNamespace
        >>> s = ExplanationScores(
        ...     slug="m/L0/N1+",
        ...     explanation="e",
        ...     threshold=0.5,
        ...     window_tokens=8,
        ...     quantiles=2,
        ...     quantile_edges=[0.5, 1.0],
        ...     seed=0,
        ...     corpus="c",
        ...     candidate_windows=10,
        ...     active_windows=6,
        ... )
        >>> is_broad(SimpleNamespace(status="VERIFIED", explanation_scores=s))
        True
    """
    if verdict is None or verdict.status != "VERIFIED":
        return False
    share = held_out_active_share(getattr(verdict, "explanation_scores", None))
    return share is not None and share >= BROAD_SHARE
