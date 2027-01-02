"""Refuse a hypothesis that repeats an idea a review already rejected on its unit (#8912).

On EleutherAI--pythia-70m/L3/N594-positive, 23 attempts went round two ideas. A proposer
that resubmits a rejected explanation costs a review and learns nothing.
``open-interpretability audit`` now compares the new explanation with each REJECTED
explanation on the same unit, before it builds the submission. At a cosine of
:data:`REPEAT_THRESHOLD` or more, it refuses the hypothesis, so the repeat never reaches
the reviewer. The check changes no verdict.

A sentence embedding can't tell "the same idea, fixed" from "the same idea, repeated". So
the check refuses only a copy, or a copy with a few words changed. The history in the
proposer's prompt (:mod:`openinterpretability.loops.revision`) steers it off a failed idea.

A hypothesis that revises a NEEDS_REVISION record is not checked. The review asked for
that idea to be fixed, not dropped, and the idea can be close to an older rejected one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from openinterpretability.harness.explanation_scores import (
    DEFAULT_EMBEDDING_MODEL,
    embedding_similarities,
)

# The cosine at or above which an explanation repeats a rejected one. It comes from
# scripts/repeat_calibration.py (#8912). In the registry, no new hypothesis came this close
# to a rejected one on its unit: the highest was 0.887. Pairs from different units reach
# 0.817 at p99.99. Lower thresholds refuse close paraphrases, and some of those were
# VERIFIED.
REPEAT_THRESHOLD = 0.90
REJECTED = "REJECTED"
EXEMPT = "NEEDS_REVISION"  # the verdict of a superseded record that exempts a revision


@dataclass(frozen=True)
class Repeat:
    """The rejected attempt that a new explanation repeats."""

    experiment: str  # the rejected record's experiment ID
    cosine: float  # the cosine between the two explanations


def find_repeat(
    explanation: str,
    slug: str,
    wiki_dir: Path,
    superseded=None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Repeat | None:
    """Return the closest REJECTED attempt on the unit, if ``explanation`` repeats it.

    Args:
        explanation: The new hypothesis's explanation.
        slug: The unit's slug, the folder of its records under ``experiments/``.
        wiki_dir: The wiki that holds the records.
        superseded: The record that the new hypothesis revises, or ``None``. A
            NEEDS_REVISION record exempts the hypothesis from the check.
        model_name: The sentence encoder.

    Returns:
        The closest REJECTED attempt when its cosine is :data:`REPEAT_THRESHOLD` or more,
        else ``None``. Also ``None`` when the unit has no REJECTED attempt.

    A unit with no records loads no encoder:

    >>> from pathlib import Path
    >>> find_repeat("Fires on quotes.", "no/such/unit", Path("/nonexistent")) is None
    True
    """
    from openinterpretability.builder.archive.wiki import experiment_id
    from openinterpretability.loops.revision import unit_records

    if superseded is not None and superseded.verdict.status == EXEMPT:
        return None
    rejected = [r for r in unit_records(slug, wiki_dir) if r.verdict.status == REJECTED]
    if not rejected:
        return None
    texts = [r.submission.natural_language_explanation for r in rejected]
    cosines = embedding_similarities(model_name, explanation, texts)
    closest = max(range(len(cosines)), key=cosines.__getitem__)
    if cosines[closest] < REPEAT_THRESHOLD:
        return None
    return Repeat(experiment_id(rejected[closest]), cosines[closest])
