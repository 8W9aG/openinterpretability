"""Part of check 1 of ``open-interpretability check``: an experiment page agrees with its record.

The site and the GitHub Wiki export read an experiment page's front matter, not its
record. The GitHub Wiki export reads the model, the layer and the unit from it. So each of
these fields must be the record's, as must the fields that the site shows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from openinterpretability.builder.archive.wiki import _unit_meta

if TYPE_CHECKING:
    from openinterpretability.core.schemas import AuditRecord


def front_matter_problems(meta: dict, record: AuditRecord) -> list[str]:
    """Each front-matter field of an experiment page that differs from its record.

    Args:
        meta: The page's front matter.
        record: The page's record, with a verdict.

    Returns:
        One message for each field that differs, in the order of the fields.

    Examples:
        >>> from datetime import UTC, datetime
        >>> from types import SimpleNamespace as NS
        >>> ident = NS(slug="m/L3/N7-positive", model_name="m", layer=3, kind="neuron",
        ...            neuron_idx=7, pole="positive")
        >>> when = datetime(2026, 1, 2, tzinfo=UTC)
        >>> record = NS(submission=NS(identifier=ident, supersedes=None),
        ...             verdict=NS(status="VERIFIED", confidence_score=0.9, timestamp=when))
        >>> meta = {"slug": "m/L3/N7-positive", "model": "m", "layer": 3, "neuron": 7,
        ...         "pole": "positive", "status": "VERIFIED", "balanced_accuracy": 0.9,
        ...         "timestamp": when.isoformat()}
        >>> front_matter_problems(meta, record)
        []
        >>> front_matter_problems({**meta, "layer": "5x"}, record)
        ["front matter layer='5x' but record has 3"]
    """
    ident = record.submission.identifier
    values = {
        "slug": ident.slug,
        "model": ident.model_name,
        "layer": ident.layer,
        **_unit_meta(ident),
        "status": record.verdict.status,
        "balanced_accuracy": record.verdict.confidence_score,
        "timestamp": record.verdict.timestamp.isoformat(),
        "supersedes": record.submission.supersedes,
    }
    return [
        f"front matter {key}={meta.get(key)!r} but record has {value!r}"
        for key, value in values.items()
        if meta.get(key) != value
    ]
