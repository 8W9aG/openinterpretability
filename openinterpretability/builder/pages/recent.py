"""A model's most recent experiments, for its page (issue #3276).

The home page lists the newest experiments of the whole registry. A model's page lists
its own, from the tree, because model pages render before the registry's statistics.
"""

from __future__ import annotations

from datetime import UTC

RECENT_ON_MODEL = 10  # experiments a model page lists


def unit_label(ident) -> str:
    """Return ``N12``, ``H3``, ``F40``, or ``S0123456789ab`` for a unit identifier.

    The template adds the layer and pole.

    Args:
        ident: The unit identifier from an audit submission.

    Returns:
        Short unit label such as ``N12``, ``H3``, ``F40``, or ``S0123456789ab``.

    Examples:
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> unit_label(NeuronIdentifier(model_name="m", layer=0, neuron_idx=12, pole="positive"))
        'N12'
    """
    kind = ident.kind
    if kind == "attn_head":
        return f"H{ident.head_idx}"
    if kind == "dictionary_feature":
        return f"F{ident.feature_idx}"
    if kind == "superposition":
        return f"S{ident.superposition_id}"
    return f"N{ident.neuron_idx}"


def recent_experiments(model, n: int = RECENT_ON_MODEL) -> list[dict]:
    """The model's ``n`` newest experiments, whatever their verdict, newest first.

    Args:
        model: The model node in the site tree.
        n: Maximum number of experiments to return.

    Returns:
        Up to ``n`` summary dicts for the model's newest experiments, newest first.

    Examples:
        >>> from datetime import UTC, datetime
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.identifiers import NeuronIdentifier
        >>> ident = NeuronIdentifier(model_name="m", layer=1, neuron_idx=4, pole="positive")
        >>> rec = SimpleNamespace(
        ...     verdict=SimpleNamespace(
        ...         status="VERIFIED", timestamp=datetime(2026, 1, 2, tzinfo=UTC)
        ...     ),
        ...     submission=SimpleNamespace(identifier=ident, natural_language_explanation="Cats."),
        ...     self_reviewed=False,
        ... )
        >>> exp = SimpleNamespace(
        ...     id="20260102T000000Z", href="e.html", record=rec, reuses=None,
        ...     sig=SimpleNamespace(conclusiveness=0.95, direction="supports"),
        ... )
        >>> unit = SimpleNamespace(experiments=[exp])
        >>> model = SimpleNamespace(layers=[SimpleNamespace(units=[unit])])
        >>> [(r["unit"], r["status"], r["reviewed_date"]) for r in recent_experiments(model)]
        [('N4', 'VERIFIED', '2026-01-02')]
    """
    found = [e for layer in model.layers for unit in layer.units for e in unit.experiments]
    found.sort(key=lambda e: (e.record.verdict.timestamp, e.id), reverse=True)
    rows = []
    for e in found[:n]:
        verdict, ident = e.record.verdict, e.record.submission.identifier
        when = verdict.timestamp.astimezone(UTC)
        rows.append({
            "href": e.href, "layer": ident.layer, "unit": unit_label(ident),
            "pole": getattr(ident, "pole", None), "status": verdict.status,
            "conclusiveness": e.sig.conclusiveness, "evidence_direction": e.sig.direction,
            "self_reviewed": e.record.self_reviewed, "remeasurement": e.reuses is not None,
            "explanation": e.record.submission.natural_language_explanation,
            "reviewed_iso": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "reviewed_date": when.strftime("%Y-%m-%d"),
        })  # fmt: skip
    return rows
