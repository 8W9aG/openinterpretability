"""Group every archived experiment into Model → Layer → Unit → Experiments.

A unit is an MLP neuron (both poles on one page), an attention head, a latent of a
sparse dictionary or a superposition. Latents are the learned-basis baseline. A
superposition is a sparse direction over one layer's neurons. Both are kept apart from
native-unit counts.

All experiments are published, whatever their verdict. Within a neuron, they are
ordered by how conclusive the result is (see :mod:`significance`). So a strong null
result sits next to a strong positive one, and is not hidden.

A pole's status is derived from its experiments by :mod:`standing`.

A neuron whose scans all stopped (dead or default-on) has no experiment. It still counts
as studied, as a stopped neuron of its layer (:mod:`openinterpretability.builder.registry.stopped`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

from openinterpretability.builder.hrefs import (  # noqa: F401  (re-exported: pages import them from here)
    circuits_href,
    experiment_href,
    feature_href,
    head_href,
    layer_href,
    model_href,
    neuron_href,
    unit_href,
)
from openinterpretability.builder.registry.experiment import (  # noqa: F401  (re-exported)
    LABEL_PREFIX,
    NATIVE_KINDS,
    NOUNS,
    SIDES,
    Experiment,
    unit_side,
)
from openinterpretability.builder.registry.model_node import (  # noqa: F401  (re-exported)
    ModelNode,
)
from openinterpretability.builder.registry.standing import native_standings, pole_standing
from openinterpretability.builder.registry.tree_helpers import (
    KNOWN_MLP_WIDTHS,
    _add_experiment,
    _link_revisions,
    _mark_reuse,
)
from openinterpretability.builder.registry.unit_nodes import LayerNode, UnitNode
from openinterpretability.core.errata import Erratum, apply_errata, covering, record_ref
from openinterpretability.core.schemas import AuditRecord

if TYPE_CHECKING:
    from openinterpretability.builder.registry.probe_facts import ProbeFacts


def mlp_widths(records: Iterable[AuditRecord]) -> dict[str, int]:
    """Return the neurons per MLP layer of each model, for records that do not give a width.

    A width on any record of the model wins over ``KNOWN_MLP_WIDTHS``.

    Args:
        records: Audit records whose recorded MLP widths override fallback widths.

    Returns:
        The width of each model, by its name.

    Examples:
        >>> mlp_widths([])["Qwen/Qwen2.5-0.5B"]
        4864
    """
    widths = dict(KNOWN_MLP_WIDTHS)
    for r in records:
        if r.submission.model_mlp_width:
            widths[r.submission.identifier.model_name] = r.submission.model_mlp_width
    return widths


def experiment_order(e: Experiment) -> tuple:
    """The sort key of a unit's experiments: most conclusive first.

    On ties, independent evidence comes before re-measurements, then newest first, then
    a fixed order.

    Args:
        e: Experiment node to compute a sort key for.

    Returns:
        The key. The most conclusive experiment has the smallest one.

    Examples:
        >>> from types import SimpleNamespace
        >>> from datetime import UTC, datetime
        >>> def experiment(id, conclusiveness):
        ...     verdict = SimpleNamespace(timestamp=datetime(2026, 11, 5, tzinfo=UTC))
        ...     return SimpleNamespace(
        ...         id=id, side="positive", independent=True,
        ...         sig=SimpleNamespace(conclusiveness=conclusiveness),
        ...         record=SimpleNamespace(verdict=verdict),
        ...     )
        >>> found = [experiment("weak", 0.2), experiment("strong", 0.9)]
        >>> [e.id for e in sorted(found, key=experiment_order)]
        ['strong', 'weak']
    """
    return (
        -e.sig.conclusiveness,
        not e.independent,
        -e.record.verdict.timestamp.timestamp(),
        e.side,
        e.id,
    )


def build_tree(
    records: Sequence[AuditRecord],
    errata: Sequence[Erratum],
    users: Mapping[str, str] | None = None,
    claims: Mapping[int, str] | None = None,
    facts: Mapping[int, ProbeFacts] | None = None,
) -> list[ModelNode]:
    """Group the reviewed records into models, layers and units.

    Each experiment lists the ``errata`` that cover its record
    (:mod:`openinterpretability.core.errata`), and holds the record with their edits applied.
    ``errata`` has no default, so that no caller can leave them out by mistake: pass
    ``load_errata(wiki_dir)``, or ``[]`` in a test.

    Args:
        records: Audit records to group; unreviewed records are skipped.
        errata: Errata entries applied to matching records.
        users: Fallback GitHub handles by record ref when a record has no contributor.
        claims: Precomputed claim hashes keyed by ``id(record)`` for slim or cached records.
        facts: What the probe results of a slim record gave as it loaded, keyed by
            ``id(record)``, for a record that no longer holds them (``probe_facts.py``).

    Returns:
        The models by name, each with its layers and units.

    Examples:
        >>> build_tree([], errata=[])
        []
    """
    reviewed = [r for r in records if r.verdict is not None]
    latest: dict[str, AuditRecord] = {}
    for r in reviewed:
        slug = r.submission.identifier.slug
        if slug not in latest or r.verdict.timestamp > latest[slug].verdict.timestamp:
            latest[slug] = r

    models: dict[str, ModelNode] = {}
    units: dict[tuple[str, int, int, str | None, int], UnitNode] = {}  # neurons, heads, features
    widths = mlp_widths(reviewed)
    for r in reviewed:
        found = covering(errata, r)
        edited, edits = apply_errata(r, found)
        is_latest = latest[r.submission.identifier.slug] is r
        # A known claim holds only for a record that no erratum edited. It comes from a slim
        # record (builder/archive/slim.py) or from the planner's cache (#7519).
        known = claims.get(id(r)) if claims and edited is r else None
        found_facts = facts.get(id(r)) if facts and edited is r else None
        experiment = _add_experiment(models, units, edited, is_latest, widths, known, found_facts)
        experiment.errata, experiment.edits = found, edits
        experiment.loaded = id(r)  # builder/archive/slim.py finds its file by this
        experiment.user = r.submission.contributor or (users or {}).get(record_ref(r))

    for (name, layer_idx, *_), node in sorted(units.items()):
        _mark_reuse(node.experiments)
        _link_revisions(node.experiments)
        for side in node.sides:
            pole = [e for e in node.experiments if e.side == side]
            if pole:
                node.standings[side] = pole_standing(pole)
        node.experiments.sort(key=experiment_order)
        model = models[name]
        if not model.layers or model.layers[-1].layer != layer_idx:
            model.layers.append(LayerNode(name, layer_idx, layer_href(model.slug, layer_idx)))
        model.layers[-1].units.append(node)
    return [models[name] for name in sorted(models)]


def claim_of(r: AuditRecord) -> str:
    """Return the hash that identifies ``r``'s hypothesis: its submission without provenance.

    Re-reviews of one submission share everything but provenance, so they share a claim.

    Args:
        r: Audit record whose submission is hashed.

    Returns:
        The hash, as a hex string.

    Examples:
        >>> from types import SimpleNamespace
        >>> submission = SimpleNamespace(model_dump_json=lambda exclude: "{}")
        >>> claim_of(SimpleNamespace(submission=submission))[:12]
        '44136fa355b3'
    """
    return hashlib.sha256(r.submission.model_dump_json(exclude={"provenance"}).encode()).hexdigest()


def false_discovery(models: Sequence[ModelNode]) -> dict:
    """Return the expected false discoveries among the current VERIFIED claims.

    There is one claim per native neuron pole or head. Dictionary features and
    superpositions are left out. They are not claims about one of the model's own units.

    Each claim is false with probability 1 − P(useful). So the expected number of false
    claims is their sum. The estimated false discovery rate is that sum over the number
    of claims.

    Args:
        models: Model nodes whose native VERIFIED standings are aggregated.

    Returns:
        The number of ``claims``, the ``expected_false`` ones and their ``rate``.

    Examples:
        >>> false_discovery([])
        {'claims': 0, 'expected_false': 0, 'rate': None}
    """
    from openinterpretability.core.stats import expected_false_discoveries

    # A claim backed by several agreeing reviews takes its weakest one's P(useful).
    claims = [
        min(e.sig.p_useful for e in s.readings)
        for _, _, s in native_standings(models)
        if s.verified
    ]
    expected = expected_false_discoveries(claims)
    return {
        "claims": len(claims),
        "expected_false": round(expected, 2),
        "rate": round(expected / len(claims), 4) if claims else None,
    }
