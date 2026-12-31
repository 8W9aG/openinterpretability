"""Make one registry row from one experiment (``parquet_export.py``).

Most columns come from the record that the build holds, which can be slim (``slim.py``).
The :data:`EVIDENCE_COLUMNS` need the record in full (:func:`evidence_columns`).
"""

from __future__ import annotations

from collections.abc import Mapping

from openinterpretability.builder.export.parquet_schema import (
    ATTRIBUTION_COLUMNS,
    CAUSAL_COLUMNS,
    CONFOUND_COLUMNS,
    DICTIONARY_COLUMNS,
    HEAD_COLUMNS,
    JOINT_COLUMNS,
    LENS_COLUMNS,
    OV_COLUMNS,
    PARTNER_COLUMNS,
)
from openinterpretability.builder.registry.probe_facts import probe_counts
from openinterpretability.builder.registry.tree import Experiment
from openinterpretability.core.analysis.confounds import MATCH_LABEL_SETS, NO_MATCH
from openinterpretability.core.schemas import AuditRecord, CorpusSource

Sources = Mapping[str, CorpusSource] | None


def record_to_row(record: AuditRecord, *, with_json: bool = True) -> dict:
    """The registry columns that come from ``record`` alone.

    Args:
        record: The audit record to turn into a flat row dictionary.
        with_json: When ``True``, include ``record_json`` with the full record as JSON (#4652).

    Returns:
        Flat dictionary of unit, submission, and verdict column values.
    """
    sub = record.submission
    row = {
        **_unit_columns(sub.identifier, sub.superposition_profile),
        "model_num_layers": sub.model_num_layers,
        "model_mlp_width": sub.model_mlp_width,
        "model_n_heads": sub.model_n_heads,
        "explanation": sub.natural_language_explanation,
        "activating_tokens": sub.activating_tokens,
        "is_lookahead": sub.lookahead.is_lookahead,
        "target_upcoming_tokens": sub.lookahead.target_upcoming_tokens,
        "kl_divergence": sub.lookahead.kl_divergence,
        "max_activation": sub.max_activation,
        "counterfactuals": [cf.model_dump() for cf in sub.counterfactuals],
        **_verdict_columns(record),
    }
    if with_json:
        row["record_json"] = record.model_dump_json()
    return row


def _unit_columns(ident, superposition) -> dict:
    """Return the unit-identifying columns for one experiment row.

    Args:
        ident: The unit identifier from the submission.
        superposition: The superposition profile when ``ident`` is a superposition, else ``None``.
    """
    kind = ident.kind
    return {
        "slug": ident.slug,
        "model_name": ident.model_name,
        "kind": ident.kind,
        "layer": ident.layer,
        "neuron_idx": ident.neuron_idx if kind == "mlp_neuron_pole" else None,
        "pole": ident.pole,
        "head_idx": ident.head_idx if kind == "attn_head" else None,
        "dictionary": ident.dictionary if kind == "dictionary_feature" else None,
        "feature_idx": ident.feature_idx if kind == "dictionary_feature" else None,
        "superposition_id": ident.superposition_id if kind == "superposition" else None,
        "superposition_members": (
            superposition.neurons if superposition and not superposition.reads_input else None
        ),
    }


def _verdict_columns(record: AuditRecord) -> dict:
    """Return the verdict, test-count, contributor, and environment columns for ``record``.

    Args:
        record: The audit record whose verdict fields fill the row.
    """
    verdict = record.verdict
    causal = verdict.causal_metrics if verdict else None
    total, passed = probe_counts(verdict)
    return {
        "status": verdict.status if verdict else None,
        # The decision rule the verdict was judged under (docs/PROTOCOL.md §6).
        "protocol_version": verdict.policy.protocol_version if verdict and verdict.policy else None,
        "confidence_score": verdict.confidence_score if verdict else None,
        **_columns(causal, CAUSAL_COLUMNS),
        "tests_total": total,
        "tests_passed": passed,
        "submitting_agent_model": record.submission.submitting_agent_model,
        "reviewer_agent_model": verdict.reviewer_agent_model if verdict else None,
        "submitting_contributor": record.submission.contributor,
        "reviewer_contributor": verdict.contributor if verdict else None,
        **_product(record),
        "self_reviewed": record.self_reviewed if verdict else None,
        "reviewed_at": verdict.timestamp if verdict else None,
    }


def _product(record) -> dict:
    """The agent product and host, from the verdict's environment, else the scan's.

    Args:
        record: The audit record whose environment metadata supplies ``agent_product`` and ``host``.
    """
    verdict, provenance = record.verdict, record.submission.provenance
    found = [verdict and verdict.environment, provenance and provenance.environment]
    env = next((e for e in found if e is not None), None)
    return {"agent_product": env and env.agent_product, "host": env and env.host}


def _columns(obj, columns: dict[str, str]) -> dict:
    """Read each mapped attribute from ``obj``, or fill ``None`` when ``obj`` is absent.

    Args:
        obj: The source object to read attributes from, or ``None``.
        columns: Map from Parquet column name to attribute name on ``obj``.
    """
    return {col: getattr(obj, attr) if obj is not None else None for col, attr in columns.items()}


def evidence_columns(record: AuditRecord, *, with_json: bool = True) -> dict:
    """The registry columns that need ``record`` in full: :data:`EVIDENCE_COLUMNS`.

    They come from ``record_json`` and from the fields that ``slim.UNIT_PAGE_ONLY``
    empties. A slim record gives None for each of them. The build keeps them for each
    record file between builds (``row_cache.py``, #14151).

    Args:
        record: The full audit record.
        with_json: When ``True``, include ``record_json`` with the record as JSON (#4652).

    Returns:
        Each evidence column's value.
    """
    sub = record.submission
    top = sub.correlated_neurons[0] if sub.correlated_neurons else None
    attribution = sub.input_attribution
    if attribution is not None and not attribution.examples:
        attribution = None  # every example was skipped: nothing measured
    out = {
        **_columns(sub.confounds, CONFOUND_COLUMNS),
        **_match_columns(sub.confounds),
        **_columns(top, PARTNER_COLUMNS),
        **_columns(sub.vocabulary_lens, LENS_COLUMNS),
        **_columns(attribution, ATTRIBUTION_COLUMNS),
    }
    if with_json:
        out["record_json"] = record.model_dump_json()
    return out


def experiment_row(
    exp: Experiment,
    corpus_sources: Sources = None,
    *,
    with_json: bool = True,
    evidence: dict | None = None,
) -> dict:
    """Return one experiment's row for the registry Parquet table.

    Args:
        exp: The site-tree experiment whose record and standing fill the row.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256
            (:func:`openinterpretability.corpora.corpus.load_sources`), used to infer missing corpus
            sources.
        with_json: When ``True``, include ``record_json`` with the full record as JSON
            (:func:`record_to_row`).
        evidence: The :func:`evidence_columns` of ``exp``'s full record, when ``exp``
            holds a slim record. ``None`` computes them from the record that ``exp`` holds.

    Returns:
        Complete row dictionary matching :data:`REGISTRY_SCHEMA`.
    """
    sub, verdict = exp.record.submission, exp.record.verdict
    metrics, scores = verdict.metrics, verdict.explanation_scores
    # A slim record lacks the evidence columns, so the export gives them (row_cache.py).
    if evidence is None:
        evidence = evidence_columns(exp.record, with_json=with_json)
    return {
        **record_to_row(exp.record, with_json=False),
        # A slim record holds no probe results: the build counted them as it loaded (#4805).
        **_tests_columns(exp.tests),
        **evidence,
        **_standing_columns(exp),
        **_corpus_columns(sub.provenance, corpus_sources or {}),
        "balanced_accuracy": metrics.balanced_accuracy if metrics else None,
        "effective_hard_negatives": exp.sig.negatives.clusters,
        "effective_holdouts": exp.sig.holdouts.clusters,
        "confound_baseline": metrics.confound_baseline if metrics else None,
        "confound_baseline_accuracy": metrics.confound_baseline_accuracy if metrics else None,
        **_columns(verdict.joint_ablation, JOINT_COLUMNS),
        "detection_score": _balanced(scores.detection if scores else None),
        "fuzzing_score": _balanced(scores.fuzzing if scores else None),
        "embedding_auroc": scores.embedding_auroc if scores else None,
        **_columns(sub.head_profile, HEAD_COLUMNS),
        **_columns(sub.head_profile and sub.head_profile.ov_lens, OV_COLUMNS),
        **_columns(sub.dictionary_profile, DICTIONARY_COLUMNS),
    }


def _tests_columns(tests: tuple[int, int] | None) -> dict:
    """Return the test-count columns from counts made as the record loaded, if any.

    Args:
        tests: ``Experiment.tests``: ``(total, passed)``, or ``None`` when the record that
            the experiment holds has its probe results.

    Examples:
        >>> _tests_columns((3, 2)), _tests_columns(None)
        ({'tests_total': 3, 'tests_passed': 2}, {})
    """
    if tests is None:
        return {}
    return {"tests_total": tests[0], "tests_passed": tests[1]}


def _standing_columns(exp: Experiment) -> dict:
    """Return the standing, significance, errata, and relation columns for ``exp``.

    Args:
        exp: The site-tree experiment to read standing and link metadata from.
    """
    return {
        "experiment_id": exp.id,
        "is_latest": exp.is_latest,
        "unit_status": exp.standing.status if exp.standing else None,
        "counts_toward_status": exp.counts,
        "errata": [erratum.id for erratum in exp.errata],
        "p_useful": exp.sig.p_useful,
        "conclusiveness": exp.sig.conclusiveness,
        "evidence_direction": exp.sig.direction,
        "reuses_probes_of": exp.reuses,
        "supersedes": exp.record.submission.supersedes,
        "sister_of": exp.record.submission.sister_of,
    }


def _match_columns(confounds) -> dict:
    """One label set's measures per match label set, so a query can find such units.

    Args:
        confounds: The submission's confound measurements, or ``None``.
    """
    out = {}
    for name in MATCH_LABEL_SETS:
        found = ((confounds.labels or {}) if confounds else {}).get(name)
        key = name.replace(" ", "_")
        active = sum(s.active for s in found.levels if s.label != NO_MATCH) if found else None
        out[f"{key}_r2"] = found.r2 if found else None
        out[f"{key}_mi_bits"] = found.mutual_information_bits if found else None
        out[f"{key}_active_tokens"] = active
    return out


def _corpus_columns(prov, corpus_sources: dict) -> dict:
    """The scan's corpus, inferred from the committed sidecars when the record has none.

    Args:
        prov: The submission's scan provenance, or ``None``.
        corpus_sources: Committed sidecar corpus metadata keyed by corpus SHA-256.
    """
    source = prov.corpus_source if prov else None
    inferred = source is None and prov is not None and prov.corpus_sha256 in corpus_sources
    source = corpus_sources[prov.corpus_sha256] if inferred else source
    return {
        "selection": prov.selection if prov else None,
        "corpus_sha256": prov.corpus_sha256 if prov else None,
        "corpus_dataset": source.dataset if source else None,
        "corpus_revision": source.revision if source else None,
        "corpus_license": source.license if source else None,
        "corpus_source_inferred": inferred if source else None,
        "window_tokens": prov.snippet_tokens if prov else None,
    }


def _balanced(score) -> float | None:
    """Return ``score.balanced_accuracy``, or ``None`` when no score is present.

    Args:
        score: A detection or fuzzing score object, or ``None``.
    """
    return score.balanced_accuracy if score else None


EVIDENCE_COLUMNS = (
    *CONFOUND_COLUMNS,
    *_match_columns(None),
    *PARTNER_COLUMNS,
    *LENS_COLUMNS,
    *ATTRIBUTION_COLUMNS,
    "record_json",
)
"""The columns of :func:`evidence_columns`: the only columns that need a record in full."""
