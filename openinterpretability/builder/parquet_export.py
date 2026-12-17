"""Bundle every experiment into a columnar registry for bulk analysis.

One row per experiment, whatever its verdict. ``unit_status`` is the standing of the row's
neuron pole, head or feature (``docs/PROTOCOL.md`` §3 step 9). It is CONTESTED when the
unit's reviews disagree, and is repeated on each of its rows. ``counts_toward_status``
marks the rows that the standing rests on. ``errata`` lists the ids of the errata
(``wiki/errata.jsonl``) that cover the row's record. ``is_latest`` marks the newest experiment for
each unit, which is not necessarily one of those.

``kind`` tells the units apart:

- A neuron pole row has ``neuron_idx`` and ``pole``.
- An attention head row has ``head_idx``.
- A dictionary feature row (the learned-basis baseline) has ``dictionary`` and
  ``feature_idx``.
- A superposition row has ``superposition_id`` and ``superposition_members``: the indices
  of its member neurons in the layer, in index order.

Filter on ``kind`` before computing native-neuron statistics. Writes two copies of the
same table:

* ``data/registry.parquet`` -- stable URL, always the latest build (short cache).
* ``data/snapshots/registry-<sha256>.parquet`` -- content-addressed, cached forever.

``data/manifest.json`` points at the current snapshot. ``data/draws.parquet`` has one
row per random draw that could not be audited (dead or default-on, ``wiki/draws/``).

Output is deterministic: identical records produce byte-identical files, so an
unchanged registry deploys as a no-op.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from openinterpretability.builder.draws_export import export_draws  # noqa: F401  (re-exported)
from openinterpretability.builder.parquet_schema import (
    ATTRIBUTION_COLUMNS,
    CAUSAL_COLUMNS,
    CONFOUND_COLUMNS,
    COUNTERFACTUAL_TYPE,  # noqa: F401  (re-exported)
    DICTIONARY_COLUMNS,
    HEAD_COLUMNS,
    JOINT_COLUMNS,
    LENS_COLUMNS,
    OV_COLUMNS,
    PARTNER_COLUMNS,
    REGISTRY_SCHEMA,
    UNIT_INDEX_COLUMNS,
)
from openinterpretability.builder.slim import full_records
from openinterpretability.builder.tree import SIDES, Experiment, mlp_widths
from openinterpretability.core.confounds import MATCH_LABEL_SETS, NO_MATCH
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
        "superposition_members": superposition.neurons if superposition else None,
    }


def _verdict_columns(record: AuditRecord) -> dict:
    """Return the verdict, test-count, contributor, and environment columns for ``record``.

    Args:
        record: The audit record whose verdict fields fill the row.
    """
    verdict = record.verdict
    causal = verdict.causal_metrics if verdict else None
    # A one-token prompt (protocol 0.8) is recorded but not measured, so it isn't a test.
    tests = [t for t in verdict.adversarial_test_results if t.measured] if verdict else []
    return {
        "status": verdict.status if verdict else None,
        # The decision rule the verdict was judged under (docs/PROTOCOL.md §6).
        "protocol_version": verdict.policy.protocol_version if verdict and verdict.policy else None,
        "confidence_score": verdict.confidence_score if verdict else None,
        **_columns(causal, CAUSAL_COLUMNS),
        "tests_total": len(tests),
        "tests_passed": sum(t.passed for t in tests),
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


def experiment_row(exp: Experiment, corpus_sources: Sources = None, *, with_json=True) -> dict:
    """Return one experiment's row for the registry Parquet table.

    Args:
        exp: The site-tree experiment whose record and standing fill the row.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256
            (:func:`openinterpretability.corpus.load_sources`), used to infer missing corpus
            sources.
        with_json: When ``True``, include ``record_json`` with the full record as JSON
            (:func:`record_to_row`).

    Returns:
        Complete row dictionary matching :data:`REGISTRY_SCHEMA`.
    """
    sub, verdict = exp.record.submission, exp.record.verdict
    metrics, scores = verdict.metrics, verdict.explanation_scores
    top = sub.correlated_neurons[0] if sub.correlated_neurons else None
    attribution = sub.input_attribution
    if attribution is not None and not attribution.examples:
        attribution = None  # every example was skipped: nothing measured
    return {
        **record_to_row(exp.record, with_json=with_json),
        **_standing_columns(exp),
        **_corpus_columns(sub.provenance, corpus_sources or {}),
        "balanced_accuracy": metrics.balanced_accuracy if metrics else None,
        "effective_hard_negatives": exp.sig.negatives.clusters,
        "effective_holdouts": exp.sig.holdouts.clusters,
        "confound_baseline": metrics.confound_baseline if metrics else None,
        "confound_baseline_accuracy": metrics.confound_baseline_accuracy if metrics else None,
        **_columns(sub.confounds, CONFOUND_COLUMNS),
        **_match_columns(sub.confounds),
        **_columns(top, PARTNER_COLUMNS),
        **_columns(verdict.joint_ablation, JOINT_COLUMNS),
        **_columns(sub.vocabulary_lens, LENS_COLUMNS),
        **_columns(attribution, ATTRIBUTION_COLUMNS),
        "detection_score": _balanced(scores.detection if scores else None),
        "fuzzing_score": _balanced(scores.fuzzing if scores else None),
        "embedding_auroc": scores.embedding_auroc if scores else None,
        **_columns(sub.head_profile, HEAD_COLUMNS),
        **_columns(sub.head_profile and sub.head_profile.ov_lens, OV_COLUMNS),
        **_columns(sub.dictionary_profile, DICTIONARY_COLUMNS),
    }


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


BATCH_ROWS = 64  # rows per Arrow batch: one batch's full records are in memory at a time


def records_to_table(
    experiments: Sequence[Experiment],
    corpus_sources: Sources = None,
    *,
    with_json: bool = True,
    full: bool = True,
) -> pa.Table:
    """The registry table: one row per experiment, in a fixed order (:func:`record_batches`).

    Args:
        experiments: The site-tree experiments to export.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include the ``record_json`` column.
        full: When ``False``, make the rows from the records that the experiments hold, which
            can be slim (:func:`record_batches`).

    Returns:
        PyArrow table with one row per experiment in deterministic unit order.

    Examples:
        >>> records_to_table([], with_json=False).num_rows
        0
    """
    schema = registry_schema(with_json)
    batches = record_batches(experiments, corpus_sources, with_json, full=full)
    return pa.Table.from_batches(list(batches), schema=schema)


def registry_schema(with_json: bool = True) -> pa.Schema:
    """The registry's columns, without ``record_json`` for a table only the statistics read.

    Args:
        with_json: When ``True``, keep the ``record_json`` column in the returned schema.

    Returns:
        PyArrow schema for the registry Parquet table.

    Examples:
        >>> "record_json" in registry_schema().names, "record_json" in registry_schema(False).names
        (True, False)
    """
    if with_json:
        return REGISTRY_SCHEMA
    return REGISTRY_SCHEMA.remove(REGISTRY_SCHEMA.get_field_index("record_json"))


def record_batches(
    experiments: Sequence[Experiment],
    corpus_sources: Sources = None,
    with_json: bool = True,
    *,
    full: bool = True,
) -> Iterator[pa.RecordBatch]:
    """The registry's rows in their fixed order, :data:`BATCH_ROWS` at a time.

    The ``model_mlp_width`` column is filled for old records that do not give a width.
    ``record_json`` keeps the signed record as it is, or is left out when ``with_json`` is
    ``False``. Each batch loads its records in full and adds their JSON. So only one batch's
    JSON is in memory at a time. Holding all of it took about 3 GiB in a build (#4652).

    With ``full`` set to ``False``, no record is loaded again. Each row comes from the
    record that its experiment holds. For a slim record (``slim.py``), the columns of the
    fields that ``slim.UNIT_PAGE_ONLY`` empties are then null. The site's statistics read
    no such column (``registry_stats.STATS_COLUMNS``), so they use this (#14151).

    Args:
        experiments: The site-tree experiments to export in sorted order.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include ``record_json`` in each batch.
        full: When ``True``, load each slim record in full for its row.

    Yields:
        PyArrow record batches of at most :data:`BATCH_ROWS` rows in fixed unit order.

    Examples:
        >>> list(record_batches([]))
        []
    """
    widths = mlp_widths(e.record for e in experiments)
    order = sorted(experiments, key=_experiment_order)  # from the unit, not a whole row
    schema = registry_schema(with_json)
    for start in range(0, len(order), BATCH_ROWS):
        chunk = order[start : start + BATCH_ROWS]
        # A slim record lacks some columns' evidence (slim.py).
        with full_records(chunk) if full else nullcontext():
            rows = [_with_width(experiment_row(e, corpus_sources, with_json=with_json), widths)
                    for e in chunk]  # fmt: skip
        yield pa.RecordBatch.from_pylist(rows, schema=schema)


def _row_order(row: dict) -> tuple:
    """The fixed order of the registry's rows: by unit, then experiment.

    Args:
        row: A row dictionary containing unit columns and ``experiment_id``.
    """
    return (
        row["model_name"],
        row["layer"],
        list(SIDES).index(row["kind"]),
        row["dictionary"] or row["superposition_id"] or "",
        next((row[c] for c in UNIT_INDEX_COLUMNS if row[c] is not None), 0),
        row["pole"] or "",
        row["experiment_id"],
    )


def _experiment_order(e: Experiment) -> tuple:
    """:func:`_row_order` of ``e``'s row, from its unit's columns alone.

    Args:
        e: The site-tree experiment to compute a sort key for.
    """
    return _row_order(_unit_columns(e.record.submission.identifier, None) | {"experiment_id": e.id})


def _with_width(row: dict, widths: dict[str, int]) -> dict:
    """Return ``row`` with ``model_mlp_width`` filled from ``widths`` when absent.

    Args:
        row: The experiment row dictionary to copy.
        widths: Known MLP widths keyed by model name.
    """
    return {**row, "model_mlp_width": row["model_mlp_width"] or widths.get(row["model_name"])}


LATEST = "data/registry.parquet"
"""The registry parquet's path under the site: the build writes it, ``query`` reads it."""


def export_registry(
    experiments: Sequence[Experiment],
    output_dir: Path,
    corpus_sources: Sources = None,
    *,
    with_json: bool = True,
) -> Path:
    """Write the registry parquet, a snapshot, and a manifest, then return the parquet path.

    Args:
        experiments: The site-tree experiments to export.
        output_dir: The site root directory where ``data/`` files are written.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include the ``record_json`` column.

    Returns:
        Path to the written ``data/registry.parquet`` file under ``output_dir``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = export_registry([], Path(tmp), with_json=False)
        ...     out.name, (Path(tmp) / "data" / "manifest.json").is_file()
        ('registry.parquet', True)
    """
    data_dir = Path(output_dir) / "data"
    (data_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    latest = Path(output_dir) / LATEST
    # One row group per batch, so no column is ever whole in memory (#4652).
    with pq.ParquetWriter(
        latest,
        registry_schema(with_json),
        compression="zstd",  # pragma: no mutate, equivalent: pyarrow ignores case in codec names
    ) as writer:
        for batch in record_batches(experiments, corpus_sources, with_json):
            writer.write_batch(batch)
            pa.default_memory_pool().release_unused()  # Arrow keeps freed buffers otherwise

    with latest.open("rb") as f:
        digest = hashlib.file_digest(f, hashlib.sha256).hexdigest()[:16]
    snapshot = data_dir / "snapshots" / f"registry-{digest}.parquet"
    shutil.copyfile(latest, snapshot)

    manifest = {
        "latest": LATEST,
        "snapshot": snapshot.relative_to(output_dir).as_posix(),
        "sha256_prefix": digest,
        "experiments": len(experiments),
        "updated_at": max(
            (e.record.verdict.timestamp.isoformat() for e in experiments), default=None
        ),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return latest
