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
  of its member neurons in the layer, in index order. The members are null for a
  direction over the MLP's input, which has no member neurons.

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
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from openinterpretability.builder.archive.slim import full_records
from openinterpretability.builder.export.draws_export import export_draws  # noqa: F401  (re-exported)
from openinterpretability.builder.export.parquet_rows import (  # noqa: F401  (re-exported)
    EVIDENCE_COLUMNS,
    Sources,
    _balanced,
    _columns,
    _corpus_columns,
    _match_columns,
    _product,
    _standing_columns,
    _unit_columns,
    _verdict_columns,
    evidence_columns,
    experiment_row,
    record_to_row,
)
from openinterpretability.builder.export.parquet_schema import (
    COUNTERFACTUAL_TYPE,  # noqa: F401  (re-exported)
    REGISTRY_SCHEMA,
    UNIT_INDEX_COLUMNS,
)
from openinterpretability.builder.registry.tree import SIDES, Experiment, mlp_widths

if TYPE_CHECKING:
    from openinterpretability.builder.row_cache import RowCache


BATCH_ROWS = 64  # rows per Arrow batch: one batch's full records are in memory at a time


def records_to_table(
    experiments: Sequence[Experiment],
    corpus_sources: Sources = None,
    *,
    with_json: bool = True,
    full: bool = True,
    rows: RowCache | None = None,
) -> pa.Table:
    """The registry table: one row per experiment, in a fixed order (:func:`record_batches`).

    Args:
        experiments: The site-tree experiments to export.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include the ``record_json`` column.
        full: When ``False``, make the rows from the records that the experiments hold, which
            can be slim (:func:`record_batches`).
        rows: The row cache (``row_cache.py``), or ``None`` to load each slim record in full.

    Returns:
        PyArrow table with one row per experiment in deterministic unit order.

    Examples:
        >>> records_to_table([], with_json=False).num_rows
        0
    """
    schema = registry_schema(with_json)
    batches = record_batches(experiments, corpus_sources, with_json, full=full, rows=rows)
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
    rows: RowCache | None = None,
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

    With ``rows``, a slim record's :data:`EVIDENCE_COLUMNS` come from the row cache when it
    holds them. Only the other records are loaded in full (``row_cache.py``, #14151).

    Args:
        experiments: The site-tree experiments to export in sorted order.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include ``record_json`` in each batch.
        full: When ``True``, load each slim record in full for its row.
        rows: The row cache, or ``None`` to load each slim record in full.

    Yields:
        PyArrow record batches of at most :data:`BATCH_ROWS` rows in fixed unit order.

    Examples:
        >>> list(record_batches([]))
        []
    """
    plan = export_plan(experiments, corpus_sources, with_json=with_json, full=full)
    yield from plan_batches(plan, with_json, rows)


@dataclass
class ExportPlan:
    """The registry's rows before their evidence columns, in row order (:func:`export_plan`).

    A spawned process can write the registry from it, because it holds no link to the site
    tree (``registry_apart.py``, #4805).
    """

    rows: list[tuple[dict, Experiment | None]]
    """Each row, and for a slim record, the detached experiment whose evidence it lacks."""
    updated_at: str | None
    """The newest verdict's time, for the manifest."""


def export_plan(
    experiments: Sequence[Experiment],
    corpus_sources: Sources = None,
    *,
    with_json: bool = True,
    full: bool = True,
) -> ExportPlan:
    """Make each row from the record that its experiment holds, in the registry's order.

    A row of a slim record then lacks its :data:`EVIDENCE_COLUMNS`. :func:`plan_batches`
    adds them. With ``full`` set to ``False``, no row waits for them (:func:`record_batches`).

    Args:
        experiments: The site-tree experiments to export.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include ``record_json`` in each row.
        full: When ``True``, mark each slim record's row for its evidence columns.

    Returns:
        The rows and the manifest's verdict time.

    Examples:
        >>> plan = export_plan([])
        >>> plan.rows, plan.updated_at
        ([], None)
    """
    widths = mlp_widths(e.record for e in experiments)
    rows = []
    for e in sorted(experiments, key=_experiment_order):  # from the unit, not a whole row
        later = full and e.source is not None  # a slim record lacks its evidence (slim.py)
        row = experiment_row(e, corpus_sources, with_json=with_json, evidence={} if later else None)
        rows.append((_with_width(row, widths), _detached(e) if later else None))
    stamps = (e.record.verdict.timestamp.isoformat() for e in experiments)
    return ExportPlan(rows, max(stamps, default=None))


def _detached(e: Experiment) -> Experiment:
    """Return a copy of slim ``e`` with only what loads its full record, and no tree links.

    Args:
        e: A site-tree experiment that holds a slim record.
    """
    return Experiment(record=None, sig=None, id=e.id, is_latest=e.is_latest, errata=e.errata,
                      source=e.source, scrubbed=e.scrubbed)  # fmt: skip


def plan_batches(
    plan: ExportPlan, with_json: bool = True, rows: RowCache | None = None
) -> Iterator[pa.RecordBatch]:
    """The rows of ``plan`` with their evidence columns, :data:`BATCH_ROWS` at a time.

    Args:
        plan: The rows in the registry's order (:func:`export_plan`).
        with_json: When ``True``, include ``record_json`` in each batch.
        rows: The row cache, or ``None`` to load each slim record in full.

    Yields:
        PyArrow record batches of at most :data:`BATCH_ROWS` rows.

    Examples:
        >>> list(plan_batches(export_plan([])))
        []
    """
    schema = registry_schema(with_json)
    for start in range(0, len(plan.rows), BATCH_ROWS):
        chunk = plan.rows[start : start + BATCH_ROWS]
        slim = [e for _, e in chunk if e is not None]
        evidence = _chunk_evidence(slim, with_json, rows) if slim else {}
        out = [row if e is None else row | evidence[id(e)] for row, e in chunk]
        yield pa.RecordBatch.from_pylist(out, schema=schema)


def _chunk_evidence(chunk: Sequence[Experiment], with_json: bool, rows: RowCache | None) -> dict:
    """The :func:`evidence_columns` of each slim record in ``chunk``, by ``id()`` of its experiment.

    A slim record lacks the evidence (slim.py). Each comes from ``rows`` when it holds
    it, else from the record loaded in full, which ``rows`` then keeps.

    Args:
        chunk: One batch's experiments, each with a slim record.
        with_json: When ``True``, include ``record_json``.
        rows: The row cache, or ``None``.
    """
    out, missing = {}, []
    for e in chunk:
        key = rows.key(e, with_json) if rows else None
        found = rows.get(key) if rows else None
        if found is None:
            missing.append((e, key))
        else:
            out[id(e)] = found
    with full_records([e for e, _ in missing]):
        for e, key in missing:
            out[id(e)] = evidence_columns(e.record, with_json=with_json)
            if rows:
                rows.put(key, out[id(e)])
    return out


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
    rows: RowCache | None = None,
) -> Path:
    """Write the registry parquet, a snapshot, and a manifest, then return the parquet path.

    Args:
        experiments: The site-tree experiments to export.
        output_dir: The site root directory where ``data/`` files are written.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        with_json: When ``True``, include the ``record_json`` column.
        rows: The row cache (``row_cache.py``), or ``None``. After the export, it keeps
            only the entries that this export used.

    Returns:
        Path to the written ``data/registry.parquet`` file under ``output_dir``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = export_registry([], Path(tmp), with_json=False)
        ...     out.name, (Path(tmp) / "data" / "manifest.json").is_file()
        ('registry.parquet', True)
    """
    plan = export_plan(experiments, corpus_sources, with_json=with_json)
    return write_registry(plan, output_dir, with_json=with_json, rows=rows)


def write_registry(
    plan: ExportPlan, output_dir: Path, *, with_json: bool = True, rows: RowCache | None = None
) -> Path:
    """Write the registry parquet, a snapshot and a manifest of ``plan`` (:func:`export_registry`).

    Args:
        plan: The rows in the registry's order (:func:`export_plan`).
        output_dir: The site root directory where ``data/`` files are written.
        with_json: When ``True``, include the ``record_json`` column.
        rows: The row cache, or ``None``. After the export, it keeps only the entries that
            this export used.

    Returns:
        Path to the written ``data/registry.parquet`` file under ``output_dir``.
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
        for batch in plan_batches(plan, with_json, rows):
            writer.write_batch(batch)
            pa.default_memory_pool().release_unused()  # Arrow keeps freed buffers otherwise
    if rows:
        rows.prune()  # the entries of records that this export did not read

    with latest.open("rb") as f:
        digest = hashlib.file_digest(f, hashlib.sha256).hexdigest()[:16]
    snapshot = data_dir / "snapshots" / f"registry-{digest}.parquet"
    shutil.copyfile(latest, snapshot)

    manifest = {
        "latest": LATEST,
        "snapshot": snapshot.relative_to(output_dir).as_posix(),
        "sha256_prefix": digest,
        "experiments": len(plan.rows),
        "updated_at": plan.updated_at,
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return latest
