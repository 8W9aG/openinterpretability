"""Make the registry Parquet and the statistics in spawned processes, not forks (#4805).

A fork shares the build's memory pages until one of the two writes to a page. Then the
kernel copies that page. While the export ran in a fork, the build rendered pages. Each
object that the build touched changed a reference count, so the kernel copied much of the
tree. The fork then held about 1.6 GiB of its own, and the build's peak rose by as much.
The statistics' fork held about 1.5 GiB for the same reason.

A spawned process shares no pages with the build. The build makes each row from the
record that it holds, and sends the rows to the process:

- For the registry (:func:`export_apart`), the process adds each slim record's evidence
  columns from the row cache, or from the record loaded in full. Then it writes the files.
- For the statistics (:func:`stats_apart`), the rows are an Arrow table of only the columns
  that the queries read, and the process runs the queries.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from labinacan.site import pii, takedowns

from openinterpretability.builder.export.parquet_export import (
    BATCH_ROWS,
    REGISTRY_SCHEMA,
    Sources,
    _experiment_order,
    experiment_row,
    export_plan,
    write_registry,
)
from openinterpretability.builder.registry.registry_stats import STATS_COLUMNS, registry_stats

if TYPE_CHECKING:
    from openinterpretability.builder.registry.experiment import Experiment
    from openinterpretability.builder.row_cache import RowCache


def export_apart(
    experiments: Sequence[Experiment],
    output_dir: Path,
    corpus_sources: Sources,
    jobs: int,
    rows: RowCache | None = None,
) -> Callable[[], Path]:
    """Start the registry export, and return a function that waits for its parquet path.

    With more than one job, the files are written in a spawned process while the build
    goes on. With one job, they are written now, in this process. Call this after the build
    scrubs the experiments (``registry_pii.scrub_experiments``).

    Args:
        experiments: The site-tree experiments to export.
        output_dir: The site root directory where ``data/`` files are written.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        jobs: The build's worker process count.
        rows: The row cache (``row_cache.py``), or ``None``.

    Returns:
        A function that returns the path of ``data/registry.parquet`` when the export ends.
    """
    plan = export_plan(experiments, corpus_sources)
    return _apart(
        "the registry export", partial(write_registry, rows=rows), (plan, output_dir), jobs
    )


def stats_apart(
    experiments: Sequence[Experiment], draws: Sequence, corpus_sources: Sources, jobs: int
) -> Callable[[], dict]:
    """Start the home page's statistics, and return a function that waits for them.

    They read the true text, so call this before the build scrubs the experiments. The rows
    come from the records that the build holds, most of them slim, and no record is loaded
    in full again. That took 124 s of a warm build (#14151). The statistics read no column
    that a slim record lacks (``registry_stats.STATS_COLUMNS``).

    Args:
        experiments: Unscrubbed experiments whose rows the statistics are queried over.
        draws: Random draw rows counted in the registry summary.
        corpus_sources: Committed sidecar metadata keyed by corpus SHA-256, or ``None``.
        jobs: The build's worker process count. With one job, they are made now.

    Returns:
        A function that returns the totals and leaderboards, scrubbed of personal data.

    Examples:
        >>> stats_apart([], [], None, jobs=1)()["totals"]["experiments"]
        0
    """
    table = _stats_table(experiments, corpus_sources)
    return _apart("the statistics", scrubbed_stats, (table, draws), jobs)


def _stats_table(experiments: Sequence[Experiment], sources: Sources) -> pa.Table:
    """Build only the queried columns, holding one batch of row dictionaries at a time.

    Args:
        experiments: Unscrubbed experiments in site order.
        sources: Corpus metadata for records without their own source.

    Returns:
        The statistics columns in registry order. None need the full evidence or MLP width.
    """
    schema = pa.schema([REGISTRY_SCHEMA.field(name) for name in STATS_COLUMNS])
    ordered = sorted(experiments, key=_experiment_order)
    batches = []
    for start in range(0, len(ordered), BATCH_ROWS):
        chunk = ordered[start : start + BATCH_ROWS]
        rows = [experiment_row(e, sources, with_json=False, evidence={}) for e in chunk]
        batches.append(pa.RecordBatch.from_pylist(rows, schema=schema))
    return pa.Table.from_batches(batches, schema=schema)


def scrubbed_stats(table: pa.Table, draws: Sequence) -> dict:
    """Query the statistics over ``table``, and scrub what they publish.

    Args:
        table: The registry's rows, with at least ``registry_stats.STATS_COLUMNS``.
        draws: Random draw rows counted in the registry summary.

    Returns:
        The statistics
        (:func:`~openinterpretability.builder.registry.registry_stats.registry_stats`).

    Examples:
        >>> scrubbed_stats(_stats_table([], None), [])["recent"]
        []
    """
    return pii.scrub(registry_stats(table, draws))


def _apart(name: str, work: Callable[..., Any], args: tuple, jobs: int) -> Callable[[], Any]:
    """Start ``work(*args)`` in a spawned process, and return a function that waits for it.

    With one job, the work runs now, in this process.

    Args:
        name: What the work is, for the error when it fails.
        work: A module-level function, or a ``partial`` of one, which the process imports.
        args: Its arguments, which are sent to the process.
        jobs: The build's worker process count.

    Returns:
        A function that returns the result, or raises the process's error.
    """
    if jobs <= 1:
        value = work(*args)
        return lambda: value
    # The child sends one (ok, value) message. This process closes its copy of the
    # writer after the start, so that recv() raises EOFError if the child dies first.
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    child = (work, args, takedowns.active_hashes(), writer)
    process = context.Process(target=_run_apart, args=child)
    process.start()
    writer.close()

    def result() -> Any:
        """Wait for the process, and return its value or raise its error."""
        ok, value = reader.recv()
        process.join()
        if not ok:
            raise RuntimeError(f"{name} failed:\n{value}")
        return value

    return result


def _run_apart(work, args, hashes, writer) -> None:
    """Run ``work(*args)`` in the spawned process, and send the result to the build.

    Args:
        work: The function to run.
        args: Its arguments.
        hashes: The build's takedown hashes. A spawned process starts with none.
        writer: The pipe end that sends ``(True, value)`` or ``(False, traceback)``.
    """
    import traceback

    # labinacan has no public function that sets the hashes themselves.
    takedowns._active = hashes  # noqa: SLF001
    pii.find_spans.cache_clear()  # it holds matches found with the old hashes
    try:
        value = work(*args)
        pii.save_spans()  # the build cannot see the matches that this process found
        writer.send((True, value))
    except BaseException:  # noqa: BLE001  (the build raises it again)
        writer.send((False, traceback.format_exc()))
    finally:
        writer.close()
