"""Write the registry Parquet in a spawned process, not in a fork of the build (#4805).

A fork shares the build's memory pages until one of the two writes to a page. Then the
kernel copies that page. While the export ran in a fork, the build rendered pages. Each
object that the build touched changed a reference count, so the kernel copied much of the
tree. The fork then held about 1.6 GiB of its own, and the build's peak rose by as much.

A spawned process shares no pages with the build. The build makes each row from the
record that it holds (:func:`~openinterpretability.builder.parquet_export.export_plan`),
and sends the rows to the process. The process adds each slim record's evidence columns
from the row cache, or from the record loaded in full, and writes the same files.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from labinacan.site import pii, takedowns

from openinterpretability.builder.parquet_export import Sources, export_plan, write_registry

if TYPE_CHECKING:
    from openinterpretability.builder.experiment import Experiment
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
    if jobs <= 1:
        path = write_registry(plan, output_dir, rows=rows)
        return lambda: path
    # The child sends one (ok, value) message. This process closes its copy of the
    # writer after the start, so that recv() raises EOFError if the child dies first.
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    args = (plan, output_dir, rows, takedowns.active_hashes(), writer)
    process = context.Process(target=_write_apart, args=args)
    process.start()
    writer.close()

    def result() -> Path:
        """Wait for the export process, and return its path or raise its error."""
        ok, value = reader.recv()
        process.join()
        if not ok:
            raise RuntimeError(f"the registry export failed:\n{value}")
        return value

    return result


def _write_apart(plan, output_dir, rows, hashes, writer) -> None:
    """Write the registry in the spawned process, and send the result to the build.

    Args:
        plan: The rows in the registry's order (``parquet_export.export_plan``).
        output_dir: The site root directory where ``data/`` files are written.
        rows: The row cache, or ``None``.
        hashes: The build's takedown hashes. A spawned process starts with none.
        writer: The pipe end that sends ``(True, path)`` or ``(False, traceback)``.
    """
    import traceback

    # labinacan has no public function that sets the hashes themselves.
    takedowns._active = hashes  # noqa: SLF001
    pii.find_spans.cache_clear()  # it holds matches found with the old hashes
    try:
        path = write_registry(plan, output_dir, rows=rows)
        pii.save_spans()  # the build cannot see the matches that this process found
        writer.send((True, path))
    except BaseException:  # noqa: BLE001  (the build raises it again)
        writer.send((False, traceback.format_exc()))
    finally:
        writer.close()
