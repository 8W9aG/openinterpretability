"""``open-interpretability wiring-backfill``: wiring for archived records that predate it.

See :mod:`openinterpretability.checking.wiring_backfill`.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.checking.wiring_backfill import DEFAULT_PATH
from openinterpretability.cli import _load_runner, cli, wiki_dir_option


@cli.command("wiring-backfill")
@wiki_dir_option()
@click.option(
    "--out",
    default=DEFAULT_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="JSONL of wiring rows; rows already in it are skipped, so a run can resume.",
)
@click.option("--limit", type=int, help="Wire at most this many records.")
@click.option(
    "--device",
    default="auto",
    show_default=True,
    help="cpu, cuda, mps or auto. Each record's own model revision and dtype are used.",
)
def wiring_backfill(wiki_dir, out, limit, device):
    """Record the wiring of every archived experiment that has none, in --out.

    Records are write-once and often signed, so they are left alone.
    `open-interpretability build` shows a row's wiring for its record, marked as backfilled.

    \f
    Args:
        wiki_dir: The registry root holding archived audit records.
        out: Destination JSONL path for backfilled wiring rows.
        limit: Maximum number of records to backfill, or ``None`` for all.
        device: Compute device (``cpu``, ``cuda``, ``mps``, or ``auto``).

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> args = ["--wiki-dir", str(tmp), "--out", str(tmp / "wiring.jsonl")]
        >>> CliRunner().invoke(wiring_backfill, args).output.startswith("Wired 0 experiments")
        True
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.checking.wiring_backfill import backfill, sort_rows
    from openinterpretability.harness.units import attn_implementation

    def load(record):
        """Load the model runner for ``record`` with its recorded dtype and revision.

        Args:
            record: Archived audit record to load the model for.
        """
        sub = record.submission
        prov = sub.provenance
        dtype = (prov.dtype if prov else None) or "float32"
        revision = prov.model_revision if prov else None
        return _load_runner(
            sub.identifier.model_name, device, dtype, revision, attn_implementation(sub.identifier)
        )

    wrote = backfill(load_archive(wiki_dir), load, out, limit=limit, echo=click.echo)
    if out.exists():
        # Sort rows after backfill so repeated runs do not churn the diff.
        sort_rows(out)
    click.echo(f"Wired {wrote} experiments → {out}")
