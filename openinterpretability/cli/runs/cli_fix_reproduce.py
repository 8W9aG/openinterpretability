"""``open-interpretability fix reproducible``: a fix record's reproduction block (#13621)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, wiki_dir_option, with_model_options
from openinterpretability.cli.runs.cli_fix import fix_group


@fix_group.command(name="reproducible")
@click.argument("record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--wordings", default=Path("docs/analyses/copy-family-wordings.jsonl"),
              show_default=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The wordings file of the plan, by its path in the repository.")  # fmt: skip
@click.option("--corpus", default=None, type=click.Path(path_type=Path),
              help="The token-KL corpus. CI must have it or build it again from its "
              "source sidecar. Default: explain's.")  # fmt: skip
@wiki_dir_option()
@with_model_options
def reproducible_command(record: Path, wordings: Path, corpus: Path | None, wiki_dir: Path,
                         device: str, dtype: str) -> None:  # fmt: skip
    """Write a new version of the fix RECORD, with its reproduction block (#13621).

    It measures the chosen patch alone (``fix.reproduction``). The measures are its right
    answers on the unseen failures and its token KL on the corpus. They also include the
    keep test of a seeded sample of the VERIFIED poles, and of every flipped pole.
    ``reproduce`` measures the same again and compares. Use ``--dtype float32``, as
    ``reproduce`` does.

    Args:
        record: The fix record's file.
        wordings: ``--wordings``.
        corpus: ``--corpus``, or None for explain's.
        wiki_dir: The registry that holds the patch and the VERIFIED poles, and to write to.
        device: Torch device for the model.
        dtype: Torch dtype name for the model's weights.

    Raises:
        click.ClickException: The record has no sealed patch, or an input has changed.
    """
    from openinterpretability.cli.runs.cli_explain import _default_corpus
    from openinterpretability.core.records.fix_records import FixRecord
    from openinterpretability.fix.reproduction import add_reproduction
    from openinterpretability.scans.evidence import read_corpus

    fix = FixRecord.model_validate_json(record.read_text(encoding="utf-8"))
    texts, _, sha, source = read_corpus(corpus or _default_corpus())
    runner = _load_runner(fix.problem.model_name, device, dtype)
    try:
        path = add_reproduction(record, runner, wiki_dir, wordings, (texts, sha, source))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix record: {path}")
