"""``open-interpretability sisters``: VERIFIED neuron poles matched to other models' poles.

See :mod:`openinterpretability.crossmodel.sisters`.
"""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import _load_runner, cli, wiki_dir_option
from openinterpretability.crossmodel.head_sisters import DEFAULT_PATH as HEAD_PATH
from openinterpretability.crossmodel.head_sisters import NULL_SHIFTS
from openinterpretability.crossmodel.sisters import DEFAULT_PATH
from openinterpretability.crossmodel.superposition_sisters import DEFAULT_PATH as SUPERPOSITION_PATH


def _load(name: str, revision: str | None, device: str):
    """Load a model in float32 on ``device``, choosing the device again for ``auto`` (#7857).

    A sister run loads each model once per stage, for hours. If the GPU was busy when the
    run began, a later load takes it once it is free (``harness.devices.replan``).

    Args:
        name: The model.
        revision: Its revision, or None for the latest.
        device: ``--device``.

    Returns:
        The loaded runner.
    """
    if device == "auto":
        from openinterpretability.harness import devices

        devices.replan()
    return _load_runner(name, device, "float32", revision)


def _todo(wiki_dir: Path, model_name: str | None, others: tuple[str, ...]) -> list:
    """The ``(model, other)`` pairs that ``--model`` and ``--other`` choose.

    Args:
        wiki_dir: The registry, whose project file names the configured models.
        model_name: Only this model's units, or None for every configured model.
        others: Only these other models, or none for the default pairs.

    Returns:
        The pairs, sorted.

    Raises:
        click.UsageError: No pair is left.
    """
    from openinterpretability.crossmodel.sisters import pairs
    from openinterpretability.planning.planner import configured_models

    todo = pairs(configured_models(wiki_dir.parent / "pyproject.toml"))
    if model_name:
        todo = [p for p in todo if p[0] == model_name] or pairs([model_name])
    if others:
        firsts = {a for a, _ in todo} or ({model_name} if model_name else set())
        todo = [(a, b) for a in firsts for b in others if a != b]
    if not todo:
        raise click.UsageError("no model pairs to match; pass --model and --other")
    return todo


@cli.command("sisters")
@wiki_dir_option()
@click.option(
    "--model",
    "model_name",
    default=None,
    help="Match only this model's VERIFIED poles. Default: every configured model "
    "([tool.openinterpretability] models in pyproject.toml).",
)
@click.option(
    "--other",
    "others",
    multiple=True,
    help="Search only this model (repeatable). Default: every other configured model, "
    "and the model's larger siblings (openinterpretability.crossmodel.sisters.SIBLINGS).",
)
@click.option(
    "--corpus",
    default=Path("corpus.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Texts both models read; each document is one forward pass.",
)
@click.option(
    "--out",
    "path",
    default=DEFAULT_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="JSONL of sister rows, one per pole and other model.",
)
@click.option("-k", "k", default=5, show_default=True, type=click.IntRange(1),
              help="Poles kept per pole and model.")  # fmt: skip
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
def sisters_command(wiki_dir, model_name, others, corpus, path, k, device):
    """Find each VERIFIED pole's best-correlated poles in other models.

    Both models read --corpus. They are compared where both have read the same text
    (token ends they share), so they may tokenize differently. Every pole of every layer
    of the other model is correlated with each VERIFIED pole. Then each match is
    correlated with every pole of the first model, so a row says whether the match is
    mutual. The rows of a pair go to --out when the search of that pair is complete, so
    a run that stops keeps them. Poles already in --out for that model are skipped, so a
    run can resume.

    \f
    Args:
        wiki_dir: The registry root holding archived audit records.
        model_name: Match only this model's VERIFIED poles, or ``None`` for all models.
        others: Target model names to search, or empty for the default pairs.
        corpus: JSONL corpus file that both models read.
        path: Destination JSONL file for matched sister rows.
        k: Number of top-correlated poles to keep per pole and model.
        device: Compute device (``cpu``, ``cuda``, ``mps``, or ``auto``).

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> corpus = tmp / "corpus.jsonl"
        >>> _ = corpus.write_text('{"text": "a"}\\n')
        >>> args = ["--model", "lone/model", "--corpus", str(corpus), "--wiki-dir", str(tmp)]
        >>> CliRunner().invoke(sisters_command, args).output.splitlines()[-1]
        'Error: no model pairs to match; pass --model and --other'
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.crossmodel.sisters import sisters, sort_rows
    from openinterpretability.scans.evidence import read_corpus

    todo = _todo(wiki_dir, model_name, others)
    texts, corpus_name, corpus_sha, _ = read_corpus(corpus)
    from openinterpretability.core.errata import load_errata

    def load(name, revision):  # not cached: each stage frees its model before the next
        """Load ``name`` at ``revision``, in float32 on --device.

        Args:
            name: The model.
            revision: Its revision, or None for the latest.
        """
        return _load(name, revision, device)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    try:
        wrote = sisters(
            load_archive(wiki_dir), load, path, texts, todo, corpus=corpus_name,
            corpus_sha256=corpus_sha, errata=load_errata(wiki_dir), k=k, echo=click.echo,
        )  # fmt: skip
    finally:  # a run that stops keeps the rows of its complete pairs, in order (#13732)
        sort_rows(path)
    for (source, other), n in wrote.items():
        click.echo(f"Matched {n} poles of {source} against {other} → {path}")


def _reader(name: str, revision: str | None):
    """A model's tokenizer and config, which ``harness.sisters.tokenize`` reads.

    Args:
        name: The model.
        revision: Its revision, or None for the latest.

    Returns:
        An object with ``tokenizer`` and ``model.config``, but no weights.
    """
    from types import SimpleNamespace

    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(name, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    return SimpleNamespace(tokenizer=tokenizer, model=SimpleNamespace(config=config))


@cli.command("head-sisters")
@wiki_dir_option()
@click.option(
    "--model",
    "model_name",
    default=None,
    help="Match only this model's VERIFIED heads. Default: every configured model.",
)
@click.option(
    "--other",
    "others",
    multiple=True,
    help="Search only this model (repeatable). Default: as for `sisters`.",
)
@click.option(
    "--corpus",
    default=Path("corpus.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Texts both models read; each document is one forward pass.",
)
@click.option(
    "--out",
    "path",
    default=HEAD_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="JSONL of head sister rows, one per head and other model.",
)
@click.option(
    "-k",
    "k",
    default=5,
    show_default=True,
    type=click.IntRange(1),
    help="Heads kept per head and model.",
)
@click.option(
    "--shifts",
    default=NULL_SHIFTS,
    show_default=True,
    type=click.IntRange(1),
    help="Shifts per pair for the null of the mutual test.",
)
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
def head_sisters_command(wiki_dir, model_name, others, corpus, path, k, shifts, device):
    """Find each VERIFIED head's best-correlated heads in other models (#4438).

    A head's series is its strength, `|W_O (z - mean)|`, at the token ends that both
    models' tokenizations share. Each match is correlated back with every head of the
    first model, and a rotation of the match's layer gives a reference. Heads already in
    --out for that model are skipped, so a run can resume. The null of the mutual test
    shifts the other model's rows inside each text, --shifts times (#7745). A row in --out
    without a null gets one.

    \f
    Args:
        wiki_dir: The registry.
        model_name: --model.
        others: --other.
        corpus: --corpus.
        path: --out.
        k: -k.
        shifts: --shifts.
        device: --device.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> corpus = tmp / "corpus.jsonl"
        >>> _ = corpus.write_text('{"text": "a"}\\n')
        >>> args = ["--model", "lone/model", "--corpus", str(corpus), "--wiki-dir", str(tmp)]
        >>> CliRunner().invoke(head_sisters_command, args).output.splitlines()[-1]
        'Error: no model pairs to match; pass --model and --other'
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.core.errata import load_errata
    from openinterpretability.crossmodel.head_sister_null import pair_null
    from openinterpretability.crossmodel.head_sisters import head_sisters, load_rows
    from openinterpretability.scans.evidence import read_corpus

    todo = _todo(wiki_dir, model_name, others)
    texts, corpus_name, corpus_sha, _ = read_corpus(corpus)

    def load(name, revision):
        """Load ``name`` at ``revision``, in float32 on --device.

        Args:
            name: The model.
            revision: Its revision, or None for the latest.
        """
        return _load(name, revision, device)

    wrote = head_sisters(
        load_archive(wiki_dir), load, _reader, path, texts, todo, corpus=corpus_name,
        corpus_sha256=corpus_sha, errata=load_errata(wiki_dir), k=k, shifts=shifts,
        echo=click.echo,
    )  # fmt: skip
    for (source, other), n in wrote.items():
        click.echo(f"Matched {n} heads of {source} against {other} → {path}")
    if path.exists():  # sorted, so reruns that append don't churn the diff
        rows = sorted(load_rows(path), key=lambda r: (r.slug, r.other))
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
        for pair in pair_null(rows):
            click.echo(
                f"{pair.source} → {pair.other}: {pair.mutual} of {pair.heads} heads mutual, "
                f"{pair.sisters} sisters; null {pair.expected}, p = {pair.p}"
            )


@cli.command("superposition-sisters")
@wiki_dir_option()
@click.option(
    "--model",
    "model_name",
    default=None,
    help="Match only this model's superpositions. Default: every configured model.",
)
@click.option(
    "--other",
    "others",
    multiple=True,
    help="Search only this model (repeatable). Default: as for `sisters`.",
)
@click.option(
    "--corpus",
    default=Path("corpus.jsonl"),
    show_default=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Texts both models read; each document is one forward pass.",
)
@click.option(
    "--out",
    "path",
    default=SUPERPOSITION_PATH,
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="JSONL of superposition sister rows, one per superposition and other model.",
)
@click.option("-k", "k", default=5, show_default=True, type=click.IntRange(1),
              help="Poles kept per superposition and model.")  # fmt: skip
@click.option("--device", default="auto", show_default=True, help="cpu, cuda, mps or auto.")
def superposition_sisters_command(wiki_dir, model_name, others, corpus, path, k, device):
    """Find each studied superposition's best-correlated poles in other models (#4439).

    A superposition's series is `max(0, w · a)` at the token ends that both models'
    tokenizations share. Each match is correlated back with every pole of the first model,
    and a rotation of the match's layer gives a reference. Superpositions already in --out
    for that model are skipped, so a run can resume.

    \f
    Args:
        wiki_dir: The registry.
        model_name: --model.
        others: --other.
        corpus: --corpus.
        path: --out.
        k: -k.
        device: --device.

    Examples:
        >>> from click.testing import CliRunner
        >>> tmp = getfixture("tmp_path")
        >>> corpus = tmp / "corpus.jsonl"
        >>> _ = corpus.write_text('{"text": "a"}\\n')
        >>> args = ["--model", "lone/model", "--corpus", str(corpus), "--wiki-dir", str(tmp)]
        >>> CliRunner().invoke(superposition_sisters_command, args).output.splitlines()[-1]
        'Error: no model pairs to match; pass --model and --other'
    """
    from openinterpretability.builder.archive.wiki import load_archive
    from openinterpretability.core.errata import load_errata
    from openinterpretability.crossmodel.superposition_sisters import (
        load_rows,
        superposition_sisters,
    )
    from openinterpretability.scans.evidence import read_corpus

    todo = _todo(wiki_dir, model_name, others)
    texts, corpus_name, corpus_sha, _ = read_corpus(corpus)

    def load(name, revision):
        """Load ``name`` at ``revision``, in float32 on --device.

        Args:
            name: The model.
            revision: Its revision, or None for the latest.
        """
        return _load(name, revision, device)

    wrote = superposition_sisters(
        load_archive(wiki_dir), load, path, texts, todo, corpus=corpus_name,
        corpus_sha256=corpus_sha, errata=load_errata(wiki_dir), k=k, echo=click.echo,
    )  # fmt: skip
    for (source, other), n in wrote.items():
        click.echo(f"Matched {n} superpositions of {source} against {other} → {path}")
    if path.exists():  # sorted, so reruns that append don't churn the diff
        rows = sorted(load_rows(path), key=lambda r: (r.slug, r.other))
        path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
