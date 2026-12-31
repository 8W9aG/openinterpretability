"""``open-interpretability corpus``: build a scan corpus from a Hugging Face dataset."""

from __future__ import annotations

from pathlib import Path

import click
from click.core import ParameterSource

from openinterpretability.cli import cli
from openinterpretability.corpora.blends import BLEND_ALIASES, BLENDS, DEFAULT_DATASET
from openinterpretability.corpora.corpus import LAYOUTS, PRESETS


@cli.command()
@click.option(
    "--dataset",
    default=DEFAULT_DATASET,
    show_default=True,
    help=f"A blend of presets ({', '.join([*BLEND_ALIASES, *BLENDS])}; '{DEFAULT_DATASET}' is "
    f"the latest), a preset ({', '.join(PRESETS)}) or a Hugging Face dataset ID (then pass "
    "--files).",
)
@click.option(
    "--files",
    help="Glob of Parquet files within the dataset; comma-separate several to take an equal "
    "share of documents from each. Default: the preset's.",
)
@click.option(
    "--text-column",
    help="Column holding the text; comma-separate several to join them into one document. "
    "Default: the preset's, or 'text'.",
)
@click.option(
    "--revision",
    help="Dataset branch, tag or commit. Default: the preset's, or main; pinned on use.",
)
@click.option(
    "--layout",
    type=click.Choice(list(LAYOUTS)),
    help="Join rows into documents this way, e.g. one WikiText row per paragraph. Default: "
    "the preset's, or one document per row.",
)
@click.option("--docs", "documents", default=500, show_default=True, type=click.IntRange(1))
@click.option("--seed", default=0, show_default=True, type=int)
@click.option(
    "--max-chars",
    default=3000,
    show_default=True,
    type=click.IntRange(1),
    help="Cut each document to this many characters.",
)
@click.option(
    "--docs-per-row-group",
    type=click.IntRange(1),
    help="Documents taken from each Parquet row group read; lower spreads the sample wider. "
    "Default: the preset's, or 20.",
)
@click.option(
    "--first",
    is_flag=True,
    help="Take the dataset's first --docs documents in file order, cut but not stripped, "
    "instead of a seeded sample.",
)
@click.option(
    "--ascii",
    "ascii_",
    is_flag=True,
    help="Escape non-ASCII characters in the JSONL. With --first, rebuilds the registry's "
    "corpus from pile-10k (README).",
)
@click.option(
    "--lang-pattern",
    help="Regular expression whose group, matched in each --files glob, is the language its "
    "documents record as 'lang' (e.g. '^\\d+\\.(\\w+)/' for Wikipedia). Default: the preset's.",
)
@click.option(
    "--detect-lang",
    is_flag=True,
    help="Detect each document's language (fastText lid.176, downloaded once) and record "
    "it as 'lang' where the detector is sure, for datasets that don't say. The source "
    "sidecar records the detector. Replaces a preset's exact languages; not with --lang-pattern.",
)
@click.option(
    "--detect-code",
    is_flag=True,
    help="Detect each document's programming language (Magika) and record it as "
    "'code_language' where the detector is sure, for datasets that don't say (e.g. the "
    "Pile's GitHub files). Prose stays unlabelled. The source sidecar records the "
    "detector. Not with a preset that gives exact programming languages.",
)
@click.option(
    "--chat-template",
    metavar="MODEL",
    help="Write each conversation in --text-column (a list of role/content messages) with "
    "this model's chat template, pinned to its commit. Default: the preset's ("
    + ", ".join(f"{name}: {p.chat_template}" for name, p in PRESETS.items() if p.chat_template)
    + "), or none.",
)
@click.option(
    "--weekly",
    metavar="MODEL",
    help="Build or reuse the shared weekly corpus for MODEL (one per model per ISO week). "
    "Reuses an existing matching file or cache entry without re-sampling.",
)
@click.option(
    "--week",
    metavar="YYYY-Www",
    help="ISO week for --weekly (default: current UTC ISO week).",
)
@click.option(
    "--same-as",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Rebuild the corpus this record scanned, at its pinned dataset commits, and check "
    "its SHA-256. It sets the source, so only --out goes with it.",
)
@click.option(
    "--out", default=Path("corpus.jsonl"), show_default=True, type=click.Path(path_type=Path)
)
@click.pass_context
def corpus(
    ctx,
    dataset,
    files,
    text_column,
    revision,
    layout,
    documents,
    seed,
    max_chars,
    docs_per_row_group,
    first,
    ascii_,
    lang_pattern,
    detect_lang,
    detect_code,
    chat_template,
    weekly,
    week,
    same_as,
    out,
):
    """Sample a scan corpus from a Hugging Face dataset, without downloading all of it.

    Writes <out> (one {"text": ...} per line) and <name>.source.json next to it, which
    pins the dataset commit, files, seed and licence. `open-interpretability audit --corpus <out>`
    records that source in the submission's provenance.

    \f
    Args:
        ctx: Click context used to check which options the caller passed.
        dataset: Blend name, preset name, or Hugging Face dataset ID.
        files: Parquet file glob within ``dataset``, or ``None`` for preset defaults.
        text_column: Column holding text, or ``None`` for preset defaults.
        revision: Dataset branch, tag, or commit, or ``None`` for preset defaults.
        layout: Rule that joins rows into documents, or ``None`` for one per row.
        documents: Target number of documents to sample.
        seed: Random seed for sampling.
        max_chars: Maximum character count per document.
        docs_per_row_group: Documents taken from each Parquet row group, or ``None``.
        first: Take the first documents in file order instead of sampling.
        ascii_: Escape non-ASCII characters in the JSONL output.
        lang_pattern: Regex whose capture group labels document language from ``files``.
        detect_lang: Run fastText language detection on each document.
        detect_code: Run Magika programming-language detection on each document.
        chat_template: Model ID whose chat template formats message lists.
        weekly: Model ID for building or reusing a shared weekly corpus.
        week: ISO week ``YYYY-Www`` for ``weekly``, or ``None`` for the current UTC week.
        same_as: Submission record whose pinned corpus source to rebuild.
        out: Output JSONL file path.

    Raises:
        click.UsageError: ``week`` is set without ``weekly``.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--week", "2026-W50", "--out", "corpus.jsonl"]
        >>> CliRunner().invoke(corpus, args).output.splitlines()[-1]
        'Error: --week requires --weekly MODEL.'
    """
    if same_as:
        _same_as(ctx, same_as, out)
        return
    if week and not weekly:
        raise click.UsageError("--week requires --weekly MODEL.")
    per_dataset = {
        "--files": files, "--text-column": text_column, "--revision": revision,
        "--layout": layout, "--docs-per-row-group": docs_per_row_group, "--first": first,
        "--lang-pattern": lang_pattern, "--detect-lang": detect_lang,
        "--detect-code": detect_code, "--chat-template": chat_template,
    }  # fmt: skip
    if weekly:
        _weekly(ctx, weekly, week, dataset, per_dataset, out, documents, max_chars, ascii_)
        return
    if dataset in BLENDS or dataset in BLEND_ALIASES:
        _blend(dataset, per_dataset, out, documents, seed, max_chars, ascii_)
        return
    _single_dataset(
        dataset, out, files, text_column, revision, layout, documents, seed, max_chars,
        docs_per_row_group, first, ascii_, lang_pattern, detect_lang, detect_code, chat_template,
    )  # fmt: skip


def _single_dataset(
    dataset,
    out,
    files,
    text_column,
    revision,
    layout,
    documents,
    seed,
    max_chars,
    docs_per_row_group,
    first,
    ascii_,
    lang_pattern,
    detect_lang,
    detect_code,
    chat_template,
) -> None:
    """Sample one Hugging Face dataset or preset and report its source.

    Args:
        dataset: Preset name or Hugging Face dataset identifier.
        out: Output JSONL file path.
        files: Optional Parquet file glob override.
        text_column: Optional text column override.
        revision: Optional dataset revision override.
        layout: Optional document layout override.
        documents: Target number of documents to sample.
        seed: Sampling seed.
        max_chars: Character cap per document.
        docs_per_row_group: Optional row-group sample cap.
        first: Whether to take the first documents in file order.
        ascii_: Whether to ASCII-escape JSONL output.
        lang_pattern: Optional language regex override.
        detect_lang: Whether to run fastText language detection.
        detect_code: Whether to run Magika code-language detection.
        chat_template: Optional chat-template model override.
    """
    from openinterpretability.corpora.corpus import build_from_hub

    preset = PRESETS.get(dataset)
    _check_dataset(dataset, preset, files, lang_pattern, detect_lang, detect_code)
    # Resolve preset defaults once before delegating to Hugging Face Hub sampling.
    try:
        source = build_from_hub(
            preset.dataset if preset else dataset,
            out,
            files=files or preset.files,
            text_column=text_column or (preset.text_column if preset else "text"),
            revision=revision or (preset.revision if preset else None),
            layout=layout or (preset.layout if preset else None),
            documents=documents,
            seed=seed,
            max_chars=max_chars,
            docs_per_row_group=docs_per_row_group or (preset.docs_per_row_group if preset else 20),
            first=first,
            ascii=ascii_,
            lang_pattern=None if detect_lang else lang_pattern or (preset and preset.lang_pattern),
            detect_lang=detect_lang,
            code_language_column=preset.code_language_column if preset else None,
            detect_code=detect_code,
            chat_template=chat_template or (preset.chat_template if preset else None),
        )
    except ValueError as error:  # for example a model without a chat template
        raise click.ClickException(str(error)) from error
    _report(source, out, documents)


def _check_dataset(dataset, preset, files, lang_pattern, detect_lang, detect_code) -> None:
    """Raise ``click.UsageError`` when the options cannot sample ``dataset``.

    Args:
        dataset: Preset name or Hugging Face dataset ID.
        preset: Resolved preset configuration, or ``None``.
        files: Parquet file glob override, or ``None``.
        lang_pattern: Language regex override, or ``None``.
        detect_lang: Flag that runs fastText language detection.
        detect_code: Flag that runs Magika programming-language detection.
    """
    if detect_lang and lang_pattern:
        raise click.UsageError("--detect-lang and --lang-pattern both set the languages.")
    if detect_code and preset and preset.code_language_column:
        raise click.UsageError(f"{dataset!r} has exact programming languages: no --detect-code.")
    if preset is None and not files:
        raise click.UsageError(f"--files is required for {dataset!r}, which is not a preset.")


@cli.command("corpus-cache")
@click.option("--clear", is_flag=True, help="Delete everything cached.")
def corpus_cache(clear):
    """Show the size of (or clear) the cache of Parquet data that `corpus` reads.

    \b
    Location: $OPENINTERPRETABILITY_CORPUS_CACHE (\"off\" disables it), else
    $XDG_CACHE_HOME/openinterpretability/corpora or ~/.cache/openinterpretability/corpora.
    Size cap: $OPENINTERPRETABILITY_CORPUS_CACHE_GB (default 5). Least recently used entries go
    first.

    \f
    Args:
        clear: Delete every entry in the corpus cache.

    Examples:
        >>> from click.testing import CliRunner
        >>> env = {"OPENINTERPRETABILITY_CORPUS_CACHE": "off"}
        >>> CliRunner().invoke(corpus_cache, env=env).output.strip()
        'The corpus cache is off ($OPENINTERPRETABILITY_CORPUS_CACHE).'
    """
    from openinterpretability.corpora.corpus_cache import ParquetCache

    cache = ParquetCache.default()
    if cache is None:
        click.echo("The corpus cache is off ($OPENINTERPRETABILITY_CORPUS_CACHE).")
        return
    if clear:
        click.echo(f"Deleted {cache.clear()} entries from {cache.root}")
        return
    click.echo(
        f"{cache.root}: {len(cache.entries())} entries, "
        f"{cache.size() / 1e9:.2f} of {cache.max_bytes / 1e9:.0f} GB"
    )


def _same_as(ctx, record: Path, out: Path) -> None:
    """Rebuild the pinned corpus from ``record`` and write it to ``out``.

    Args:
        ctx: Click context used to check for conflicting options.
        record: Submission record naming the pinned corpus source.
        out: Output JSONL file path.
    """
    from openinterpretability.cli.auditing.cli_review import load_submission
    from openinterpretability.corpora.corpus_rebuild import rebuild, scanned_source

    given = [
        name
        for name in ctx.params
        if name not in ("same_as", "out")
        and ctx.get_parameter_source(name) != ParameterSource.DEFAULT
    ]
    if given:
        raise click.UsageError(f"--same-as sets the source, so not with: {', '.join(given)}.")
    try:
        source = rebuild(scanned_source(load_submission(record)), out)
    except ValueError as error:
        raise click.ClickException(f"{record}: {error}") from error
    _report(source, out, source.documents)


def _weekly(
    ctx,
    model: str,
    week: str | None,
    dataset: str,
    per_dataset: dict,
    out: Path,
    documents: int,
    max_chars: int,
    ascii_: bool,
) -> None:
    """Build or reuse ``model``'s shared weekly blend corpus.

    Args:
        ctx: Active Click context for checking explicit ``--seed``.
        model: Hugging Face model identifier.
        week: Optional ISO week override ``YYYY-Www``.
        dataset: Blend name or alias.
        per_dataset: Mapping of per-preset CLI flags to values.
        out: Target corpus JSONL path.
        documents: Target number of documents to sample.
        max_chars: Character cap per document.
        ascii_: Whether to ASCII-escape JSONL output.
    """
    from openinterpretability.corpora.weekly_corpus import ensure_weekly_corpus

    if dataset not in BLENDS and dataset not in BLEND_ALIASES:
        raise click.UsageError(f"--weekly requires a blend dataset, got {dataset!r}.")
    if ctx.get_parameter_source("seed") != ParameterSource.DEFAULT:
        raise click.UsageError("--weekly sets the seed from MODEL and week, so not with --seed.")
    if given := [name for name, value in per_dataset.items() if value]:
        raise click.UsageError(
            f"{', '.join(given)}: set per preset, so not with --weekly {dataset!r}."
        )
    # Reuse the cached weekly corpus when present; otherwise build and report components.
    try:
        source, reused = ensure_weekly_corpus(
            model,
            out,
            week=week,
            dataset=dataset,
            documents=documents,
            max_chars=max_chars,
            ascii=ascii_,
        )
    except ValueError as error:
        raise click.UsageError(str(error)) from error
    if reused:
        click.echo(f"Reused weekly corpus {out}: {source}")
        return
    _report(source, out, documents)
    for part in source.components or []:
        click.echo(f"  {part.documents} from {part}")


def _blend(dataset, per_dataset: dict, out: Path, documents, seed, max_chars, ascii_) -> None:
    """Build a blended corpus across multiple presets and report its source.

    Args:
        dataset: Blend name or alias.
        per_dataset: Mapping of per-preset CLI flags to values.
        out: Output JSONL file path.
        documents: Target number of documents to sample.
        seed: Random seed for sampling.
        max_chars: Maximum character count per document.
        ascii_: Escape non-ASCII characters in the JSONL output.
    """
    from openinterpretability.corpora.blends import build_blend

    if given := [name for name, value in per_dataset.items() if value]:
        raise click.UsageError(
            f"{', '.join(given)}: set per preset, so not with the blend {dataset!r}."
        )
    source = build_blend(
        dataset, out, documents=documents, seed=seed, max_chars=max_chars, ascii=ascii_
    )
    _report(source, out, documents)
    for part in source.components:
        click.echo(f"  {part.documents} from {part}")


def _report(source, out: Path, documents: int) -> None:
    """Print the written corpus summary, detectors, and licence details.

    Args:
        source: Source metadata from building the corpus.
        out: Output JSONL file path.
        documents: Target number of documents requested.
    """
    click.echo(f"Wrote {source.documents} documents to {out}: {source}")
    if source.lang_detector:
        click.echo(f"Languages detected by {source.lang_detector}", err=True)
    if source.code_detector:
        click.echo(f"Programming languages detected by {source.code_detector}", err=True)
    if source.documents < documents:
        click.echo(f"warning: only {source.documents} of {documents} documents found", err=True)
    click.echo(f"Licence: {source.license or 'not stated on the dataset card'}")
