"""The inputs of ``open-interpretability audit``: its earlier records, corpus and dictionary."""

from __future__ import annotations

from pathlib import Path

import click

REGISTRY_CORPUS = Path("corpus.jsonl")


def load_superseded(path: Path):
    """The archived, reviewed record that ``audit --supersedes`` names.

    Args:
        path: JSON file of the archived audit record to supersede.

    Returns:
        The ``AuditRecord``, which has a verdict.

    Raises:
        click.BadParameter: The file is not an audit record, or has no verdict.

    Examples:
        >>> path = getfixture("tmp_path") / "record.json"
        >>> _ = path.write_text("{}")
        >>> load_superseded(path)
        Traceback (most recent call last):
        click.exceptions.BadParameter: not an audit record: ...
    """
    from openinterpretability.core.schemas import AuditRecord

    try:
        record = AuditRecord.model_validate_json(path.read_text())
    except ValueError as exc:
        raise click.BadParameter(f"not an audit record: {exc}", param_hint="--supersedes") from exc
    if record.verdict is None:
        raise click.BadParameter("that record has no verdict yet", param_hint="--supersedes")
    return record


def with_costs(provenance, *parts):
    """Return ``provenance`` with ``parts`` merged into its costs, or ``None`` if unset.

    Args:
        provenance: Provenance object to update, or ``None``.
        *parts: Cost records to merge into ``provenance.costs``.

    Returns:
        The updated provenance, or ``None``.

    Examples:
        >>> with_costs(None) is None
        True
    """
    from openinterpretability.core.costs import merge

    if provenance is None:
        return None
    return provenance.model_copy(update={"costs": merge(provenance.costs, *parts)})


def load_sister(path: Path, unit):
    """The record ``audit --sister-of`` names, checked against the audited ``unit``.

    Args:
        path: Archived record path passed to ``--sister-of``.
        unit: Identifier of the unit currently being audited.

    Returns:
        The sister's record.

    Raises:
        click.BadParameter: The record can't be the sister of ``unit``.

    Examples:
        >>> path = getfixture("tmp_path") / "record.json"
        >>> _ = path.write_text("{}")
        >>> load_sister(path, None)
        Traceback (most recent call last):
        click.exceptions.BadParameter: ...
    """
    from openinterpretability.crossmodel.sisters import load_sister_source

    try:
        return load_sister_source(path, unit)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--sister-of") from exc


def check_dictionary(dictionary, model_name, window_tokens) -> str:
    """The model ``--dictionary`` is for, after checking it fits the scan's windows.

    Args:
        dictionary: Name of the sparse dictionary from ``--dictionary``.
        model_name: Model name from ``--model``, or ``None`` to infer from the dictionary.
        window_tokens: Window length from ``--window-tokens``, checked against context limit.

    Returns:
        The model's name.

    Raises:
        click.UsageError: No dictionary is given, or it doesn't fit the model or the windows.
        click.BadParameter: ``dictionary`` is not a known dictionary.

    Examples:
        >>> check_dictionary(None, None, None)
        Traceback (most recent call last):
        click.exceptions.UsageError: --unit feature needs --dictionary.
    """
    from openinterpretability.harness.dictionaries import dictionary_spec

    if dictionary is None:
        raise click.UsageError("--unit feature needs --dictionary.")
    try:
        spec = dictionary_spec(dictionary)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--dictionary") from exc
    if model_name not in (None, spec.model_name):
        raise click.UsageError(f"{dictionary} is a dictionary for {spec.model_name}.")
    limit = spec.context_tokens
    if limit and (window_tokens is None or window_tokens > limit):
        raise click.UsageError(
            f"{dictionary} only fits contexts of up to {limit} tokens; "
            f"scan with --window-tokens {limit}."
        )
    return spec.model_name


def scan_corpus(corpus: Path | None) -> Path:
    """Return the corpus to scan: ``--corpus``, else the registry's ``corpus.jsonl``.

    Never the built-in sample, whose ~552 tokens make a scan that says little.

    Args:
        corpus: Corpus path from ``--corpus``, or ``None`` to use ``corpus.jsonl``.

    Returns:
        The corpus's path.

    Raises:
        click.UsageError: No corpus is given, and the registry's is not here.

    Examples:
        >>> scan_corpus(Path("my-corpus.jsonl")).name
        'my-corpus.jsonl'
    """
    if corpus is not None:
        return corpus
    if REGISTRY_CORPUS.exists():
        click.echo(f"Scanning {REGISTRY_CORPUS} (no --corpus given).", err=True)
        return REGISTRY_CORPUS
    raise click.UsageError(
        f"No --corpus given and no {REGISTRY_CORPUS} here. Build the registry's scan corpus "
        "with `open-interpretability corpus` (see the README), copy it in, or pass --corpus."
    )
