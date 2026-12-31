"""Private sampling, chat formatting, labelling, and licence helpers for :mod:`.corpus`."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextvars import ContextVar
from functools import partial

from openinterpretability.corpora.corpus_presets import (
    FINEWEB2_LANGUAGES,
    PARQUET_REVISION,
    PRESETS,
    UNSTATED_LICENSES,
)

# Only rebuilds verify the final bytes, including all parts of a blend.
VERIFYING_REBUILD = ContextVar("VERIFYING_REBUILD", default=False)
CONVERTED = frozenset(p.dataset for p in PRESETS.values() if p.revision == PARQUET_REVISION)


def _dataset_info(api, dataset: str, revision: str | None):
    """Retry a lost conversion pin once when the caller checks the corpus hash.

    Args:
        api: Hub client that resolves the dataset commit.
        dataset: Dataset repository name.
        revision: Requested commit or branch, or None for the default branch.

    Returns:
        Dataset metadata with the resolved commit.
    """
    from huggingface_hub.errors import RevisionNotFoundError

    try:
        return api.dataset_info(dataset, revision=revision)
    except RevisionNotFoundError:
        if (
            not VERIFYING_REBUILD.get()
            or dataset not in CONVERTED
            or revision in (None, PARQUET_REVISION)
        ):
            raise
        return api.dataset_info(dataset, revision=PARQUET_REVISION)


def _read_groups(
    fs, groups, text_column: str, label_column: str | None = None, chat=None
) -> Iterator[tuple[list, list | None]]:
    """Yield each row group's texts and, if there is a ``label_column``, that column.

    Comma-separated ``text_column`` names join into one text per row, with a blank line
    between them. A null value adds nothing, so a row with only nulls gives an empty text.
    With ``chat``, ``text_column`` is one column of conversations, and ``chat`` writes each
    as its row's text. An empty conversation gives an empty text.

    Args:
        fs: Filesystem that reads the Parquet row groups.
        groups: Sequence of ``(path, row_group_index)`` pairs to read.
        text_column: Column name, or comma-separated column names, holding document text.
        label_column: Optional label column name to yield alongside the texts.
        chat: Optional chat formatter callable that turns one conversation row into text.
    """
    from openinterpretability.corpora import corpus

    text_columns = text_column.split(",")
    if chat and len(text_columns) > 1:
        raise ValueError("a chat template writes one column of conversations")
    columns = [*text_columns, label_column] if label_column else text_columns
    for path, i in groups:
        table = corpus.read_row_group(fs, path, i, columns)
        parts = [table.column(name).to_pylist() for name in text_columns]
        texts = (
            [chat(row) if row else "" for row in parts[0]]
            if chat
            else [
                "\n\n".join(filter(None, (p[idx] for p in parts))) for idx in range(len(parts[0]))
            ]
        )
        yield texts, table.column(label_column).to_pylist() if label_column else None


def _sample_hub(
    dataset: str,
    *,
    files: str,
    text_column: str,
    revision: str | None,
    documents: int,
    seed: int,
    max_chars: int,
    docs_per_row_group: int,
    layout: str | None,
    first: bool = False,
    lang_pattern: str | None = None,
    detect_lang: bool = False,
    code_language_column: str | None = None,
    detect_code: bool = False,
    chat_template: str | None = None,
    chat_template_revision: str | None = None,
) -> tuple[list[str], dict | None, dict]:
    """Return the documents that :func:`build_from_hub` samples, and their labels.

    Also returns the fields of their :class:`CorpusSource`, except those of the written file.

    Args:
        dataset: Hugging Face dataset repository ID.
        files: Comma-separated glob patterns for Parquet files in ``dataset``.
        text_column: Column name, or comma-separated column names, holding document text.
        revision: Optional Hugging Face dataset revision. Defaults to the latest commit.
        documents: Maximum number of non-empty documents to sample.
        seed: Random seed for sampling when ``first`` is False.
        max_chars: Maximum character length of each document.
        docs_per_row_group: Target number of documents to take from each row group.
        layout: Optional layout name in :data:`LAYOUTS` that joins row-group rows into documents.
        first: When True, take the first documents in sorted file order instead of sampling.
        lang_pattern: Optional regex whose first capture group reads ``lang`` from the file glob.
        detect_lang: When True, detect ``lang`` labels with
            :mod:`openinterpretability.corpora.langid`.
        code_language_column: Optional column name whose values populate ``code_language`` labels.
        detect_code: When True, detect ``code_language`` with
            :mod:`openinterpretability.corpora.codeid`.
        chat_template: Optional model ID whose chat template formats conversation rows.
        chat_template_revision: Optional revision of ``chat_template``. Defaults to latest commit.
    """
    from huggingface_hub import HfApi, HfFileSystem

    from openinterpretability.corpora import corpus

    _check_options(layout, lang_pattern, detect_lang, code_language_column, detect_code)
    chat, chat_template_revision = corpus._chat(chat_template, chat_template_revision, layout)
    api = HfApi()
    info = _dataset_info(api, dataset, revision)
    license_ = corpus._license(api, dataset, info, revision)
    fs = HfFileSystem()
    code_languages: list[str | None] = []
    column = {"label_column": code_language_column, "labels": code_languages, "chat": chat}
    read = {"text_column": text_column, "max_chars": max_chars, "layout": layout, **column}
    sampled = {"seed": seed, "docs_per_row_group": docs_per_row_group}
    reader = corpus.first_documents if first else partial(corpus.sample_documents, **sampled)
    take = partial(reader, fs, **read)
    texts, globs = _read_globs(fs, f"{dataset}@{info.sha}", files, documents, take)
    labels, detector = _document_labels(texts, globs, lang_pattern, detect_lang)
    code_detector = _code_labels(labels, texts, code_language_column, code_languages, detect_code)
    source = dict(
        dataset=dataset,
        revision=info.sha,
        files=files,
        text_column=text_column,
        seed=seed,
        max_chars=max_chars,
        docs_per_row_group=docs_per_row_group,
        layout=layout,
        first=first,
        lang_pattern=lang_pattern,
        lang_detector=detector,
        code_language_column=code_language_column,
        code_detector=code_detector,
        chat_template=chat_template,
        chat_template_revision=chat_template_revision,
        license=", ".join(license_) if isinstance(license_, list) else license_,
    )
    return texts, labels or None, source


def _check_options(layout, lang_pattern, detect_lang, code_language_column, detect_code):
    """Raise ``ValueError`` for labelling options of :func:`_sample_hub` that can't go together.

    Args:
        layout: Optional layout name in :data:`LAYOUTS`.
        lang_pattern: Optional regex that reads ``lang`` from file globs.
        detect_lang: When True, detect document languages automatically.
        code_language_column: Optional dataset column holding programming language labels.
        detect_code: When True, detect programming languages automatically.
    """
    if lang_pattern and detect_lang:
        raise ValueError("a corpus's languages come from lang_pattern or detect_lang, not both")
    if code_language_column and detect_code:
        raise ValueError(
            "a corpus's programming languages come from code_language_column or detect_code, "
            "not both"
        )
    if code_language_column and layout:
        raise ValueError("a layout joins rows, so a column can't label its documents")


def _chat(chat_template: str | None, revision: str | None, layout: str | None):
    """Return the chat formatter of ``chat_template`` and its pinned revision, or ``None``s.

    Raises ``ValueError`` with a ``layout``, which joins rows of text, not conversations.

    Args:
        chat_template: Optional model ID whose chat template formats conversations.
        revision: Optional model revision for ``chat_template``.
        layout: Optional layout name, forbidden alongside ``chat_template``.
    """
    from openinterpretability.corpora import corpus

    if not chat_template:
        return None, None
    if layout:
        raise ValueError("a layout joins rows of text, not conversations")
    return corpus.chat_formatter(chat_template, revision)


def _document_labels(
    texts: list[str], globs: list[str], lang_pattern: str | None, detect_lang: bool
) -> tuple[dict, str | None]:
    """Return the ``lang`` labels, if the corpus has them, and the detector that gave them.

    Args:
        texts: Sampled document strings.
        globs: Matching glob string for each sampled document.
        lang_pattern: Optional regex that reads ``lang`` from each glob string.
        detect_lang: When True, detect languages with :mod:`openinterpretability.corpora.langid`.
    """
    if detect_lang:
        from openinterpretability.corpora import langid

        return {"lang": langid.detect(texts)}, langid.DETECTOR
    return ({"lang": [_glob_lang(lang_pattern, g) for g in globs]} if lang_pattern else {}), None


def _code_labels(
    labels: dict, texts: list[str], column: str | None, exact: list, detect_code: bool
) -> str | None:
    """Add each document's programming language to ``labels``, if the corpus has them.

    With a dataset ``column``, ``exact`` holds its values. With ``detect_code``,
    :mod:`openinterpretability.corpora.codeid` detects the languages. Returns the detector, or
    ``None``.

    Args:
        labels: Label dictionary updated in place with ``code_language``.
        texts: Sampled document strings.
        column: Optional dataset column name holding programming language labels.
        exact: Per-document values read from ``column``.
        detect_code: When True, detect code languages with
            :mod:`openinterpretability.corpora.codeid`.
    """
    if column:
        labels["code_language"] = exact
    elif detect_code:
        from openinterpretability.corpora import codeid

        labels["code_language"] = codeid.detect(texts)
        return codeid.detector()
    return None


def _read_globs(fs, repo: str, files: str, documents: int, take):
    """Return the documents that ``take(paths, documents=n)`` reads from ``files``' globs.

    Also returns the glob that each came from. Several globs (for example, one per
    language) give an equal share each, and the first globs take the extras.

    Args:
        fs: Filesystem that lists and reads files in ``repo``.
        repo: Dataset identifier formatted as ``"<dataset>@<sha>"``.
        files: Comma-separated glob patterns within the dataset.
        documents: Total target number of documents across all globs.
        take: Callable ``(paths, documents=share) -> list[str]`` that samples documents.
    """
    texts, origins = [], []
    globs = files.split(",")
    for i, glob in enumerate(globs):
        paths = fs.glob(f"datasets/{repo}/{glob}")
        if not paths:
            raise FileNotFoundError(f"no files match {glob!r} in {repo}")
        share = documents // len(globs) + (i < documents % len(globs))
        texts += take(paths, documents=share)
        origins += [glob] * (len(texts) - len(origins))
    return texts, origins


def _glob_lang(pattern: str | None, glob: str) -> str | None:
    """Return the language name that ``pattern`` extracts from ``glob``, or ``None``.

    Args:
        pattern: Regex whose first capture group matches a language code, or ``None``.
        glob: File glob string to search.
    """
    match = re.search(pattern, glob) if pattern else None
    if pattern and match is None:
        raise ValueError(f"{glob!r} names no language under the pattern {pattern!r}")
    if match is None:
        return None
    return FINEWEB2_LANGUAGES.get(match.group(1), match.group(1))


def _license(api, dataset: str, info, revision: str | None):
    """The dataset card's licence (a string or a list), else :data:`UNSTATED_LICENSES`'s.

    Args:
        api: ``HfApi`` client for fetching fallback dataset info.
        dataset: Hugging Face dataset repository ID.
        info: Dataset metadata object returned for ``revision``.
        revision: Requested dataset revision, or ``None`` for the default branch.
    """
    if info.card_data is None and revision is not None:
        # Branches like refs/convert/parquet carry no dataset card: use the default branch's.
        card_data = api.dataset_info(dataset).card_data
    else:
        card_data = info.card_data
    card = card_data.to_dict() if card_data else {}
    # OpenWebMath's card puts the licence inside its single `dataset_info`, which is a mapping.
    # Cards with several configs have a list there, and it holds no licence.
    nested = card.get("dataset_info")
    nested_license = nested.get("license") if isinstance(nested, dict) else None
    return card.get("license") or nested_license or UNSTATED_LICENSES.get(dataset)
