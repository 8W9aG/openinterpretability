"""Build scan corpora from Hugging Face datasets (`open-interpretability corpus`).

A corpus is a JSONL file of ``{"text": ...}`` documents, plus a ``<name>.source.json``
sidecar (:class:`CorpusSource`) that pins where it came from. Sampling does not download
whole datasets. It reads Parquet row groups over HTTP. So a 500-document sample of
fineweb-edu's 10B-token sample costs a few dozen small reads.
:mod:`openinterpretability.corpora.corpus_cache` keeps what it reads.

Sampling is deterministic for a given dataset revision and seed. It visits row groups in
a seeded random order across all files, and takes a seeded handful of documents from
each. This spreads the corpus over sources and crawl dumps.

The registry's scan corpus is not such a sample. It is pile-10k's first 500 documents,
each cut to 3,000 characters, with non-ASCII characters escaped. Rebuild it
byte for byte with ``open-interpretability corpus --dataset pile-10k --first --ascii`` (README).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openinterpretability.core.analysis.confounds import LANGUAGE, PROGRAMMING_LANGUAGE, SOURCE
from openinterpretability.core.schemas import CorpusSample, CorpusSource
from openinterpretability.corpora.corpus_cache import read_row_group, row_groups  # noqa: F401
from openinterpretability.corpora.corpus_helpers import (  # noqa: F401
    _chat,
    _check_options,
    _code_labels,
    _document_labels,
    _glob_lang,
    _license,
    _read_globs,
    _read_groups,
    _sample_hub,
)
from openinterpretability.corpora.corpus_layouts import (  # noqa: F401  (wikitext_articles is re-exported)
    LAYOUTS,
    chat_formatter,
    wikitext_articles,
)
from openinterpretability.corpora.corpus_presets import (  # noqa: F401
    FINEWEB2_LANGUAGES,
    PRESETS,
    UNSTATED_LICENSES,
    WIKIPEDIA_LANGUAGES,
    Preset,
)

# What `open-interpretability audit` scans by default (protocol 0.7). The seed is fixed, so every
# audit of a corpus reads the same documents, and their scales are comparable.
DEFAULT_SAMPLE_TOKENS = 200_000
DEFAULT_SAMPLE_SEED = 0


# Document fields a corpus may carry besides "text", and the label set each gives the scan
# (`harness/annotations.py`). Labels from the dataset, or detected where the source
# sidecar names a detector (`lang_detector`, `code_detector`).
DOCUMENT_LABELS = {
    "lang": LANGUAGE,
    "source": SOURCE,
    "code_language": PROGRAMMING_LANGUAGE,
}


def source_path(corpus_path: Path) -> Path:
    """``corpus.jsonl`` -> ``corpus.source.json``.

    Args:
        corpus_path: Path to the corpus JSONL file.

    Returns:
        The sidecar's path.

    Examples:
        >>> source_path(Path("data/corpus.jsonl")).name
        'corpus.source.json'
    """
    return corpus_path.with_name(corpus_path.name.split(".")[0] + ".source.json")


def sample_documents(
    fs,
    paths: list[str],
    *,
    text_column: str,
    documents: int,
    seed: int,
    max_chars: int,
    docs_per_row_group: int,
    layout: str | None = None,
    label_column: str | None = None,
    labels: list | None = None,
    chat=None,
) -> list[str]:
    """Return up to ``documents`` non-empty texts from Parquet files on ``fs``.

    Each text is cut to ``max_chars``. Comma-separated ``text_column`` names join into one
    text (:func:`_read_groups`). With ``chat``, a function, each row's conversation in
    ``text_column`` becomes the text that ``chat`` returns. With a ``layout``, each row
    group's rows are first joined into its documents. With a ``label_column``, each
    returned text's value in that column joins the list ``labels``.

    Args:
        fs: Filesystem that reads the Parquet files.
        paths: Parquet file paths on ``fs``.
        text_column: Column name, or comma-separated column names, holding document text.
        documents: Maximum number of non-empty documents to return.
        seed: Random seed for row-group and document sampling order.
        max_chars: Maximum character length of each returned document.
        docs_per_row_group: Target number of documents to take from each row group.
        layout: Optional layout name in :data:`LAYOUTS` that joins row-group rows into documents.
        label_column: Optional column name whose values populate ``labels``.
        labels: List receiving one label per returned document for ``label_column``.
        chat: Optional chat formatter callable that turns one conversation row into text.

    Returns:
        The texts, in the order of the sampled row groups.

    Examples:
        >>> from types import SimpleNamespace
        >>> import pyarrow as pa, pyarrow.parquet as pq
        >>> path = str(getfixture("tmp_path") / "a.parquet")
        >>> pq.write_table(pa.table({"text": ["one", "", "two", "three"]}), path)
        >>> fs = SimpleNamespace(open=open)
        >>> sample_documents(fs, [path], text_column="text", documents=2, seed=0,
        ...                  max_chars=3000, docs_per_row_group=4)
        ['one', 'two']
    """
    rng = random.Random(seed)
    paths = sorted(paths)
    # One footer read per file: in parallel, since a dataset of 880 files takes minutes serially.
    with ThreadPoolExecutor(16) as pool:
        counts = list(pool.map(lambda path: row_groups(fs, path), paths))
    groups = [(paths[k], i) for k, n in enumerate(counts) for i in range(n)]
    rng.shuffle(groups)
    # Few row groups (a small dataset): take more from each, so the sample still fills.
    take = max(docs_per_row_group, math.ceil(documents / max(len(groups), 1)))
    out: list[str] = []
    for texts, column in _read_groups(fs, groups, text_column, label_column, chat):
        if layout is not None:
            texts = LAYOUTS[layout](texts)
        order = rng.sample(range(len(texts)), len(texts))
        picked = [j for j in order if (texts[j] or "").strip()][:take]  # empties don't count
        for j in sorted(picked):
            out.append(texts[j].strip()[:max_chars])
            if label_column:
                labels.append(column[j])
            if len(out) >= documents:
                return out
    return out


def first_documents(
    fs,
    paths: list[str],
    *,
    text_column: str,
    documents: int,
    max_chars: int,
    layout: str | None = None,
    label_column: str | None = None,
    labels: list | None = None,
    chat=None,
) -> list[str]:
    """Return the first ``documents`` non-empty texts of the Parquet files on ``fs``.

    The files are in sorted order. Each text is cut to ``max_chars`` but not stripped, as
    the registry's corpus was. ``label_column``, ``labels`` and ``chat`` are as in
    :func:`sample_documents`.

    Args:
        fs: Filesystem that reads the Parquet files.
        paths: Parquet file paths on ``fs``.
        text_column: Column name, or comma-separated column names, holding document text.
        documents: Maximum number of non-empty documents to return.
        max_chars: Maximum character length of each returned document.
        layout: Optional layout name in :data:`LAYOUTS` that joins row-group rows into documents.
        label_column: Optional column name whose values populate ``labels``.
        labels: List receiving one label per returned document for ``label_column``.
        chat: Optional chat formatter callable that turns one conversation row into text.

    Returns:
        The texts, in file order.

    Examples:
        >>> from types import SimpleNamespace
        >>> import pyarrow as pa, pyarrow.parquet as pq
        >>> path = str(getfixture("tmp_path") / "a.parquet")
        >>> pq.write_table(pa.table({"text": ["one", "", "two", "three"]}), path)
        >>> fs = SimpleNamespace(open=open)
        >>> first_documents(fs, [path], text_column="text", documents=2, max_chars=3000)
        ['one', 'two']
    """
    out: list[str] = []
    for path in sorted(paths):
        groups = [(path, i) for i in range(row_groups(fs, path))]
        for texts, column in _read_groups(fs, groups, text_column, label_column, chat):
            if layout is not None:
                texts = LAYOUTS[layout](texts)
            for j, text in enumerate(texts):
                if (text or "").strip():
                    out.append(text[:max_chars])
                    if label_column:
                        labels.append(column[j])
                    if len(out) >= documents:
                        return out
    return out


def jsonl_bytes(
    texts: Sequence[str], ascii: bool = False, labels: dict[str, Sequence[str]] | None = None
) -> bytes:
    """Return ``texts`` as a JSONL corpus, one ``{"text": ...}`` per line.

    Each of ``labels`` follows the text. ``labels`` maps a field of
    :data:`DOCUMENT_LABELS` to one value per document. With ``ascii``, non-ASCII
    characters are \\u-escaped.

    Args:
        texts: Document strings to encode as JSONL lines.
        ascii: When True, escape non-ASCII characters in JSON output.
        labels: Optional mapping from :data:`DOCUMENT_LABELS` fields to document label sequences.

    Returns:
        The corpus, encoded as UTF-8.

    Examples:
        >>> jsonl_bytes(["a", "b"], labels={"lang": ["en", "fr"]}).decode().splitlines()
        ['{"text": "a", "lang": "en"}', '{"text": "b", "lang": "fr"}']
    """
    labels = labels or {}
    rows = ({"text": t} | {k: v[i] for k, v in labels.items()} for i, t in enumerate(texts))
    return "".join(json.dumps(row, ensure_ascii=ascii) + "\n" for row in rows).encode()


def jsonl_lines(text: str) -> list[str]:
    """The non-blank lines of a JSONL file, split only at ``\\n``.

    :func:`jsonl_bytes` ends each object with ``\\n`` and writes other characters raw.
    ``str.splitlines`` also splits at U+0085, U+2028, U+2029, form feed and others, so it
    would cut a document that holds one.

    Args:
        text: Raw JSONL text to split into non-blank lines.

    Returns:
        The lines, without their line ends.

    Examples:
        >>> len(jsonl_lines("a\\u2028b\\n\\nc\\n"))
        2
    """
    return [line for line in text.split("\n") if line.strip()]


def sample_tokens(
    tokenizer, texts: Sequence[str], max_tokens: int, seed: int
) -> tuple[list[str], CorpusSample]:
    """Return a seeded sample of whole documents, in corpus order, and its description.

    The sample has at most ``max_tokens`` tokens (see :class:`CorpusSample`).

    Args:
        tokenizer: Tokenizer that counts tokens in each document.
        texts: Corpus documents to sample from.
        max_tokens: Maximum total token count of the sampled documents.
        seed: Random seed for document sampling order.

    Returns:
        The sampled texts and the description of the sample.

    Examples:
        >>> from types import SimpleNamespace
        >>> tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.split())
        >>> texts, sample = sample_tokens(tokenizer, ["a b", "c d e", "f"], 3, seed=0)
        >>> texts, sample.tokens
        (['c d e'], 3)
    """
    picked, sample = sample_indices(tokenizer, texts, max_tokens, seed)
    return [texts[i] for i in picked], sample


def sample_indices(
    tokenizer, texts: Sequence[str], max_tokens: int, seed: int
) -> tuple[list[int], CorpusSample]:
    """:func:`sample_tokens`, as the sampled documents' indices in corpus order.

    Args:
        tokenizer: Tokenizer that counts tokens in each document.
        texts: Corpus documents to sample from.
        max_tokens: Maximum total token count of the sampled documents.
        seed: Random seed for document sampling order.

    Returns:
        The sampled indices and the description of the sample.

    Raises:
        ValueError: ``texts`` is empty.

    Examples:
        >>> from types import SimpleNamespace
        >>> tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.split())
        >>> picked, sample = sample_indices(tokenizer, ["a b", "c d e", "f"], 3, seed=0)
        >>> picked, sample.documents, sample.corpus_documents
        ([1], 1, 3)
    """
    if not texts:
        raise ValueError("the corpus has no documents to sample")
    order = random.Random(seed).sample(range(len(texts)), len(texts))
    picked: list[int] = []
    total = 0
    for i in order:
        n = len(tokenizer.encode(texts[i], add_special_tokens=False))
        if picked and total + n > max_tokens:
            continue  # a shorter document later in the order may still fit
        picked.append(i)
        total += n
    picked.sort()
    sample = [texts[i] for i in picked]
    return picked, CorpusSample(
        seed=seed,
        max_tokens=max_tokens,
        documents=len(sample),
        corpus_documents=len(texts),
        tokens=total,
        sha256=hashlib.sha256(jsonl_bytes(sample)).hexdigest(),
    )


def write_corpus(
    texts: list[str], out: Path, *, ascii: bool = False, labels=None, **source
) -> CorpusSource:
    """Write the JSONL corpus, with each document's ``labels``, and its source sidecar.

    Returns the source.

    Args:
        texts: Document strings to write to the JSONL corpus.
        out: Output path for the corpus JSONL file.
        ascii: When True, escape non-ASCII characters in JSON output.
        labels: Optional mapping from :data:`DOCUMENT_LABELS` fields to document label sequences.
        **source: Metadata fields for :class:`CorpusSource`.

    Returns:
        The source, as the sidecar holds it.

    Examples:
        >>> out = getfixture("tmp_path") / "c.jsonl"
        >>> found = write_corpus(["a", "b"], out, dataset="d", files="*", seed=0, max_chars=9)
        >>> found.documents, load_source(out, found.sha256) == found
        (2, True)
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    data = jsonl_bytes(texts, ascii, labels)
    out.write_bytes(data)
    record = CorpusSource(
        documents=len(texts), sha256=hashlib.sha256(data).hexdigest(), ascii=ascii, **source
    )
    source_path(out).write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return record


def load_source(corpus_path: Path, sha256: str) -> CorpusSource | None:
    """The corpus's source sidecar, if it exists and describes these exact bytes.

    Args:
        corpus_path: Path to the corpus JSONL file whose sidecar to load.
        sha256: Expected SHA-256 hex digest of the corpus file bytes.

    Returns:
        The source, or ``None``.

    Examples:
        >>> load_source(getfixture("tmp_path") / "corpus.jsonl", "0" * 64) is None
        True
    """
    path = source_path(corpus_path)
    if not path.exists():
        return None
    source = CorpusSource.model_validate_json(path.read_text(encoding="utf-8"))
    return source if source.sha256 == sha256 else None


def load_sources(paths: Sequence[Path]) -> dict[str, CorpusSource]:
    """Committed sources by the SHA-256 they describe; missing paths are skipped.

    A file holds one sidecar, or a list of sources (``corpus-sources.json``). The build
    uses them to show the source of records that scanned a corpus before its sidecar
    existed. It matches them by ``provenance.corpus_sha256``, and shows the source as
    inferred, not recorded.

    Args:
        paths: Paths to source JSON files, each holding one :class:`CorpusSource` or a list.

    Returns:
        Each source, keyed by the SHA-256 of its corpus.

    Examples:
        >>> out = getfixture("tmp_path") / "c.jsonl"
        >>> found = write_corpus(["a"], out, dataset="d", files="*", seed=0, max_chars=9)
        >>> load_sources([source_path(out), Path("missing.json")]) == {found.sha256: found}
        True
    """
    sources = {}
    for path in paths:
        if Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for item in data if isinstance(data, list) else [data]:
                source = CorpusSource.model_validate(item)
                sources[source.sha256] = source
    return sources


def build_from_hub(
    dataset: str,
    out: Path,
    *,
    files: str,
    text_column: str = "text",
    revision: str | None = None,
    documents: int = 500,
    seed: int = 0,
    max_chars: int = 3000,
    docs_per_row_group: int = 20,
    layout: str | None = None,
    first: bool = False,
    ascii: bool = False,
    lang_pattern: str | None = None,
    detect_lang: bool = False,
    code_language_column: str | None = None,
    detect_code: bool = False,
    chat_template: str | None = None,
    chat_template_revision: str | None = None,
) -> CorpusSource:
    """Sample a corpus from a Hugging Face dataset at a pinned revision.

    With ``first``, take its first documents. With ``lang_pattern`` (see :class:`Preset`),
    each document records its glob's language as ``lang``. With ``detect_lang``, ``lang``
    is the language that :mod:`openinterpretability.corpora.langid` detects, where it is sure of
    one. With ``code_language_column``, each document records that column's value as
    ``code_language``. With ``detect_code``, ``code_language`` is the programming language that
    :mod:`openinterpretability.corpora.codeid` detects, where it is sure of one.
    With ``chat_template``, a model ID, ``text_column`` holds conversations. That model's
    chat template writes each one as a document. The template comes from the model's
    commit ``chat_template_revision`` (default: its latest commit, pinned on use).

    Args:
        dataset: Hugging Face dataset repository ID.
        out: Output path for the corpus JSONL file.
        files: Comma-separated glob patterns for Parquet files in ``dataset``.
        text_column: Column name, or comma-separated column names, holding document text.
        revision: Optional Hugging Face dataset revision. Defaults to the latest commit.
        documents: Maximum number of non-empty documents to sample.
        seed: Random seed for sampling when ``first`` is False.
        max_chars: Maximum character length of each document.
        docs_per_row_group: Target number of documents to take from each row group.
        layout: Optional layout name in :data:`LAYOUTS` that joins row-group rows into documents.
        first: When True, take the first documents in sorted file order instead of sampling.
        ascii: When True, escape non-ASCII characters in JSON output.
        lang_pattern: Optional regex whose first capture group reads ``lang`` from the file glob.
        detect_lang: When True, detect ``lang`` labels with
            :mod:`openinterpretability.corpora.langid`.
        code_language_column: Optional column name whose values populate ``code_language`` labels.
        detect_code: When True, detect ``code_language`` with
            :mod:`openinterpretability.corpora.codeid`.
        chat_template: Optional model ID whose chat template formats conversation rows.
        chat_template_revision: Optional revision of ``chat_template``. Defaults to latest commit.

    Returns:
        The source, as the sidecar holds it.
    """
    texts, labels, source = _sample_hub(
        dataset,
        files=files,
        text_column=text_column,
        revision=revision,
        documents=documents,
        seed=seed,
        max_chars=max_chars,
        docs_per_row_group=docs_per_row_group,
        layout=layout,
        first=first,
        lang_pattern=lang_pattern,
        detect_lang=detect_lang,
        code_language_column=code_language_column,
        detect_code=detect_code,
        chat_template=chat_template,
        chat_template_revision=chat_template_revision,
    )
    return write_corpus(texts, out, ascii=ascii, labels=labels, **source)
