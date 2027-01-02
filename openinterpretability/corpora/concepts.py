"""Labelled concept sets from annotated Hugging Face datasets (`open-interpretability concepts`).

A concept set is JSON lines ``{"text": ..., "spans": [[start, end], ...]}``. It is the
labelled text that ``open-interpretability probe-compare`` reads. The spans are the characters where
the concept holds, marked by human annotators, never by the model. A concept set feeds
sparse-probing searches. It also gives reviewers positive holdouts from a source that
the proposer never saw. A
``<name>.source.json`` sidecar
(:class:`~openinterpretability.core.analysis.probing.ConceptSource`) pins
the dataset commit, split, label and licence.

Two kinds of label are read:

* *word tags*: a span over each word with the tag. The tags are CoNLL-2003 entities and
  Penn Treebank tags, and Universal Dependencies parts of speech and relations. A tag
  matches a label
  exactly, without its BIO prefix (``B-PER``, ``I-PER`` -> ``PER``) or without its
  subtype (``nmod:poss`` -> ``nmod``). Sentences are joined back into documents.
* *document classes* (language, news topic): a span over the whole text of each
  document of the class. The sample is balanced: half the documents are of the class,
  half are of the others.

Splits are small (a few MB), so each is read whole, then sampled with a seed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from openinterpretability.core.analysis.probing import ConceptSource
from openinterpretability.corpora.concept_presets import CONCEPT_PRESETS, ConceptPreset
from openinterpretability.corpora.corpus import _license, source_path
from openinterpretability.harness.annotations import Span


@dataclass(frozen=True)
class Sentence:
    """One annotated sentence, with a span per tagged word, and where it starts a document."""

    text: str
    spans: list[Span]  # one per tagged word
    newdoc: bool = False
    newpar: bool = True


# Pre-tokenised CoNLL text: "lobster ," and "( AP )" are joined as written, "lobster,", "(AP)".
_ATTACH_LEFT = re.compile(r"[.,;:!?%)\]}]+|n't|'(?:s|re|ve|m|ll|d)", re.IGNORECASE)
_ATTACH_RIGHT = re.compile(r"[(\[{$]")


def join_words(words: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
    """Pre-tokenised words as text, with each word's characters [start, end).

    Args:
        words: Pre-tokenised word strings to join.

    Returns:
        The text, and one pair for each word.

    Examples:
        >>> join_words(["(", "AP", ")", "lobster", ","])
        ('(AP) lobster,', [(0, 1), (1, 3), (3, 4), (5, 12), (12, 13)])
    """
    text, offsets = "", []
    for i, word in enumerate(words):
        if i and not (_ATTACH_LEFT.fullmatch(word) or _ATTACH_RIGHT.fullmatch(words[i - 1])):
            text += " "
        offsets.append((len(text), len(text) + len(word)))
        text += word
    return text, offsets


def locate_words(
    text: str, words: Sequence[str], mwt: Sequence[dict] = ()
) -> list[tuple[int, int]] | None:
    """Return each word's characters in its sentence's ``text``.

    The words of a multiword token (French "du" = "de" + "le") share its surface form's
    characters. ``None`` if a word isn't where it should be, because that would misplace
    every label after it.

    Args:
        text: Original sentence text.
        words: Token strings in sentence order.
        mwt: Multiword token records mapping index ranges to surface forms.

    Returns:
        One pair for each word, or ``None``.

    Examples:
        >>> locate_words("du pain", ["de", "le", "pain"], [{"id": "1-2", "form": "du"}])
        [(0, 2), (0, 2), (3, 7)]
        >>> locate_words("du pain", ["vin"]) is None
        True
    """
    fused = {}
    for token in mwt or ():
        first, last = token["id"].split("-")
        fused[int(first) - 1] = (int(last) - 1, token["form"])
    out: list[tuple[int, int]] = []
    cursor = i = 0
    while i < len(words):
        last, form = fused.get(i, (i, words[i]))
        if not form:
            return None
        start = text.find(form, cursor)
        if start < 0 or text[cursor:start].strip():
            return None
        cursor = start + len(form)
        out += [(start, cursor)] * (last - i + 1)
        i = last + 1
    return out


def group_sentences(sentences: Sequence[Sentence], max_chars: int) -> list[tuple[str, list[Span]]]:
    """Join consecutive sentences into documents of at most ``max_chars``.

    A new document starts at each new source document, or when the next sentence wouldn't
    fit. Newlines separate paragraphs, and a space separates the sentences in one. A
    sentence longer than ``max_chars`` is cut, and its spans with it.

    Args:
        sentences: Annotated sentences in source order.
        max_chars: Character limit for each joined document.

    Returns:
        Each document's text and its spans.

    Examples:
        >>> sentences = [Sentence("A b.", [Span(0, 1, "DET")]), Sentence("C d.", [], newpar=False)]
        >>> group_sentences(sentences, max_chars=20)[0][0]
        'A b. C d.'
        >>> len(group_sentences(sentences, max_chars=5))
        2
    """
    docs: list[tuple[str, list[Span]]] = []
    text, spans = "", []
    for sent in sentences:
        sep = "\n" if sent.newpar else " "
        if text and (sent.newdoc or len(text) + len(sep) + len(sent.text) > max_chars):
            docs.append((text, spans))
            text, spans = "", []
        shift = len(text) + len(sep) if text else 0
        text = (text + sep if text else "") + sent.text
        spans += [Span(s.start + shift, s.end + shift, s.label) for s in sent.spans]
        if len(text) > max_chars:
            text = text[:max_chars]
            spans = [
                Span(s.start, min(s.end, max_chars), s.label) for s in spans if s.start < max_chars
            ]
    if text:
        docs.append((text, spans))
    return docs


def tag_matches(tag: str, label: str) -> bool:
    """True when ``tag`` is ``label``, or ``label`` with a ``:subtype`` (``nmod:poss``).

    Args:
        tag: Annotated tag string from the dataset.
        label: Target concept label to match against.

    Returns:
        Whether the tag counts as the label.

    Examples:
        >>> tag_matches("nmod:poss", "nmod"), tag_matches("nmod", "nmod:poss")
        (True, False)
    """
    return tag == label or tag.split(":")[0] == label


def _tag(tag, names: list[str] | None, bio: bool) -> str | None:
    """A word's or row's label as text, or ``None`` for none (``O``, ``_``).

    Args:
        tag: Raw integer or string tag value, or ``None``.
        names: ClassLabel name table for integer tags, or ``None``.
        bio: When ``True``, strip leading ``B-`` and ``I-`` prefixes.
    """
    if tag is None:
        return None
    tag = names[tag] if names is not None and isinstance(tag, int) else str(tag)
    if tag in ("O", "_", ""):
        return None
    return re.sub(r"^[BI]-", "", tag) if bio else tag


def class_names(schema, column: str) -> list[str] | None:
    """Return the names of a Hugging Face ClassLabel column, or a sequence of them.

    Parquet stores them as integers. The names are in the file's ``huggingface`` schema
    metadata.

    Args:
        schema: Arrow schema read from the Parquet file.
        column: Feature column name to inspect.

    Returns:
        The names, or ``None`` when the file does not give them.

    Examples:
        >>> from types import SimpleNamespace
        >>> info = {"info": {"features": {"tag": {"feature": {"names": ["O", "PER"]}}}}}
        >>> schema = SimpleNamespace(metadata={b"huggingface": json.dumps(info).encode()})
        >>> class_names(schema, "tag")
        ['O', 'PER']
    """
    meta = (schema.metadata or {}).get(b"huggingface")
    if meta is None:
        return None
    feature = json.loads(meta).get("info", {}).get("features", {}).get(column, {})
    feature = feature.get("feature", feature)  # Sequence(ClassLabel) holds it inside
    return feature.get("names")


def _read_rows(fs, paths: Sequence[str], columns: Sequence[str]) -> tuple[list[dict], list | None]:
    """Read ``columns`` from Parquet ``paths`` and return rows with ClassLabel names.

    Args:
        fs: Filesystem object that opens each Parquet file.
        paths: Parquet file paths to read in sorted order.
        columns: Column names to load, with the label column last.
    """
    rows, names = [], None
    for path in sorted(paths):
        with fs.open(path, "rb") as fh:
            file = pq.ParquetFile(fh)
            names = names or class_names(file.schema_arrow, columns[-1])
            rows += file.read(columns=list(columns)).to_pylist()
    return rows, names


def _documents(preset: ConceptPreset, column: str, rows, names, max_chars: int):
    """The split's documents, each with a span per tagged word or class.

    Args:
        preset: Dataset preset describing layout and columns.
        column: Label column name to read from each row.
        rows: Raw dataset row dicts from Parquet.
        names: ClassLabel name table for integer tags, or ``None``.
        max_chars: Character limit for each output document.
    """
    if preset.layout == "document":
        docs = []
        for row in rows:
            text = (row[preset.text_column] or "").strip()[:max_chars]
            label = _tag(row[column], names, preset.bio)
            if text:
                docs.append((text, [Span(0, len(text), label)] if label else []))
        return docs, 0
    sentences, skipped = [], 0
    for row in rows:
        words = row["tokens"] or []
        if preset.layout == "conll":
            text, offsets = join_words(words)
            newdoc, newpar = False, True
        else:
            text = row[preset.text_column] or ""
            offsets = locate_words(text, words, row.get("mwt"))
            comments = row.get("comments") or []
            newdoc = any(c.startswith("newdoc") for c in comments)
            newpar = newdoc or any(c.startswith("newpar") for c in comments)
        # Skip empty or misaligned sentences so bad offsets do not shift later spans.
        if not words or offsets is None:
            skipped += 1
            continue
        spans = [
            Span(start, end, label)
            for i, (start, end) in enumerate(offsets)
            if (label := _tag(row[column][i], names, preset.bio)) is not None
        ]
        sentences.append(Sentence(text, spans, newdoc, newpar))
    return group_sentences(sentences, max_chars), skipped


@dataclass
class LoadedSplit:
    """One split read whole: its documents with spans, and where they came from."""

    docs: list[tuple[str, list[Span]]]
    dataset: str
    revision: str
    files: str
    license: str | None
    skipped_sentences: int

    def counts(self) -> Counter:
        """How many words (or documents) carry each label.

        Returns:
            The count of each label.

        Examples:
            >>> docs = [("a b", [Span(0, 1, "DET"), Span(2, 3, "DET")])]
            >>> LoadedSplit(docs, "d", "r", "f", None, 0).counts()
            Counter({'DET': 2})
        """
        return Counter(span.label for _, spans in self.docs for span in spans)


def load_split(
    name: str,
    *,
    split: str | None = None,
    subset: str | None = None,
    column: str | None = None,
    max_chars: int = 3000,
) -> LoadedSplit:
    """A preset's split at a pinned commit, as labelled documents.

    Args:
        name: Key in :data:`CONCEPT_PRESETS`.
        split: Dataset split override, or ``None`` for the preset default.
        subset: Treebank subset override, or ``None`` for the preset default.
        column: Label column override, or ``None`` for the preset default.
        max_chars: Character limit for each loaded document.

    Returns:
        The split.

    Raises:
        FileNotFoundError: The dataset has no such split or subset.
    """
    from huggingface_hub import HfApi, HfFileSystem

    preset = CONCEPT_PRESETS[name]
    column = column or preset.column
    api = HfApi()
    info = api.dataset_info(preset.dataset, revision=preset.revision)
    fs = HfFileSystem()
    subset = subset or preset.subset
    files = preset.files.format(split=split or preset.split, subset=subset)
    paths = fs.glob(f"datasets/{preset.dataset}@{info.sha}/{files}")
    if not paths:
        raise FileNotFoundError(f"no files match {files!r} in {preset.dataset}@{info.sha}")
    if preset.layout == "document":
        columns = [preset.text_column, column]
    elif preset.layout == "conll":
        columns = ["tokens", column]
    else:
        columns = [preset.text_column, "tokens", "mwt", "comments", column]
    rows, names = _read_rows(fs, paths, columns)
    docs, skipped = _documents(preset, column, rows, names, max_chars)
    if preset.layout == "ud":
        # Universal Dependencies licenses each treebank separately.
        meta = json.loads(fs.read_text(f"datasets/{preset.dataset}@{info.sha}/metadata.json"))
        license_ = meta.get(subset, {}).get("license")
    else:
        license_ = _license(api, preset.dataset, info, preset.revision)
    return LoadedSplit(
        docs,
        preset.dataset,
        info.sha,
        files,
        ", ".join(license_) if isinstance(license_, list) else license_,
        skipped,
    )


def sample_concept(
    docs: Sequence[tuple[str, list[Span]]], label: str, documents: int, seed: int, balance: bool
) -> list[tuple[str, list[tuple[int, int]]]]:
    """Return up to ``documents`` documents with the spans of ``label``, in split order.

    With ``balance``, half (rounded up) have a span and half don't, where there are enough.

    Args:
        docs: Labelled documents with all concept spans.
        label: Concept label whose spans to keep.
        documents: Maximum number of documents to return.
        seed: Random seed for deterministic sampling.
        balance: When ``True``, sample equal positive and negative document counts.

    Returns:
        Each document's text and the characters of its spans.

    Examples:
        >>> docs = [("May", [Span(0, 3, "month")]), ("red", [Span(0, 3, "colour")]), ("a", [])]
        >>> sample_concept(docs, "month", documents=3, seed=0, balance=False)
        [('May', [(0, 3)]), ('red', []), ('a', [])]
    """
    marked = [[(s.start, s.end) for s in spans if tag_matches(s.label, label)] for _, spans in docs]
    rng = random.Random(seed)
    if balance:
        pos = [i for i, m in enumerate(marked) if m]
        neg = [i for i, m in enumerate(marked) if not m]
        take_pos = min(len(pos), (documents + 1) // 2)
        picked = rng.sample(pos, take_pos) + rng.sample(neg, min(len(neg), documents - take_pos))
    else:
        picked = rng.sample(range(len(docs)), min(documents, len(docs)))
    return [(docs[i][0], marked[i]) for i in sorted(picked)]


def build_concept(
    name: str,
    label: str,
    out: Path,
    *,
    split: str | None = None,
    subset: str | None = None,
    column: str | None = None,
    documents: int = 1000,
    seed: int = 0,
    max_chars: int = 3000,
) -> ConceptSource:
    """Write ``label``'s concept set from preset ``name`` and its source sidecar.

    Args:
        name: Key in :data:`CONCEPT_PRESETS`.
        label: Target concept label to extract.
        out: Output JSONL path for the concept set.
        split: Dataset split override, or ``None`` for the preset default.
        subset: Treebank subset override, or ``None`` for the preset default.
        column: Label column override, or ``None`` for the preset default.
        documents: Maximum number of documents to sample.
        seed: Random seed for deterministic sampling.
        max_chars: Character limit for each document.

    Returns:
        The source, as the sidecar holds it.

    Raises:
        ValueError: The split has no such label.
    """
    preset = CONCEPT_PRESETS[name]
    loaded = load_split(name, split=split, subset=subset, column=column, max_chars=max_chars)
    counts = loaded.counts()
    if not any(tag_matches(tag, label) for tag in counts):
        known = ", ".join(tag for tag, _ in counts.most_common())
        raise ValueError(f"no {label!r} labels in {name}; it has: {known}")
    level = "document" if preset.layout == "document" else "token"
    # Balance document classes because one class can be sparse across the full split.
    rows = sample_concept(loaded.docs, label, documents, seed, balance=level == "document")
    data = "".join(
        json.dumps({"text": text, "spans": [list(s) for s in spans]}, ensure_ascii=False) + "\n"
        for text, spans in rows
    ).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    source = ConceptSource(
        preset=name,
        dataset=loaded.dataset,
        revision=loaded.revision,
        files=loaded.files,
        column=column or preset.column,
        label=label,
        level=level,
        documents=len(rows),
        positive_documents=sum(1 for _, spans in rows if spans),
        spans=sum(len(spans) for _, spans in rows),
        skipped_sentences=loaded.skipped_sentences,
        seed=seed,
        max_chars=max_chars,
        license=loaded.license,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    source_path(out).write_bytes((source.model_dump_json(indent=2) + "\n").encode())
    return source
