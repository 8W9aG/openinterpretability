"""Find people's names in a document, and tag its words' parts of speech.

The names are the scan's ``names`` label set, and the tags its ``part of speech`` set
(issue #3223). One pass of the same spaCy model gives both.

The label is a model's guess, for experiments only. Nothing removes text because of it.
On a 500-document sample it matched names in 47% of documents. Most are public and
fictional people, so a match does not say that the text is personal data.

The detector is spaCy's ``en_core_web_trf``, the best of spaCy's four English models. On
CoNLL-2003's person names they had F1 0.67, 0.71, 0.78 and 0.89. We also compared
them on a sample of web text, code and other languages. There the smaller models also
called code and non-English phrases names. They matched 77%, 71% and 62% of documents.
This model is the slowest, at about 180 ms a document on CPU. So each document's result
stays in a cache on disk. It is an English model, so it reads other languages less well.

The model (MIT) is about 460 MB. It is downloaded once, checked against ``MODEL_SHA256``
and cached in ``$XDG_CACHE_HOME/openinterpretability`` (else ``~/.cache/openinterpretability``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

from openinterpretability.core.paths import cache_file_usable

MODEL = "en_core_web_trf-3.8.0"
MODEL_URL = (
    f"https://github.com/explosion/spacy-models/releases/download/{MODEL}/{MODEL}-py3-none-any.whl"
)
MODEL_SHA256 = "272a31e9d8530d1e075351d30a462d7e80e31da23574f1b274e200f3fff35bf5"
DETECTOR = f"spaCy {MODEL} (sha256 {MODEL_SHA256[:12]})"
PERSON = "person"  # the label of a match
# The parser and lemmatizer are slower, and neither label set needs them. The tagger and
# the attribute ruler give each word its universal part-of-speech tag (UPOS).
_PIPES = ("transformer", "tagger", "attribute_ruler", "ner")


def _cache_dir() -> Path:
    """Return the base directory for cached models and annotations."""
    from openinterpretability.core.legacy_names import cache_base

    return cache_base()


def _download(wheel: Path) -> None:
    """Write the model's wheel to ``wheel``, or raise if it does not match its pinned SHA-256.

    Args:
        wheel: The destination path for the downloaded wheel file.
    """
    digest = hashlib.sha256()
    partial = wheel.with_suffix(".part")
    with urllib.request.urlopen(MODEL_URL) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != MODEL_SHA256:
        partial.unlink()
        raise ValueError(f"{MODEL_URL} does not match its pinned SHA-256")
    partial.replace(wheel)


def model_path() -> Path:
    """The unpacked model, downloaded and checked on first use.

    Returns:
        Directory path of the unpacked ``en_core_web_trf`` spaCy model.
    """
    root = _cache_dir() / MODEL
    path = root / "en_core_web_trf" / MODEL
    if not path.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        wheel = root.with_suffix(".whl")
        _download(wheel)
        unpacking = root.with_suffix(".unpacking")
        shutil.rmtree(unpacking, ignore_errors=True)
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(unpacking)
        unpacking.replace(root)
        wheel.unlink()
    return path


@cache
def _model():
    """Load and cache the spaCy pipeline with only the needed components."""
    import spacy

    nlp = spacy.load(model_path())
    return spacy.load(model_path(), exclude=[p for p in nlp.pipe_names if p not in _PIPES])


def _cached(kind: str, text: str) -> Path:
    """Return the cache file path for ``text`` under annotation ``kind``.

    Args:
        kind: The annotation folder name, such as ``names`` or ``pos``.
        text: The document text whose SHA-256 names the cache file.
    """
    key = hashlib.sha256(text.encode()).hexdigest()
    return _cache_dir() / kind / MODEL_SHA256[:12] / f"{key}.json"


def _write(path: Path, value) -> None:
    """Write ``value`` as JSON to ``path`` through a temporary file.

    Args:
        path: The destination cache file path.
        value: The JSON-serializable annotation data to store.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{os.getpid()}.part")  # scans can run side by side
    partial.write_text(json.dumps(value))
    partial.replace(path)


def _annotate(text: str) -> None:
    """Run the model on ``text`` once, and cache both its names and its words' tags.

    Args:
        text: The document text to annotate.
    """
    doc = _model()(text)
    names = sorted((e.start_char, e.end_char) for e in doc.ents if e.label_ == "PERSON")
    tags = [(t.idx, t.idx + len(t.text), t.pos_) for t in doc if t.pos_ and not t.is_space]
    _write(_cached("names", text), names)
    _write(_cached("pos", text), tags)


def person_matches(text: str) -> tuple[tuple[int, int, str], ...]:
    """Return ``(start, end, PERSON)`` of each name in ``text``, sorted.

    The result stays on disk by the text's SHA-256, so a later scan of a corpus does not
    run the model again. Empty and whitespace-only texts return ``()`` without calling spaCy
    (#6966).

    Args:
        text: The document text to search for person names.

    Returns:
        Sorted ``(start, end, PERSON)`` character spans for detected person names.
    """
    if not text.strip():
        return ()
    path = _cached("names", text)
    if not cache_file_usable(path):
        _annotate(text)
    return tuple((start, end, PERSON) for start, end in json.loads(path.read_text()))


def pos_matches(text: str) -> tuple[tuple[int, int, str], ...]:
    """Return ``(start, end, UPOS)`` of each word of ``text``, in order (issue #3223).

    Whitespace has no tag, and empty or whitespace-only texts return ``()`` without calling
    spaCy (#6966). A document whose names are already cached gets its tags from one more
    pass of the model, and both stay on disk after that.

    Args:
        text: The document text to tag with parts of speech.

    Returns:
        Ordered ``(start, end, tag)`` character spans with universal part-of-speech tags.
    """
    if not text.strip():
        return ()
    path = _cached("pos", text)
    if not cache_file_usable(path):
        _annotate(text)
    return tuple((start, end, tag) for start, end, tag in json.loads(path.read_text()))
