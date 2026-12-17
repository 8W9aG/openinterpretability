"""A document's language, for corpora whose dataset doesn't say it.

Used by ``open-interpretability corpus --detect-lang``. The detector is fastText's ``lid.176``
(compressed, 176 languages). We compared it with lingua, langdetect and langid.py on
labelled Wikipedia (``docs/analyses/language-detection.md``). It was the most accurate
at every length and the fastest, and it alone is unsure of source code.

A document gets a label only when the detector's confidence reaches ``MIN_CONFIDENCE``.
So code, markup and mixed text mostly stay unlabelled, and the scan leaves them out of
the language confound. Detection is per document, never per window, because a window of
a few dozen tokens is too short to detect reliably.

The model (CC BY-SA 3.0) is downloaded once, checked against ``MODEL_SHA256`` and cached
in ``$XDG_CACHE_HOME/openinterpretability`` (else ``~/.cache/openinterpretability``).
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Sequence
from functools import cache
from pathlib import Path

MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz"
MODEL_SHA256 = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
# Below this the document is left unlabelled. On labelled Wikipedia it keeps 98.5% of
# documents at 99.9% accuracy, and labels 9% of source files (0.5 would label 45%).
MIN_CONFIDENCE = 0.8
DETECTOR = f"fasttext lid.176.ftz (sha256 {MODEL_SHA256[:12]}), confidence >= {MIN_CONFIDENCE}"


def model_path() -> Path:
    """The cached model, downloaded and checked on first use.

    Returns:
        Path to the verified local ``lid.176.ftz`` model file.

    Raises:
        ValueError: When the downloaded bytes do not match :data:`MODEL_SHA256`.
    """
    from openinterpretability.core.legacy_names import cache_base

    path = cache_base() / Path(MODEL_URL).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MODEL_URL) as response:  # noqa: S310  (fixed https URL)
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError(f"{MODEL_URL} does not match its pinned SHA-256")
        partial = path.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(path)
    return path


@cache
def _model():
    """Load and cache the fastText language identification model."""
    import fasttext

    return fasttext.load_model(str(model_path()))


def predict(text: str) -> tuple[str, float]:
    """Return the most likely language of ``text`` and the detector's confidence in it.

    The language is the model's code, for example ``"en"`` or ``"ceb"``. Text with no
    letters, such as only digits or punctuation, gets no label: ``("", 0.0)`` (#8298).

    Args:
        text: The document text to classify.

    Returns:
        ``(language, confidence)`` pair, or ``("", 0.0)`` when fastText returns no label.
    """
    # fastText reads one line; ``f.predict`` returns [(probability, label)] without numpy.
    found = _model().f.predict(" ".join(text.split()), 1, 0.0, "strict")
    if not found:
        return "", 0.0
    ((p, label),) = found
    return label.removeprefix("__label__"), float(p)


def detect(texts: Sequence[str]) -> list[str | None]:
    """Each document's language, or ``None`` below :data:`MIN_CONFIDENCE`.

    Args:
        texts: The sequence of document texts to classify.

    Returns:
        List holding each document's language code, or ``None`` below :data:`MIN_CONFIDENCE`.
    """
    out: list[str | None] = []
    for text in texts:
        label, p = predict(text)
        out.append(label if p >= MIN_CONFIDENCE else None)
    return out
