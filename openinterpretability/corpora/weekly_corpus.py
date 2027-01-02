"""Shared weekly scan corpora, one per model per ISO week (#8209, #8062).

Per-draw ``--fresh-corpus`` misses the whole-layer scan cache on every draw. Refreshing one
shared corpus per model per ISO week lets one layer sweep serve every draw that week. Each
record stores ``corpus_week`` in its provenance.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.core.corpora import CorpusSource
from openinterpretability.core.paths import DEFAULT_EXCHANGE_DIR
from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.corpora.blends import DEFAULT_DATASET, build_blend
from openinterpretability.corpora.corpus import load_source, source_path

ENV = "OPENINTERPRETABILITY_WEEKLY_CORPORA"  # shared weekly corpus folder, or "off"
WEEK_RE = re.compile(r"^\d{4}-W(?:0[1-9]|[1-4]\d|5[0-3])$")


def iso_week(now: datetime | None = None) -> str:
    """Return the ISO week string ``YYYY-Www`` in UTC.

    Args:
        now: Optional timestamp; defaults to the current UTC clock.

    Returns:
        ISO week identifier such as ``"2026-W49"``.

    >>> iso_week(datetime(2026, 12, 1, tzinfo=UTC))
    '2026-W49'
    """
    iso = (datetime.now(UTC) if now is None else now).isocalendar()
    return f"{iso.year:04d}-W{iso.week:02d}"


def validate_week(week: str) -> str:
    """Validate and return an ISO week string ``YYYY-Www``.

    Args:
        week: Candidate ISO week string.

    Returns:
        The validated week string.

    Raises:
        ValueError: When ``week`` is not a valid ``YYYY-Www`` identifier.

    >>> validate_week("2026-W49")
    '2026-W49'
    """
    if not WEEK_RE.fullmatch(week):
        raise ValueError(f"week must be YYYY-Www (for example 2026-W49), got {week!r}")
    return week


def weekly_seed(model: str, week: str) -> int:
    """Return the deterministic 32-bit blend seed for ``model`` during ``week``.

    Args:
        model: Hugging Face model identifier.
        week: ISO week string ``YYYY-Www``.

    Returns:
        Deterministic unsigned 32-bit integer seed.

    >>> weekly_seed("EleutherAI/pythia-70m", "2026-W49")
    3551955416
    """
    wk = validate_week(week)
    digest = hashlib.sha256(f"{model}\n{wk}".encode()).digest()
    return int.from_bytes(digest[:4])


def _file_name(model: str, week: str) -> str:
    """Return a dot-free JSONL filename so ``corpus.source_path`` never collides on model dots.

    Args:
        model: Hugging Face model identifier.
        week: ISO week string ``YYYY-Www``.

    Returns:
        Safe JSONL filename for ``model`` and ``week``.
    """
    slug = model.replace("/", "--").replace(".", "-")
    return f"{slug}-{validate_week(week)}.jsonl"


def weekly_path(model: str, week: str | None = None, base: Path | None = None) -> Path:
    """Return the local exchange path for ``model``'s weekly corpus.

    Args:
        model: Hugging Face model identifier.
        week: ISO week ``YYYY-Www``; defaults to the current UTC week.
        base: Optional parent folder; defaults to ``exchange/weekly``.

    Returns:
        Path to the weekly corpus JSONL file.

    >>> str(weekly_path("Qwen/Qwen2.5-0.5B", "2026-W49"))
    'exchange/weekly/Qwen--Qwen2-5-0-5B-2026-W49.jsonl'
    """
    wk = iso_week() if week is None else validate_week(week)
    folder = Path(DEFAULT_EXCHANGE_DIR) / "weekly" if base is None else base
    return folder / _file_name(model, wk)


def cache_path(model: str, week: str) -> Path | None:
    """Return the shared machine-wide cache path for ``model``'s weekly corpus, or None if off.

    Args:
        model: Hugging Face model identifier.
        week: ISO week string ``YYYY-Www``.

    Returns:
        Path under ``$OPENINTERPRETABILITY_WEEKLY_CORPORA`` (or ``<cache>/weekly-corpora``),
        or ``None`` when the cache is disabled.

    >>> import os
    >>> os.environ[ENV] = "off"
    >>> cache_path("EleutherAI/pythia-70m", "2026-W49") is None
    True
    >>> del os.environ[ENV]
    """
    wk = validate_week(week)
    root = cache_root(ENV, "weekly-corpora")
    return root / _file_name(model, wk) if root else None


def _valid_weekly(path: Path, expected_seed: int, week: str) -> CorpusSource | None:
    """Return the sidecar when ``path`` exists, hashes cleanly, and matches ``week`` and seed.

    Args:
        path: Candidate corpus JSONL path.
        expected_seed: Expected deterministic weekly seed.
        week: Expected ISO week string ``YYYY-Www``.

    Returns:
        The matching :class:`CorpusSource`, or ``None`` when absent or mismatched.
    """
    if not path.exists():
        return None
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    source = load_source(path, sha)
    if source is not None and source.corpus_week == week and source.seed == expected_seed:
        return source
    return None


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy a corpus and its sidecar atomically so parallel workers never see partial writes.

    Args:
        src: Existing source corpus JSONL path with matching sidecar.
        dst: Destination corpus JSONL path.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    token = f"tmp-{os.getpid()}-{secrets.token_hex()}"
    tmp_corpus = dst.parent / f"{token}.jsonl"
    tmp_sidecar = source_path(tmp_corpus)
    tmp_corpus.write_bytes(src.read_bytes())
    tmp_sidecar.write_bytes(source_path(src).read_bytes())
    os.replace(tmp_corpus, dst)
    os.replace(tmp_sidecar, source_path(dst))


def ensure_weekly_corpus(
    model: str,
    out: Path,
    *,
    week: str | None = None,
    dataset: str = DEFAULT_DATASET,
    documents: int = 500,
    max_chars: int = 3000,
    ascii: bool = False,
) -> tuple[CorpusSource, bool]:
    """Build or reuse ``model``'s shared weekly corpus at ``out``.

    Reuses ``out`` when it already matches ``week`` and ``weekly_seed(model, week)``. Otherwise
    copies from the shared weekly cache (:func:`cache_path`) if populated, or builds the blend
    once and populates both ``out`` and the shared cache.

    Args:
        model: Hugging Face model identifier.
        out: Target JSONL path to write or reuse.
        week: ISO week ``YYYY-Www``; defaults to the current UTC week.
        dataset: Blend name or alias; defaults to :data:`DEFAULT_DATASET`.
        documents: Number of documents to sample.
        max_chars: Character cap per document.
        ascii: Whether to escape non-ASCII characters in JSONL.

    Returns:
        Tuple ``(source, reused)`` where ``reused`` is True on a local or cache hit.

    >>> from openinterpretability.corpora.corpus import write_corpus
    >>> p = getfixture("tmp_path") / "EleutherAI--pythia-70m-2026-W49.jsonl"
    >>> s = weekly_seed("EleutherAI/pythia-70m", "2026-W49")
    >>> _ = write_corpus(
    ...     ["hi"], p, dataset="mixed-v1", files="f", seed=s, max_chars=3000,
    ...     corpus_week="2026-W49",
    ... )
    >>> src, reused = ensure_weekly_corpus("EleutherAI/pythia-70m", p, week="2026-W49")
    >>> src.corpus_week, reused
    ('2026-W49', True)
    """
    wk = iso_week() if week is None else validate_week(week)
    seed = weekly_seed(model, wk)
    if (existing := _valid_weekly(out, seed, wk)) is not None:
        return existing, True
    cached = cache_path(model, wk)
    if cached is not None and (hit := _valid_weekly(cached, seed, wk)) is not None:
        _atomic_copy(cached, out)
        return hit, True
    # Build into a unique temp file before atomic replace so parallel draws never read a partial.
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f"tmp-{os.getpid()}-{secrets.token_hex()}.jsonl"
    source = build_blend(
        dataset,
        tmp,
        documents=documents,
        seed=seed,
        max_chars=max_chars,
        ascii=ascii,
        corpus_week=wk,
    )
    os.replace(tmp, out)
    os.replace(source_path(tmp), source_path(out))
    if cached is not None and cached.resolve() != out.resolve():
        _atomic_copy(out, cached)
    return source, False
