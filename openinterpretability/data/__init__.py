"""Data files shipped with the package: the built-in sample corpus."""

from importlib.resources import files


def sample_corpus() -> list[str]:
    """Return the built-in sample corpus for quick scans.

    Use ``--corpus`` for real audits.

    Returns:
        Non-empty lines stripped from ``sample_corpus.txt``.

    Examples:
        >>> texts = sample_corpus()
        >>> len(texts) > 0 and texts[0].startswith("The capital of France")
        True
    """
    text = files(__name__).joinpath("sample_corpus.txt").read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip()]
