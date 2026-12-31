"""What the fix pages and the patch pages both say about a record (#15079).

A fix and a patch are signed in the same way, and both hold an interference summary.
"""

from __future__ import annotations

from pathlib import Path


def scalars_of(summary: dict | None) -> list[tuple[str, object]]:
    """The plain values of an interference summary, by key. The patch page uses it too.

    Args:
        summary: The ``interference`` part of a fix or of a patch's evidence, or None.

    Returns:
        The values that are numbers, strings or booleans.

    Examples:
        >>> scalars_of({"kl": 0.1, "a": "x", "rows": [1]}), scalars_of(None)
        ([('a', 'x'), ('kl', 0.1)], [])
    """
    found = summary or {}
    return sorted((k, v) for k, v in found.items() if isinstance(v, int | float | str | bool))


def signers_of(path: Path) -> str:
    """The text of the allowed-signers file at ``path``, or "" when there is none.

    Args:
        path: The allowed-signers file next to the wiki.

    Returns:
        The file's text, or an empty string.

    Examples:
        >>> signers_of(Path("no-such-file"))
        ''
    """
    return path.read_text(encoding="utf-8") if path.exists() else ""


def signature_of(path: Path, signers: str) -> str:
    """What the fix page says about the signature of the record at ``path`` (#13618).

    Args:
        path: The fix record's file.
        signers: The text of the allowed-signers file.

    Returns:
        ``"Signed by <principal>"``, ``"Unsigned"`` with no ``.sig`` file, or ``"Signature
        not trusted"`` when the signature doesn't verify now.

    Examples:
        >>> signature_of(Path("no-such-record.json"), "")
        'Unsigned'
    """
    from openinterpretability.checking.signing import SignatureError, verify_record

    try:
        signer = verify_record(path, signers)
    except SignatureError:
        return "Signature not trusted"
    return f"Signed by {signer}" if signer else "Unsigned"
