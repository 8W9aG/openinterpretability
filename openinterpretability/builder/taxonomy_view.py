"""The About page's view of the taxonomy (:mod:`openinterpretability.core.taxonomy`, #3703)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from markupsafe import Markup, escape

from openinterpretability.core.taxonomy import TAXONOMY, Concept

_CODE = re.compile(r"`([^`]+)`")
_ISSUE = re.compile(r"#(\d+)")
_TOKEN = re.compile(r"(`[^`]+`|#\d+)")


@dataclass(frozen=True)
class ConceptView:
    """One row of the About page's taxonomy table."""

    concept: Concept
    sister: Markup  # the sister text, with code and issue links


def inline(text: str, repo_url: str) -> Markup:
    """``text`` as HTML: backticked spans as code, and ``#N`` as a link to issue N.

    Every piece of ``text`` is escaped, so no part of it can add markup of its own.

    Args:
        text: Plain taxonomy text that may contain inline code spans and ``#N`` references.
        repo_url: The repository URL, with no trailing slash, for issue links.

    Returns:
        Escaped HTML markup with backticked code spans and issue links.

    Examples:
        >>> str(inline("`x` #4", "https://x.org"))
        '<code>x</code> <a class="underline underline-offset-2" href="https://x.org/issues/4">#4</a>'
    """
    code = Markup("<code>{}</code>")
    link = Markup('<a class="underline underline-offset-2" href="{}/issues/{}">#{}</a>')
    parts = []
    for piece in _TOKEN.split(text):
        if _CODE.fullmatch(piece):
            parts.append(code.format(piece[1:-1]))
        elif _ISSUE.fullmatch(piece):
            parts.append(link.format(repo_url, piece[1:], piece[1:]))
        else:
            parts.append(escape(piece))
    return Markup("").join(parts)


def taxonomy_rows(repo_url: str) -> list[ConceptView]:
    """Each concept of the taxonomy, in its order, for the About page.

    Args:
        repo_url: The repository URL, with no trailing slash, for sister issue links.

    Returns:
        Ordered list of :class:`ConceptView` entries for the About page.

    Examples:
        >>> rows = taxonomy_rows("https://example.org/repo")
        >>> len(rows) == len(TAXONOMY)
        True
    """
    return [ConceptView(c, inline(c.sister, repo_url)) for c in TAXONOMY]
