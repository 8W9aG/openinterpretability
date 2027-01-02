"""Sister heads on a head's page and in the model page's graph (#7683).

The rows come from ``docs/analyses/sister-heads.jsonl``
(:mod:`openinterpretability.crossmodel.head_sisters`). A *sister* is a mutual best match above the
rotated reference (``HeadSisterRow.sister``). Only poles have sister-match pages, because only a
pole has sister studies. So a head links to its sister's head page.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from openinterpretability.builder.hrefs import head_href
from openinterpretability.crossmodel.head_sisters import HeadSisterRow

__all__ = ["by_source", "head_page_href", "head_sister_view"]


def by_source(rows: Sequence[HeadSisterRow]) -> dict[str, list[HeadSisterRow]]:
    """The rows grouped by source head, as :func:`.sisters.load_rows` groups pole rows.

    Args:
        rows: Head rows, from :func:`load_rows`.

    Returns:
        ``{source head's slug: its rows}``, in the order of ``rows``.

    >>> a, b = (HeadSisterRow.model_construct(slug=s) for s in ("m/L0/H1", "m/L0/H1"))
    >>> by_source([a, b]) == {"m/L0/H1": [a, b]}
    True
    """
    out: dict[str, list[HeadSisterRow]] = defaultdict(list)
    for row in rows:
        out[row.slug].append(row)
    return dict(out)


def head_page_href(slug: str) -> str:
    """The page of the head that ``slug`` names.

    Args:
        slug: A head's slug, ``model/L<layer>/H<head>``.

    Returns:
        The page's path from the site's root.

    >>> head_page_href("org--m/L3/H7")
    'models/org--m/L3/H7.html'
    """
    model, layer, head = slug.split("/")
    return head_href(model, int(layer[1:]), int(head[1:]))


def head_sister_view(model_slug_: str, node, rows: dict, studied: set) -> dict | None:
    """The sister heads of one head, for its page (#7683).

    Args:
        model_slug_: The head's model, as a slug.
        node: The head's unit node (``builder.registry.tree.UnitNode``).
        rows: Head rows by source head (:func:`by_source`).
        studied: The unit pages that the site has.

    Returns:
        ``{"rows": ..., "named_by": ...}``, or None when no row names the head. Each of
        ``rows`` is one of the head's own rows with its matches. Each of ``named_by`` is a
        row of another model's head that has this head among its matches. Each head links
        to its page when the site has one.

    >>> from types import SimpleNamespace as NS
    >>> head_sister_view("m", NS(is_head=True, layer=0, idx=1), {}, set()) is None
    True
    """
    if not node.is_head:
        return None
    slug = f"{model_slug_}/L{node.layer}/H{node.idx}"

    def page(s: str) -> str | None:
        """The page of head ``s`` when the site has one, else None.

        Args:
            s: A head's slug.
        """
        href = head_page_href(s)
        return href if href in studied else None

    own = []
    for row in rows.get(slug, []):
        matches = [{"m": m, "href": page(m.slug(row.other)), "mutual": m.back_slug == slug}
                   for m in row.matches]  # fmt: skip
        sister = row.sister and row.sister.slug(row.other)
        own.append({"row": row, "matches": matches, "sister": sister,
                    "sister_href": sister and page(sister)})  # fmt: skip
    named_by = []
    for row in (r for rs in rows.values() for r in rs):
        m = next((m for m in row.matches if m.slug(row.other) == slug), None)
        if m is not None:
            sister = row.sister is not None and row.sister.slug(row.other) == slug
            named_by.append({"row": row, "m": m, "href": page(row.slug), "sister": sister})
    return {"rows": own, "named_by": named_by} if own or named_by else None
