"""Pending experiments: the open experiment PRs, for the home and model pages (issue #3283).

An experiment PR's branch names its unit (``experiment/<model>-L<layer>-<unit>[-pole][-kind]``,
``choose-next-experiment``). A follow-up's branch ends in its draw's time
(``draw_steps.claim_branch``). :func:`open_experiments` lists the open ones with ``gh``.
Only PRs from this repository are listed, as for the planner's claims
(:mod:`openinterpretability.planning.planner_claims`). Anyone can open a fork PR, and its title is
free text. The build lists them only when asked (``open-interpretability build``), so tests and
offline builds never call GitHub. When ``$OPENINTERPRETABILITY_PENDING_FILE`` names a JSON
file of PRs, in ``gh pr list --json`` form, the list comes from that file instead. The
sample site uses it, so the accessibility check sees the pending table (#5429).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Set
from dataclasses import dataclass, replace
from pathlib import Path

from labinacan.site.github import open_prs

PENDING_FILE_ENV = "OPENINTERPRETABILITY_PENDING_FILE"  # a JSON file of PRs, in place of gh

BRANCH = re.compile(
    r"^experiment/(?P<model>.+?)-L(?P<layer>\d+)-(?P<unit>[NHFS][0-9a-z]+)"
    r"(?:-(?P<pole>positive|negative))?(?:-(?P<kind>[a-z][a-z_-]*))?(?:-\d{10})?$"
)


@dataclass(frozen=True)
class Pending:
    """One open experiment PR."""

    number: int
    url: str
    model_slug: str
    layer: int
    unit: str  # N12, H3, F40 or S…
    pole: str | None
    kind: str  # explore, reevaluate, revise, …
    draft: bool
    opened: str  # ISO date
    has_page: bool = False  # the site has the unit's page (with_pages, #6659)

    @property
    def unit_href(self) -> str:
        """The unit's page under ``models/``, as the site names it.

        Examples:
            >>> p = Pending(1, "https://example.org/1", "gpt2", 2, "N5", "positive", "explore",
            ...             False, "2026-11-01")
            >>> p.unit_href
            'models/gpt2/L2/N5.html'
        """
        return f"models/{self.model_slug}/L{self.layer}/{self.unit}.html"


def with_pages(pending: Iterable[Pending], pages: Set[str]) -> list[Pending]:
    """The pending experiments, each marked with whether ``pages`` holds its unit's page.

    A unit with no record on ``main`` has no page yet, so its row must not link one (#6659).

    Args:
        pending: The open experiment PRs, from :func:`open_experiments`.
        pages: The unit pages that the build writes, such as ``models/<slug>/L1/N981.html``.

    Returns:
        A copy of each PR, in the same order, with ``has_page`` set.

    Examples:
        >>> p = Pending(1, "https://example.org/1", "gpt2", 2, "N5", "positive", "explore",
        ...             False, "2026-11-01")
        >>> with_pages([p], {"models/gpt2/L2/N5.html"})[0].has_page
        True
    """
    return [replace(p, has_page=p.unit_href in pages) for p in pending]


def parse(pr: dict) -> Pending | None:
    """A PR from ``gh pr list --json``, or None if its branch names no unit.

    Args:
        pr: One pull-request dictionary returned by ``gh pr list --json``.

    Returns:
        Parsed :class:`Pending` record for a local experiment branch, or None.

    Examples:
        >>> pr = {"number": 7, "url": "https://example.org/7",
        ...       "headRefName": "experiment/gpt2-L1-N4-positive",
        ...       "isCrossRepository": False, "isDraft": False,
        ...       "createdAt": "2026-11-02T10:00:00Z"}
        >>> item = parse(pr)
        >>> (item.model_slug, item.layer, item.unit, item.pole, item.kind)
        ('gpt2', 1, 'N4', 'positive', 'explore')
    """
    found = BRANCH.match(str(pr.get("headRefName")))
    if found is None or pr.get("isCrossRepository", True):
        return None
    return Pending(
        number=pr["number"], url=pr["url"], model_slug=found["model"],
        layer=int(found["layer"]), unit=found["unit"].upper()[:1] + found["unit"][1:],
        pole=found["pole"], kind=found["kind"] or "explore", draft=bool(pr.get("isDraft")),
        opened=pr.get("createdAt", "")[:10],
    )  # fmt: skip


def open_experiments() -> list[Pending]:
    """The open experiment PRs of this repository, newest first; empty without ``gh``.

    ``$OPENINTERPRETABILITY_PENDING_FILE``, when set, names a JSON file of PRs to read instead.

    Returns:
        Open experiment PRs sorted from newest to oldest, or an empty list without ``gh``.
    """
    fields = "number,url,headRefName,isCrossRepository,isDraft,createdAt"
    path = os.environ.get(PENDING_FILE_ENV)
    # labinacan.site.github lists none without gh (#6628)
    prs = json.loads(Path(path).read_text()) if path else open_prs(fields)
    found = [p for p in map(parse, prs) if p is not None]
    return sorted(found, key=lambda p: (p.opened, p.number), reverse=True)
