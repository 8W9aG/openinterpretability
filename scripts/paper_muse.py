"""Open the Muse issue of each paper that a deploy posted to X (#7538).

The deploy posts a paper to X once it is published and live. Then its ``x-links`` job runs
``papers.py muse-posted x-posted.json``. That opens the issue that asks Muse to post the
paper to alphaXiv (``docs/muse.md``). So the release doesn't have to find the paper.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from labinacan.social.links import folder_of


def muse_posted(posted: Path, open_issue: Callable[[str], str]) -> list[str]:
    """Open the Muse issue of each paper in a deploy's ``x-posted.json``.

    A site post isn't a paper, and gets no issue.

    Args:
        posted: The ``x-posted.json`` that ``social post --record`` wrote.
        open_issue: Opens the issue of the paper with this slug, and returns a line: the
            issue's URL, or the line that says it is open already.

    Returns:
        The line of each paper, in the file's order.
    """
    lines = []
    for row in json.loads(posted.read_text(encoding="utf-8")):
        folder = folder_of(row["entry"])
        if folder is not None and folder.parent.name == "papers":  # not a site post
            lines.append(open_issue(folder.name))
    return lines
