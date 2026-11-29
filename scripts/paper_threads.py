"""A paper that publishes has its X thread, unless its X post went out already (#7505).

The deploy posts a published paper to X once. It posts a thread when the paper has a
``thread.yaml``, and one post when it has none (``docs/posts.md``, *The thread on X*). Then
the deploy records the post's URL as ``x_url`` in ``media/social.json`` (#5840). So a
published paper with no ``x_url`` posts at the next deploy, and it needs its thread first.
``scripts/papers.py check`` runs :func:`problems` on each published paper. That covers a
paper that a pull request publishes. The PR's tree already shows it published, and the
deploy hasn't posted it yet.
"""

from __future__ import annotations

import json
from pathlib import Path

PROBLEM = (
    "published with no thread.yaml, and not yet posted to X, so it would post as one post: "
    "write its thread (docs/posts.md, The thread on X) and run scripts/social_images.py"
)


def posted(folder: Path) -> bool:
    """Whether the deploy has posted the paper at ``folder`` to X: its ``x_url``.

    Args:
        folder: The paper's folder.

    Returns:
        True when ``media/social.json`` records an ``x_url``.

    >>> posted(Path("no/such/paper"))
    False
    """
    path = folder / "media" / "social.json"
    return path.exists() and bool(json.loads(path.read_text(encoding="utf-8")).get("x_url"))


def problems(folder: Path) -> list[str]:
    """The problem of a published paper with no thread that hasn't posted yet, if it is one.

    Args:
        folder: A published paper's folder.

    Returns:
        :data:`PROBLEM` in a list, or an empty list.

    >>> problems(Path("no/such/paper")) == [PROBLEM]
    True
    """
    return [] if (folder / "thread.yaml").exists() or posted(folder) else [PROBLEM]
