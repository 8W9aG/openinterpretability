"""The small pieces of a wiki page's text: its front matter, a unit's label and the home link.

:mod:`openinterpretability.builder.archive.wiki` writes the pages and exports every name here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from openinterpretability.core.paths import experiments_dir
from openinterpretability.core.schemas import AuditRecord


@dataclass(frozen=True)
class WikiEntry:
    """One experiment page and its front matter."""

    path: Path
    meta: dict


def unit_label(meta: dict) -> str:
    """``L3/N7+``, ``L5/H1``, ``L8/F40 (dictionary)`` or ``L2/S…``, from front matter.

    Args:
        meta: Front-matter mapping holding the unit's layer and kind fields.

    Returns:
        The label.

    Examples:
        >>> unit_label({"layer": 3, "neuron": 7, "pole": "positive"})
        'L3/N7+'
        >>> unit_label({"layer": 5, "head": 1})
        'L5/H1'
    """
    if "head" in meta:
        return f"L{meta['layer']}/H{meta['head']}"
    if "feature" in meta:
        return f"L{meta['layer']}/F{meta['feature']} ({meta['dictionary']})"
    if "superposition" in meta:
        return f"L{meta['layer']}/S{meta['superposition']}"
    return f"L{meta['layer']}/N{meta['neuron']}{'+' if meta['pole'] == 'positive' else '−'}"


def home_link(slug: str) -> str:
    """The wiki home's README from a unit's directory, ``experiments/<slug>``.

    Args:
        slug: Unit path relative to ``experiments/``.

    Returns:
        The relative link.

    Examples:
        >>> home_link("m/L3/N7-positive")
        '../../../../README.md'
    """
    return "../" * (len(slug.split("/")) + 1) + "README.md"


def front_matter(text: str) -> dict:
    r"""The front matter at the start of a page's text.

    Args:
        text: The page's text.

    Returns:
        The front matter's keys and values; empty when the page has none.

    Examples:
        >>> front_matter('---\nlayer: 3\npole: "positive"\n---\n# Title')
        {'layer': 3, 'pole': 'positive'}
    """
    lines = text.splitlines()
    if not lines or lines[0] != "---":
        return {}
    meta = {}
    for line in lines[1:]:
        if line == "---":
            break
        key, _, value = line.partition(": ")
        meta[key] = json.loads(value)
    return meta


def neuron_dir(wiki_dir: Path, record: AuditRecord) -> Path:
    """The directory of the record's unit.

    Args:
        wiki_dir: Registry root containing ``experiments/``.
        record: Audit record whose unit slug selects the directory.

    Returns:
        The directory's path.

    Examples:
        >>> from types import SimpleNamespace
        >>> ident = SimpleNamespace(slug="m/L3/N7-positive")
        >>> record = SimpleNamespace(submission=SimpleNamespace(identifier=ident))
        >>> neuron_dir(Path("w"), record).relative_to(experiments_dir("w")).as_posix()
        'm/L3/N7-positive'
    """
    return experiments_dir(wiki_dir) / record.submission.identifier.slug
