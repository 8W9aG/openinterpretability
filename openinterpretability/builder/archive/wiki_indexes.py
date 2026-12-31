"""The text of the wiki's indexes, for the repository and for the GitHub Wiki (#3253).

:func:`openinterpretability.builder.archive.wiki.rebuild_indexes` writes the text as the
gitignored ``README.md`` files. :mod:`openinterpretability.builder.archive.github_wiki` rewrites
its links and writes it as wiki pages.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from openinterpretability.builder.archive import wiki
from openinterpretability.builder.archive.wiki import WikiEntry, unit_label
from openinterpretability.core.analysis.draws import ChosenStop, load_stops
from openinterpretability.core.paths import experiments_dir


def index_texts(wiki_dir: Path, entries: Sequence[WikiEntry]) -> dict[Path, str]:
    """The text of each index: the home ``README.md`` and one ``README.md`` for each unit.

    Args:
        wiki_dir: The registry root. The indexes link the pages by their paths under it.
        entries: Every experiment page, newest first. A page's file need not exist.

    Returns:
        The text of each index, by the index's path.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     [p.relative_to(d).as_posix() for p in index_texts(Path(d), [])]
        ['README.md']
    """
    env = wiki._environment()  # through the module, so that a test can replace it
    stops: dict[str, list[ChosenStop]] = {}
    for stop in load_stops(wiki_dir):
        stops.setdefault(stop.identifier.slug, []).append(stop)

    # One index for each unit with an experiment, then the home, which counts them all.
    by_neuron: dict[str, list[WikiEntry]] = {}
    for entry in entries:
        by_neuron.setdefault(entry.meta["slug"], []).append(entry)
    texts = {
        experiments_dir(wiki_dir) / slug / "README.md": wiki._neuron_index(
            env, slug, history, stops.get(slug, [])
        )
        for slug, history in by_neuron.items()
    }

    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry.meta["status"]] = counts.get(entry.meta["status"], 0) + 1
    rows = [
        {
            **e.meta,
            "label": unit_label(e.meta),
            "link": e.path.relative_to(wiki_dir).as_posix(),
            "neuron_link": e.path.parent.relative_to(wiki_dir).as_posix() + "/README.md",
        }
        for e in entries
    ]
    texts[wiki_dir / "README.md"] = env.get_template("index.md").render(
        rows=rows,
        counts=counts,
        neurons=len(by_neuron),
        unindexed_stops=wiki._unindexed_stops(stops, by_neuron),
    )
    return texts
