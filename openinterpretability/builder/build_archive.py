"""Hold less of each slim record during a site build (#4805).

Some parts of a slim record (:mod:`~openinterpretability.builder.slim`) took memory that no
page needs:

- **Wiring.** Circuits join two units that both have pages
  (:func:`~openinterpretability.builder.circuits.circuit_edges`). More than half of the
  edges lead to a unit with no page. A unit's own page shows those edges too, but it loads
  its record in full.
- **Corpus sources.** Many records scanned the same corpus, and each held its own copy of
  the corpus's source.
- **Unread fields** (:data:`UNREAD`). No page, export or feed of the build reads them from
  a slim record. The exported ``record_json`` comes from the record in full.

:class:`BuildArchive` removes those edges, shares the equal sources and empties the unread
fields as each record loads. So the next record uses the memory again. This is not in
``slim.py``, because the disk cache of slim records makes every row again when that file
changes (``slim_cache.fingerprint``). The cache keeps each record as ``slim.py`` makes it.

A third part is needed only until the export has made its rows: the **probe results**
(``verdict.adversarial_test_results``). The tree reads them for each experiment's
significance and probe reuse, and the export plan counts them. After that, only a unit's
pages read them, and those load the record in full (``slim.full_records``).
:func:`drop_probes` then removes them from each slim record.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.builder.slim import SlimArchive
from openinterpretability.builder.wiki import experiments_dir

if TYPE_CHECKING:
    from openinterpretability.builder.experiment import Experiment
    from openinterpretability.core.corpora import CorpusSource
    from openinterpretability.core.errata import Erratum
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.core.wiring import Wiring

Unit = tuple[str, str, int, int]
"""A neuron or a head: its model's slug, edge kind, layer and index."""

KINDS = {"N": "mlp_neuron", "H": "attn_head"}
"""The edge kind (``WiringEdge.kind``) of each letter that starts a unit's folder name."""

UNREAD = ("self_check", "manifold")
"""The fields of a submission that the build never reads from a slim record."""

UNIT_FOLDER = re.compile(r"([NH])(\d+)(?:-positive|-negative)?")


def archived_units(wiki_dir: Path) -> set[Unit]:
    """Return each neuron and head that has a folder of experiments, read from the paths.

    Args:
        wiki_dir: The registry root that holds ``experiments/``.

    Returns:
        The units. A neuron is there once, for one pole or both.

    Examples:
        >>> wiki = getfixture("tmp_path")
        >>> for unit in ("N7-positive", "N7-negative", "H2", "my-sae@F3"):
        ...     (experiments_dir(wiki) / "org--m" / "L1" / unit).mkdir(parents=True)
        >>> sorted(archived_units(wiki))
        [('org--m', 'attn_head', 1, 2), ('org--m', 'mlp_neuron', 1, 7)]
    """
    units = set()
    for folder in experiments_dir(wiki_dir).glob("*/L*/*"):
        if found := UNIT_FOLDER.fullmatch(folder.name):
            slug, layer = folder.parts[-3], int(folder.parts[-2][1:])
            units.add((slug, KINDS[found[1]], layer, int(found[2])))
    return units


class BuildArchive(SlimArchive):
    """A :class:`~openinterpretability.builder.slim.SlimArchive` that also trims each record.

    Args:
        errata: The loaded errata used to check whether a record must stay in full.
        units: The units that can have a page (:func:`archived_units`).
    """

    def __init__(self, errata: Sequence[Erratum], units: set[Unit]):
        super().__init__(errata)
        self.units = units
        self.sources: dict[str, CorpusSource] = {}  # by JSON: a blend is not hashable

    def settle(self, held: AuditRecord) -> None:
        """Trim ``held`` in place, after the disk cache has kept it as it was.

        A record held in full has no file to load again, so it is not changed.

        Args:
            held: The record that this archive returned for a file.

        Examples:
            >>> from types import SimpleNamespace as Box
            >>> from openinterpretability.core.wiring import Wiring, WiringEdge
            >>> edge = WiringEdge(kind="mlp_neuron", layer=1, index=8, weight=1.0)
            >>> edges = [edge, edge.model_copy(update={"index": 9})]
            >>> wiring = Wiring(method="weights", upstream_neurons=edges, downstream_neurons=[])
            >>> unit = Box(model_slug="m")
            >>> submission = Box(identifier=unit, wiring=wiring, provenance=None,
            ...                  self_check="check", manifold=None)
            >>> archive = BuildArchive([], {("m", "mlp_neuron", 1, 8)})
            >>> held = Box(submission=submission, verdict=Box(wiring=None))
            >>> archive.paths[id(held)] = Path("a.json")
            >>> archive.settle(held)
            >>> [edge.index for edge in wiring.upstream_neurons], submission.self_check
            ([8], None)
        """
        if id(held) not in self.paths:
            return
        slug = held.submission.identifier.model_slug
        for wiring in (held.submission.wiring, held.verdict.wiring):
            if wiring is not None:
                self._trim(wiring, slug)
        for name in UNREAD:
            # The models are frozen. The build reads neither field, so no reading changes.
            held.submission.__dict__[name] = None
        provenance = held.submission.provenance
        if provenance is not None and provenance.corpus_source is not None:
            source = provenance.corpus_source
            # The models are frozen. An equal value in place of itself changes no reading.
            provenance.__dict__["corpus_source"] = self.sources.setdefault(
                source.model_dump_json(), source
            )

    def _trim(self, wiring: Wiring, slug: str) -> None:
        """Remove the edges of ``wiring`` that lead to a unit with no page.

        Args:
            wiring: One reading of a slim record, changed in place.
            slug: The slug of the record's model.
        """
        for edges in (wiring.upstream_neurons, wiring.upstream_heads,
                      wiring.downstream_neurons, wiring.downstream_heads):  # fmt: skip
            if edges:
                edges[:] = [e for e in edges if (slug, e.kind, e.layer, e.index) in self.units]


def drop_probes(experiments: Sequence[Experiment]) -> None:
    """Remove the probe results from each slim record, after the export has made its plan.

    Call this after ``registry_apart.export_apart``. A record held in full (``source`` is
    ``None``) has no file to load again, so it is not changed.

    Args:
        experiments: The site-tree experiments, changed in place.

    Examples:
        >>> from types import SimpleNamespace as Box
        >>> from openinterpretability.builder.experiment import Experiment
        >>> verdict = Box(adversarial_test_results=["probe"])
        >>> verdict.model_copy = lambda update: Box(**(verdict.__dict__ | update))
        >>> record = Box(verdict=verdict)
        >>> record.model_copy = lambda update: Box(**(record.__dict__ | update))
        >>> slim_one = Experiment(record, None, "a", True, source=Path("a.json"))
        >>> full_one = Experiment(record, None, "b", True)
        >>> drop_probes([slim_one, full_one])
        >>> slim_one.record.verdict.adversarial_test_results, full_one.record is record
        ([], True)
    """
    for e in experiments:
        if e.source is not None:
            verdict = e.record.verdict.model_copy(update={"adversarial_test_results": []})
            e.record = e.record.model_copy(update={"verdict": verdict})
