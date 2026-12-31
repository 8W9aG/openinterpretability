"""Hold less of each slim record during a site build (#4805).

Some parts of a slim record (:mod:`~openinterpretability.builder.archive.slim`) took memory that no
page needs:

- **Wiring.** Circuits join two units that both have pages
  (:func:`~openinterpretability.builder.registry.circuits.circuit_edges`). More than half of the
  edges lead to a unit with no page. A unit's own page shows those edges too, but it loads
  its record in full. The remaining edges stay as JSON until the circuit builder
  reads them, one experiment at a time.
- **Corpus sources.** Many records scanned the same corpus, and each held its own copy of
  the corpus's source.
- **Unread fields** (:data:`UNREAD`). No page, export or feed of the build reads them from
  a slim record. The exported ``record_json`` comes from the record in full.
- **Probe results** (``verdict.adversarial_test_results``). A unit's pages load the record in
  full (``slim.full_records``). Elsewhere, the build reads only three things from them, and
  :mod:`~openinterpretability.builder.registry.probe_facts` makes these. The archive keeps
  them in ``BuildArchive.facts``.

:class:`BuildArchive` removes those edges, shares the equal sources, and empties the unread
fields and the probe results as each record loads. So the next record uses the memory
again. This is not in ``slim.py``, because the disk cache of slim records makes every row
again when that file changes (``slim_cache.fingerprint``). The cache keeps each record as
``slim.py`` makes it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from openinterpretability.builder.archive.packed_record import PackedRecord
from openinterpretability.builder.archive.slim import SlimArchive
from openinterpretability.builder.archive.wiki import experiments_dir
from openinterpretability.builder.registry.probe_facts import ProbeFacts, probe_facts

if TYPE_CHECKING:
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
    """A :class:`~openinterpretability.builder.archive.slim.SlimArchive` that trims records more.

    Args:
        errata: The loaded errata used to check whether a record must stay in full.
        units: The units that can have a page (:func:`archived_units`).
    """

    def __init__(self, errata: Sequence[Erratum], units: set[Unit]):
        super().__init__(errata)
        self.units = units
        self.wiring: dict[int, tuple[str, ...]] = {}
        self.sources: dict[str, CorpusSource] = {}  # by JSON: a blend is not hashable
        # By id() of each slim record, as SlimArchive.claims. Not on SlimArchive: a change to
        # slim.py makes the disk cache parse every record again (slim_cache.fingerprint).
        self.facts: dict[int, ProbeFacts] = {}

    compact = False

    def _retain(self, held: AuditRecord) -> AuditRecord | PackedRecord:
        """Move the archive's keys to the packed record if this build packs its records.

        Args:
            held: A record after the disk cache has stored it.
        """
        self.settle(held)
        if not self.compact or id(held) not in self.paths:
            return held
        packed = PackedRecord.pack(held)
        for index in (self.paths, self.claims, self.wiring, self.facts):
            index[id(packed)] = index.pop(id(held))
        return packed

    def settle(self, held: AuditRecord) -> None:
        """Trim ``held`` in place, after the disk cache has kept it as it was.

        It keeps the facts of ``held``'s probe results (:attr:`facts`) before it empties them.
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
            >>> probe = Box(kind="hard_negative", prompt="p", passed=True, measured=True,
            ...             expected_active=False)
            >>> verdict = Box(wiring=None, policy=None, adversarial_test_results=[probe])
            >>> held = Box(submission=submission, verdict=verdict)
            >>> archive.paths[id(held)] = Path("a.json")
            >>> archive.settle(held)
            >>> packed, = archive.wiring[id(held)]
            >>> kept = Wiring.model_validate_json(packed)
            >>> [edge.index for edge in kept.upstream_neurons], submission.self_check
            ([8], None)
            >>> verdict.adversarial_test_results, archive.facts[id(held)].tests
            ([], (1, 1))
        """
        if id(held) not in self.paths:
            return
        slug = held.submission.identifier.model_slug
        readings = []
        for part in (held.submission, held.verdict):
            if part.wiring is not None:
                self._trim(part.wiring, slug)
                readings.append(part.wiring.model_dump_json())
                part.__dict__["wiring"] = None
        self.wiring[id(held)] = tuple(readings)
        self.facts[id(held)] = probe_facts(held)
        # The models are frozen. The build reads the probe results only through the facts.
        held.verdict.__dict__["adversarial_test_results"] = []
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
