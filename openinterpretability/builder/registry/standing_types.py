"""What a pole's experiments say now, as a value, and the readings that it rests on.

:mod:`openinterpretability.builder.registry.standing` derives it from the experiments and exports
every name here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openinterpretability.core.schemas import UNCONFIRMED

if TYPE_CHECKING:
    from openinterpretability.builder.registry.experiment import Experiment

# Why an experiment does or doesn't count towards its pole's standing, with its label.
ROLES = {
    "current": "counts toward status",
    "remeasured": "re-measured since",
    "outweighed": "outweighed by an independent review",
    "earlier_hypothesis": "earlier hypothesis",
    "contested_hypothesis": "earlier VERIFIED hypothesis, contested by a newer one",
    "standing_hypothesis": "VERIFIED hypothesis that a newer, failed one doesn't overturn",
    "failed_rival": "newer hypothesis that failed, and doesn't overturn the VERIFIED one",
    "unconfirmed_rival": "newer hypothesis that waits for its confirmation review",
    "set_aside": "set aside by an erratum",
}


@dataclass
class Standing:
    """What a pole's experiments say now. Derived, never stored (``pole_standing``)."""

    status: str  # VERIFIED, UNCONFIRMED, NEEDS_REVISION, REJECTED or CONTESTED
    readings: list[Experiment]  # the experiments it rests on: those that agree first, newest first
    # The lead of an earlier VERIFIED hypothesis that a newer, failed one contests (#4654),
    # or that keeps the standing against it (#4900). None when no newer hypothesis failed.
    prior: Experiment | None = None
    exhausted: str | None = None  # why ``next`` draws no new hypothesis on it (#8947)

    @property
    def margin(self) -> float:
        """The lead in score that settles VERIFIED against REJECTED, for the pages (#4900).

        Examples:
            >>> Standing("VERIFIED", []).margin
            0.05
        """
        return SCORE_MARGIN

    @property
    def lead(self) -> Experiment:
        """The newest experiment that the standing rests on.

        Examples:
            >>> Standing("VERIFIED", ["newest", "older"]).lead
            'newest'
        """
        return self.readings[0]

    @property
    def verified(self) -> bool:
        """True when the standing is VERIFIED.

        Examples:
            >>> Standing("VERIFIED", []).verified, Standing("CONTESTED", []).verified
            (True, False)
        """
        return self.status == "VERIFIED"

    @property
    def broad(self) -> bool:
        """True when the standing is VERIFIED and its unit is broad (#4545).

        Examples:
            >>> Standing("REJECTED", []).broad  # only a VERIFIED unit can be broad
            False
        """
        from openinterpretability.core.analysis.explanation import is_broad

        return self.verified and is_broad(self.lead.record.verdict)

    @property
    def contested(self) -> bool:
        """True when the standing is CONTESTED, by an even split or by a newer hypothesis.

        Examples:
            >>> Standing("CONTESTED", []).contested
            True
        """
        return self.status == "CONTESTED"

    @property
    def contested_by_hypothesis(self) -> bool:
        """True when a newer hypothesis failed after an earlier VERIFIED one (#4654).

        Examples:
            >>> Standing("CONTESTED", []).contested_by_hypothesis
            False
            >>> Standing("CONTESTED", [], prior="an earlier lead").contested_by_hypothesis
            True
        """
        return self.contested and self.prior is not None

    @property
    def agreeing(self) -> list[Experiment]:
        """The readings whose verdict is on the side of the standing: VERIFIED or not.

        An UNCONFIRMED standing rests on its one VERIFIED reading.

        Examples:
            >>> from types import SimpleNamespace
            >>> def reading(status, **record):
            ...     verdict = SimpleNamespace(status=status)
            ...     return SimpleNamespace(record=SimpleNamespace(verdict=verdict, **record))
            >>> readings = [reading("VERIFIED"), reading("NEEDS_REVISION")]
            >>> [e.record.verdict.status for e in Standing("VERIFIED", readings).agreeing]
            ['VERIFIED']
        """
        verified = self.status in ("VERIFIED", UNCONFIRMED)
        return [e for e in self.readings if (e.record.verdict.status == "VERIFIED") == verified]

    @property
    def dissent(self) -> int:
        """How many readings the majority outvoted; 0 when all agree or the unit is contested.

        Examples:
            >>> from types import SimpleNamespace
            >>> def reading(status, **record):
            ...     verdict = SimpleNamespace(status=status)
            ...     return SimpleNamespace(record=SimpleNamespace(verdict=verdict, **record))
            >>> Standing("VERIFIED", [reading("VERIFIED"), reading("NEEDS_REVISION")]).dissent
            1
        """
        return 0 if self.contested else len(self.readings) - len(self.agreeing)

    @property
    def self_reviewed(self) -> bool:
        """Only self-reviews back it: an independent review would have outweighed them.

        Examples:
            >>> from types import SimpleNamespace
            >>> def reading(status, **record):
            ...     verdict = SimpleNamespace(status=status)
            ...     return SimpleNamespace(record=SimpleNamespace(verdict=verdict, **record))
            >>> Standing("VERIFIED", [reading("VERIFIED", self_reviewed=True)]).self_reviewed
            True
        """
        return all(e.record.self_reviewed for e in self.readings)

    @property
    def errata(self) -> list:
        """The errata that cover a reading it rests on, each once, in first-seen order.

        Examples:
            >>> from types import SimpleNamespace
            >>> erratum = SimpleNamespace(id="E1")
            >>> reading = SimpleNamespace(errata=[erratum])
            >>> [x.id for x in Standing("VERIFIED", [reading, reading]).errata]
            ['E1']
        """
        return list({x.id: x for e in self.readings for x in e.errata}.values())


def _newest_first(experiments: Sequence[Experiment]) -> list[Experiment]:
    """Return ``experiments`` ordered by verdict timestamp and ID, newest first.

    Args:
        experiments: The experiments to sort.
    """
    return sorted(experiments, key=lambda e: (e.record.verdict.timestamp, e.id), reverse=True)


def _readings(experiments: Sequence[Experiment]) -> list[Experiment]:
    """Return the newest experiment per probe set, newest first.

    A re-measurement (for example, under a newer protocol) replaces the reading that it
    repeats, so it does not count twice.

    Args:
        experiments: The experiments to deduplicate by probe set.
    """
    seen: set[str] = set()
    out = []
    for e in _newest_first(experiments):
        if e.probe_set not in seen:
            seen.add(e.probe_set)
            out.append(e)
    return out


SCORE_MARGIN = 0.05  # a lead in detection score that settles VERIFIED against REJECTED (#4900)
