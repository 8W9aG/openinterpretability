"""The chance that a unit's next experiment ends VERIFIED, from the registry's history (#7393).

``explain --run`` ranks its targets by expected gain: a target's coverage gain times this
chance. The chance comes from how often a next attempt verified across the registry, in
the same stratum. A stratum is the unit's family (neuron pole, head, or other) and what
came before the attempt:

- ``first``: no attempt yet;
- ``near``: a last attempt with a balanced accuracy of at least :data:`NEAR`;
- ``far``: a last attempt below it, or with no balanced accuracy.

Before the #7005 pilot, the attempt count told little. A neuron's next attempt verified at
0.25, 0.23, 0.23 and 0.28 on attempts 1 to 4. The last score told much more: 39% after
a near miss, against 20% after a far one. So the strata use the last score, not the count.

Each unit counts its attempts up to and including its first VERIFIED. Each rate is
smoothed toward its family's overall rate, with a Beta prior of weight :data:`PRIOR_WEIGHT`.
The chance is never below :data:`FLOOR`, so a target with a large gain is still tried.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

NEAR = 0.8  # a last balanced accuracy at or above this is a near miss
PRIOR_WEIGHT = 5.0  # pseudo-attempts at the family's overall rate, in each stratum
FLOOR = 0.1  # the lowest chance a target gets, so that a large gain is still tried


def family(slug: str) -> str:
    """The family of the unit at ``slug``: ``neuron``, ``head`` or ``other``.

    Args:
        slug: A unit's slug, as its identifier gives it.

    Returns:
        The family.

    >>> family("EleutherAI--pythia-70m/L4/N1167-positive"), family("m/L2/H5"), family("m/L3/S0a")
    ('neuron', 'head', 'other')
    """
    last = slug.split("/")[-1]
    if last[:1] == "N" and last.endswith(("-positive", "-negative")):
        return "neuron"
    return "head" if last[:1] == "H" and last[1:].isdigit() else "other"


def before(history) -> str:
    """The stratum of the next attempt after ``history``: ``first``, ``near`` or ``far``.

    Args:
        history: ``(status, balanced accuracy)`` of each attempt so far, oldest first.

    Returns:
        The stratum.

    >>> before([]), before([("NEEDS_REVISION", 0.82)]), before([("REJECTED", None)])
    ('first', 'near', 'far')
    """
    if not history:
        return "first"
    accuracy = history[-1][1]
    return "near" if accuracy is not None and accuracy >= NEAR else "far"


@dataclass
class VerifyOdds:
    """The rate at which a next attempt verified, by family and stratum."""

    verified: Counter = field(default_factory=Counter)  # (family, stratum) → attempts that did
    attempts: Counter = field(default_factory=Counter)  # (family, stratum) → attempts

    @classmethod
    def from_states(cls, states: dict) -> VerifyOdds:
        """Count every unit's attempts up to its first VERIFIED.

        Args:
            states: The planner's states (``planner.load_states``), by slug.

        Returns:
            The counts.

        >>> from types import SimpleNamespace as S
        >>> odds = VerifyOdds.from_states({"m/L1/H2": S(history=[("NEEDS_REVISION", 0.9),
        ...     ("VERIFIED", 1.0), ("NEEDS_REVISION", 0.5)])})
        >>> sorted(odds.attempts.items()), sorted(odds.verified.items())
        ([(('head', 'first'), 1), (('head', 'near'), 1)], [(('head', 'near'), 1)])
        """
        odds = cls()
        for slug, state in states.items():
            fam = family(slug)
            for k, (status, _) in enumerate(state.history):
                key = (fam, before(state.history[:k]))
                odds.attempts[key] += 1
                if status == "VERIFIED":
                    odds.verified[key] += 1
                    break
        return odds

    def rate(self, fam: str, stratum: str) -> float:
        """The smoothed rate of a next attempt that verified, in one stratum.

        Args:
            fam: The family.
            stratum: ``first``, ``near`` or ``far``.

        Returns:
            The rate, smoothed toward the family's rate, and 0.5 for a family with no data.

        >>> odds = VerifyOdds(Counter({("head", "near"): 4}), Counter({("head", "near"): 5,
        ...     ("head", "far"): 5}))
        >>> round(odds.rate("head", "near"), 3), round(odds.rate("head", "far"), 3)
        (0.6, 0.2)
        >>> odds.rate("neuron", "first")
        0.5
        """
        done = sum(n for (f, _), n in self.verified.items() if f == fam)
        tried = sum(n for (f, _), n in self.attempts.items() if f == fam)
        base = done / tried if tried else 0.5
        key = (fam, stratum)
        return (self.verified[key] + PRIOR_WEIGHT * base) / (self.attempts[key] + PRIOR_WEIGHT)

    def chance(self, slug: str, state) -> float:
        """The chance that the next experiment on ``slug`` ends VERIFIED, at least :data:`FLOOR`.

        Args:
            slug: The unit's slug.
            state: Its planner state, or None for an unstudied unit.

        Returns:
            The chance.

        >>> VerifyOdds().chance("m/L1/H2", None)
        0.5
        """
        history = state.history if state is not None else []
        return max(FLOOR, self.rate(family(slug), before(history)))
