"""The generality–interference frontier of a fix plan, and its knee (#13180).

Each fix setting is one point. Its generality is the share of unseen failures that it
fixes, so higher is better. Its interference is how much it changes the
model elsewhere, such as the token KL on ordinary text, so lower is better.

The frontier is the set of settings that no other setting beats on both axes. Controls
(arms that test the method, such as a placebo) are never on it. The maintainer chose the
knee rule on 2026-12-13. First, each axis is scaled by the frontier's range. Then the knee
is the frontier point farthest from the straight line between the frontier's two ends.
Only points above the line, on the side of more generality, count.

The planner chooses with a floor, which the maintainer chose on 2026-12-13 after the first
full plan. Its knee fixed only 37% of the failures. Of the frontier points whose generality
reaches :data:`FLOOR`, the planner chooses the one with the least interference. When no
point reaches the floor, it chooses the knee.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

FLOOR = 0.8  # the campaign's target share of fixed failures (#5220, #7005)


@dataclass(frozen=True)
class Point:
    """One fix setting on the plot.

    Attributes:
        name: The setting, such as ``B-r1-mu1``.
        generality: The share of the unseen failures that it fixes. Higher is better.
        interference: How much it changes the model elsewhere. Lower is better.
        control: True for an arm that tests the method. A control is never chosen.
    """

    name: str
    generality: float
    interference: float
    control: bool = False


def dominates(a: Point, b: Point) -> bool:
    """Whether ``a`` dominates ``b``.

    Args:
        a: The first point.
        b: The second point.

    Returns:
        True when ``a`` is at least as good as ``b`` on both axes and better on one.

    Examples:
        >>> dominates(Point("a", 0.9, 0.1), Point("b", 0.8, 0.1))
        True
        >>> dominates(Point("a", 0.9, 0.1), Point("b", 0.9, 0.1))
        False
        >>> dominates(Point("a", 0.9, 0.2), Point("b", 0.8, 0.1))
        False
    """
    if a.generality < b.generality or a.interference > b.interference:
        return False
    return a.generality > b.generality or a.interference < b.interference


def pareto(points: list[Point]) -> list[Point]:
    """The points that are not controls and that no other such point dominates.

    Two equal points both stay.

    Args:
        points: The settings.

    Returns:
        The frontier, sorted by interference, the lowest first.

    Examples:
        >>> ps = [Point("a", 0.5, 0.01), Point("b", 0.9, 0.05), Point("c", 0.6, 0.06),
        ...       Point("p", 1.0, 0.0, control=True)]
        >>> [p.name for p in pareto(ps)]
        ['a', 'b']
    """
    choices = [p for p in points if not p.control]
    front = [p for p in choices if not any(dominates(q, p) for q in choices)]
    # Two frontier points with equal interference have equal generality, else one dominates.
    return sorted(front, key=lambda p: (p.interference, p.name))


def knee(front: list[Point]) -> Point | None:
    """The frontier point farthest from the line between the frontier's two ends.

    Each axis is first divided by its range on the frontier, so that the two axes count
    the same. Only the distance on the side of more generality counts. A point below the
    line gives less generality for its interference than the line does, so it is not a
    knee. When points tie, the one with the lower interference wins, because it is the
    gentler fix. With one or two points, or with no point above the line, that rule
    chooses the lowest interference.

    Args:
        front: The frontier, sorted by interference as :func:`pareto` gives it.

    Returns:
        The knee, or None when the frontier is empty.

    Examples:
        >>> front = [Point("a", 0.5, 0.0), Point("b", 0.9, 0.1), Point("c", 1.0, 1.0)]
        >>> knee(front).name
        'b'
        >>> knee([Point("a", 0.5, 0.0), Point("c", 1.0, 1.0)]).name
        'a'
        >>> knee([]) is None
        True
    """
    if not front:
        return None
    # The frontier rises in both axes, so its first and last points are the chord's ends.
    first, last = front[0], front[-1]
    # Scaled by the ranges, the chord is the diagonal. A point's height above it is then its
    # scaled generality minus its scaled interference. Both are measured from the first end,
    # so that each end's height is exactly 0 and two ends tie without rounding error. A flat
    # axis gives every point the same value, so any divisor but 0 works.
    g_range = (last.generality - first.generality) or 1.0  # pragma: no mutate, equivalent
    i_range = (last.interference - first.interference) or 1.0  # pragma: no mutate, equivalent

    def height(p: Point) -> float:
        """How far ``p`` is above the chord, up to a positive factor.

        Args:
            p: A frontier point.

        Returns:
            The height. A higher value is farther above the chord.
        """
        return (p.generality - first.generality) / g_range - (
            p.interference - first.interference
        ) / i_range

    best = max(height(p) for p in front)
    return next(p for p in front if height(p) == best)


def pick(front: list[Point], floor: float = FLOOR) -> Point | None:
    """The frontier point that the planner chooses.

    Args:
        front: The frontier, sorted by interference as :func:`pareto` gives it.
        floor: The least generality that a chosen point must have.

    Returns:
        The point with the least interference whose generality is at least ``floor``.
        With no such point, the :func:`knee`. None when the frontier is empty.

    Examples:
        >>> front = [Point("a", 0.4, 0.001), Point("b", 0.9, 0.03), Point("c", 0.95, 0.04)]
        >>> pick(front).name, pick(front, floor=0.92).name, pick(front, floor=0.99).name
        ('b', 'c', 'b')
    """
    return next((p for p in front if p.generality >= floor), None) or knee(front)


def points(rows: list[dict]) -> list[Point]:
    """One point for each setting of plan rows, with its measures averaged over the folds.

    Each row is one fit. It has ``setting``, ``generality`` and ``interference``, and it
    can have ``control``. The rows of one setting differ only in their fold.

    Args:
        rows: The plan rows.

    Raises:
        ValueError: The rows of one setting disagree on ``control``.

    Returns:
        One point for each setting, in the order of the settings' first rows.

    Examples:
        >>> rows = [{"setting": "B", "generality": 0.5, "interference": 0.25},
        ...         {"setting": "B", "generality": 1.0, "interference": 0.75}]
        >>> points(rows)
        [Point(name='B', generality=0.75, interference=0.5, control=False)]
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["setting"]].append(row)
    out = []
    for name, group in groups.items():
        controls = {bool(r.get("control")) for r in group}
        if len(controls) > 1:
            raise ValueError(f"the rows of setting {name!r} disagree on control")
        out.append(Point(name,
                         sum(r["generality"] for r in group) / len(group),
                         sum(r["interference"] for r in group) / len(group),
                         controls.pop()))  # fmt: skip
    return out


def choose(rows: list[dict], floor: float = FLOOR) -> dict:
    """The plan's points, its frontier, its knee and its choice, as one JSON-ready summary.

    Args:
        rows: The plan rows, as :func:`points` reads them.
        floor: The least generality of the chosen point, as :func:`pick` uses it.

    Returns:
        ``points`` (every setting), ``frontier`` (names, lowest interference first),
        ``knee``, ``floor`` and ``chosen``. The knee and the choice are names, or None.

    Examples:
        >>> rows = [{"setting": "a", "generality": 0.5, "interference": 0.0},
        ...         {"setting": "b", "generality": 0.9, "interference": 0.1},
        ...         {"setting": "c", "generality": 1.0, "interference": 1.0},
        ...         {"setting": "d", "generality": 0.4, "interference": 0.5}]
        >>> s = choose(rows)
        >>> s["frontier"], s["knee"], s["chosen"]
        (['a', 'b', 'c'], 'b', 'b')
        >>> choose(rows, floor=0.95)["chosen"]
        'c'
    """
    pts = points(rows)
    front = pareto(pts)
    best, chosen = knee(front), pick(front, floor)
    return {"points": [p.__dict__ for p in pts], "frontier": [p.name for p in front],
            "knee": best.name if best else None, "floor": floor,
            "chosen": chosen.name if chosen else None}  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    """The plan rows of a JSONL file. A row without ``setting`` is skipped.

    Args:
        path: The plan file.

    Returns:
        The rows that have a ``setting``, in file order.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     f = Path(d) / "plan.jsonl"
        ...     _ = f.write_text('{"table": "metadata"}\\n{"setting": "a"}\\n')
        ...     read_rows(f)
        [{'setting': 'a'}]
    """
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line]
    return [r for r in rows if "setting" in r]
