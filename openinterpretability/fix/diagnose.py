"""Explain a benchmark's failures and group them into families (#15498, part 2).

The benchmark's items are split in two. Only the diagnosis part is ever explained. A fix is
scored on the other part, which no choice has read. From the diagnosis part, a seeded sample
of wrong and right items is attributed (:func:`openinterpretability.explain.attribute`). The
wrong items are grouped by the units that their routes share, above a random null. The right
items are the controls: they show if a family's route is only the model's usual route.

Every row names an item by its index. No row holds text of the benchmark.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from openinterpretability.capability.definitions import Question
from openinterpretability.capability.run import encode
from openinterpretability.explain.explain_groups import HEAD
from openinterpretability.fix.evaluation import EvalItem, group_families, route_overlap

SHARE = 0.2  # the share of the items that may be explained
SEED = 15498
TOP_UNITS = 20  # units in a route, as `explain` shows by default


@dataclass(frozen=True)
class Diagnosis:
    """One explained item: what the model did, and the units behind its answer."""

    index: int  # the item's place in the benchmark's file
    right: bool
    right_in_context: bool  # the right token is in the passage already
    answer_in_context: bool  # the model's answer is in the passage already
    right_rank: int  # the right token's rank in the prediction, from 1
    route: tuple[str, ...]  # the top units of the model's own answer, strongest first

    @property
    def behaviour(self) -> str:
        """What the model did, in words that need no attribution.

        Returns:
            ``right`` for a right item. A wrong one is ``missed copy`` when the right token
            is in the context, and else ``new word``. ``, copied another`` follows when the
            model's answer is in the context.

        Examples:
            >>> Diagnosis(0, False, True, True, 3, ()).behaviour
            'missed copy, copied another'
            >>> Diagnosis(0, False, False, False, 3, ()).behaviour
            'new word'
            >>> Diagnosis(0, True, True, True, 1, ()).behaviour
            'right'
        """
        if self.right:
            return "right"
        kind = "missed copy" if self.right_in_context else "new word"
        return f"{kind}, copied another" if self.answer_in_context else kind


def diagnosis_part(items: int, share: float = SHARE, seed: int = SEED) -> list[int]:
    """The items that may be explained. The others are for the evaluation alone.

    Args:
        items: The number of items in the benchmark.
        share: The share to give to the diagnosis.
        seed: The seed of the split.

    Returns:
        The indices, in order.

    Examples:
        >>> len(diagnosis_part(10)), diagnosis_part(10) == diagnosis_part(10)
        (2, True)
    """
    return sorted(random.Random(seed).sample(range(items), round(items * share)))


def pick(
    part: Sequence[int], marks: str, usable: Callable[[int], bool], each: int, seed: int = SEED
) -> list[int]:
    """A seeded sample of the wrong items and of the right items of ``part``.

    Args:
        part: The diagnosis part.
        marks: One character for each item of the benchmark: ``1`` for a right one.
        usable: Says if an item can be explained.
        each: The most items of each group.
        seed: The seed of the sample.

    Returns:
        The wrong items, then the right ones, each in the order of the benchmark.

    Examples:
        >>> pick([0, 1, 2, 3], "0101", lambda i: i != 2, each=5)
        [0, 1, 3]
    """
    out = []
    for mark in "01":
        group = [i for i in part if marks[i] == mark and usable(i)]
        out += sorted(random.Random(seed).sample(group, min(each, len(group))))
    return out


def one_token(tokenizer, item: Question) -> bool:
    """True when the item's right option is one token.

    The attribution explains one prediction, and the fix arms train one token.

    Args:
        tokenizer: The model's tokenizer.
        item: The item.

    Returns:
        Whether the right option is one token after the context.

    Examples:
        >>> from types import SimpleNamespace
        >>> letters = SimpleNamespace(encode=lambda text, add_special_tokens: list(text))
        >>> [one_token(letters, Question("ab", (o,))) for o in ("c", "cd")]
        [True, False]
    """
    return encode(tokenizer, item.context, item.options[item.right])[1] == 1


def unit_name(unit: tuple[int, int, str]) -> str:
    """The short name of an attributed unit.

    Args:
        unit: ``(layer, index, pole)``, where the pole of an attention head is ``HEAD``.

    Returns:
        A name such as ``L3-N7-positive`` or ``L3-H2``.

    Examples:
        >>> unit_name((3, 7, "positive")), unit_name((3, 2, HEAD))
        ('L3-N7-positive', 'L3-H2')
    """
    layer, index, pole = unit
    return f"L{layer}-H{index}" if pole == HEAD else f"L{layer}-N{index}-{pole}"


def diagnose_item(runner, means, index: int, item: Question, top: int = TOP_UNITS) -> Diagnosis:
    """Explain the model's own answer to one item.

    The route is of the token that the model puts first, right or wrong. So the routes of the
    wrong and the right items answer the same question.

    Args:
        runner: The model's runner.
        means: Each unit's corpus mean, the baseline of the attribution.
        index: The item's index.
        item: The item, whose right option is one token (:func:`one_token`).
        top: The units to keep.

    Returns:
        The diagnosis.
    """
    from openinterpretability.explain import attribute, logits_with

    ids, _ = encode(runner.tokenizer, item.context, item.options[item.right])
    context, target = ids[:-1], ids[-1]
    logits = logits_with(runner, item.context, {}, -1)
    answer = int(logits.argmax())
    scores, _ = attribute(runner, item.context, means, answer, -1)
    ranked = sorted(scores, key=lambda unit: (-abs(scores[unit][0]), unit))
    return Diagnosis(
        index=index,
        right=answer == target,
        right_in_context=target in context,
        answer_in_context=answer in context,
        right_rank=int((logits > logits[target]).sum()) + 1,
        route=tuple(unit_name(unit) for unit in ranked[:top]),
    )


def mean_overlap(routes: Sequence[Sequence[str]], others: Sequence[Sequence[str]]) -> float | None:
    """The mean route overlap between two groups of items, without an item's own pair.

    Args:
        routes: The routes of one group.
        others: The routes of the other group, or ``routes`` itself.

    Returns:
        The mean Jaccard overlap, or None when there is no pair.

    Examples:
        >>> a, b = ("x", "y"), ("y", "z")
        >>> mean_overlap([a], [b]) == 1 / 3, mean_overlap([a], [a, b]) == 2 / 3
        (True, True)
        >>> both = [a, b]
        >>> mean_overlap(both, both) == 1 / 3, mean_overlap([a], []) is None
        (True, True)
    """
    same = routes is others
    pairs = [route_overlap(a, b) for i, a in enumerate(routes) for j, b in enumerate(others)
             if not (same and i == j)]  # fmt: skip
    return sum(pairs) / len(pairs) if pairs else None


def family_rows(found: Sequence[Diagnosis], seed: int = SEED) -> tuple[list[dict], float]:
    """Group the wrong items by route, and compare each family with the right items.

    Args:
        found: The diagnoses.
        seed: The seed of the random null.

    Returns:
        One row for each family, the largest first, and the null's threshold. A row has the
        items' indices, a count of each behaviour, the units that at least half of the items
        share, and the mean route overlap inside the family and with the right items.

    Examples:
        >>> wrong = [Diagnosis(i, False, True, False, 2, ("a", "b")) for i in (4, 7)]
        >>> right = [Diagnosis(9, True, True, True, 1, ("b", "c"))]
        >>> rows, cut = family_rows([*wrong, *right])
        >>> [r["items"] for r in rows], cut
        ([[4], [7]], 1.0)
    """
    wrong = {str(d.index): d for d in found if not d.right}
    controls = [d.route for d in found if d.right]
    families, cut = group_families(
        [EvalItem(name, "", "", route=d.route) for name, d in wrong.items()], seed=seed
    )
    rows = []
    for family in families:
        members = [wrong[item.item_id] for item in family.items]
        routes = [d.route for d in members]
        behaviours = [d.behaviour for d in members]
        rows.append(
            {
                "items": sorted(d.index for d in members),
                "behaviours": {b: behaviours.count(b) for b in sorted(set(behaviours))},
                "shared_units": [
                    unit for unit in family.route
                    if 2 * sum(unit in route for route in routes) >= len(routes)
                ],
                "overlap_inside": mean_overlap(routes, routes),
                "overlap_right": mean_overlap(routes, controls),
            }
        )  # fmt: skip
    rows.sort(key=lambda row: (-len(row["items"]), row["items"]))
    return rows, cut


def diagnosis_rows(found: Sequence[Diagnosis], header: dict, seed: int = SEED) -> list[dict]:
    """The lines of ``diagnosis.jsonl``: the settings, each item, then each family.

    Args:
        found: The diagnoses.
        header: The run's settings.
        seed: The seed of the random null.

    Returns:
        The rows, each with its ``table``.

    Examples:
        >>> rows = diagnosis_rows([Diagnosis(3, False, False, False, 2, ("a",))], {"model": "m"})
        >>> [r["table"] for r in rows], rows[0]["model"], rows[0]["overlap_null"]
        (['metadata', 'item', 'family'], 'm', 0.0)
    """
    families, cut = family_rows(found, seed)
    return [
        {"table": "metadata", **header, "overlap_null": cut},
        *({"table": "item", **asdict(d), "behaviour": d.behaviour} for d in found),
        *({"table": "family", "family": n, **row} for n, row in enumerate(families)),
    ]
