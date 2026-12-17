"""The prompts of scripts/subject_unit.py: new facts, their groups and their kinds (#13748).

The facts' subjects are not in the copy family (``scripts/copy_family.py``). Each prompt is a
pair of facts in one of the family's 14 wordings, or a fact's second clause alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import copy_family as cf  # noqa: E402
import copy_family_wordings as cfw  # noqa: E402

GROUPS = ("new_first", "new_subject", "new_unit", "single")
# (subject, count, unit) facts whose subjects are not in the copy family (cf.facts()).
NEW_FACTS = [
    # Family units, new subjects.
    ("stool", "three", "legs"), ("table", "four", "legs"), ("goat", "four", "legs"),
    ("sheep", "four", "legs"), ("pig", "four", "legs"), ("frog", "four", "legs"),
    ("fly", "six", "legs"), ("crab", "ten", "legs"), ("tripod", "three", "legs"),
    ("zebra", "four", "legs"), ("ostrich", "two", "legs"),
    ("motorcycle", "two", "wheels"), ("unicycle", "one", "wheels"), ("van", "four", "wheels"),
    ("tractor", "four", "wheels"), ("skateboard", "four", "wheels"),
    ("rectangle", "four", "sides"), ("heptagon", "seven", "sides"),
    ("nonagon", "nine", "sides"), ("decagon", "ten", "sides"),
    ("cello", "four", "strings"), ("ukulele", "four", "strings"),
    ("mandolin", "eight", "strings"),
    ("millennium", "a thousand", "years"), ("quarter", "three", "months"),
    ("semester", "six", "months"), ("month", "four", "weeks"),
    # Units that the family never uses.
    ("octopus", "eight", "arms"), ("starfish", "five", "arms"), ("squid", "ten", "arms"),
    ("pound", "sixteen", "ounces"), ("yard", "three", "feet"), ("mile", "eight", "furlongs"),
    ("byte", "eight", "bits"), ("dollar", "a hundred", "cents"), ("dime", "ten", "cents"),
    ("nickel", "five", "cents"), ("gallon", "four", "quarts"),
    ("litre", "a thousand", "millilitres"), ("centimetre", "ten", "millimetres"),
    ("cube", "six", "faces"), ("piano", "eighty-eight", "keys"),
    ("chessboard", "sixty-four", "squares"), ("quartet", "four", "musicians"),
    ("trio", "three", "musicians"), ("haiku", "three", "lines"), ("sonnet", "fourteen", "lines"),
    ("fork", "four", "prongs"), ("trident", "three", "prongs"),
]  # fmt: skip


def group(first: tuple[str, str, str] | None, second: tuple[str, str, str],
          old_subjects: set[str], old_units: set[str]) -> str | None:  # fmt: skip
    """The group of a prompt from its two facts, or None for a pair of family facts.

    Args:
        first: The first clause's fact, or None for a single clause.
        second: The second clause's fact, whose unit is the right answer.
        old_subjects: The copy family's subjects.
        old_units: The copy family's units.

    Returns:
        One of :data:`GROUPS`, or None.

    Examples:
        >>> old_s, old_u = {"spider", "year"}, {"legs", "months"}
        >>> spider, year = ("spider", "eight", "legs"), ("year", "twelve", "months")
        >>> stool, cube = ("stool", "three", "legs"), ("cube", "six", "faces")
        >>> [group(*p, old_s, old_u) for p in [(spider, year), (stool, year), (spider, stool),
        ...                                    (spider, cube), (stool, cube), (None, year)]]
        [None, 'new_first', 'new_subject', 'new_unit', 'new_unit', 'single']
    """
    if first is None:
        return "single"
    if second[2] not in old_units:
        return "new_unit"
    if second[0] not in old_subjects:
        return "new_subject"
    return "new_first" if first[0] not in old_subjects else None


def single_prompt(fact: tuple[str, str, str]) -> str:
    """The second clause alone, as the family writes it.

    Args:
        fact: ``(subject, count, unit)``.

    Examples:
        >>> single_prompt(("hour", "sixty", "minutes"))
        'An hour has sixty'
    """
    return f"{cf.article(fact[0])} {fact[0]} has {fact[1]}"


def candidates(tokenizer) -> list[dict]:
    """Every prompt of the four groups, before the model is run.

    A pair or a clause is left out when a unit is more than one token.

    Args:
        tokenizer: The model's tokenizer.

    Returns:
        Rows with ``wording``, ``prompt``, ``first``, ``second``, ``copied``, ``right`` and
        ``group``. A single clause has no first fact, so its ``first`` and ``copied`` are None.
    """
    old = cf.facts()
    every = old + NEW_FACTS
    old_s, old_u = {f[0] for f in old}, {f[2] for f in old}
    one = {f[2] for f in every if cf.single(tokenizer, f" {f[2]}") is not None}
    rows = [{"wording": "single", "prompt": single_prompt(y), "first": None, "second": y[0],
             "copied": None, "right": f" {y[2]}", "group": "single"}
            for y in every if y[2] in one]  # fmt: skip
    pairs = [(x, y, group(x, y, old_s, old_u)) for x in every for y in every
             if x[0] != y[0] and x[2] in one and y[2] in one]  # fmt: skip
    pairs = [p for p in pairs if p[2] is not None]
    for name, template in cfw.templates(every).items():
        rows += [{"wording": name, "prompt": template(x, y), "first": x[0], "second": y[0],
                  "copied": f" {x[2]}", "right": f" {y[2]}", "group": g}
                 for x, y, g in pairs]  # fmt: skip
    return rows


def kind(row: dict, top: str) -> str | None:
    """What the base model's answer ``top`` makes ``row``, or None when it is not kept.

    A pair is kept only when the model copies the first unit. It is a wrong copy when the
    right unit differs. A single clause is kept always: it fails or it keeps.

    Args:
        row: A candidate row.
        top: The base model's top token.

    Examples:
        >>> pair = {"copied": " legs", "right": " wheels"}
        >>> kind(pair, " legs"), kind(pair, " wheels"), kind({**pair, "right": " legs"}, " legs")
        ('wrong_copy', None, 'right_copy')
        >>> clause = {"copied": None, "right": " wheels"}
        >>> kind(clause, " sides"), kind(clause, " wheels")
        ('single_wrong', 'single_right')
    """
    if row["copied"] is None:
        return "single_right" if top == row["right"] else "single_wrong"
    if top != row["copied"]:
        return None
    return "right_copy" if row["copied"] == row["right"] else "wrong_copy"
