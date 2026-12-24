"""A paper's abstract states only numbers that its body states too (#15507).

``scripts/papers.py check`` compares a paper's prose with ``results.jsonl``. It did not
compare one place in the text with another. A number that the abstract gives and the body
never does is a number that changed in one place only. One example is a denominator, such
as "1,596 items" in the abstract where the body counts 1,322 items. So
``papers.py check`` runs :func:`problems` on each preprint.

The check reads numbers as tokens. It does not read what a number counts. A number that
the abstract and the body both state but with a different meaning is not found.
"""

from __future__ import annotations

import re

from paper_abstract import abstract

# A number: digits with commas in groups of three, or plain digits, with an optional fraction.
NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
FORMULA = re.compile(r"\$[^$]*\$")


def numbers(text: str) -> list[str]:
    """The numbers of a text, with the commas of thousands removed.

    A whole number below 10 is not a number here. It is a count of a few things, such as
    "four models", and it matches too many other places in a body. Nor is 100, which
    only says "in 100" or "100%".

    Args:
        text: Any text.

    Returns:
        The numbers in order of first use, with no repeats.

    Examples:
        >>> numbers("Over 1,596 items, 7.6 points and 4 models, then 1596 again.")
        ['1596', '7.6']
        >>> numbers("A line at 0.05, 5%, 100%, and 12.")
        ['0.05', '12']
    """
    found = (m.group().replace(",", "") for m in NUMBER.finditer(text))
    return list(dict.fromkeys(n for n in found if "." in n or 10 <= int(n) != 100))


def problems(text: str) -> list[str]:
    """The numbers of the abstract that the body of the paper never states.

    The formulas of the abstract do not count: a symbol's value is not a result.

    Args:
        text: The paper's README.

    Returns:
        One sentence for each such number, in the order of the abstract.

    Examples:
        >>> problems("# T\\n\\nOver 1,596 items, 7.6 points.\\n\\nThe 1,322 items gain 7.6.")
        ['the abstract states 1,596, which the body never states']
        >>> problems("# T\\n\\nThe lift is 7.6.\\n\\nIt is 7.6 here.")
        []
    """
    head = abstract(text)
    body = text.split(head, 1)[1]
    stated = set(numbers(body))
    out = []
    for raw in NUMBER.finditer(FORMULA.sub("", head)):
        number = raw.group().replace(",", "")
        if number in numbers(number) and number not in stated:
            out.append(f"the abstract states {raw.group()}, which the body never states")
    return list(dict.fromkeys(out))
