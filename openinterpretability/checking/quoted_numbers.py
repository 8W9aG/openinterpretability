"""Look for the numbers that a narration quotes among the numbers of its record.

:mod:`openinterpretability.reproduction.reproduce_explanation` warns of the missing ones and exports
every name here.
"""

from __future__ import annotations

import re

from openinterpretability.core.records.explanation_records import ExplanationRecord

NUMBER = re.compile(r"(?<![\w.])[-+−]?\d+\.\d+%?|(?<![\w.])\d+%")


def unquoted_numbers(record: ExplanationRecord) -> list[str]:
    """The decimals and percentages in the narration that no number in the record gives.

    Args:
        record: Recorded explanation with narration and numeric fields.

    Returns:
        The numbers as the narration writes them, each one once.

    Examples:
        >>> from types import SimpleNamespace
        >>> record = SimpleNamespace(
        ...     narration=SimpleNamespace(sections=[], paragraph="It holds 25% of 9.50, not 0.7."),
        ...     model_dump=lambda **kwargs: {"share": 0.25, "logit": 9.5},
        ... )
        >>> unquoted_numbers(record)
        ['0.7']
    """
    texts = [s.get("text", "") for s in record.narration.sections] + [record.narration.paragraph]
    values = _values(record.model_dump(mode="json", exclude={"narration"}))
    missing = []
    for text in texts:
        for quoted in NUMBER.findall(text):
            if not _found(quoted, values) and quoted not in missing:
                missing.append(quoted)
    return missing


def _values(data) -> list[float]:
    """Every number in ``data``, a record's JSON, and in each string of it.

    Args:
        data: JSON-decoded value from an explanation record.
    """
    if isinstance(data, bool):
        return []
    if isinstance(data, int | float):
        return [float(data)]
    if isinstance(data, str):
        return [float(x.replace("−", "-").rstrip("%")) for x in NUMBER.findall(data)]
    items = data.values() if isinstance(data, dict) else data if isinstance(data, list) else []
    return [v for item in items for v in _values(item)]


def _found(quoted: str, values: list[float]) -> bool:
    """True when some value rounds to ``quoted`` at its precision, as a fraction or as itself.

    Args:
        quoted: Decimal or percentage string extracted from the narration.
        values: Numeric values present in the record.
    """
    text = quoted.replace("−", "-")
    percent = text.endswith("%")
    number = float(text.rstrip("%"))
    places = len(text.rstrip("%").partition(".")[2])
    half = 0.5 * 10**-places + 1e-9
    for v in values:
        for candidate in (v * 100, v) if percent else (v,):
            if abs(abs(candidate) - abs(number)) <= half:
                return True
    return False
