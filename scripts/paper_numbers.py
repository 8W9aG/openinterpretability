"""Check that a paper's numbers agree across its abstract, tables and prose (#15507, #15518).

``scripts/papers.py check`` compares a paper's prose with ``results.jsonl``. It did not
compare one place in the text with another. This module checks two things for
``papers.py numbers``:

- An abstract number that the body never states (#15507).
- One key with two disagreeing values across tables, abstract or prose (#15518).
  A key is a table's row and column, or the words before a prose number.

Both are reports, not gates in ``papers.py check``. Multi-table papers often reuse row and
column names across models or subsets, so a human or agent reads the report.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal

from paper_abstract import abstract

# A number: digits with commas in groups of three, or plain digits, with an optional fraction.
NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# A result value in prose or a table, not attached to letters, hyphens, slashes or hashes.
VALUE = re.compile(
    r"(?<![A-Za-z0-9_.\-/#])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![A-Za-z0-9_.\-/])"
)
FORMULA = re.compile(r"\$[^$]*\$")
WORD = re.compile(r"[A-Za-z][A-Za-z0-9.'-]*[A-Za-z0-9]|[A-Za-z]")
SEP_ROW = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
SENTENCE_SPLIT = re.compile(r"[.!?;](?:\s+|$)")
CLAUSE_SPLIT = re.compile(r"(?:[.!?;](?:\s+|$)|[:,()\[\]])")
CONTRAST_HEADER = re.compile(r"^by\s+\w+")
QUALIFIER_BY = re.compile(r",\s*by\s+[^:,]+")
PROSE_WORDS = 4
STOP = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "at",
        "in",
        "on",
        "to",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "that",
        "this",
        "it",
        "its",
        "be",
        "or",
        "and",
        "as",
        "from",
        "than",
        "about",
        "both",
        "each",
        "every",
        "all",
        "line",
    }
)

TableEntry = tuple[str, str, str, str, bool]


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


def _parse_value(value: str) -> tuple[Decimal, int, bool]:
    """Split a numeric string into its decimal value, decimal places and percent flag.

    Args:
        value: A number string, with optional commas and trailing ``%``.

    Returns:
        ``(decimal_value, decimal_places, is_percent)``.
    """
    is_percent = value.endswith("%")
    raw = value.rstrip("%").replace(",", "")
    places = len(raw.split(".")[1]) if "." in raw else 0
    return Decimal(raw), places, is_percent


def values_agree(first: str, second: str) -> bool:
    """Return whether two numeric strings agree within rounding and percent form.

    A percentage agrees with a decimal proportion in ``[0, 1]`` (such as ``1.8%`` and
    ``0.018``). A percentage and a whole number above 1 count different kinds of thing,
    so they are not flagged as a conflict. When one value has fewer decimal places, the
    finer value is rounded to that precision.

    Args:
        first: First numeric string.
        second: Second numeric string.

    Returns:
        True when the two values agree or have incompatible units.

    Examples:
        >>> values_agree("0.950", "0.949")
        False
        >>> values_agree("0.12", "0.116")
        True
        >>> values_agree("1.8%", "0.018")
        True
    """
    da, pa, pct_a = _parse_value(first)
    db, pb, pct_b = _parse_value(second)
    if pct_a != pct_b:
        # A percentage compares only with a decimal proportion in [0, 1], not a raw count.
        other_str, other_val = (second, db) if pct_a else (first, da)
        if "." not in other_str or not (Decimal(0) <= other_val <= Decimal(1)):
            return True
        if pct_a:
            da, pa = da / Decimal(100), pa + 2
        else:
            db, pb = db / Decimal(100), pb + 2
    if da == db:
        return True
    if pa != pb:
        quantum = Decimal(10) ** -min(pa, pb)
        return da.quantize(quantum, rounding=ROUND_HALF_UP) == db.quantize(
            quantum, rounding=ROUND_HALF_UP
        )
    return False


def _clean_cell(text: str) -> str:
    """Normalize a Markdown table cell to lowercase plain text.

    Args:
        text: Raw cell text.

    Returns:
        Lowercase cell text with emphasis marks removed and spaces collapsed.
    """
    stripped = re.sub(r"[*_`]", "", text)
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _is_result_value(value: str) -> bool:
    """Return whether a numeric string is a result rather than a small count or year.

    Args:
        value: Numeric string, with optional commas and trailing ``%``.

    Returns:
        True for decimals and for integers that are not below 10, 100 or a calendar year.
    """
    raw = value.rstrip("%").replace(",", "")
    if "." in raw:
        return True
    whole = int(raw)
    return 10 <= whole != 100 and not (1900 <= whole <= 2030)


def _expand_headers(raw_headers: list[str]) -> list[tuple[str, bool]]:
    """Expand shorthand contrast headers such as ``By document`` from the column before.

    Args:
        raw_headers: Raw header cells of one Markdown table.

    Returns:
        List of ``(normalized_header, was_expanded)`` pairs.
    """
    out: list[tuple[str, bool]] = []
    for header in raw_headers:
        norm = _clean_cell(header)
        expanded = False
        if out and CONTRAST_HEADER.match(norm):
            prev, _ = out[-1]
            match = QUALIFIER_BY.search(prev)
            if match:
                norm = f"{prev[: match.start()]}, {norm}{prev[match.end() :]}"
                expanded = True
        out.append((norm, expanded))
    return out


def _cell_entries(row: str, col: str, expanded: bool, cell: str) -> list[TableEntry]:
    """Parse one table cell into one or more keyed entries.

    Args:
        row: Normalized row label.
        col: Normalized column header.
        expanded: Whether ``col`` came from a shorthand contrast header.
        cell: Raw cell text.

    Returns:
        Zero, one or more ``(row, prefix, sub_label, value, expanded)`` entries.
    """
    if ":" in col:
        prefix, sub = col.split(":", 1)
        labels = [s.strip() for s in sub.split(",") if s.strip()]
        parts = [p.strip() for p in cell.split(",") if p.strip()]
        if len(labels) > 1 and len(labels) == len(parts):
            return [
                (row, prefix.strip(), label, part.replace(",", ""), expanded)
                for label, part in zip(labels, parts, strict=True)
                if VALUE.fullmatch(part)
            ]
    if VALUE.fullmatch(cell):
        return [(row, col, "", cell.replace(",", ""), expanded)]
    return []


def _table_rows(headers: list[tuple[str, bool]], rows: list[list[str]]) -> list[TableEntry]:
    """Extract unique ``(row, prefix, sub_label, value, expanded)`` entries from one table.

    Args:
        headers: Expanded headers from :func:`_expand_headers`.
        rows: Body rows of the table.

    Returns:
        Entries whose ``(row, prefix, sub_label)`` key appears once in the table.
    """
    entries: list[TableEntry] = []
    for cells in rows:
        row = _clean_cell(cells[0])
        if not row:
            continue
        for (col, expanded), cell in zip(headers[1:], cells[1:], strict=False):
            entries.extend(_cell_entries(row, col, expanded, cell))
    # Skip keys that repeat inside one table, such as composite-key tables.
    counts = Counter((r, p, s) for r, p, s, _, _ in entries)
    return [entry for entry in entries if counts[(entry[0], entry[1], entry[2])] == 1]


def _parse_tables(text: str) -> list[tuple[int, list[TableEntry]]]:
    """Parse every Markdown table in ``text`` into indexed lists of unique entries.

    Args:
        text: The paper's README.

    Returns:
        List of ``(table_number, entries)`` pairs, numbered from 1.
    """
    lines = text.splitlines()
    tables: list[tuple[int, list[TableEntry]]] = []
    idx = 0
    while idx < len(lines):
        # A Markdown table starts with a pipe header row followed by a dashed separator row.
        if (
            lines[idx].strip().startswith("|")
            and idx + 1 < len(lines)
            and SEP_ROW.match(lines[idx + 1])
        ):
            raw_headers = [c.strip() for c in lines[idx].strip().strip("|").split("|")]
            headers = _expand_headers(raw_headers)
            idx += 2
            rows: list[list[str]] = []
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                rows.append([c.strip() for c in lines[idx].strip().strip("|").split("|")])
                idx += 1
            tables.append((len(tables) + 1, _table_rows(headers, rows)))
        else:
            idx += 1
    return tables


def _table_conflicts(tables: list[tuple[int, list[TableEntry]]]) -> list[str]:
    """Find ``(row, column)`` keys whose values disagree across two tables.

    Args:
        tables: Parsed tables from :func:`_parse_tables`.

    Returns:
        One finding per conflicting ``(row, column)`` key.
    """
    by_key: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for tid, entries in tables:
        # Strip a trailing comma qualifier on baseline columns when unique in that table.
        base_counts = Counter(
            (r, p.split(",", 1)[0].strip() if not exp else p, s) for r, p, s, _, exp in entries
        )
        for row, prefix, sub, val, expanded in entries:
            base = prefix.split(",", 1)[0].strip() if not expanded else prefix
            col_head = base if base_counts[(row, base, sub)] == 1 else prefix
            col = f"{col_head}: {sub}" if sub else col_head
            by_key[(row, col)].append((tid, val))
    out: list[str] = []
    for (row, col), vals in by_key.items():
        if len({tid for tid, _ in vals}) < 2:
            continue
        unique = list(dict.fromkeys(v for _, v in vals))
        disagree = [v for v in unique[1:] if not values_agree(unique[0], v)]
        if disagree:
            out.append(f"table ({row} | {col}): {unique[0]} vs {disagree[0]}")
    return out


def _content_words(text: str) -> set[str]:
    """Lowercase words of ``text`` with common function words removed.

    Args:
        text: Any short phrase or header.

    Returns:
        Set of lowercase content words.
    """
    return {w.lower() for w in WORD.findall(text) if w.lower() not in STOP}


def _abstract_table_conflicts(text: str, tables: list[tuple[int, list[TableEntry]]]) -> list[str]:
    """Find abstract numbers whose clause matches a table entry with a different value.

    Args:
        text: The paper's README.
        tables: Parsed tables from :func:`_parse_tables`.

    Returns:
        One finding per abstract-versus-table conflict.
    """
    head = FORMULA.sub(" ", abstract(text))
    indexed = []
    for tid, entries in tables:
        for row, prefix, sub, val, _ in entries:
            col = f"{prefix}: {sub}" if sub else prefix
            col_words = _content_words(col)
            if len(col_words) >= 2:
                indexed.append((tid, row, col, col_words, val))
    out: list[str] = []
    for sentence in SENTENCE_SPLIT.split(head):
        last_end = 0
        for match in VALUE.finditer(sentence):
            raw = match.group().replace(",", "")
            before = sentence[last_end : match.start()]
            last_end = match.end()
            if not _is_result_value(raw):
                continue
            b_words = _content_words(before)
            if len(b_words) < 2:
                continue
            # When a sentence names a specific row in a table, skip that table's aggregate All row.
            named_tables = {
                tid
                for tid, row, _, _, _ in indexed
                if row != "all"
                and (r_words := {w.lower() for w in WORD.findall(row)})
                and r_words.issubset(b_words)
            }
            for tid, row, col, col_words, tval in indexed:
                if row == "all":
                    if tid in named_tables:
                        continue
                else:
                    r_words = {w.lower() for w in WORD.findall(row)}
                    if not r_words or not r_words.issubset(b_words):
                        continue
                if col_words.issubset(b_words) and not values_agree(raw, tval):
                    out.append(f"abstract vs table {tid} ({row} | {col}): {raw} vs {tval}")
    return list(dict.fromkeys(out))


def _prose_conflicts(text: str) -> list[str]:
    """Find prose numbers with the same preceding words and disagreeing values.

    Args:
        text: The paper's README.

    Returns:
        One finding per conflicting prose key.
    """
    main = re.split(r"^##\s+References\b", text, maxsplit=1, flags=re.MULTILINE)[0]
    by_key: dict[str, list[str]] = defaultdict(list)
    in_code = False
    for line in main.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not stripped or stripped.startswith(("|", "#", "![", "**Status:**")):
            continue
        clean_line = FORMULA.sub(" ", stripped)
        for segment in CLAUSE_SPLIT.split(clean_line):
            last_end = 0
            for match in VALUE.finditer(segment):
                raw = match.group().replace(",", "")
                before = segment[last_end : match.start()]
                last_end = match.end()
                if not _is_result_value(raw):
                    continue
                words = [w.lower() for w in WORD.findall(before)]
                if len(words) >= PROSE_WORDS:
                    # Key by the four words immediately before the number in the same clause.
                    by_key[" ".join(words[-PROSE_WORDS:])].append(raw)
    out: list[str] = []
    for key, vals in by_key.items():
        unique = list(dict.fromkeys(vals))
        disagree = [v for v in unique[1:] if not values_agree(unique[0], v)]
        if disagree:
            out.append(f"prose ({key}): {unique[0]} vs {disagree[0]}")
    return out


def conflicts(text: str) -> list[str]:
    """Find keyed numbers that appear in two places with disagreeing values (#15518).

    Checks cross-table keys (row and column), abstract clauses against tables, and
    repeated four-word prose prefixes.

    Args:
        text: The paper's README.

    Returns:
        One sentence for each conflicting key, with no repeats.

    Examples:
        >>> doc = "# T\\n\\nBy doc median coverage is 0.950.\\n\\n"
        >>> doc += "| Model | Coverage, by doc: median |\\n| --- | --- |\\n| All | 0.949 |\\n"
        >>> conflicts(doc)
        ['abstract vs table 1 (all | coverage, by doc: median): 0.950 vs 0.949']
    """
    tables = _parse_tables(text)
    found = _table_conflicts(tables)
    found += _abstract_table_conflicts(text, tables)
    found += _prose_conflicts(text)
    return list(dict.fromkeys(found))


def problems(text: str) -> list[str]:
    """The numbers of the abstract missing from the body, plus keyed value conflicts.

    The formulas of the abstract do not count: a symbol's value is not a result.

    Args:
        text: The paper's README.

    Returns:
        One sentence for each finding, in order.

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
    out += conflicts(text)
    return list(dict.fromkeys(out))
