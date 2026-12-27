"""Hold a paper to one name for each term it defines, defined before its first use (#15506).

A reader takes two names for two things. So a paper that calls one quantity "the line" in
one place and "the threshold" in another makes the reader look for a second quantity. A
term that the paper uses before it defines it makes the reader guess. A script cannot see
by itself that two names mean one thing, but a reader can. So the ``write-paper`` review
lists each defined term, and this module holds the paper to that list on each later edit.

``papers/<slug>/defined_terms.toml`` is the list. It is optional. Each ``[[term]]`` has:

- ``name``: the one name that the paper uses.
- ``pattern``: a Python regular expression that finds the term.
- ``definition``: the text of the sentence that defines the term, as the paper writes it.
- ``rivals``: regular expressions for other names that a reader can take for the term.

The check reads the parts of a paper that ``paper_terms`` reads. It finds three problems:

- a definition that is not in the README;
- a use of the term before the paragraph that holds its definition;
- each rival name.

The title, the abstract and the status line come before the first ``##`` section. The
order rule does not apply to them, because an abstract stands alone. The rival rule does.
A published paper is frozen (``write-paper``, *Status*), so the check skips it.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import paper_terms

DEFINED = "defined_terms.toml"
FIRST_SECTION = re.compile(r"^## ", re.MULTILINE)


@dataclass(frozen=True)
class Defined:
    """A term that a paper defines: its name, its pattern, its definition and rival names."""

    name: str
    pattern: re.Pattern
    definition: str
    rivals: tuple[re.Pattern, ...]


def load(folder: Path) -> list[Defined]:
    """The terms that the paper in ``folder`` defines, from its ``defined_terms.toml``.

    Args:
        folder: The paper's folder.

    Returns:
        The terms, or [] when the paper has no list.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     row = 'name = "cut"\\npattern = "cuts?"\\ndefinition = "A cut is x."\\n'
        ...     _ = (Path(tmp) / DEFINED).write_text("[[term]]\\n" + row + 'rivals = ["bar"]\\n')
        ...     [(t.name, [r.pattern for r in t.rivals]) for t in load(Path(tmp))]
        [('cut', ['bar'])]
    """
    path = folder / DEFINED
    if not path.exists():
        return []
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    return [
        Defined(
            t["name"],
            re.compile(t["pattern"]),
            t["definition"],
            tuple(re.compile(r) for r in t.get("rivals", [])),
        )
        for t in table.get("term", [])
    ]


def paragraph_start(text: str, at: int) -> int:
    """The offset of the start of the paragraph that holds offset ``at``.

    Args:
        text: The text.
        at: An offset in it.

    Returns:
        The offset just after the blank line before ``at``, or 0.

    Examples:
        >>> paragraph_start("one\\n\\ntwo three", 8)
        5
        >>> paragraph_start("one two", 4)
        0
    """
    blank = text.rfind("\n\n", 0, at)
    return 0 if blank < 0 else blank + 2


def order(readme: str, term: Defined) -> list[str]:
    """What breaks the order rule for one term in the README's prose.

    Args:
        readme: The README's prose, from ``paper_terms.prose``.
        term: The term.

    Returns:
        One problem, or [].

    Examples:
        >>> t = Defined("cut", re.compile(r"\\bcuts?\\b"), "A cut is a line.", ())
        >>> order("# Cuts\\n\\n## Intro\\n\\nA cut is a line.\\n\\nTwo cuts.", t)
        []
        >>> order("# T\\n\\n## Intro\\n\\nTwo cuts.\\n\\nA cut is a line.", t)
        ["'cuts' is used before its definition ('A cut is a line.')"]
        >>> order("# T\\n\\n## Intro\\n\\nNo term.", t)
        ["its definition is not in the text: 'A cut is a line.'"]
    """
    defined_at = readme.find(term.definition)
    if defined_at < 0:
        return [f"its definition is not in the text: {term.definition!r}"]
    body = FIRST_SECTION.search(readme)
    start = body.start() if body else 0  # the title, abstract and status line are exempt
    first = term.pattern.search(readme, start)
    if first is not None and first.start() < paragraph_start(readme, defined_at):
        return [f"{first.group()!r} is used before its definition ({term.definition!r})"]
    return []


def found(folder: Path) -> list[str]:
    """Each break of the paper's defined-terms list, as ``<name>: <problem>``.

    Args:
        folder: The paper's folder.

    Returns:
        The order problems of each term, then each rival name in each part of the paper.
    """
    terms = load(folder)
    if not terms:
        return []
    readme = paper_terms.prose((folder / "README.md").read_text(encoding="utf-8"))
    out = [f"{term.name}: {p}" for term in terms for p in order(readme, term)]
    return out + [
        f"{term.name}: {where}: {match.group()!r} is another name for {term.name!r}"
        for where, text in paper_terms.sources(folder)
        for term in terms
        for rival in term.rivals
        for match in rival.finditer(text)
    ]


def problems(papers: Path, listed: list[str]) -> list[str]:
    """Each break of a defined-terms list in each listed preprint, as ``<slug>: <problem>``.

    Args:
        papers: The papers' folder.
        listed: The slugs of the listed papers. Only preprints count: a published paper
            is frozen.

    Returns:
        The problems.
    """
    preprints = [slug for slug in listed if paper_terms._preprint(papers / slug / "README.md")]
    return [f"{slug}: {p}" for slug in preprints for p in found(papers / slug)]
