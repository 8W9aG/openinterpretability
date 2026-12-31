"""Label each character of source code with its bracket depth and its indent depth.

:mod:`openinterpretability.corpora.syntax` describes the label sets and gives the node labels.
"""

from __future__ import annotations

from collections.abc import Sequence

from openinterpretability.corpora.syntax_helpers import _indent_unit

BRACKET = "bracket"  # the ``syntax node`` label of a bracket
MAX_DEPTH = 8  # depths from here share a label: few tokens are deeper
CLOSER = {"(": ")", "[": "]", "{": "}"}


def _depth_label(depth: int) -> str:
    """Format ``depth`` as a label capped at ``MAX_DEPTH``.

    Args:
        depth: Integer nesting or indentation depth.
    """
    return f"{MAX_DEPTH}+" if depth >= MAX_DEPTH else str(depth)


def bracket_depths(text: str, nodes: Sequence[str], kinds: str = "([{") -> list[str]:
    """Return each character's depth of the brackets that ``kinds`` opens.

    ``nodes`` holds the characters' ``syntax node`` labels. So a bracket in a string or
    a comment doesn't count. A closing bracket with no opening bracket leaves the depth at 0.

    Args:
        text: Source code text to scan.
        nodes: Per-character ``syntax node`` labels for ``text``.
        kinds: Opening bracket characters to track.

    Returns:
        The depth labels, one for each character.

    Examples:
        >>> bracket_depths("f(1)", ["identifier", BRACKET, "number", BRACKET])
        ['0', '1', '1', '1']
    """
    openers, closers = set(kinds), {CLOSER[k] for k in kinds}
    out, depth = [], 0
    for i, char in enumerate(text):
        node = nodes[i]
        if node == BRACKET and char in openers:
            depth += 1
        out.append(_depth_label(depth))
        if node == BRACKET and char in closers:
            depth = max(0, depth - 1)
    return out


def indent_depths(text: str) -> list[str]:
    """Return each character's ``indent depth`` label, from its line's leading whitespace.

    Args:
        text: Source code text to label by indentation.

    Returns:
        The depth labels, one for each character.

    Examples:
        >>> indent_depths("a\\n  b")
        ['0', '0', '1', '1', '1']
    """
    lines = text.splitlines(keepends=True)
    tabbed = [len(line) - len(line.lstrip(" \t")) for line in lines]
    blank = [not line.strip() for line in lines]
    tabs = [lines[i][: tabbed[i]].count("\t") for i in range(len(lines))]
    spaces = [tabbed[i] - tabs[i] for i in range(len(lines))]
    solid = [spaces[i] for i in range(len(lines)) if not blank[i] and not tabs[i]]
    unit = _indent_unit(solid)
    out, level = [], 0
    for i, line in enumerate(lines):
        if not blank[i]:
            level = tabs[i] + spaces[i] // unit
        out += [_depth_label(level)] * len(line)
    return out
