"""Directed acyclic ``is_a`` ontology helpers for ``docs/codebook/explanations.toml`` (#3573)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codebook  # noqa: E402, F401  (used by doctests)


def ontology_parents(book: dict) -> dict[str, list[str]]:
    """Build the ``is_a`` parent map for every node in ``explanations.toml``.

    Args:
        book: Parsed explanation codebook.

    Returns:
        Mapping from node name to direct ``is_a`` parents.

    Examples:
        >>> edges = ontology_parents(codebook.load())
        >>> edges["subword"], edges["format.markup"]
        (['surface'], ['format', 'register'])
    """
    edges = {n["name"]: list(n.get("is_a", ())) for n in book.get("super", ())}
    for code in book["code"]:
        cname = code["name"]
        edges[cname] = list(code.get("is_a", ["explanation"]))
        for fine in code["fine"]:
            fname = fine["name"]
            if fname == cname:
                continue  # other and unclear share their coarse name
            parents = list(fine.get("is_a", [cname]))
            edges[fname] = parents if cname in parents else [cname, *parents]
    return edges


def is_dag(edges: dict[str, list[str]]) -> bool:
    """Check that ``edges`` is acyclic and every parent exists.

    Args:
        edges: Mapping from node name to direct parent names.

    Returns:
        True when ``edges`` is a valid directed acyclic graph.

    Examples:
        >>> is_dag(ontology_parents(codebook.load())), is_dag({"a": ["b"], "b": ["a"]})
        (True, False)
    """
    state: dict[str, int] = {}
    # Iterative three-color DFS: 0 unvisited, 1 active, 2 finished.
    for start in edges:
        if state.get(start) == 2:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            node, done = stack.pop()
            if done:
                state[node] = 2
                continue
            if state.get(node) == 2:
                continue
            state[node] = 1
            stack.append((node, True))
            for parent in edges[node]:
                if parent not in edges or state.get(parent) == 1:
                    return False
                if state.get(parent, 0) == 0:
                    stack.append((parent, False))
    return True


def ancestors(node: str, edges: dict[str, list[str]]) -> set[str]:
    """Return every transitive ``is_a`` ancestor of ``node``.

    Args:
        node: Starting node name.
        edges: Mapping from node name to direct parent names.

    Returns:
        Set of all reachable ancestor names.

    Examples:
        >>> sorted(ancestors("format.markup", ontology_parents(codebook.load())))
        ['explanation', 'format', 'meaning', 'register', 'surface']
    """
    seen, stack = set(), list(edges.get(node, ()))
    while stack:
        cur = stack.pop()
        if cur not in seen:
            seen.add(cur)
            stack.extend(edges.get(cur, ()))
    return seen


def fine_to_super(book: dict) -> dict[str, str]:
    """Map each fine code to its primary super-category.

    Args:
        book: Parsed explanation codebook.

    Returns:
        Mapping from fine code name to super-category name.

    Examples:
        >>> fine_to_super(codebook.load())["subword.onset"]
        'surface'
    """
    supers = {n["name"] for n in book.get("super", ()) if n.get("is_a")}
    return {
        fine["name"]: next((p for p in code.get("is_a", ()) if p in supers), code["name"])
        for code in book["code"]
        for fine in code["fine"]
    }
