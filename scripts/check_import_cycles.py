"""Fail if the Python package gains an import cycle, past the ratchet baseline (#16384).

The check parses every tracked Python file under ``openinterpretability/`` with ``ast``.
It lifts each cross-module import to direct children of their common parent package.
Then it finds strongly connected components of two or more siblings.
Ancestor and descendant imports do not count, matching ``deslop-please``'s ``module-cycle`` rule.

The check is a ratchet. ``scripts/import_cycles_baseline.txt`` lists the cycles that the
package may still hold. The check fails on a new cycle or when a listed cycle grows or
merges. It also fails when a listed cycle shrinks or breaks without a baseline update.
Delete the baseline file when it is empty.

    python3 scripts/check_import_cycles.py            # check
    python3 scripts/check_import_cycles.py --update   # write the baseline from now
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "openinterpretability"
BASELINE = ROOT / "scripts" / "import_cycles_baseline.txt"

Cycle = frozenset[str]
CycleMap = dict[str, list[Cycle]]


def tracked_python(root: Path = ROOT, package: str = PACKAGE) -> list[str]:
    """Return tracked Python file paths of ``package``, relative to ``root``.

    Args:
        root: The repository's root.
        package: The package folder, relative to ``root``.

    Returns:
        Sorted POSIX paths of tracked ``.py`` files under ``package``.
    """
    out = subprocess.run(
        ["git", "ls-files", "--", package],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return sorted(line for line in out.splitlines() if line.endswith(".py"))


def module_index(paths: list[str]) -> tuple[dict[str, str], set[str]]:
    """Map each tracked Python path to its dotted module name.

    Args:
        paths: POSIX file paths under the package.

    Returns:
        ``(module_to_path, package_modules)`` where ``package_modules`` holds every
        module backed by an ``__init__.py`` file.

    Examples:
        >>> module_index(["p/__init__.py", "p/a.py"])
        ({'p': 'p/__init__.py', 'p.a': 'p/a.py'}, {'p'})
    """
    mod_to_path: dict[str, str] = {}
    packages: set[str] = set()
    for path in paths:
        parts = list(PurePosixPath(path).with_suffix("").parts)
        if parts[-1] == "__init__":
            mod = ".".join(parts[:-1])
            packages.add(mod)
        else:
            mod = ".".join(parts)
        mod_to_path[mod] = path
    return mod_to_path, packages


def _resolve_target(name: str, known: set[str], current: str) -> str | None:
    """Resolve a dotted import name to the deepest known module in ``known``.

    Args:
        name: The imported dotted name, possibly naming a symbol inside a module.
        known: Every dotted module name in the package.
        current: The importing module's dotted name.

    Returns:
        The matched module name, or None when external or equal to ``current``.
    """
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in known:
            return None if candidate == current else candidate
    return None


def _relative_base(module: str, is_package: bool, level: int) -> str | None:
    """Return the package prefix for a relative import of ``level`` dots.

    Args:
        module: The importing module's dotted name.
        is_package: Whether ``module`` is an ``__init__.py`` package.
        level: The ``ast.ImportFrom.level`` dot count (at least 1).

    Returns:
        The dotted package prefix, or None when ``level`` climbs past the root.
    """
    pkg_parts = module.split(".") if is_package else module.split(".")[:-1]
    drop = level - 1
    if drop > len(pkg_parts):
        return None
    kept = pkg_parts[: len(pkg_parts) - drop]
    return ".".join(kept) if kept else None


def _from_import_names(node: ast.ImportFrom, module: str, is_package: bool) -> list[str]:
    """Expand one ``from ... import ...`` statement into candidate dotted names.

    Args:
        node: The parsed ``ImportFrom`` AST node.
        module: The importing module's dotted name.
        is_package: Whether ``module`` is an ``__init__.py`` package.

    Returns:
        Candidate dotted names to resolve against the package's modules.
    """
    if node.level > 0:
        prefix = _relative_base(module, is_package, node.level)
        if prefix is None:
            return []
        base = f"{prefix}.{node.module}" if node.module else prefix
    else:
        base = node.module or ""
    if not base:
        return []
    # Include both the base module and ``base.<alias>`` so submodule imports resolve.
    names = [base] if node.module else []
    for alias in node.names:
        if alias.name != "*":
            names.append(f"{base}.{alias.name}")
    return names


def _import_targets(tree: ast.AST, module: str, is_package: bool, known: set[str]) -> set[str]:
    """Collect every intra-package module that ``tree`` imports.

    Args:
        tree: The parsed AST of ``module``.
        module: The importing module's dotted name.
        is_package: Whether ``module`` is an ``__init__.py`` package.
        known: Every dotted module name in the package.

    Returns:
        Dotted names of imported package modules, excluding ``module`` itself.
    """
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            candidates = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            candidates = _from_import_names(node, module, is_package)
        else:
            continue
        for candidate in candidates:
            target = _resolve_target(candidate, known, module)
            if target is not None:
                targets.add(target)
    return targets


def _lift_to_siblings(source: str, target: str) -> tuple[str, str, str] | None:
    """Lift a cross-module edge to direct children of their common parent package.

    Args:
        source: The importing module's dotted name.
        target: The imported module's dotted name.

    Returns:
        ``(parent, source_child, target_child)``, or None for ancestor-descendant pairs.
    """
    if target.startswith(source + ".") or source.startswith(target + "."):
        return None
    src_parts, dst_parts = source.split("."), target.split(".")
    common = 0
    while common < min(len(src_parts), len(dst_parts)) and src_parts[common] == dst_parts[common]:
        common += 1
    if common == 0:
        return None
    return ".".join(src_parts[:common]), src_parts[common], dst_parts[common]


def sibling_graphs(root: Path, paths: list[str]) -> dict[str, dict[str, set[str]]]:
    """Build one directed sibling-import graph per parent package.

    Args:
        root: The repository's root.
        paths: Tracked Python file paths relative to ``root``.

    Returns:
        ``{parent: {child: {imported_children}}}`` for every parent with edges.
    """
    mod_to_path, packages = module_index(paths)
    known = set(mod_to_path)
    by_parent: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for module, rel_path in mod_to_path.items():
        source = (root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        for target in _import_targets(tree, module, module in packages, known):
            lifted = _lift_to_siblings(module, target)
            if lifted is None:
                continue
            parent, src_child, dst_child = lifted
            by_parent[parent][src_child].add(dst_child)
            by_parent[parent].setdefault(dst_child, set())
    return {parent: dict(graph) for parent, graph in sorted(by_parent.items())}


def _pop_component(stack: list[str], on_stack: set[str], root: str) -> list[str]:
    """Pop one strongly connected component rooted at ``root`` from Tarjan's stack.

    Args:
        stack: Tarjan's active DFS stack.
        on_stack: Membership set mirroring ``stack``.
        root: The root node that closes the component.

    Returns:
        The popped member names of the component.
    """
    component: list[str] = []
    while True:
        member = stack.pop()
        on_stack.remove(member)
        component.append(member)
        if member == root:
            return component


def _tarjan_sccs(graph: dict[str, set[str]]) -> list[Cycle]:
    """Find every strongly connected component of size 2 or more in ``graph``.

    Args:
        graph: Directed adjacency mapping ``{node: {neighbors}}``.

    Returns:
        Cycles as frozensets of node names, largest first.
    """
    next_index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[Cycle] = []

    def visit(node: str) -> None:
        """Run one Tarjan depth-first step from ``node``.

        Args:
            node: The current graph vertex to explore.
        """
        nonlocal next_index
        indices[node] = lowlink[node] = next_index
        next_index += 1
        stack.append(node)
        on_stack.add(node)
        # Sort neighbors so traversal order stays deterministic across runs.
        for neighbor in sorted(graph.get(node, ())):
            if neighbor not in indices:
                visit(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component = _pop_component(stack, on_stack, node)
            if len(component) > 1:
                cycles.append(frozenset(component))

    for node in sorted(graph):
        if node not in indices:
            visit(node)
    return sorted(cycles, key=lambda c: (-len(c), sorted(c)))


def find_cycles(graphs: dict[str, dict[str, set[str]]]) -> CycleMap:
    """Find every sibling-module import cycle across all parent packages.

    Args:
        graphs: Sibling-import graphs keyed by parent package.

    Returns:
        ``{parent: [cycle, ...]}`` for parents that hold at least one cycle.

    Examples:
        >>> sorted(find_cycles({"p": {"a": {"b"}, "b": {"a"}, "c": set()}})["p"][0])
        ['a', 'b']
    """
    result: CycleMap = {}
    for parent, graph in sorted(graphs.items()):
        sccs = _tarjan_sccs(graph)
        if sccs:
            result[parent] = sccs
    return result


def _fmt(members: Cycle | list[str]) -> str:
    """Format a cycle's member names in sorted, comma-separated order.

    Args:
        members: The module names to format.

    Returns:
        Comma-separated sorted names.
    """
    return ", ".join(sorted(members))


def _compare_parent(parent: str, cur_set: set[Cycle], base_set: set[Cycle]) -> list[str]:
    """Compare current and baseline cycles for one parent package.

    Args:
        parent: The parent package name.
        cur_set: Current cycles under ``parent``.
        base_set: Baseline cycles under ``parent``.

    Returns:
        Human-readable problem messages for ``parent``.
    """
    problems: list[str] = []
    for cycle in sorted(cur_set - base_set, key=lambda c: (-len(c), sorted(c))):
        # A strict subset of a baseline cycle is reported below as a shrunk baseline.
        if any(cycle < base for base in base_set):
            continue
        overlaps = [base for base in base_set if cycle & base]
        if not overlaps:
            problems.append(f"{parent}: new import cycle ({_fmt(cycle)}); break the cycle")
            continue
        extra = sorted(cycle - set().union(*overlaps))
        if extra:
            problems.append(
                f"{parent}: import cycle grew ({_fmt(cycle)}; added {_fmt(extra)}); break the cycle"
            )
        else:
            problems.append(f"{parent}: import cycles merged ({_fmt(cycle)}); break the cycle")
    for base in sorted(base_set - cur_set, key=lambda c: (-len(c), sorted(c))):
        if any(cycle > base for cycle in cur_set):
            continue
        if any(cycle < base for cycle in cur_set):
            problems.append(
                f"{parent}: import cycle shrank ({_fmt(base)}); update its line in the baseline"
            )
        else:
            problems.append(
                f"{parent}: import cycle broken ({_fmt(base)}); remove its line from the baseline"
            )
    return problems


def compare(now: CycleMap, allowed: CycleMap) -> list[str]:
    """Return one problem for each cycle that breaks the ratchet baseline.

    Args:
        now: The current sibling-module cycles.
        allowed: The baseline cycles that each parent package may still hold.

    Returns:
        The problem lines, sorted by parent package. An empty list means the check passes.

    Examples:
        >>> compare({"p": [frozenset({"a", "b"})]}, {})
        ['p: new import cycle (a, b); break the cycle']
        >>> compare({}, {"p": [frozenset({"a", "b"})]})
        ['p: import cycle broken (a, b); remove its line from the baseline']
    """
    problems: list[str] = []
    for parent in sorted(set(now) | set(allowed)):
        problems.extend(
            _compare_parent(parent, set(now.get(parent, ())), set(allowed.get(parent, ())))
        )
    return problems


def read_baseline(path: Path = BASELINE) -> CycleMap:
    """Read the ratchet baseline: ``<parent>: <m1>, <m2>, ...`` on each line.

    Args:
        path: The baseline file.

    Returns:
        ``{parent: [cycle, ...]}``, or ``{}`` when ``path`` does not exist.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     f = Path(tmp) / "b.txt"
        ...     _ = f.write_text("# comment\\n\\np: b, a\\n")
        ...     sorted(read_baseline(f)["p"][0]), read_baseline(Path(tmp) / "missing.txt")
        (['a', 'b'], {})
    """
    if not path.exists():
        return {}
    by_parent: dict[str, list[Cycle]] = defaultdict(list)
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parent, rest = line.split(":", maxsplit=1)
        members = frozenset(item.strip() for item in rest.split(",") if item.strip())
        by_parent[parent.strip()].append(members)
    return {
        parent: sorted(cycles, key=lambda c: (-len(c), sorted(c)))
        for parent, cycles in sorted(by_parent.items())
    }


def write_baseline(now: CycleMap, path: Path = BASELINE) -> int:
    """Write every current cycle to ``path``, largest first.

    Args:
        now: The current sibling-module cycles.
        path: The baseline file to write.

    Returns:
        The number of cycles written.
    """
    head = (
        "# Import cycles that the package may still hold "
        "(scripts/check_import_cycles.py, #16384).\n"
        "# <parent>: <member>, <member>, ... Remove a member or line when a cycle shrinks "
        "or breaks. Delete this file when it is empty.\n"
    )
    rows = sorted(
        ((parent, cycle) for parent, cycles in now.items() for cycle in cycles),
        key=lambda item: (-len(item[1]), item[0], sorted(item[1])),
    )
    body = "".join(f"{parent}: {_fmt(cycle)}\n" for parent, cycle in rows)
    path.write_text(head + body, encoding="utf-8")
    return len(rows)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Check the package's import cycles against the baseline, or update the baseline.

    Args:
        argv: Command-line arguments, or None for ``sys.argv[1:]``.
        root: The repository's root, with the baseline under ``scripts/``.

    Returns:
        0 when current cycles match the baseline (or after ``--update``), else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="Write the baseline.")
    args = parser.parse_args(argv)
    now = find_cycles(sibling_graphs(root, tracked_python(root)))
    baseline = root / BASELINE.relative_to(ROOT)
    if args.update:
        print(f"Wrote {write_baseline(now, baseline)} cycles to {baseline.name}")
        return 0
    problems = compare(now, read_baseline(baseline))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
