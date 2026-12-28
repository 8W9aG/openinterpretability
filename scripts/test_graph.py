"""Static import graphs for causal test selection (#13458).

Builds reverse import maps for package modules and scripts. The selector uses them when
dynamic coverage contexts do not list a new, deleted or constants-only module.
"""

from __future__ import annotations

import ast
import re
import subprocess
from fnmatch import fnmatch
from pathlib import Path


def matches_any(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    """Return whether ``path`` matches any ``fnmatch`` glob in ``patterns``.

    Args:
        path: Relative POSIX path.
        patterns: Glob patterns.

    Returns:
        True when at least one pattern matches ``path``.
    """
    return any(fnmatch(path, pat) for pat in patterns)


def expand_rules(patterns: list[str] | tuple[str, ...], root: Path) -> set[str]:
    """Expand configured test paths or globs relative to ``root`` into existing files.

    Args:
        patterns: Literal test paths or glob patterns.
        root: The repository's root.

    Returns:
        Set of existing relative POSIX file paths.
    """
    out: set[str] = set()
    for pat in patterns:
        if any(ch in pat for ch in "*?["):
            for match in root.glob(pat):
                if match.is_file():
                    out.add(match.relative_to(root).as_posix())
        elif (root / pat).is_file():
            out.add(pat)
    return out


def is_test_file(path: str) -> bool:
    """Return whether ``path`` is a pytest test module under ``tests/``.

    Args:
        path: Relative POSIX path.

    Returns:
        True when ``path`` sits in ``tests/`` and its basename matches ``test_*.py``.
    """
    p = Path(path)
    return (
        bool(p.parts) and p.parts[0] == "tests" and p.name.startswith("test_") and p.suffix == ".py"
    )


def is_package_py(path: str, pkgs: tuple[str, ...]) -> bool:
    """Return whether ``path`` is a Python module inside any configured package.

    Args:
        path: Relative POSIX path.
        pkgs: Configured package folder names.

    Returns:
        True when ``path`` sits under one of ``pkgs`` and ends in ``.py``.
    """
    return path.endswith(".py") and any(path.startswith(f"{pkg}/") for pkg in pkgs)


def match_path_rules(path: str, rules: dict[str, list[str] | str]) -> tuple[bool, bool, list[str]]:
    """Match ``path`` against configured ``path_rules``.

    Args:
        path: Relative POSIX path.
        rules: Mapping from glob pattern to ``"*"`` (full suite) or a list of test patterns.

    Returns:
        ``(matched, force_full, test_patterns)``.
    """
    matched = False
    patterns: list[str] = []
    for glob, target in rules.items():
        if fnmatch(path, glob):
            matched = True
            if target == "*":
                return True, True, []
            patterns.extend(target)
    return matched, False, patterns


def git_lines(root: Path, *args: str) -> list[str]:
    """Run git in ``root`` and return non-empty stdout lines.

    Args:
        root: The repository's root.
        *args: Git subcommand and arguments.

    Returns:
        Non-empty output lines.
    """
    out = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return [line for line in out.stdout.splitlines() if line]


def is_ancestor(ancestor: str, descendant: str, root: Path) -> bool:
    """Return whether ``ancestor`` is a git ancestor of ``descendant``.

    Args:
        ancestor: Candidate ancestor commit SHA or ref.
        descendant: Descendant commit SHA or ref.
        root: The repository's root.

    Returns:
        True when ``git merge-base --is-ancestor`` exits 0.
    """
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0


def changed_paths(
    base_commit: str, root: Path, *, include_worktree: bool
) -> tuple[list[str], list[str]]:
    """Return existing changed paths and deleted paths relative to ``base_commit``.

    Uses ``--no-renames`` so a moved file appears as both a deletion and an addition.

    Args:
        base_commit: Ancestor commit SHA or ref to diff from.
        root: The repository's root.
        include_worktree: When True, include staged, unstaged and untracked files.

    Returns:
        ``(existing_changed, deleted)`` as sorted POSIX path lists.
    """
    lines = git_lines(root, "diff", "--name-status", "--no-renames", base_commit, "HEAD")
    if include_worktree:
        lines += git_lines(root, "diff", "--name-status", "--no-renames", "HEAD")
    existing: set[str] = set()
    deleted: set[str] = set()
    for line in lines:
        status, _, path = line.partition("\t")
        if not path:
            continue
        if status.startswith("D") and not (root / path).exists():
            deleted.add(path)
            existing.discard(path)
        elif (root / path).exists():
            existing.add(path)
            deleted.discard(path)
    if include_worktree:
        # Include new untracked files that git diff does not report.
        for path in git_lines(root, "ls-files", "--others", "--exclude-standard"):
            if (root / path).exists():
                existing.add(path)
                deleted.discard(path)
    return sorted(existing), sorted(deleted)


def module_name(path: str) -> str:
    """Return the dotted Python module name for a repository-relative ``.py`` path.

    Args:
        path: Relative path such as ``pkg/core/stats.py``.

    Returns:
        Dotted module name (``__init__.py`` resolves to its package).
    """
    parts = Path(path).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _resolve_from_base(rel_path: Path, node: ast.ImportFrom) -> str:
    """Resolve the dotted base module of an ``ast.ImportFrom`` node.

    Args:
        rel_path: Repository-relative path of the file holding ``node``.
        node: The ``ImportFrom`` AST node.

    Returns:
        The resolved dotted module name, or ``""`` when unresolvable.
    """
    base = node.module or ""
    if node.level == 0:
        return base
    parts = rel_path.with_suffix("").parts
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if node.level > len(parts):
        return ""
    parent = parts[: len(parts) - node.level]
    return ".".join((*parent, base)) if base else ".".join(parent)


def _longest_module(dotted: str, mod_names: set[str]) -> str:
    """Return the longest prefix of ``dotted`` that exists in ``mod_names``.

    Args:
        dotted: Dotted name such as ``pkg.mod.Class.attr``.
        mod_names: Known module names.

    Returns:
        Matching module name, or ``""`` when none matches.
    """
    parts = dotted.split(".")
    for end in range(len(parts), 0, -1):
        cand = ".".join(parts[:end])
        if cand in mod_names:
            return cand
    return ""


def _ast_module_refs(
    root: Path, rel_path: Path, mod_names: set[str], pkg_prefixes: tuple[str, ...]
) -> set[str]:
    """Return modules in ``mod_names`` imported or named by string literals in ``rel_path``.

    Args:
        root: The repository's root.
        rel_path: Repository-relative Python file path to parse.
        mod_names: Known package module names.
        pkg_prefixes: Package prefixes with trailing dots (for example ``("pkg.",)``).

    Returns:
        Referenced module names present in ``mod_names``.
    """
    try:
        tree = ast.parse((root / rel_path).read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    refs: set[str] = set()
    for node in ast.walk(tree):
        cands: list[str] = []
        if isinstance(node, ast.Import):
            cands = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from_base(rel_path, node)
            if base:
                for alias in node.names:
                    sub = f"{base}.{alias.name}" if alias.name != "*" else base
                    cands.append(sub if sub in mod_names else base)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith(pkg_prefixes)
        ):
            # Catch monkeypatch.setattr("pkg.mod.fn", ...) and importlib string targets.
            cands.append(_longest_module(node.value, mod_names))
        for cand in cands:
            if cand in mod_names:
                refs.add(cand)
    return refs


def package_graphs(
    root: Path, pkgs: tuple[str, ...], extra_paths: set[str] = frozenset()
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build reverse package imports and direct test-file importers.

    Args:
        root: The repository's root.
        pkgs: Configured package folders.
        extra_paths: More package paths (for example deleted modules) to include.

    Returns:
        ``(rev_pkg, direct_tests)`` keyed by dotted module name.
    """
    pkg_files = [
        p.relative_to(root)
        for pkg in pkgs
        if (root / pkg).is_dir()
        for p in sorted((root / pkg).rglob("*.py"))
    ]
    mod_to_rel = {module_name(p.as_posix()): p for p in pkg_files}
    # Keep deleted modules in mod_names so tests still importing them are selected.
    mod_names = set(mod_to_rel) | {module_name(p) for p in extra_paths}
    prefixes = tuple(f"{pkg}." for pkg in pkgs)
    rev_pkg: dict[str, set[str]] = {m: set() for m in mod_names}
    for mod, rel in mod_to_rel.items():
        for dep in _ast_module_refs(root, rel, mod_names, prefixes):
            if dep != mod:
                rev_pkg[dep].add(mod)
    direct_tests: dict[str, set[str]] = {m: set() for m in mod_names}
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        for test in sorted(tests_dir.rglob("test_*.py")):
            rel_test = test.relative_to(root)
            rel_str = rel_test.as_posix()
            for dep in _ast_module_refs(root, rel_test, mod_names, prefixes):
                direct_tests[dep].add(rel_str)
    return rev_pkg, direct_tests


def transitive_tests(
    seeds: set[str], rev_graph: dict[str, set[str]], direct_tests: dict[str, set[str]]
) -> set[str]:
    """Return all tests reachable through ``rev_graph`` starting from ``seeds``.

    Args:
        seeds: Changed module names or script paths.
        rev_graph: Reverse dependency adjacency map.
        direct_tests: Direct test importers per node.

    Returns:
        Set of affected test file paths.
    """
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in rev_graph.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    out: set[str] = set()
    for node in seen:
        out |= direct_tests.get(node, set())
    return out


def _script_imports(path: Path, by_stem: dict[str, str]) -> set[str]:
    """Return sibling scripts imported by ``path``.

    Args:
        path: Script file path.
        by_stem: Mapping from script stem to relative POSIX script path.

    Returns:
        Set of relative script paths imported by ``path``.
    """
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return set()
    found: set[str] = set()
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module.split(".")[0]]
            if node.module == "scripts":
                names += [a.name for a in node.names]
        for name in names:
            if name in by_stem:
                found.add(by_stem[name])
    return found


def script_graphs(
    root: Path, extra_scripts: set[str] = frozenset()
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Build reverse script imports and test files referencing each script.

    Args:
        root: The repository's root.
        extra_scripts: More script paths (for example deleted scripts) to include.

    Returns:
        ``(rev_scripts, direct_tests)`` keyed by relative POSIX script path.
    """
    scripts_dir = root / "scripts"
    existing = (
        sorted(p.relative_to(root).as_posix() for p in scripts_dir.rglob("*.py"))
        if scripts_dir.is_dir()
        else []
    )
    all_scripts = sorted(set(existing) | set(extra_scripts))
    if not all_scripts:
        return {}, {}
    by_stem = {Path(s).stem: s for s in all_scripts}
    rev_scripts: dict[str, set[str]] = {s: set() for s in all_scripts}
    for s in existing:
        for dep in _script_imports(root / s, by_stem):
            if dep != s:
                rev_scripts[dep].add(s)
    direct_tests: dict[str, set[str]] = {s: set() for s in all_scripts}
    tests_dir = root / "tests"
    if tests_dir.is_dir():
        # Match tests that mention scripts and name a script's stem as a whole word.
        for test in sorted(tests_dir.rglob("test_*.py")):
            text = test.read_text(encoding="utf-8", errors="replace")
            if "scripts" not in text:
                continue
            rel_str = test.relative_to(root).as_posix()
            for stem, spath in by_stem.items():
                if re.search(rf"\b{re.escape(stem)}\b", text):
                    direct_tests[spath].add(rel_str)
    return rev_scripts, direct_tests
