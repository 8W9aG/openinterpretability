"""Select and run only the tests that a branch's changes can affect (#13458).

The selector combines dynamic coverage contexts from ``main`` with static import graphs.
It also reads path-to-test rules from ``[tool.labinacan.test_selection]`` in
``pyproject.toml``. Any change to shared infrastructure or any unmapped file falls back
to the full test suite.

    python scripts/test_selection.py select --base origin/main --local
    python scripts/test_selection.py run --base origin/main --coverage --coverage-db .coverage-base
    python scripts/test_selection.py save-base --coverage-file .coverage --out-dir .coverage-base \
        --sha <sha>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coverage_db import (  # noqa: E402
    load_base_coverage,
    merge_and_report,
    save_base_coverage,
    tests_for_files,
)
from repo_config import data_only, packages, test_selection  # noqa: E402
from test_graph import (  # noqa: E402
    changed_paths,
    expand_rules,
    git_lines,
    is_ancestor,
    is_package_py,
    is_test_file,
    match_path_rules,
    matches_any,
    module_name,
    package_graphs,
    script_graphs,
    transitive_tests,
)

# Files whose change can alter any test's environment, collection or tooling.
SHARED_INFRA_GLOBS = (
    "tests/conftest.py",
    "tests/_*.py",
    "tests/fixtures/*",
    "pyproject.toml",
    "uv.lock",
    ".coveragerc",
    ".diff-cover.toml",
    "ruff.toml",
    ".pymarkdown.yml",
    ".yamllint.yml",
    ".pre-commit-config.yaml",
    ".github/workflows/*",
    "Makefile",
    "labinacan.mk",
    "scripts/test_selection.py",
    "scripts/test_graph.py",
    "scripts/coverage_db.py",
    "scripts/repo_config.py",
)
# Run the full suite once selected test files reach this share of all test files.
FULL_SUITE_SHARE = 0.75


@dataclass
class BaseCoverage:
    """Validated base coverage database and whether it may merge into a coverage report.

    Attributes:
        path: Path to the ``.coverage`` SQLite database.
        commit: Git SHA that produced the database, or the empty string when unknown.
        mergeable: True when ``commit`` is a verified ancestor of the diff base.
    """

    path: Path
    commit: str
    mergeable: bool


@dataclass
class Selection:
    """Result of causal test selection for one branch diff.

    Attributes:
        full: True when the full test suite must run.
        reason: Human-readable reason for the selection or fallback.
        targets: Sorted pytest paths (test files and package doctest files) to run.
        needs_coverage: True when package files or test files changed.
        prune_files: Changed or added package files to purge from ``base_db``.
        delete_files: Deleted package files to remove from ``base_db``.
        prune_contexts: Re-run, edited or deleted test files to purge from ``base_db``.
        base_db: Validated base database path for merging, or None.
    """

    full: bool
    reason: str
    targets: list[str] = field(default_factory=list)
    needs_coverage: bool = False
    prune_files: set[str] = field(default_factory=set)
    delete_files: set[str] = field(default_factory=set)
    prune_contexts: set[str] = field(default_factory=set)
    base_db: Path | None = None


def resolve_base_db(db_arg: Path | None, base: str, root: Path) -> tuple[BaseCoverage | None, str]:
    """Resolve ``db_arg`` against ``base`` and return the effective diff commit.

    If ``db_arg`` records an ancestor earlier than ``merge-base(base, HEAD)``, return that
    ancestor. Intervening changes on ``base`` are then also re-tested and pruned.

    Args:
        db_arg: Optional bundle directory or ``.coverage`` file path.
        base: Git base ref (for example ``origin/main``).
        root: The repository's root.

    Returns:
        ``(base_coverage_or_none, diff_base_commit)``.
    """
    merge_base = git_lines(root, "merge-base", base, "HEAD")[0]
    if db_arg is None:
        return None, merge_base
    loaded = load_base_coverage(db_arg)
    if loaded is None:
        return None, merge_base
    db_path, sha = loaded
    if sha:
        if not is_ancestor(sha, merge_base, root):
            return None, merge_base
        return BaseCoverage(db_path, sha, mergeable=True), sha
    return BaseCoverage(db_path, "", mergeable=False), merge_base


def _classify_changes(
    existing: list[str],
    deleted: list[str],
    root: Path,
    pkgs: tuple[str, ...],
    data_dirs: tuple[str, ...],
    cfg: dict,
) -> tuple[dict[str, set[str]], str | None]:
    """Classify all changed and deleted paths into selection buckets, or return a fallback reason.

    Args:
        existing: Sorted existing changed paths.
        deleted: Sorted deleted paths.
        root: The repository's root.
        pkgs: Configured package folders.
        data_dirs: Configured data-only prefixes.
        cfg: Parsed ``[tool.labinacan.test_selection]`` config.

    Returns:
        ``(buckets, fallback_reason)``. ``fallback_reason`` is non-None when full suite is needed.
    """
    infra = (*SHARED_INFRA_GLOBS, *cfg["shared_infra"])
    rules = cfg["path_rules"]
    buckets: dict[str, set[str]] = {
        "pkg_existing": set(),
        "pkg_deleted": set(),
        "scripts": set(),
        "scripts_deleted": set(),
        "tests_existing": set(),
        "tests_deleted": set(),
        "rule_targets": set(),
    }
    for path, is_del in [(p, False) for p in existing] + [(p, True) for p in deleted]:
        if matches_any(path, infra):
            return buckets, f"shared infrastructure changed: {path}"
        matched_rule, force_full, rule_pats = match_path_rules(path, rules)
        if force_full:
            return buckets, f"path rule forces full suite: {path}"
        if matched_rule:
            buckets["rule_targets"] |= expand_rules(rule_pats, root)
        if is_test_file(path):
            buckets["tests_deleted" if is_del else "tests_existing"].add(path)
        elif is_package_py(path, pkgs):
            buckets["pkg_deleted" if is_del else "pkg_existing"].add(path)
        elif path.startswith("scripts/") and path.endswith(".py"):
            buckets["scripts_deleted" if is_del else "scripts"].add(path)
        elif not matched_rule and not any(path.startswith(d) for d in data_dirs):
            # Fail closed on any file type the selector does not explicitly understand.
            return buckets, f"unmapped file changed: {path}"
    return buckets, None


def _select_package_targets(
    pkg_existing: set[str],
    pkg_deleted: set[str],
    base_cov: BaseCoverage | None,
    root: Path,
    pkgs: tuple[str, ...],
    cfg: dict,
) -> set[str]:
    """Select tests and doctests affected by changed or deleted package modules.

    Args:
        pkg_existing: Existing changed package ``.py`` paths.
        pkg_deleted: Deleted package ``.py`` paths.
        base_cov: Validated base coverage database, or None.
        root: The repository's root.
        pkgs: Configured package folders.
        cfg: Parsed ``[tool.labinacan.test_selection]`` config.

    Returns:
        Set of existing pytest target paths.
    """
    pkg_all = pkg_existing | pkg_deleted
    targets = set(pkg_existing)  # Existing changed modules run their own doctests.
    targets |= expand_rules(cfg["package_tests"], root)
    targets |= expand_rules(cfg["subprocess_tests"], root)
    rev_pkg, direct_tests = package_graphs(root, pkgs, extra_paths=pkg_deleted)
    covered: set[str] = set()
    if base_cov is not None:
        dyn_tests, covered = tests_for_files(base_cov.path, pkg_all, root)
        targets |= {t for t in dyn_tests if (root / t).is_file()}
        for path in covered:
            targets |= direct_tests.get(module_name(path), set())
    # Files absent from dynamic contexts (new or constants-only) use transitive static imports.
    uncovered_mods = {module_name(p) for p in pkg_all - covered}
    if uncovered_mods:
        targets |= transitive_tests(uncovered_mods, rev_pkg, direct_tests)
    return targets


def select_tests(
    base: str,
    root: Path = Path("."),
    *,
    coverage: bool = False,
    db_path: Path | None = None,
    include_worktree: bool = False,
) -> Selection:
    """Choose the minimal sound set of pytest targets for changes against ``base``.

    Args:
        base: Git base ref to compare against (for example ``origin/main``).
        root: The repository's root.
        coverage: When True, require a mergeable base coverage DB if code or tests changed.
        db_path: Optional base coverage bundle folder or ``.coverage`` file.
        include_worktree: When True, include local uncommitted and untracked changes.

    Returns:
        A :class:`Selection` describing either a full fallback or the selective targets.
    """
    base_cov, diff_base = resolve_base_db(db_path, base, root)
    existing, deleted = changed_paths(diff_base, root, include_worktree=include_worktree)
    if not existing and not deleted:
        return Selection(full=False, reason="no changed files", targets=[])
    pkgs, data_dirs, cfg = packages(root), data_only(root), test_selection(root)
    buckets, fallback = _classify_changes(existing, deleted, root, pkgs, data_dirs, cfg)
    if fallback is not None:
        return Selection(full=True, reason=fallback)
    pkg_all = buckets["pkg_existing"] | buckets["pkg_deleted"]
    tests_all = buckets["tests_existing"] | buckets["tests_deleted"]
    needs_cov = bool(pkg_all or tests_all)
    if coverage and needs_cov and (base_cov is None or not base_cov.mergeable):
        return Selection(full=True, reason="coverage requested with no valid base coverage DB")
    targets = set(buckets["rule_targets"]) | set(buckets["tests_existing"])
    if pkg_all:
        targets |= _select_package_targets(
            buckets["pkg_existing"], buckets["pkg_deleted"], base_cov, root, pkgs, cfg
        )
    scripts_all = buckets["scripts"] | buckets["scripts_deleted"]
    if scripts_all:
        rev_scripts, s_tests = script_graphs(root, extra_scripts=buckets["scripts_deleted"])
        targets |= transitive_tests(scripts_all, rev_scripts, s_tests)
        targets |= expand_rules(cfg["script_tests"], root)
    targets = {t for t in targets if (root / t).is_file()}
    total_tests = len(list((root / "tests").rglob("test_*.py"))) if (root / "tests").is_dir() else 0
    # Running nearly the whole suite through an explicit file list has no speed win.
    test_hits = sum(1 for t in targets if is_test_file(t))
    if total_tests and test_hits >= total_tests * FULL_SUITE_SHARE:
        return Selection(full=True, reason=f"selected {test_hits} of {total_tests} test files")
    return Selection(
        full=False,
        reason=f"selected {len(targets)} targets for {len(existing) + len(deleted)} changed files",
        targets=sorted(targets),
        needs_coverage=needs_cov,
        prune_files=set(buckets["pkg_existing"]),
        delete_files=set(buckets["pkg_deleted"]),
        prune_contexts=set(tests_all) | targets,
        base_db=base_cov.path if base_cov and base_cov.mergeable else None,
    )


def _pytest_cmd(workers: str, durations: int, extra: list[str]) -> list[str]:
    """Build the base pytest command prefix.

    Args:
        workers: Value for ``-n`` (for example ``auto`` or ``0``).
        durations: Value for ``--durations`` (0 omits the flag).
        extra: More pytest CLI arguments.

    Returns:
        Command list starting with ``sys.executable -m pytest``.
    """
    cmd = [sys.executable, "-m", "pytest", "-n", workers]
    if durations > 0:
        cmd.append(f"--durations={durations}")
    return [*cmd, *extra]


def _run_merged_coverage(
    sel: Selection, root: Path, base_cmd: list[str], cov_flags: list[str]
) -> int:
    """Run selective tests with coverage, then merge with pruned base coverage and report.

    Args:
        sel: Selective :class:`Selection` with a mergeable ``base_db``.
        root: The repository's root.
        base_cmd: Base pytest command prefix.
        cov_flags: ``--cov=<pkg>`` flags for the project's packages.

    Returns:
        Exit status from pytest or ``merge_and_report``.

    Raises:
        RuntimeError: When ``sel.base_db`` is missing.
    """
    print(
        f"test-selection: running {len(sel.targets)} targets with merged coverage ({sel.reason}).",
        flush=True,
    )
    if sel.base_db is None:
        raise RuntimeError("Merged coverage requires a valid base coverage database.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pr_db = tmp_dir / ".coverage.pr"
        if sel.targets:
            # Give pytest a clean child TMPDIR so LABINACAN_TEMP_CHECK does not flag this
            # temporary folder as a test leftover (#16076).
            pytest_tmp = tmp_dir / "pytest-tmp"
            pytest_tmp.mkdir()
            env = {**os.environ, "COVERAGE_FILE": str(pr_db), "TMPDIR": str(pytest_tmp)}
            # Defer fail_under until merge_and_report checks the whole combined package.
            cmd = [
                *base_cmd,
                *sel.targets,
                *cov_flags,
                "--cov-context=test",
                "--cov-report=",
                "--cov-fail-under=0",
            ]
            code = subprocess.run(cmd, cwd=root, env=env).returncode
            if code != 0:
                return code
        return merge_and_report(
            sel.base_db,
            pr_db if sel.targets else None,
            sel.prune_files,
            sel.delete_files,
            sel.prune_contexts,
            root,
            xml_out=root / "coverage.xml",
        )


def run_selection(
    sel: Selection,
    root: Path,
    *,
    coverage: bool,
    workers: str = "auto",
    durations: int = 15,
    extra: list[str] | None = None,
) -> int:
    """Execute pytest (and coverage merge when needed) for ``sel``.

    Args:
        sel: Output of :func:`select_tests`.
        root: The repository's root.
        coverage: Whether to measure and enforce branch coverage.
        workers: pytest-xdist worker count.
        durations: Number of slowest tests to report (0 disables).
        extra: Extra arguments forwarded to pytest.

    Returns:
        Exit status (0 on success).
    """
    cov_flags = [f"--cov={pkg}" for pkg in packages(root)]
    base_cmd = _pytest_cmd(workers, durations, extra or [])
    if sel.full:
        print(f"test-selection: running full suite ({sel.reason}).", flush=True)
        cmd = list(base_cmd)
        if coverage:
            cmd += [*cov_flags, "--cov-context=test", "--cov-report=xml", "--cov-report=term"]
        return subprocess.run(cmd, cwd=root).returncode
    if not coverage or not sel.needs_coverage:
        if coverage:
            # Remove any stale report so diff-cover skips non-package runs cleanly.
            (root / "coverage.xml").unlink(missing_ok=True)
        if not sel.targets:
            print(f"test-selection: no tests affected ({sel.reason}).", flush=True)
            return 0
        print(f"test-selection: running {len(sel.targets)} targets ({sel.reason}).", flush=True)
        return subprocess.run([*base_cmd, *sel.targets], cwd=root).returncode
    return _run_merged_coverage(sel, root, base_cmd, cov_flags)


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``select``, ``run`` and ``save-base``.

    Returns:
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(description="Causal test selection and execution.")
    sub = parser.add_subparsers(dest="command", required=True)
    # select and run share the same base-diff and coverage options.
    for name in ("select", "run"):
        p = sub.add_parser(name)
        p.add_argument("--base", required=True, help="Base git ref (for example origin/main).")
        p.add_argument("--coverage", action="store_true", help="Enforce merged branch coverage.")
        p.add_argument(
            "--coverage-db", type=Path, default=None, help="Base coverage folder or file."
        )
        p.add_argument(
            "--local", action="store_true", help="Include uncommitted and untracked edits."
        )
        if name == "select":
            p.add_argument("--json", action="store_true", help="Print selection as JSON.")
        else:
            p.add_argument("--workers", default="auto", help="pytest-xdist worker count.")
            p.add_argument("--durations", type=int, default=15, help="Slowest tests to display.")
    save = sub.add_parser("save-base")
    save.add_argument("--coverage-file", type=Path, required=True, help="Source .coverage file.")
    save.add_argument("--out-dir", type=Path, required=True, help="Output bundle folder.")
    save.add_argument("--sha", required=True, help="Git commit SHA of the coverage run.")
    return parser


def main(argv: list[str] | None = None, root: Path = Path(".")) -> int:
    """CLI entry point for ``scripts/test_selection.py``.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).
        root: Repository root folder.

    Returns:
        Exit status.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    # Split trailing "--" arguments manually so pytest flags pass through untouched.
    if "--" in raw:
        idx = raw.index("--")
        raw, extra = raw[:idx], raw[idx + 1 :]
    args = _parser().parse_args(raw)
    if args.command == "save-base":
        save_base_coverage(args.coverage_file, args.out_dir, args.sha)
        return 0
    sel = select_tests(
        args.base,
        root,
        coverage=args.coverage,
        db_path=args.coverage_db,
        include_worktree=args.local,
    )
    if args.command == "select":
        if args.json:
            payload = {
                "full": sel.full,
                "reason": sel.reason,
                "targets": sel.targets,
                "needs_coverage": sel.needs_coverage,
            }
            print(json.dumps(payload))
        else:
            print(f"# {'FULL' if sel.full else 'SELECTIVE'}: {sel.reason}")
            for target in sel.targets:
                print(target)
        return 0
    return run_selection(
        sel,
        root,
        coverage=args.coverage,
        workers=args.workers,
        durations=args.durations,
        extra=extra,
    )


if __name__ == "__main__":
    sys.exit(main())
