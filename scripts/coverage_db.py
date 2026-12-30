"""Read, prune and combine dynamic-context coverage databases (#13458).

``pytest --cov-context=test`` writes each test's lines and arcs to a SQLite database
(``.coverage``). A pull request restores ``main``'s database and runs only the tests that
executed changed files. It then prunes stale rows for changed files and re-run or deleted
tests, and combines the result with the selective run. ``coverage report`` still enforces
``fail_under`` from ``.coveragerc`` over the whole package.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REQUIRED_TABLES = frozenset({"file", "context"})
DATA_TABLES = ("arc", "line_bits")
_SELECT_BY_FILE = {
    "arc": (
        "SELECT DISTINCT c.context FROM arc d JOIN context c ON d.context_id = c.id "
        "WHERE d.file_id = ? AND length(c.context) > 0"
    ),
    "line_bits": (
        "SELECT DISTINCT c.context FROM line_bits d JOIN context c ON d.context_id = c.id "
        "WHERE d.file_id = ? AND length(c.context) > 0"
    ),
}
_DELETE_BY_FILE = {
    "arc": "DELETE FROM arc WHERE file_id = ?",
    "line_bits": "DELETE FROM line_bits WHERE file_id = ?",
}
# No index starts with context_id, so each of these scans the whole table. One statement
# deletes every context: one per context took over 11 minutes in CI (#16271).
_DELETE_BY_CTX = {
    "arc": "DELETE FROM arc WHERE context_id IN (SELECT id FROM drop_context)",
    "line_bits": "DELETE FROM line_bits WHERE context_id IN (SELECT id FROM drop_context)",
}


def normalize_path(raw: str, root: Path) -> str:
    """Return ``raw`` as a POSIX path relative to ``root`` when possible.

    Args:
        raw: A path string from a coverage database or context label.
        root: The repository's root.

    Returns:
        The normalized relative POSIX path, or the cleaned POSIX string.
    """
    cleaned = raw.replace("\\", "/")
    root_posix = root.resolve().as_posix().rstrip("/") + "/"
    raw_root = root.as_posix().rstrip("/") + "/"
    if cleaned.startswith(root_posix):
        return cleaned[len(root_posix) :]
    if cleaned.startswith(raw_root):
        return cleaned[len(raw_root) :]
    return cleaned.removeprefix("./")


def context_owner(context: str, root: Path) -> str:
    """Return the test or module file path that owns a dynamic coverage context.

    pytest-cov writes contexts as ``<file>::<node>|<phase>``.

    Args:
        context: A context label from the ``context`` table.
        root: The repository's root.

    Returns:
        The normalized owning file path, or ``""`` for the empty context.
    """
    if not context:
        return ""
    return normalize_path(context.partition("::")[0], root)


def _is_valid_db(db_path: Path) -> bool:
    """Return whether ``db_path`` is a readable coverage SQLite database.

    Args:
        db_path: Candidate ``.coverage`` file path.

    Returns:
        True when the file opens as SQLite and holds the expected tables.
    """
    if not db_path.is_file():
        return False
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
            tables = {
                row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
    except sqlite3.Error:
        return False
    return tables >= REQUIRED_TABLES and bool(set(DATA_TABLES) & tables)


def load_base_coverage(source: Path) -> tuple[Path, str] | None:
    """Load a base coverage database from a bundle folder or a ``.coverage`` file.

    A bundle folder holds ``.coverage`` and ``commit.txt``. A plain file returns an
    empty commit string.

    Args:
        source: Path to the bundle folder or ``.coverage`` file.

    Returns:
        ``(db_path, commit_sha)`` when valid, else None.
    """
    if source.is_dir():
        db_path = source / ".coverage"
        commit_file = source / "commit.txt"
        sha = commit_file.read_text(encoding="utf-8").strip() if commit_file.is_file() else ""
    else:
        db_path = source
        sha = ""
    if not _is_valid_db(db_path):
        return None
    return db_path, sha


def save_base_coverage(cov_file: Path, out_dir: Path, sha: str) -> None:
    """Save ``cov_file`` and ``sha`` as a reusable base coverage bundle.

    Args:
        cov_file: Path to the ``.coverage`` SQLite database from a full run.
        out_dir: Folder to write ``.coverage`` and ``commit.txt`` into.
        sha: Git commit SHA that produced ``cov_file``.

    Raises:
        FileNotFoundError: When ``cov_file`` does not exist.
    """
    if not cov_file.is_file():
        raise FileNotFoundError(f"Coverage database not found: {cov_file}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cov_file, out_dir / ".coverage")
    (out_dir / "commit.txt").write_text(f"{sha.strip()}\n", encoding="utf-8")


def _present_data_tables(con: sqlite3.Connection) -> tuple[str, ...]:
    """Return the data tables (``arc`` and ``line_bits``) that exist in ``con``.

    Args:
        con: Open SQLite connection to a coverage database.

    Returns:
        Tuple of existing table names from :data:`DATA_TABLES`.
    """
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return tuple(name for name in DATA_TABLES if name in tables)


def tests_for_files(db_path: Path, rel_paths: set[str], root: Path) -> tuple[set[str], set[str]]:
    """Find every test or doctest file whose dynamic context executed ``rel_paths``.

    Args:
        db_path: Path to a valid ``.coverage`` database with dynamic contexts.
        rel_paths: Relative POSIX source file paths to look up.
        root: The repository's root.

    Returns:
        ``(test_files, covered_files)`` where ``covered_files`` is the subset of
        ``rel_paths`` that had at least one non-empty context in ``db_path``.
    """
    if not rel_paths:
        return set(), set()
    targets = {normalize_path(p, root) for p in rel_paths}
    tests: set[str] = set()
    covered: set[str] = set()
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        # Match normalized paths in Python so both relative and absolute DB entries work.
        id_to_path = {
            fid: norm
            for fid, raw in con.execute("SELECT id, path FROM file")
            if (norm := normalize_path(raw, root)) in targets
        }
        if not id_to_path:
            return set(), set()
        for table in _present_data_tables(con):
            query = _SELECT_BY_FILE[table]
            for fid, norm_path in id_to_path.items():
                for (ctx,) in con.execute(query, (fid,)):
                    owner = context_owner(ctx, root)
                    if owner:
                        tests.add(owner)
                        covered.add(norm_path)
    return tests, covered


def prune_coverage_db(
    base_db: Path,
    out_db: Path,
    prune_files: set[str],
    delete_files: set[str],
    prune_contexts: set[str],
    root: Path,
) -> None:
    """Copy ``base_db`` to ``out_db`` and remove stale file and test-context rows.

    Purges all rows for changed source files and for re-run or deleted tests.
    No uncovered line or branch can then hide behind stale ``main`` data.

    Args:
        base_db: Source ``.coverage`` database (never modified).
        out_db: Destination path for the pruned copy.
        prune_files: Relative POSIX paths of modified or added source files to purge.
        delete_files: Relative POSIX paths of deleted source files to remove whole.
        prune_contexts: Relative POSIX paths of re-run, edited or deleted test files.
        root: The repository's root.
    """
    shutil.copy2(base_db, out_db)
    drop_data_files = {normalize_path(p, root) for p in prune_files | delete_files}
    drop_file_rows = {normalize_path(p, root) for p in delete_files}
    drop_ctx_owners = {normalize_path(p, root) for p in prune_contexts}
    with sqlite3.connect(out_db) as con:
        data_tables = _present_data_tables(con)
        file_rows = [
            (fid, normalize_path(raw, root))
            for fid, raw in con.execute("SELECT id, path FROM file")
        ]
        drop_fids = [(fid,) for fid, norm in file_rows if norm in drop_data_files]
        del_fids = [(fid,) for fid, norm in file_rows if norm in drop_file_rows]
        drop_cids = [
            (cid,)
            for cid, ctx in con.execute("SELECT id, context FROM context WHERE length(context) > 0")
            if context_owner(ctx, root) in drop_ctx_owners
        ]
        con.execute("CREATE TEMP TABLE drop_context (id INTEGER PRIMARY KEY)")
        con.executemany("INSERT INTO drop_context VALUES (?)", drop_cids)
        # Delete stale arc and line rows before dropping deleted file entries.
        for table in data_tables:
            con.executemany(_DELETE_BY_FILE[table], drop_fids)
            con.execute(_DELETE_BY_CTX[table])
        con.executemany("DELETE FROM file WHERE id = ?", del_fids)
        con.commit()


def _run_coverage(args: list[str], cwd: Path, env: dict[str, str]) -> int:
    """Run ``python -m coverage`` with ``args`` and return its exit status.

    Args:
        args: Arguments after ``python -m coverage``.
        cwd: Working directory for the command.
        env: Process environment.

    Returns:
        The subprocess return code.
    """
    return subprocess.run([sys.executable, "-m", "coverage", *args], cwd=cwd, env=env).returncode


def merge_and_report(
    base_db: Path,
    pr_db: Path | None,
    prune_files: set[str],
    delete_files: set[str],
    prune_contexts: set[str],
    root: Path,
    *,
    out_cov: Path | None = None,
    xml_out: Path | None = None,
    rcfile: Path | None = None,
) -> int:
    """Combine a pruned ``base_db`` with ``pr_db``, write XML and check ``fail_under``.

    Args:
        base_db: Base branch ``.coverage`` database.
        pr_db: Selective run ``.coverage`` database, or None when no test ran.
        prune_files: Changed source files whose old rows must be purged.
        delete_files: Deleted source files whose rows and file records must be removed.
        prune_contexts: Re-run, edited or deleted test files whose contexts must be purged.
        root: The repository's root.
        out_cov: Output combined ``.coverage`` path. Defaults to ``root / ".coverage"``.
        xml_out: Optional path for ``coverage xml`` output.
        rcfile: Optional ``.coveragerc`` path. Defaults to coverage's auto-discovery.

    Returns:
        Exit code: 0 when combine, XML export and ``coverage report`` all succeed.
    """
    dest = out_cov or (root / ".coverage")
    rc = [f"--rcfile={rcfile}"] if rcfile is not None else []
    env = {**os.environ, "COVERAGE_FILE": str(dest)}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        pruned = tmp_dir / ".coverage.base"
        start = time.monotonic()
        prune_coverage_db(base_db, pruned, prune_files, delete_files, prune_contexts, root)
        print(f"coverage-db: pruned main's data in {time.monotonic() - start:.1f} s.", flush=True)
        if dest.exists():
            dest.unlink()
        if pr_db is not None and pr_db.is_file():
            # Copy pr_db so combine never modifies or deletes the caller's file.
            pr_copy = tmp_dir / ".coverage.pr"
            shutil.copy2(pr_db, pr_copy)
            code = _run_coverage(["combine", *rc, "--keep", str(pruned), str(pr_copy)], root, env)
            if code != 0:
                return code
        else:
            shutil.copy2(pruned, dest)
    if xml_out is not None:
        code = _run_coverage(["xml", *rc, "-o", str(xml_out)], root, env)
        if code != 0:
            return code
    return _run_coverage(["report", *rc], root, env)
