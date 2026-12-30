"""Tests for scripts/coverage_db.py (#13458)."""

from __future__ import annotations

import importlib
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
coverage_db = importlib.import_module("coverage_db")


def _make_sample_project(root: Path) -> tuple[Path, Path]:
    """Create a tiny two-module package and two tests with 100% branch coverage."""
    (root / "pkg").mkdir()
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "a.py").write_text(
        "def f(x):\n    if x > 0:\n        return x\n    return -x\n", encoding="utf-8"
    )
    (root / "pkg" / "b.py").write_text("def g(y):\n    return y + 1\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text(
        "from pkg.a import f\n\ndef test_f():\n    assert f(2) == 2\n    assert f(-2) == 2\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_b.py").write_text(
        "from pkg.b import g\n\ndef test_g():\n    assert g(1) == 2\n",
        encoding="utf-8",
    )
    rc = root / ".coveragerc"
    rc.write_text(
        "[run]\nbranch = true\nrelative_files = true\n[report]\nfail_under = 100\n",
        encoding="utf-8",
    )
    db = root / "base.coverage"
    env = {**os.environ, "COVERAGE_FILE": str(db)}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--cov=pkg",
            f"--cov-config={rc}",
            "--cov-context=test",
            "--cov-report=",
            "-q",
        ],
        cwd=root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return db, rc


def test_normalize_path_and_context_owner(tmp_path):
    abs_path = str((tmp_path / "pkg" / "a.py").resolve())
    assert coverage_db.normalize_path(abs_path, tmp_path) == "pkg/a.py"
    assert coverage_db.normalize_path("./pkg\\a.py", tmp_path) == "pkg/a.py"
    assert coverage_db.normalize_path("pkg/a.py", tmp_path) == "pkg/a.py"
    # Non-resolved root prefix branch when root itself is relative or symlinked.
    rel_root = Path("sub/repo")
    assert coverage_db.normalize_path("sub/repo/pkg/a.py", rel_root) == "pkg/a.py"
    assert coverage_db.context_owner("", tmp_path) == ""
    assert coverage_db.context_owner("tests/test_a.py::test_f|run", tmp_path) == "tests/test_a.py"
    assert coverage_db.context_owner(f"{abs_path}::pkg.a.f|run", tmp_path) == "pkg/a.py"


def test_load_and_save_base_coverage(tmp_path):
    assert coverage_db.load_base_coverage(tmp_path / "missing") is None
    bad = tmp_path / "not_sqlite"
    bad.write_text("not a database", encoding="utf-8")
    assert coverage_db.load_base_coverage(bad) is None

    empty_db = tmp_path / "empty.sqlite"
    with sqlite3.connect(empty_db) as con:
        con.execute("CREATE TABLE other (id INT)")
    assert coverage_db.load_base_coverage(empty_db) is None

    db, _ = _make_sample_project(tmp_path)
    assert coverage_db.load_base_coverage(db) == (db, "")

    bundle = tmp_path / "bundle"
    with pytest.raises(FileNotFoundError, match="Coverage database not found"):
        coverage_db.save_base_coverage(tmp_path / "nope", bundle, "abc123")
    coverage_db.save_base_coverage(db, bundle, "abc123\n")
    assert coverage_db.load_base_coverage(bundle) == (bundle / ".coverage", "abc123")
    (bundle / "commit.txt").unlink()
    assert coverage_db.load_base_coverage(bundle) == (bundle / ".coverage", "")


def test_tests_for_files_finds_dynamic_contexts_and_flags_uncovered(tmp_path):
    db, _ = _make_sample_project(tmp_path)
    assert coverage_db.tests_for_files(db, set(), tmp_path) == (set(), set())
    assert coverage_db.tests_for_files(db, {"pkg/missing.py"}, tmp_path) == (set(), set())

    tests, covered = coverage_db.tests_for_files(db, {"pkg/a.py", "pkg/__init__.py"}, tmp_path)
    assert tests == {"tests/test_a.py"}
    assert covered == {"pkg/a.py"}  # Empty __init__.py has no named test context.


def test_tests_for_files_works_with_line_bits_table(tmp_path):
    db = tmp_path / "lines.coverage"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE file (id INTEGER PRIMARY KEY, path TEXT)")
        con.execute("CREATE TABLE context (id INTEGER PRIMARY KEY, context TEXT)")
        con.execute("CREATE TABLE line_bits (file_id INTEGER, context_id INTEGER, numbits BLOB)")
        con.execute("INSERT INTO file VALUES (1, ?)", (str((tmp_path / "pkg/x.py").resolve()),))
        con.execute("INSERT INTO context VALUES (1, ''), (2, 'tests/test_x.py::test_it|run')")
        con.execute("INSERT INTO line_bits VALUES (1, 1, X'01'), (1, 2, X'02')")
    tests, covered = coverage_db.tests_for_files(db, {"pkg/x.py"}, tmp_path)
    assert tests == {"tests/test_x.py"}
    assert covered == {"pkg/x.py"}


@pytest.mark.parametrize("table", ["arc", "line_bits"])
def test_prune_deletes_all_contexts_in_one_statement(tmp_path, monkeypatch, table):
    """A delete by context scans the whole table, so a prune runs one, not one each (#16271)."""
    base = tmp_path / "base.coverage"
    with sqlite3.connect(base) as con:
        con.execute("CREATE TABLE file (id INTEGER PRIMARY KEY, path TEXT)")
        con.execute("CREATE TABLE context (id INTEGER PRIMARY KEY, context TEXT)")
        con.execute(f"CREATE TABLE {table} (file_id INTEGER, context_id INTEGER)")
        con.execute("INSERT INTO file VALUES (1, 'pkg/a.py'), (2, 'pkg/b.py')")
        con.execute("INSERT INTO context VALUES (1, ''), (2, 'tests/test_keep.py::test_k|run')")
        con.executemany(
            "INSERT INTO context VALUES (?, ?)",
            [(i, f"tests/test_rerun.py::test_{i}|run") for i in range(3, 53)],
        )
        rows = [(fid, cid) for fid in (1, 2) for cid in range(1, 53)]
        con.executemany(f"INSERT INTO {table} VALUES (?, ?)", rows)

    statements: list[str] = []
    connect = sqlite3.connect

    def traced_connect(*args, **kwargs):
        con = connect(*args, **kwargs)
        con.set_trace_callback(statements.append)
        return con

    monkeypatch.setattr(coverage_db.sqlite3, "connect", traced_connect)
    out = tmp_path / "pruned.coverage"
    coverage_db.prune_coverage_db(base, out, {"pkg/b.py"}, set(), {"tests/test_rerun.py"}, tmp_path)
    monkeypatch.undo()

    by_context = [s for s in statements if s.startswith(f"DELETE FROM {table} WHERE context_id")]
    assert len(by_context) == 1
    with sqlite3.connect(out) as con:
        left = con.execute(f"SELECT file_id, context_id FROM {table} ORDER BY 1, 2").fetchall()
    assert left == [(1, 1), (1, 2)]


def test_prune_and_merge_catches_uncovered_branch_and_deleted_test(tmp_path):
    base_db, rc = _make_sample_project(tmp_path)

    # Selective run of test_a alone merges with pruned base_db and passes 100%.
    pr_db = tmp_path / "pr_ok.coverage"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "tests/test_a.py",
            "--cov=pkg",
            f"--cov-config={rc}",
            "--cov-context=test",
            "--cov-report=",
            "--cov-fail-under=0",
            "-q",
        ],
        cwd=tmp_path,
        env={**os.environ, "COVERAGE_FILE": str(pr_db)},
        check=True,
        capture_output=True,
    )
    xml_out = tmp_path / "coverage.xml"
    existing_cov = tmp_path / ".coverage"
    existing_cov.write_text("stale", encoding="utf-8")
    code = coverage_db.merge_and_report(
        base_db,
        pr_db,
        prune_files={"pkg/a.py"},
        delete_files=set(),
        prune_contexts={"tests/test_a.py"},
        root=tmp_path,
        xml_out=xml_out,
        rcfile=rc,
    )
    assert code == 0 and xml_out.is_file()

    # Deleting test_b with no PR run drops pkg/b.py coverage below 100% and fails.
    fail_code = coverage_db.merge_and_report(
        base_db,
        None,
        prune_files=set(),
        delete_files=set(),
        prune_contexts={"tests/test_b.py"},
        root=tmp_path,
        out_cov=tmp_path / ".cov_deleted_test",
        rcfile=rc,
    )
    assert fail_code != 0

    # Adding an uncovered branch in pkg/a.py fails even though base_db covered pkg/a.py.
    (tmp_path / "pkg" / "a.py").write_text(
        "def f(x):\n    if x > 10:\n        return 99\n    if x > 0:\n        return x\n"
        "    return -x\n",
        encoding="utf-8",
    )
    pr_bad = tmp_path / "pr_bad.coverage"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "tests/test_a.py",
            "--cov=pkg",
            f"--cov-config={rc}",
            "--cov-context=test",
            "--cov-report=",
            "--cov-fail-under=0",
            "-q",
        ],
        cwd=tmp_path,
        env={**os.environ, "COVERAGE_FILE": str(pr_bad)},
        check=True,
        capture_output=True,
    )
    bad_code = coverage_db.merge_and_report(
        base_db,
        pr_bad,
        prune_files={"pkg/a.py"},
        delete_files=set(),
        prune_contexts={"tests/test_a.py"},
        root=tmp_path,
        out_cov=tmp_path / ".cov_bad_branch",
        rcfile=rc,
    )
    assert bad_code != 0


def test_merge_handles_deleted_source_file_and_subprocess_errors(tmp_path, monkeypatch):
    base_db, rc = _make_sample_project(tmp_path)
    (tmp_path / "pkg" / "b.py").unlink()
    code = coverage_db.merge_and_report(
        base_db,
        None,
        prune_files=set(),
        delete_files={"pkg/b.py"},
        prune_contexts={"tests/test_b.py"},
        root=tmp_path,
        out_cov=tmp_path / ".cov_del_src",
        xml_out=tmp_path / "del.xml",
        rcfile=rc,
    )
    assert code == 0

    # Combine failure stops early cleanly.
    monkeypatch.setattr(coverage_db, "_run_coverage", lambda args, cwd, env: 2)
    assert (
        coverage_db.merge_and_report(
            base_db,
            base_db,
            set(),
            set(),
            set(),
            tmp_path,
            out_cov=tmp_path / ".cov_fail_combine",
            rcfile=rc,
        )
        == 2
    )

    # XML failure stops early before report.
    calls = []

    def fake_run(args, cwd, env):
        calls.append(args[0])
        return 3 if args[0] == "xml" else 0

    monkeypatch.setattr(coverage_db, "_run_coverage", fake_run)
    assert (
        coverage_db.merge_and_report(
            base_db,
            None,
            set(),
            set(),
            set(),
            tmp_path,
            out_cov=tmp_path / ".cov_fail_xml",
            xml_out=tmp_path / "x.xml",
            rcfile=rc,
        )
        == 3
    )
    assert calls == ["xml"]
