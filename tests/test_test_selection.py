"""Tests for scripts/test_graph.py, scripts/test_selection.py and make test-changed (#13458)."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
MAKEFILE = ROOT / "labinacan.mk"

sys.path.insert(0, str(ROOT / "scripts"))
test_graph = importlib.import_module("test_graph")
test_selection = importlib.import_module("test_selection")


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    )
    return proc.stdout.strip()


def _commit(root: Path, msg: str) -> str:
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", msg)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def demo_repo(tmp_path: Path) -> Path:
    """A self-contained git repository with a package, scripts, docs, tests and config."""
    (tmp_path / ".gitignore").write_text(
        ".coverage\n.coverage.*\n.coverage-base/\n.bad-bundle/\ncoverage.xml\n"
        ".pytest_cache/\n__pycache__/\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        "\n".join(
            [
                "[tool.mutmut]",
                'source_paths = ["pkg"]',
                "",
                "[tool.labinacan]",
                'data_only = ["data_only/"]',
                "",
                "[tool.labinacan.test_selection]",
                'shared_infra = ["custom.cfg"]',
                'package_tests = ["tests/test_pkg_invariant.py"]',
                'script_tests = ["tests/test_script_invariant.py"]',
                'subprocess_tests = ["tests/test_subproc.py"]',
                "",
                "[tool.labinacan.test_selection.path_rules]",
                '"docs/*" = ["tests/test_docs.py"]',
                '"force_all/*" = "*"',
                '"empty_rule/*" = []',
                '"glob_rule/*" = ["tests/test_doc*.py"]',
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / ".coveragerc").write_text(
        "[run]\nbranch = true\nrelative_files = true\n[report]\nfail_under = 100\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "consts.py").write_text("VALUE = 7\n", encoding="utf-8")
    (tmp_path / "pkg" / "core.py").write_text(
        "from .consts import VALUE\n\ndef double(x):\n    return x * 2 + VALUE - VALUE\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "sub" / "leaf.py").write_text(
        "from .. import core\n\ndef quad(x):\n    return core.double(core.double(x))\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "other.py").write_text("def stay(x):\n    return x\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "helper.py").write_text("def h():\n    return 1\n", encoding="utf-8")
    (tmp_path / "scripts" / "tool.py").write_text(
        "import helper\n\ndef run():\n    return helper.h()\n", encoding="utf-8"
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text(
        "from pkg.core import double\n\ndef test_double():\n    assert double(3) == 6\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_leaf.py").write_text(
        "from pkg.sub.leaf import quad\n\ndef test_quad():\n    assert quad(2) == 8\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_other.py").write_text(
        "from pkg.other import stay\n\ndef test_stay():\n    assert stay(1) == 1\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_tool.py").write_text(
        "# scripts/tool.py\ndef test_tool():\n    assert True\n", encoding="utf-8"
    )
    for name in (
        "test_docs.py",
        "test_pkg_invariant.py",
        "test_script_invariant.py",
        "test_subproc.py",
    ):
        (tmp_path / "tests" / name).write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "user.email", "t@t")
    _commit(tmp_path, "init")
    _git(tmp_path, "checkout", "-q", "-b", "feat")
    return tmp_path


def _build_base_cov(repo: Path, sha: str) -> Path:
    """Run full coverage on ``repo`` and save a base coverage bundle."""
    cov_file = repo / ".coverage"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--cov=pkg",
            f"--cov-config={repo / '.coveragerc'}",
            "--cov-context=test",
            "--cov-report=",
            "-q",
        ],
        cwd=repo,
        env={**os.environ, "COVERAGE_FILE": str(cov_file)},
        check=True,
        capture_output=True,
    )
    bundle = repo / ".coverage-base"
    assert (
        test_selection.main(
            ["save-base", "--coverage-file", str(cov_file), "--out-dir", str(bundle), "--sha", sha],
            root=repo,
        )
        == 0
    )
    cov_file.unlink()
    return bundle


def test_graph_handles_relative_imports_strings_syntax_errors_and_deleted_nodes(tmp_path):
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "a.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "pkg" / "sub" / "b.py").write_text(
        "from ..a import *\nfrom ......bad import nope\n", encoding="utf-8"
    )
    (tmp_path / "pkg" / "broken.py").write_text("def (:\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_refs.py").write_text(
        "import pkg.a\nTARGET = 'pkg.old_mod.fn'\nOTHER = 'pkg.unknown'\n", encoding="utf-8"
    )
    assert test_graph.module_name("pkg/__init__.py") == "pkg"
    assert test_graph.module_name("pkg/sub/b.py") == "pkg.sub.b"
    rev, direct = test_graph.package_graphs(tmp_path, ("pkg",), extra_paths={"pkg/old_mod.py"})
    assert "pkg.sub.b" in rev["pkg.a"]
    assert direct["pkg.old_mod"] == {"tests/test_refs.py"}
    assert test_graph.transitive_tests({"pkg.a"}, rev, direct) == {"tests/test_refs.py"}

    assert test_graph.script_graphs(tmp_path) == ({}, {})
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "s1.py").write_text("def (:\n", encoding="utf-8")
    (tmp_path / "scripts" / "s2.py").write_text("from scripts import s1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_s.py").write_text("# scripts/old_s.py and s2\n", encoding="utf-8")
    s_rev, s_direct = test_graph.script_graphs(tmp_path, extra_scripts={"scripts/old_s.py"})
    assert "scripts/s2.py" in s_rev["scripts/s1.py"]
    assert s_direct["scripts/old_s.py"] == {"tests/test_s.py"}


def test_select_no_changes_shared_infra_and_unmapped_fallbacks(demo_repo):
    sel = test_selection.select_tests("main", demo_repo)
    assert not sel.full and sel.targets == []

    # Shared infrastructure (built-in and configured) falls back to full suite.
    (demo_repo / "tests" / "conftest.py").write_text("", encoding="utf-8")
    sel_infra = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert sel_infra.full and "shared infrastructure" in sel_infra.reason
    (demo_repo / "tests" / "conftest.py").unlink()

    (demo_repo / "custom.cfg").write_text("k=1\n", encoding="utf-8")
    sel_cfg = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert sel_cfg.full and "custom.cfg" in sel_cfg.reason
    (demo_repo / "custom.cfg").unlink()

    # Path rule "*" forces full suite.
    (demo_repo / "force_all").mkdir()
    (demo_repo / "force_all" / "x.txt").write_text("hi\n", encoding="utf-8")
    sel_star = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert sel_star.full and "forces full suite" in sel_star.reason
    shutil.rmtree(demo_repo / "force_all")

    # Unmapped file fails closed to full suite.
    (demo_repo / "unmapped.bin").write_text("x\n", encoding="utf-8")
    sel_un = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert sel_un.full and "unmapped file" in sel_un.reason


def test_select_docs_scripts_data_only_and_globs(demo_repo):
    # Non-Python path rule runs only mapped tests and needs no coverage.
    (demo_repo / "docs" / "guide.md").write_text("# Updated\n", encoding="utf-8")
    (demo_repo / "data_only").mkdir()
    (demo_repo / "data_only" / "row.json").write_text("{}\n", encoding="utf-8")
    sel = test_selection.select_tests("main", demo_repo, coverage=True, include_worktree=True)
    assert not sel.full and not sel.needs_coverage
    assert sel.targets == ["tests/test_docs.py"]

    # Glob rule and empty rule both resolve cleanly.
    (demo_repo / "glob_rule").mkdir()
    (demo_repo / "glob_rule" / "a.txt").write_text("1\n", encoding="utf-8")
    (demo_repo / "empty_rule").mkdir()
    (demo_repo / "empty_rule" / "b.txt").write_text("1\n", encoding="utf-8")
    sel_g = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert "tests/test_docs.py" in sel_g.targets

    # Script edit selects transitive script tests + script_tests.
    (demo_repo / "scripts" / "helper.py").write_text("def h():\n    return 2\n", encoding="utf-8")
    sel_s = test_selection.select_tests("main", demo_repo, coverage=True, include_worktree=True)
    assert not sel_s.full and not sel_s.needs_coverage
    assert {"tests/test_tool.py", "tests/test_script_invariant.py"} <= set(sel_s.targets)
    assert "tests/test_other.py" not in sel_s.targets


def test_select_package_with_dynamic_coverage_db_and_stale_ancestor(demo_repo):
    main_sha = _git(demo_repo, "rev-parse", "main")
    bundle = _build_base_cov(demo_repo, main_sha)

    # Edit pkg/other.py: dynamic DB selects only test_other + doctest + invariants, not test_core.
    (demo_repo / "pkg" / "other.py").write_text(
        "def stay(x):\n    return x + 0\n", encoding="utf-8"
    )
    _commit(demo_repo, "edit other")
    sel = test_selection.select_tests("main", demo_repo, coverage=True, db_path=bundle)
    assert not sel.full and sel.needs_coverage and sel.base_db == bundle / ".coverage"
    assert "tests/test_other.py" in sel.targets
    assert "pkg/other.py" in sel.targets
    assert "tests/test_core.py" not in sel.targets

    # Without base DB (or missing DB path) under --coverage, package edit falls back to full suite.
    sel_no_db = test_selection.select_tests("main", demo_repo, coverage=True, db_path=None)
    assert sel_no_db.full and "no valid base coverage DB" in sel_no_db.reason
    sel_missing_db = test_selection.select_tests(
        "main", demo_repo, coverage=True, db_path=demo_repo / "no-such-bundle"
    )
    assert sel_missing_db.full and "no valid base coverage DB" in sel_missing_db.reason

    # Plain .coverage (no commit.txt) works without --coverage, but not for --coverage.
    plain_db = bundle / ".coverage"
    sel_plain_nocov = test_selection.select_tests(
        "main", demo_repo, coverage=False, db_path=plain_db
    )
    assert not sel_plain_nocov.full and sel_plain_nocov.base_db is None
    sel_plain_cov = test_selection.select_tests("main", demo_repo, coverage=True, db_path=plain_db)
    assert sel_plain_cov.full

    # Unrelated commit SHA in bundle is ignored.
    bad_bundle = demo_repo / ".bad-bundle"
    shutil.copytree(bundle, bad_bundle)
    (bad_bundle / "commit.txt").write_text("0" * 40 + "\n", encoding="utf-8")
    sel_bad = test_selection.select_tests("main", demo_repo, coverage=True, db_path=bad_bundle)
    assert sel_bad.full

    # Ancestor bundle older than main still includes intervening main changes.
    _git(demo_repo, "checkout", "-q", "main")
    (demo_repo / "pkg" / "core.py").write_text(
        "from .consts import VALUE\n\ndef double(x):\n    return x * 2 + VALUE - VALUE\n\n",
        encoding="utf-8",
    )
    _commit(demo_repo, "advance main")
    _git(demo_repo, "checkout", "-q", "feat")
    _git(demo_repo, "-c", "user.name=t", "-c", "user.email=t@t", "rebase", "-q", "main")
    sel_older = test_selection.select_tests("main", demo_repo, coverage=True, db_path=bundle)
    assert not sel_older.full
    assert {"pkg/core.py", "pkg/other.py"} <= sel_older.prune_files
    assert {"tests/test_core.py", "tests/test_other.py"} <= set(sel_older.targets)


def test_select_constants_only_new_file_deleted_test_and_threshold(demo_repo):
    main_sha = _git(demo_repo, "rev-parse", "main")
    bundle = _build_base_cov(demo_repo, main_sha)

    # Constants-only module has no named test context in DB -> uses static transitive importers.
    (demo_repo / "pkg" / "consts.py").write_text("VALUE = 8\n", encoding="utf-8")
    sel_c = test_selection.select_tests(
        "main", demo_repo, coverage=False, db_path=bundle, include_worktree=True
    )
    assert not sel_c.full
    assert {"tests/test_core.py", "tests/test_leaf.py"} <= set(sel_c.targets)
    (demo_repo / "pkg" / "consts.py").write_text("VALUE = 7\n", encoding="utf-8")

    # Deleted test file has empty targets, non-empty prune_contexts, and needs_coverage=True.
    (demo_repo / "tests" / "test_other.py").unlink()
    sel_del = test_selection.select_tests(
        "main", demo_repo, coverage=True, db_path=bundle, include_worktree=True
    )
    assert not sel_del.full and sel_del.targets == [] and sel_del.needs_coverage
    assert "tests/test_other.py" in sel_del.prune_contexts
    # Running merged coverage on the deleted test fails fail_under=100 for pkg/other.py.
    assert test_selection.run_selection(sel_del, demo_repo, coverage=True, workers="0") != 0

    # Selecting >= 75% of tests triggers clean full-suite fallback.
    for t in (demo_repo / "tests").glob("test_*.py"):
        t.write_text(t.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    sel_many = test_selection.select_tests("main", demo_repo, include_worktree=True)
    assert sel_many.full and "selected" in sel_many.reason


def test_end_to_end_cli_select_and_run(demo_repo, capsys):
    main_sha = _git(demo_repo, "rev-parse", "main")
    bundle = _build_base_cov(demo_repo, main_sha)

    # No changes: run exits 0 cleanly.
    assert test_selection.main(["run", "--base", "main", "--workers", "0"], root=demo_repo) == 0
    assert "no tests affected" in capsys.readouterr().out

    # Stale coverage.xml is removed on non-package run.
    (demo_repo / "coverage.xml").write_text("<stale/>", encoding="utf-8")
    (demo_repo / "docs" / "guide.md").write_text("# Docs\n", encoding="utf-8")
    assert (
        test_selection.main(["select", "--base", "main", "--local", "--json"], root=demo_repo) == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["targets"] == ["tests/test_docs.py"] and not payload["full"]

    assert test_selection.main(["select", "--base", "main", "--local"], root=demo_repo) == 0
    assert "# SELECTIVE:" in capsys.readouterr().out

    assert (
        test_selection.main(
            [
                "run",
                "--base",
                "main",
                "--local",
                "--coverage",
                "--workers",
                "0",
                "--durations",
                "0",
                "--",
                "-o",
                "addopts=",
            ],
            root=demo_repo,
        )
        == 0
    )
    assert not (demo_repo / "coverage.xml").exists()

    # Package edit with merged coverage passes when covered and fails when a test fails.
    (demo_repo / "pkg" / "other.py").write_text("def stay(x):\n    return x\n\n", encoding="utf-8")
    _commit(demo_repo, "touch other")
    rc = test_selection.main(
        [
            "run",
            "--base",
            "main",
            "--coverage",
            "--coverage-db",
            str(bundle),
            "--workers",
            "0",
            "--",
            "-o",
            "addopts=",
        ],
        root=demo_repo,
    )
    assert rc == 0 and (demo_repo / "coverage.xml").is_file()

    # Failing selective test returns non-zero before merging.
    (demo_repo / "tests" / "test_other.py").write_text(
        "def test_stay():\n    assert False\n", encoding="utf-8"
    )
    assert (
        test_selection.main(
            [
                "run",
                "--base",
                "main",
                "--local",
                "--coverage",
                "--coverage-db",
                str(bundle),
                "--workers",
                "0",
                "--",
                "-o",
                "addopts=",
            ],
            root=demo_repo,
        )
        != 0
    )


def test_merged_coverage_isolates_pytest_tmpdir_under_temp_check(demo_repo, tmp_path, monkeypatch):
    # Mirror tests/conftest.py's LABINACAN_TEMP_CHECK hook inside demo_repo (#16076).
    _git(demo_repo, "checkout", "-q", "main")
    (demo_repo / "tests" / "conftest.py").write_text(
        "\n".join(
            [
                "import os, tempfile",
                "from pathlib import Path",
                "import pytest",
                "TOOL_STATE = ('pytest-of-', 'torchinductor_', 'uv-', '.ses')",
                "def pytest_sessionfinish(session, exitstatus):",
                "    if os.environ.get('LABINACAN_TEMP_CHECK') != '1':",
                "        return",
                "    folder = Path(tempfile.gettempdir())",
                "    left = sorted(",
                "        p.name for p in folder.iterdir() if not p.name.startswith(TOOL_STATE)",
                "    )",
                "    if left:",
                "        print('TEMP_LEFTOVERS:', ','.join(left))",
                "        session.exitstatus = pytest.ExitCode.TESTS_FAILED",
                "",
            ]
        ),
        encoding="utf-8",
    )
    main_sha = _commit(demo_repo, "add temp check conftest")
    _git(demo_repo, "checkout", "-q", "feat")
    _git(demo_repo, "rebase", "-q", "main")
    # Build base coverage without the outer run's temp check so xdist siblings cannot interfere.
    monkeypatch.delenv("LABINACAN_TEMP_CHECK", raising=False)
    bundle = _build_base_cov(demo_repo, main_sha)

    (demo_repo / "pkg" / "other.py").write_text(
        "def stay(x):\n    return x + 0\n", encoding="utf-8"
    )
    _commit(demo_repo, "edit other")

    run_tmp = tmp_path / "run-tmp"
    run_tmp.mkdir()
    env = {**os.environ, "TMPDIR": str(run_tmp), "LABINACAN_TEMP_CHECK": "1"}
    base_args = [
        sys.executable,
        str(ROOT / "scripts" / "test_selection.py"),
        "run",
        "--base",
        "main",
        "--coverage",
        "--coverage-db",
        str(bundle),
        "--workers",
        "0",
    ]
    clean = subprocess.run(
        [*base_args, "--", "-o", "addopts="],
        cwd=demo_repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert clean.returncode == 0, clean.stdout + clean.stderr
    assert list(run_tmp.iterdir()) == []

    # A real temp leak inside a selected test must still fail LABINACAN_TEMP_CHECK.
    (demo_repo / "tests" / "test_other.py").write_text(
        "import tempfile\nfrom pkg.other import stay\n\n"
        "def test_stay():\n    tempfile.mkdtemp(prefix='leak-')\n    assert stay(1) == 1\n",
        encoding="utf-8",
    )
    leaked = subprocess.run(
        [*base_args, "--local", "--", "-o", "addopts="],
        cwd=demo_repo,
        env=env,
        capture_output=True,
        text=True,
    )
    assert leaked.returncode != 0
    assert "TEMP_LEFTOVERS: leak-" in leaked.stdout
    assert list(run_tmp.iterdir()) == []


def test_run_selection_full_branch(demo_repo, monkeypatch):
    seen = []

    def fake_run(cmd, cwd=None, env=None):
        seen.append(cmd)
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(test_selection.subprocess, "run", fake_run)
    sel = test_selection.Selection(full=True, reason="test full")
    assert test_selection.run_selection(sel, demo_repo, coverage=True, workers="2") == 0
    assert "--cov=pkg" in seen[0] and "--cov-context=test" in seen[0]
    assert (
        test_selection.run_selection(sel, demo_repo, coverage=False, workers="0", durations=0) == 0
    )
    assert "--cov=pkg" not in seen[1]

    # Guard against calling _run_merged_coverage without a base DB.
    bad = test_selection.Selection(full=False, reason="no db", base_db=None)
    with pytest.raises(RuntimeError, match="valid base coverage database"):
        test_selection._run_merged_coverage(bad, demo_repo, ["pytest"], ["--cov=pkg"])

    # repo_config.test_selection returns defaults when pyproject.toml is absent.
    repo_config = importlib.import_module("repo_config")
    assert sorted(repo_config.test_selection(demo_repo / "no-such-dir")) == [
        "package_tests",
        "path_rules",
        "script_tests",
        "shared_infra",
        "subprocess_tests",
    ]


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_make_test_changed_dry_run(tmp_path):
    (tmp_path / "Makefile").write_text(
        f"DIST_NAME := demo\nPACKAGES := demo\ninclude {MAKEFILE}\n", encoding="utf-8"
    )
    out = subprocess.run(
        ["make", "-n", "test-changed", "BASE=main", "COVERAGE=1"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "scripts/test_selection.py run --base main --local" in out
    assert "--coverage" in out
    out_default = subprocess.run(
        ["make", "-n", "test-changed"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "--base origin/main --local" in out_default
