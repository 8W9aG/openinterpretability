"""CI workflow and config checks for causal test selection (#13458)."""

from __future__ import annotations

import configparser
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
CI = ROOT / ".github" / "workflows" / "labinacan-ci.yml"


def _workflow() -> dict:
    return yaml.safe_load(CI.read_text(encoding="utf-8"))


def test_coveragerc_uses_relative_paths():
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / ".coveragerc")
    assert cfg.getboolean("run", "relative_files")


def test_linux_job_uses_selective_pr_tests_and_caches_main_coverage_db():
    steps = _workflow()["jobs"]["tests"]["steps"]
    by_name = {s.get("name"): s for s in steps}

    restore = by_name["Restore base coverage database"]
    assert restore["if"] == "github.event_name == 'pull_request'"
    assert restore["uses"].startswith("actions/cache/restore@")
    assert restore["with"]["path"] == ".coverage-base"
    assert "coverage-base-v1-" in restore["with"]["restore-keys"]

    run_step = by_name["Tests, with branch coverage"]
    assert "scripts/test_selection.py run" in run_step["run"]
    assert "--coverage --coverage-db .coverage-base" in run_step["run"]
    assert "--cov-context=test" in run_step["run"]

    pack = by_name["Package base coverage database"]
    save = by_name["Save base coverage database"]
    assert pack["if"] == "github.event_name == 'push'"
    assert save["if"] == "github.event_name == 'push'"
    assert save["uses"].startswith("actions/cache/save@")
    assert save["with"]["path"] == ".coverage-base"

    diff = by_name["Coverage of the changed lines (diff-cover)"]
    assert "[ -f coverage.xml ]" in diff["run"]
    assert "diff-cover coverage.xml -c .diff-cover.toml" in diff["run"]


def test_macos_job_runs_selective_tests_on_prs_and_full_on_main():
    steps = _workflow()["jobs"]["tests-macos"]["steps"]
    checkout = steps[0]
    assert checkout["with"]["fetch-depth"] == 0
    by_name = {s.get("name"): s for s in steps}
    restore = by_name["Restore base coverage database"]
    assert restore["if"] == "github.event_name == 'pull_request'"
    assert restore["with"]["path"] == ".coverage-base"
    run_step = by_name["Tests"]
    assert "scripts/test_selection.py run" in run_step["run"]
    assert "--coverage-db .coverage-base" in run_step["run"]
    assert "pytest -n auto --durations=15" in run_step["run"]


def test_configured_test_selection_targets_exist():
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8")).get("tool", {})
    cfg = tool.get("labinacan", {}).get("test_selection", {})
    literals: list[str] = []
    for key in ("package_tests", "script_tests", "subprocess_tests"):
        literals.extend(cfg.get(key, ()))
    for targets in cfg.get("path_rules", {}).values():
        if isinstance(targets, list):
            literals.extend(targets)
    missing = [p for p in literals if not any(ch in p for ch in "*?[") and not (ROOT / p).is_file()]
    assert not missing, f"missing configured test targets: {missing}"
