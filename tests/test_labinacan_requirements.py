"""Workflows that hold secrets install labinacan from the lock, with hashes (#7297)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
_SPEC = importlib.util.spec_from_file_location(
    "labinacan_requirements", ROOT / "scripts" / "labinacan_requirements.py"
)
reqs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reqs)

LOCK = {
    "package": [
        {"name": "a", "dependencies": [{"name": "b"}]},
        {"name": "b", "dependencies": [{"name": "a"}]},  # a cycle ends
        {"name": "c"},
    ]
}
EXPORT = (
    "# header\n"
    "a==1 \\\n    --hash=sha256:aa\n    # via b\n"
    "Pydantic_Core==2 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n"
    "c==3 \\\n    --hash=sha256:dd\n"
)


def test_closure_follows_dependencies_and_stops_at_a_cycle():
    assert reqs.closure(LOCK, "a") == {"a", "b"}


def test_closure_of_an_unknown_package_exits():
    with pytest.raises(SystemExit):
        reqs.closure(LOCK, "z")


def test_select_keeps_entries_with_all_their_hashes_and_drops_comments():
    out = reqs.select(EXPORT, {"a", "pydantic-core"})
    assert out == (
        "a==1 \\\n    --hash=sha256:aa\n"
        "Pydantic_Core==2 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n"
    )


def test_the_repos_requirements_hold_labinacan_at_the_locked_version_with_hashes():
    text = reqs.requirements()
    assert "labinacan==" in text
    assert "torch" not in text
    entries = [line for line in text.splitlines() if "==" in line]
    assert entries and text.count("--hash=sha256:") >= len(entries)


def test_no_workflow_installs_labinacan_from_pypi_without_the_lock():
    bad = [w.name for w in WORKFLOWS.glob("*.yml") if '--with "$pin"' in w.read_text("utf-8")]
    assert bad == []


@pytest.mark.parametrize("name", ["linear-sync", "linear-released", "muse-label"])
def test_the_secret_workflows_require_hashes(name):
    text = (WORKFLOWS / f"{name}.yml").read_text(encoding="utf-8")
    assert "labinacan_requirements.py" in text and "UV_REQUIRE_HASHES=1" in text
