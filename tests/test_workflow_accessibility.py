"""The accessibility job takes its browsers from a cache and bounds the download (#8913)."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
CI = WORKFLOWS / "labinacan-ci.yml"


def _steps() -> dict:
    job = yaml.safe_load(CI.read_text())["jobs"]["accessibility"]
    return {s.get("name"): s for s in job["steps"]}


def test_the_browsers_come_from_a_cache_keyed_on_the_playwright_version():
    steps = _steps()
    restore, save = steps["Restore the Playwright browsers"], steps["Save the Playwright browsers"]
    assert restore["uses"].startswith("actions/cache/restore@")
    assert save["uses"].startswith("actions/cache/save@")
    for step in (restore, save):
        assert step["with"]["path"] == "~/.cache/ms-playwright"
        assert "env.PLAYWRIGHT_VERSION" in step["with"]["key"]
    assert restore["with"]["key"] == save["with"]["key"]
    # A pull request restores main's copy and never saves its own.
    assert "github.event_name != 'pull_request'" in save["if"]
    assert "steps.browsers.outputs.cache-hit != 'true'" in save["if"]


def test_a_slow_download_fails_in_its_own_step_after_retries():
    steps = _steps()
    install = steps["Install Playwright and Chromium"]
    assert install["timeout-minutes"] <= 15
    assert install["env"]["BROWSERS_CACHED"] == "${{ steps.browsers.outputs.cache-hit }}"
    run = install["run"]
    assert "timeout 240" in run and "for attempt in 1 2 3" in run
    assert "retry playwright install chromium" in run
    assert "retry playwright install-deps chromium" in run
    assert "--with-deps" not in run  # the browser download is the cached part
    assert steps["Check accessibility"]["timeout-minutes"] <= 10


def test_the_model_cache_job_has_a_timeout():
    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["model-cache"]
    assert job["timeout-minutes"] <= 60
