"""The accessibility job caches its apt packages and browsers and bounds each download (#8913)."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parents[1] / ".github" / "workflows"
CI = WORKFLOWS / "labinacan-ci.yml"


def _steps() -> dict:
    job = yaml.safe_load(CI.read_text())["jobs"]["accessibility"]
    return {s.get("name"): s for s in job["steps"]}


def test_the_packages_and_browsers_come_from_caches_that_only_main_saves():
    steps = _steps()
    keys = steps["Cache keys"]["run"]
    assert "$ImageVersion-$PLAYWRIGHT_VERSION" in keys and "$ImageOS-$PLAYWRIGHT_VERSION" in keys
    pairs = [
        ("system packages", "~/apt-archives/*.deb", "debs"),
        ("Playwright browsers", "~/.cache/ms-playwright", "browsers"),
    ]
    for what, path, key in pairs:
        restore, save = steps[f"Restore the {what}"], steps[f"Save the {what}"]
        assert restore["uses"].startswith("actions/cache/restore@")
        assert save["uses"].startswith("actions/cache/save@")
        assert restore["with"]["path"] == save["with"]["path"] == path
        expected = f"${{{{ steps.keys.outputs.{key} }}}}"
        assert restore["with"]["key"] == save["with"]["key"] == expected
        # A pull request restores main's copy and never saves its own.
        assert "github.event_name != 'pull_request'" in save["if"]
        assert f"steps.{restore['id']}.outputs.cache-hit != 'true'" in save["if"]
    # A new runner image starts from the last image's .deb files.
    assert steps["Restore the system packages"]["with"]["restore-keys"]


def test_apt_uses_the_cached_folder_and_a_slow_download_fails_in_its_own_step():
    steps = _steps()
    apt = steps["Install Playwright and the system packages"]
    assert apt["timeout-minutes"] <= 15
    assert 'Dir::Cache::Archives "%s/apt-archives/"' in apt["run"]
    assert "playwright install-deps chromium" in apt["run"]
    # A timeout that kills sudo leaves apt-get running with the dpkg lock.
    assert "timeout" not in apt["run"] and "--with-deps" not in apt["run"]
    chromium = steps["Install Chromium"]
    assert chromium["if"] == "steps.browsers.outputs.cache-hit != 'true'"
    assert chromium["timeout-minutes"] <= 15
    assert "timeout 240 playwright install chromium" in chromium["run"]
    assert "for attempt in 1 2 3" in chromium["run"]
    assert steps["Check accessibility"]["timeout-minutes"] <= 10


def test_the_model_cache_job_has_a_timeout():
    job = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["model-cache"]
    assert job["timeout-minutes"] <= 60
