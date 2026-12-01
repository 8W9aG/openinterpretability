"""Tests for scripts/check_live_site.py: the check of the live site after a deploy (#3171)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "check_live_site", ROOT / "scripts" / "check_live_site.py"
)
assert spec and spec.loader
site = importlib.util.module_from_spec(spec)
sys.modules["check_live_site"] = site
spec.loader.exec_module(site)

BASE = "https://example.org/"
CSS = b"body { color: black }"


def page(title: str, path: str) -> str:
    """A built page with a title and a canonical link."""
    link = f'<link rel="canonical" href="{BASE}{path}">'
    return f"<html><head><title>{title}</title>{link}</head></html>"


@pytest.fixture
def dist(tmp_path: Path) -> Path:
    """A small build: home, two models, neuron pages, two papers and the stylesheet."""
    files = {
        "index.html": page("Home", "index.html"),
        "models/b-model/index.html": page("B", "models/b-model/index.html"),
        "models/a-model/index.html": page("A", "models/a-model/index.html"),
        "models/a-model/L1/N7.html": page("N7", "models/a-model/L1/N7.html"),
        "models/a-model/L0/N3-positive/index.html": page(
            "N3", "models/a-model/L0/N3-positive/index.html"
        ),
        "research/zeta/index.html": page("Zeta", "research/zeta/index.html"),
        "research/alpha/index.html": page("Alpha", "research/alpha/index.html"),
    }
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text)
    (tmp_path / "assets").mkdir()
    (tmp_path / site.STYLESHEET).write_bytes(CSS)
    return tmp_path


def serve(dist: Path, overrides: dict | None = None):
    """A fetch that serves the build as HTML (with Cloudflare's script added), or an override."""
    overrides = overrides or {}
    calls: list[str] = []

    def get(url: str) -> tuple[int, str, bytes]:
        calls.append(url)
        path = url.removeprefix(BASE)
        if path in overrides:
            answer = overrides[path]
            return answer(len([c for c in calls if c == url])) if callable(answer) else answer
        body = (dist / path).read_bytes()
        if path.endswith(".html"):
            return 200, "text/html; charset=utf-8", body + b"<script src='/cdn-cgi/x.js'></script>"
        return 200, "text/css", body

    get.calls = calls
    return get


def test_pages_choose_the_first_of_each_kind(dist):
    assert site.pages(dist) == [
        "index.html",
        "models/a-model/index.html",
        "models/a-model/L0/N3-positive/index.html",
        "research/alpha/index.html",
        "assets/site.css",
    ]


def test_pages_leave_out_a_kind_the_build_lacks(tmp_path):
    (tmp_path / "index.html").write_text(page("Home", "index.html"))
    assert site.pages(tmp_path) == ["index.html"]


def test_a_site_that_matches_the_build_passes(dist):
    get = serve(dist)
    lines = site.check(dist, BASE, get, pause=0)
    assert lines == [f"ok {p}" for p in site.pages(dist)]
    assert len(get.calls) == 5


def test_a_missing_page_fails_after_every_attempt(dist):
    get = serve(dist, {"research/alpha/index.html": (404, "", b"")})
    lines = site.check(dist, BASE, get, pause=0)
    assert "FAIL research/alpha/index.html: HTTP 404" in lines
    assert get.calls.count(BASE + "research/alpha/index.html") == site.ATTEMPTS


def test_an_old_page_fails_on_its_title(dist):
    get = serve(dist, {"index.html": (200, "text/html", page("Old home", "index.html").encode())})
    lines = site.check(dist, BASE, get, pause=0)
    assert lines[0].startswith("FAIL index.html: title or canonical link ('Old home'")


def test_a_page_served_as_another_type_fails(dist):
    built = (dist / "index.html").read_bytes()
    get = serve(dist, {"index.html": (200, "application/octet-stream", built)})
    assert (
        site.check(dist, BASE, get, pause=0)[0]
        == "FAIL index.html: served as application/octet-stream"
    )


def test_a_changed_stylesheet_fails(dist):
    get = serve(dist, {site.STYLESHEET: (200, "text/css", CSS + b" ")})
    assert (
        site.check(dist, BASE, get, pause=0)[-1] == "FAIL assets/site.css: differs from the build"
    )


def test_a_page_that_arrives_late_passes(dist):
    late = lambda n: (404, "", b"") if n < 3 else (200, "text/css", CSS)  # noqa: E731
    get = serve(dist, {site.STYLESHEET: late})
    assert site.check(dist, BASE, get, pause=0)[-1] == "ok assets/site.css"
    assert get.calls.count(BASE + site.STYLESHEET) == 3


def test_the_pause_comes_between_attempts_only(dist, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(site.time, "sleep", slept.append)
    get = serve(dist, {site.STYLESHEET: (500, "", b"")})
    site.check(dist, BASE, get, pause=2.5)
    assert slept == [2.5] * (site.ATTEMPTS - 1)
