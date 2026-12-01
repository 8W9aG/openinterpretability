"""Check the live site after a deploy (issue #3171).

The deploy syncs ``dist/`` to R2 (``.github/workflows/deploy.yml``). A sync can pass while the
site is still wrong, for example when a page didn't land or the domain serves an old build.
This script fetches a few built pages from the live site and compares each one with the build:

- the home page, the first model, the first neuron page of that model, and the first paper:
  HTTP 200, HTML, and the build's ``<title>`` and canonical link. Cloudflare rewrites HTML
  (it obfuscates email addresses), so the bytes of a page can't match.
- the stylesheet: the same SHA-256 as the build, since nothing rewrites it.

A page that fails is fetched again after a pause, since a new object can take a moment to
reach the edge. The script prints one line per page and exits 1 when any page fails::

    uv run python scripts/check_live_site.py dist
"""

from __future__ import annotations

import hashlib
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

ATTEMPTS = 4  # fetches of one page before it fails
PAUSE = 15.0  # seconds between two fetches of one page
TIMEOUT = 30  # seconds for one fetch
STYLESHEET = "assets/site.css"

# A fetch returns the HTTP status, the content type and the body.
Fetch = Callable[[str], tuple[int, str, bytes]]


def fetch(url: str) -> tuple[int, str, bytes]:  # pragma: no cover - the network
    """Fetch one URL from the live site.

    Args:
        url: The page's full URL.

    Returns:
        The HTTP status, the content type and the body. An HTTP error gives its status and
        an empty body.
    """
    if not url.startswith("https://"):  # the site's own URL; never a file: or other scheme
        raise ValueError(f"not an https URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "site-check"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310
            return response.status, response.headers.get("Content-Type", ""), response.read()
    except urllib.error.HTTPError as error:
        return error.code, "", b""


def first(paths: list[Path]) -> Path | None:
    """The first path in sorted order, or None.

    Args:
        paths: The candidates.

    Returns:
        The first one, or None when there is none.

    Examples:
        >>> first([Path("b"), Path("a")])
        PosixPath('a')
        >>> first([]) is None
        True
    """
    return min(paths) if paths else None


def pages(dist: Path) -> list[str]:
    """The paths to check, relative to the site's root, in a fixed order.

    Args:
        dist: The built site.

    Returns:
        The home page, the first model, its first neuron page, the first paper and the
        stylesheet. A kind the build doesn't have is left out.
    """
    model = first([p.parent for p in dist.glob("models/*/index.html")])
    neuron = None
    if model is not None:
        neuron = first([*model.glob("L*/N*.html"), *model.glob("L*/N*/index.html")])
    paper = first(list(dist.glob("research/*/index.html")))
    found = [dist / "index.html", model and model / "index.html", neuron, paper,
             dist / STYLESHEET]  # fmt: skip
    return [p.relative_to(dist).as_posix() for p in found if p and p.is_file()]


def head_fields(html: str) -> tuple[str, str]:
    """A page's ``<title>`` and canonical link.

    Args:
        html: The page.

    Returns:
        The title and the canonical URL, each empty when the page has none.

    Examples:
        >>> head_fields('<title>A · B</title><link rel="canonical" href="https://x/a.html">')
        ('A · B', 'https://x/a.html')
        >>> head_fields("<p>no head</p>")
        ('', '')
    """
    title = re.search(r"<title>(.*?)</title>", html, re.S)
    canonical = re.search(r'<link rel="canonical" href="([^"]*)"', html)
    return (title.group(1).strip() if title else "",
            canonical.group(1) if canonical else "")  # fmt: skip


def problem(path: str, built: bytes, status: int, kind: str, body: bytes) -> str:
    """What is wrong with one live page, or an empty string when it matches the build.

    Args:
        path: The page's path, relative to the site's root.
        built: The page's bytes in the build.
        status: The live page's HTTP status.
        kind: The live page's content type.
        body: The live page's bytes.

    Returns:
        The problem in a few words, or "".

    Examples:
        >>> problem("a.css", b"x", 200, "text/css", b"x")
        ''
        >>> problem("a.css", b"x", 404, "", b"")
        'HTTP 404'
        >>> problem("a.css", b"x", 200, "text/css", b"y")
        'differs from the build'
    """
    if status != 200:
        return f"HTTP {status}"
    if not path.endswith(".html"):
        same = hashlib.sha256(built).digest() == hashlib.sha256(body).digest()
        return "" if same else "differs from the build"
    if not kind.startswith("text/html"):
        return f"served as {kind or 'no type'}"
    want = head_fields(built.decode("utf-8", "replace"))
    got = head_fields(body.decode("utf-8", "replace"))
    return "" if got == want else f"title or canonical link {got!r}, built {want!r}"


def check(dist: Path, base: str, get: Fetch = fetch, pause: float = PAUSE) -> list[str]:
    """Check each page of :func:`pages` on the live site.

    Args:
        dist: The built site.
        base: The site's URL, with a final ``/``.
        get: Fetches one URL.
        pause: Seconds to wait before a page is fetched again.

    Returns:
        One line per page: ``ok <path>`` or ``FAIL <path>: <problem>``.
    """
    lines = []
    for path in pages(dist):
        built = (dist / path).read_bytes()
        for attempt in range(ATTEMPTS):
            found = problem(path, built, *get(base + path))
            if not found:
                break
            if attempt < ATTEMPTS - 1:
                time.sleep(pause)
        lines.append(f"FAIL {path}: {found}" if found else f"ok {path}")
    return lines


def main() -> None:  # pragma: no cover - the command line
    """Check the live site against the build that ``argv[1]`` names."""
    from labinacan.config import site_url

    lines = check(Path(sys.argv[1]), site_url())
    print("\n".join(lines))
    if not lines or any(line.startswith("FAIL") for line in lines):
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
