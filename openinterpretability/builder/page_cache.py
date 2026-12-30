"""Keep each unit's rendered pages between builds, and render a unit again only when it changed.

A unit's pages are its experiment pages and its neuron or superposition page. The build
renders about 25,000 of them, and most deploys change only a few units (#13791). This
cache keeps each unit's pages in one file in the cache folder. The next build writes
those pages again with no render when the unit's inputs did not change.

The key of a unit has two parts:

- **A static part.** This hash covers the code and its packages, and the takedowns.
  It also covers the site-wide values that the unit templates name, and the unit node.
  The unit node holds its experiments, their errata and standings, and the content of
  each record file.
- **The lookups.** The render reads the build's shared inputs through
  :class:`Tracked` views. Examples are the studied pages, the sister rows and the
  wiring rows. Each view records each key that the render reads and a hash of what it
  got. The next build makes the same lookups again, and keeps the pages only when each
  one gives the same hash. So a new unit changes a link on another unit's page only
  when that page looked for it. A view that the render iterates records the hash of
  all of the input.

The cache never stores a page for a unit that the build does not render. The build
removes those files at its end (:meth:`UnitPageCache.prune`). ``build --full`` renders
each page and writes the cache again. An environment variable turns the cache off.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import zlib
from collections.abc import Callable, Iterable, Mapping
from importlib import metadata
from pathlib import Path
from types import ModuleType
from typing import Any

from jinja2 import Environment, meta
from labinacan.site.takedowns import active_hashes

from openinterpretability.builder.tracked import Tracked, changed, digest
from openinterpretability.core.runtime.cache_dirs import cache_root

CACHE_ENV = "OPENINTERPRETABILITY_PAGE_CACHE"
CACHE_NAME = "unit-pages-v1"
UNIT_TEMPLATES = ("units/experiment.html", "units/neuron.html", "units/superposition.html")
# Site-wide values that a unit template names but does not show on a unit page.
# The footer shows ``updated_at`` only on pages without ``unit_page`` (base.html, #13915).
NOT_ON_UNIT_PAGES = frozenset({"updated_at"})


def cache_dir() -> Path | None:
    """Return the cache folder of the unit pages, or None when the cache is off.

    Returns:
        ``$OPENINTERPRETABILITY_PAGE_CACHE``, else ``unit-pages-v1`` in the project cache.
        None when the variable is empty, ``0``, ``off`` or ``false``.
    """
    return cache_root(CACHE_ENV, CACHE_NAME)


@functools.cache
def code_fingerprint() -> str:
    """Return a hash of the code that renders a page, and of the packages it runs with.

    It covers each file of this package and of ``labinacan`` (code and templates), the
    name and version of each installed package, and the Python version.

    Returns:
        The SHA-256 hex digest.
    """
    import labinacan

    import openinterpretability

    h = hashlib.sha256(sys.version.encode())
    for package in (openinterpretability, labinacan):
        root = Path(package.__file__).parent
        for path in sorted(
            p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
        ):
            h.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    versions = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    h.update("\n".join(versions).encode())
    return h.hexdigest()


def template_names(env: Environment, templates: Iterable[str]) -> set[str] | None:
    """Return each name that ``templates`` and the templates they use read from the context.

    Args:
        env: The templates' environment.
        templates: The names of the templates to start from.

    Returns:
        The names, or None when a template uses another one by a name that it computes.

    Examples:
        >>> from jinja2 import DictLoader
        >>> env = Environment(loader=DictLoader({"a": "{% include 'b' %}{{ x }}", "b": "{{ y }}"}))
        >>> sorted(template_names(env, ["a"]))
        ['x', 'y']
        >>> template_names(Environment(loader=DictLoader({"c": "{% include n %}"})), ["c"]) is None
        True
    """
    names: set[str] = set()
    todo, done = list(templates), set()
    while todo:
        name = todo.pop()
        if name in done:
            continue
        done.add(name)
        source = env.loader.get_source(env, name)[0]
        ast = env.parse(source)
        names |= meta.find_undeclared_variables(ast)
        for used in meta.find_referenced_templates(ast):
            if used is None:
                return None
            todo.append(used)
    return names


def site_digest(env: Environment, common: Mapping[str, Any]) -> str:
    """Return a hash of the site-wide values that a unit page can show.

    These are the values of ``common`` and the environment's data globals that a unit
    template names. Names in :data:`NOT_ON_UNIT_PAGES` are left out. Functions and modules
    are code, which :func:`code_fingerprint` covers.

    Args:
        env: The templates' environment.
        common: What every page's template gets (``Renderer.common``).

    Returns:
        The SHA-256 hex digest.
    """
    names = template_names(env, UNIT_TEMPLATES)
    shown = {**env.globals, **common}
    keys = set(shown) if names is None else names & set(shown)
    data = {k: shown[k] for k in keys - NOT_ON_UNIT_PAGES if not _is_code(shown[k])}
    return digest([code_fingerprint(), sorted(active_hashes()), data])


def _is_code(value: Any) -> bool:
    """Return True for a function, a class or a module, which the code hash covers.

    Args:
        value: The value to test.
    """
    return callable(value) or isinstance(value, ModuleType)


class UnitPageCache:
    """The unit pages of earlier builds, one file per unit, keyed as the module says."""

    def __init__(self, folder: Path, site: str, *, read: bool = True) -> None:
        """Use the cache in ``folder``.

        Args:
            folder: The cache folder. It is made if missing.
            site: :func:`site_digest` of this build.
            read: False renders each unit and writes its file again (``build --full``).
        """
        self.folder = folder
        self.site = site
        self.read = read
        self.units: set[str] = set()  # the unit pages of this build, in the parent process
        folder.mkdir(parents=True, exist_ok=True)

    def _file(self, href: str) -> Path:
        """Return the cache file of the unit whose page is ``href``.

        Args:
            href: The unit's page.
        """
        return self.folder / f"{hashlib.sha256(href.encode()).hexdigest()}.json.z"

    def render(
        self,
        href: str,
        unit: Any,
        inputs: Mapping[str, Any],
        output_dir: Path,
        report: Any,
        render_unit: Callable[[Mapping[str, Tracked]], None],
    ) -> None:
        """Write the unit's pages from the cache, or render them and keep them.

        Args:
            href: The unit's page, which names its cache file.
            unit: The unit node, for the static part of the key.
            inputs: The shared inputs that the render reads, by name.
            output_dir: The site's output folder.
            report: The build report; each written page is appended to ``report.pages``.
            render_unit: Renders the unit's pages from tracked views of ``inputs``.
        """
        key = digest([self.site, unit])
        if self.read and self._write_kept(href, key, inputs, output_dir, report):
            return
        seen: dict[str, dict[str, str]] = {name: {} for name in inputs}
        before = len(report.pages)
        render_unit({name: Tracked(data, seen[name]) for name, data in inputs.items()})
        # Bytes, not read_text: that would turn a "\r" in a token's text into "\n".
        pages = [[str(p.relative_to(output_dir)), p.read_bytes().decode(errors="surrogateescape")]
                 for p in report.pages[before:]]  # fmt: skip
        entry = {"key": key, "seen": seen, "pages": pages}
        path = self._file(href)
        part = path.with_suffix(f".{os.getpid()}.part")
        part.write_bytes(zlib.compress(json.dumps(entry).encode()))
        part.replace(path)

    def _write_kept(self, href: str, key: str, inputs, output_dir: Path, report) -> bool:
        """Write the unit's kept pages when its key and lookups match. Return True if so.

        Args:
            href: The unit's page.
            key: The static part of the unit's key.
            inputs: The shared inputs by name, as this build has them.
            output_dir: The site's output folder.
            report: The build report; each written page is appended to ``report.pages``.
        """
        try:
            entry = json.loads(zlib.decompress(self._file(href).read_bytes()))
        except (OSError, ValueError, zlib.error):
            return False
        if entry.get("key") != key or set(entry["seen"]) != set(inputs):
            return False
        if any(changed(inputs[name], seen) for name, seen in entry["seen"].items()):
            return False
        for rel, html in entry["pages"]:
            out = output_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(html.encode(errors="surrogateescape"))
            report.pages.append(out)
        return True

    def stamps(self, hrefs: Iterable[str]) -> dict[str, tuple[int, int] | None]:
        """Return the stamp of each unit's cache file, before the units render.

        Args:
            hrefs: The units' pages.

        Returns:
            Each href to its file's inode and change time, or None when it has no file.

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> with TemporaryDirectory() as folder:
            ...     UnitPageCache(Path(folder), "site").stamps(["a.html"])
            {'a.html': None}
        """
        return {href: self._stamp(self._file(href)) for href in hrefs}

    def tally(self, name: str, before: Mapping[str, tuple[int, int] | None]) -> str:
        """Return a log line with the units that the cache kept and the units that rendered.

        The workers that render the units are other processes, so they cannot count. A
        render replaces the unit's file, which gives it a new inode. So a unit whose file
        has the stamp that it had before is a kept unit, and each other unit rendered.

        Args:
            name: The model, for the line.
            before: :meth:`stamps` of the model's units, from before they rendered.

        Returns:
            The line, such as ``page cache, gpt2: kept 9 of 10 units, rendered 1``.

        Examples:
            >>> from tempfile import TemporaryDirectory
            >>> with TemporaryDirectory() as folder:
            ...     kept = UnitPageCache(Path(folder), "site")
            ...     _ = kept._file("a.html").write_bytes(b"page")
            ...     kept.tally("gpt2", kept.stamps(["a.html", "b.html"]))
            'page cache, gpt2: kept 1 of 2 units, rendered 1'
        """
        kept = sum(1 for href, was in before.items()
                   if was is not None and self._stamp(self._file(href)) == was)  # fmt: skip
        rendered = len(before) - kept
        return f"page cache, {name}: kept {kept} of {len(before)} units, rendered {rendered}"

    @staticmethod
    def _stamp(path: Path) -> tuple[int, int] | None:
        """Return the inode and the change time of ``path``, or None when it is not there.

        Args:
            path: A unit's cache file.
        """
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_ino, stat.st_mtime_ns

    def prune(self) -> int:
        """Remove the files of the units that this build did not render.

        Returns:
            The number of files removed.
        """
        keep = {self._file(href).name for href in self.units}
        gone = [p for p in self.folder.iterdir() if p.name not in keep]
        for path in gone:
            path.unlink()
        return len(gone)
